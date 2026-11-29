"""
Coverage turn strategy: picks each next speaker to widen what the room has
argued, not to make any one agent say more.

It reads the territory ledger (see ledger.py) and does one of two things:

- If a point is on the table and nobody but its author has pushed on it, the
  next speaker is the agent best placed to attack it: a challenger by trait or
  temperament who did not raise it.
- If the room has stopped raising new points, the next speaker is the agent
  most likely to open new ground: a novelty-seeking trait, or an expertise
  that has not been heard from yet.

The chosen agent gets at most a one-line focus naming a single target, so each
turn stays short, partisan, and addressed to one person.
"""

import random
from typing import Dict, List, Optional

from pandemonium.ledger import fold, is_argued
from pandemonium.turn_strategies import TurnStrategy

# How strongly a trait or temperament inclines an agent to attack a claim.
CHALLENGE_WEIGHT = {
    "devilsadvocate": 1.0, "edgy": 0.9, "socratic": 0.8, "cynic": 0.8,
    "wellactually": 0.7, "detective": 0.7, "realist": 0.6, "nononsense": 0.6,
    "chaos": 0.5, "focused": 0.4, "focus": 0.4, "cautious": 0.4, "scamp": 0.4,
}
# How strongly a trait or temperament inclines an agent to open new ground.
NOVELTY_WEIGHT = {
    "chaos": 1.0, "visionary": 0.9, "creative": 0.8, "dreamer": 0.7,
    "theory": 0.6, "scamp": 0.5, "generalist": 0.4, "meta": 0.3, "edgy": 0.3,
}

# No new point in this many turns means the room is circling.
STAGNATION_TURNS = 3


def _weight(table: Dict[str, float], meta: Dict[str, str]) -> float:
    return max(table.get(meta.get("trait", ""), 0.0), table.get(meta.get("temperament", ""), 0.0))


class CoverageStrategy(TurnStrategy):
    """Message-based strategy steered by the territory ledger."""

    uses_ledger = True

    def __init__(self, noise_scale: float = 0.1, consecutive_penalty: float = 0.9):
        self.noise_scale = noise_scale
        self.consecutive_penalty = consecutive_penalty

    @property
    def is_message_based(self) -> bool:
        return True

    def plan_round(self, agent_names: List[str], broker_name: str, round_num: int) -> List[str]:
        return []

    def is_round_complete(self, speakers_this_round: List[str], planned_order: List[str]) -> bool:
        return True

    # --- what the room needs next ---

    @staticmethod
    def _open_points(points: Dict[str, dict]) -> List[dict]:
        """Unchallenged points, oldest first."""
        return [p for p in points.values() if not is_argued(p)]

    @staticmethod
    def _stagnant(points: Dict[str, dict], message_count: int) -> bool:
        if message_count < STAGNATION_TURNS:
            return False
        latest = max((p["turn"] for p in points.values()), default=-1)
        return message_count - latest > STAGNATION_TURNS

    def _target_for(self, name: str, points: Dict[str, dict]) -> Optional[dict]:
        """The oldest open point this agent did not raise."""
        for p in self._open_points(points):
            if p["raised_by"] != name:
                return p
        return None

    # --- selection ---

    def select_next_speaker(self, agent_names, broker_name, messages, speaker_history,
                            agent_metadata, message_count, max_messages, ledger=None) -> str:
        points = fold(ledger)
        stagnant = self._stagnant(points, message_count) or not points
        raisers = {p["raised_by"] for p in points.values()}

        scores = {}
        for name in agent_names:
            meta = agent_metadata.get(name, {})
            silence = self._since_last_spoke(name, speaker_history)
            score = 0.5 + min(silence * 0.15, 0.6)
            if speaker_history and speaker_history[-1] == name:
                score -= self.consecutive_penalty
            if self._target_for(name, points) is not None:
                score += 0.2 + 0.6 * _weight(CHALLENGE_WEIGHT, meta)
            if stagnant:
                score += 0.6 * _weight(NOVELTY_WEIGHT, meta) + (0.3 if name not in raisers else 0.0)
            score += random.gauss(0, self.noise_scale)
            scores[name] = score
        return max(scores, key=scores.get)

    def focus_for(self, speaker: str, ledger: List[dict], agent_metadata: Dict[str, Dict[str, str]],
                  message_count: int) -> Optional[str]:
        """One line pointing the speaker at a single target, or None."""
        points = fold(ledger)
        target = self._target_for(speaker, points)
        if target is not None:
            return (f"nobody has pushed on @{target['raised_by']}'s point \"{target['text']}\". "
                    f"Do you buy it? Take a side.")
        if self._stagnant(points, message_count) or not points:
            expertise = agent_metadata.get(speaker, {}).get("expertise", "")
            lens = f" from your {expertise} angle" if expertise else ""
            return f"the room is circling. Raise one thing nobody has said yet{lens}."
        return None

    @staticmethod
    def _since_last_spoke(name: str, speaker_history: List[str]) -> int:
        for i, speaker in enumerate(reversed(speaker_history)):
            if speaker == name:
                return i
        return len(speaker_history)
