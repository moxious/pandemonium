"""
Territory ledger: a bounded, append-only record of which points the room has
raised and which of them anyone has actually argued over.

The ledger is a list of small serializable events kept in graph state:

    {"op": "raise",     "id": "P3", "text": "...", "by": "name", "turn": 7}
    {"op": "challenge", "id": "P3", "by": "name", "turn": 9}
    {"op": "support",   "id": "P3", "by": "name", "turn": 9}

It is filled one turn at a time by a cheap keeper call that sees only the
newest message and a capped rendering of the ledger, so its input stays
bounded no matter how long the run is.
"""

import json
import logging
import re
from typing import Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

# At most this many points are shown to the keeper (most recent first).
MAX_POINTS_SHOWN = 40
# At most this many new points are accepted from one message.
MAX_NEW_POINTS_PER_TURN = 2

KEEPER_PROMPT = """You keep a ledger of the distinct points raised in a group chat.
You are given the existing points and ONE new chat message. Report only what that
one message does. Reply with JSON only, no prose:

{"new": ["<point the message raises that is not already listed, max 12 words>"],
 "challenges": ["<id of a listed point the message disputes, doubts, or attacks>"],
 "supports": ["<id of a listed point the message agrees with or builds on>"]}

Rules: at most 2 new points. Do not restate a listed point as new. Empty lists are fine."""


def fold(ledger: List[dict]) -> Dict[str, dict]:
    """Collapse ledger events into one record per point, in raise order."""
    points: Dict[str, dict] = {}
    for event in ledger or []:
        op, pid = event.get("op"), event.get("id")
        if op == "raise":
            points[pid] = {
                "id": pid,
                "text": event.get("text", ""),
                "raised_by": event.get("by", ""),
                "turn": event.get("turn", 0),
                "challengers": [],
                "supporters": [],
            }
        elif pid in points and op in ("challenge", "support"):
            key = "challengers" if op == "challenge" else "supporters"
            who = event.get("by", "")
            if who and who not in points[pid][key]:
                points[pid][key].append(who)
    return points


def is_argued(point: dict) -> bool:
    """A point is argued once someone other than its raiser has challenged it."""
    return any(c != point["raised_by"] for c in point["challengers"])


def render(points: Dict[str, dict], limit: int = MAX_POINTS_SHOWN) -> str:
    """Compact one-line-per-point rendering, newest points first, capped."""
    recent = list(points.values())[-limit:]
    lines = []
    for p in reversed(recent):
        status = "argued" if is_argued(p) else "unchallenged"
        lines.append(f"{p['id']} ({status}, by {p['raised_by']}): {p['text']}")
    return "\n".join(lines) or "(no points yet)"


def _parse_json_object(text: str) -> Optional[dict]:
    """Return the first JSON object in `text`, or None."""
    if not isinstance(text, str):
        return None
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def update(llm, ledger: List[dict], speaker: str, message: str, turn: int,
           token_tracker=None) -> List[dict]:
    """Ask the keeper what `message` did and return the new ledger events.

    Never raises: a failed or unparseable keeper call adds nothing.
    """
    points = fold(ledger)
    prompt = [
        SystemMessage(content=KEEPER_PROMPT),
        HumanMessage(content=f"Existing points:\n{render(points)}\n\nNew message from {speaker}:\n{message}"),
    ]
    try:
        response = llm.invoke(prompt)
    except Exception as e:
        logger.warning(f"Ledger keeper call failed: {e}")
        return []
    if token_tracker:
        usage = getattr(response, "usage_metadata", None) or {}
        token_tracker.track(usage.get("input_tokens", 0), usage.get("output_tokens", 0))

    data = _parse_json_object(response.content)
    if data is None:
        logger.debug("Ledger keeper returned no JSON; skipping")
        return []

    events = []
    next_id = len(points) + 1
    for text in (data.get("new") or [])[:MAX_NEW_POINTS_PER_TURN]:
        if isinstance(text, str) and text.strip():
            events.append({"op": "raise", "id": f"P{next_id}", "text": text.strip()[:200],
                           "by": speaker, "turn": turn})
            next_id += 1
    for op, key in (("challenge", "challenges"), ("support", "supports")):
        for pid in data.get(key) or []:
            if pid in points:
                events.append({"op": op, "id": pid, "by": speaker, "turn": turn})
    return events
