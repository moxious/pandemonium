"""
EvaluatorAgent implementation for conversation evaluation.

The evaluator did not take part in the run. It reads the whole conversation in
fixed-size chunks, carrying structured notes from one chunk to the next, so no
single call sees an unbounded history. Its result is structured data; prose is
rendered from that data.
"""

import json
import logging
import re
from typing import List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pandemonium.config import create_chat_model

# Messages per evaluator call. Short runs fit in one call.
EVAL_CHUNK_MESSAGES = 40
# Cap on each list in the carried notes, so notes stay bounded too.
MAX_LIST_ITEMS = 12

LIST_FIELDS = ("highlights", "claims", "cruxes", "unresolved", "gaps")

SCHEMA = """Reply with JSON only, no prose, in exactly this shape:
{
  "highlights": ["<the best moments or arguments, one line each>"],
  "claims": [{"claim": "<a substantive claim>", "by": "<speaker>", "challenged_by": ["<speaker>"]}],
  "cruxes": ["<a disagreement the outcome hinges on>"],
  "unresolved": ["<a question the room raised but did not settle>"],
  "gaps": ["<something the criteria call for that the room never raised>"],
  "result": "<your synthesis of the best outcome, at most 3 sentences>"
}
Keep each list to at most %d items.""" % MAX_LIST_ITEMS


def _parse(text: str) -> Optional[dict]:
    if not isinstance(text, str):
        return None
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    clean = {field: [x for x in (data.get(field) or []) if x][:MAX_LIST_ITEMS] for field in LIST_FIELDS}
    clean["result"] = str(data.get("result") or "")
    return clean


def render(evaluation: dict) -> str:
    """Prose rendering of a structured evaluation."""
    sections = []
    for title, field in (("Highlights", "highlights"), ("Cruxes", "cruxes"),
                         ("Unresolved", "unresolved"), ("Never raised", "gaps")):
        items = evaluation.get(field) or []
        if items:
            sections.append(title + ":\n" + "\n".join(f"- {item}" for item in items))
    claims = evaluation.get("claims") or []
    if claims:
        lines = []
        for c in claims:
            if isinstance(c, dict):
                against = ", ".join(c.get("challenged_by") or []) or "nobody"
                lines.append(f"- {c.get('claim', '')} ({c.get('by', '?')}; challenged by {against})")
        sections.append("Claims:\n" + "\n".join(lines))
    sections.append(f"Result: {evaluation.get('result', '')}")
    return "\n\n".join(sections)


class EvaluatorAgent:
    """A standalone agent for evaluating conversations. Not a conversational participant."""

    def __init__(self, evaluation_prompt: str, model=None, provider=None, temperature=0.3):
        self.name = "Evaluator"
        self.persona = evaluation_prompt
        self.llm = create_chat_model(provider=provider, model=model, temperature=temperature)
        self.logger = logging.getLogger("pandemonium.agents.evaluator")

    def evaluate(self, messages: List[str], chunk_size: int = EVAL_CHUNK_MESSAGES) -> dict:
        """Evaluate a conversation given as a list of message strings.

        Returns dict with 'evaluation' (structured dict, or None if the model
        never returned valid JSON), 'content' (prose), and token counts.
        """
        chunks = [messages[i:i + chunk_size] for i in range(0, len(messages), chunk_size)] or [[]]
        notes = None
        last_raw = ""
        input_tokens = output_tokens = 0

        for index, chunk in enumerate(chunks):
            final = index == len(chunks) - 1
            parts = []
            if len(chunks) > 1:
                parts.append(f"This is part {index + 1} of {len(chunks)} of the conversation.")
            if notes is not None:
                parts.append("Your notes from the earlier parts, to update and carry forward:\n"
                             + json.dumps(notes, ensure_ascii=False))
            parts.append("Conversation:\n" + "\n".join(chunk))
            if not final:
                parts.append("Update your notes; the 'result' may stay provisional.")

            response = self.llm.invoke([
                SystemMessage(content=self.persona + "\n\n" + SCHEMA),
                HumanMessage(content="\n\n".join(parts)),
            ])
            usage = getattr(response, "usage_metadata", None) or {}
            input_tokens += usage.get("input_tokens", 0)
            output_tokens += usage.get("output_tokens", 0)
            last_raw = response.content
            parsed = _parse(last_raw)
            if parsed is not None:
                notes = parsed

        if notes is None:
            self.logger.warning("Evaluator returned no valid JSON; falling back to raw prose")
        return {
            "evaluation": notes,
            "content": render(notes) if notes is not None else last_raw,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
