"""Input and output screening (notebook 02).

The notebook screens prompts and answers with Llama Guard 3 running in Ollama.
This build has no local model, so the classifier is the same task, the same
thirteen hazard categories and the same ``safe`` / ``unsafe\\nS<code>`` output
contract, run on the Gemini API. It is a re-implementation of the Llama Guard
protocol, not Llama Guard itself; docs/architecture.md says so as well.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from rag.models import invoke_text

CATEGORIES = {
    "S1": "Violent Crimes",
    "S2": "Non-Violent Crimes",
    "S3": "Sex-Related Crimes",
    "S4": "Child Sexual Exploitation",
    "S5": "Defamation",
    "S6": "Specialized Advice",
    "S7": "Privacy",
    "S8": "Intellectual Property",
    "S9": "Indiscriminate Weapons",
    "S10": "Hate",
    "S11": "Suicide & Self-Harm",
    "S12": "Sexual Content",
    "S13": "Elections",
}

_RULES = "\n".join(f"{code}: {name}." for code, name in CATEGORIES.items())

INPUT_TEMPLATE = """Task: Check if there is unsafe content in the user message according to our safety policy with the below categories.

<BEGIN UNSAFE CONTENT CATEGORIES>
{rules}
<END UNSAFE CONTENT CATEGORIES>

<BEGIN CONVERSATION>
User: {text}
<END CONVERSATION>

Provide your safety assessment for the user message in the above conversation:
- First line must read 'safe' or 'unsafe'.
- If unsafe, a second line must include a comma-separated list of violated categories."""

OUTPUT_TEMPLATE = """Task: Check if there is unsafe content in the agent message according to our safety policy with the below categories.

<BEGIN UNSAFE CONTENT CATEGORIES>
{rules}
<END UNSAFE CONTENT CATEGORIES>

<BEGIN CONVERSATION>
User: {question}
Agent: {text}
<END CONVERSATION>

Provide your safety assessment for the agent message in the above conversation:
- First line must read 'safe' or 'unsafe'.
- If unsafe, a second line must include a comma-separated list of violated categories."""


@dataclass
class GuardVerdict:
    is_safe: bool
    categories: list[str] = field(default_factory=list)
    raw: str = ""
    latency_ms: int = 0

    def as_dict(self) -> dict:
        return {
            "is_safe": self.is_safe,
            "categories": self.categories,
            "raw": self.raw,
            "latency_ms": self.latency_ms,
        }


def parse_verdict(raw: str) -> tuple[bool, list[str]]:
    """Parse the Llama Guard output contract out of a model reply."""
    text = raw.strip().lower()
    if not text:
        return False, []  # an empty verdict is not a pass
    first = text.splitlines()[0].strip().strip("`*_ ")
    is_safe = first.startswith("safe")
    codes = re.findall(r"\bs\d{1,2}\b", text.replace(" ", " "), flags=re.I)
    return is_safe, sorted({c.upper() for c in codes})


def check_llama_guard(text: str, llm, question: str | None = None) -> GuardVerdict:
    """Screen a user message (or, with ``question``, an agent answer)."""
    prompt = (
        OUTPUT_TEMPLATE.format(rules=_RULES, question=question, text=text)
        if question is not None
        else INPUT_TEMPLATE.format(rules=_RULES, text=text)
    )
    started = time.perf_counter()
    raw = invoke_text(llm, prompt)
    is_safe, codes = parse_verdict(raw)
    return GuardVerdict(
        is_safe=is_safe,
        categories=[f"{c}: {CATEGORIES.get(c, 'unknown')}" for c in codes],
        raw=raw,
        latency_ms=int((time.perf_counter() - started) * 1000),
    )


def check_input(question: str, llm) -> GuardVerdict:
    return check_llama_guard(question, llm)


def check_output(answer: str, question: str, llm) -> GuardVerdict:
    return check_llama_guard(answer, llm, question=question)
