"""Optional LLM narration. The desk works without any of this.

The narrator only rewrites the rule-based thesis into readable prose. It gets
the numbers as input and is told not to add facts; decisions never depend on
its output. Provider choice (``DESKFUND_LLM``):

* ``none`` (default): no narration
* ``ollama``: local model, ``OLLAMA_HOST`` (default http://localhost:11434), ``OLLAMA_MODEL`` (llama3.2:3b)
* ``anthropic``: needs ``ANTHROPIC_API_KEY``; model from ``DESKFUND_ANTHROPIC_MODEL``
* ``openai``: needs ``OPENAI_API_KEY``; model from ``DESKFUND_OPENAI_MODEL``
* ``auto``: Ollama if reachable, otherwise a cloud provider whose key is set, otherwise none
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

SYSTEM = (
    "You are an equity research writer on a paper-trading research desk. Rewrite the analyst notes "
    "into a 3-4 sentence thesis. Use only the numbers given. Do not add facts, targets or advice. "
    "End with the stance in capitals."
)


def _post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", **headers}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


@dataclass
class Narrator:
    provider: str
    model: str
    timeout: float = 60.0

    def narrate(self, notes: str) -> str | None:
        try:
            if self.provider == "ollama":
                host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
                out = _post(
                    f"{host}/api/chat",
                    {
                        "model": self.model,
                        "stream": False,
                        "options": {"temperature": 0.2},
                        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": notes}],
                    },
                    {},
                    self.timeout,
                )
                return out["message"]["content"].strip()
            if self.provider == "anthropic":
                out = _post(
                    "https://api.anthropic.com/v1/messages",
                    {
                        "model": self.model,
                        "max_tokens": 300,
                        "system": SYSTEM,
                        "messages": [{"role": "user", "content": notes}],
                    },
                    {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
                    self.timeout,
                )
                return "".join(b.get("text", "") for b in out["content"]).strip()
            if self.provider == "openai":
                out = _post(
                    "https://api.openai.com/v1/chat/completions",
                    {
                        "model": self.model,
                        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": notes}],
                    },
                    {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                    self.timeout,
                )
                return out["choices"][0]["message"]["content"].strip()
        except (OSError, KeyError, ValueError) as exc:
            log.warning("narration via %s failed: %s", self.provider, exc)
        return None


_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def unsupported_numbers(narrative: str, notes: str) -> list[str]:
    """Numbers in the narration that the source notes do not contain.

    A signed number (``-0.15``) must match with its sign; an unsigned one may
    match either way. Small local models sometimes flip signs or invent
    figures, so the desk flags them and the rule-based thesis stays authoritative.
    """
    signed = set(_NUM.findall(notes))
    bare = {n.lstrip("+-") for n in signed}
    out = []
    for n in _NUM.findall(narrative):
        if n[0] in "+-":
            ok = n in signed or (n[0] == "+" and n[1:] in signed)
        else:
            ok = n in bare
        if not ok and n not in out:
            out.append(n)
    return out


def checked_narration(narrator: Narrator, notes: str) -> str | None:
    text = narrator.narrate(notes)
    if not text:
        return None
    bad = unsupported_numbers(text, notes)
    if bad:
        text += f" [check: numbers not in the source notes: {', '.join(bad)}]"
    return text


def ollama_up(host: str | None = None) -> bool:
    host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=2):
            return True
    except OSError:
        return False


def make_narrator(choice: str | None = None) -> Narrator | None:
    choice = (choice or os.environ.get("DESKFUND_LLM", "none")).lower()
    if choice == "none":
        return None
    if choice in ("ollama", "auto") and (choice == "ollama" or ollama_up()):
        return Narrator("ollama", os.environ.get("OLLAMA_MODEL", "llama3.2:3b"))
    if choice in ("anthropic", "auto") and os.environ.get("ANTHROPIC_API_KEY"):
        return Narrator("anthropic", os.environ.get("DESKFUND_ANTHROPIC_MODEL", "claude-haiku-4-5"))
    if choice in ("openai", "auto") and os.environ.get("OPENAI_API_KEY"):
        return Narrator("openai", os.environ.get("DESKFUND_OPENAI_MODEL", "gpt-4o-mini"))
    if choice != "auto":
        log.warning("LLM provider '%s' requested but not available; continuing without narration", choice)
    return None
