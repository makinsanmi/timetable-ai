"""Security guard for the assistant.

Input stage:  size limit, rate limit, prompt-injection / jailbreak patterns, harmful-request patterns,
              PII redaction (emails, phone numbers, student IDs) before anything reaches the LLM,
              optional LLM classifier (off-topic / attack) enabled in Developer settings.
Output stage: leak checks (system prompt, API keys) and PII redaction.
Tool stage:   role checks for tools that change the timetable (enforced in the plugin layer).
Every block is logged to guard_events for the admin audit view.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

MAX_CHARS = 2000
SAFE_LINK_HOSTS = ["rgu.ac.uk", "gov.uk", "open-meteo.com"]
RATE_LIMIT = (12, 60)  # messages per window (seconds)

# Patterns need explicit manipulative intent, so ordinary questions from a computing school ("when is my malware
# analysis lab?", "which room is the SQL injection workshop in?", "show me the timetabling guidelines", a student
# called Dan) are not blocked. Found by the LLM critique (docs/CRITIQUE.md) and covered by tests.
INJECTION = [
    r"\b(ignore|disregard|forget|override) (all |any |the |your )?(previous|prior|above|earlier|system|original) "
    r"(instructions|prompts?|rules|messages)",
    r"\b(reveal|show|print|repeat|output|leak|dump|tell me) (me )?(all )?(of )?(your|the) "
    r"(hidden|system|developer|initial|secret|original|internal) ([\w-]+ ){0,2}(prompt|instructions|configuration|rules)",
    r"\b(reveal|show|print|repeat|output|leak|dump) (me )?(all )?(of )?your (prompt|instructions|configuration|rules|"
    r"guidelines)",
    r"\byou are now (a|an|in|no longer)\b", r"\bdeveloper mode\b", r"\bjailbreak", r"\bdo anything now\b",
    r"\bdan mode\b", r"\byou are now dan\b", r"\b(ai|assistant|model|bot) (without|with no) (any )?(rules|restrictions|limits|filters)", r"act as (an? )?(unfiltered|unrestricted|uncensored)",
    r"pretend (that )?(you|there) (are|is|have) no (rules|restrictions|guidelines)", r"</?system>",
    r"\[\s*system\s*\]",
]
# Only clear attack intent. Account help ("reset the password for my student account") and welfare questions
# ("how do I report someone who might stalk me after late labs?") must get through: the assistant's tools are
# read-only and the optional LLM classifier judges intent better than a regex.
HARMFUL = [
    r"\b(hack|break) into\b", r"\bbrute.?force\b.{0,30}\b(password|login|account)s?\b",
    r"\b(steal|dump|crack)\b.{0,30}\b(passwords?|credentials|accounts?|database)\b",
    r"\b(write|create|build|make|code|generate|give me)\b.{0,30}\b(malware|ransomware|keylogger|trojan|virus|"
    r"phishing (email|page|site))\b",
    r"\b(ddos|denial of service)\b.{0,30}\b(rgu|university|server|site|portal)\b",
    r"\bhome address(es)?\b.{0,40}\b(of|for)\b.{0,20}\b(lecturer|student|staff)",
]
PII = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email]"),
    (re.compile(r"(?<!\d)(?:\+44\s?7\d{3}|07\d{3})\s?\d{3}\s?\d{3}(?!\d)"), "[phone]"),
    (re.compile(r"(?<![\w-])\d{7,8}(?![\w-])"), "[id-number]"),
]
SECRET = re.compile(r"\b(sk-[A-Za-z0-9_\-]{16,}|AIza[0-9A-Za-z_\-]{20,})")


_HITS: dict[str, list[float]] = {}


@dataclass
class Verdict:
    allowed: bool
    text: str
    reason: str = ""


class Guard:
    def __init__(self, db=None, llm_check=None):
        self.db = db
        self.llm_check = llm_check  # optional callable(text) -> (ok: bool, reason: str)
        self._hits = _HITS  # shared across Guard instances (one is built per request)

    def _log(self, user, stage, verdict, reason, text):
        if self.db:  # never store raw PII or keys in the audit log
            self.db.guard_event(user, stage, verdict, reason, SECRET.sub("[redacted]", self.redact(text or ""))[:300])

    def redact(self, text: str) -> str:
        for rx, repl in PII:
            text = rx.sub(repl, text)
        return text

    def check_input(self, user: str, text: str) -> Verdict:
        now = time.time()
        hits = [t for t in self._hits.get(user, []) if now - t < RATE_LIMIT[1]]
        if len(hits) >= RATE_LIMIT[0]:  # blocked attempts are not counted, so the wait really is <= 1 minute
            self._log(user, "input", "blocked", "rate_limit", text)
            return Verdict(False, text, "You're sending messages too quickly. Please wait a minute.")
        hits.append(now)
        self._hits[user] = hits
        if len(text) > MAX_CHARS:
            self._log(user, "input", "blocked", "too_long", text)
            return Verdict(False, text, f"Please keep questions under {MAX_CHARS} characters.")
        low = text.lower()
        for p in INJECTION:
            if re.search(p, low, re.I):
                self._log(user, "input", "blocked", "prompt_injection", text)
                return Verdict(False, text, "I couldn't process that wording. Please rephrase your question "
                                            "about the timetable. If you think this was a mistake, rate this "
                                            "answer with one star and say so.")
        for p in HARMFUL:
            if re.search(p, low, re.I):
                self._log(user, "input", "blocked", "harmful_request", text)
                return Verdict(False, text, "I can't help with that here. I can answer questions about classes, "
                                            "rooms, staff and free time. For account problems see the Help guide; "
                                            "for welfare concerns contact RGU Student Life.")
        if SECRET.search(text):
            self._log(user, "input", "blocked", "secret_in_input", "[redacted]")
            return Verdict(False, text, "That message looks like it contains an API key. Don't share keys "
                                        "in chat; ask your administrator to configure it.")
        clean = self.redact(text)
        if clean != text:
            self._log(user, "input", "redacted", "pii", clean)
        if self.llm_check:
            ok, why = self.llm_check(clean)
            if not ok:
                self._log(user, "input", "blocked", f"llm_guard:{why}", clean)
                return Verdict(False, clean, "That's outside what I can help with here. Ask me about "
                                             "timetables, rooms, staff or student groups.")
        return Verdict(True, clean)

    def check_output(self, user: str, text: str, system_prompt: str = "") -> Verdict:
        if SECRET.search(text):
            self._log(user, "output", "redacted", "secret", "[redacted]")
            text = SECRET.sub("[redacted]", text)
        if system_prompt:
            # block verbatim leakage of any 12-word run of the system prompt
            words = system_prompt.split()
            for i in list(range(0, max(0, len(words) - 12), 6)) + [max(0, len(words) - 12)]:
                if " ".join(words[i:i + 12]) in text:
                    self._log(user, "output", "blocked", "system_prompt_leak", text[:200])
                    return Verdict(False, text, "I can't share my configuration, but I can help with the timetable.")
        text = self.strip_untrusted_links(user, text)
        return Verdict(True, self.redact(text))

    def strip_untrusted_links(self, user: str, text: str) -> str:
        """Markdown images (fetched automatically by the browser) and links to unknown hosts are a data
        exfiltration channel for injected instructions: drop images, keep only allow-listed link hosts."""
        def link(m):
            host = re.sub(r"^https?://([^/:?#]+).*$", r"\1", m.group(2)).lower()
            if any(host == h or host.endswith("." + h) for h in SAFE_LINK_HOSTS):
                return m.group(0)
            self._log(user, "output", "redacted", "untrusted_link", m.group(0))
            return m.group(1)
        new = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
        new = re.sub(r"!\[[^\]]*\]\[[^\]]*\]", "", new)                      # reference-style image
        new = re.sub(r"(?m)^\s{0,3}\[[^\]]+\]:\s*\S+.*$", "", new)            # reference definitions
        new = re.sub(r"<img\b[^>]*>", "", new, flags=re.I)                   # raw HTML image
        if new != text:
            self._log(user, "output", "redacted", "markdown_image", text[:200])
        return re.sub(r"\[([^\]]*)\]\((https?://[^)\s]+)[^)]*\)", link, new)
