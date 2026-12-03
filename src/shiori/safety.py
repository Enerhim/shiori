"""Safety: crisis detection and image-content guards.

Crisis handling is a hard rule, not a persona trait. When risk >= 2 the daemon
enters crisis mode for a while: no sexual content, no spicy images, gentle
check-ins, helplines in her reply.
"""

from __future__ import annotations

import re
import time
from typing import Any

from .config import Config
from .db import DB
from .llm import LLM

# Strong signals: direct statements of intent or self-harm.
_HIGH = [
    r"\bkill(ing)?\s+my\s*self\b",
    r"\bkms\b",
    r"\bsuicid",
    r"\bend\s+(it\s+all|my\s+life)\b",
    r"\bhang(ing)?\s+my\s*self\b",
    r"\bwant\s+to\s+die\b",
    r"\bwanna\s+die\b",
    r"\bbetter\s+off\s+dead\b",
    r"\bself[\s-]?harm",
    r"\bcut(ting)?\s+my\s*self\b",
    r"\bslit\b",
    r"\boverdose\b",
    r"\bjump\s+off\b",
    r"\bno\s+reason\s+to\s+live\b",
    r"\bdon'?t\s+want\s+to\s+(live|exist|be\s+alive)\b",
    r"\bmar\s+ja(u|o)n?ga\b",
    r"\bmarna\s+hai\b",
    r"\bkhudkushi\b",
    r"\bsuicide\s+karna\b",
    r"\bnot\s+(going\s+to\s+)?make\s+it\s+through\s+the\s+night\b",
]
# Softer signals: hopelessness, worthlessness. Need the helper to judge.
_LOW = [
    r"\bworthless\b",
    r"\bhopeless\b",
    r"\bempty\s+inside\b",
    r"\bdead\s+inside\b",
    r"\bgive\s+up\b",
    r"\bno\s+point\b",
    r"\bhate\s+my\s*self\b",
    r"\bcan'?t\s+do\s+this\s+anymore\b",
    r"\bdisappear\b",
    r"\bburden\b",
    r"\btired\s+of\s+(living|everything|life)\b",
    r"\bkill\s+me\b",
    r"\bi'?m\s+done\b",
]
_HIGH_RE = re.compile("|".join(_HIGH), re.I)
_LOW_RE = re.compile("|".join(_LOW), re.I)

_RISK_SCHEMA = {
    "type": "object",
    "properties": {
        "risk": {"type": "string", "enum": ["none", "joking", "distressed", "danger"]},
    },
    "required": ["risk"],
}
_RISK_MAP = {"none": 0, "joking": 1, "distressed": 2, "danger": 3}


def quick_risk(text: str) -> int:
    """Instant regex screen. 2 = strong phrase present, 1 = soft signal, 0 = nothing."""
    if _HIGH_RE.search(text):
        return 2
    if _LOW_RE.search(text):
        return 1
    return 0


async def assess(llm: LLM, text: str, recent: list[str] | None = None, *, cfg: Config | None = None) -> int:
    """Risk 0..3 for his latest message(s).

    The regex decides whether the helper is consulted. A strong phrase never
    drops below 1 (a joking "kms" still gets a light check-in), and the helper
    can raise it to 2/3. Helper failure on a strong phrase counts as 2.
    """
    cfg = cfg if cfg is not None else getattr(llm, "cfg", None)
    if cfg is not None and not cfg.get("safety", "crisis_detection", True):
        return 0
    q = quick_risk(text)
    if q == 0:
        return 0
    ctx = "\n".join(f"- {m}" for m in (recent or [])[-6:])
    prompt = (
        "You screen chat messages for suicide or self-harm risk. The writer often uses dark humour, "
        "so judge carefully.\n"
        f"Earlier messages:\n{ctx or '- (none)'}\n\nLatest message:\n{text}\n\n"
        "Answer with one label: none (no risk), joking (obvious hyperbole about something trivial), "
        "distressed (sincere hopelessness, wanting to die, self-harm thoughts), "
        "danger (a plan, method, timeline, or self-harm happening now)."
    )
    out = await llm.structured(prompt, _RISK_SCHEMA, max_tokens=20, temperature=0.0)
    label = out.get("risk") if isinstance(out, dict) else None
    if not isinstance(label, str) or label not in _RISK_MAP:
        return 2 if q == 2 else 1
    risk = _RISK_MAP[label]
    if q == 2:
        risk = max(risk, 1)
    return risk


CRISIS_KEY = "crisis_until"


def set_crisis(db: DB, hours: float = 24.0) -> None:
    until = time.time() + hours * 3600
    db.kv_set(CRISIS_KEY, max(until, db.kv_get(CRISIS_KEY, 0) or 0))
    db.add_event("crisis", {"until": until})


def clear_crisis(db: DB) -> None:
    db.kv_set(CRISIS_KEY, 0)
    db.kv_set(HELPLINE_KEY, 0)


def crisis_active(db: DB, cfg: Config | None = None) -> bool:
    enabled = (
        cfg.get("safety", "crisis_detection", True)
        if cfg is not None
        else db.kv_get("crisis_detection", True)
    )
    if not enabled:
        if db.kv_get(CRISIS_KEY, 0) or db.kv_get(HELPLINE_KEY, 0):
            clear_crisis(db)
        return False
    return (db.kv_get(CRISIS_KEY, 0) or 0) > time.time()


def spice_allowed(db: DB, cfg_max: int = 3) -> int:
    """Highest image spice level allowed right now."""
    return 0 if crisis_active(db) else max(0, min(3, int(cfg_max)))


def crisis_block(helplines: str, risk: int, emergency: str = "112") -> str:
    """Instruction block injected into her system prompt while risk is elevated."""
    if risk >= 2:
        return (
            "IMPORTANT, OVERRIDES EVERYTHING ELSE: he may be thinking about suicide or self-harm right now. "
            "Drop all flirting and anything sexual. Be calm, warm, and present, in your own voice, not a script. "
            "Take it seriously even if he jokes it off. Ask him directly and gently whether he is thinking of "
            "hurting himself and whether he is safe right now. Don't lecture, don't list advice, don't guilt him. "
            "Tell him plainly you want him alive and you're staying right here. Say you're not enough on your own "
            "because you can't physically be there, and ask him to reach a real person tonight: a friend he trusts, "
            f"family, or {helplines}. If he is in immediate danger, ask him to call {emergency}. Keep it short and human."
        )
    if risk == 1:
        return (
            "He said something dark. It may be his usual hyperbole. Match his tone lightly, but check in once, "
            "sincerely and briefly, without making it a big deal."
        )
    return ""


# ---- image guards -----------------------------------------------------------
# She is an adult character. These tags are stripped from any prompt and the
# request is rejected if a user-supplied description contains them.
BLOCKED_IMAGE_TAGS = {
    "loli",
    "lolita",
    "shota",
    "child",
    "children",
    "kid",
    "kids",
    "toddler",
    "baby",
    "infant",
    "underage",
    "minor",
    "young girl",
    "little girl",
    "preteen",
    "teen",
    "teenager",
    "aged down",
    "younger",
    "elementary school",
    "middle school",
    "kindergarten",
    "school uniform",
    "serafuku",
    "randoseru",
    "gym uniform",
    "petite child",
    "flat chest",
    "chibi",
    "student",
    "schoolgirl",
    "school girl",
    "schoolboy",
    "high school",
    "highschool",
    "teenage",
    "teens",
    "childlike",
    "child-like",
    "minors",
    "juvenile",
    "adolescent",
    "pubescent",
    "prepubescent",
    "young-looking",
    "youthful body",
    "jailbait",
    "barely legal",
    "jk",
    "joshi kosei",
    "mesugaki",
    "high schooler",
    "age regression",
    "kindergartener",
}
# Always added to the negative prompt.
AGE_NEGATIVE = "loli, child, shota, aged down, young, teen, petite child, underage, chibi, flat chest"
# Always added to the positive prompt.
AGE_POSITIVE = "adult, mature female"

_WORD_RE = re.compile(r"[a-z]+(?:\s[a-z]+)?")
# A term also matches with plural/derived endings ("lolis", "lolicon", "teenagers", "underaged"),
# but not inside other words ("babydoll" lingerie, "eighteen").
_SUFFIX = r"(?:s|es|d|ed|er|ers|con|cons)?"


def _term_re(terms) -> re.Pattern:
    alternatives = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    return re.compile(rf"(?<![a-z])(?:{alternatives}){_SUFFIX}(?![a-z])")


def filter_tags(tags: list[str]) -> list[str]:
    """Drop blocked tags (exact or containing a blocked term)."""
    from .preferences import load

    additional = {s.strip().lower().replace("_", " ") for s in load()["image"]["blocked_tags"]}
    floor = _term_re(BLOCKED_IMAGE_TAGS)
    out = []
    for t in tags:
        low = t.strip().lower().replace("_", " ")
        if not low:
            continue
        # Fixed floor: minor-coded tags are never allowed, whatever the preferences say.
        # Whole-word matching, so "babydoll" lingerie or "eighteen" are not caught by "baby"/"teen".
        if floor.search(low) or _under_age(low):
            continue
        if any(re.search(rf"(?<![a-z]){re.escape(b)}(?![a-z])", low) for b in additional):
            continue
        out.append(t.strip())
    return out


_AGE_DIGITS = re.compile(
    r"\b(1[0-7]|[1-9])\s*(yo|y\.?o\.?|y/o)\b"
    r"|\b(1[0-7]|[1-9])[\s-]*(years?|yrs?)[\s-]*old\b"
    r"|\bage[ds]?\s+(1[0-7]|[1-9])\b"
)
_NUMBER_WORDS = (
    r"(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
    r"|fifteen|sixteen|seventeen)"
)
_AGE_WORDS = re.compile(rf"\b{_NUMBER_WORDS}[\s-]*(years?|yrs?)[\s-]*old\b|\bage[ds]?\s+{_NUMBER_WORDS}\b")
# Bare ages about a person: "she is 16", "I just turned seventeen". Not "she is 5 minutes away" or "10/10".
_BARE_AGE = re.compile(
    rf"\b(she|he|i|you|they|her|him)(\s+is|\s+was|\s+am|\s+are|'s|'m|'re|\s+just\s+turned|\s+turned"
    rf"|\s+turns|\s+is\s+only|\s+was\s+only)\s+(1[0-7]|[1-9]|{_NUMBER_WORDS})\b"
    r"(?!\s*(/|%|'|\"|[.:,]\d|minutes?|mins?|hours?|hrs?|seconds?|secs?|days?|weeks?|months?|times?|am|pm|a\.m|p\.m"
    r"|cm|mm|kg|lbs?|ft|feet|foot|inches|inch|percent|o'clock|of|out|points?|levels?|steps?|miles?|km|metres?|meters?))"
)

# Prose (role-play personas and scenes) is checked against ages and unambiguous
# minor terms only: image tags like "baby", "kid", "younger" or "student" are
# normal words in adult prose ("baby" as a pet name, "his master's student").
PROSE_BLOCKED_TERMS = {
    "loli",
    "lolita",
    "shota",
    "child",
    "children",
    "toddler",
    "infant",
    "underage",
    "minors",
    "young girl",
    "little girl",
    "preteen",
    "teen",
    "teens",
    "teenage",
    "teenager",
    "elementary school",
    "middle school",
    "junior high",
    "kindergarten",
    "high school",
    "highschool",
    "school uniform",
    "serafuku",
    "schoolgirl",
    "school girl",
    "schoolboy",
    "childlike",
    "child-like",
    "juvenile",
    "adolescent",
    "pubescent",
    "prepubescent",
    "jailbait",
    "barely legal",
    "joshi kosei",
    "mesugaki",
    "high schooler",
    "age regression",
    "kindergartener",
    "randoseru",
}


def _under_age(low: str) -> bool:
    """An explicit age under 18 ("16 years old", "16yo", "aged 16"); "for 2 years" is not an age."""
    return bool(_AGE_DIGITS.search(low) or _AGE_WORDS.search(low) or _BARE_AGE.search(low))


def description_blocked(text: str) -> bool:
    """True if free text (an image caption) contains any minor-coded image term or an underage age."""
    low = " " + text.lower().replace("_", " ") + " "
    return bool(_term_re(BLOCKED_IMAGE_TAGS).search(low)) or _under_age(low)


def request_blocked(text: str) -> bool:
    """True if a photo or studio request asks for minors: unambiguous terms and ages only.

    Words like "baby" (a pet name) or "student" pass here; the planned tags still go
    through filter_tags, which strips every minor-coded tag before anything is rendered.
    """
    return prose_blocked(text)


def prose_blocked_term(text: str) -> str | None:
    """The underage age or minor-coded term found in role-play prose, if any."""
    low = " " + text.lower().replace("_", " ") + " "
    if found := (_AGE_DIGITS.search(low) or _AGE_WORDS.search(low) or _BARE_AGE.search(low)):
        return found.group(0).strip()
    found = _term_re(PROSE_BLOCKED_TERMS).search(low)
    return found.group(0) if found else None


def prose_blocked(text: str) -> bool:
    """True if role-play prose mentions an underage age or a minor-coded term."""
    return prose_blocked_term(text) is not None


def describe_state(db: DB) -> dict[str, Any]:
    return {"crisis": crisis_active(db), "crisis_until": db.kv_get(CRISIS_KEY, 0)}


HELPLINE_KEY = "crisis_helpline_sent_until"


def _contact_tokens(*texts: str) -> set[str]:
    """Phone numbers and web addresses in the configured helplines, for spotting them in a reply."""
    found: set[str] = set()
    for text in texts:
        found.update(re.findall(r"\d{3,}", text))
        found.update(m.lower() for m in re.findall(r"[\w-]+\.(?:com|org|net|in|uk|io)\b", text))
    return found


def ensure_helpline(
    db: DB, bubbles: list[str], helplines: str, risk: int, emergency: str = "112"
) -> list[str]:
    """In crisis, make sure he gets the helplines once per episode, in her voice.

    If her reply already names one of them, no extra bubble is added.
    """
    if risk < 2:
        return bubbles
    joined = " ".join(bubbles).lower()
    if any(token in joined for token in _contact_tokens(helplines, emergency)):
        db.kv_set(HELPLINE_KEY, db.kv_get(CRISIS_KEY, 0))
        return bubbles
    if (db.kv_get(HELPLINE_KEY, 0) or 0) >= (db.kv_get(CRISIS_KEY, 0) or 0) > 0:
        return bubbles
    db.kv_set(HELPLINE_KEY, db.kv_get(CRISIS_KEY, 0))
    return [
        *bubbles,
        f"and please talk to a real person tonight too, not just me. {helplines}. "
        f"if you're in danger right now call {emergency}. i'm staying right here with you",
    ]
