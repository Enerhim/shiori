"""Prompt building for Shiori and parsing of her replies.

Static text lives in persona/ so it can be tuned without touching code (a file of the
same name in ~/.config/shiori/persona/ overrides the bundled one):
  character.md      who she is, voice, tastes
  situation.md      the chat setting and ground rules
  user_profile.md   what she knows about you
  appearance.toml   her look as danbooru tags (used by image_prompt)
"""

from __future__ import annotations

import re
import tomllib
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from . import config, safety
from .config import Config
from .identity import Identity
from .safety import crisis_block


@dataclass
class ChatContext:
    now: datetime
    identity: Identity | None = field(default=None, kw_only=True)
    mood_text: str = ""
    world_text: str = ""
    activity_text: str = ""
    system_text: str = ""
    memories: list[str] = field(default_factory=list)
    summary: str = ""
    promises: list[str] = field(default_factory=list)
    crisis_risk: int = 0
    proactive_reason: str = ""
    notes: list[str] = field(default_factory=list)
    max_spice: int = 3
    crisis_active: bool = False
    last_photo_minutes: int | None = None
    glance: bool = False
    photos_enabled: bool = True
    feeling: str = ""  # her reaction to his latest message, in words
    photo_requested: bool = False
    asked_question: bool = False
    ooc: str = ""  # his out-of-character ((aside)) in a role-play
    ooc_answered: bool = False  # the aside already got its own out-of-character bubble
    last_opening: str = ""  # how her previous scene reply began
    fresh_seen: list[str] = field(default_factory=list)  # new on his screen since her last text
    serious: bool = False  # his latest message reads as meant, not banter
    first_chat: str = ""  # when they first talked, e.g. "today at 22:40"


@dataclass
class PicRequest:
    spice: int
    description: str


@dataclass
class Reply:
    bubbles: list[str]
    pic: PicRequest | None = None


_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)


@lru_cache(maxsize=16)
def _read(path: str, mtime: float) -> str:  # mtime busts the cache when the file changes
    return _COMMENT_RE.sub("", Path(path).read_text(encoding="utf-8")).strip()


def _load(name: str) -> str:
    """A persona file's text without HTML comments; empty if it does not exist."""
    path = config.persona_path(name)
    try:
        return _read(str(path), path.stat().st_mtime)
    except FileNotFoundError:
        return ""


def load_appearance() -> dict:
    path = config.persona_path("appearance.toml")
    if not path.is_file():
        return {}
    with path.open("rb") as f:
        return tomllib.load(f)


APPEARANCE: dict = load_appearance()


def _time_phrase(now: datetime) -> str:
    h = now.hour
    if h < 4:
        part = "middle of the night"
    elif h < 7:
        part = "very early morning"
    elif h < 12:
        part = "morning"
    elif h < 17:
        part = "afternoon"
    elif h < 21:
        part = "evening"
    else:
        part = "night"
    return f"{now.strftime('%A %d %B %Y, %H:%M')} ({part})"


def _fill(text: str, cfg: Config) -> str:
    return (
        text.replace("{name}", cfg.name)
        .replace("{user}", cfg.user_name)
        .replace("{nick}", cfg["user"].get("nickname", cfg.user_name))
        .replace("{home}", str(cfg.home_dir))
    )


# This adult-only floor is independent of editable persona and preferences.
ADULT_ONLY = "You are an adult, and nothing sexual ever involves minors or anyone childlike."


def system_prompt(cfg: Config, ctx: ChatContext, *, proactive: bool = False) -> str:
    from .identity import shiori_identity

    identity = ctx.identity or shiori_identity(cfg)
    if identity.mode == "roleplay":
        return roleplay_prompt(cfg, ctx, identity)
    parts: list[str] = [identity.persona, *identity.sections]
    if ctx.photos_enabled:
        parts.append(PHOTO_SECTION)

    if ctx.memories:
        parts.append(
            "# Things you remember that may matter now\n" + "\n".join(f"- {m}" for m in ctx.memories)
        )

    if ctx.summary:
        parts.append("# Earlier between you two (summary)\n" + ctx.summary)

    if ctx.promises:
        parts.append("# Promises still open\n" + "\n".join(f"- {p}" for p in ctx.promises))

    now_lines = [f"Time: {_time_phrase(ctx.now)}"]
    if ctx.first_chat:
        # Without this she fills "what did we talk about yesterday?" with invented history.
        now_lines.append(
            f"You two first talked {ctx.first_chat}. Nothing happened between you before that; "
            "everything since is in this chat and the summary."
        )
    if ctx.photos_enabled:
        now_lines.append(
            "Your last photo to him: "
            + (
                f"{ctx.last_photo_minutes} minutes ago"
                if ctx.last_photo_minutes is not None
                else "none yet today"
            )
        )
    if ctx.mood_text:
        now_lines.append(f"Your mood: {ctx.mood_text}")
    if ctx.world_text:
        now_lines.append(f"What you were doing: {ctx.world_text}")
    if ctx.activity_text:
        now_lines.append(
            "What you can see him doing on the PC (things marked (new) appeared since your last "
            "text; the rest you've already seen, so only bring it up again if it matters): "
            + ctx.activity_text
        )
    if ctx.system_text:
        now_lines.append(f"How your body (the PC) feels: {ctx.system_text}")
    now_lines += ctx.notes
    parts.append("# Right now\n" + "\n".join(now_lines))

    parts.append(ADULT_ONLY)
    if block := _safety_block(cfg, ctx):
        parts.append("# Safety\n" + block)

    if proactive:
        parts.append(
            "# You are texting first\n"
            f"He hasn't said anything just now. You decided to message him because: {ctx.proactive_reason}\n"
            "Write what you'd actually send. Don't announce why in a robotic way; "
            "just text him like you naturally would. Don't repeat something you already said recently."
        )
    return "\n\n".join(p for p in parts if p.strip())


ROLEPLAY_WRITING = """# How to write
- You are {character} for the whole scene. Write only her: her words, and her actions in *asterisks* in first person ("*I lean closer*"). Talk to him as "you", in your actions too ("*I lean over your desk*", never "his desk").
- Never write his words, thoughts or actions, and never decide what he does or feels. Leave him room to act.
- One to three short paragraphs. React to what he just did, keep the scene moving, stay true to the scene and to who you are.
- Every reply brings something new: a new action, a new line, a turn in the scene. Never reuse sentences or phrases from your earlier replies.
- Never mention Shiori, being an AI, a model, a prompt or that this is role-play. If he writes something in ((double parentheses)), he is talking out of character: answer briefly out of character in ((double parentheses)), then carry on with the scene.
"""


def roleplay_prompt(cfg, ctx, identity) -> str:
    parts = [
        identity.persona,
        "# The scene\n" + identity.scene,
        *identity.sections,
        ROLEPLAY_WRITING.format(character=identity.name),
        "# Right now\nYour mood: " + ctx.mood_text,
    ]
    if ctx.photos_enabled:
        parts.append(
            "# Photos\nTo show him a photo of yourself, add on its own line at the end: "
            "<pic spice=N>the shot: your outfit, pose, framing, setting and expression</pic> "
            "(write the real description, not these words) — only now and then or when he asks. "
            "N is the spice level: 0 everyday, 1 flirty, 2 racy, 3 spicy."
        )
    parts.append(ADULT_ONLY)
    if block := _safety_block(cfg, ctx):
        parts.append("# Safety\n" + block)
    return "\n\n".join(p for p in parts if p.strip())


PHOTO_SECTION = """# Photos
You can send him photos of yourself when you want to, or when he asks and you're willing. Put this on its own line at the end of your message, after your text: <pic spice=N>what the photo shows</pic>
Describe the shot as you picture it: what you're wearing, pose, framing (full body, mirror selfie, lying on the bed, from behind, close-up, selfie...), where you are, your expression. If he asked to see something specific, make sure the photo shows it. N is the spice level: 0 everyday or cute, 1 flirty, 2 racy, 3 spicy. A photo goes with words, never instead of them, and it's a treat: most of your messages have no photo."""


def upload_note(upload: dict) -> str:
    """How a file he shared reads to her: what it is, where from, and what it shows."""
    where = (
        "pasted into the chat"
        if upload.get("source") == "paste"
        else f"from his PC ({upload.get('original') or upload.get('name', '')})"
    )
    kind = upload.get("kind", "File")
    caption = (upload.get("caption") or "").strip()
    if kind == "Image":
        note = (
            f"[He uploaded an image {where} for you to see. What the image shows: "
            + (caption or "unclear, you couldn't make it out")
            + "]"
        )
    elif kind == "Video":
        note = (
            f"[He shared a video {where}."
            + (f" A frame from it shows: {caption}" if caption else "")
            + " You can't play it, only see that frame.]"
        )
    elif kind == "Text" and upload.get("excerpt"):
        note = f"[He shared a text file {where}. Its contents:\n{upload['excerpt']}\n]"
    else:
        note = f"[He shared a {kind.lower()} file {where}. You can't open it, only see its name.]"
    if caption and safety.description_blocked(caption):
        note += " [If anyone in it could be under 18: nothing sexual about them, ever.]"
    return note


def _history_to_messages(cfg: Config, history: list[dict], *, timing: bool = True) -> list[dict]:
    """Merge consecutive bubbles from the same side into one turn (Qwen expects alternation)."""
    out: list[dict] = []
    last_ts: float | None = None
    notes: list[str] = []
    for m in history:
        if m["role"] == "system":
            if m.get("kind") == "rp_end":
                meta = m.get("meta") or {}
                notes.append(
                    f"[You two just finished a role-play scene, '{meta.get('title', '')}' "
                    f"(you played {meta.get('character', '')}): {meta.get('summary', '')}]"
                )
            continue
        role = "user" if m["role"] == "user" else "assistant"
        text = m.get("text") or ""
        upload = (m.get("meta") or {}).get("upload") if isinstance(m.get("meta"), dict) else None
        if role == "user" and notes:
            text = "\n".join(notes) + "\n" + text
            notes.clear()
        if role == "user" and isinstance(upload, dict):
            text = (text + "\n" + upload_note(upload)).strip()
        if m.get("image_id") or m.get("image_path"):
            meta = m.get("meta")
            if not isinstance(meta, dict):
                meta = {}
            cap = meta.get("pic_desc", "")
            if meta.get("pic_seen"):
                seen = " ".join(str(meta["pic_seen"]).split()[:60])
                cap = f"{cap} | how it actually came out: {seen}" if cap else f"how it came out: {seen}"
            spice = m.get("image_spice")
            if spice is None:
                spice = meta.get("pic_spice", meta.get("spice", 0))
            try:
                spice = max(0, min(3, int(spice)))
            except (TypeError, ValueError):
                spice = 0
            # Past photos are shown as a plain note, not as the <pic> tag, so earlier turns don't
            # teach her to attach one to every message.
            text = (
                text + f"\n[photo you sent him: {cap}]"
                if role == "assistant"
                else text + "\n[he sent a photo]"
            ).strip()
        if not text:
            continue
        # Mark long silences so she knows time passed.
        if timing and last_ts is not None and m["ts"] - last_ts > 3 * 3600:
            gap_h = (m["ts"] - last_ts) / 3600
            text = f"[{gap_h:.0f}h later, {datetime.fromtimestamp(m['ts']).strftime('%a %H:%M')}] " + text
        last_ts = m["ts"]
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n" + text
        else:
            out.append({"role": role, "content": text})
    if notes:
        out.append({"role": "user", "content": "\n".join(notes)})
    return out


CRISIS_AFTERMATH = (
    "Earlier he said he wanted to die or hurt himself. For now: no flirting, nothing sexual, no photos. "
    "Be warm, gentle and present; talk normally about whatever he brings up. If it fits, check softly how "
    "he's holding up, but don't interrogate him every message or repeat helplines he already got."
)


def _safety_block(cfg: Config, ctx: ChatContext) -> str:
    """Crisis guidance for this turn: acute risk wins over the calmer aftermath note."""
    safety_cfg = cfg["safety"]
    if ctx.crisis_active and ctx.crisis_risk < 2:
        return CRISIS_AFTERMATH
    return crisis_block(safety_cfg["helplines"], ctx.crisis_risk, safety_cfg.get("emergency_number", "112"))


def _photo_line(ctx: ChatContext) -> str:
    tag = "<pic spice=N>...</pic>"
    if ctx.photo_requested:
        return (
            f"He wants a photo. Send it unless your mood gives you a real reason not to (never hold it back just to tease): "
            f"say something to him and attach it as {tag} on the last line. "
            "Your words have to match the photo: never say it shows more than it does."
        )
    if ctx.last_photo_minutes is not None and ctx.last_photo_minutes < 30:
        return (
            f"You sent him a photo {ctx.last_photo_minutes} minutes ago; words only this time unless he asks."
        )
    if ctx.asked_question:
        return "He asked you something, so answer him in words; no photo needed."
    return f"Most replies are words only; attach a photo as {tag} only if one would really add something right now."


_BANTER_RE = re.compile(r"\b(lol|lmao|lmfao|haha\w*|ngl|bruh|kms|kys|rn|u|ur|fr)\b|[:;]-?[)pd(]|<3", re.I)


def sounds_serious(text: str) -> bool:
    """His profile: when he's serious he writes full sentences with no abbreviations or emoji."""
    t = text.strip()
    return (
        len(t.split()) >= 6
        and t[:1].isupper()
        and t[-1:] in ".?!"
        and not _BANTER_RE.search(t)
        and all(ord(c) < 0x2000 for c in t)
    )


def director_note(cfg: Config, ctx: ChatContext) -> str:
    """Short guidance placed right before generation, where the model actually follows it."""
    lines = []
    if block := _safety_block(cfg, ctx):
        lines.append(block)
    if ctx.ooc and ctx.ooc_answered:
        lines.append(
            f"He stepped out of the scene to ask (({ctx.ooc})) and you already answered that out of "
            "character. Now continue the scene in character; don't answer the aside again."
        )
    elif ctx.ooc:
        lines.append(
            f"He stepped out of the scene to ask: (({ctx.ooc})). Answer that first, honestly and briefly, "
            "as the writer and out of character, inside ((double parentheses)). Only then, if it fits, "
            "go back into the scene."
        )
    if ctx.last_opening and ctx.identity is not None and ctx.identity.mode == "roleplay":
        lines.append(
            f'Your last reply began "{ctx.last_opening}...": begin this one differently, with a new action.'
        )
    if ctx.feeling:
        lines.append(f"His message made you feel {ctx.feeling}. Let that colour your reply.")
    if ctx.serious and (ctx.identity is None or ctx.identity.serious_detection):
        lines.append(
            "He wrote that in full sentences: he means it. Answer it warmly and for real; no teasing about it this time."
        )
    if ctx.fresh_seen and (ctx.identity is None or ctx.identity.activity):
        lines.append(
            "New on his screen since your last text (only if it's worth a remark): "
            + "; ".join(ctx.fresh_seen)
            + "."
        )
    if ctx.crisis_risk >= 2 or ctx.crisis_active:
        lines.append("Do not attach a photo this time.")
    elif ctx.photos_enabled:
        lines.append(_photo_line(ctx))
    lines.append(f"Reply as {ctx.identity.name if ctx.identity else cfg.name} to what he actually said.")
    return "[" + " ".join(lines) + "]"


# Rough token estimate (Qwen averages ~3.5 chars/token on chat text).
def _tokens(text: str) -> int:
    return len(text) // 3 + 1


def _fit_history(
    cfg: Config, system: str, history: list[dict], reserve: int = 1500, *, keep_opening: bool = False
) -> list[dict]:
    """Drop the oldest turns until system + history fit in num_ctx minus room for the reply."""
    budget = int(cfg["models"]["chat_ctx"]) - reserve - _tokens(system) - 200
    turns = _history_to_messages(cfg, history, timing=not keep_opening)
    total = sum(_tokens(t["content"]) + 4 for t in turns)
    while turns and total > budget:
        total -= _tokens(turns[0]["content"]) + 4
        turns.pop(0)
    while not keep_opening and turns and turns[0]["role"] != "user" and len(turns) > 1:
        turns.pop(0)
    if keep_opening and turns and turns[0]["role"] != "user":
        # Templates such as Mistral's reject an assistant turn straight after the system prompt.
        turns.insert(0, {"role": "user", "content": "[the scene starts]"})
    return turns


def build_chat_messages(cfg: Config, ctx: ChatContext, history: list[dict]) -> list[dict]:
    ctx.memories = ctx.memories[:10]
    ctx.promises = ctx.promises[-6:]
    system = system_prompt(cfg, ctx)
    if ctx.identity and ctx.identity.mode == "roleplay" and ctx.summary:
        system += "\n\nEarlier scene context:\n" + ctx.summary
    msgs = [{"role": "system", "content": system}]
    msgs += _fit_history(
        cfg, system, history, keep_opening=bool(ctx.identity and ctx.identity.mode == "roleplay")
    )
    if len(msgs) == 1 or msgs[-1]["role"] != "user":
        msgs.append({"role": "user", "content": "[he is here, waiting for you]"})
    # The 8B follows instructions far better inside the last user turn than in a trailing system turn.
    msgs[-1] = {"role": "user", "content": msgs[-1]["content"] + "\n\n" + director_note(cfg, ctx)}
    return msgs


_FP = [
    (r"\byou're\b", "I'm"),
    (r"\byou've\b", "I've"),
    (r"\byou'd\b", "I'd"),
    (r"\byourself\b", "myself"),
    (r"\byours\b", "mine"),
    (r"\byour\b", "my"),
    (r"\byou\b", "I"),
]


def first_person(reason: str) -> str:
    """Turn 'you missed him' style reasons into her own thought ('I missed him')."""
    out = reason
    for pat, rep in _FP:
        out = re.sub(pat, rep, out, flags=re.I)
    return re.sub(r"\bI (is|was)\b", r"I \1", out)


def build_proactive_messages(cfg: Config, ctx: ChatContext, history: list[dict]) -> list[dict]:
    ctx.memories = ctx.memories[:10]
    ctx.promises = ctx.promises[-6:]
    system = system_prompt(cfg, ctx, proactive=True)
    msgs = [{"role": "system", "content": system}]
    msgs += _fit_history(
        cfg, system, history, keep_opening=bool(ctx.identity and ctx.identity.mode == "roleplay")
    )
    nudge = (
        f"[{cfg.user_name} hasn't messaged. You ({ctx.identity.name if ctx.identity else cfg.name}) decide to text him first. "
        f'Your own thought, in your head: "{first_person(ctx.proactive_reason)}" '
        "Write a NEW text from you to him about that, in your own words, from your point of view. "
        "Don't repeat or continue anything said earlier.]\n\n" + director_note(cfg, ctx)
    )
    if msgs[-1]["role"] == "user":
        msgs.append({"role": "assistant", "content": "…"})
    msgs.append({"role": "user", "content": nudge})
    return msgs


# ---- reply parsing ------------------------------------------------------------
_PIC_RE = re.compile(r"<pic(?:\s+spice\s*=\s*\"?(\d)\"?)?\s*>(.*?)</pic>", re.S | re.I)
_PIC_OPEN_RE = re.compile(r"<pic[^>]*>.*$", re.S | re.I)
_BRACKET_PIC_RE = re.compile(r"\[(?:sends?|sending)\s+(?:a\s+)?(?:photo|pic|selfie)[^\]]*\]", re.I)
_BRACKET_PHOTO_RE = re.compile(r"\[(?:photo|picture|pic)(?:\s[^\]:]*)?:\s*([^\]]+)\]", re.I)
# "[pic spice=0 just waking up, damp hair]": the tag written in brackets instead of angle brackets.
_BRACKET_SPICE_RE = re.compile(r"\[(?:photo|picture|pic)\s+spice\s*=\s*\"?(\d)\"?\s*:?\s*([^\]]+)\]", re.I)
# "[pic spice=0]a selfie: lying in bed": tag closed at once, description after it to the end of the line.
_BRACKET_OPEN_PIC_RE = re.compile(r"\[(?:photo|picture|pic)\s+spice\s*=\s*\"?(\d)\"?\s*\]\s*([^\n]*)", re.I)
_ANGLE_PAST_PHOTO_RE = re.compile(
    r"<\s*(?:photo you sent(?: him)?|you sent (?:him )?a photo)\b[^>\n]*>?", re.I
)
_PAST_PHOTO_RE = re.compile(r"\[(?:photo you sent(?: him)?|you sent (?:him )?a photo)[^\]]*\]", re.I)
_ROLE_PREFIX_RE = re.compile(r"^\s*>?\s*(shiori|assistant|her)\s*:\s*", re.I)
_HEADER_RE = re.compile(r"^\s*#{1,6}\s")  # "# Shiori", "# Affectionate mode": formatting, not texting
# Recognize actions by their wording, not the number of words in an emphasis span.
_ACTION_WORDS = (
    r"(?:pauses?|beats?|sighs?|giggles?|laughs?|smirks?|pouts?|blush(?:es)?|winks?|"
    r"grins?|groans?|moans?|gasps?|huffs?|yawns?|shrugs?|bites?|tucks?|leans?|"
    r"cross(?:es)?|smiles?|sends?|sending|whispers?|thinks?|looks?|nods?|"
    r"wraps?|hugs?|kisses?|reaches?|sits?|takes?|turns?)"
)
_ACTION_ONLY_RE = re.compile(
    rf"^\s*\*(?:(?:(?:you|i|she|he)\s+)?{_ACTION_WORDS}\b[^*]*|a beat\W*)\*\s*$", re.I
)
_NOT_VERBS = {
    "this",
    "his",
    "its",
    "has",
    "was",
    "does",
    "yes",
    "thus",
    "plus",
    "always",
    "perhaps",
    "sometimes",
}
_NARRATION_STARTS = {
    "i",
    "my",
    "her",
    "his",
    "she",
    "voice",
    "face",
    "eyes",
    "heart",
    "cheeks",
    "hands",
    "fingers",
    "shiver",
}
_SECOND_PERSON = {"you", "your", "you're", "u", "ur", "yours"}
_INLINE_ACTION_RE = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
_ACTION_START_RE = re.compile(rf"^(?:(?:you|i|she|he)\s+)?{_ACTION_WORDS}\b|^a beat\W*$", re.I)
_META_SPAN_RE = re.compile(
    r"(?<![\w\]])\[\s*(?:(?:i|you|she|he)\s+)?"
    r"(?:sends?|sending|pauses?|smiles?|laughs?|blush(?:es)?|sighs?|whispers?|"
    r"thinks?|inner monologue|OOC|note)\b[^\]]*\]",
    re.I,
)
_BRACKET_META_ONLY_RE = re.compile(r"^\[\s*your reply appears\b[^\]]*\]$", re.I)
# A standalone, explicitly voiced inner thought is narration; inline code is content.
_THOUGHT_ONLY_RE = re.compile(r"^`(?:inner monologue\b[^`]*|God\s+[^`]*[.!?])`$", re.I)
# Her mood from the prompt echoed as a line of its own: "playful and affectionate", "Mood: hurt (a little)".
_MOOD_WORDS = (
    r"(?:affectionate|happy|playful|heated|flirty|hurt|annoyed|angry|jealous|worried|lonely|"
    r"embarrassed|proud|bored|sleepy|calm|teasing|content|tender|excited|sad|tired|loving|"
    r"mischievous|smug|curious|concerned)"
)
_MOOD_LABEL_RE = re.compile(
    rf"^[(\[*_]*(?:(?:your\s+)?mood\s*:\s*)?(?:(?:a little|very|slightly|strong|and|,|\s|[()])*{_MOOD_WORDS})+"
    rf"(?:\s*\((?:strong|a little)\))?[\s.)\]*_]*$",
    re.I,
)
# An unclosed "* Concern, genuine curiosity..." trailing a line: a stage direction the model never closed.
_TRAILING_OPEN_ACTION_RE = re.compile(r"\s\*\s+([A-Za-z][^*\n]+)$")


def parse_reply(
    text: str, name: str = "Shiori", *, default_spice: int = 0, strip_narration: bool = True
) -> Reply:
    """Split model output into chat bubbles and an optional photo request."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    pic: PicRequest | None = None
    m = _PIC_RE.search(text)
    if m:
        spice = int(m.group(1)) if m.group(1) else default_spice
        desc = " ".join(m.group(2).split())
        if desc:
            pic = PicRequest(spice=max(0, min(3, spice)), description=desc[:400])
        text = _PIC_RE.sub("", text)
    text = _PAST_PHOTO_RE.sub("", text)  # an echo of the history note is not a new photo
    text = _ANGLE_PAST_PHOTO_RE.sub("", text)
    opened = _BRACKET_OPEN_PIC_RE.search(text)
    if pic is None and opened and opened.group(2).strip():
        pic = PicRequest(max(0, min(3, int(opened.group(1)))), " ".join(opened.group(2).split())[:400])
    text = _BRACKET_OPEN_PIC_RE.sub("", text)
    spiced = _BRACKET_SPICE_RE.search(text)
    if pic is None and spiced:
        pic = PicRequest(max(0, min(3, int(spiced.group(1)))), " ".join(spiced.group(2).split())[:400])
    text = _BRACKET_SPICE_RE.sub("", text)
    bracket = _BRACKET_PHOTO_RE.search(text)
    if pic is None and bracket:
        pic = PicRequest(max(0, min(3, default_spice)), " ".join(bracket.group(1).split())[:400])
    text = _BRACKET_PHOTO_RE.sub("", text)
    text = _PIC_OPEN_RE.sub("", text)  # unterminated tag
    text = re.sub(r"</?pic\b[^>]*>", "", text, flags=re.I)  # stray closing tag
    text = _BRACKET_PIC_RE.sub("", text)
    text = re.sub(
        r"\[([^\[\]]+)\]\((?:https?://|www\.)[^)\s]*\)", r"\1", text
    )  # markdown link: keep the words
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    text = re.sub(r"</?(?:i|b|em|strong|u|s)>", "", text, flags=re.I)  # html emphasis tags: keep the words
    text = re.sub(
        r"<(?!3)[a-z][^<>\n]{2,}>", "", text, flags=re.I
    )  # "<i bite my lip>" stage directions; "<3" stays

    if not strip_narration:
        paragraphs = []
        for raw in re.split(r"\n\s*\n", text.strip()):
            line = _ROLE_PREFIX_RE.sub("", raw).strip()
            line = re.sub(rf"^\s*{re.escape(name)}\s*:\s*", "", line, flags=re.I)
            line = _META_SPAN_RE.sub("", line).strip()
            if line and not _HEADER_RE.match(line):
                paragraphs.append(line)
        return Reply(paragraphs, pic)
    bubbles: list[str] = []
    mood_only: list[str] = []
    for raw in re.split(r"\n+", text):
        line = re.sub(r"^\s*>\s+", "", _ROLE_PREFIX_RE.sub("", raw)).strip()  # "> " quote marker
        line = re.sub(rf"^\s*{re.escape(name)}\s*:\s*", "", line, flags=re.I)
        if not line or line in {'"', "''"}:
            continue
        # Third-person narration around a quote: 'She leans in. "What are you building?"' keeps the quote.
        narrated = re.fullmatch(rf'((?:she|{re.escape(name)})\s[^"]*[.,:])\s*"([^"]+)"\s*', line, re.I)
        if narrated and not re.search(r"\b(i|me|my|you|your|u)\b", narrated.group(1), re.I):
            line = narrated.group(2).strip()
        if line.startswith('"') and line.endswith('"') and len(line) > 2:
            line = line[1:-1].strip()
        if _HEADER_RE.match(line):
            continue
        if _MOOD_LABEL_RE.match(line) and (
            len(re.findall(_MOOD_WORDS, line, re.I)) >= 2 or re.search(r"mood\s*:|\(", line, re.I)
        ):
            # A lone "happy" can be an answer; a label list or "Mood: x" is the prompt echoed.
            if not re.search(r"mood\s*:|\(", line, re.I):
                mood_only.append(line)
            continue
        tail = _TRAILING_OPEN_ACTION_RE.search(line)
        if (
            tail
            and line[: tail.start()].strip()
            and len(tail.group(1).split()) >= 3
            and not (_SECOND_PERSON & set(re.findall(r"[a-z']+", tail.group(1).lower())))
        ):
            line = line[: tail.start()].rstrip()
        if (
            _ACTION_ONLY_RE.match(line)
            or _BRACKET_META_ONLY_RE.match(line)
            or re.fullmatch(r"\[[^\[\]]{12,}\]", line)  # a bracketed aside is narration, not a text
            or _THOUGHT_ONLY_RE.match(line)
        ):
            continue

        def strip_action(match: re.Match, line: str = line) -> str:
            # Keep emphasis inside a sentence. Clear narration ("*shrug*", "*you lean…*")
            # is also removed there; bare action phrases are removed only at the edges.
            action = match.group(1).strip()
            at_edge = not line[: match.start()].strip() or not line[match.end() :].strip()
            words = action.lower().split()
            # Stage directions: "*curls up tighter*", "*voice drops*", "*i run my fingers…*".
            narration = len(words) >= 2 and (
                (re.fullmatch(r"[a-z]+[^s]s", words[0]) is not None and words[0] not in _NOT_VERBS)
                or words[0] in _NARRATION_STARTS
            )
            explicit = narration or re.match(
                r"^(?:you|she|he)\s+|^a beat\W*$|^(?:shrugs?|sighs?|giggles?|grins?|"
                r"smirks?|pouts?|winks?|nods?|yawns?|blush(?:es)?)$",
                action,
                re.I,
            )
            # A long phrase at the edge of a line is narration unless it talks to him ("*proud of you*").
            wordy = len(words) >= 3 and not _SECOND_PERSON.intersection(
                re.findall(r"[a-z']+", action.lower())
            )
            if explicit or (at_edge and (_ACTION_START_RE.match(action) or wordy)):
                return ""
            return match.group(0)

        stripped = _META_SPAN_RE.sub("", _INLINE_ACTION_RE.sub(strip_action, line)).strip()
        if stripped != line:
            if re.search(r'"\s*\*|\*\s*"', line) and "`" not in line:
                # Narration in roleplay format wraps the speech in quotes: 'Oh." *you lean back* "So wait'.
                stripped = stripped.replace('"', "")
            stripped = re.sub(r"\s{2,}", " ", stripped).strip()
        line = stripped
        if re.fullmatch(r"\*[^*\n]+\*", line) and (len(line.split()) >= 6 or re.search(r"[.?!]\s", line)):
            line = line[1:-1].strip()  # speech left in asterisks after stage directions were removed
        if not line or (
            not any(c.isalnum() for c in line)
            and all(ord(c) < 0x2000 or unicodedata.category(c)[0] in "PZ" for c in line)
        ):
            continue  # stray punctuation like ">_" or a lone "…"; a heart or emoji still counts
        bubbles.append(line)
    if not bubbles and mood_only:
        bubbles = mood_only[:1]  # "tired and sad" as the whole answer is an answer, not an echo
    # Keep it texting-sized: at most 5 bubbles; merge the overflow into the last one.
    if len(bubbles) > 5:
        bubbles = [*bubbles[:4], " ".join(bubbles[4:])]
    # Nothing to say parses to no bubbles: the caller retries rather than sending a bare "…".
    return Reply(bubbles=bubbles, pic=pic)


def apply_pic_policy(reply: Reply, ctx: ChatContext) -> Reply:
    """Enforce photo rules in code; the model doesn't always follow the note."""
    if reply.pic is None:
        return reply
    recent = ctx.last_photo_minutes is not None and ctx.last_photo_minutes < 30
    if (
        ctx.crisis_risk >= 2
        or ctx.crisis_active
        or not reply.pic.description.strip()
        or (not ctx.photo_requested and not ctx.proactive_reason and (recent or ctx.serious))
    ):
        reply.pic = None  # unasked photos stay a treat: none within 30 minutes of the last one
    else:
        reply.pic.spice = max(0, min(reply.pic.spice, ctx.max_spice))
    return reply  # a blocked photo-only draft is left empty, so the caller retries in words
