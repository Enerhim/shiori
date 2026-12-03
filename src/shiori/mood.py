"""Persistent, gently decaying emotional state."""

from __future__ import annotations

import contextlib
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

log = logging.getLogger("shiori.mood")
EMOTIONS = [
    "joy",
    "affection",
    "playfulness",
    "desire",
    "sadness",
    "loneliness",
    "irritation",
    "worry",
    "jealousy",
    "embarrassment",
    "pride",
    "boredom",
]
BASELINE = {k: {"affection": 0.55, "playfulness": 0.5, "joy": 0.4}.get(k, 0.05) for k in EMOTIONS}
# Her immediate emotional reaction to his message, judged by the chat model in her shoes.
REACTIONS = {
    "none": [],
    "happy": [("joy", 1)],
    "affectionate": [("affection", 1)],
    "playful": [("playfulness", 1)],
    "heated": [("desire", 1), ("playfulness", 0.3)],
    "hurt": [("sadness", 1), ("irritation", 0.4)],
    "annoyed": [("irritation", 0.7)],
    "angry": [("irritation", 1), ("sadness", 0.2)],
    "jealous": [("jealousy", 1), ("irritation", 0.3)],
    "worried": [("worry", 1)],
    "embarrassed": [("embarrassment", 1)],
    "proud": [("pride", 1), ("joy", 0.3)],
    "bored": [("boredom", 1)],
    "lonely": [("loneliness", 1)],
}
INTENSITY = {"mild": 0.15, "clear": 0.3, "strong": 0.5}
# A reaction pushes its opposites down, so a sting isn't cancelled out by leftover good mood.
NEGATIVE = {"hurt", "annoyed", "angry", "jealous", "worried", "bored", "lonely"}
POSITIVE = {"happy", "affectionate", "playful", "heated", "proud"}
ENUMS = {
    "his_feeling": [
        "happy",
        "excited",
        "neutral",
        "tired",
        "stressed",
        "sad",
        "angry",
        "lonely",
        "heated",
        "affectionate",
    ],
    "flirt": ["none", "light", "heavy", "explicit"],
    "reaction": list(REACTIONS),
    "intensity": list(INTENSITY),
    "also": list(REACTIONS),
}
BOOLEANS = ["asked_for_photo", "asked_question", "apology"]
# Fields generate in order, and "why" has to come first so the model reads his message before it
# picks a feeling. Ollama re-sorts schema keys alphabetically for some models, so the wire names
# are chosen to sort in the right order: _why, ..., feeling, ..., second_feeling.
_WIRE = {"why": "_why", "reaction": "feeling", "also": "second_feeling"}
_UNWIRE = {v: k for k, v in _WIRE.items()}
SCHEMA = {
    "type": "object",
    "properties": {"_why": {"type": "string"}}
    | {_WIRE.get(k, k): {"type": "string", "enum": v} for k, v in ENUMS.items()}
    | {k: {"type": "boolean"} for k in BOOLEANS},
    "required": sorted(_WIRE.get(k, k) for k in ["why", *ENUMS, *BOOLEANS]),
    "additionalProperties": False,
}
APPRAISAL = """You are the feelings of {name}, {user}'s girlfriend, who is really into him and reacts honestly.
She dislikes: {dislikes}.
She's into: {romance}.

Recent chat, only so you understand his message:
{recent}

His newest message: "{text}"

Judge only what his newest message itself says and means, not old grudges. How does it make {name} feel right now?
- insults, "I hate you", being compared to another girl, an ex or another AI: hurt, angry or jealous
- him mentioning other girls or other AIs he talks to: jealous
- sweetness, reassurance, "you're my only girl", apologies: affectionate or happy (an apology can leave her a little hurt as "also")
- flirting, steamy requests, asking what she'd do to him or for a spicy photo: heated (flirt: heavy or explicit)
- asking for an ordinary photo (her outfit, a cute selfie): playful or happy, not heated
- news about his day: happy for him, or worried if it went badly
First write _why: in under 12 words from her side, what he just said or did ("he said he hates me"). Then her main reaction, how strong, and a second feeling if there is one. Never invent events that aren't in the chat. Also mark whether he asked for a photo, and whether he asked something that needs a real answer."""


def clamp(value: float, low: float = 0, high: float = 1) -> float:
    return max(low, min(high, value))


@dataclass
class MoodState:
    valence: float = 0.3
    arousal: float = 0.35
    emotions: dict[str, float] = field(default_factory=lambda: BASELINE.copy())
    needs: dict[str, float] = field(
        default_factory=lambda: {"energy": 0.7, "connection": 0.8, "desire": 0.15}
    )
    updated: float = field(default_factory=lambda: time.time())


class MoodEngine:
    def __init__(self, db: Any, cfg: Any) -> None:
        self.db, self.cfg = db, cfg
        self.baseline = BASELINE.copy()
        sid = db.kv_get("active_rp_session")
        if sid:
            session = db.one("SELECT snapshot FROM rp_sessions WHERE id=? AND ended IS NULL", (sid,))
            if session:
                from .identity import roleplay_identity

                self.set_baseline(roleplay_identity(session).baseline)
        raw = db.kv_get("mood_state", {})
        self.state = MoodState()
        try:
            self.state.valence = clamp(float(raw.get("valence", 0.3)), -1, 1)
            self.state.arousal = clamp(float(raw.get("arousal", 0.35)))
            for key in EMOTIONS:
                self.state.emotions[key] = clamp(float(raw.get("emotions", {}).get(key, self.baseline[key])))
            for key in self.state.needs:
                self.state.needs[key] = clamp(float(raw.get("needs", {}).get(key, self.state.needs[key])))
            self.state.updated = float(raw.get("updated", self.state.updated))
        except (ValueError, TypeError, AttributeError):
            log.warning("Ignoring malformed saved mood")
        self._causes: dict[str, str] = raw.get("causes", {}) if isinstance(raw.get("causes"), dict) else {}
        self._refresh()
        self._last_user = float(db.kv_get("mood_last_user", self.state.updated))
        self._last_log = self.state.updated
        self._logged = self.state.emotions.copy()

    def set_baseline(self, overrides: dict[str, float] | None = None) -> None:
        self.baseline = BASELINE | (overrides or {})

    def snapshot(self) -> dict:
        return {
            "state": asdict(self.state),
            "causes": self._causes.copy(),
            "last_user": self._last_user,
            "last_log": self._last_log,
            "logged": self._logged.copy(),
        }

    def restore(self, snapshot: dict) -> None:
        self.state = MoodState(**snapshot["state"])
        self._causes = snapshot["causes"].copy()
        self._last_user = snapshot["last_user"]
        self._last_log = snapshot["last_log"]
        self._logged = snapshot["logged"].copy()
        self.db.kv_set("mood_last_user", self._last_user)
        self.save()

    def _delta(self, emotion: str, amount: float, cause: str = "") -> None:
        self.state.emotions[emotion] = clamp(self.state.emotions[emotion] + amount)
        if cause:
            self._causes[emotion] = cause

    def _refresh(self) -> None:
        e = self.state.emotions
        # Project competing excesses back toward their baselines. This also repairs
        # saturated states saved by earlier versions without erasing normal affection.
        for positive, negative in [("joy", "sadness"), ("affection", "irritation")]:
            overlap = min(
                max(0, e[positive] - self.baseline[positive]), max(0, e[negative] - self.baseline[negative])
            )
            e[positive] -= overlap
            e[negative] -= overlap
        e["loneliness"] = min(
            e["loneliness"], max(self.baseline["loneliness"], 0.8 * (1 - self.state.needs["connection"]))
        )
        excess = sum(max(0, e[k] - self.baseline[k]) for k in EMOTIONS)
        if excess > 1.6:
            for k in EMOTIONS:
                if e[k] > self.baseline[k]:
                    e[k] = self.baseline[k] + (e[k] - self.baseline[k]) * 1.6 / excess
        self.state.valence = clamp(
            0.5 * (e["joy"] + e["affection"]) - 0.6 * (e["sadness"] + e["irritation"] + e["loneliness"]),
            -1,
            1,
        )
        self.state.arousal = clamp(0.2 + 0.3 * e["playfulness"] + 0.4 * e["desire"] + 0.2 * e["worry"])

    def tick(self, now: float, snap: Any, user_present: bool) -> None:
        elapsed = max(0, now - self.state.updated)
        for key in EMOTIONS:
            half_life = (
                7200
                if key == "affection"
                else 1800
                if key in ("irritation", "embarrassment", "jealousy")
                else 3600
            )
            self.state.emotions[key] = self.baseline[key] + (
                self.state.emotions[key] - self.baseline[key]
            ) * 2 ** (-elapsed / half_life)
        n = self.state.needs
        if user_present:
            n["connection"] = 0.6 + (n["connection"] - 0.6) * 2 ** (-elapsed / 5400)
        else:
            n["connection"] *= 2 ** (-elapsed / 14400)
        self.state.emotions["loneliness"] = max(
            self.state.emotions["loneliness"], (1 - n["connection"]) * 0.8
        )
        if not user_present:
            self._causes["loneliness"] = "he has been away"
        if user_present and now - self._last_user > 3600:
            self._delta("boredom", elapsed / 28800, "it has been quiet between you")
        hour = datetime.fromtimestamp(now).hour + datetime.fromtimestamp(now).minute / 60
        target = 0.65 + 0.30 * math.cos((hour - 23.5) * math.pi / 12)
        if snap:
            target -= 0.07 if (snap.cpu_temp or 0) >= 80 else 0
            target -= 0.05 if (snap.ram_percent or 0) > 85 else 0
        target = max(0.35, target)
        n["energy"] = clamp(target + (n["energy"] - target) * 2 ** (-elapsed / 1800))
        n["desire"] = clamp(n["desire"] + elapsed / 172800)
        self.state.updated = now
        self._refresh()
        if (
            now - self._last_log >= 600
            or max(abs(self.state.emotions[k] - self._logged[k]) for k in EMOTIONS) >= 0.25
        ):
            self.db.log_mood(self.to_wire())
            self._last_log, self._logged = now, self.state.emotions.copy()
        self.save()

    async def appraise(
        self,
        llm: Any,
        text: str,
        recent: list[str],
        *,
        name: str = "Shiori",
        user: str = "him",
        dislikes: list[str] | None = None,
        romance: list[str] | None = None,
        identity: Any = None,
    ) -> dict:
        defaults = {
            "his_feeling": "neutral",
            "flirt": "none",
            "reaction": "none",
            "intensity": "mild",
            "also": "none",
        }
        prompt = APPRAISAL.format(
            name=name,
            user=user,
            text=text,
            recent="\n".join(recent[-6:]) or "(nothing yet)",
            dislikes="; ".join((dislikes or [])[:12]) or ("none specified" if identity else "being ignored"),
            romance="; ".join((romance or [])[:12]) or ("none specified" if identity else "teasing"),
        )
        if identity is not None and identity.mode == "roleplay":
            prompt = prompt.replace(
                f"You are the feelings of {name}, {user}'s girlfriend, who is really into him and reacts honestly.",
                f"You are the feelings of {name}, the character below. React as her in this scene.",
            )
            prompt = (
                f"Character: {identity.persona}\nScene: {identity.scene}\nHis role: {identity.user_pov}\n\n"
                + prompt
            )
        try:
            # Under the GPU lock: a chat-model call during image generation makes Ollama load the
            # model partly on CPU around SDXL, and it stays that slow until unloaded.
            lock = getattr(llm, "gpu_lock", None)
            async with lock if lock is not None else contextlib.nullcontext():
                raw = await llm.structured(
                    prompt, SCHEMA, use_chat_model=True, max_tokens=160, temperature=0.1
                )
            raw = {_UNWIRE.get(k, k): v for k, v in raw.items()} if isinstance(raw, dict) else {}
        except Exception:
            log.exception("Mood appraisal failed")
            raw = {}
        out = {k: raw[k] if raw.get(k) in choices else defaults[k] for k, choices in ENUMS.items()}
        out.update({k: raw.get(k) is True for k in BOOLEANS})
        why = " ".join(str(raw.get("why") or "").split())[:90].rstrip(".") or "his latest message"
        out["why"] = why
        amount = INTENSITY[out["intensity"]]
        if out["reaction"] in NEGATIVE:
            for emotion in ("joy", "playfulness", "pride", "desire"):
                self._delta(emotion, -amount)
            self._delta("affection", -amount / 2)
        elif out["reaction"] in POSITIVE:
            for emotion in ("sadness", "irritation", "loneliness"):
                self._delta(emotion, -amount / 2)
        for emotion, weight in REACTIONS[out["reaction"]]:
            self._delta(emotion, amount * weight, why)
        if out["also"] != out["reaction"]:
            for emotion, weight in REACTIONS[out["also"]]:
                self._delta(emotion, amount * weight * 0.5, why)
        if out["reaction"] in ("happy", "affectionate", "playful", "heated", "proud"):
            self.state.needs["connection"] = clamp(self.state.needs["connection"] + 0.15)
            self._delta("loneliness", -0.15)
        if out["his_feeling"] in ("sad", "stressed", "angry", "lonely", "tired"):
            self._delta("worry", 0.15, "he seems " + out["his_feeling"])
        level = ENUMS["flirt"].index(out["flirt"])
        if level:
            self._delta("desire", 0.1 * level, "he was flirting")
            self.state.needs["desire"] = clamp(self.state.needs["desire"] + 0.1 * level)
        if out["apology"]:
            self._delta("irritation", -0.2)
            self._delta("sadness", -0.1)
        self._refresh()
        self.save()
        return out

    async def reflect(self, llm: Any, her_text: str, earlier: list[str] | None = None) -> str:
        """Read the feeling she actually expressed in her reply and let her mood follow it.

        His message is only a guess at how she'll feel; what she wrote is what he sees, so the
        sidebar should agree with it. Her earlier texts carry the tone of the conversation, so a
        short or ambiguous reply isn't judged on its own. Runs on the chat model after delivery."""
        if not her_text.strip():
            return "none"
        schema = {
            "type": "object",
            "properties": {
                "emotion": {"type": "string", "enum": list(REACTIONS)},
                "intensity": {"type": "string", "enum": list(INTENSITY)},
            },
            "required": ["emotion", "intensity"],
            "additionalProperties": False,
        }
        before = "\n".join(f"- {t}" for t in (earlier or []) if t.strip())[-2500:]
        prompt = (
            "Which single emotion does this girlfriend express most in her newest text to her boyfriend? "
            "Judge her words and tone only. heated = steamy, seductive or bossy in a flirty way; "
            "jealous = about another girl, an ex or another AI; angry = hostile or cursing at him; "
            "hurt = wounded or sad; playful = teasing for fun."
            + (
                f"\n\nHer earlier texts, oldest first, for the tone of the conversation:\n{before}"
                if before
                else ""
            )
            + "\n\nHer newest text:\n"
            + her_text[:1500]
        )
        try:
            # The chat model reads tone far better than the CPU helper; the lock keeps it off the GPU during image generation.
            async with llm.gpu_lock:
                raw = await llm.structured(prompt, schema, use_chat_model=True, max_tokens=40, temperature=0)
        except Exception:
            log.exception("Mood reflection failed")
            return "none"
        emotion = raw.get("emotion") if isinstance(raw, dict) else None
        if emotion not in REACTIONS or emotion == "none":
            return "none"
        level = INTENSITY.get(str(raw.get("intensity")), 0.3)
        for name, weight in REACTIONS[emotion]:
            # Pull the expressed emotion up to at least this level rather than stacking on top.
            target = self.baseline[name] + level * weight + 0.1
            if self.state.emotions[name] < target:
                self._delta(name, target - self.state.emotions[name])
        if emotion in NEGATIVE:
            # Cap her warm feelings just under the expressed one so the label agrees with her words,
            # without subtracting each turn (repeated subtraction left her stuck annoyed).
            top = max(self.state.emotions[name] for name, _ in REACTIONS[emotion])
            for name in ("joy", "playfulness", "desire"):
                if self.state.emotions[name] > top - 0.05:
                    self._delta(name, top - 0.05 - self.state.emotions[name])
        elif emotion in POSITIVE:
            for name in ("irritation", "sadness", "jealousy"):
                self._delta(name, -level / 2)
        self._refresh()
        self.save()
        return emotion

    def feeling(self, appraisal: dict | None) -> str:
        """Her reaction to his latest message in words, for the note right before she replies."""
        if not appraisal or appraisal.get("reaction", "none") == "none":
            return ""
        names = [appraisal["reaction"]] + (
            [appraisal["also"]] if appraisal.get("also") not in ("none", appraisal["reaction"]) else []
        )
        how = {"mild": "a little", "clear": "", "strong": "really"}[appraisal.get("intensity", "clear")]
        # Only the feeling: a stated reason ("he's deflecting") gets repeated back at him as a grievance.
        return f"{how} {' and '.join(names)}".strip()

    def apply_event(self, kind: str, data: dict) -> None:
        mapping = {
            "cpu_hot": [("irritation", 0.08, "the CPU heat")],
            "user_back": [("joy", 0.2, "he came back"), ("loneliness", -0.3, "")],
            "system_updated": [
                ("joy", 0.15, "your fresh update"),
                ("playfulness", 0.15, "your fresh update"),
            ],
            "late_night": [("worry", 0.13, "he is still awake late")],
            "game_started": [("playfulness", 0.12, "he started a game")],
        }
        for emotion, amount, cause in mapping.get(kind, []):
            self._delta(emotion, amount, cause)
        if kind in ("intimacy", "after_intimacy"):
            self.state.needs["desire"] = clamp(self.state.needs["desire"] - 0.6)
            self._delta("desire", -0.5)
        if kind == "user_back":
            self.state.needs["connection"] = clamp(self.state.needs["connection"] + 0.2)
        self._refresh()
        self.save()

    def on_user_message(self) -> None:
        # Each new message from him lets old reactions fade a little, so a feeling from three
        # messages back doesn't colour a different topic. Affection stays; it is the slow one.
        for key in EMOTIONS:
            if key not in ("affection", "loneliness", "boredom"):
                self.state.emotions[key] = (
                    self.baseline[key] + (self.state.emotions[key] - self.baseline[key]) * 0.7
                )
        self._last_user = time.time()
        self.db.kv_set("mood_last_user", self._last_user)
        self.state.needs["connection"] = clamp(self.state.needs["connection"] + 0.15)
        self._delta("boredom", -0.2)
        self._delta("loneliness", -0.15)
        self._refresh()
        self.save()

    def on_her_message(self) -> None:
        self._delta("affection", 0.02)
        self._refresh()
        self.save()

    def _dominant(self) -> list[str]:
        return sorted(EMOTIONS, key=lambda k: self.state.emotions[k] - self.baseline[k], reverse=True)

    def describe(self) -> str:
        names = {
            "affection": "affectionate",
            "joy": "happy",
            "playfulness": "playful",
            "desire": "heated",
            "sadness": "hurt",
            "irritation": "annoyed",
            "jealousy": "jealous",
            "worry": "worried",
            "loneliness": "lonely",
            "embarrassment": "embarrassed",
            "pride": "proud",
            "boredom": "bored",
        }
        top = [k for k in self._dominant() if self.state.emotions[k] - self.baseline[k] > 0.07][:3]
        # Feelings only; guessed causes ("because he's deflecting") came back as invented grievances.
        parts = [
            f"{names.get(k, k)} ({'strong' if self.state.emotions[k] - self.baseline[k] > 0.4 else 'a little'})"
            for k in top
        ]
        if self.state.needs["energy"] < 0.2:
            parts = ["sleepy", *parts[:2]]
        return ", ".join(parts) or "calm and affectionate, your usual comfortable baseline"

    def label(self) -> str:
        if self.state.needs["energy"] < 0.2:
            return "sleepy"
        key = self._dominant()[0]
        if self.state.emotions[key] - self.baseline[key] <= 0.07:
            return "affectionate"
        names = {
            "affection": "affectionate",
            "joy": "happy",
            "playfulness": "playful",
            "desire": "heated" if self.state.emotions["desire"] > 0.6 else "flirty",
            "sadness": "hurt",
            "irritation": "angry" if self.state.emotions["irritation"] > 0.5 else "annoyed",
            "worry": "worried",
            "loneliness": "lonely",
            "jealousy": "jealous",
            "embarrassment": "embarrassed",
            "pride": "proud",
            "boredom": "bored",
        }
        return names.get(key, key)

    def to_wire(self) -> dict:
        return {
            "label": self.label(),
            "valence": self.state.valence,
            "arousal": self.state.arousal,
            "emotions": self.state.emotions.copy(),
            "needs": self.state.needs.copy(),
        }

    def reset(self) -> None:
        """Back to her calm baseline with no remembered reasons (used by a chat wipe)."""
        self.state = MoodState(emotions=self.baseline.copy())
        self._causes = {}
        self._logged = self.state.emotions.copy()
        self.save()

    def save(self) -> None:
        self.db.kv_set("mood_state", asdict(self.state) | {"causes": self._causes})
