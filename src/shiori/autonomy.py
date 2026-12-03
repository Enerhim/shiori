"""Schedule opportunities for contact; the chat model chooses what to say or show."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from . import safety


@dataclass
class Intent:
    kind: str
    reason: str
    spice: int = 0
    pic_description: str = ""
    promise_id: int | None = None


def _turns(rows: list[dict]) -> int:
    """Count autonomous turns, not individual texting bubbles or attachments."""
    count, last_ts, last_token = 0, float("-inf"), None
    for row in rows:
        if row["role"] != "her" or row["kind"] != "auto":
            last_ts, last_token = float("-inf"), None
            continue
        token = (row.get("meta") or {}).get("proactive_turn")
        if (token and token != last_token) or (not token and row["ts"] - last_ts > 120):
            count += 1
        last_ts, last_token = row["ts"], token
    return count


class Autonomy:
    def __init__(self, db: Any, cfg: Any, mood: Any, activity: Any, world: Any) -> None:
        self.db, self.cfg, self.mood, self.activity, self.world = db, cfg, mood, activity, world
        self.rng = random.Random(time.time_ns())
        self._state = db.kv_get("autonomy_state", {})
        self._now = time.time()
        self._pending: dict = {}
        self._events: list[tuple[float, str, dict]] = []
        self._last_glance: float | None = self._state.get("last_glance")

    def decide(
        self, now: float, snap: Any, *, typing: bool, dnd_until: float | None, events: list[tuple[str, dict]]
    ) -> Intent | None:
        self._now, self._pending = now, {}
        if self.db.kv_get("active_rp_session"):
            self._events.clear()
            return None
        if self._last_glance is None:
            self._last_glance = now
        lifetimes = {"user_back": 1200, "late_night": 3600, "system_updated": 21600}
        self._events.extend((now + lifetimes.get(kind, 1800), kind, dict(data)) for kind, data in events)
        self._events = [event for event in self._events if event[0] > now]
        cfg = self.cfg["autonomy"]
        if not cfg["enabled"] or typing or (dnd_until is not None and now < dnd_until):
            return None
        day_start = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        day = datetime.fromtimestamp(now).date().isoformat()
        saved_count = self._state.get("count", 0) if self._state.get("day") == day else 0
        if max(_turns(self.db.messages_since(day_start)), saved_count) >= cfg["max_messages_per_day"]:
            return None
        user = self.db.last_message("user")
        user_ts = user["ts"] if user else 0
        since_user = [m for m in self.db.messages_since(user_ts) if user is None or m["id"] > user["id"]]
        saved_unanswered = (
            self._state.get("unanswered", 0) if user_ts <= self._state.get("answered_at", 0) else 0
        )
        if max(_turns(since_user), saved_unanswered) >= cfg["max_unanswered"]:
            return None
        her = self.db.last_message("her")
        last_sent = max(her["ts"] if her else 0, self._state.get("last_sent", 0))
        if now - last_sent < cfg["min_gap_minutes"] * 60:
            return None
        present = snap is not None and self.activity.user_present(snap)
        crisis = safety.crisis_active(self.db)
        candidates: list[tuple[float, Intent, dict]] = []

        def add(weight: float, reason: str, meta: dict | None = None) -> None:
            details = meta or {}
            candidates.append(
                (weight, Intent("message", reason, promise_id=details.get("promise_id")), details)
            )

        if crisis:
            if present and now - user_ts > 3600:
                add(0.35, "He has been quiet; gently check how he is feeling and let him know you are here.")
        else:
            reasons = {
                "late_night": (
                    0.4,
                    "He is active late at night. Notice the time and his current activity; decide what to say.",
                ),
                "system_updated": (0.55, "The system was just updated; notice how your home feels."),
                "cpu_hot": (0.4, "Your CPU is hot. Consider that alongside his current activity."),
                "music_changed": (0.3, "His now-playing track changed."),
                "game_started": (0.4, "A game or game launcher appeared among his running apps."),
                "long_session": (0.45, "He has spent a long time in the same activity."),
                "user_idle": (0.25, "He has gone idle; you have a moment to leave him a text."),
            }
            for event in self._events:
                _, kind, data = event
                if kind == "image_seen" and present:
                    self._pending = {"event": event}
                    self._consume_event()
                    self._offered_glance(now)
                    return Intent("glance", str(data.get("observation", "He just saved or opened an image.")))
                if kind == "user_back" and data.get("away_seconds", 0) > 7200:
                    add(
                        0.9,
                        f"He just came back after {data['away_seconds'] / 3600:.1f} hours away.",
                        {"event": event},
                    )
                elif kind in reasons:
                    weight, reason = reasons[kind]
                    add(
                        weight,
                        reason + (" Track: " + str(data["track"]) if "track" in data else ""),
                        {"event": event},
                    )
            for promise in self.db.open_promises("her"):
                retry_after = self._state.get("promise_retry_after", {}).get(str(promise["id"]), 0)
                if promise.get("due_ts") is not None and promise["due_ts"] <= now and now >= retry_after:
                    add(
                        0.85,
                        "Your promise is due: " + promise["text"] + ". Decide how to follow through.",
                        {"promise_id": promise["id"]},
                    )
            if present and now - user_ts > 7200 and self.mood.state.needs["connection"] < 0.5:
                add(0.25, "You have not talked for hours; consider his current activity and your feelings.")
            if (
                present
                and (datetime.fromtimestamp(now).hour >= 19 or datetime.fromtimestamp(now).hour < 5)
                and self.mood.state.needs["desire"] > 0.7
            ):
                add(0.2, "It is a quiet night together and you feel flirty. Decide what you want to say.")
        if candidates:
            probability = 1 - (1 - max(c[0] for c in candidates)) ** (cfg["tick_seconds"] / 60)
            if self.rng.random() < probability:
                _, intent, self._pending = self.rng.choices(candidates, weights=[c[0] for c in candidates])[0]
                self._consume_event()
                self._offered_glance(now)
                return intent
        if present and not crisis and now - self._last_glance >= cfg["glance_minutes"] * 60:
            self._offered_glance(now)
            return Intent(
                "glance",
                "Look at his current activity, recent images, your mood, and the time since you last texted.",
            )
        return None

    def _consume_event(self) -> None:
        event = self._pending.pop("event", None)
        if event is not None:
            self._events = [queued for queued in self._events if queued is not event]

    def _offered_glance(self, now: float) -> None:
        self._last_glance = now
        self._state["last_glance"] = now
        self.db.kv_set("autonomy_state", self._state)

    def record_sent(self, intent: Intent, *, delivered: bool = True) -> None:
        # A reminder does not establish that a promise was fulfilled. Keep it open,
        # but avoid asking about the same overdue promise on every single tick.
        if "promise_id" in self._pending:
            retries = self._state.setdefault("promise_retry_after", {})
            retries[str(self._pending["promise_id"])] = self._now + 30 * 60
        if delivered:
            day = datetime.fromtimestamp(self._now).date().isoformat()
            user = self.db.last_message("user")
            unanswered = self._state.get("unanswered", 0)
            if user and user["ts"] > self._state.get("answered_at", 0):
                unanswered = 0
            count = (self._state.get("count", 0) if self._state.get("day") == day else 0) + 1
            self._state.update(
                day=day,
                last_sent=self._now,
                count=count,
                unanswered=unanswered + 1,
                answered_at=user["ts"] if user else 0,
            )
        self.db.kv_set("autonomy_state", self._state)
        self._pending = {}

    def on_user_message(self) -> None:
        self._state.update(unanswered=0, answered_at=time.time())
        self.db.kv_set("autonomy_state", self._state)
