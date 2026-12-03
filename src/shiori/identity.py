"""The complete identity used for a conversation and its images."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import preferences


@dataclass
class Identity:
    name: str
    persona: str = ""
    scene: str = ""
    user_pov: str = ""
    likes: list[str] = field(default_factory=list)
    dislikes: list[str] = field(default_factory=list)
    romance: list[str] = field(default_factory=list)
    limits: list[str] = field(default_factory=list)
    look: str = ""
    setting: str = ""
    use_her_face: bool = True
    baseline: dict[str, float] = field(default_factory=dict)
    memories: bool = True
    activity: bool = True
    autonomy: bool = True
    strip_narration: bool = True
    serious_detection: bool = True
    mode: str = "shiori"
    roleplay_id: int | None = None
    session_id: int | None = None
    title: str = ""
    sections: list[str] = field(default_factory=list)

    def to_wire(self) -> dict:
        return {k: getattr(self, k) for k in ("name", "mode", "roleplay_id", "session_id", "title")}


def shiori_identity(cfg: Any) -> Identity:
    from . import persona

    prefs = preferences.load()
    parts = [persona._fill(persona._load(name), cfg) for name in ("character.md", "situation.md")]
    profile = persona._load("user_profile.md")
    if profile:
        parts.append(f"# What you know about {cfg.user_name}\n" + persona._fill(profile, cfg))
    return Identity(
        name=cfg.name,
        persona="\n\n".join(p for p in parts if p),
        look=persona.APPEARANCE.get("core", {}).get("tags", ""),
        **{k: prefs[k] for k in preferences.SECTIONS},
        sections=[persona._fill(s, cfg) for s in preferences.render()],
    )


def roleplay_identity(session: dict) -> Identity:
    row = session["snapshot"]
    prefs = row["inputs"]
    titles = ("Things you like", "Things you dislike", "How you like to flirt", "Never, even in the scene")
    return Identity(
        name=row["character"],
        persona=row["persona"],
        scene=row["scene"],
        user_pov=row["user_pov"],
        look=row["look"],
        setting=row["setting"],
        use_her_face=True,  # Shiori plays every part with her own face and body
        **{k: list(prefs.get(k, [])) for k in preferences.SECTIONS},
        baseline={"desire": 0.5, "playfulness": 0.5, "affection": 0.45},
        memories=False,
        activity=False,
        autonomy=False,
        strip_narration=False,
        serious_detection=False,
        mode="roleplay",
        roleplay_id=row["id"],
        session_id=session.get("id"),
        title=row["title"],
        sections=[
            "# " + title + "\n" + "\n".join("- " + s for s in prefs.get(k, []))
            for k, title in zip(preferences.SECTIONS, titles, strict=True)
            if prefs.get(k)
        ],
    )
