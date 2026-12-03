"""Turn her photo idea into a NoobAI prompt.

The chat model decides what is in the picture (framing, outfit or nudity, pose,
expression, setting) by writing danbooru tags freely. Code only adds what every
image needs: the character LoRA identity, a rating that matches the spice level,
quality and anatomy tags, and the safety filter.
"""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from . import persona, preferences, safety
from .llm import missing_model

log = logging.getLogger("shiori.image_prompt")

RATINGS = {0: "general", 1: "sensitive", 2: "questionable, nsfw", 3: "explicit, nsfw"}
SPICE_NEGATIVE = {
    0: "nsfw, nude, nipples, underwear, see-through",
    1: "nude, nipples, explicit",
    2: "explicit",
    3: "",
}

# Spice caps (autonomy, crisis) must hold even if the writer goes further than allowed.
_NUDITY = re.compile(
    r"\b(nude|naked|nipples?|topless|bottomless|areolae?|breasts out|no bra|no panties|"
    r"pussy|vagina|genitals?|anus|sex|cum|penis|spread legs|spread pussy|masturbation)\b"
)
_EXPLICIT = re.compile(r"\b(pussy|vagina|genitals?|anus|sex|cum|penis|spread pussy|masturbation)\b")
# Her identity comes from the LoRA; other hair/eye colours or extra people would break it.
_COLOURS = (
    r"(blonde|blond|platinum blonde|platinum|brown|white|silver|grey|gray|pink|blue|green|purple|orange|red|aqua|"
    r"light|dark|multicolored|golden|gold|amber|violet|hazel|yellow|auburn|ginger|teal|lavender|crimson|"
    r"magenta|cyan)"
)
_IDENTITY_CONFLICT = re.compile(
    rf"\b{_COLOURS} hair\b|\b(?!red){_COLOURS} eyes\b|^(short hair|long hair|hair down|loose hair|hair loose|ponytail)$"
)
_PEOPLE = re.compile(r"^(\d+\s*(girls?|boys?)|multiple (girls|boys)|male|man|men|boy|couple|group)$")
# Her body is fixed too, in her own photos and in every role-play: no other figure, height, skin or species.
_BODY_CONFLICT = re.compile(
    r"\b(small|medium|flat|huge|gigantic|large|big) breasts\b|^flat chest$|\b(slender|slim|thin|skinny|curvy|athletic|"
    r"muscular|chubby|plump|petite|toned|voluptuous|hourglass|lean|lithe|thick|tall|short) (build|figure|body|frame)\b|"
    r"^(tall|petite|short|curvy|slender|slim|skinny|athletic|muscular|chubby|plump|voluptuous|toned|lithe|thick|"
    r"tall female|short female|mature female|milf|older woman|abs|wide hips|narrow waist|thick thighs|long legs)$|"
    r"\b(dark|tan|tanned|pale|brown|olive) skin\b|^(tan|tanlines|dark-skinned female)$|tattoos?\b|"
    r"\bhorns?\b|^(demon |thin |cat |fox )?tail$|\b(wings|pointy ears|elf ears|animal ears|cat ears|fox ears|"
    r"fangs?|glowing eyes|heterochromia|freckles|scars?)\b"
)
# Hairstyles a role-play may change; hair colour, eyes, face and figure stay hers.
_HAIRSTYLE = re.compile(
    r"\b(bun|buns|hair bun|double bun|ponytail|side ponytail|high ponytail|braids?|braided|bob|bob cut|"
    r"short hair|medium hair|long hair|very long hair|hair down|loose hair|messy hair|undercut|wavy hair|waves|"
    r"curly hair|straight hair|sleek hair|hair up|updo|pigtails|hime cut|drill hair|sidelocks|"
    r"hair over shoulder|bangs|fringe)\b"
)


# Main garments of a scene outfit. In lewd and explicit photos they would keep her dressed, so the
# writer decides the clothing there; accessories (glasses, gloves, heels, stockings, jewelry) stay.
_GARMENT = re.compile(
    r"\b(shirt|blouse|skirt|dress|bodysuit|trousers|pants|jeans|shorts|hoodie|sweater|top|jacket|coat|blazer|"
    r"suit|uniform|attire|outfit|clothes|clothing|cardigan|sleeves|kimono|robe|gown|vest|leotard|corset|"
    r"bodice|turtleneck|jumpsuit|overalls)\b|\blatex\b(?!.*\b(gloves|boots|stockings|thighhighs)\b)"
)


_NUDE_WORDS = re.compile(r"\b(nude|naked|nothing on|wearing nothing|undressed|in the nude)\b", re.I)
_PARTLY_NUDE = re.compile(r"\b(half|partly|partially|semi|almost|nearly|not)[- ](nude|naked)\b", re.I)


def _nude_requested(spec: ImageSpec) -> bool:
    """A lewd or explicit photo whose description has her fully nude (accessories aside)."""
    text = spec.description or ""
    return int(spec.spice) >= 2 and bool(_NUDE_WORDS.search(text)) and not _PARTLY_NUDE.search(text)


def roleplay_look(look: str, spice: int = 0) -> tuple[list[str], list[str]]:
    """Shiori in costume: her core identity plus the scene's hairstyle, glasses, makeup and clothes.

    Returns the identity tags and extra negative tags. Tags that would change her hair colour,
    eyes, face or body are dropped; a scene hairstyle replaces her usual twintails. From spice 2
    the outfit's main garments are left to the photo itself, so a nude photo is not drawn dressed.
    """
    core = split_tags(persona.APPEARANCE.get("core", {}).get("tags", ""))
    extra = [
        t
        for t in split_tags(look)
        if not (_IDENTITY_CONFLICT.search(t) and not _HAIRSTYLE.search(t))
        and not _BODY_CONFLICT.search(t)
        and not re.search(rf"\b{_COLOURS} hair\b|\beyes\b", t)
        and not (spice >= 2 and _GARMENT.search(t) and not _HAIRSTYLE.search(t))
    ]
    styles = [t for t in extra if _HAIRSTYLE.search(t) and t != "twintails"]
    negative = []
    if styles:
        core = [t for t in core if t != "twintails"]
        negative.append("twintails")
        if any(re.search(r"bangs|fringe", t) for t in styles):
            core = [t for t in core if t != "blunt bangs"]
    return list(dict.fromkeys(core + extra)), negative


_THINKING = re.compile(r"<(think|thinking)>.*?(</\1>|\Z)", re.S | re.I)
_WIDE = {"wide image", "landscape", "wide shot", "horizontal"}

WRITER_SYSTEM = (
    "You write prompts for an anime image model (NoobAI-XL) using danbooru tags. Every picture is a photo of "
    "the same adult woman; her face, hair, eyes and figure are added automatically, so never describe them. "
    "Write 15-35 comma-separated danbooru tags that capture the photo: framing and camera angle (portrait, "
    "upper body, cowboy shot, full body, close-up, from behind, from above, from below, pov, selfie; pick one "
    "framing that fits the shot), outfit "
    "or nudity, pose and what her hands are doing, expression, setting, lighting and mood. If the photo is "
    "about a specific body part, choose framing and pose that clearly show it. "
    "Spice levels: 0 safe, 1 suggestive, 2 lewd (lingerie, topless), 3 explicit (full nudity and genitals are "
    "fine). Add the tag 'wide image' only if a horizontal picture suits the shot. "
    "Keep to the description: its place, pose and clothes must all be in the tags; never swap in a different "
    "setting or pose. "
    "Output only the tags, on one line."
)


@dataclass
class ImageSpec:
    spice: int
    tags: list[str] = field(default_factory=list)
    orientation: Literal["portrait", "landscape", "square"] = "portrait"
    seed: int | None = None
    description: str = ""


_FILLER = {"okay", "ok", "first", "so", "then", "next", "sure", "hmm", "alright", "well", "also", "and"}
# Section headers the tag writer sometimes emits as tags ("appearance, clothing, pose, ...").
_CATEGORY_WORDS = {
    "general",
    "appearance",
    "clothing",
    "clothes",
    "outfit",
    "pose",
    "poses",
    "content",
    "setting",
    "background",
    "expression",
    "composition",
    "lighting",
    "character",
    "scene",
    "camera",
    "framing",
    "location",
    "action",
    "emotion",
    "accessories",
    "body",
    "hair",
    "eyes",
    "quality",
    "style",
    "tags",
}


def split_tags(text: str) -> list[str]:
    """Parse free model output into clean danbooru tags; drop prose and junk."""
    text = re.sub(r"<[^>]*>", " ", text or "").replace("\n", ",")
    out = []
    for raw in text.split(","):
        tag = raw.strip().strip("\"'`*[]{}.;").rstrip(":").lower().replace("_", " ")
        tag = re.sub(r"^(\d+[.)]|[-•])\s*", "", tag)
        tag = re.sub(r"^[a-z ]{2,20}:\s*(?=\w)", "", tag)  # "tags: portrait", "expression: smile"
        if tag in _FILLER or re.match(r"(probably|maybe|i |let me|so |then )", tag):
            continue
        tag = re.sub(r"\s+", " ", tag).strip()
        if (
            not tag
            or len(tag) > 48
            or len(tag.split()) > 5
            or not re.fullmatch(r"[a-z0-9 ()'\-:!?^/.]+", tag)
        ):
            continue
        out.append(tag)
    return list(dict.fromkeys(out))


def _allowed(tags: list[str], spice: int, *, fixed_identity: bool = True) -> list[str]:
    out = []
    for tag in tags:
        if (
            "young" in tag
            or (fixed_identity and _IDENTITY_CONFLICT.search(tag))
            or (fixed_identity and _PEOPLE.match(tag))
            or re.fullmatch(r"spice ?\d|rating.*|mood", tag)
            or tag in _CATEGORY_WORDS
        ):
            continue
        if (spice < 2 and _NUDITY.search(tag)) or (spice < 3 and _EXPLICIT.search(tag)):
            continue
        out.append(tag)
    return safety.filter_tags(out)


async def plan_image(
    llm: Any,
    description: str,
    spice: int,
    *,
    mood_label: str = "",
    context: str = "",
    rng: Any = None,
    think: bool = False,
    identity: Any = None,
    studio: bool = False,
) -> ImageSpec:
    """Let the chat model write the tags for this photo."""
    rng = rng or random
    spice = max(0, min(3, int(spice)))
    prompt = (
        f"Photo she is sending (spice {spice}): {description[:800]}\n"
        + (
            f"What he said recently (only for what he asked to see; the description wins):\n{context[-800:]}\n"
            if context
            else ""
        )
        + "Tags:"
    )
    writer = WRITER_SYSTEM
    if studio:
        writer = (
            "Write danbooru tags for this picture request. All people must be adults aged 20 or older. "
            "Write 15-35 comma-separated tags for subjects, appearance, framing, pose, clothing, setting and lighting. "
            "Spice levels: 0 safe, 1 suggestive, 2 lewd, 3 explicit. Output only tags."
        )
        prompt = f"Picture request (spice {spice}): {description[:2000]}\nTags:"
    elif identity is not None and identity.mode == "roleplay":
        writer = (
            "Write 15-35 comma-separated danbooru tags for the current scene picture. "
            "All people are adults 20 or older. Follow the character look and scene below; "
            "never substitute a different character, default outfit, place or hairstyle. "
            "Her face, hair colour, eyes and figure are added automatically: never write tags for them. "
            "Output only tags."
        )
    if identity is not None:
        # A role-play is Shiori in costume: the writer sees only what the scene may change.
        look = (
            ", ".join(t for t in roleplay_look(identity.look, spice)[0] if t not in {"1girl", "solo"})
            if identity.mode == "roleplay"
            else identity.look
        )
        prompt += f"\nCharacter appearance: {look}\nScene setting: {identity.setting}"
    tags: list[str] = []
    for thinking in (True, False) if think else (False,):
        try:
            async with llm.gpu_lock:
                text = await llm.chat(
                    [{"role": "system", "content": writer}, {"role": "user", "content": prompt}],
                    temperature=0.4,
                    **({"think": True, "max_tokens": 1200} if thinking else {"max_tokens": 220}),
                )
        except Exception as exc:
            if name := missing_model(exc):
                log.error("tag writing failed: model %s is not downloaded", name)
                break
            log.exception("tag writing failed")
            continue
        # Models without native thinking reason inline; a cut-off block holds no tags at all.
        tags = split_tags(_THINKING.sub("", text or ""))
        if len(tags) >= 5:
            break
        log.warning(
            "tag writer returned %d usable tags%s",
            len(tags),
            "; retrying without thinking" if thinking else "",
        )
    tags = tags or split_tags(description)
    wide = any(t in _WIDE for t in tags)
    tags = [t for t in tags if t not in _WIDE][:40]
    return ImageSpec(
        spice=spice,
        tags=tags,
        orientation="landscape" if wide else "portrait",
        seed=rng.getrandbits(63),
        description=description,
    )


def quality_tags(cfg: Any) -> list[str]:
    """Quality tags for the configured checkpoint (some models want their own), else the persona's."""
    from .models import image_model

    model = image_model(cfg["image"].get("checkpoint", ""))
    if model is not None and model.quality:
        return split_tags(model.quality)
    return split_tags(persona.APPEARANCE.get("core", {}).get("quality", ""))


def compose_prompt(
    spec: ImageSpec, cfg: Any, *, identity: Any = None, subject_none: bool = False
) -> tuple[str, str]:
    """Identity + rating + her tags + quality; the negative carries anatomy and age guards."""
    if identity is None and not subject_none:
        from .identity import shiori_identity

        identity = shiori_identity(cfg)
    prefs = preferences.load()["image"]
    spice = max(0, min(3, int(spec.spice)))
    core = persona.APPEARANCE.get("core", {})
    custom = subject_none or (identity is not None and identity.mode == "roleplay")
    role_negative: list[str] = []
    head: list[str] = []
    if subject_none:
        pass
    elif identity is not None and identity.mode == "roleplay":
        # Every role-play is Shiori playing a part: her LoRA and core look, the scene's costume.
        head, role_negative = roleplay_look(identity.look, spice)
        trigger = split_tags(cfg["image"].get("lora_trigger", ""))
        head = list(dict.fromkeys(trigger + head))
    elif identity is not None:
        head = split_tags(cfg["image"].get("lora_trigger", "")) if identity.use_her_face else []
        look = split_tags(identity.look)
        # Shiori's core tags already start with her LoRA trigger and "1girl, solo"; keep that order.
        head += look if {"1girl", "solo"} <= set(look) else split_tags("1girl, solo") + look
    # Identity tags need the same spice and age checks as writer tags.
    pos = _allowed(head, spice, fixed_identity=False) + split_tags(RATINGS[spice])
    # The writer's tags never change who she is; in a scene the persona's hairstyle wins too.
    writer_tags = [
        t
        for t in _allowed(spec.tags, spice, fixed_identity=not subject_none)
        if subject_none or not _BODY_CONFLICT.search(t)
    ]
    if _nude_requested(spec):
        # A nude photo: the writer still tends to add the outfit ("red dress", "white shirt"), which keeps
        # her dressed. Accessories it names (glasses, gloves, heels, stockings) stay.
        writer_tags = [t for t in writer_tags if not _GARMENT.search(t)] + ["nude", "completely nude"]
        role_negative = [*role_negative, "clothes", "dress", "shirt", "skirt"]
    pos += writer_tags
    if identity is not None:
        pos += _allowed(split_tags(identity.setting), spice, fixed_identity=False)
    pos += quality_tags(cfg) + split_tags("adult" if subject_none else safety.AGE_POSITIVE)
    # Explicit user additions can supply style and identity details as well.
    # The final safety and negative filters still apply to these tags.
    if not custom:
        pos += split_tags(", ".join(prefs["extra_tags"]))
    base_negative = split_tags(core.get("negative", ""))
    if subject_none:
        base_negative = [t for t in base_negative if not _PEOPLE.match(t)]
    neg = list(
        dict.fromkeys(
            base_negative
            + role_negative
            + split_tags(SPICE_NEGATIVE[spice])
            + split_tags(safety.AGE_NEGATIVE)
            + split_tags(", ".join(prefs["blocked_tags"]))
        )
    )
    blocked = set(neg)
    pos = [t for t in dict.fromkeys(safety.filter_tags(pos)) if t not in blocked]
    return ", ".join(pos), ", ".join(neg)


# Each detailer pass resamples a crop. With the full prompt, a crop of her chest or crotch gets the
# photo's other subjects painted into it (a gagged mouth, a face), so hand and NSFW crops get
# focused prompts. Faces keep the full prompt: expression and identity tags belong there.
_DETAIL_TAGS = {
    "hand": (
        "hands, detailed hands, five fingers, detailed fingers, fingernails",
        "extra fingers, missing fingers, fused fingers, deformed hands",
    ),
    # Nipple and genital crops get separate prompts: one shared prompt drew genitals onto a breast.
    "nipple": (
        "breasts, nipples, areolae, detailed nipples, detailed skin",
        "pussy, vagina, genitals, anus, face, mouth, lips, teeth, tongue, eyes, gag, text, censored",
    ),
    "genital": (
        "pussy, detailed pussy, labia, clitoris, anus, anatomically correct, detailed skin",
        "nipples, breasts, face, mouth, lips, teeth, tongue, eyes, gag, text, censored, mosaic censoring, bar censor",
    ),
}


def compose_detail_prompts(spec: ImageSpec, cfg: Any) -> dict[str, tuple[str, str]]:
    """Focused positive/negative prompts for the hand and NSFW detailer passes."""
    core = persona.APPEARANCE.get("core", {})
    spice = max(0, min(3, int(spec.spice)))
    quality = quality_tags(cfg) + split_tags(safety.AGE_POSITIVE)
    base_neg = split_tags(core.get("negative", "")) + split_tags(safety.AGE_NEGATIVE)
    out = {}
    for kind, (pos, neg) in _DETAIL_TAGS.items():
        positive = split_tags(RATINGS[spice]) + split_tags(pos) + quality
        positive = list(dict.fromkeys(safety.filter_tags(positive)))
        out[kind] = (", ".join(positive), ", ".join(dict.fromkeys(base_neg + split_tags(neg))))
    return out
