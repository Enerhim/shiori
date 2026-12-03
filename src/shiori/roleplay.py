"""Role-play drafts, immutable session snapshots, and portrait sets."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from . import config, safety
from .identity import roleplay_identity
from .image_prompt import ImageSpec, split_tags

FIELDS = ("persona", "scene", "user_pov", "look", "setting", "opening")
LISTS = ("romance", "likes", "dislikes", "limits")
# The writer runs in three steps: long free-text fields are written one at a time
# (a 12B model writes them much shorter inside one JSON object), then the short
# fields as JSON with the persona and scene in view.
WRITER_SYSTEM = """You write role-play characters and scenes for a private role-play app for adults. The user's girlfriend, Shiori, plays the character with him; he plays himself in the role the scene gives him. Everyone in the scene is an adult (20 or older), clearly and explicitly; a costume or uniform never makes anyone younger. No real people.
Never mention school, teenage years or childhood, not even as backstory.
His notes are the brief: keep every detail he gives, weave in what he is into and her likes where they fit, and never contradict his limits (a limit always wins). Write vivid, specific, natural English without purple prose; never lean on the same adjective twice ("delicious", "sinful"). Plain prose: no headings, lists, labels or markdown. Reply with only the requested text."""

PERSONA_TASK = """Write the character sheet for her: {min_words}-{max_words} words of flowing prose addressed to her in the second person. Start with "You are {name}, " and her age.
It is a briefing she reads before playing the part, not a story: no dialogue, no quotation marks, no events happening, nothing about what he says or does.
Cover: her look in this scene (hairstyle, glasses if any, makeup, the exact outfit); her personality and a little history; how she talks (tone, the pet names she uses for him, verbal habits, how much she swears); what she wants from him in this scene and how she treats him; what gets her flustered or excited. {face_rule}
Style example (a different character, much shorter): You are Lena, 33, a tattoo artist, your black hair pulled into a messy high ponytail, tonight in a cropped tank top and ripped black jeans. You are patient, dry and impossible to fluster. You call him "kid" when you are amused and "good boy" when he earns it, and you swear casually. You want him nervous, and you like to watch him wait."""

SCENE_TASK = """Here is her character sheet:
{persona}

Now write the scene briefing for her: {min_words}-{max_words} words, present tense, addressed to her in the second person ("You are in ..."). Start with "You are in".
It is a briefing, not a story: no dialogue, no quotation marks, and never write what he says, does, thinks or feels; describe only the situation as it stands when the scene begins.
Cover: where and when it is; what the place looks, sounds and smells like; who he is in this scene and how the two of you know each other; what happened just before; the tension or goal of the scene; and two or three ways it could go. Concrete details she can use. Stay consistent with the character sheet."""

REST_TASK = """Character sheet:
{persona}

Scene briefing:
{scene}

Write the remaining fields as JSON:
- user_pov: 70-140 words for him, addressed to him in the second person ("You're ..."). Who he is here, where he is, who she is to him, what just happened, and what he might do first. No spoilers of her plans.
- look: 10-20 comma-separated danbooru tags for her appearance in this scene only: hairstyle, glasses if she wears them, makeup, accessories, every visible piece of clothing. Never hair colour, eye colour or body tags. {face_rule}
- setting: 5-12 comma-separated danbooru tags for the place and lighting."""

OPENING_TASK = """Character sheet:
{persona}

Scene briefing:
{scene}

Write her first message to him, as {name}: {min_words}-{max_words} words, one or two short paragraphs, exactly like a chat role-play message.
- Her actions go in *asterisks*, in the first person ("*I lean closer*"). Never refer to her by name or as "she".
- Her spoken words are plain text without quotation marks, said to him as "you".
- Never narrate what he hears, sees, does, says or feels. No inner thoughts, no plans, no options.
- End on something he can answer.
Example of the style (a different scene): *I lean against the doorframe, keys dangling from one finger.* Two months late, sweetheart. *I step inside and kick the door shut behind me.* So tell me, how exactly do you plan to make it up to me?"""


# Every persona is Shiori playing a part: the app keeps her face, hair colour, eyes and figure in every
# picture, so the writing must match them. Only the hairstyle, glasses, makeup and clothes change.
def face_rule() -> str:
    """The writer's rule that keeps every character in Shiori's own face and body."""
    from .image_prompt import _HAIRSTYLE
    from .persona import APPEARANCE

    core = [t.strip() for t in APPEARANCE.get("core", {}).get("tags", "").split(",")]
    features = [t for t in core if t and t not in ("1girl", "solo") and not _HAIRSTYLE.search(t)]
    return (
        "Shiori is playing this part, so the character has Shiori's own face and body"
        + (f": {', '.join(features)}" if features else "")
        + ", her usual figure. "
        "Only her hairstyle (bun, ponytail, bob, loose, braids, and so on), glasses, makeup and clothes "
        "change for the scene. Never give her another hair colour, eye colour, body type, height, skin, "
        "tattoos, horns, a tail or any other feature Shiori does not have."
    )


REST_FIELDS = ("user_pov", "look", "setting")
REST_SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "string"} for k in REST_FIELDS},
    "required": list(REST_FIELDS),
    "additionalProperties": False,
}
LENGTHS = {"persona": (200, 300), "scene": (300, 450), "opening": (40, 120)}
PROSE_TOKENS = {"persona": 700, "scene": 900, "opening": 260}

EXPRESSIONS = {
    "avatar": "light smile",
    "sleepy": "sleepy, half-closed eyes, yawning, drowsy, messy hair",
    "affectionate": "gentle smile, light blush, head tilt, warm eyes",
    "happy": "happy, smile, open mouth, :d, bright eyes",
    "playful": "grin, one eye closed, tongue out, playful",
    "flirty": "smirk, half-closed eyes, blush, finger to lips, seductive smile",
    "heated": "heavy blush, half-closed eyes, parted lips, bedroom eyes",
    "hurt": "sad, teary eyes, tears, frown, looking down, trembling lips",
    "angry": "angry, frown, clenched teeth, v-shaped eyebrows, glaring",
    "annoyed": "annoyed, pout, side glance, unamused, raised eyebrow",
    "worried": "worried, furrowed brow, frown, nervous, hand on own chest",
    "lonely": "lonely, sad smile, looking away, downcast eyes, melancholy",
    "jealous": "jealous, pout, puffed cheeks, glaring, narrowed eyes, blush",
    "embarrassed": "embarrassed, full-face blush, wavy mouth, looking away, flustered",
    "proud": "smug, closed eyes, confident smile, hand on hip, chin up",
    "bored": "bored, expressionless, half-closed eyes, head rest, sigh",
}


async def run_io(function: Callable, *args: Any) -> Any:
    """Finish filesystem work before cancellation can release its owning job."""
    task = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


def swap_directory(staging: Path, target: Path) -> None:
    """Publish a complete directory with one Linux atomic rename/exchange."""
    if not target.exists():
        os.replace(staging, target)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(staging), -100, os.fsencode(target), 2):
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(target))


def checked_text(value: Any, field: str, *, required: bool = False) -> str:
    if not isinstance(value, str) or len(value) > 30000:
        raise ValueError(f"{field} must be text of at most 30000 characters")
    value = value.strip()
    if required and not value:
        raise ValueError(f"{field} is empty")
    if term := safety.prose_blocked_term(value):
        raise ValueError(f'{field} contains blocked content ("{term}": adults only)')
    return value


def validate_inputs(raw: Any) -> dict:
    if not isinstance(raw, dict) or set(raw) - {"description", "scenario", *LISTS}:
        raise ValueError("invalid role-play inputs")
    out = {}
    for key in ("description", "scenario"):
        checked_text(raw.get(key, ""), key)
        out[key] = raw.get(key, "")
    for key in LISTS:
        items = raw.get(key, [])
        if not isinstance(items, list) or len(items) > 60:
            raise ValueError(f"{key} must be a list of at most 60 strings")
        for item in items:
            checked_text(item, key, required=True)
            if len(item) > 200:
                raise ValueError(f"{key} items must be at most 200 characters")
        out[key] = list(items)
    return out


def validate_generated(raw: Any) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("writer did not return an object")
    out = {k: checked_text(raw.get(k), k, required=True) for k in FIELDS}
    for key in ("look", "setting"):
        out[key] = ", ".join(safety.filter_tags(split_tags(out[key])))
        if not out[key]:
            raise ValueError(f"{key} has no usable tags")
    return out


def _brief(inputs: dict, title: str, character: str) -> str:
    lines = [f"Title: {title}", f"Character name: {character or 'Invent one'}"]
    labels = {
        "description": "Who she is",
        "scenario": "The scenario",
        "romance": "What he is into",
        "likes": "Her likes",
        "dislikes": "Her dislikes",
        "limits": "Limits (never cross)",
    }
    for key, label in labels.items():
        value = inputs.get(key)
        if value:
            lines.append(f"{label}: " + ("; ".join(value) if isinstance(value, list) else value))
    return "The user's notes:\n" + "\n".join(lines)


def _clean_prose(text: str, field: str = "") -> str:
    """Drop labels, title lines, bold markers and wrapping quotes the model adds."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    text = re.sub(r"^\s*\*\*[^*\n]{1,120}\*\*\s*\n+", "", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text, flags=re.S)
    text = re.sub(
        r"^(?:persona|scene|character sheet|scene briefing|opening)\s*[:\-]\s*", "", text, flags=re.I
    )
    text = text.strip().strip('"').strip()
    # A closing question to the reader ("What will your opening move be?") is chat, not briefing.
    paragraphs = text.split("\n")
    if (
        field != "opening"
        and len(paragraphs) > 1
        and paragraphs[-1].strip().endswith("?")
        and len(paragraphs[-1].split()) < 25
    ):
        text = "\n".join(paragraphs[:-1]).strip()
    return text


def _problem(field: str, text: str, name: str) -> str | None:
    """What to ask the writer to fix in a draft, or None if it is usable."""
    words = len(text.split())
    low, high = LENGTHS[field]
    if words < low * 0.8:
        return f"That is only {words} words. Rewrite it in full, {low}-{high} words, adding concrete detail."
    if field == "opening":
        if words > high * 1.4:
            return f"That is {words} words. Rewrite it at most {high} words, one or two short paragraphs."
        if (name and re.search(rf"\*[^*]*\b{re.escape(name.split()[-1])}\b[^*]*\*", text)) or re.search(
            r"\*\s*she\b", text, re.I
        ):
            return 'Rewrite it with every action in the first person ("*I ...*"), never her name or "she".'
    elif len(re.findall(r"(?m)^\s*(?:[-*\u2022]|\d+[.)]|[A-Z][\w &/]{1,30}:)\s", text)) >= 3:
        return "Rewrite it as flowing prose paragraphs: no lists, labels or headings."
    elif field == "persona" and not text.lstrip().startswith("You are"):
        return f'Rewrite it starting with "You are {name or "<her name>"}, <age>", addressed to her as a briefing.'
    elif text.count('"') >= 4 or text.count("“") >= 2:
        return "Rewrite it as a briefing without any dialogue or quotation marks: describe, do not narrate."
    return None


async def _prose(llm: Any, brief: str, task: str, field: str, name: str, lock: Any) -> str:
    messages = [
        {"role": "system", "content": WRITER_SYSTEM},
        {"role": "user", "content": f"{brief}\n\n{task}"},
    ]
    model = getattr(llm, "writer_model", None)
    async with lock:
        text = _clean_prose(
            await llm.chat(messages, model=model, max_tokens=PROSE_TOKENS[field], temperature=0.75), field
        )
    if fix := _problem(field, text, name):
        # One correction pass: small models drift into stories or stop early.
        messages += [{"role": "assistant", "content": text}, {"role": "user", "content": fix}]
        async with lock:
            retry = _clean_prose(
                await llm.chat(messages, model=model, max_tokens=PROSE_TOKENS[field], temperature=0.75), field
            )
        if retry and (_problem(field, retry, name) is None or _problem(field, text, name) is not None):
            text = retry
    return text


def _opening_name(persona: str, character: str) -> str:
    if character:
        return character
    found = re.match(r"\s*You are ([A-Z][\w\'-]+(?: [A-Z][\w\'-]+)?)", persona)
    return found.group(1) if found else ""


async def _write(llm: Any, brief: str, character: str, face_rule: str, lock: Any) -> dict:
    persona = await _prose(
        llm,
        brief,
        PERSONA_TASK.format(
            name=character or "her name",
            min_words=LENGTHS["persona"][0],
            max_words=LENGTHS["persona"][1],
            face_rule=face_rule,
        ),
        "persona",
        "",
        lock,
    )
    checked_text(persona, "persona", required=True)
    scene = await _prose(
        llm,
        brief,
        SCENE_TASK.format(persona=persona, min_words=LENGTHS["scene"][0], max_words=LENGTHS["scene"][1]),
        "scene",
        "",
        lock,
    )
    checked_text(scene, "scene", required=True)
    name = _opening_name(persona, character)
    opening = await _prose(
        llm,
        brief,
        OPENING_TASK.format(
            persona=persona,
            scene=scene,
            name=name or "her",
            min_words=LENGTHS["opening"][0],
            max_words=LENGTHS["opening"][1],
        ),
        "opening",
        name,
        lock,
    )
    async with lock:
        rest = await llm.structured(
            f"{brief}\n\n" + REST_TASK.format(persona=persona, scene=scene, face_rule=face_rule),
            REST_SCHEMA,
            system=WRITER_SYSTEM,
            use_chat_model=True,
            model=getattr(llm, "writer_model", None),
            temperature=0.7,
            max_tokens=700,
        )
    return validate_generated({"persona": persona, "scene": scene, "opening": opening, **(rest or {})})


async def generate_text(
    inputs: dict, title: str, character: str, use_her_face: bool = True, *, llm: Any
) -> dict:
    inputs = validate_inputs(inputs)
    title = checked_text(title, "title", required=True)
    character = checked_text(character, "character")
    brief = _brief(inputs, title, character)
    rule = face_rule()  # use_her_face is kept for old callers; every persona is Shiori now
    writer = getattr(llm, "writer_model", None)
    if not writer or writer == getattr(llm, "chat_model", writer):
        # Same model as chat: lock per call, so chat replies can run in between.
        return await _write(llm, brief, character, rule, llm.gpu_lock)
    # A separate writer model: swap once. Evict the chat model, write everything, then evict the
    # writer and bring the chat model back, all under one GPU lock (chat waits for the writer).
    async with llm.gpu_lock:
        await llm.unload_gpu_models()
        try:
            return await _write(llm, brief, character, rule, contextlib.nullcontext())
        finally:
            await llm.unload_gpu_models()
            if not await llm.reload_if_split():
                await llm.warm()


class Roleplays:
    def __init__(self, db: Any, data_dir: Path | None = None):
        self.db = db
        self.data_dir = Path(data_dir if data_dir is not None else config.DATA_DIR)
        self.root = self.data_dir / "roleplays"
        self.defaults = self.data_dir / "roleplay_defaults"

    def active(self) -> dict | None:
        sid = self.db.kv_get("active_rp_session")
        return self.db.one("SELECT * FROM rp_sessions WHERE id=? AND ended IS NULL", (sid,)) if sid else None

    def get(self, rid: int) -> dict:
        row = self.db.one("SELECT * FROM roleplays WHERE id=?", (rid,))
        if row is None:
            raise ValueError("role-play does not exist")
        return self.with_portraits(row)

    def with_portraits(self, row: dict) -> dict:
        directory = self.root / row["slug"]
        return row | {"portraits": {p.stem: str(p) for p in directory.glob("*.png") if p.is_file()}}

    def list(self) -> list[dict]:
        return [self.with_portraits(r) for r in self.db.query("SELECT * FROM roleplays ORDER BY id")]

    def create(
        self, title: str, character: str = "", inputs: dict | None = None, use_her_face: bool = True
    ) -> dict:
        title = checked_text(title, "title", required=True)
        character = checked_text(character, "character")
        inputs = validate_inputs(inputs or {})
        if type(use_her_face) is not bool:
            raise ValueError("use_her_face must be a boolean")
        use_her_face = True  # every persona is Shiori in costume; the flag stays for old clients
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60] or "scene"
        if self.db.one("SELECT id FROM roleplays WHERE slug=?", (slug,)):
            slug += "-" + uuid.uuid4().hex[:8]
        now = time.time()
        rid = self.db.execute(
            "INSERT INTO roleplays(slug,title,character,inputs,use_her_face,created,updated) "
            "VALUES(?,?,?,?,?,?,?)",
            (slug, title, character, json.dumps(inputs), int(use_her_face), now, now),
        ).lastrowid
        return self.get(rid)

    def update(self, rid: int, fields: dict) -> dict:
        self.get(rid)
        allowed = {"title", "character", "inputs", "use_her_face", "builtin", "portrait_seed", *FIELDS}
        if not fields or set(fields) - allowed:
            raise ValueError("unknown or empty role-play fields")
        values = {}
        for key, value in fields.items():
            if key == "inputs":
                values[key] = json.dumps(validate_inputs(value))
            elif key in ("use_her_face", "builtin"):
                if type(value) is not bool:
                    raise ValueError(f"{key} must be a boolean")
                values[key] = 1 if key == "use_her_face" else int(value)  # her face is not optional
            elif key == "portrait_seed":
                if type(value) is not int or not 0 <= value < 2**63 - 8:
                    raise ValueError("invalid portrait seed")
                values[key] = value
            else:
                values[key] = checked_text(value, key, required=key == "title")
                if key in ("look", "setting"):
                    values[key] = ", ".join(safety.filter_tags(split_tags(values[key])))
        if not self.get(rid)["character"] and "persona" in values and "character" not in fields:
            match = re.search(r"\bYou are\s+([^,\n]+)", values["persona"], re.I)
            if match:
                values["character"] = match.group(1).strip()
        values["updated"] = time.time()
        # Edits need another explicit ready action; active sessions keep their snapshots.
        values["status"] = "draft"
        self.db.execute(
            "UPDATE roleplays SET " + ",".join(k + "=?" for k in values) + " WHERE id=?",
            (*values.values(), rid),
        )
        return self.get(rid)

    def ready(self, rid: int) -> dict:
        row = self.get(rid)
        for key in ("persona", "scene", "user_pov", "look", "opening"):
            checked_text(row[key], key, required=True)
        if not row["character"]:
            match = re.search(r"\bYou are\s+([^,\n]+)", row["persona"], re.I)
            if not match:
                raise ValueError("set the character name before marking ready")
            self.update(rid, {"character": match.group(1).strip()})
        self.db.execute("UPDATE roleplays SET status='ready',updated=? WHERE id=?", (time.time(), rid))
        return self.get(rid)

    def delete(self, rid: int) -> None:
        row = self.get(rid)
        active = self.active()
        if active and active["roleplay_id"] == rid:
            raise ValueError("cannot delete the active role-play")
        shutil.rmtree(self.root / row["slug"], ignore_errors=True)
        self.db.execute("DELETE FROM roleplays WHERE id=?", (rid,))

    def freeze_defaults(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".rp-defaults-", dir=self.data_dir))
        try:
            rows = []
            for row in self.list():
                if not row["builtin"]:
                    continue
                row = {k: v for k, v in row.items() if k not in ("id", "portraits")}
                rows.append(row)
                source = self.root / row["slug"]
                if source.is_dir():
                    shutil.copytree(source, staging / row["slug"])
            (staging / "defaults.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
            swap_directory(staging, self.defaults)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def reset(self) -> list[dict]:
        if self.active():
            raise ValueError("cannot reset role-plays during an active session")
        path = self.defaults / "defaults.json"
        if not path.is_file():  # nothing frozen yet: the scenes bundled with the persona
            path = config.persona_path("roleplays.json")
        rows = json.loads(path.read_text()) if path.is_file() else []
        columns = (
            "slug",
            "title",
            "character",
            "inputs",
            *FIELDS,
            "use_her_face",
            "builtin",
            "status",
            "portrait_seed",
            "created",
            "updated",
        )
        if not isinstance(rows, list):
            raise ValueError("defaults must be a list")
        slugs = set()
        for row in rows:
            if not isinstance(row, dict) or not set(columns) <= set(row):
                raise ValueError("incomplete role-play default")
            slug = row["slug"]
            if not isinstance(slug, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", slug) or slug in slugs:
                raise ValueError("invalid or duplicate default slug")
            slugs.add(slug)
            validate_inputs(row["inputs"])
            for key in ("title", "character", *FIELDS):
                checked_text(row[key], key, required=key == "title")
            if (
                row["status"] not in ("draft", "ready")
                or row["use_her_face"] not in (0, 1)
                or row["builtin"] not in (0, 1)
            ):
                raise ValueError("invalid default status or flags")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".rp-reset-", dir=self.data_dir))
        swapped = False
        try:
            for row in rows:
                source = self.defaults / row["slug"]
                if source.is_dir():
                    shutil.copytree(source, staging / row["slug"])
            with self.db._lock:
                if self.active():
                    raise ValueError("cannot reset role-plays during an active session")
                self.db.execute("BEGIN IMMEDIATE")
                try:
                    self.db.execute("DELETE FROM roleplays")
                    for row in rows:
                        self.db.execute(
                            "INSERT INTO roleplays("
                            + ",".join(columns)
                            + ") VALUES("
                            + ",".join("?" for _ in columns)
                            + ")",
                            [
                                json.dumps(row[k]) if k == "inputs" else 1 if k == "use_her_face" else row[k]
                                for k in columns
                            ],
                        )
                    swap_directory(staging, self.root)
                    swapped = True
                    self.db.execute("COMMIT")
                except BaseException:
                    self.db.execute("ROLLBACK")
                    if swapped and staging.exists():
                        swap_directory(staging, self.root)
                    raise
            return self.list()
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def seed_defaults(self) -> None:
        """Install the default scenes once, on the very first start."""
        if self.db.kv_get("rp_seeded") or self.db.one("SELECT id FROM roleplays LIMIT 1"):
            return
        self.reset()
        self.db.kv_set("rp_seeded", True)

    async def portraits(self, rid: int, images: Any, progress: Any) -> dict:
        row = self.get(rid)
        if not row["look"] or not row["setting"]:
            raise ValueError("generate or set look and setting first")
        self.root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix="." + row["slug"] + "-", dir=self.root))
        target = self.root / row["slug"]
        identity = roleplay_identity({"snapshot": row})
        seed = row["portrait_seed"] if row["portrait_seed"] is not None else uuid.uuid4().int % (2**63 - 8)
        try:
            jobs = []
            for label, expression in EXPRESSIONS.items():
                spec = ImageSpec(
                    1 if label in ("flirty", "heated") else 0,
                    split_tags(expression + ", upper body, looking at viewer, soft lighting, portrait"),
                    seed=seed,
                    description=row["title"],
                )
                # Portraits are shown small (sidebar, manager grid): skip the hires pass, ~2x faster.
                jobs.append(
                    {
                        "spec": spec,
                        "identity": identity,
                        "lora": True,
                        "upscale": False,
                        "destination": staging / f"{label}.png",
                        **(
                            {"base_image": staging / "avatar.png", "denoise": 0.62}
                            if label != "avatar"
                            else {}
                        ),
                    }
                )
            await images.render_batch(jobs, progress)

            def publish() -> None:
                for label in EXPRESSIONS:
                    if not (staging / f"{label}.png").is_file():
                        raise RuntimeError("incomplete portrait set")
                with Image.open(staging / "avatar.png") as image:
                    small = image.convert("RGB")
                    small.thumbnail((256, 256), Image.Resampling.LANCZOS)
                    small.save(staging / "avatar_small.png")
                # A deletion during generation must not recreate an orphaned set.
                self.get(rid)
                swap_directory(staging, target)
                self.db.execute(
                    "UPDATE roleplays SET portrait_seed=?,updated=? WHERE id=?", (seed, time.time(), rid)
                )

            await run_io(publish)
            return self.get(rid)
        finally:
            await run_io(shutil.rmtree, staging, True)
