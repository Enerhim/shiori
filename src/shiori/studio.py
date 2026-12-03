"""Socket-facing image studio jobs, independent of conversation delivery."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import asdict, fields, replace
from typing import Any

from . import safety
from .identity import Identity, roleplay_identity, shiori_identity
from .image_prompt import ImageSpec, plan_image
from .roleplay import checked_text


class Studio:
    def __init__(self, cfg: Any, db: Any, llm: Any, images: Any, roleplays: Any, broadcast: Any):
        self.cfg, self.db, self.llm = cfg, db, llm
        self.images, self.roleplays, self.broadcast = images, roleplays, broadcast
        self.jobs: dict[str, asyncio.Task] = {}

    def validate(self, request: dict) -> dict:
        if not self.cfg["image"]["enabled"]:
            raise ValueError("image generation is disabled")
        prompt = checked_text(request.get("prompt"), "prompt", required=True)
        count, spice = request.get("count", 1), request.get("spice", 0)
        if type(count) is not int or not 1 <= count <= 8:
            raise ValueError("count must be 1..8")
        if type(spice) is not int or not 0 <= spice <= 3:
            raise ValueError("spice must be 0..3")
        orientation = request.get("orientation", "portrait")
        if orientation not in ("portrait", "landscape", "square"):
            raise ValueError("invalid orientation")
        seed = request.get("seed")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63 - 8):
            raise ValueError("invalid seed")
        subject = request.get("subject", "shiori")
        if not isinstance(subject, str):
            raise ValueError("invalid subject")
        rid = None
        if subject == "shiori":
            identity = shiori_identity(self.cfg)
        elif subject == "none":
            identity = None
        else:
            row = self.db.one("SELECT * FROM roleplays WHERE slug=?", (subject,))
            if not row or not row["look"]:
                raise ValueError("subject role-play has no look or does not exist")
            identity = roleplay_identity({"snapshot": row})
            rid = row["id"]
        return {
            "prompt": prompt,
            "count": count,
            "spice": spice,
            "orientation": orientation,
            "seed": seed,
            "subject": subject,
            "identity": identity,
            "roleplay_id": rid,
        }

    async def run(self, job_id: str, options: dict) -> None:
        error = None
        try:
            async with self.images._job():
                spec = options.get("spec") or await plan_image(
                    self.llm,
                    options["prompt"],
                    min(options["spice"], safety.spice_allowed(self.db)),
                    studio=True,
                    identity=options["identity"],
                )
                spec.orientation = options["orientation"]
                seed = options["seed"] if options["seed"] is not None else (spec.seed or 0)
                jobs = [
                    {
                        "spec": replace(spec, seed=seed + i),
                        "identity": options["identity"],
                        "subject_none": options["subject"] == "none",
                        "lora": bool(options["identity"]),
                        "source": "studio",
                        "roleplay_id": options["roleplay_id"],
                        "metadata": {
                            "job_id": job_id,
                            "prompt": options["prompt"],
                            "subject": options["subject"],
                            "identity": asdict(options["identity"]) if options["identity"] else None,
                        },
                    }
                    for i in range(options["count"])
                ]

                async def progress(index, total, pct, path):
                    # The prompt rides along so a TUI opened mid-batch can label the job.
                    await self.broadcast(
                        {
                            "ev": "studio_progress",
                            "job_id": job_id,
                            "index": index,
                            "total": total,
                            "pct": pct,
                            "prompt": options["prompt"],
                        }
                    )
                    if path:
                        row = self.db.one("SELECT * FROM images WHERE path=?", (path,))
                        await self.broadcast(
                            {
                                "ev": "studio_image",
                                "job_id": job_id,
                                "image": row,
                                "prompt": options["prompt"],
                            }
                        )

                await self.images._render_batch_locked(jobs, progress)
        except asyncio.CancelledError:
            error = "cancelled"
            raise
        except Exception as exc:
            error = str(exc)
        finally:
            await self.broadcast(
                {"ev": "studio_done", "job_id": job_id, **({"error": error} if error else {})}
            )
            self.jobs.pop(job_id, None)

    def reroll(self, image_id: int, spawn: Any) -> str:
        row = self.db.get_image(image_id)
        if not row:
            raise ValueError("image does not exist")
        saved = row.get("spec") or {}
        subject = saved.get("subject", "shiori")
        session = (
            self.db.one("SELECT * FROM rp_sessions WHERE id=?", (row["session"],))
            if row.get("session")
            else None
        )
        identity = None
        if saved.get("identity"):
            # Saved with an older Identity: keep the fields this version still knows.
            known = {f.name for f in fields(Identity)}
            try:
                identity = Identity(**{k: v for k, v in saved["identity"].items() if k in known})
            except TypeError:
                identity = None
        elif session:
            identity = roleplay_identity(session)
            subject = session["snapshot"]["slug"]
        elif row.get("roleplay_id"):
            persona = self.roleplays.get(row["roleplay_id"])
            identity = roleplay_identity({"snapshot": persona})
            subject = persona["slug"]
        prompt = saved.get("description") or saved.get("prompt") or row["prompt"]
        # Validate through exactly the studio path, even for historical subjects.
        options = self.validate(
            {
                "prompt": prompt,
                "count": 1,
                "spice": row["spice"],
                "orientation": saved.get("orientation", "portrait"),
                "subject": "none" if subject == "none" else "shiori",
            }
        )
        if subject not in ("none", "shiori") and identity is None:
            options = self.validate(
                {
                    "prompt": prompt,
                    "spice": row["spice"],
                    "subject": subject,
                    "orientation": saved.get("orientation", "portrait"),
                }
            )
            identity = options["identity"]
        options.update(
            subject=subject,
            identity=identity if identity is not None else options["identity"],
            roleplay_id=row.get("roleplay_id"),
        )
        seed = uuid.uuid4().int % (2**63 - 8)
        if seed == row.get("seed"):
            seed = (seed + 1) % (2**63 - 8)
        options["seed"] = seed
        options["spec"] = ImageSpec(
            row["spice"], list(saved.get("tags") or []), options["orientation"], seed, prompt
        )
        if not options["spec"].tags:
            from .image_prompt import split_tags

            options["spec"].tags = split_tags(row["prompt"])
        return self._start(options, spawn)

    def start(self, request: dict, spawn: Any) -> str:
        return self._start(self.validate(request), spawn)

    def _start(self, options: dict, spawn: Any) -> str:
        job_id = uuid.uuid4().hex
        task = spawn(self.run(job_id, options), "shiori-studio-" + job_id)
        self.jobs[job_id] = task

        def finished(done):
            # Cancellation before the coroutine's first step never enters its finally block.
            if self.jobs.pop(job_id, None) is not None and done.cancelled():
                spawn(
                    self.broadcast({"ev": "studio_done", "job_id": job_id, "error": "cancelled"}),
                    "shiori-studio-cancelled",
                )

        task.add_done_callback(finished)
        return job_id

    def cancel(self, job_id: str) -> None:
        task = self.jobs.get(job_id)
        if not task:
            raise ValueError("studio job does not exist")
        task.cancel()
