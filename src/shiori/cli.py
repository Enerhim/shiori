"""Command line launcher, service installation, and socket-based commands."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import config
from .protocol import Client


async def _connectable() -> bool:
    try:
        _, writer = await asyncio.wait_for(asyncio.open_unix_connection(str(config.SOCKET_PATH)), timeout=1)
        writer.close()
        await writer.wait_closed()
        return True
    except (TimeoutError, OSError):
        return False


async def _run_command(*command: str) -> int:
    proc = await asyncio.create_subprocess_exec(*command)
    return await proc.wait()


async def ensure_daemon() -> None:
    """Start the installed user service or detach a process, then await its socket."""
    if await _connectable():
        return
    config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    user_unit = Path.home() / ".config/systemd/user/shiori.service"
    unit_exists = user_unit.exists() or any(
        (Path(p) / "shiori.service").exists() for p in ("/etc/systemd/user", "/usr/lib/systemd/user")
    )
    started = False
    if shutil.which("systemctl"):
        try:
            if not unit_exists:
                proc = await asyncio.create_subprocess_exec(
                    "systemctl",
                    "--user",
                    "cat",
                    "shiori.service",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                unit_exists = await proc.wait() == 0
            if unit_exists:
                started = await _run_command("systemctl", "--user", "start", "shiori") == 0
        except (OSError, subprocess.SubprocessError):
            pass
    if not started:

        def spawn() -> None:
            proc = subprocess.Popen(
                [sys.executable, "-m", "shiori.cli", "daemon"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                cwd=config.PROJECT_DIR,
            )
            # Reap on exit even if this CLI remains alive in the TUI for days.
            threading.Thread(target=proc.wait, name="shiori-daemon-reaper", daemon=True).start()

        await asyncio.to_thread(spawn)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if await _connectable():
            return
        await asyncio.sleep(0.2)
    raise RuntimeError(f"daemon did not start; check {config.LOG_FILE}")


def _systemd_quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%") + '"'


def install() -> None:
    """Install the explicitly requested user service and optional local symlinks."""
    cfg = config.load_config()
    unit = Path.home() / ".config/systemd/user/shiori.service"
    unit.parent.mkdir(parents=True, exist_ok=True)
    unit.write_text(
        "[Unit]\nDescription=Shiori local companion\nAfter=ollama.service\n\n[Service]\n"
        f"ExecStart={_systemd_quote(sys.executable)} -m shiori.cli daemon\n"
        f"WorkingDirectory={str(config.PROJECT_DIR).replace('%', '%%')}\n"
        "Restart=on-failure\nEnvironment=PYTHONUNBUFFERED=1\n\n[Install]\nWantedBy=default.target\n",
        encoding="utf-8",
    )
    script = Path(sys.executable).absolute().with_name("shiori")
    if script.is_file():
        link = Path.home() / ".local/bin/shiori"
        link.parent.mkdir(parents=True, exist_ok=True)
        if not os.path.lexists(link):
            link.symlink_to(script)
    from .wizard import link_detailer_node

    comfy_dir = Path(cfg["image"]["comfy_dir"]).expanduser()
    if (comfy_dir / "custom_nodes").is_dir():
        link_detailer_node(comfy_dir)
    else:
        print(f"Warning: {comfy_dir / 'custom_nodes'} does not exist; skipping the ComfyUI node link.")
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "--now", "shiori"], check=True)
    print(f"Installed {unit}. Run shiori to open the conversation.")
    print(f"Missing models? Run `shiori setup` or open /models in the chat. Settings: {config.CONFIG_FILE}")


def discord_install() -> None:
    """Explicitly install and enable only the optional Discord bridge."""
    from .discord_bridge import load_config

    try:
        import discord  # noqa: F401
    except ImportError:
        raise SystemExit(
            "discord.py is missing: uv pip install --python .venv/bin/python -e '.[discord]'"
        ) from None
    try:
        load_config()  # refuse to enable a unit that would only crash-loop
    except ValueError as exc:
        raise SystemExit(f"shiori discord-install: {exc}") from None
    unit = Path.home() / ".config/systemd/user/shiori-discord.service"
    unit.parent.mkdir(parents=True, exist_ok=True)
    unit.write_text(
        "[Unit]\nDescription=Shiori optional Discord bridge\n"
        "After=shiori.service\nWants=shiori.service\n\n[Service]\n"
        f"ExecStart={_systemd_quote(sys.executable)} -m shiori.discord_bridge\n"
        f"WorkingDirectory={str(config.PROJECT_DIR).replace('%', '%%')}\n"
        "Restart=on-failure\nEnvironment=PYTHONUNBUFFERED=1\n\n[Install]\nWantedBy=default.target\n",
        encoding="utf-8",
    )
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "--now", "shiori-discord"], check=True)
    print(f"Installed {unit}. See docs/discord-setup.md for configuration.")


async def _socket_command(args: argparse.Namespace) -> None:
    await ensure_daemon()
    client = await Client().connect()
    try:
        if args.command == "roleplay-freeze-defaults":
            result = await client.request("roleplay_freeze_defaults")
            if result.get("ev") == "error":
                raise RuntimeError(result.get("message", "freeze failed"))
            print("Role-play defaults saved.")
            return
        if args.command == "wipe":
            result = await client.request("wipe_chat", also_delete_photos=args.also_delete_photos)
            if result.get("ev") == "error":
                raise RuntimeError(result.get("message", "wipe failed"))
            print("Chat wiped.")
            return
        if args.command == "status":
            import json

            print(json.dumps(await client.request("state"), ensure_ascii=False, indent=2))
            return
        if args.command == "say":
            await client.send("send", text=args.text)
        else:
            await client.send("pic", description=args.description, spice=args.spice)
        async with asyncio.timeout(60):
            async for event in client.events():
                if event.get("ev") == "error":
                    print(event["message"], file=sys.stderr)
                if event.get("ev") == "message" and event["msg"]["role"] == "her":
                    msg = event["msg"]
                    if msg["text"]:
                        print(msg["text"], flush=True)
                    if msg.get("image"):
                        print(f"[photo] {msg['image']['path']}", flush=True)
    except TimeoutError:
        pass
    finally:
        await client.close()


async def _models_command(args: argparse.Namespace) -> None:
    """`shiori models [catalog | set ROLE NAME | pull NAME...]`; goes through the daemon when it runs."""
    from . import models, wizard
    from .model_service import IMAGE_KEYS, ModelService

    if args.action == "catalog":
        wizard.print_catalog()
        return
    if args.action == "pull":
        ollama = models.Ollama(config.load_config()["models"]["ollama_url"])
        try:
            for name in args.names:
                print(f"Pulling {name}")
                await ollama.pull(name, wizard._printer(name))
                print()
        finally:
            await ollama.close()
        return
    if await _connectable():
        client = await Client().connect()
        try:
            if args.action == "set":
                image = args.role in IMAGE_KEYS
                op, fields = (
                    ("models_image", {"key": args.role}) if image else ("models_assign", {"role": args.role})
                )
                reply = await client.request(op, name=args.name, **fields)
            else:
                reply = await client.request("models_list")
        finally:
            await client.close()
        if reply.get("ev") == "error":
            raise ValueError(reply.get("message", "request failed"))
        wizard.print_models(reply)
        return

    async def ignore(event: dict) -> None:
        pass

    service = ModelService(config.load_config(), ignore)
    if args.action == "set":
        (service.assign_image if args.role in IMAGE_KEYS else service.assign)(args.role, args.name)
    wizard.print_models(await service.state())


async def _generate_roleplay(args: argparse.Namespace) -> None:
    from .llm import LLM
    from .roleplay import generate_text

    cfg = config.load_config()
    llm = LLM(cfg)
    try:
        inputs = {k: getattr(args, k) for k in ("description", "scenario")}
        inputs.update(
            {
                k: [s.strip() for s in getattr(args, k).split(";") if s.strip()]
                for k in ("romance", "likes", "dislikes", "limits")
            }
        )
        fields = await generate_text(inputs, args.title, args.character, not args.own_face, llm=llm)
        print(json.dumps(fields, ensure_ascii=False, indent=2))
    finally:
        await llm.close()


def main() -> None:
    """Launch the TUI by default, or run a service/socket subcommand."""
    parser = argparse.ArgumentParser(prog="shiori", description="Shiori, your local terminal girlfriend.")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    for name, about in (
        ("tui", "Open the chat (the default)"),
        ("daemon", "Run her background service in the foreground"),
        ("install", "Install and start her as a systemd user service"),
        ("discord-install", "Install the optional Discord bridge service"),
        ("status", "Show whether the daemon is running and how she is"),
    ):
        commands.add_parser(name, help=about)
    backup = commands.add_parser("backup", help="Back up the database, home, role-plays and configuration")
    backup.add_argument("--out", type=Path)
    say = commands.add_parser("say", help="Send her a message from the shell")
    say.add_argument("text")
    pic = commands.add_parser("pic", help="Ask her for a photo")
    pic.add_argument("description")
    pic.add_argument("--spice", type=int, choices=range(4), default=0)
    wipe = commands.add_parser("wipe", help="Wipe chat and learned memories, preserving seed memories")
    wipe.add_argument("--also-delete-photos", action="store_true")
    setup = commands.add_parser("setup", help="Pick models for this machine and download them")
    setup.add_argument("--preset", choices=("low", "high"))
    setup.add_argument("--photos", choices=("censored", "uncensored", "none"))
    setup.add_argument("--yes", action="store_true", help="Accept the recommendation without asking")
    model_cmd = commands.add_parser("models", help="Show, change or download models")
    model_actions = model_cmd.add_subparsers(dest="action")
    model_actions.add_parser("catalog", help="List the recommended models")
    model_set = model_actions.add_parser(
        "set", help="Use a model for a role (chat, helper, vision, embed, writer, checkpoint, lora, ...)"
    )
    model_set.add_argument("role")
    model_set.add_argument("name")
    model_pull = model_actions.add_parser("pull", help="Download Ollama models")
    model_pull.add_argument("names", nargs="+")
    commands.add_parser(
        "roleplay-freeze-defaults", help="Save the builtin role-play set and portraits as reset defaults"
    )
    rp = commands.add_parser(
        "roleplay-generate", help="Print generated role-play fields as JSON without saving"
    )
    rp.add_argument("--title", required=True)
    for key in ("character", "description", "scenario", "romance", "likes", "dislikes", "limits"):
        rp.add_argument("--" + key, default="")
    rp.add_argument("--own-face", action="store_true", help="Use an original character's face")
    args = parser.parse_args()
    try:
        if args.command == "setup":
            from .wizard import setup as run_setup

            photos = args.photos
            asyncio.run(
                run_setup(
                    preset_key=args.preset,
                    content=None if photos in (None, "none") else photos,
                    images=None if photos is None else photos != "none",
                    assume_yes=args.yes,
                )
            )
        elif args.command == "models":
            asyncio.run(_models_command(args))
        elif args.command == "backup":
            from .backup import create_backup

            print(create_backup(args.out))
        elif args.command == "roleplay-generate":
            asyncio.run(_generate_roleplay(args))
        elif args.command == "roleplay-freeze-defaults":
            asyncio.run(_socket_command(args))
        elif args.command == "daemon":
            from .daemon import main as daemon_main

            asyncio.run(daemon_main())
        elif args.command == "install":
            install()
        elif args.command == "discord-install":
            discord_install()
        elif args.command == "wipe":
            extras = " including photos" if args.also_delete_photos else ""
            try:
                confirmed = input(f"Wipe chat and learned memories{extras}? [y/N] ").strip().lower() in (
                    "y",
                    "yes",
                )
            except EOFError:
                confirmed = False
            if confirmed:
                asyncio.run(_socket_command(args))
        elif args.command in ("status", "say", "pic"):
            asyncio.run(_socket_command(args))
        else:
            asyncio.run(ensure_daemon())
            from .tui.app import run

            run()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"shiori: {exc}\n")
    except (KeyboardInterrupt, EOFError):
        if args.command in ("setup", "models"):
            # Ollama pulls and model downloads both resume, so stopping is never wasted work.
            parser.exit(130, "\nStopped. Run the same command again to continue where it left off.\n")


if __name__ == "__main__":
    main()
