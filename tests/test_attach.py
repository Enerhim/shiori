"""Composer attachments: @path mentions, pasted [Image #n] placeholders, path completion, clipboard reads."""

import asyncio
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from shiori.tui import attach


@pytest.fixture(autouse=True)
def home(tmp_path_factory, monkeypatch):
    """A throwaway HOME for every test, so '~' expands somewhere else and never touches the real home."""
    folder = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(folder))
    return folder


# ---- completion_token ----------------------------------------------------------------


def test_completion_token_returns_the_mention_under_the_cursor():
    text = "look at @~/Pic"
    assert attach.completion_token(text, len(text)) == (8, 14, "~/Pic")


def test_completion_token_only_reads_up_to_the_cursor():
    text = "look at @~/Pic"
    assert attach.completion_token(text, 10) == (8, 14, "~")


def test_completion_token_picks_the_mention_the_cursor_is_in():
    text = "@a.txt and @b"
    assert attach.completion_token(text, len(text)) == (11, 13, "b")
    assert attach.completion_token(text, 3) == (0, 6, "a.")


def test_completion_token_unwraps_quotes_and_escaped_spaces():
    quoted = 'see @"My Doc'
    assert attach.completion_token(quoted, len(quoted)) == (4, 12, "My Doc")
    escaped = r"see @My\ Pic"
    assert attach.completion_token(escaped, len(escaped)) == (4, 12, "My Pic")


def test_completion_token_is_none_outside_a_mention():
    assert attach.completion_token("hello", 3) is None
    assert attach.completion_token("mail me@x.com", len("mail me@x.com")) is None
    assert attach.completion_token("look at @~/Pic", 8) is None  # cursor sits before the '@'


def test_bare_at_sign_is_an_empty_mention():
    assert attach.completion_token("@", 1) == (0, 1, "")


# ---- PathCompleter.matches -----------------------------------------------------------------


async def test_matches_list_folders_first_then_names_case_insensitively(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for folder in ("Zeta", "beta"):
        (tmp_path / folder).mkdir()
    for file in ("alpha.txt", "Gamma.txt"):
        (tmp_path / file).write_text("")
    assert await attach.PathCompleter().matches("") == ["beta/", "Zeta/", "alpha.txt", "Gamma.txt"]


async def test_matches_hide_dotfiles_unless_the_typed_part_starts_with_a_dot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".git").mkdir()
    (tmp_path / ".secret").write_text("")
    (tmp_path / "notes.txt").write_text("")
    completer = attach.PathCompleter()
    assert await completer.matches("") == ["notes.txt"]
    assert await completer.matches(".") == [".git/", ".secret"]


async def test_matches_keep_the_typed_folder_and_only_the_prefix_matches(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub" / "nested").mkdir(parents=True)
    (tmp_path / "sub" / "other.txt").write_text("")
    assert await attach.PathCompleter().matches("sub/n") == ["sub/nested/"]


async def test_matches_expand_tilde_to_the_home_folder(home):
    (home / "Documents").mkdir()
    (home / "notes.txt").write_text("")
    completer = attach.PathCompleter()
    assert await completer.matches("~") == ["~/Documents/", "~/notes.txt"]
    assert await completer.matches("~/Doc") == ["~/Documents/"]


async def test_matches_return_at_most_twelve_entries(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for i in range(15):
        (tmp_path / f"f{i:02d}.txt").write_text("")
    assert len(await attach.PathCompleter().matches("f")) == 12


async def test_matches_are_empty_for_a_missing_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert await attach.PathCompleter().matches("nowhere/x") == []


async def test_matches_are_empty_when_home_cannot_be_expanded(monkeypatch):
    class BrokenPath:
        def __init__(self, *_args):
            pass

        def expanduser(self):
            raise RuntimeError("Could not determine home directory")

    monkeypatch.setattr(attach, "Path", BrokenPath)
    assert await attach.PathCompleter().matches("~/x") == []


async def test_matches_reuse_a_folder_listing_for_five_seconds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("")
    clock = [100.0]
    monkeypatch.setattr(attach, "time", SimpleNamespace(monotonic=lambda: clock[0], strftime=time.strftime))
    completer = attach.PathCompleter()
    assert await completer.matches("") == ["a.txt"]
    (tmp_path / "b.txt").write_text("")
    clock[0] = 104.0
    assert await completer.matches("") == ["a.txt"]  # still the cached listing
    clock[0] = 106.5
    assert await completer.matches("") == ["a.txt", "b.txt"]  # cache has expired


async def test_matches_cache_is_cleared_once_it_holds_64_folders(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    completer = attach.PathCompleter()
    completer.cache = {f"/fake/{i}": (time.monotonic(), []) for i in range(64)}
    await completer.matches("nowhere/")
    assert list(completer.cache) == ["nowhere"]


# ---- resolve ---------------------------------------------------------------------------------


def test_resolve_accepts_quoted_file_uri_and_escaped_space_forms(tmp_path):
    picture = tmp_path / "my pic.png"
    picture.write_bytes(b"png")
    assert attach.resolve(f"'{picture}'") == picture
    assert attach.resolve(str(picture).replace(" ", r"\ ")) == picture
    assert attach.resolve(picture.as_uri()) == picture


def test_resolve_expands_tilde(home):
    (home / "notes.md").write_text("x")
    assert attach.resolve("~/notes.md") == home / "notes.md"


def test_resolve_rejects_folders_missing_files_and_unstatable_names(tmp_path):
    (tmp_path / "folder").mkdir()
    assert attach.resolve(str(tmp_path / "folder")) is None
    assert attach.resolve(str(tmp_path / "absent.txt")) is None
    assert attach.resolve(str(tmp_path / ("x" * 300))) is None  # name too long to stat


# ---- collect -----------------------------------------------------------------------------------


def test_collect_leaves_plain_text_untouched():
    assert attach.collect("hello  world", {}) == ("hello  world", [], [])


def test_collect_turns_a_pasted_placeholder_into_an_attachment():
    text, attachments, missing = attach.collect("describe [Image #1] please", {1: Path("/x/paste.png")})
    assert text == "describe please"
    assert attachments == [{"path": "/x/paste.png", "source": "paste"}]
    assert missing == []


def test_collect_keeps_a_placeholder_it_does_not_know_as_text():
    assert attach.collect("[Image #9] hi", {1: Path("/x/a.png")}) == ("[Image #9] hi", [], [])


def test_collect_drops_images_whose_placeholder_was_deleted():
    pasted = {1: Path("/x/a.png"), 2: Path("/x/b.png")}
    text, attachments, _ = attach.collect("[Image #2] only", pasted)
    assert text == "only"
    assert attachments == [{"path": "/x/b.png", "source": "paste"}]


def test_collect_keeps_attachments_in_the_order_they_were_typed():
    pasted = {1: Path("/x/a.png"), 2: Path("/x/b.png")}
    _, attachments, _ = attach.collect("[Image #2] then [Image #1]", pasted)
    assert [item["path"] for item in attachments] == ["/x/b.png", "/x/a.png"]


def test_collect_attaches_an_existing_file_mention(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("x")
    text, attachments, missing = attach.collect(f"read @{notes} now", {})
    assert text == "read now"
    assert attachments == [{"path": str(notes), "source": "path"}]
    assert missing == []


def test_collect_attaches_a_quoted_mention_with_spaces(tmp_path):
    notes = tmp_path / "my notes.md"
    notes.write_text("x")
    text, attachments, _ = attach.collect(f'see @"{notes}"', {})
    assert text == "see"
    assert attachments == [{"path": str(notes), "source": "path"}]


def test_collect_unescapes_spaces_and_keeps_tilde_for_later_expansion(home):
    (home / "a b.txt").write_text("x")
    text, attachments, _ = attach.collect(r"open @~/a\ b.txt", {})
    assert text == "open"
    assert attachments == [{"path": "~/a b.txt", "source": "path"}]


def test_collect_reports_missing_path_like_mentions_and_keeps_them_as_text():
    text = "open @~/nope.txt and @./gone and @/abs/none"
    assert attach.collect(text, {}) == (text, [], ["~/nope.txt", "./gone", "/abs/none"])


def test_collect_ignores_missing_mentions_that_are_not_paths():
    assert attach.collect("ping @nobody", {}) == ("ping @nobody", [], [])
    assert attach.collect("mail a@b.com", {}) == ("mail a@b.com", [], [])


def test_collect_mixes_pastes_files_and_missing_paths(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("x")
    text, attachments, missing = attach.collect(
        f"[Image #1] check @~/gone.txt and @{notes}", {1: Path("/x/p.png")}
    )
    assert text == "check @~/gone.txt and"
    assert attachments == [{"path": "/x/p.png", "source": "paste"}, {"path": str(notes), "source": "path"}]
    assert missing == ["~/gone.txt"]


def test_collect_tidies_spacing_only_where_something_was_attached():
    pasted = {1: Path("/x/a.png")}
    text, _, _ = attach.collect("  [Image #1]   a   b  \n\n  c  ", pasted)
    assert text == "a   b\n\n  c"  # only the gap left by the token closes up
    text, _, _ = attach.collect("look [Image #1] here", pasted)
    assert text == "look here"
    untouched = "  a   b  "
    assert attach.collect(untouched, pasted) == (untouched, [], [])


def test_collect_keeps_indented_code_next_to_an_image():
    pasted = {1: Path("/x/a.png")}
    text, files, _ = attach.collect("[Image #1]\ndef f():\n    return 1", pasted)
    assert text == "def f():\n    return 1" and files == [{"path": "/x/a.png", "source": "paste"}]


# ---- at_token / is_image ----------------------------------------------------------------------


def test_at_token_writes_home_paths_with_tilde(home):
    assert attach.at_token(home / "pics" / "a.png") == "@~/pics/a.png"


def test_at_token_quotes_paths_with_spaces(home):
    assert attach.at_token(home / "my pics" / "a.png") == '@"~/my pics/a.png"'


def test_at_token_keeps_paths_outside_home_absolute(home):
    assert attach.at_token("/srv/data/a.png") == "@/srv/data/a.png"


def test_is_image_recognises_picture_suffixes_in_any_case():
    assert attach.is_image(Path("shot.PNG"))
    assert not attach.is_image(Path("paper.pdf"))
    assert not attach.is_image(Path("song.mp3"))


# ---- _wl_paste -------------------------------------------------------------------------------


class FakeProc:
    def __init__(self, out=b"", returncode=0, raises=None):
        self.out, self.returncode, self.raises = out, returncode, raises
        self.killed = False

    def kill(self):
        self.killed = True
        self.returncode = -9

    async def wait(self):
        return self.returncode

    async def communicate(self):
        if self.raises:
            raise self.raises
        return self.out, b""


def fake_exec(monkeypatch, proc=None, error=None, seen=None):
    async def create(*args, **_kwargs):
        if seen is not None:
            seen.append(args)
        if error is not None:
            raise error
        return proc

    monkeypatch.setattr(attach.asyncio, "create_subprocess_exec", create)


async def test_wl_paste_returns_the_clipboard_bytes(monkeypatch):
    seen = []
    fake_exec(monkeypatch, FakeProc(out=b"text/plain\n"), seen=seen)
    assert await attach._wl_paste("--list-types") == b"text/plain\n"
    assert seen == [("wl-paste", "--list-types")]


async def test_wl_paste_gives_up_quietly_when_wl_paste_is_missing(monkeypatch):
    fake_exec(monkeypatch, error=FileNotFoundError("wl-paste"))
    assert await attach._wl_paste("--list-types") is None


async def test_wl_paste_gives_up_on_a_timeout_and_kills_the_child(monkeypatch):
    proc = FakeProc(returncode=None, raises=TimeoutError())
    fake_exec(monkeypatch, proc)
    assert await attach._wl_paste("--list-types") is None
    assert proc.killed


async def test_wl_paste_ignores_a_failed_or_oversized_result(monkeypatch):
    fake_exec(monkeypatch, FakeProc(out=b"nothing", returncode=1))
    assert await attach._wl_paste("--list-types") is None
    fake_exec(monkeypatch, FakeProc(out=b"0123456789"))
    assert await attach._wl_paste("--list-types", limit=5) is None
    assert await attach._wl_paste("--list-types", limit=10) == b"0123456789"


# ---- read_clipboard ---------------------------------------------------------------------------


def fake_clipboard(monkeypatch, types, answers=None):
    """Answer wl-paste calls from a dict keyed by argument tuple; record every call."""
    calls = []
    answers = dict(answers or {})
    if types is not None:
        answers[("--list-types",)] = types.encode()

    async def fake_wl_paste(*args, limit=60 * 1024 * 1024):
        calls.append((args, limit))
        return answers.get(args)

    monkeypatch.setattr(attach, "_wl_paste", fake_wl_paste)
    return calls


async def test_read_clipboard_is_none_without_wl_paste(monkeypatch, tmp_path):
    fake_clipboard(monkeypatch, types=None)
    assert await attach.read_clipboard(tmp_path / "paste") is None


async def test_read_clipboard_is_none_for_unknown_types(monkeypatch, tmp_path):
    fake_clipboard(monkeypatch, types="application/x-weird")
    assert await attach.read_clipboard(tmp_path / "paste") is None


async def test_read_clipboard_saves_a_pasted_image_under_the_paste_folder(monkeypatch, tmp_path):
    png = b"\x89PNG\r\n\x1a\nrest"
    fake_clipboard(monkeypatch, "text/plain image/png", {("--no-newline", "--type", "image/png"): png})
    paste_dir = tmp_path / "deep" / "paste"
    kind, saved = await attach.read_clipboard(paste_dir)
    assert kind == "image"
    assert saved.parent == paste_dir and paste_dir.is_dir()
    assert re.fullmatch(r"\d{8}_\d{6}_[0-9a-f]{8}\.png", saved.name)
    assert saved.read_bytes() == png


async def test_read_clipboard_prefers_png_and_names_the_file_by_type(monkeypatch, tmp_path):
    fake_clipboard(
        monkeypatch,
        "image/jpeg image/png",
        {("--no-newline", "--type", "image/png"): b"png", ("--no-newline", "--type", "image/jpeg"): b"jpg"},
    )
    assert (await attach.read_clipboard(tmp_path))[1].suffix == ".png"

    fake_clipboard(monkeypatch, "image/jpeg", {("--no-newline", "--type", "image/jpeg"): b"jpg"})
    assert (await attach.read_clipboard(tmp_path))[1].suffix == ".jpg"


async def test_read_clipboard_falls_back_to_any_image_type(monkeypatch, tmp_path):
    fake_clipboard(monkeypatch, "image/heic", {("--no-newline", "--type", "image/heic"): b"heic"})
    kind, saved = await attach.read_clipboard(tmp_path)
    assert kind == "image" and saved.suffix == ".heic"


async def test_read_clipboard_names_svg_files_with_an_svg_suffix(monkeypatch, tmp_path):
    fake_clipboard(monkeypatch, "image/svg+xml", {("--no-newline", "--type", "image/svg+xml"): b"<svg/>"})
    assert (await attach.read_clipboard(tmp_path))[1].suffix == ".svg"


async def test_read_clipboard_treats_an_empty_image_as_no_image(monkeypatch, tmp_path):
    fake_clipboard(
        monkeypatch,
        "image/png text/plain",
        {("--no-newline", "--type", "image/png"): b"", ("--no-newline", "--type", "text/plain"): b"hi"},
    )
    assert await attach.read_clipboard(tmp_path) == ("text", "hi")


async def test_read_clipboard_returns_existing_files_from_a_uri_list(monkeypatch, tmp_path):
    picture = tmp_path / "holiday.jpg"
    picture.write_bytes(b"x")
    folder = tmp_path / "folder"
    folder.mkdir()
    uri_list = (
        f"# copied from the file manager\n{picture.as_uri()}\n\n"
        f"{(tmp_path / 'gone.txt').as_uri()}\n{folder.as_uri()}\n"
    ).encode()
    fake_clipboard(
        monkeypatch,
        "text/uri-list text/plain",
        {
            ("--no-newline", "--type", "text/uri-list"): uri_list,
            ("--no-newline", "--type", "text/plain"): b"ignored",
        },
    )
    assert await attach.read_clipboard(tmp_path) == ("files", [picture])


async def test_read_clipboard_uses_text_when_the_uri_list_names_no_real_file(monkeypatch, tmp_path):
    fake_clipboard(
        monkeypatch,
        "text/uri-list text/plain",
        {
            ("--no-newline", "--type", "text/uri-list"): b"file:///nowhere/at/all.txt\n",
            ("--no-newline", "--type", "text/plain"): b"the words",
        },
    )
    assert await attach.read_clipboard(tmp_path) == ("text", "the words")


async def test_read_clipboard_reads_plain_text_with_a_larger_limit(monkeypatch, tmp_path):
    calls = fake_clipboard(
        monkeypatch,
        "text/plain;charset=utf-8",
        {("--no-newline", "--type", "text/plain;charset=utf-8"): "héllo".encode()},
    )
    assert await attach.read_clipboard(tmp_path) == ("text", "héllo")
    assert calls[-1] == ((("--no-newline", "--type", "text/plain;charset=utf-8")), 4 * 1024 * 1024)


async def test_read_clipboard_accepts_the_utf8_string_target(monkeypatch, tmp_path):
    fake_clipboard(monkeypatch, "UTF8_STRING", {("--no-newline", "--type", "UTF8_STRING"): b"x-ray"})
    assert await attach.read_clipboard(tmp_path) == ("text", "x-ray")


async def test_read_clipboard_is_none_when_the_text_read_fails(monkeypatch, tmp_path):
    fake_clipboard(monkeypatch, "text/plain")
    assert await attach.read_clipboard(tmp_path) is None
