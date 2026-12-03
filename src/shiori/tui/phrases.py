"""User-facing activity descriptions shared by the profile and world screen."""

ACTIVITY_PHRASES: dict[str, str] = {
    "commits": "reading your commits",
    "edits": "peeking at your recent files",
    "processes": "watching your apps",
    "pacman": "reading your package log",
    "shell": "scrolling your shell history",
    "pictures": "looking through your pictures",
    "downloads": "checking your downloads",
    "music": "listening to your music",
    "vitals": "checking how your PC is doing",
    "network": "watching your network",
    "gallery": "sorting her photos",
    "sleep": "asleep",
}


def activity_phrase(key: str) -> str:
    return ACTIVITY_PHRASES.get(key, "spending time in her room")
