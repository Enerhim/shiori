"""Small, deterministic COCO-18 OpenPose control images (no external models)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

# nose, neck, R shoulder/elbow/wrist, L shoulder/elbow/wrist,
# R hip/knee/ankle, L hip/knee/ankle, R eye, L eye, R ear, L ear.
_BASE = (
    (0.50, 0.14),
    (0.50, 0.23),
    (0.42, 0.25),
    (0.38, 0.40),
    (0.37, 0.54),
    (0.58, 0.25),
    (0.62, 0.40),
    (0.63, 0.54),
    (0.45, 0.53),
    (0.44, 0.72),
    (0.43, 0.92),
    (0.55, 0.53),
    (0.56, 0.72),
    (0.57, 0.92),
    (0.48, 0.13),
    (0.52, 0.13),
    (0.46, 0.15),
    (0.54, 0.15),
)


def _pose(changes: dict[int, tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    return tuple(changes.get(i, point) for i, point in enumerate(_BASE))


KEYPOINTS = {
    "standing_hand_on_hip": _pose({6: (0.70, 0.37), 7: (0.56, 0.48)}),
    "standing_peace_sign": _pose({3: (0.31, 0.20), 4: (0.34, 0.06)}),
    "sitting_on_bed": _pose(
        {
            8: (0.44, 0.51),
            9: (0.32, 0.65),
            10: (0.27, 0.83),
            11: (0.56, 0.51),
            12: (0.68, 0.65),
            13: (0.73, 0.83),
        }
    ),
    "kneeling": _pose(
        {
            8: (0.45, 0.51),
            9: (0.42, 0.70),
            10: (0.28, 0.73),
            11: (0.55, 0.51),
            12: (0.58, 0.70),
            13: (0.72, 0.73),
        }
    ),
    "lying_on_side": (
        (0.19, 0.43),
        (0.27, 0.48),
        (0.29, 0.43),
        (0.40, 0.39),
        (0.31, 0.33),
        (0.27, 0.54),
        (0.39, 0.59),
        (0.49, 0.56),
        (0.51, 0.48),
        (0.68, 0.49),
        (0.85, 0.53),
        (0.49, 0.54),
        (0.64, 0.64),
        (0.81, 0.69),
        (0.18, 0.41),
        (0.20, 0.42),
        (0.17, 0.43),
        (0.22, 0.44),
    ),
    "lying_on_back": (
        (0.17, 0.48),
        (0.25, 0.49),
        (0.27, 0.41),
        (0.38, 0.35),
        (0.50, 0.32),
        (0.27, 0.57),
        (0.38, 0.63),
        (0.50, 0.66),
        (0.49, 0.45),
        (0.67, 0.43),
        (0.86, 0.41),
        (0.49, 0.53),
        (0.67, 0.55),
        (0.86, 0.57),
        (0.16, 0.46),
        (0.18, 0.46),
        (0.15, 0.49),
        (0.20, 0.49),
    ),
    "looking_back": _pose(
        {
            0: (0.54, 0.15),
            14: (0.53, 0.13),
            15: (0.55, 0.14),
            16: (0.50, 0.15),
            17: (0.57, 0.16),
            3: (0.37, 0.40),
            4: (0.43, 0.52),
        }
    ),
    "leaning_forward": _pose(
        {
            0: (0.43, 0.22),
            1: (0.46, 0.31),
            2: (0.38, 0.32),
            5: (0.54, 0.32),
            3: (0.35, 0.46),
            4: (0.42, 0.59),
            6: (0.57, 0.46),
            7: (0.58, 0.60),
            14: (0.41, 0.21),
            15: (0.45, 0.21),
            16: (0.39, 0.23),
            17: (0.47, 0.23),
        }
    ),
    "sitting_crossed_legs": _pose(
        {
            8: (0.44, 0.52),
            9: (0.59, 0.65),
            10: (0.47, 0.84),
            11: (0.56, 0.52),
            12: (0.46, 0.67),
            13: (0.63, 0.85),
        }
    ),
    "arms_up": _pose({3: (0.32, 0.14), 4: (0.40, 0.03), 6: (0.68, 0.14), 7: (0.60, 0.03)}),
    "hugging_knees": _pose(
        {
            0: (0.50, 0.25),
            1: (0.50, 0.34),
            2: (0.42, 0.35),
            5: (0.58, 0.35),
            3: (0.32, 0.48),
            4: (0.45, 0.54),
            6: (0.68, 0.48),
            7: (0.55, 0.54),
            8: (0.44, 0.64),
            9: (0.40, 0.47),
            10: (0.34, 0.72),
            11: (0.56, 0.64),
            12: (0.60, 0.47),
            13: (0.66, 0.72),
            14: (0.48, 0.24),
            15: (0.52, 0.24),
            16: (0.46, 0.26),
            17: (0.54, 0.26),
        }
    ),
}

# Standard OpenPose body topology and rainbow limb palette, zero indexed.
LIMBS = (
    (1, 2),
    (1, 5),
    (2, 3),
    (3, 4),
    (5, 6),
    (6, 7),
    (1, 8),
    (8, 9),
    (9, 10),
    (1, 11),
    (11, 12),
    (12, 13),
    (1, 0),
    (0, 14),
    (14, 16),
    (0, 15),
    (15, 17),
    (2, 16),
    (5, 17),
)
COLORS = (
    (255, 0, 0),
    (255, 85, 0),
    (255, 170, 0),
    (255, 255, 0),
    (170, 255, 0),
    (85, 255, 0),
    (0, 255, 0),
    (0, 255, 85),
    (0, 255, 170),
    (0, 255, 255),
    (0, 170, 255),
    (0, 85, 255),
    (0, 0, 255),
    (85, 0, 255),
    (170, 0, 255),
    (255, 0, 255),
    (255, 0, 170),
    (255, 0, 85),
)
SIZES = ((832, 1216), (1216, 832))


def render(pose_name: str, width: int, height: int) -> Image.Image:
    """Render normalized body keypoints on a black RGB canvas."""
    if width <= 0 or height <= 0:
        raise ValueError("pose dimensions must be positive")
    points = [(round(x * (width - 1)), round(y * (height - 1))) for x, y in KEYPOINTS[pose_name]]
    im = Image.new("RGB", (width, height), "black")
    draw = ImageDraw.Draw(im)
    for i, (a, b) in enumerate(LIMBS):
        draw.line((points[a], points[b]), fill=COLORS[i % len(COLORS)], width=4)
    for i, (x, y) in enumerate(points):
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=COLORS[i % len(COLORS)])
    return im


def generate_all(directory: Path | str) -> list[Path]:
    """Write every supplied pose at both generation resolutions."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in KEYPOINTS:
        for width, height in SIZES:
            path = directory / f"{name}_{width}x{height}.png"
            render(name, width, height).save(path)
            paths.append(path)
    return paths
