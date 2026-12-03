import math
from pathlib import Path

import pytest
from PIL import Image

from shiori.poses import KEYPOINTS, LIMBS, SIZES, generate_all, render


@pytest.mark.parametrize("name", KEYPOINTS)
@pytest.mark.parametrize("size", SIZES)
def test_render_and_geometry(name, size):
    points = KEYPOINTS[name]
    assert len(points) == 18
    assert all(0 < x < 1 and 0 < y < 1 for x, y in points)
    # Torso, arms, legs: broad limits accommodate foreshortening and bent limbs.
    for a, b in LIMBS[:13]:
        distance = math.dist(points[a], points[b])
        assert 0.045 < distance < 0.36, (name, a, b, distance)
    image = render(name, *size)
    assert image.mode == "RGB" and image.size == size
    assert image.getpixel((0, 0)) == (0, 0, 0)
    assert image.getbbox() is not None
    # Shipped assets are skeletons extracted from real renders (scripts/build_poses.py),
    # so they differ from the hand-made fallback; check they are valid control images.
    asset = Path("assets/poses") / f"{name}_{size[0]}x{size[1]}.png"
    with Image.open(asset) as stored:
        assert stored.size == size
        stored = stored.convert("RGB")
        assert stored.getpixel((0, 0)) == (0, 0, 0)
        box = stored.getbbox()
        assert box is not None
        # The figure fills a reasonable part of the frame.
        assert (box[3] - box[1]) > size[1] * 0.5 or (box[2] - box[0]) > size[0] * 0.5


def test_generate_all(tmp_path):
    files = generate_all(tmp_path)
    assert len(files) == 2 * len(KEYPOINTS) >= 20
    assert all(path.is_file() for path in files)


def test_invalid_render():
    with pytest.raises(ValueError):
        render("arms_up", 0, 100)
    with pytest.raises(KeyError):
        render("missing", 100, 100)
