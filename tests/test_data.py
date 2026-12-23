import numpy as np
from PIL import Image

from data import build_index, clean, parse_name, split


def save_photo(path, seed, quality=95):
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(0, 255, (17, 17, 3), dtype=np.uint8))
    small.resize((224, 224), Image.BICUBIC).save(path, quality=quality)


def test_parse_name():
    assert parse_name("pcrsalmo.12.jpg") == ("Salmonella", "lab")
    assert parse_name("ncd.3.jpg") == ("Newcastle disease", "farm")


def test_copies_are_removed_and_conflicts_dropped(tmp_path):
    save_photo(tmp_path / "cocci.1.jpg", seed=1)
    save_photo(tmp_path / "cocci.2.jpg", seed=1)  # exact copy
    save_photo(tmp_path / "cocci.3.jpg", seed=1, quality=60)  # saved again
    save_photo(tmp_path / "healthy.1.jpg", seed=2)
    save_photo(tmp_path / "pcrsalmo.1.jpg", seed=2)  # same photo, other diagnosis
    save_photo(tmp_path / "ncd.1.jpg", seed=3)

    kept, report = clean(build_index(tmp_path))

    assert sorted(kept["file"]) == ["cocci.1.jpg", "ncd.1.jpg"]
    assert report["removed_copies"] == 2
    assert report["removed_conflicting_labels"] == 2


def test_split_keeps_every_photo_once_and_class_mix(tmp_path):
    import pandas as pd

    photos = pd.DataFrame(
        {"file": [f"{i}.jpg" for i in range(400)], "label": ["Healthy", "Salmonella"] * 200, "source": ["farm"] * 400}
    )
    result = split(photos)
    assert result["split"].value_counts().to_dict() == {"train": 280, "val": 60, "test": 60}
    assert (result[result["split"] == "test"]["label"].value_counts() == 30).all()
