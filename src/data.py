"""Index the photos, remove duplicates and make a leak-free split.

The public dataset contains exact copies, re-saved copies and a few photos that
appear under two different diagnoses. If copies end up in both the training and
the test set, the test score looks better than it is. This module groups all
copies of a photo, drops groups with conflicting labels, keeps one photo per
group and then splits into train, validation and test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

CLASSES = ["Coccidiosis", "Healthy", "Newcastle disease", "Salmonella"]
PREFIX_TO_CLASS = {
    "cocci": "Coccidiosis",
    "healthy": "Healthy",
    "ncd": "Newcastle disease",
    "salmo": "Salmonella",
}
# Two photos count as copies if at most this many of the 256 hash bits differ.
MAX_HASH_DISTANCE = 20


def parse_name(name: str) -> tuple[str, str]:
    """'pcrsalmo.12.jpg' -> ('Salmonella', 'lab'); 'salmo.12.jpg' -> (..., 'farm')."""
    prefix = name.split(".")[0]
    source = "lab" if prefix.startswith("pcr") else "farm"
    return PREFIX_TO_CLASS[re.sub(r"^pcr", "", prefix)], source


def difference_hash(image: Image.Image) -> np.ndarray:
    """256-bit hash that barely changes when a photo is re-saved or resized."""
    small = image.convert("L").resize((17, 16), Image.BILINEAR)
    pixels = np.asarray(small, dtype=np.int16)
    return np.packbits((pixels[:, 1:] > pixels[:, :-1]).ravel())


def group_copies(md5s: list[str], hashes: np.ndarray, max_distance: int) -> np.ndarray:
    """Give every photo a group number; copies of the same photo share one."""
    parent = list(range(len(md5s)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_seen: dict[str, int] = {}
    for i, digest in enumerate(md5s):
        parent[find(i)] = find(first_seen.setdefault(digest, i))

    bits = np.unpackbits(hashes, axis=1).astype(np.float32)
    ones = bits.sum(axis=1)
    for start in range(0, len(bits), 512):
        block = bits[start : start + 512]
        distance = ones[start : start + 512, None] + ones[None] - 2 * block @ bits.T
        for a, b in zip(*np.nonzero(distance <= max_distance)):
            if start + a < b:
                parent[find(int(b))] = find(int(start + a))
    return np.array([find(i) for i in range(len(md5s))])


def build_index(image_dir: Path) -> pd.DataFrame:
    rows, hashes = [], []
    for path in sorted(image_dir.glob("*.jpg")):
        label, source = parse_name(path.name)
        rows.append((path.name, label, source, hashlib.md5(path.read_bytes()).hexdigest()))
        with Image.open(path) as image:
            hashes.append(difference_hash(image))
    index = pd.DataFrame(rows, columns=["file", "label", "source", "md5"])
    index["group"] = group_copies(index["md5"].tolist(), np.stack(hashes), MAX_HASH_DISTANCE)
    return index


def clean(index: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop groups with conflicting labels, then keep one photo per group."""
    labels_per_group = index.groupby("group")["label"].transform("nunique")
    consistent = index[labels_per_group == 1]
    unique = consistent.drop_duplicates("group").reset_index(drop=True)
    report = {
        "photos_in_dataset": len(index),
        "removed_conflicting_labels": int((labels_per_group > 1).sum()),
        "groups_with_conflicting_labels": int(index[labels_per_group > 1]["group"].nunique()),
        "removed_copies": len(consistent) - len(unique),
        "photos_kept": len(unique),
        "kept_per_class": unique["label"].value_counts().reindex(CLASSES).to_dict(),
    }
    return unique, report


def split(photos: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """70 / 15 / 15 split with the same class and source mix in every part."""
    photos = photos.copy()
    strata = photos["label"] + photos["source"]
    train, rest = train_test_split(photos.index, test_size=0.30, stratify=strata, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=strata[rest], random_state=seed)
    photos.loc[train, "split"] = "train"
    photos.loc[val, "split"] = "val"
    photos.loc[test, "split"] = "test"
    return photos


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("data/images"))
    parser.add_argument("--out", type=Path, default=Path("data/splits.csv"))
    args = parser.parse_args()

    photos, report = clean(build_index(args.images))
    photos = split(photos)
    report["split_sizes"] = photos["split"].value_counts().to_dict()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    photos[["file", "label", "source", "split"]].to_csv(args.out, index=False)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/data_cleaning.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
