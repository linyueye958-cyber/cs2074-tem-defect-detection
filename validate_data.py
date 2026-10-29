"""Validate the local FeCrAl images, CVAT annotations, and candidate split."""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image


ROOT = Path(__file__).resolve().parent
LABELS = {"open_loop", "closed_loop", "black_dot"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-zip", type=Path, default=ROOT / "data" / "DataSetFinal.zip")
    parser.add_argument("--annotations-xml", type=Path, default=ROOT / "data" / "annotations.xml")
    parser.add_argument("--split-manifest", type=Path, default=ROOT / "splits" / "filename_grouped_candidate.csv")
    args = parser.parse_args()

    with args.split_manifest.open(newline="", encoding="utf-8-sig") as stream:
        split_rows = list(csv.DictReader(stream))
    required = {"filename", "candidate_split", "source_group_heuristic"}
    if not split_rows or not required <= set(split_rows[0]):
        raise ValueError(f"Split manifest requires {sorted(required)}")
    split_for: dict[str, str] = {}
    group_for: dict[str, str] = {}
    for row in split_rows:
        name, split, group = (row[key].strip() for key in ("filename", "candidate_split", "source_group_heuristic"))
        if not name or not group or split not in {"train", "val", "test"} or name in split_for:
            raise ValueError(f"Invalid split row: {row}")
        if group in group_for and group_for[group] != split:
            raise ValueError(f"Group {group!r} crosses splits")
        split_for[name] = split
        group_for[group] = split

    root = ET.parse(args.annotations_xml).getroot()
    frames = root.findall("image")
    frame_names = [frame.attrib["name"] for frame in frames]
    if len(frame_names) != len(set(frame_names)) or set(frame_names) != set(split_for):
        raise ValueError("XML images and split manifest do not match exactly")

    count_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    with zipfile.ZipFile(args.images_zip) as archive:
        for frame in frames:
            name = frame.attrib["name"]
            try:
                raw = archive.read(f"DataSetFinal/images/{name}")
            except KeyError as exc:
                raise ValueError(f"Image missing from archive: {name}") from exc
            with Image.open(BytesIO(raw)) as image:
                width, height = image.size
            if (width, height) != (int(frame.attrib["width"]), int(frame.attrib["height"])):
                raise ValueError(f"Image size mismatch: {name}")
            count_by_split[split_for[name]]["images"] += 1
            for box in frame.findall("box"):
                label = box.attrib["label"]
                if label not in LABELS:
                    raise ValueError(f"Unknown box label {label!r} in {name}")
                x1, y1, x2, y2 = (float(box.attrib[key]) for key in ("xtl", "ytl", "xbr", "ybr"))
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    raise ValueError(f"Box outside image or nonpositive area: {name}: {box.attrib}")
                count_by_split[split_for[name]][label] += 1

    report = {
        "images": len(frames),
        "boxes": sum(sum(v[label] for label in LABELS) for v in count_by_split.values()),
        "split": {key: dict(count_by_split[key]) for key in ("train", "val", "test")},
        "groups": len(group_for),
        "grouping_caveat": "Groups are inferred from filenames, not verified acquisition metadata.",
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
