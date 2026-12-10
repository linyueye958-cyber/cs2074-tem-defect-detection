"""Reproducible preview of FeCrAl dislocation-line bounding boxes.

This does not change the source CVAT backup. A line detection unit is a
local part of one annotated polyline inside one 512 px tile.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "data_external" / "FeCrAl_changed_drive_2026-12-08.zip"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "line_boxes_512_preview.csv"


def clip_segment(a, b, rect):
    """Clip a line segment to a closed xyxy rectangle (Liang-Barsky)."""
    x0, y0 = a
    x1, y1 = b
    xmin, ymin, xmax, ymax = rect
    dx, dy = x1 - x0, y1 - y0
    lo, hi = 0.0, 1.0
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if abs(p) < 1e-12:
            if q < 0:
                return None
            continue
        t = q / p
        if p < 0:
            lo = max(lo, t)
        else:
            hi = min(hi, t)
        if lo > hi:
            return None
    return ((x0 + lo * dx, y0 + lo * dy), (x0 + hi * dx, y0 + hi * dy))


def visible_fragments(points, rect):
    """Return connected, visible polyline fragments inside one tile."""
    result = []
    current = []
    for a, b in zip(points, points[1:]):
        clipped = clip_segment(a, b, rect)
        if clipped is None:
            if len(current) > 1:
                result.append(current)
            current = []
            continue
        start, end = clipped
        if current and math.dist(current[-1], start) > 1e-5:
            if len(current) > 1:
                result.append(current)
            current = []
        if not current:
            current = [start]
        if math.dist(current[-1], end) > 1e-5:
            current.append(end)
    if len(current) > 1:
        result.append(current)
    return result


def arc_length(points):
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def split_by_length(points, max_length=192):
    """Divide a fragment at equal arc-length intervals, without changing its path."""
    total = arc_length(points)
    if total <= max_length:
        return [points]
    segment_count = math.ceil(total / max_length)
    target = total / segment_count
    result = []
    current = [points[0]]
    traveled = 0.0
    next_cut = target
    for a, b in zip(points, points[1:]):
        length = math.dist(a, b)
        if length < 1e-10:
            continue
        while next_cut < traveled + length - 1e-8 and len(result) < segment_count - 1:
            t = (next_cut - traveled) / length
            cut = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
            current.append(cut)
            result.append(current)
            current = [cut]
            next_cut += target
        current.append(b)
        traveled += length
    result.append(current)
    return result


def padded_box(points, rect, pad=8):
    xmin, ymin, xmax, ymax = rect
    xs, ys = zip(*points)
    return (
        max(xmin, math.floor(min(xs) - pad)),
        max(ymin, math.floor(min(ys) - pad)),
        min(xmax, math.ceil(max(xs) + pad)),
        min(ymax, math.ceil(max(ys) + pad)),
    )


def convert_line(points, width, height, tile_size=512, min_length=32, max_length=192, pad=8):
    """Yield boxes for local line segments in nonoverlapping tiles."""
    for top in range(0, height, tile_size):
        for left in range(0, width, tile_size):
            rect = (left, top, min(left + tile_size, width), min(top + tile_size, height))
            for fragment_id, fragment in enumerate(visible_fragments(points, rect)):
                length = arc_length(fragment)
                if length < min_length:
                    continue
                for segment_id, segment in enumerate(split_by_length(fragment, max_length)):
                    x1, y1, x2, y2 = padded_box(segment, rect, pad)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    yield {
                        "tile_left": left,
                        "tile_top": top,
                        "fragment_id": fragment_id,
                        "segment_id": segment_id,
                        "visible_length_px": round(arc_length(segment), 2),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    rows = []
    with zipfile.ZipFile(args.source) as archive:
        records = json.loads(archive.read("annotations.json"))
        names = [Path(name).name for name in archive.namelist() if name.startswith("data/") and name.lower().endswith(".jpg")]
        manifest = [json.loads(line) for line in archive.read("data/manifest.jsonl").splitlines()][2:]
        if len(names) != len(manifest) or any(names[i] != manifest[i]["name"] + manifest[i]["extension"] for i in range(len(names))):
            raise ValueError("Image order differs from CVAT manifest")
        lines = [shape for record in records for shape in record["shapes"] if shape["label"] == "dislocation_Line"]
        for source_id, shape in enumerate(lines):
            coords = shape["points"]
            points = list(zip(coords[::2], coords[1::2]))
            frame = shape["frame"]
            width, height = manifest[frame]["width"], manifest[frame]["height"]
            for item in convert_line(points, width, height):
                rows.append({"source_line_id": source_id, "frame": frame, "image": names[frame], "image_width": width, "image_height": height, **item})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"source_lines": len(lines), "tile_boxes": len(rows), "lines_without_qualifying_fragment": len(lines) - len({r["source_line_id"] for r in rows}), "tiles_with_line": len({(r["frame"], r["tile_left"], r["tile_top"]) for r in rows}), "boxes_per_source_line": dict(Counter(Counter(r["source_line_id"] for r in rows).values()))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
