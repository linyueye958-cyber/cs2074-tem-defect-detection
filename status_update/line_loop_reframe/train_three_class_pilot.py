"""Exploratory Faster R-CNN pilot: loop, black dot, dislocation-line segment.

This evaluates imperfect source annotations. Do not present the AP50 values as
validated defect-detection performance or as physical line-count accuracy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DATA = Path(os.environ.get("CS2074_FINAL_DATA", ROOT / "data" / "final"))
BACKUP = WORKFLOW_DATA / "FeCrAl_changed_drive_2026-12-08.zip"
COCO_PACKAGE = WORKFLOW_DATA / "team_coco_package.zip"
LINE_BOXES = WORKFLOW_DATA / "line_boxes_512_preview.csv"
SPLIT = Path(__file__).resolve().parent / "candidate_full_line_review_subset.csv"
DEFAULT_OUT = Path(__file__).resolve().parent / "three_class_pilot_run"
NAMES = {1: "loop", 2: "black_dot", 3: "dislocation_line_segment"}
COLORS = {1: "#00a8ff", 2: "#22c55e", 3: "#ffcc00"}


@dataclass(frozen=True)
class Tile:
    image: str
    left: int
    top: int
    size: int
    boxes: tuple[tuple[float, float, float, float, int], ...]


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_annotations(line_boxes_required=True):
    with zipfile.ZipFile(COCO_PACKAGE) as package:
        with zipfile.ZipFile(io.BytesIO(package.read("FeCrAl_changed.zip"))) as nested:
            coco = json.loads(nested.read("annotations/instances_default.json"))
    image_by_id = {item["id"]: item for item in coco["images"]}
    category = {item["id"]: item["name"] for item in coco["categories"]}
    full_boxes = defaultdict(list)
    seen = set()
    duplicates_removed = 0
    for item in coco["annotations"]:
        source = category[item["category_id"]]
        if source not in ("open_loop", "closed_loop", "black_dot"):
            continue
        image = image_by_id[item["image_id"]]
        label = 2 if source == "black_dot" else 1
        x, y, w, h = map(float, item["bbox"])
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(image["width"]), x + w), min(float(image["height"]), y + h)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        key = (image["file_name"], label, *(round(v, 2) for v in (x1, y1, x2, y2)))
        if key in seen:
            duplicates_removed += 1
            continue
        seen.add(key)
        full_boxes[image["file_name"]].append((x1, y1, x2, y2, label))
    line_tiles = defaultdict(list)
    if not line_boxes_required:
        return image_by_id, full_boxes, line_tiles, duplicates_removed
    with LINE_BOXES.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            key = (row["image"], int(row["tile_left"]), int(row["tile_top"]))
            line_tiles[key].append(tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2")) + (3,))
    return image_by_id, full_boxes, line_tiles, duplicates_removed


def load_split():
    roles = {"train_review": [], "val_review": [], "test_review": []}
    groups = {}
    seen = set()
    with SPLIT.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            role, name, group = row["role"], row["image"], row["source_group_heuristic"]
            if role not in roles or name in seen:
                raise ValueError(f"Invalid or duplicate split row: {row}")
            seen.add(name)
            if group in groups and groups[group] != role:
                raise ValueError(f"Source group crosses splits: {group}")
            groups[group] = role
            roles[role].append(name)
    if any(not value for value in roles.values()):
        raise ValueError("Every split needs images")
    return roles


class Tiles:
    def __init__(self, archive: zipfile.ZipFile, paths: dict, dimensions: dict, names: list[str], full_boxes, line_tiles, tile_size=512):
        self.archive = archive
        self.paths = paths
        self.names = names
        self.tiles = []
        for name in names:
            width, height = dimensions[name]
            if width % tile_size or height % tile_size:
                raise ValueError(f"Image size is not a multiple of tile size: {name}")
            for top in range(0, height, tile_size):
                for left in range(0, width, tile_size):
                    boxes = []
                    for x1, y1, x2, y2, label in full_boxes[name]:
                        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                        if not (left <= cx < left + tile_size and top <= cy < top + tile_size):
                            continue
                        clipped = (max(left, x1) - left, max(top, y1) - top,
                                   min(left + tile_size, x2) - left, min(top + tile_size, y2) - top)
                        if clipped[2] - clipped[0] >= 2 and clipped[3] - clipped[1] >= 2:
                            boxes.append((*clipped, label))
                    for x1, y1, x2, y2, label in line_tiles.get((name, left, top), []):
                        boxes.append((x1 - left, y1 - top, x2 - left, y2 - top, label))
                    self.tiles.append(Tile(name, left, top, tile_size, tuple(boxes)))

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, index):
        tile = self.tiles[index]
        image = Image.open(io.BytesIO(self.archive.read(self.paths[tile.image]))).convert("RGB")
        image = image.crop((tile.left, tile.top, tile.left + tile.size, tile.top + tile.size))
        target = {
            "boxes": torch.tensor([box[:4] for box in tile.boxes], dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor([box[4] for box in tile.boxes], dtype=torch.int64),
        }
        return to_tensor(image), target, image, tile


def box_iou(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter) if area_a + area_b > inter else 0.0


def ap50(records, score_threshold=0.25):
    per_class = {}
    for label in (1, 2, 3):
        truth = defaultdict(list)
        predictions = []
        for index, record in enumerate(records):
            truth[index] = [box for box, lab in zip(record["gt_boxes"], record["gt_labels"]) if lab == label]
            predictions.extend((float(score), index, box) for box, lab, score in zip(
                record["pred_boxes"], record["pred_labels"], record["pred_scores"]
            ) if lab == label and score >= 0.05)
        predictions.sort(key=lambda item: item[0], reverse=True)
        gt_count = sum(map(len, truth.values()))
        matched = defaultdict(set)
        flags = []
        for _, index, box in predictions:
            candidates = [(box_iou(box, gt), gi) for gi, gt in enumerate(truth[index]) if gi not in matched[index]]
            best = max(candidates, default=(0.0, -1))
            flag = int(best[0] >= 0.5)
            if flag:
                matched[index].add(best[1])
            flags.append(flag)
        if gt_count:
            recalls, precisions = [], []
            tp = 0
            for rank, flag in enumerate(flags, 1):
                tp += flag
                recalls.append(tp / gt_count)
                precisions.append(tp / rank)
            ap = sum(max((p for r, p in zip(recalls, precisions) if r >= k / 100), default=0.0)
                     for k in range(101)) / 101
        else:
            ap = None
        high_flags = [flag for flag, (score, _, _) in zip(flags, predictions) if score >= score_threshold]
        tp = sum(high_flags)
        fp = len(high_flags) - tp
        fn = gt_count - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / gt_count if gt_count else 0.0
        per_class[NAMES[label]] = {
            "ground_truth_boxes": gt_count,
            "ap50": ap,
            "precision_at_0.25": precision,
            "recall_at_0.25": recall,
            "f1_at_0.25": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "true_positives_at_0.25": tp,
            "false_positives_at_0.25": fp,
            "false_negatives_at_0.25": fn,
        }
    values = [x["ap50"] for x in per_class.values() if x["ap50"] is not None]
    return {"per_class": per_class, "mean_ap50": sum(values) / len(values) if values else None}


def draw_prediction(image, boxes, labels, scores=None):
    image = image.copy()
    painter = ImageDraw.Draw(image)
    for j, (box, label) in enumerate(zip(boxes, labels)):
        color = COLORS[int(label)]
        painter.rectangle(tuple(box), outline=color, width=2)
        title = NAMES[int(label)]
        if scores is not None:
            title += f" {scores[j]:.2f}"
        painter.text((box[0] + 2, max(0, box[1] - 12)), title, fill=color)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=800, help="Additional training steps")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-splits", choices=("both", "val_only"), default="both",
                        help="Limit validation during model selection; default preserves pilot behavior")
    parser.add_argument("--schedule-csv", type=Path,
                        help="Replay an existing training tile schedule for a paired label comparison")
    parser.add_argument("--sampling", choices=("line", "dot", "both", "uniform"), default="line",
                        help="Extra copies of positive training tiles per sampling cycle; default preserves prior runs")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(2074)
    torch.manual_seed(2074)
    torch.set_num_threads(4)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    image_meta, full_boxes, line_tiles, duplicates_removed = load_annotations()
    roles = load_split()
    backup = zipfile.ZipFile(BACKUP)
    paths = {Path(x).name: x for x in backup.namelist() if x.startswith("data/") and x.lower().endswith(".jpg")}
    dimensions = {item["file_name"]: (item["width"], item["height"]) for item in image_meta.values()}
    if set(sum(roles.values(), [])) - set(paths):
        raise ValueError("Selected image missing from backup")
    datasets = {role: Tiles(backup, paths, dimensions, names, full_boxes, line_tiles) for role, names in roles.items()}
    counts = {role: dict(Counter(box[4] for tile in data.tiles for box in tile.boxes)) for role, data in datasets.items()}
    print(json.dumps({"device": str(device), "selected_images": {k: len(v) for k, v in roles.items()},
                      "selected_tiles": {k: len(v) for k, v in datasets.items()},
                      "selected_box_counts_by_numeric_class": counts,
                      "duplicate_coco_boxes_removed_full_source": duplicates_removed}), flush=True)
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn(weights=weights, trainable_backbone_layers=0,
                                   min_size=512, max_size=512)
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, 4)
    model.to(device)
    optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad),
                                lr=0.002, momentum=0.9, weight_decay=0.0005)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    previous = 0
    log = []
    checkpoint_path = args.output / "checkpoint.pt"
    if args.resume or args.eval_only:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        for name, path in (("backup_sha256", BACKUP), ("coco_package_sha256", COCO_PACKAGE),
                           ("line_boxes_sha256", LINE_BOXES), ("split_sha256", SPLIT)):
            if checkpoint[name] != hash_file(path):
                raise ValueError(f"Input changed since checkpoint: {path}")
        if args.schedule_csv is not None and checkpoint.get("schedule_sha256") != hash_file(args.schedule_csv):
            raise ValueError("Training schedule changed since checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        previous = checkpoint["steps"]
        log_path = args.output / "training_log.csv"
        with log_path.open(newline="", encoding="utf-8") as handle:
            log = list(csv.DictReader(handle))
    def save_checkpoint():
        if not log:
            return
        with (args.output / "training_log.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(log[0]))
            writer.writeheader()
            writer.writerows(log)
        payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                   "steps": previous + len(log) - previous,
                   "backup_sha256": hash_file(BACKUP), "coco_package_sha256": hash_file(COCO_PACKAGE),
                   "line_boxes_sha256": hash_file(LINE_BOXES), "split_sha256": hash_file(SPLIT),
                   "schedule_sha256": hash_file(args.schedule_csv) if args.schedule_csv else None}
        tmp = args.output / "checkpoint_tmp.pt"
        torch.save(payload, tmp)
        tmp.replace(checkpoint_path)
    if not args.eval_only:
        train = datasets["train_review"]
        base = list(range(len(train)))
        line_positive = [i for i, tile in enumerate(train.tiles) if any(box[4] == 3 for box in tile.boxes)]
        dot_positive = [i for i, tile in enumerate(train.tiles) if any(box[4] == 2 for box in tile.boxes)]
        extra = {"line": line_positive, "dot": dot_positive,
                 "both": line_positive + dot_positive, "uniform": []}[args.sampling]
        order = base + extra
        random.shuffle(order)
        replay_indices = None
        if args.schedule_csv is not None:
            with args.schedule_csv.open(newline="", encoding="utf-8-sig") as handle:
                schedule_rows = list(csv.DictReader(handle))
            if len(schedule_rows) < previous + args.steps:
                raise ValueError("Training schedule is shorter than the requested steps")
            index_by_tile = {(tile.image, tile.left, tile.top): i for i, tile in enumerate(train.tiles)}
            replay_indices = []
            for row in schedule_rows:
                key = (row["image"], int(row["left"]), int(row["top"]))
                if key not in index_by_tile:
                    raise ValueError(f"Scheduled tile missing from current split: {key}")
                replay_indices.append(index_by_tile[key])
        model.train()
        for local_step in range(args.steps):
            index = (replay_indices[previous + local_step] if replay_indices is not None
                     else order[(previous + local_step) % len(order)])
            image, target, _, tile = train[index]
            image = image.to(device)
            target = {key: value.to(device) for key, value in target.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                losses = model([image], [target])
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {previous + local_step + 1}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            log.append({"step": previous + local_step + 1, "image": tile.image,
                        "left": tile.left, "top": tile.top, "objects": len(tile.boxes),
                        "line_objects": sum(box[4] == 3 for box in tile.boxes),
                        "total_loss": float(loss.detach().cpu())})
            if (local_step + 1) % 100 == 0 or local_step + 1 == args.steps:
                print(json.dumps({"step": previous + local_step + 1,
                                  "loss": log[-1]["total_loss"]}), flush=True)
            if (local_step + 1) % 200 == 0:
                save_checkpoint()
        save_checkpoint()
    model.eval()
    metrics = {}
    for role in (("val_review",) if args.eval_splits == "val_only" else ("val_review", "test_review")):
        data = datasets[role]
        records = []
        for index in range(len(data)):
            image, target, original, tile = data[index]
            with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                pred = model([image.to(device)])[0]
            record = {"image": tile.image, "tile_left": tile.left, "tile_top": tile.top,
                      "gt_boxes": target["boxes"].tolist(), "gt_labels": target["labels"].tolist(),
                      "pred_boxes": pred["boxes"].cpu().tolist(),
                      "pred_labels": pred["labels"].cpu().tolist(),
                      "pred_scores": pred["scores"].cpu().tolist()}
            records.append(record)
            if index == 0:
                draw_prediction(original, record["gt_boxes"], record["gt_labels"]).save(args.output / f"{role}_ground_truth.png")
                keep = [i for i, score in enumerate(record["pred_scores"]) if score >= 0.25]
                draw_prediction(original, [record["pred_boxes"][i] for i in keep],
                                [record["pred_labels"][i] for i in keep],
                                [record["pred_scores"][i] for i in keep]).save(args.output / f"{role}_prediction.png")
        result = ap50(records)
        result.update({"split": role, "images": len(roles[role]), "tiles": len(data),
                       "iou_threshold": 0.5, "ap_interpolation": "101-point",
                       "minimum_prediction_score": 0.05,
                       "warning": "Exploratory labels: line polylines are incomplete, and local line boxes are segment targets. Do not interpret as validated line or defect AP50."})
        (args.output / f"metrics_{role}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        metrics[role] = result
        print(json.dumps({"split": role, "per_class_ap50": {k: v["ap50"] for k, v in result["per_class"].items()},
                          "mean_ap50": result["mean_ap50"]}), flush=True)
    summary = {"scope": "Exploratory loop / black dot / dislocation-line-segment object detection",
               "model": "TorchVision Faster R-CNN ResNet-50 FPN, COCO pretrained, frozen backbone",
               "device": str(device), "training_steps_total": len(log), "tile_size": 512,
               "tile_sampling": args.sampling,
               "line_tile_sampling": "Each line-positive tile appears twice per sampling cycle" if args.sampling == "line" else None,
               "replayed_training_schedule": str(args.schedule_csv) if args.schedule_csv else None,
               "replayed_training_schedule_sha256": hash_file(args.schedule_csv) if args.schedule_csv else None,
               "selected_images": {k: len(v) for k, v in roles.items()},
               "selected_tiles": {k: len(v) for k, v in datasets.items()},
               "selected_box_counts_by_numeric_class": counts,
               "class_ids": NAMES, "duplicates_removed_from_full_coco_source": duplicates_removed,
               "metrics": metrics,
               "data_limitation": "Source line annotations are incomplete in both line-positive and line-zero images. AP50 is provisional and can change after relabeling."}
    (args.output / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    backup.close()


if __name__ == "__main__":
    main()
