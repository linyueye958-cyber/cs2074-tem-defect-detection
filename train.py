"""Faster R-CNN baseline for our morphology labels: open loop, closed loop, black dot.

Reads a CVAT for images 1.1 XML export and the public FeCrAl image archive.
The source paper's crystallographic classes are not used. Evaluation uses
candidate filename groups; acquisition IDs have not been verified.
"""

from __future__ import annotations

import argparse
import csv
import json
import hashlib
import random
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import torch
import torchvision
from PIL import Image, ImageDraw
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor


ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGES_ZIP = ROOT / "data" / "DataSetFinal.zip"
DEFAULT_OUT = ROOT / "runs" / "baseline"
DEFAULT_ANNOTATIONS = ROOT / "data" / "annotations.xml"
DEFAULT_SPLIT = ROOT / "splits" / "filename_grouped_candidate.csv"
COLORS = {1: "#e84a5f", 2: "#1976d2", 3: "#19a974"}
CLASS_NAMES = {1: "open loop", 2: "closed loop", 3: "black dot"}
LABEL_IDS = {"open_loop": 1, "closed_loop": 2, "black_dot": 3}


@dataclass(frozen=True)
class Tile:
    filename: str
    left: int
    top: int
    size: int
    boxes: tuple[tuple[float, float, float, float, int], ...]


def axis_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


class FeCrAlTiles:
    def __init__(self, archive_path: Path, split: str, tile_size: int, stride: int, filenames: list[str] | None = None, annotation_path: Path = DEFAULT_ANNOTATIONS):
        self.archive = zipfile.ZipFile(archive_path)
        self.image_paths = {
            Path(name).name: name
            for name in self.archive.namelist()
            if name.startswith("DataSetFinal/images/") and name.lower().endswith(".jpg")
        }
        if filenames is None:
            split_text = self.archive.read(f"DataSetFinal/{split}images.txt").decode("utf-8")
            self.filenames = [line.strip() for line in split_text.splitlines() if line.strip()]
        else:
            self.filenames = list(filenames)
        if not self.filenames or len(set(self.filenames)) != len(self.filenames):
            raise ValueError(f"Empty or duplicate filenames in {split} split")
        self.tiles: list[Tile] = []
        self.skipped_after_clipping = 0
        root = ET.parse(annotation_path).getroot()
        self.annotations = {}
        for frame in root.findall("image"):
            name = frame.attrib["name"]
            if name in self.annotations:
                raise ValueError(f"Duplicate image name in CVAT XML: {name}")
            self.annotations[name] = frame
        if set(self.filenames) - set(self.annotations):
            raise ValueError(f"Images missing from CVAT XML: {set(self.filenames) - set(self.annotations)}")

        for filename in self.filenames:
            image_path = self.image_paths[filename]
            with Image.open(BytesIO(self.archive.read(image_path))) as image:
                width, height = image.size
            frame = self.annotations[filename]
            if int(frame.attrib["width"]) != width or int(frame.attrib["height"]) != height:
                raise ValueError(f"Image size mismatch for {filename}")
            original_boxes = []
            for box in frame.findall("box"):
                if box.attrib["label"] not in LABEL_IDS:
                    raise ValueError(f"Unknown morphology label {box.attrib['label']} for {filename}")
                x1, y1, x2, y2 = (float(box.attrib[key]) for key in ("xtl", "ytl", "xbr", "ybr"))
                x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
                y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    self.skipped_after_clipping += 1
                    continue
                original_boxes.append((x1, y1, x2, y2, LABEL_IDS[box.attrib["label"]]))

            for top in axis_starts(height, tile_size, stride):
                for left in axis_starts(width, tile_size, stride):
                    tile_boxes = []
                    for x1, y1, x2, y2, label in original_boxes:
                        # The center rule avoids duplicate ground-truth objects
                        # in nonoverlapping patches. Overlapping patches may still
                        # contain the same object in different training samples.
                        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
                        if not (left <= center_x < left + tile_size and top <= center_y < top + tile_size):
                            continue
                        bx1 = max(0.0, x1 - left)
                        by1 = max(0.0, y1 - top)
                        bx2 = min(float(tile_size), x2 - left)
                        by2 = min(float(tile_size), y2 - top)
                        if bx2 - bx1 >= 2 and by2 - by1 >= 2:
                            tile_boxes.append((bx1, by1, bx2, by2, label))
                    self.tiles.append(Tile(filename, left, top, tile_size, tuple(tile_boxes)))

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, index: int):
        tile = self.tiles[index]
        image = Image.open(BytesIO(self.archive.read(self.image_paths[tile.filename]))).convert("RGB")
        image = image.crop((tile.left, tile.top, tile.left + tile.size, tile.top + tile.size))
        boxes = torch.tensor([box[:4] for box in tile.boxes], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([box[4] for box in tile.boxes], dtype=torch.int64)
        target = {"boxes": boxes, "labels": labels}
        return to_tensor(image), target, image, tile

    def close(self) -> None:
        self.archive.close()


def draw_boxes(image: Image.Image, boxes, labels, scores=None) -> Image.Image:
    image = image.copy()
    painter = ImageDraw.Draw(image)
    for index, (box, label) in enumerate(zip(boxes, labels)):
        label = int(label)
        xy = tuple(float(v) for v in box)
        color = COLORS[label]
        painter.rectangle(xy, outline=color, width=2)
        caption = CLASS_NAMES[label]
        if scores is not None:
            caption += f" {float(scores[index]):.2f}"
        painter.text((xy[0] + 2, max(0, xy[1] - 12)), caption, fill=color)
    return image


def box_iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    overlap_width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap_height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = overlap_width * overlap_height
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denominator = area_a + area_b - intersection
    return intersection / denominator if denominator > 0 else 0.0


def summarize_detection(eval_records: list[dict], report_threshold: float) -> dict:
    """Exploratory AP50 and P/R/F1 on selected original-image test tiles."""
    results = {}
    aps = []
    for class_id in (1, 2, 3):
        truth = defaultdict(list)
        detections = []
        for tile_index, record in enumerate(eval_records):
            for box, label in zip(record["gt_boxes"], record["gt_labels"]):
                if label == class_id:
                    truth[tile_index].append(tuple(box))
            for box, label, score in zip(
                record["pred_boxes"], record["pred_labels"], record["pred_scores"]
            ):
                if label == class_id and score >= 0.05:
                    detections.append((float(score), tile_index, tuple(box)))
        detections.sort(key=lambda item: item[0], reverse=True)
        matched = defaultdict(set)
        tp_flags = []
        for _, tile_index, pred_box in detections:
            candidates = [
                (box_iou(pred_box, gt_box), gt_index)
                for gt_index, gt_box in enumerate(truth[tile_index])
                if gt_index not in matched[tile_index]
            ]
            if candidates and max(candidates)[0] >= 0.5:
                _, best_index = max(candidates)
                matched[tile_index].add(best_index)
                tp_flags.append(1)
            else:
                tp_flags.append(0)
        ground_truth_count = sum(map(len, truth.values()))
        ap = None
        if ground_truth_count:
            running_tp = 0
            precision_recall = []
            for rank, flag in enumerate(tp_flags, 1):
                running_tp += flag
                precision_recall.append((running_tp / ground_truth_count, running_tp / rank))
            ap = sum(
                max((p for r, p in precision_recall if r >= recall_level), default=0.0)
                for recall_level in (i / 100 for i in range(101))
            ) / 101
            aps.append(ap)
        selected = [flag for flag, detection in zip(tp_flags, detections) if detection[0] >= report_threshold]
        tp = sum(selected)
        fp = len(selected) - tp
        fn = ground_truth_count - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        results[f"numeric_id_{class_id - 1}"] = {
            "ground_truth": ground_truth_count,
            "predictions_at_threshold": len(selected),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "ap50": ap,
        }
    return {"per_class": results, "mean_ap50": sum(aps) / len(aps) if aps else None}


def choose_eval_tiles(test: FeCrAlTiles, limit: int) -> list[int]:
    """Sample positive tiles across the listed test images, deterministically."""
    by_file = defaultdict(list)
    for index, tile in enumerate(test.tiles):
        if tile.boxes:
            by_file[tile.filename].append(index)
    rng = random.Random(2074)
    for options in by_file.values():
        rng.shuffle(options)
    selected = []
    while len(selected) < limit and any(by_file.values()):
        for filename in test.filenames:
            if by_file[filename] and len(selected) < limit:
                selected.append(by_file[filename].pop())
    return selected


def load_split_manifest(path: Path) -> dict[str, list[str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"filename", "candidate_split", "source_group_heuristic"} <= set(rows[0]):
        raise ValueError("Split manifest needs filename, candidate_split, source_group_heuristic")
    filenames: dict[str, list[str]] = {key: [] for key in ("train", "val", "test")}
    groups: dict[str, str] = {}
    seen = set()
    for row in rows:
        name, split, group = row["filename"], row["candidate_split"], row["source_group_heuristic"]
        if split not in filenames or name in seen or not group:
            raise ValueError(f"Bad or duplicate split row: {row}")
        seen.add(name)
        if group in groups and groups[group] != split:
            raise ValueError(f"Filename group {group} crosses {groups[group]} and {split}")
        groups[group] = split
        filenames[split].append(name)
    if any(not items for items in filenames.values()):
        raise ValueError("Train, validation and test must each have images")
    return filenames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--score-threshold", type=float, default=0.25)
    parser.add_argument("--eval-tiles", type=int, default=0)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--images-zip", type=Path, default=DEFAULT_IMAGES_ZIP)
    parser.add_argument("--annotations-xml", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--eval-split", choices=("val", "test"))
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--anchor-profile", choices=("default", "small"), default="default")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if args.steps < 1 or args.tile_size < 64 or args.stride < 1 or args.stride > args.tile_size or args.checkpoint_every < 1:
        parser.error("Use steps >=1, tile-size >=64, and 1 <= stride <= tile-size")
    args.output.mkdir(parents=True, exist_ok=True)

    random.seed(2074)
    torch.manual_seed(2074)
    device_name = (
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if args.device == "auto" else args.device
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable in this PyTorch environment")

    manifest_hash = hashlib.sha256(args.split_manifest.read_bytes()).hexdigest() if args.split_manifest else None
    annotation_hash = hashlib.sha256(args.annotations_xml.read_bytes()).hexdigest()
    split_filenames = load_split_manifest(args.split_manifest) if args.split_manifest else None
    eval_split = args.eval_split or ("val" if split_filenames else "test")
    if eval_split == "val" and split_filenames is None:
        parser.error("Validation evaluation requires --split-manifest")
    train = FeCrAlTiles(args.images_zip, "train", args.tile_size, args.stride,
                        split_filenames["train"] if split_filenames else None, args.annotations_xml)
    test = FeCrAlTiles(args.images_zip, eval_split, args.tile_size, args.stride,
                       split_filenames[eval_split] if split_filenames else None, args.annotations_xml)
    usable_train = [i for i, tile in enumerate(train.tiles) if tile.boxes]
    usable_test = [i for i, tile in enumerate(test.tiles) if tile.boxes]
    if not usable_train or not usable_test:
        raise RuntimeError("Could not find labeled train/test tiles")

    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    anchor_generator = None
    if args.anchor_profile == "small":
        anchor_generator = AnchorGenerator(
            sizes=((8,), (16,), (32,), (64,), (128,)),
            aspect_ratios=((0.5, 1.0, 2.0),) * 5,
        )
    model = fasterrcnn_resnet50_fpn(
        weights=weights,
        trainable_backbone_layers=0,
        min_size=args.tile_size,
        max_size=args.tile_size,
        **({"rpn_anchor_generator": anchor_generator} if anchor_generator else {}),
    )
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, 4)  # background + three IDs
    model.to(device)
    optimizer = torch.optim.SGD(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.lr,
        momentum=0.9,
        weight_decay=0.0005,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    previous_steps = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        if checkpoint.get("anchor_profile", "default") != args.anchor_profile:
            raise ValueError("Checkpoint anchor profile does not match this run")
        if checkpoint.get("split_manifest_sha256") != manifest_hash:
            raise ValueError("Checkpoint split manifest does not match this run")
        if checkpoint.get("annotations_sha256") != annotation_hash:
            raise ValueError("Checkpoint annotations do not match this run")
        if checkpoint.get("tile_size", args.tile_size) != args.tile_size or checkpoint.get("stride", args.stride) != args.stride:
            raise ValueError("Checkpoint tile settings do not match this run")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        previous_steps = int(checkpoint["steps"])

    # Retain some background-only tiles; the first smoke-test step always uses a
    # positive tile so that the full target path is exercised.
    empty_train = [i for i, tile in enumerate(train.tiles) if not tile.boxes]
    order = usable_train[:] + random.sample(empty_train, min(len(empty_train), max(1, len(usable_train) // 4)))
    random.shuffle(order)
    if not train.tiles[order[0]].boxes:
        order[0], order[order.index(usable_train[0])] = order[order.index(usable_train[0])], order[0]
    log_path = args.output / "training_log.csv"
    if args.resume and log_path.exists():
        with log_path.open(newline="", encoding="utf-8") as handle:
            log = list(csv.DictReader(handle))
        if log and int(log[-1]["step"]) != previous_steps:
            raise ValueError("Training log and checkpoint have different step counts")
    else:
        log = []

    def save_progress(total_steps: int) -> None:
        with log_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(log[0]))
            writer.writeheader()
            writer.writerows(log)
        checkpoint_path = args.output / "checkpoint.pt"
        temporary_path = args.output / "checkpoint_tmp.pt"
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "steps": total_steps,
                "anchor_profile": args.anchor_profile,
                "split_manifest_sha256": manifest_hash,
                "annotations_sha256": annotation_hash,
                "tile_size": args.tile_size,
                "stride": args.stride,
            },
            temporary_path,
        )
        temporary_path.replace(checkpoint_path)

    model.train()
    for step in range(args.steps):
        index = order[(previous_steps + step) % len(order)]
        image, target, _, tile = train[index]
        image = image.to(device)
        target = {key: value.to(device) for key, value in target.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            losses = model([image], [target])
            total_loss = sum(losses.values())
        if not torch.isfinite(total_loss):
            raise RuntimeError(f"Nonfinite loss at step {previous_steps + step + 1}: {losses}")
        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()
        item = {
            "step": previous_steps + step + 1,
            "filename": tile.filename,
            "tile_left": tile.left,
            "tile_top": tile.top,
            "objects": len(tile.boxes),
            "total_loss": float(total_loss.detach().cpu()),
        }
        item.update({key: float(value.detach().cpu()) for key, value in losses.items()})
        log.append(item)
        print(json.dumps(item), flush=True)
        if (step + 1) % args.checkpoint_every == 0:
            save_progress(previous_steps + step + 1)

    save_progress(previous_steps + args.steps)

    model.eval()
    test_index = usable_test[0]
    image, target, pil_image, tile = test[test_index]
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        prediction = model([image.to(device)])[0]
    keep = prediction["scores"] >= args.score_threshold
    pred_boxes = prediction["boxes"][keep].cpu().tolist()
    pred_labels = prediction["labels"][keep].cpu().tolist()
    pred_scores = prediction["scores"][keep].cpu().tolist()
    draw_boxes(pil_image, target["boxes"].tolist(), target["labels"].tolist()).save(
        args.output / "test_ground_truth.png"
    )
    draw_boxes(pil_image, pred_boxes, pred_labels, pred_scores).save(args.output / "test_prediction.png")
    evaluation = None
    if args.eval_tiles:
        chosen = choose_eval_tiles(test, args.eval_tiles)
        records = []
        for index in chosen:
            eval_image, eval_target, _, eval_tile = test[index]
            with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                output = model([eval_image.to(device)])[0]
            records.append(
                {
                    "filename": eval_tile.filename,
                    "gt_boxes": eval_target["boxes"].tolist(),
                    "gt_labels": eval_target["labels"].tolist(),
                    "pred_boxes": output["boxes"].cpu().tolist(),
                    "pred_labels": output["labels"].cpu().tolist(),
                    "pred_scores": output["scores"].cpu().tolist(),
                }
            )
        evaluation = summarize_detection(records, args.score_threshold)
        evaluation.update(
            {
                "tile_count": len(chosen),
                "original_image_count": len({record["filename"] for record in records}),
                "iou_threshold": 0.5,
                "report_score_threshold": args.score_threshold,
                "ap_minimum_score": 0.05,
                "evaluation_split": eval_split,
                "warning": (
                    "Exploratory evaluation on filename-grouped candidate split; acquisition groups are not metadata-verified."
                    if split_filenames else
                    "Exploratory evaluation on the provided test list; related acquisition groups may cross the split."
                ) + " Labels are the team-defined morphology classes.",
            }
        )
        (args.output / "exploratory_metrics.json").write_text(
            json.dumps(evaluation, indent=2), encoding="utf-8"
        )
    summary = {
        "scope": "FeCrAl morphology-based three-class defect detection",
        "dataset_doi": "10.6084/m9.figshare.8266484",
        "class_id_mapping": {"0": "open_loop", "1": "closed_loop", "2": "black_dot"},
        "class_mapping_source": "team-defined visual morphology, reviewed CVAT XML",
        "annotations_xml": str(args.annotations_xml.resolve()),
        "images_zip": str(args.images_zip.resolve()),
        "annotations_sha256": annotation_hash,
        "source_box_coordinate_order": "xtl,ytl,xbr,ybr (CVAT XML)",
        "model_box_coordinate_order": "x_min,y_min,x_max,y_max (TorchVision)",
        "model": "torchvision Faster R-CNN ResNet-50 FPN, pretrained COCO weights; new 4-output predictor",
        "device": str(device),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "tile_size": args.tile_size,
        "stride": args.stride,
        "anchor_profile": args.anchor_profile,
        "split_manifest": str(args.split_manifest.resolve()) if args.split_manifest else None,
        "split_manifest_sha256": manifest_hash,
        "evaluation_split": eval_split,
        "train_original_images": len(train.filenames),
        "test_original_images": len(test.filenames),
        "train_tiles": len(train),
        "test_tiles": len(test),
        "train_tiles_with_boxes": len(usable_train),
        "test_tiles_with_boxes": len(usable_test),
        "boxes_skipped_after_clipping": train.skipped_after_clipping + test.skipped_after_clipping,
        "steps_in_this_run": args.steps,
        "steps_total": previous_steps + args.steps,
        "last_training_loss": log[-1]["total_loss"],
        "test_preview_filename": tile.filename,
        "test_preview_tile": [tile.left, tile.top, tile.size],
        "test_preview_ground_truth_count": len(tile.boxes),
        "test_preview_prediction_count_at_threshold": len(pred_boxes),
        "score_threshold": args.score_threshold,
        "evaluation": evaluation,
        "caveat": (
            "One-step smoke test is not a performance estimate. "
            if previous_steps + args.steps == 1
            else "Exploratory FeCrAl morphology three-class result. "
        ) + (
            "Filename-based acquisition groups are unverified; evaluate on a held-out series before claiming generalization."
            if split_filenames else
            "Published split may share acquisition groups; verify before claiming generalization."
        ),
    }
    (args.output / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)
    train.close()
    test.close()


if __name__ == "__main__":
    main()
