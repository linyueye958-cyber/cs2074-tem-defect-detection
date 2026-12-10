"""Diagnostic AP50 on first-pass draft labels, with an unchanged checkpoint.

This is a model-assisted label revision, so the revised AP50 is biased and must
not be presented as final test performance. The script re-evaluates the source
labels in the same pass and verifies that they reproduce the saved baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT))
import train_three_class_pilot as pilot  # noqa: E402
from line_box_conversion import convert_line  # noqa: E402


CHECKPOINT = PARENT / "three_class_pilot_800_cuda_2026-12-08" / "checkpoint.pt"
SOURCE_METRICS = PARENT / "three_class_pilot_800_cuda_2026-12-08"
DRAFT_BACKUP = ROOT / "FeCrAl_eval_lines_firstpass_CVAT_backup_DRAFT.zip"


def draft_line_tiles(archive, selected_names, dimensions):
    manifest = [json.loads(line) for line in archive.read("data/manifest.jsonl").splitlines()][2:]
    archive_names = [Path(name).name for name in archive.namelist() if name.startswith("data/") and name.lower().endswith(".jpg")]
    if len(manifest) != len(archive_names) or any(archive_names[i] != manifest[i]["name"] + manifest[i]["extension"] for i in range(len(manifest))):
        raise ValueError("CVAT manifest and image order mismatch")
    annotations = json.loads(archive.read("annotations.json"))
    tiles = defaultdict(list)
    source_lines = 0
    for record in annotations:
        for shape in record["shapes"]:
            if shape["label"] != "dislocation_Line":
                continue
            name = archive_names[shape["frame"]]
            if name not in selected_names:
                continue
            source_lines += 1
            points = list(zip(shape["points"][::2], shape["points"][1::2]))
            width, height = dimensions[name]
            for item in convert_line(points, width, height):
                key = (name, item["tile_left"], item["tile_top"])
                tiles[key].append((item["x1"], item["y1"], item["x2"], item["y2"], 3))
    return tiles, source_lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--training-backup", type=Path, default=pilot.BACKUP)
    parser.add_argument("--training-line-boxes", type=Path, default=pilot.LINE_BOXES)
    parser.add_argument("--splits", choices=("val_only", "both"), default="both")
    parser.add_argument("--output", type=Path, default=ROOT / "ap50_firstpass_diagnostic.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    for name, path in (("backup_sha256", args.training_backup), ("coco_package_sha256", pilot.COCO_PACKAGE),
                       ("line_boxes_sha256", args.training_line_boxes), ("split_sha256", pilot.SPLIT)):
        if checkpoint[name] != pilot.hash_file(path):
            raise ValueError(f"Training input changed since checkpoint: {path}")
    image_meta, full_boxes, source_line_tiles, _ = pilot.load_annotations()
    roles = pilot.load_split()
    selected_names = set(roles["val_review"] + roles["test_review"])
    dimensions = {item["file_name"]: (item["width"], item["height"]) for item in image_meta.values()}
    with zipfile.ZipFile(pilot.BACKUP) as original, zipfile.ZipFile(DRAFT_BACKUP) as draft:
        image_paths = {Path(name).name: name for name in original.namelist() if name.startswith("data/") and name.lower().endswith(".jpg")}
        for name in selected_names:
            if original.read(image_paths[name]) != draft.read(image_paths[name]):
                raise ValueError(f"Image changed in draft archive: {name}")
        revised_line_tiles, draft_physical_lines = draft_line_tiles(draft, selected_names, dimensions)
        model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
                                       trainable_backbone_layers=0, min_size=512, max_size=512)
        features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(features, 4)
        model.load_state_dict(checkpoint["model"])
        model.to(device).eval()
        results = {}
        roles_to_evaluate = ("val_review",) if args.splits == "val_only" else ("val_review", "test_review")
        for role in roles_to_evaluate:
            source_ds = pilot.Tiles(original, image_paths, dimensions, roles[role], full_boxes, source_line_tiles)
            draft_ds = pilot.Tiles(original, image_paths, dimensions, roles[role], full_boxes, revised_line_tiles)
            if len(source_ds) != len(draft_ds):
                raise AssertionError("Tile order mismatch")
            source_records, draft_records = [], []
            for index in range(len(source_ds)):
                image, src_target, _, src_tile = source_ds[index]
                _, draft_target, _, draft_tile = draft_ds[index]
                if (src_tile.image, src_tile.left, src_tile.top) != (draft_tile.image, draft_tile.left, draft_tile.top):
                    raise AssertionError("Tile mismatch")
                with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    pred = model([image.to(device)])[0]
                prediction = {"pred_boxes": pred["boxes"].cpu().tolist(),
                              "pred_labels": pred["labels"].cpu().tolist(),
                              "pred_scores": pred["scores"].cpu().tolist()}
                source_records.append({**prediction, "gt_boxes": src_target["boxes"].tolist(), "gt_labels": src_target["labels"].tolist()})
                draft_records.append({**prediction, "gt_boxes": draft_target["boxes"].tolist(), "gt_labels": draft_target["labels"].tolist()})
                if (index + 1) % 8 == 0 or index + 1 == len(source_ds):
                    print(f"{role}: {index+1}/{len(source_ds)} tiles", flush=True)
            baseline, revised = pilot.ap50(source_records), pilot.ap50(draft_records)
            saved_path = args.checkpoint.parent / f"metrics_{role}.json"
            if saved_path.exists():
                saved = json.loads(saved_path.read_text(encoding="utf-8"))
                for label in pilot.NAMES.values():
                    if abs(baseline["per_class"][label]["ap50"] - saved["per_class"][label]["ap50"]) > 1e-8:
                        raise AssertionError(f"Baseline mismatch: {role} {label}: rerun={baseline['per_class'][label]['ap50']}, saved={saved['per_class'][label]['ap50']}, gt={baseline['per_class'][label]['ground_truth_boxes']}/{saved['per_class'][label]['ground_truth_boxes']}")
            thresholds = [round(i / 20, 2) for i in range(1, 20)]
            line_sweep = {}
            for threshold in thresholds:
                point = pilot.ap50(draft_records, score_threshold=threshold)["per_class"]["dislocation_line_segment"]
                line_sweep[str(threshold)] = {
                    "precision": point["precision_at_0.25"],
                    "recall": point["recall_at_0.25"],
                    "f1": point["f1_at_0.25"],
                    "true_positives": point["true_positives_at_0.25"],
                    "false_positives": point["false_positives_at_0.25"],
                    "false_negatives": point["false_negatives_at_0.25"],
                }
            results[role] = {"source": baseline, "firstpass_draft": revised,
                             "line_score_threshold_sweep": line_sweep,
                             "tiles": len(source_ds), "images": len(roles[role])}
            print(json.dumps({"split": role, "source_ap50": {k: v["ap50"] for k, v in baseline["per_class"].items()},
                              "draft_ap50": {k: v["ap50"] for k, v in revised["per_class"].items()}}, ensure_ascii=False), flush=True)
    output = {"status": "diagnostic_model_assisted_firstpass_not_validated",
              "checkpoint": str(args.checkpoint), "training_steps": checkpoint["steps"],
              "new_manual_eval_line_polylines": 51, "extended_existing_eval_line_polylines": 1,
              "draft_line_polylines_in_selected_eval_images": draft_physical_lines,
              "warning": "The same model suggested some annotation search locations. Revised AP50 has evaluation leakage and incomplete labels; do not report as final test performance.",
              "results": results}
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
