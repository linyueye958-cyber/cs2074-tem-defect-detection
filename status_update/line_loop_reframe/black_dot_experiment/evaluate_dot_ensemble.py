"""Compare black-dot predictions from three independently trained detectors.

Evaluate the fixed split with the selected fusion rule.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import train_three_class_pilot as pilot  # noqa: E402

MODELS = [
    ("three_class_1200", HERE.parent / "three_class_pilot_resume1200_2026-12-08" / "checkpoint.pt", 4, 2),
    ("loop_dot_1400", HERE / "loop_dot_run" / "checkpoint_step_1400.pt", 3, 2),
    ("dot_only_1400", HERE / "dot_specialist_run" / "checkpoint_step_1400.pt", 2, 1),
]


def infer_model(checkpoint_path, class_count, dot_class, dataset, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
                                   trainable_backbone_layers=0, min_size=512, max_size=512)
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, class_count)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    predictions = []
    other_predictions = []
    for index in range(len(dataset)):
        image, _, _, _ = dataset[index]
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            pred = model([image.to(device)])[0]
        predictions.append([(box, float(score)) for box, lab, score in zip(
            pred["boxes"].cpu().tolist(), pred["labels"].cpu().tolist(), pred["scores"].cpu().tolist())
            if lab == dot_class and score >= 0.05])
        other_predictions.append([(box, int(lab), float(score)) for box, lab, score in zip(
            pred["boxes"].cpu().tolist(), pred["labels"].cpu().tolist(), pred["scores"].cpu().tolist())
            if class_count == 4 and lab in (1, 3) and score >= 0.05])
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return predictions, other_predictions


def fusion(model_predictions, minimum_support, iou_threshold=0.5):
    candidates = [(box, score, model_id) for model_id, predictions in enumerate(model_predictions)
                  for box, score in predictions if score >= 0.05]
    candidates.sort(key=lambda x: x[1], reverse=True)
    clusters = []
    for box, score, model_id in candidates:
        hit = next((cluster for cluster in clusters if pilot.box_iou(box, cluster[0][0]) >= iou_threshold), None)
        if hit is None:
            clusters.append([(box, score, model_id)])
        elif model_id not in {item[2] for item in hit}:
            hit.append((box, score, model_id))
    result = []
    for cluster in clusters:
        if len(cluster) < minimum_support:
            continue
        total = sum(item[1] for item in cluster)
        box = [sum(item[0][axis] * item[1] for item in cluster) / total for axis in range(4)]
        # Reward agreement and preserve confidence ranking within each support level.
        score = total / len(model_predictions)
        result.append((box, score))
    return result


def as_record(gt, pred):
    return {"gt_boxes": gt["boxes"], "gt_labels": gt["labels"],
            "pred_boxes": [x[0] for x in pred], "pred_labels": [2] * len(pred),
            "pred_scores": [x[1] for x in pred]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val_review", "test_review"), default="val_review")
    parser.add_argument("--draft-lines", action="store_true",
                        help="Evaluate against the separately revised, model-assisted line-label draft")
    parser.add_argument("--reviewed-line-backup", type=Path,
                        help="Use the frozen, visually reviewed test line annotations")
    parser.add_argument("--checkpoints", type=Path, nargs=3, metavar="CHECKPOINT",
                        help="Checkpoints in order: three-class, loop/dot, dot-only")
    parser.add_argument("--output", type=Path, help="Write metrics to this JSON file")
    args = parser.parse_args()
    if args.reviewed_line_backup and (args.draft_lines or args.split != "test_review"):
        parser.error("--reviewed-line-backup requires --split test_review without --draft-lines")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = MODELS
    if args.checkpoints:
        models = [(name, checkpoint, classes, dot_label)
                  for (name, _, classes, dot_label), checkpoint in zip(MODELS, args.checkpoints)]
    meta, full_boxes, lines, _ = pilot.load_annotations(line_boxes_required=not args.reviewed_line_backup)
    roles = pilot.load_split()
    dimensions = {item["file_name"]: (item["width"], item["height"]) for item in meta.values()}
    if args.draft_lines or args.reviewed_line_backup:
        sys.path.insert(0, str(HERE.parent / "eval_reannotation"))
        from evaluate_draft_ap import DRAFT_BACKUP, draft_line_tiles  # noqa: E402
        with zipfile.ZipFile(args.reviewed_line_backup or DRAFT_BACKUP) as draft_archive:
            lines, _ = draft_line_tiles(draft_archive, set(roles[args.split]), dimensions)
    with zipfile.ZipFile(pilot.BACKUP) as archive:
        paths = {Path(x).name: x for x in archive.namelist() if x.startswith("data/") and x.lower().endswith(".jpg")}
        dataset = pilot.Tiles(archive, paths, dimensions, roles[args.split], full_boxes, lines)
        truth = []
        for index in range(len(dataset)):
            _, target, _, tile = dataset[index]
            truth.append({"image": tile.image, "left": tile.left, "top": tile.top,
                          "boxes": target["boxes"].tolist(), "labels": target["labels"].tolist()})
        all_predictions = []
        base_other = None
        for name, checkpoint, class_count, dot_class in models:
            predictions, others = infer_model(checkpoint, class_count, dot_class, dataset, device)
            all_predictions.append(predictions)
            if name == "three_class_1200":
                base_other = others
            metrics = pilot.ap50([as_record(gt, pred) for gt, pred in zip(truth, predictions)])['per_class']['black_dot']
            print(json.dumps({"method": name, "ap50": metrics["ap50"]}), flush=True)
        results = {}
        for support in ((1,) if args.split == "test_review" else (1, 2, 3)):
            fused = [fusion([pred[index] for pred in all_predictions], support) for index in range(len(dataset))]
            metrics = pilot.ap50([as_record(gt, pred) for gt, pred in zip(truth, fused)])['per_class']['black_dot']
            results[f"fusion_support_{support}"] = metrics
            if support == 1:
                full_records = []
                for gt, dot_preds, other_preds in zip(truth, fused, base_other):
                    boxes = [x[0] for x in other_preds] + [x[0] for x in dot_preds]
                    labels = [x[1] for x in other_preds] + [2] * len(dot_preds)
                    scores = [x[2] for x in other_preds] + [x[1] for x in dot_preds]
                    full_records.append({"gt_boxes": gt["boxes"], "gt_labels": gt["labels"],
                                         "pred_boxes": boxes, "pred_labels": labels,
                                         "pred_scores": scores})
                results["three_class_system"] = pilot.ap50(full_records)
            print(json.dumps({"method": f"fusion_support_{support}", "ap50": metrics["ap50"],
                              "precision_025": metrics["precision_at_0.25"],
                              "recall_025": metrics["recall_at_0.25"]}), flush=True)
        suffix = "_reviewed_lines" if args.reviewed_line_backup else "_draft_lines" if args.draft_lines else ""
        if args.reviewed_line_backup:
            results["evaluation"] = {"split": args.split, "images": len(roles[args.split]),
                                     "tiles": len(dataset), "iou_threshold": 0.5,
                                     "line_annotation_sha256": pilot.hash_file(args.reviewed_line_backup)}
        output = args.output or HERE / f"ensemble_{args.split}{suffix}_metrics.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        system = results["three_class_system"]
        print(json.dumps({"method": "three_class_system", "mean_ap50": system["mean_ap50"],
                          "per_class_ap50": {k: v["ap50"] for k, v in system["per_class"].items()}}), flush=True)


if __name__ == "__main__":
    main()
