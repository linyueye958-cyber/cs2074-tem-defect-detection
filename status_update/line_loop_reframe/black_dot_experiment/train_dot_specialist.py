"""Train a black-dot-only detector with extra non-held-out TEM images.

This intentionally keeps all K713 validation and 2501 test series images out of
training and also rejects byte-identical copies of any held-out image.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path

import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import train_three_class_pilot as pilot  # noqa: E402


def training_target(target, mode):
    keep = target["labels"] == 2 if mode == "dot_only" else target["labels"] != 3
    labels = target["labels"][keep].clone()
    if mode == "dot_only":
        labels.fill_(1)
    return {"boxes": target["boxes"][keep].clone(), "labels": labels}


def augment(image, target):
    boxes = target["boxes"]
    if random.random() < 0.5:
        image = torch.flip(image, dims=[2])
        x1 = 512 - boxes[:, 2].clone()
        x2 = 512 - boxes[:, 0].clone()
        boxes[:, 0], boxes[:, 2] = x1, x2
    if random.random() < 0.5:
        image = torch.flip(image, dims=[1])
        y1 = 512 - boxes[:, 3].clone()
        y2 = 512 - boxes[:, 1].clone()
        boxes[:, 1], boxes[:, 3] = y1, y2
    return image, target


def evaluate(model, data, device, mode):
    records = []
    model.eval()
    for index in range(len(data)):
        image, target, _, tile = data[index]
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            pred = model([image.to(device)])[0]
        records.append({"image": tile.image, "tile_left": tile.left, "tile_top": tile.top,
                        "gt_boxes": target["boxes"].tolist(), "gt_labels": target["labels"].tolist(),
                        "pred_boxes": pred["boxes"].cpu().tolist(),
                        "pred_labels": ([2 for _ in pred["labels"]] if mode == "dot_only"
                                        else pred["labels"].cpu().tolist()),
                        "pred_scores": pred["scores"].cpu().tolist()})
    return pilot.ap50(records)["per_class"]["black_dot"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--mode", choices=("dot_only", "loop_dot"), default="dot_only")
    parser.add_argument("--output", type=Path, default=HERE / "dot_specialist_run")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(2074)
    torch.manual_seed(2074)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta, full_boxes, line_tiles, duplicates_removed = pilot.load_annotations()
    roles = pilot.load_split()
    holdout_names = set(roles["val_review"] + roles["test_review"])
    dimensions = {item["file_name"]: (item["width"], item["height"]) for item in meta.values()}
    with zipfile.ZipFile(pilot.BACKUP) as archive:
        paths = {Path(x).name: x for x in archive.namelist() if x.startswith("data/") and x.lower().endswith(".jpg")}
        heldout_hashes = {hashlib.sha256(archive.read(paths[name])).hexdigest() for name in holdout_names}
        eligible = []
        seen_hashes = set()
        for name in sorted(paths):
            if name in holdout_names or name.startswith("K713_") or name.startswith("2501_"):
                continue
            digest = hashlib.sha256(archive.read(paths[name])).hexdigest()
            if digest in heldout_hashes or digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            eligible.append(name)
        assert not set(eligible) & holdout_names
        train = pilot.Tiles(archive, paths, dimensions, eligible, full_boxes, line_tiles)
        val = pilot.Tiles(archive, paths, dimensions, roles["val_review"], full_boxes, line_tiles)
        dot_count = sum(sum(box[4] == 2 for box in tile.boxes) for tile in train.tiles)
        dot_indices = [i for i, tile in enumerate(train.tiles) if any(box[4] == 2 for box in tile.boxes)]
        order = list(range(len(train))) + dot_indices
        random.shuffle(order)
        print(json.dumps({"train_images": len(eligible), "train_tiles": len(train),
                          "train_black_dot_boxes": dot_count, "val_images": len(roles["val_review"]),
                          "val_tiles": len(val), "excluded_holdout_hashes": len(heldout_hashes)}), flush=True)
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        model = fasterrcnn_resnet50_fpn(weights=weights, trainable_backbone_layers=0,
                                       min_size=512, max_size=512)
        features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(features, 2 if args.mode == "dot_only" else 3)
        model.to(device)
        optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad),
                                    lr=0.002, momentum=0.9, weight_decay=0.0005)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        log = []
        for step in range(args.steps):
            index = order[step % len(order)]
            image, source_target, _, tile = train[index]
            target = training_target(source_target, args.mode)
            image, target = augment(image, target)
            image = image.to(device)
            target = {key: value.to(device) for key, value in target.items()}
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                losses = model([image], [target])
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {step + 1}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            log.append({"step": step + 1, "image": tile.image, "left": tile.left,
                        "top": tile.top, "black_dots": len(target["labels"]),
                        "loss": float(loss.detach().cpu())})
            if (step + 1) % 200 == 0:
                result = evaluate(model, val, device, args.mode)
                print(json.dumps({"step": step + 1, "dot_ap50": result["ap50"],
                                  "precision_025": result["precision_at_0.25"],
                                  "recall_025": result["recall_at_0.25"]}), flush=True)
                (args.output / f"metrics_val_step_{step + 1}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
                torch.save({"model": model.state_dict(), "steps": step + 1,
                            "train_images": eligible, "val_images": roles["val_review"],
                            "test_images": roles["test_review"],
                            "black_dot_boxes": dot_count, "duplicates_removed": duplicates_removed,
                            "augmentation": "random horizontal and vertical flips", "mode": args.mode},
                           args.output / f"checkpoint_step_{step + 1}.pt")
        with (args.output / "training_log.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(log[0]))
            writer.writeheader()
            writer.writerows(log)


if __name__ == "__main__":
    main()
