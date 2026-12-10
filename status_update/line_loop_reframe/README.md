# Final FeCrAl detection workflow

Run the commands from the repository root. Use the PyTorch and TorchVision versions in the root README, with CUDA for the closest match to the reported run.

## Data and checkpoints

Place the authorized project inputs in `data/final/`, or point the `CS2074_FINAL_DATA` environment variable at their directory.

| File | Contents |
| --- | --- |
| `FeCrAl_changed_drive_2026-12-08.zip` | Source CVAT backup with images and line annotations |
| `team_coco_package.zip` | Team COCO package originally named `数据集.zip`, containing `FeCrAl_changed.zip` |
| `FeCrAl_test_lines_reviewed_CVAT.zip` | Final reviewed test annotations, with the checksum recorded in the result JSON |

The annotations and checkpoint weights are kept with the project data. The three evaluation checkpoints must be passed in this order: the three-class model after 1,200 steps, the loop/dot model after 1,400 steps, and the dot-only model after 1,400 steps.

## Evaluate the final system

```bash
python status_update/line_loop_reframe/black_dot_experiment/evaluate_dot_ensemble.py --split test_review --reviewed-line-backup data/final/FeCrAl_test_lines_reviewed_CVAT.zip --checkpoints runs/base/checkpoint.pt runs/loop_dot/checkpoint_step_1400.pt runs/dot_only/checkpoint_step_1400.pt --output runs/final_test_reviewed.json
```

The evaluator computes 101-point interpolated AP50. It reports the three output classes and their unweighted mean. The test evaluation uses the fusion rule selected on validation. For loop and line segments, it keeps the base detector predictions.

## Train the models

Generate the source line-segment targets for training:

```bash
python status_update/line_loop_reframe/line_box_conversion.py --source data/final/FeCrAl_changed_drive_2026-12-08.zip --output data/final/line_boxes_512_preview.csv
python status_update/line_loop_reframe/train_three_class_pilot.py --steps 800 --eval-splits val_only --output runs/base
python status_update/line_loop_reframe/train_three_class_pilot.py --steps 200 --resume --eval-splits val_only --output runs/base
python status_update/line_loop_reframe/train_three_class_pilot.py --steps 200 --resume --eval-splits val_only --output runs/base
python status_update/line_loop_reframe/black_dot_experiment/train_dot_specialist.py --mode loop_dot --steps 1600 --output runs/loop_dot
python status_update/line_loop_reframe/black_dot_experiment/train_dot_specialist.py --mode dot_only --steps 1600 --output runs/dot_only
```

The auxiliary runs save a checkpoint every 200 steps. The reported system uses the 1,400-step checkpoints selected on validation. The auxiliary training pool excludes the reserved source series and byte-identical duplicates of evaluation images. Filename series are inferred from filenames. The expanded pool supplies 5,424 black-dot boxes.
