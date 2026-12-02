# Dangerous Item Detection (YOLOv8 + SAM)

Final project, B.Sc. Computer Science & AI, Ariel University (team project, grade 90).

A pipeline that takes an image (e.g. a security-camera frame), detects knives with a
fine-tuned YOLOv8 model, segments each detection with Meta's Segment Anything Model (SAM),
assigns a risk level, and writes a visual result plus a text/PDF report.

## Model

- Base model: YOLOv8s (Ultralytics), fine-tuned on a labeled knife dataset of ~5,000 images
  (exported from Roboflow in YOLOv8 format; not included here because of its size).
- Training: 416px images, batch 8, Apple Silicon (MPS), mosaic / mixup / rotation augmentation.
- Validation results (epoch 68, see `assets/training_results.csv`):

| Precision | Recall | mAP@50 | mAP@50-95 |
|-----------|--------|--------|-----------|
| 0.88      | 0.87   | 0.90   | 0.54      |

![Training curves](assets/training_curves.png)

The trained weights are in `weights/best.pt` (optimizer state stripped).

## Pipeline

```
image ──> YOLOv8 detection ──> SAM segmentation (box prompts) ──> risk scoring ──> visualization + report
```

| Module | Role |
|---|---|
| `src/detector.py` | Runs YOLO and returns detections (class, confidence, box) |
| `src/segmenter.py` | Uses each box as a prompt for SAM to get a pixel mask |
| `src/risk.py` | Rule-based HIGH / MEDIUM / LOW risk per object |
| `src/visualizer.py` | Draws boxes, masks and labels |
| `src/report.py` | Text and PDF reports |
| `train_yolo.py` / `resume_training.py` | Training scripts |

## Usage

```bash
pip install -r requirements.txt
python main.py --image path/to/image.jpg            # YOLO + SAM
python main.py --image path/to/image.jpg --no-sam   # detection only
```

For segmentation, download the SAM ViT-B checkpoint (`sam_vit_b_01ec64.pth`) from the
[segment-anything](https://github.com/facebookresearch/segment-anything) repo into `models/`.
Results are written to `outputs/`.

## Limitations

- Works on single images, not live video streams.
- One class only (knife); the risk table in `src/risk.py` is ready for more classes.
- Recall drops on dark, low-resolution CCTV-style frames.

## Notes

My main contributions were the research, dataset preparation and YOLO training/evaluation.
The pipeline code was written with the help of AI coding tools.
