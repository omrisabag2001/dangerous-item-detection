"""Main entry point for the dangerous item detection project."""

import argparse
from pathlib import Path

from src.config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SAM_CHECKPOINT,
    DEFAULT_SAM_MODEL_TYPE,
    DEFAULT_YOLO_MODEL,
)
from src.detector import YoloDetector
from src.report import generate_pdf_report, generate_text_report
from src.risk import calculate_risk
from src.segmenter import SamSegmenter
from src.visualizer import read_image_rgb, save_visual_result


def parse_args():
    parser = argparse.ArgumentParser(description="Smart Dangerous Item Detection System")
    parser.add_argument("--image", default="data/image.png", help="Path to input image")
    parser.add_argument("--yolo-model", default=DEFAULT_YOLO_MODEL, help="YOLO model path")
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE, help="YOLO confidence threshold")
    parser.add_argument("--sam-checkpoint", default=DEFAULT_SAM_CHECKPOINT, help="SAM checkpoint path")
    parser.add_argument("--sam-type", default=DEFAULT_SAM_MODEL_TYPE, help="SAM model type")
    parser.add_argument("--no-sam", action="store_true", help="Disable SAM segmentation")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(DEFAULT_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading image...")
    image_rgb = read_image_rgb(args.image)

    print("Running YOLO detection...")
    detector = YoloDetector(args.yolo_model, confidence=args.confidence)
    detections = detector.detect(args.image)
    print(f"Detected {len(detections)} objects.")

    risks = [calculate_risk(det.class_name, det.confidence) for det in detections]

    masks = None
    if not args.no_sam and detections:
        try:
            print("Running SAM segmentation...")
            segmenter = SamSegmenter(args.sam_checkpoint, args.sam_type)
            boxes = [det.box for det in detections]
            masks = segmenter.segment(image_rgb, boxes)
        except FileNotFoundError as error:
            print(error)
            print("Continuing without SAM. To skip this warning, run with --no-sam.")

    print("Saving visualization...")
    visual_output = output_dir / "result.png"
    save_visual_result(image_rgb, detections, risks, masks, str(visual_output))

    print("Generating reports...")
    generate_text_report(detections, risks, str(output_dir / "report.txt"))
    generate_pdf_report(detections, risks, str(output_dir / "report.pdf"))

    print("Done.")
    print(f"Visual output: {visual_output}")
    print(f"Text report: {output_dir / 'report.txt'}")
    print(f"PDF report: {output_dir / 'report.pdf'}")


if __name__ == "__main__":
    main()
