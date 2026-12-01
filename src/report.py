"""Report generation."""

from pathlib import Path
from typing import List

from src.detector import Detection


def generate_text_report(
    detections: List[Detection],
    risks: List[tuple[str, str]],
    output_path: str,
) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("Smart Dangerous Item Detection Report\n")
        file.write("=" * 45 + "\n\n")

        if not detections:
            file.write("No objects were detected.\n")
            return

        for i, detection in enumerate(detections, start=1):
            risk_level, explanation = risks[i - 1]
            file.write(f"Detection #{i}\n")
            file.write(f"Object: {detection.class_name}\n")
            file.write(f"Confidence: {detection.confidence:.2f}\n")
            file.write(f"Risk Level: {risk_level}\n")
            file.write(f"Explanation: {explanation}\n")
            file.write(f"Bounding Box: {detection.box}\n")
            file.write("Recommendation: Manual inspection if risk is MEDIUM or HIGH.\n")
            file.write("-" * 45 + "\n")


def generate_pdf_report(
    detections: List[Detection],
    risks: List[tuple[str, str]],
    output_path: str,
) -> None:
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except ImportError:
        print("reportlab is not installed. Skipping PDF report.")
        return

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(output_path, pagesize=letter)
    width, height = letter
    y = height - 50

    c.setFont("Helvetica-Bold", 16)
    c.drawString(40, y, "Smart Dangerous Item Detection Report")
    y -= 35

    c.setFont("Helvetica", 11)

    if not detections:
        c.drawString(40, y, "No objects were detected.")
        c.save()
        return

    for i, detection in enumerate(detections, start=1):
        risk_level, explanation = risks[i - 1]
        lines = [
            f"Detection #{i}",
            f"Object: {detection.class_name}",
            f"Confidence: {detection.confidence:.2f}",
            f"Risk Level: {risk_level}",
            f"Explanation: {explanation}",
            "Recommendation: Manual inspection if risk is MEDIUM or HIGH.",
        ]

        for line in lines:
            if y < 60:
                c.showPage()
                c.setFont("Helvetica", 11)
                y = height - 50
            c.drawString(40, y, line[:95])
            y -= 18

        y -= 10

    c.save()
