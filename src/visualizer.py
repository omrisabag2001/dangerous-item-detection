"""Visualization utilities."""

from pathlib import Path
from typing import List, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.detector import Detection


def save_visual_result(
    image_rgb: np.ndarray,
    detections: List[Detection],
    risks: List[tuple[str, str]],
    masks: Optional[List[np.ndarray]],
    output_path: str,
) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 8))
    plt.imshow(image_rgb)
    ax = plt.gca()

    for i, detection in enumerate(detections):
        x1, y1, x2, y2 = detection.box
        risk_level, _ = risks[i]

        ax.add_patch(
            plt.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor="red",
                linewidth=2,
            )
        )

        if masks is not None and i < len(masks):
            color = np.random.random(3)
            mask_image = masks[i][:, :, None] * color.reshape(1, 1, 3)
            ax.imshow(mask_image, alpha=0.45)

        label = f"{detection.class_name} | {risk_level} | {detection.confidence:.2f}"
        ax.text(
            x1,
            max(y1 - 5, 10),
            label,
            color="red",
            fontsize=10,
            weight="bold",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
        )

    plt.title("Smart Dangerous Item Detection System")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def read_image_rgb(image_path: str) -> np.ndarray:
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
