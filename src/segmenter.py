"""SAM segmentation logic."""

from pathlib import Path
from typing import List

import numpy as np
import torch
from segment_anything import sam_model_registry, SamPredictor


class SamSegmenter:
    def __init__(self, checkpoint_path: str, model_type: str = "vit_b"):
        checkpoint = Path(checkpoint_path)
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"SAM checkpoint not found: {checkpoint_path}. "
                "Download sam_vit_b_01ec64.pth and place it in the models folder."
            )

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
        sam.to(device=self.device)
        self.predictor = SamPredictor(sam)

    def segment(self, image_rgb: np.ndarray, boxes: List[tuple]) -> List[np.ndarray]:
        self.predictor.set_image(image_rgb)
        masks = []

        for box in boxes:
            box_array = np.array(box)
            mask, _, _ = self.predictor.predict(
                box=box_array,
                multimask_output=False,
            )
            masks.append(mask[0])

        return masks
