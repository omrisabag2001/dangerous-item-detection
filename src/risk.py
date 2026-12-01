"""Risk scoring system for detected objects."""

HIGH_RISK = {
    "knife",
    "gun",
    "pistol",
    "rifle",
    "blade",
    "explosive",
}

MEDIUM_RISK = {
    "scissors",
    "bottle",
    "suitcase",
    "backpack",
    "cell phone",
    "laptop",
    "umbrella",
}

LOW_RISK = {
    "person",
    "chair",
    "book",
    "cup",
}


def calculate_risk(class_name: str, confidence: float) -> tuple[str, str]:
    """Return risk level and explanation."""
    name = class_name.lower()

    if name in HIGH_RISK:
        return "HIGH", "Dangerous weapon-like object detected. Manual inspection required."

    if name in MEDIUM_RISK:
        return "MEDIUM", "Object may need checking depending on context."

    if name in LOW_RISK:
        return "LOW", "Common low-risk object detected."

    if confidence < 0.45:
        return "MEDIUM", "Unknown object with low confidence. Recommended manual review."

    return "LOW", "Object is not currently classified as dangerous."
