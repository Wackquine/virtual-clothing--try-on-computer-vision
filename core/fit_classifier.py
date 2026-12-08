"""Classify garment fit from body ratios and garment size ranges."""


def classify_zone(value: float, limits: list[float] | tuple[float, float]) -> str:
    """Return a fit label for an inclusive lower/upper range."""
    lower, upper = limits
    if value < lower:
        return "TOO LOOSE"
    if value > upper:
        return "TOO TIGHT"
    return "GOOD FIT"


def classify_fit(
    body: dict[str, float],
    garment: dict[str, object],
) -> dict[str, str]:
    """Classify shoulder, torso, and hip fit for one garment configuration."""
    shoulder_ratio = body.get("shoulder_ratio", 1.0)
    results = {
        "shoulder": classify_zone(
            shoulder_ratio, garment["shoulder_ratio_range"]
        ),
        "torso": classify_zone(
            body["torso_ratio"], garment["torso_ratio_range"]
        ),
        "hip": classify_zone(body["hip_ratio"], garment["hip_ratio_range"]),
    }

    tight = sum(result == "TOO TIGHT" for result in results.values())
    loose = sum(result == "TOO LOOSE" for result in results.values())
    if tight >= 2:
        recommendation = "Try a larger size"
    elif loose >= 2:
        recommendation = "Try a smaller size"
    else:
        recommendation = "This size fits you"

    results["recommendation"] = recommendation
    return results
