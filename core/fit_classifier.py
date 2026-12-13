def classify_zone(value, limits):
    low, high = limits
    if value < low:
        return "TOO LOOSE"
    if value > high:
        return "TOO TIGHT"
    return "GOOD FIT"


def classify_fit(body, garment):
    results = {
        "shoulder": classify_zone(
            body.get("shoulder_ratio", 1.0), garment["shoulder_ratio_range"]
        ),
        "torso": classify_zone(body["torso_ratio"], garment["torso_ratio_range"]),
        "hip": classify_zone(body["hip_ratio"], garment["hip_ratio_range"]),
    }

    tight = list(results.values()).count("TOO TIGHT")
    loose = list(results.values()).count("TOO LOOSE")
    if tight >= 2:
        results["recommendation"] = "Try a larger size"
    elif loose >= 2:
        results["recommendation"] = "Try a smaller size"
    else:
        results["recommendation"] = "This size fits you"

    return results
