"""Draw fit results on a webcam frame."""

import cv2


COLORS = {
    "GOOD FIT": (0, 220, 0),
    "TOO TIGHT": (0, 0, 255),
    "TOO LOOSE": (0, 220, 220),
}


def draw_fit_hud(frame, results: dict[str, str]):
    """Draw fit zones and recommendation, then return the same frame."""
    rows = (
        ("Shoulder", results.get("shoulder", "UNKNOWN")),
        ("Torso", results.get("torso", "UNKNOWN")),
        ("Hip", results.get("hip", "UNKNOWN")),
    )
    x, y = 20, 35
    for name, status in rows:
        color = COLORS.get(status, (255, 255, 255))
        cv2.putText(
            frame,
            f"{name}: {status}",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
        y += 30

    cv2.putText(
        frame,
        f"Recommendation: {results.get('recommendation', 'Unknown')}",
        (x, y + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return frame
