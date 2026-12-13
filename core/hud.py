import cv2


colors = {
    "GOOD FIT": (0, 220, 0),
    "TOO TIGHT": (0, 0, 255),
    "TOO LOOSE": (0, 220, 220),
}


def draw_fit_hud(frame, results):
    rows = [
        ("Shoulder", results.get("shoulder", "UNKNOWN")),
        ("Torso", results.get("torso", "UNKNOWN")),
        ("Hip", results.get("hip", "UNKNOWN")),
    ]

    y = 35
    for name, status in rows:
        cv2.putText(
            frame, f"{name}: {status}", (20, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            colors.get(status, (255, 255, 255)), 2,
        )
        y += 30

    cv2.putText(
        frame, "Recommendation: " + results.get("recommendation", "Unknown"),
        (20, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
    )
    return frame
