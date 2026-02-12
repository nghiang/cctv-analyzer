"""Drawing utilities for annotated video output."""

import cv2
from pose_analyzer import (
    L_SHOULDER,
    R_SHOULDER,
    L_ELBOW,
    R_ELBOW,
    L_WRIST,
    R_WRIST,
    L_HIP,
    R_HIP,
    L_KNEE,
    R_KNEE,
    L_ANKLE,
    R_ANKLE,
)

SKELETON_CONNECTIONS = [
    (L_SHOULDER, R_SHOULDER),
    (L_SHOULDER, L_HIP),
    (R_SHOULDER, R_HIP),
    (L_HIP, R_HIP),
    (L_SHOULDER, L_ELBOW),
    (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW),
    (R_ELBOW, R_WRIST),
    (L_HIP, L_KNEE),
    (L_KNEE, L_ANKLE),
    (R_HIP, R_KNEE),
    (R_KNEE, R_ANKLE),
]

SKELETON_KEYPOINTS = frozenset(
    {
        L_SHOULDER,
        R_SHOULDER,
        L_ELBOW,
        R_ELBOW,
        L_WRIST,
        R_WRIST,
        L_HIP,
        R_HIP,
        L_KNEE,
        R_KNEE,
        L_ANKLE,
        R_ANKLE,
    }
)

BONE_COLOR = (0, 255, 128)
JOINT_COLOR = (0, 255, 255)
JOINT_OUTLINE = (0, 0, 0)
BONE_THICKNESS = 2
JOINT_RADIUS = 4
MIN_VISIBILITY = 0.3

ALERT_COLORS = {
    "WEAPON": (0, 0, 255),
    "FIGHT": (0, 80, 255),
    "LOITERING": (0, 200, 255),
    "ABANDONED_OBJECT": (255, 100, 0),
    "INTRUSION": (200, 0, 200),
}


def draw_skeleton(frame, keypoints):
    """Draw pose skeleton on frame (modifies in place)."""
    for i, j in SKELETON_CONNECTIONS:
        if i >= len(keypoints) or j >= len(keypoints):
            continue
        x1, y1, v1 = keypoints[i]
        x2, y2, v2 = keypoints[j]
        if v1 < MIN_VISIBILITY or v2 < MIN_VISIBILITY:
            continue
        cv2.line(
            frame,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            BONE_COLOR,
            BONE_THICKNESS,
            cv2.LINE_AA,
        )

    for idx, (x, y, v) in enumerate(keypoints):
        if idx not in SKELETON_KEYPOINTS or v < MIN_VISIBILITY:
            continue
        pt = (int(x), int(y))
        cv2.circle(frame, pt, JOINT_RADIUS, JOINT_COLOR, -1, cv2.LINE_AA)
        cv2.circle(frame, pt, JOINT_RADIUS, JOINT_OUTLINE, 1, cv2.LINE_AA)


def draw_alerts(frame, alerts):
    """Draw alert boxes and labels on frame. Returns frame."""
    y_offset = 30
    for i, alert in enumerate(alerts):
        color = ALERT_COLORS.get(alert["type"], (255, 255, 255))
        x1, y1, x2, y2 = alert["box"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        label = f"[{alert['type']}] {alert['description']}"
        cv2.putText(
            frame,
            label,
            (10, y_offset + i * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
    return frame
