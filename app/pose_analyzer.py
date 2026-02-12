import os
import cv2
import numpy as np
from collections import defaultdict

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker, PoseLandmarkerOptions, RunningMode,
)

# BlazePose landmark indices
NOSE = 0
L_SHOULDER = 11
R_SHOULDER = 12
L_ELBOW = 13
R_ELBOW = 14
L_WRIST = 15
R_WRIST = 16
L_HIP = 23
R_HIP = 24
L_KNEE = 25
R_KNEE = 26
L_ANKLE = 27
R_ANKLE = 28

_MODEL_PATH = os.environ.get(
    "POSE_MODEL_PATH",
    os.path.join(os.path.dirname(__file__), "pose_landmarker_lite.task"),
)

MIN_VISIBILITY = 0.3
MIN_CROP_SIZE = 20
CROP_PAD_RATIO = 0.1
VELOCITY_WINDOW = 5


class PoseAnalyzer:

    def __init__(self):
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_MODEL_PATH),
            running_mode=RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)
        self._kp_history: dict = defaultdict(list)
        self._max_history = 15

    def extract(self, frame, box, track_id=None):
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        if bw < MIN_CROP_SIZE or bh < MIN_CROP_SIZE:
            return None, None

        pad = int(max(bw, bh) * CROP_PAD_RATIO)
        h, w = frame.shape[:2]
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = frame[cy1:cy2, cx1:cx2]

        rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_crop)
        result = self._landmarker.detect(mp_image)

        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            return None, None

        landmarks = result.pose_landmarks[0]
        ch, cw = crop.shape[:2]

        keypoints, kp_dict = [], {}
        for i, lm in enumerate(landmarks):
            fx = cx1 + lm.x * cw
            fy = cy1 + lm.y * ch
            vis = lm.visibility if lm.visibility is not None else 0.0
            keypoints.append((fx, fy, vis))
            kp_dict[i] = (fx, fy)

        if track_id is not None:
            self._kp_history[track_id].append(kp_dict)
            self._kp_history[track_id] = self._kp_history[track_id][-self._max_history:]

        features = self._compute_features(keypoints, kp_dict, track_id, bw, bh)
        return features, keypoints

    def clear_track(self, track_id):
        self._kp_history.pop(track_id, None)

    def _compute_features(self, keypoints, kp_dict, track_id, bw, bh):
        pt = lambda idx: np.array([keypoints[idx][0], keypoints[idx][1]])
        vis = lambda idx: keypoints[idx][2]

        def angle(a, b, c):
            ba, bc = a - b, c - b
            cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
            return np.degrees(np.arccos(np.clip(cos_a, -1, 1)))

        features = {}

        for side, sh, el, wr in [("left", L_SHOULDER, L_ELBOW, L_WRIST),
                                  ("right", R_SHOULDER, R_ELBOW, R_WRIST)]:
            if min(vis(sh), vis(el), vis(wr)) > MIN_VISIBILITY:
                upper = np.linalg.norm(pt(sh) - pt(el))
                lower = np.linalg.norm(pt(el) - pt(wr))
                reach = np.linalg.norm(pt(sh) - pt(wr))
                features[f"arm_extension_{side}"] = float(reach / (upper + lower + 1e-6))
                features[f"elbow_angle_{side}"] = float(angle(pt(sh), pt(el), pt(wr)))
            else:
                features[f"arm_extension_{side}"] = 0.5
                features[f"elbow_angle_{side}"] = 160.0

        features["arm_extension"] = max(
            features.get("arm_extension_left", 0),
            features.get("arm_extension_right", 0),
        )

        hands_up = 0
        for sh, wr in [(L_SHOULDER, L_WRIST), (R_SHOULDER, R_WRIST)]:
            if vis(wr) > MIN_VISIBILITY and vis(sh) > MIN_VISIBILITY:
                if pt(wr)[1] < pt(sh)[1]:
                    hands_up += 1
        features["hands_above_shoulder"] = hands_up

        mid_shoulder = (pt(L_SHOULDER) + pt(R_SHOULDER)) / 2
        mid_hip = (pt(L_HIP) + pt(R_HIP)) / 2
        torso_vec = mid_shoulder - mid_hip
        cos_t = np.dot(torso_vec, np.array([0, -1])) / (np.linalg.norm(torso_vec) + 1e-6)
        features["torso_angle"] = float(np.degrees(np.arccos(np.clip(cos_t, -1, 1))))

        visible = [(kp_dict[i][0], kp_dict[i][1]) for i in kp_dict if keypoints[i][2] > MIN_VISIBILITY]
        if len(visible) > 4:
            xs, ys = [p[0] for p in visible], [p[1] for p in visible]
            kp_area = (max(xs) - min(xs)) * (max(ys) - min(ys))
            features["body_spread"] = float(kp_area / (bw * bh + 1e-6))
        else:
            features["body_spread"] = 0.5

        features["wrist_velocity"] = 0.0
        if track_id is not None and len(self._kp_history[track_id]) >= 2:
            hist = self._kp_history[track_id]
            velocities = []
            for wrist_idx in [L_WRIST, R_WRIST]:
                for k in range(max(0, len(hist) - VELOCITY_WINDOW), len(hist) - 1):
                    if wrist_idx in hist[k] and wrist_idx in hist[k + 1]:
                        prev = np.array(hist[k][wrist_idx])
                        curr = np.array(hist[k + 1][wrist_idx])
                        velocities.append(float(np.linalg.norm(curr - prev)))
            if velocities:
                features["wrist_velocity"] = sum(velocities) / len(velocities)

        return features


SIGNAL_WEIGHTS = {
    "proximity": 0.18,
    "iou": 0.15,
    "wrist_vel": 0.25,
    "arm_ext": 0.12,
    "hands_up": 0.075,
    "lean": 0.10,
    "elbow": 0.08,
    "motion": 0.08,
}

WRIST_VEL_SATURATION = 30.0
ARM_EXT_THRESHOLD = 0.6
TORSO_LEAN_OFFSET = 15.0
TORSO_LEAN_RANGE = 45.0
ELBOW_BENT_THRESHOLD = 140.0
ELBOW_RANGE = 100.0
MOTION_SATURATION = 20.0
RECENT_WINDOW = 10


class FightClassifier:
    def __init__(self):
        self.pair_history: dict = defaultdict(list)
        self.max_window = 30
        self.proximity_ratio = 0.18
        self.sustained_sec = 1.0
        self.score_threshold = 0.30

    def score_pair(self, feat_a, feat_b, dist_ratio, iou, motion_a, motion_b,
                   pair_key, timestamp, first_seen):
        if dist_ratio >= self.proximity_ratio:
            self.pair_history.pop(pair_key, None)
            return 0.0, 0.0, False

        score = self._compute_frame_score(feat_a, feat_b, dist_ratio, iou, motion_a, motion_b)

        self.pair_history[pair_key].append(score)
        self.pair_history[pair_key] = self.pair_history[pair_key][-self.max_window:]

        hist = self.pair_history[pair_key]
        avg = sum(hist) / len(hist)
        recent_n = min(RECENT_WINDOW, len(hist))
        recent_avg = sum(hist[-recent_n:]) / recent_n
        effective = max(avg, recent_avg)

        duration = timestamp - first_seen
        should_alert = effective >= self.score_threshold and duration >= self.sustained_sec
        return effective, score, should_alert

    def _compute_frame_score(self, feat_a, feat_b, dist_ratio, iou, motion_a, motion_b):
        def get(feat, key, default=0):
            return feat.get(key, default) if feat else default

        score = 0.0
        score += max(0, (self.proximity_ratio - dist_ratio) / self.proximity_ratio) * SIGNAL_WEIGHTS["proximity"]

        score += min(iou * 1.5, SIGNAL_WEIGHTS["iou"])

        max_wv = max(get(feat_a, "wrist_velocity"), get(feat_b, "wrist_velocity"))
        score += min(max_wv / WRIST_VEL_SATURATION, 1.0) * SIGNAL_WEIGHTS["wrist_vel"]
        max_ext = max(get(feat_a, "arm_extension", 0.5), get(feat_b, "arm_extension", 0.5))
        ext_score = max(0, (max_ext - ARM_EXT_THRESHOLD)) * 0.3
        score += min(ext_score, SIGNAL_WEIGHTS["arm_ext"])

        hu = get(feat_a, "hands_above_shoulder") + get(feat_b, "hands_above_shoulder")
        score += hu * SIGNAL_WEIGHTS["hands_up"]

        max_lean = max(get(feat_a, "torso_angle"), get(feat_b, "torso_angle"))
        score += min(max(max_lean - TORSO_LEAN_OFFSET, 0) / TORSO_LEAN_RANGE, 1.0) * SIGNAL_WEIGHTS["lean"]

        ea_a = min(get(feat_a, "elbow_angle_left", 180), get(feat_a, "elbow_angle_right", 180))
        ea_b = min(get(feat_b, "elbow_angle_left", 180), get(feat_b, "elbow_angle_right", 180))
        min_elbow = min(ea_a, ea_b)
        score += max(0, (ELBOW_BENT_THRESHOLD - min_elbow) / ELBOW_RANGE) * SIGNAL_WEIGHTS["elbow"]

        score += min((motion_a + motion_b) / MOTION_SATURATION, 1.0) * SIGNAL_WEIGHTS["motion"]

        return min(score, 1.0)

    def cleanup_stale(self, active_pairs):
        for key in list(self.pair_history):
            if key not in active_pairs:
                del self.pair_history[key]
