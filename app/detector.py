import numpy as np
from ultralytics import YOLO
from pose_analyzer import PoseAnalyzer, FightClassifier
from visualization import draw_skeleton, draw_alerts


class ThreatDetector:
    PERSON_CLASS = 0
    WEAPON_CLASSES = {43: "knife", 76: "scissors", 34: "baseball bat"}
    PORTABLE_OBJECTS = {24: "backpack", 25: "umbrella", 26: "handbag", 28: "suitcase"}

    LOITER_SECONDS = 8.0
    ABANDONED_SECONDS = 3.0
    ABANDONED_OWNER_RATIO = 0.15
    ABANDONED_ASSOC_RATIO = 0.10
    ALERT_COOLDOWN_SEC = 3.0

    def __init__(self, model_name="yolo26n.pt", conf_threshold=0.45):
        self.model = YOLO(model_name)
        self.conf_threshold = conf_threshold
        self.tracks: dict = {}
        self.static_objects: dict = {}
        self.alert_cooldowns: dict = {}
        self.pose_analyzer = PoseAnalyzer()
        self.fight_classifier = FightClassifier()
        self.fight_interactions: dict = {}

    def detect(self, frame, timestamp: float = 0.0):
        h, w = frame.shape[:2]
        diag = np.sqrt(w**2 + h**2)

        results = self.model.track(
            frame,
            verbose=False,
            conf=self.conf_threshold,
            persist=True,
            tracker="bytetrack.yaml",
        )

        detections, persons, objects = [], [], []
        annotated_frame = frame.copy()

        for result in results:
            annotated_frame = result.plot()
            if result.boxes is None or len(result.boxes) == 0:
                continue

            ids = (
                result.boxes.id.int().tolist()
                if result.boxes.id is not None
                else list(range(len(result.boxes)))
            )

            for box, tid in zip(result.boxes, ids):
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cls_name = self.model.names[cls_id]

                detections.append(
                    {
                        "box": [x1, y1, x2, y2],
                        "score": conf,
                        "class_id": cls_id,
                        "class_name": cls_name,
                        "track_id": tid,
                    }
                )
                self._update_track(tid, cls_id, cx, cy, timestamp)

                if cls_id == self.PERSON_CLASS:
                    persons.append((tid, cx, cy, [x1, y1, x2, y2]))
                if cls_id in self.PORTABLE_OBJECTS:
                    objects.append((tid, cx, cy, [x1, y1, x2, y2], cls_name))

        alerts = []
        alerts.extend(self._check_weapons(detections, timestamp))
        alerts.extend(self._check_loitering(persons, timestamp))
        alerts.extend(
            self._check_fights(frame, annotated_frame, persons, diag, timestamp)
        )
        alerts.extend(self._check_abandoned(persons, objects, diag, timestamp))

        annotated_frame = draw_alerts(annotated_frame, alerts)
        return alerts, annotated_frame

    def _update_track(self, tid, cls_id, cx, cy, timestamp):
        if tid not in self.tracks:
            self.tracks[tid] = {"positions": [], "class_id": None, "first_seen": None}
        track = self.tracks[tid]
        track["class_id"] = cls_id
        track["positions"].append((cx, cy, timestamp))
        if track["first_seen"] is None:
            track["first_seen"] = timestamp
        track["positions"] = track["positions"][-90:]

    def _check_weapons(self, detections, timestamp):
        alerts = []
        for d in detections:
            if d["class_id"] in self.WEAPON_CLASSES:
                if self._should_alert("WEAPON", d["track_id"], timestamp):
                    alerts.append(
                        self._alert(
                            "WEAPON",
                            f"Dangerous object detected: {d['class_name']} (conf {d['score']:.0%})",
                            d["score"],
                            d["box"],
                            d["class_name"],
                        )
                    )
        return alerts

    def _check_loitering(self, persons, timestamp):
        alerts = []
        for tid, cx, cy, box in persons:
            track = self.tracks[tid]
            duration = timestamp - (track["first_seen"] or timestamp)
            if duration >= self.LOITER_SECONDS and self._should_alert(
                "LOITERING", tid, timestamp
            ):
                alerts.append(
                    self._alert(
                        "LOITERING",
                        f"Person (id {tid}) loitering for {duration:.1f}s",
                        min(0.5 + duration / 30, 0.99),
                        box,
                        "person",
                    )
                )
        return alerts

    def _check_fights(self, frame, annotated_frame, persons, diag, timestamp):
        person_poses = {}
        for tid, cx, cy, box in persons:
            feat, kps = self.pose_analyzer.extract(frame, box, track_id=tid)
            person_poses[tid] = (feat, kps)
            if kps is not None:
                draw_skeleton(annotated_frame, kps)

        alerts = []
        active_pairs = set()

        for i in range(len(persons)):
            for j in range(i + 1, len(persons)):
                tid_a, cx_a, cy_a, box_a = persons[i]
                tid_b, cx_b, cy_b, box_b = persons[j]
                pair_key = (min(tid_a, tid_b), max(tid_a, tid_b))
                active_pairs.add(pair_key)

                dist = np.sqrt((cx_a - cx_b) ** 2 + (cy_a - cy_b) ** 2)
                if pair_key not in self.fight_interactions:
                    self.fight_interactions[pair_key] = {"first_close": timestamp}

                feat_a = person_poses.get(tid_a, (None, None))[0]
                feat_b = person_poses.get(tid_b, (None, None))[0]

                avg_score, _, should_fire = self.fight_classifier.score_pair(
                    feat_a=feat_a,
                    feat_b=feat_b,
                    dist_ratio=dist / diag,
                    iou=self._bbox_iou(box_a, box_b),
                    motion_a=self._avg_motion(tid_a),
                    motion_b=self._avg_motion(tid_b),
                    pair_key=pair_key,
                    timestamp=timestamp,
                    first_seen=self.fight_interactions[pair_key]["first_close"],
                )

                if should_fire:
                    fight_key = pair_key[0] * 10000 + pair_key[1]
                    if self._should_alert("FIGHT", fight_key, timestamp):
                        duration = (
                            timestamp - self.fight_interactions[pair_key]["first_close"]
                        )
                        desc = self._fight_description(
                            tid_a,
                            tid_b,
                            avg_score,
                            duration,
                            dist,
                            self._bbox_iou(box_a, box_b),
                            feat_a,
                            feat_b,
                        )
                        union_box = [
                            min(box_a[0], box_b[0]),
                            min(box_a[1], box_b[1]),
                            max(box_a[2], box_b[2]),
                            max(box_a[3], box_b[3]),
                        ]
                        alerts.append(
                            self._alert(
                                "FIGHT",
                                desc,
                                min(0.5 + avg_score, 0.99),
                                union_box,
                                "person",
                            )
                        )

        for key in list(self.fight_interactions):
            if key not in active_pairs:
                del self.fight_interactions[key]
        self.fight_classifier.cleanup_stale(active_pairs)
        return alerts

    @staticmethod
    def _fight_description(tid_a, tid_b, score, duration, dist, iou, feat_a, feat_b):
        parts = [
            f"Fight detected: persons {tid_a} & {tid_b}",
            f"score {score:.2f} over {duration:.1f}s",
            f"dist {dist:.0f}px, IoU {iou:.2f}",
        ]
        for tid, feat in [(tid_a, feat_a), (tid_b, feat_b)]:
            if feat:
                wv = feat.get("wrist_velocity", 0)
                hu = feat.get("hands_above_shoulder", 0)
                if wv > 5 or hu > 0:
                    parts.append(f"P{tid}: wrist_vel={wv:.0f} hands_up={hu}")
        return " | ".join(parts)

    def _check_abandoned(self, persons, objects, diag, timestamp):
        alerts = []
        person_centers = [(cx, cy) for _, cx, cy, _ in persons]
        owner_dist = self.ABANDONED_OWNER_RATIO * diag
        assoc_dist = self.ABANDONED_ASSOC_RATIO * diag

        for tid, cx, cy, box, cls_name in objects:
            if tid not in self.static_objects:
                self.static_objects[tid] = {
                    "box": None,
                    "first_seen": None,
                    "last_seen": None,
                    "owner_id": None,
                    "alone_since": None,
                    "was_carried": False,
                    "initial_pos": None,
                }
            so = self.static_objects[tid]
            if so["box"] is None:
                so["box"] = box
                so["first_seen"] = timestamp
                so["initial_pos"] = (cx, cy)
            so["box"] = box
            so["last_seen"] = timestamp

            # Check if object has moved significantly from its initial position
            # (i.e. someone picked it up and put it down somewhere else)
            if so["initial_pos"] is not None and not so["was_carried"]:
                init_cx, init_cy = so["initial_pos"]
                moved = np.sqrt((cx - init_cx) ** 2 + (cy - init_cy) ** 2)
                if moved > diag * 0.05:
                    so["was_carried"] = True

            min_dist, nearest_pid = float("inf"), None
            for pid, px, py, _ in persons:
                d = np.sqrt((px - cx) ** 2 + (py - cy) ** 2)
                if d < min_dist:
                    min_dist, nearest_pid = d, pid

            # Associate owner only when person is very close (carrying distance)
            if so["owner_id"] is None and min_dist < assoc_dist:
                so["owner_id"] = nearest_pid
                so["was_carried"] = True

            owner_nearby = min_dist < owner_dist if person_centers else False

            # Only alert if the object was actually carried by someone at some point
            if not owner_nearby and so["was_carried"]:
                if so["alone_since"] is None:
                    so["alone_since"] = timestamp
                alone = timestamp - so["alone_since"]
                if alone >= self.ABANDONED_SECONDS and self._should_alert(
                    "ABANDONED_OBJECT", tid, timestamp
                ):
                    alerts.append(
                        self._alert(
                            "ABANDONED_OBJECT",
                            f"Unattended {cls_name} (id {tid}) for {alone:.1f}s – owner left the area",
                            min(0.5 + alone / 20, 0.99),
                            box,
                            cls_name,
                        )
                    )
            else:
                so["alone_since"] = None

        current_ids = {tid for tid, *_ in objects}
        for tid, so in list(self.static_objects.items()):
            if tid in current_ids:
                continue
            if so["alone_since"] is not None:
                alone = timestamp - so["alone_since"]
                if (
                    alone >= self.ABANDONED_SECONDS
                    and so["box"] is not None
                    and self._should_alert("ABANDONED_OBJECT", tid, timestamp)
                ):
                    alerts.append(
                        self._alert(
                            "ABANDONED_OBJECT",
                            f"Unattended object (id {tid}) for {alone:.1f}s – no longer tracked but was left behind",
                            min(0.5 + alone / 20, 0.99),
                            so["box"],
                            "unknown",
                        )
                    )
        return alerts

    def _should_alert(self, alert_type, track_id, timestamp):
        key = (alert_type, track_id)
        last = self.alert_cooldowns.get(key, -999)
        if timestamp - last >= self.ALERT_COOLDOWN_SEC:
            self.alert_cooldowns[key] = timestamp
            return True
        return False

    def _avg_motion(self, track_id, window=5):
        track = self.tracks.get(track_id)
        if not track or len(track["positions"]) < 2:
            return 0.0
        recent = track["positions"][-window:]
        dists = [
            np.sqrt(
                (recent[k + 1][0] - recent[k][0]) ** 2
                + (recent[k + 1][1] - recent[k][1]) ** 2
            )
            for k in range(len(recent) - 1)
        ]
        return sum(dists) / len(dists) if dists else 0.0

    @staticmethod
    def _alert(threat_type, description, confidence, box, class_name):
        return {
            "type": threat_type,
            "description": description,
            "confidence": round(confidence, 3),
            "box": box,
            "class_name": class_name,
        }

    @staticmethod
    def _bbox_iou(box_a, box_b):
        xi1, yi1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
        xi2, yi2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
        inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0
