# CCTV Security Threat Detection – Mini PoC

Real-time CCTV analysis using **YOLO26 → ByteTrack → MediaPipe Pose → Temporal Classifier**.

## Quick Start

```bash
# Place .mp4 videos in data/, then:
docker compose up --build

# Or run a single video:
docker compose run --rm cctv-analyzer --input /data/00036_.mp4 --output /data/output
```

**Output:** `data/output/annotated_*.mp4` (video with overlays) + `alerts_*.json` (structured metadata).

| Flag | Default | Description |
|------|---------|-------------|
| `--input` | *(required)* | Video file or directory of `.mp4` files |
| `--output` | `/data/output` | Output directory |
| `--model` | `yolo26n.pt` | YOLO model weights |
| `--conf` | `0.45` | Detection confidence threshold |

---

## Pipeline

```
Video → YOLO26n Detection → ByteTrack Tracking → MediaPipe Pose → Threat Engine → Alerts + Annotated Video
```

| Stage | Model | Purpose |
|-------|-------|---------|
| Detection | **YOLO26n** | Object detection (persons, weapons, portable objects) |
| Tracking | **ByteTrack** | Persistent IDs across frames |
| Pose | **MediaPipe PoseLandmarker Lite** | 33-keypoint body pose per person |
| Classification | **FightClassifier** (custom) | 8-signal temporal fight scoring |

### Per-frame execution

1. **YOLO26n** detects all objects → categorizes into persons / weapons / portable objects
2. **Weapon check** — immediate alert if knife, scissors, or bat detected
3. **Loitering check** — alert if person tracked ≥ 8 seconds
4. **Fight detection** — crop each person → MediaPipe pose → compute features (wrist velocity, arm extension, torso lean, etc.) → for each pair, score with 8-signal classifier → alert if score ≥ 0.30 sustained ≥ 1.0s
5. **Abandoned object check** — track portable objects, check if carried then left alone ≥ 3.0s
6. **Draw overlays** → write annotated frame + accumulate JSON alerts

---

## Threat Definitions

### 1. Abandoned Object

A portable object (backpack, suitcase, handbag) that was **carried by a person** then **left unattended ≥ 3s**.

Key logic: objects must pass a `was_carried` check — either a person was within carrying distance (10% of diagonal), or the object moved from its initial position. Static scene objects (rugs, furniture) are ignored.

| Before | Alert |
|:-:|:-:|
| ![](data/docs/abandoned_object_before.png) | ![](data/docs/abandoned_object_alert.png) |

### 2. Fight / Aggression

Two persons in proximity with **sustained aggressive body language**, scored by 8 weighted signals:

| Signal | Weight | Measures |
|--------|--------|----------|
| Proximity | 0.18 | Distance between persons |
| BBox IoU | 0.15 | Physical overlap |
| **Wrist Velocity** | **0.25** | Hand movement speed |
| Arm Extension | 0.12 | Punch reach ratio |
| Hands Up | 0.075 | Hands above shoulders |
| Torso Lean | 0.10 | Forward aggressive lean |
| Elbow Bend | 0.08 | Cocked arm posture |
| Motion | 0.08 | Overall movement |

Scores are averaged over a **rolling window** (30 frames full, 10 frames recent). Alert fires when `max(full_avg, recent_avg) ≥ 0.30` for ≥ 1.0s.

| Fight detected | Pose skeleton |
|:-:|:-:|
| ![](data/docs/fight_alert.png) | ![](data/docs/fight_skeleton.png) |

### 3. Loitering

Person tracked in frame for ≥ **8 seconds**. Confidence scales with duration: `min(0.5 + duration/30, 0.99)`.

| ![](data/docs/loitering_alert.png) |
|:-:|

### 4. Weapon Detection

Direct YOLO classification of **knife** (class 43), **scissors** (76), **baseball bat** (34). Alert fires immediately on detection above confidence threshold.

### 5. Intrusion

Person presence detection (COCO class 0). Extensible with ROI zone configuration for restricted areas.

---

## Challenges

### False positive: rug detected as abandoned object (Video `00030_`)

A rug was misclassified as "handbag" by YOLO. When a person walked past, naive logic flagged it as abandoned. **Fix:** require `was_carried` — objects must have been carried/moved by a person before they can be "abandoned." Scene-static objects are ignored.

![](data/docs/no_false_positive.png)

### Walking together ≠ fighting

Two people walking close can trigger proximity-based detection. **Fix:** the 8-signal classifier requires multiple simultaneous indicators (wrist velocity, arm extension, torso lean) **sustained over time**. Walking scores ~0.05; fighting scores 0.35+.

### Fight sensitivity tuning

A single rolling average dilutes sudden escalation. **Fix:** dual-window averaging — `max(30-frame avg, 10-frame recent avg)` catches both gradual buildup and sudden fights.

---

## Test Results

| Video | Content | Detected | Status |
|-------|---------|----------|--------|
| `00018_.mp4` | Normal activity | 0 alerts | ✅ True negative |
| `00030_.mp4` | Person + rug | 0 alerts | ✅ FP eliminated |
| `00031_.mp4` | Abandoned suitcase | `ABANDONED_OBJECT: 1` | ✅ |
| `00036_.mp4` | Physical fight | `FIGHT: 1` | ✅ |
| `kradez.mp4` | Loitering | `LOITERING: 5` | ✅ |

**Performance** (CPU, no GPU): 16–35 FPS depending on resolution and person count.

---

## Project Structure

```
analyzes-cctv/
├── Dockerfile / docker-compose.yml
├── readme.md
├── app/
│   ├── main.py              # CLI + video loop (142 lines)
│   ├── detector.py          # ThreatDetector: YOLO + all threat checks (352 lines)
│   ├── pose_analyzer.py     # MediaPipe pose + FightClassifier (265 lines)
│   ├── visualization.py     # Skeleton + alert drawing (110 lines)
│   └── requirements.txt
└── data/
    ├── *.mp4                # Input videos
    └── output/              # Annotated videos + JSON alerts
```

## Output Format

```json
{
  "source_video": "00036_.mp4",
  "alert_summary": { "FIGHT": 1 },
  "alerts": [{
    "timestamp_sec": 3.29,
    "frame_id": 79,
    "type": "FIGHT",
    "description": "Fight detected: persons 14 & 16 | score 0.39 over 1.0s",
    "confidence": 0.887,
    "box": [435, 373, 627, 536]
  }]
}
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Detection | YOLO26n (Ultralytics) |
| Tracking | ByteTrack |
| Pose | MediaPipe PoseLandmarker Lite |
| Video I/O | OpenCV |
| Runtime | Python 3.10, PyTorch (CPU) |
| Deployment | Docker + Compose |

All models pre-downloaded at build time. No GPU or cloud dependency required.
