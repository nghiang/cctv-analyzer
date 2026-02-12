import cv2
import time
import os
import json
import glob
import argparse
from datetime import datetime, timezone
from detector import ThreatDetector


def process_video(input_path, output_dir, detector):
    """Process a single video: write annotated output + JSON alerts."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {input_path}")
        return None

    basename = os.path.splitext(os.path.basename(input_path))[0]
    output_video = os.path.join(output_dir, f"annotated_{basename}.mp4")
    metadata_path = os.path.join(output_dir, f"alerts_{basename}.json")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    print(f"\n{'='*60}")
    print(f"  Processing: {input_path}")
    print(f"  Resolution: {width}x{height} @ {fps} FPS  ({total_frames} frames)")
    print(f"  Output:     {output_video}")
    print(f"{'='*60}")

    all_alerts = []
    alert_summary = {}
    frame_count = 0
    start_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_count / fps
        alerts, annotated = detector.detect(frame, timestamp=timestamp)

        for a in alerts:
            all_alerts.append({
                "timestamp_sec": round(timestamp, 2),
                "frame_id": frame_count,
                "type": a["type"],
                "description": a["description"],
                "confidence": a["confidence"],
                "class_name": a["class_name"],
                "box": a["box"],
            })
            alert_summary[a["type"]] = alert_summary.get(a["type"], 0) + 1
            if alert_summary[a["type"]] <= 5:
                print(f"  \u26a0  [{a['type']}] t={timestamp:.1f}s | {a['description']}")

        out.write(annotated)
        frame_count += 1

        if frame_count % 100 == 0:
            elapsed = time.time() - start_time
            speed = frame_count / elapsed if elapsed > 0 else 0
            pct = frame_count / total_frames * 100 if total_frames else 0
            print(f"  ... {frame_count}/{total_frames} frames ({pct:.0f}%) \u2013 {speed:.1f} FPS")

    cap.release()
    out.release()
    elapsed = time.time() - start_time

    report = {
        "source_video": os.path.basename(input_path),
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "resolution": f"{width}x{height}",
        "fps": fps,
        "total_frames": frame_count,
        "processing_time_sec": round(elapsed, 2),
        "processing_speed_fps": round(frame_count / elapsed, 1) if elapsed > 0 else 0,
        "alert_summary": alert_summary,
        "alerts": all_alerts,
    }
    with open(metadata_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n  \u2713 Done: {frame_count} frames in {elapsed:.1f}s ({frame_count/elapsed:.1f} FPS)")
    print(f"  \u2713 Alerts: {alert_summary}")
    print(f"  \u2713 Metadata: {metadata_path}")
    return report


def reset_detector(detector):
    """Clear all per-video state between runs."""
    detector.tracks.clear()
    detector.static_objects.clear()
    detector.alert_cooldowns.clear()
    detector.fight_interactions.clear()
    detector.fight_classifier.pair_history.clear()
    detector.pose_analyzer._kp_history.clear()


def main():
    parser = argparse.ArgumentParser(description="CCTV Threat Detection Pipeline")
    parser.add_argument("--input", required=True, help="Video file or directory of .mp4s")
    parser.add_argument("--output", default="/data/output", help="Output directory")
    parser.add_argument("--model", default="yolo26n.pt", help="YOLO model weights")
    parser.add_argument("--conf", type=float, default=0.45, help="Detection confidence")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    detector = ThreatDetector(model_name=args.model, conf_threshold=args.conf)

    if os.path.isdir(args.input):
        videos = sorted(glob.glob(os.path.join(args.input, "*.mp4")))
        if not videos:
            print(f"[ERROR] No .mp4 files found in {args.input}")
            return
        print(f"Found {len(videos)} video(s) in {args.input}")
    else:
        videos = [args.input]

    summaries = []
    for video_path in videos:
        reset_detector(detector)
        report = process_video(video_path, args.output, detector)
        if report:
            summaries.append(report)


if __name__ == "__main__":
    main()
