"""
Industrial Safety Surveillance System — Main Loop

Runs YOLOv8 object detection on a camera feed and monitors for:
  1. PPE violations (no hardhat, no vest)
  2. Restricted zone intrusions

Usage:
    python src/main.py                     # Run with webcam
    python src/main.py --source video.mp4  # Run on video file
    python src/main.py --headless          # No display (Pi without monitor)
"""

import argparse
import os
import sys
import time

import cv2
import yaml

# Add parent dir so imports work from any cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from detector import SafetyDetector
from zones import ZoneManager
from alerts import AlertManager
from dashboard import Dashboard


def load_config(path="config.yaml"):
    """Load configuration from YAML file."""
    # Try multiple paths
    for try_path in [path, os.path.join(os.path.dirname(__file__), "..", path)]:
        if os.path.exists(try_path):
            with open(try_path, "r") as f:
                return yaml.safe_load(f)
    print(f"Warning: Config not found at {path}, using defaults")
    return {}


def main():
    parser = argparse.ArgumentParser(description="Industrial Safety System")
    parser.add_argument("--source", default=None,
                        help="Camera index (0,1) or video file path")
    parser.add_argument("--config", default="config.yaml",
                        help="Path to config.yaml")
    parser.add_argument("--headless", action="store_true",
                        help="Run without display (for Pi without monitor)")
    parser.add_argument("--weights", default=None,
                        help="Override model weights path")
    parser.add_argument("--record", default=None,
                        help="Save processed video to file (e.g. output.mp4)")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    cam_cfg = config.get("camera", {})
    model_cfg = config.get("model", {})
    zone_cfg = config.get("zones", {})
    alert_cfg = config.get("alerts", {})

    # Camera source
    source = args.source
    if source is None:
        source = cam_cfg.get("source", 0)
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    # Initialize components
    weights = args.weights or model_cfg.get("weights", "yolov8n.pt")
    ppe_weights = model_cfg.get("ppe_weights", None)
    print(f"Loading COCO model: {weights}")
    detector = SafetyDetector(
        weights=weights,
        ppe_weights=ppe_weights,
        conf=model_cfg.get("confidence", 0.25),
        iou=model_cfg.get("iou", 0.45),
        imgsz=model_cfg.get("imgsz", 1280),
    )
    print(f"COCO classes: {list(detector.class_names.values())[:10]}...")
    if detector.ppe_model:
        print(f"PPE classes: {list(detector.ppe_class_names.values())}")

    # Zone manager
    zone_mgr = None
    if zone_cfg.get("enabled", False) and zone_cfg.get("restricted"):
        zone_mgr = ZoneManager(zone_cfg["restricted"])
        print(f"Loaded {len(zone_mgr.zones)} restricted zones")

    # Alert manager
    alert_mgr = AlertManager(alert_cfg)

    # Dashboard
    dash = Dashboard()

    # Open camera
    print(f"Opening camera source: {source}")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Cannot open camera/video source '{source}'")
        sys.exit(1)

    # For webcam, set resolution; for video files, read native resolution
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.get("width", 1280))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.get("height", 720))

    # Get actual video dimensions
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video resolution: {vid_w}x{vid_h}")

    # Calculate display size — fit to screen while keeping aspect ratio
    max_display_w = 1280
    max_display_h = 720
    scale = min(max_display_w / vid_w, max_display_h / vid_h, 1.0)
    display_w = int(vid_w * scale)
    display_h = int(vid_h * scale)
    needs_resize = scale < 1.0
    if needs_resize:
        print(f"Display scaled to: {display_w}x{display_h} (ratio preserved)")

    # Video recording setup
    recorder = None
    if args.record:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        rec_w = display_w if needs_resize else vid_w
        rec_h = display_h if needs_resize else vid_h
        recorder = cv2.VideoWriter(args.record, fourcc, 20.0, (rec_w, rec_h))
        print(f"Recording to: {args.record} ({rec_w}x{rec_h})")

    print("=" * 50)
    print("  Industrial Safety Surveillance System")
    print("=" * 50)
    print("Press 'q' to quit")
    print()

    frame_count = 0
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                # If video file, loop or exit
                if isinstance(source, str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            frame_count += 1
            h, w = frame.shape[:2]

            # --- Detection ---
            detections = detector.detect(frame)       # COCO model
            ppe_dets = detector.detect_ppe(frame)     # PPE model
            persons = detector.get_persons(detections)
            machines = detector.get_machines(detections)
            ppe_violations = detector.get_ppe_violations(ppe_dets, persons)

            # --- Zone intrusion check ---
            intrusions = []
            if zone_mgr:
                intrusions = zone_mgr.check_intrusions(persons, w, h)

            # --- Alerts ---
            for person, zone in intrusions:
                alert_mgr.alert(
                    "zone_intrusion",
                    f"Person entered {zone.name}",
                    frame=frame,
                    key=f"zone_{zone.name}_{id(person)}",
                )

            for viol in ppe_violations:
                alert_mgr.alert(
                    "ppe_violation",
                    f"{viol.class_name} detected ({viol.confidence:.0%})",
                    frame=frame,
                    key=f"ppe_{viol.class_name}_{id(viol)}",
                )

            # --- Draw overlays (for display or recording) ---
            if not args.headless or recorder:
                if zone_mgr:
                    zone_mgr.draw_all(frame)

                dash.update_fps()
                ppe_ok = detector.get_ppe_ok(ppe_dets, persons)
                dash.draw_detections(frame, detections, persons,
                                     ppe_violations, intrusions, machines,
                                     ppe_ok=ppe_ok)

                stats = alert_mgr.get_stats()
                dash.draw_stats_panel(
                    frame,
                    num_persons=len(persons),
                    num_violations=len(ppe_violations),
                    num_intrusions=len(intrusions),
                    total_alerts=stats["total_alerts"],
                    num_machines=len(machines),
                )

                is_safe = len(ppe_violations) == 0 and len(intrusions) == 0
                status = "ALL CLEAR" if is_safe else "WARNING: SAFETY VIOLATION DETECTED"
                dash.draw_status_bar(frame, status, safe=is_safe)

                if needs_resize:
                    display_frame = cv2.resize(frame, (display_w, display_h))
                else:
                    display_frame = frame

                # Record processed frame
                if recorder:
                    recorder.write(display_frame)

                # Show window only if not headless
                if not args.headless:
                    cv2.imshow("Industrial Safety System", display_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == 27:
                        break

            # Headless stats printout
            if args.headless and frame_count % 100 == 0:
                elapsed = time.time() - start_time
                print(f"[Frame {frame_count}] "
                      f"FPS: {frame_count / elapsed:.1f} | "
                      f"Persons: {len(persons)} | "
                      f"Machines: {len(machines)} | "
                      f"PPE violations: {len(ppe_violations)} | "
                      f"Intrusions: {len(intrusions)} | "
                      f"Total alerts: {alert_mgr.total_alerts}")

    except KeyboardInterrupt:
        print("\nStopped by user")

    # Cleanup
    elapsed = time.time() - start_time
    print(f"\nSession summary:")
    print(f"  Duration: {elapsed:.0f} sec")
    print(f"  Frames processed: {frame_count}")
    print(f"  Average FPS: {frame_count / max(elapsed, 1):.1f}")
    print(f"  Total alerts: {alert_mgr.total_alerts}")
    print(f"  Log saved to: {alert_mgr.log_file}")

    cap.release()
    if recorder:
        recorder.release()
        print(f"  Recorded video saved to: {args.record}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
