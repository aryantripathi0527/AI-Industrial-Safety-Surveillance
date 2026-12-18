# AI-Powered Industrial Safety Surveillance System

Real-time safety monitoring system using dual YOLOv8 models on Raspberry Pi 5. Detects persons, machines/vehicles, and PPE (hardhat) compliance from camera or video feeds.

## Features

- **Person Detection** — YOLOv8n (COCO) for real-time person and vehicle/machine detection
- **PPE Compliance** — YOLOv8s PPE model detects hardhat presence with person-overlap filtering
- **Restricted Zone Monitoring** — Configurable zones that trigger alerts on intrusion (optional)
- **Live Dashboard** — On-screen stats panel with FPS, person count, machine count, PPE violations, and alert status
- **Video Recording** — Save processed video with all overlays (boxes, stats, status bar)
- **Headless Mode** — Run without display (supports recording in headless mode)
- **Aspect Ratio Preservation** — Handles any video resolution

## Architecture

```
Camera/Video → YOLOv8n (COCO)  → Persons, Machines/Vehicles
             → YOLOv8s (PPE)   → Hardhat / NO-Hardhat
             → Overlap Filter   → PPE violations (only near detected persons)
             → Dashboard        → Boxes, Stats Panel, Status Bar
             → VideoWriter      → Recorded output (optional)
```

## Hardware

- Raspberry Pi 5 (8GB recommended)
- USB Camera or Pi Camera Module
- Monitor (optional — supports headless operation)

## Installation

```bash
git clone <repo-url>
cd industrial_safety
python3 -m venv .venv
source .venv/bin/activate
pip install ultralytics opencv-python pyyaml
```

For headless (no monitor):
```bash
pip install opencv-python-headless pyyaml ultralytics
```

## Usage

**Webcam (live):**
```bash
python3 src/main.py
```

**Video file:**
```bash
python3 src/main.py --source data/v1.mp4
```

**Record processed output:**
```bash
python3 src/main.py --source data/v1.mp4 --record output.mp4
```

**Headless with recording:**
```bash
python3 src/main.py --source data/v1.mp4 --record output.mp4 --headless
```

## Project Structure

```
industrial_safety/
├── config.yaml              # Model and zone configuration
├── requirements.txt         # Python dependencies
├── README.md
├── src/
│   ├── main.py              # Main application loop
│   ├── detector.py          # Dual-model YOLOv8 detection engine
│   ├── dashboard.py         # On-screen overlay rendering
│   ├── zones.py             # Restricted zone management
│   └── alerts.py            # Alert tracking and logging
├── models/
│   └── yolov8s-ppe/
│       └── best.pt          # PPE detection model weights
└── data/                    # Test videos (not included)
```

## Configuration

Edit `config.yaml`:

```yaml
model:
  weights: "yolov8n.pt"           # COCO model
  ppe_weights: "models/yolov8s-ppe/best.pt"  # PPE model
  confidence: 0.25                # COCO confidence threshold
  iou: 0.45
  imgsz: 1280

zones:
  enabled: false                  # Enable/disable zone monitoring
```

## Detection Details

| Detection      | Model    | Confidence | Color  |
|----------------|----------|------------|--------|
| Persons        | YOLOv8n  | 0.25       | Green  |
| Machines       | YOLOv8n  | 0.25       | Yellow |
| Hardhat OK     | YOLOv8s  | 0.45       | Blue   |
| PPE Violation  | YOLOv8s  | 0.45       | Red    |

PPE detections are filtered by person overlap — a hardhat/no-hardhat detection only counts if it overlaps with a detected person bounding box, reducing false positives from caps, signs, etc.

## Controls

- Press `q` or `Esc` to quit (display mode)
- Press `Ctrl+C` to stop (headless mode)

## Author

Aryan Tripathi
Jaypee Institute of information technology

