"""
Alert system — logs violations, saves snapshots, optional sound.
"""

import csv
import os
import time
from datetime import datetime

import cv2


class AlertManager:
    """Handles violation alerts with cooldown to avoid spam."""

    def __init__(self, config):
        self.sound = config.get("sound", False)
        self.save_snapshots = config.get("save_snapshots", True)
        self.snapshot_dir = config.get("snapshot_dir", "results/violations")
        self.log_file = config.get("log_file", "results/safety_log.csv")
        self.cooldown = {}  # key -> last_alert_time
        self.cooldown_sec = 10
        self.violation_count = 0
        self.total_alerts = 0

        os.makedirs(self.snapshot_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)

        # Initialize CSV log
        if not os.path.exists(self.log_file):
            with open(self.log_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "type", "detail", "snapshot"])

    def alert(self, alert_type, detail, frame=None, key=None):
        """
        Raise an alert if not in cooldown.
        alert_type: 'zone_intrusion', 'ppe_violation'
        detail: human-readable string
        key: unique key for cooldown (e.g., 'zone_Zone1_person3')
        """
        if key is None:
            key = f"{alert_type}_{detail}"

        now = time.time()
        if key in self.cooldown and (now - self.cooldown[key]) < self.cooldown_sec:
            return False  # Still in cooldown

        self.cooldown[key] = now
        self.violation_count += 1
        self.total_alerts += 1

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        snapshot_path = ""

        # Save snapshot
        if self.save_snapshots and frame is not None:
            fname = f"{alert_type}_{self.violation_count:04d}.jpg"
            snapshot_path = os.path.join(self.snapshot_dir, fname)
            cv2.imwrite(snapshot_path, frame)

        # Log to CSV
        with open(self.log_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, alert_type, detail, snapshot_path])

        # Sound alert (simple beep)
        if self.sound:
            try:
                print("\a", end="", flush=True)  # Terminal bell
            except Exception:
                pass

        print(f"[ALERT] {timestamp} | {alert_type}: {detail}")
        return True

    def get_stats(self):
        """Return current session stats."""
        return {
            "total_alerts": self.total_alerts,
            "active_cooldowns": sum(
                1 for t in self.cooldown.values()
                if time.time() - t < self.cooldown_sec
            ),
        }
