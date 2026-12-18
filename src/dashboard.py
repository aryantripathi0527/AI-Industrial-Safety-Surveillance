"""
On-screen dashboard overlay — draws stats, FPS, alerts on the video frame.
"""

import time
import cv2


class Dashboard:
    def __init__(self):
        self.fps_history = []
        self.last_time = time.time()

    def update_fps(self):
        now = time.time()
        dt = now - self.last_time
        self.last_time = now
        if dt > 0:
            self.fps_history.append(1.0 / dt)
        if len(self.fps_history) > 30:
            self.fps_history.pop(0)

    @property
    def fps(self):
        return sum(self.fps_history) / max(len(self.fps_history), 1)

    def draw_detections(self, frame, detections, persons, violations, intrusions,
                        machines=None, ppe_ok=None):
        machines = machines or []
        ppe_ok = ppe_ok or []

        # Yellow — machines/vehicles
        for det in machines:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)

        # Green — persons
        for det in persons:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Blue — hardhat/PPE worn correctly
        for det in ppe_ok:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 0), 2)

        # Red — PPE violations (no hardhat)
        for det in violations:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

    def draw_stats_panel(self, frame, num_persons, num_violations,
                         num_intrusions, total_alerts, num_machines=0):
        h, w = frame.shape[:2]
        panel_w, panel_h = 280, 185
        overlay = frame.copy()
        cv2.rectangle(overlay, (5, 5), (panel_w, panel_h), (40, 40, 40), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        y = 30
        lines = [
            f"FPS: {self.fps:.1f}",
            f"Persons: {num_persons}",
            f"Machines: {num_machines}",
            f"PPE Violations: {num_violations}",
            f"Zone Intrusions: {num_intrusions}",
            f"Total Alerts: {total_alerts}",
        ]
        for line in lines:
            color = (0, 255, 0)
            if ("Violation" in line or "Intrusion" in line):
                val = int(line.split(": ")[1])
                color = (0, 0, 255) if val > 0 else (0, 255, 0)
            cv2.putText(frame, line, (15, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            y += 25

    def draw_status_bar(self, frame, status, safe=True):
        h, w = frame.shape[:2]
        bar_color = (0, 150, 0) if safe else (0, 0, 200)
        cv2.rectangle(frame, (0, h - 35), (w, h), bar_color, -1)
        cv2.putText(frame, status, (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)