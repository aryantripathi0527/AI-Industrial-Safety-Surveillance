"""
Restricted zone management.
Zones are polygons defined in normalized coordinates (0-1).
A person whose foot (bottom-center of bbox) enters a zone triggers an alert.
"""

import cv2
import numpy as np


class Zone:
    """A single restricted zone polygon."""

    def __init__(self, name, points, color=(0, 0, 255)):
        self.name = name
        self.points_norm = np.array(points, dtype=np.float32)  # normalized
        self.color = tuple(color)

    def get_pixel_points(self, frame_w, frame_h):
        """Convert normalized points to pixel coordinates."""
        pts = self.points_norm.copy()
        pts[:, 0] *= frame_w
        pts[:, 1] *= frame_h
        return pts.astype(np.int32)

    def contains(self, point, frame_w, frame_h):
        """Check if a pixel-coordinate point is inside this zone."""
        poly = self.get_pixel_points(frame_w, frame_h)
        result = cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), False)
        return result >= 0

    def draw(self, frame, alpha=0.25):
        """Draw the zone on frame with semi-transparent fill."""
        h, w = frame.shape[:2]
        pts = self.get_pixel_points(w, h)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], self.color)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.polylines(frame, [pts], True, self.color, 2)
        # Label
        cx = int(pts[:, 0].mean())
        cy = int(pts[:, 1].mean())
        cv2.putText(frame, self.name, (cx - 40, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


class ZoneManager:
    """Manages all restricted zones."""

    def __init__(self, zone_configs):
        self.zones = []
        for zc in zone_configs:
            self.zones.append(Zone(
                name=zc["name"],
                points=zc["points"],
                color=zc.get("color", [0, 0, 255]),
            ))

    def check_intrusions(self, persons, frame_w, frame_h):
        """
        Check which persons are inside restricted zones.
        Returns list of (person_detection, zone) tuples.
        """
        intrusions = []
        for person in persons:
            foot = person.bottom_center
            for zone in self.zones:
                if zone.contains(foot, frame_w, frame_h):
                    intrusions.append((person, zone))
        return intrusions

    def draw_all(self, frame):
        """Draw all zones on frame."""
        for zone in self.zones:
            zone.draw(frame)
