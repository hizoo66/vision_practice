"""Line-cross counting logic for crop targets."""

import time

import numpy as np
from std_msgs.msg import Int32


class LineCrossCounter:
    """Track target centers and count virtual-line crossings."""

    def __init__(
        self,
        axis: str,
        ratio: float,
        deadband_px: float,
        max_distance_px: float,
        track_timeout_sec: float,
        count_cooldown_sec: float,
    ) -> None:
        self.axis = axis if axis in ("x", "y") else "x"
        self.ratio = max(0.0, min(1.0, float(ratio)))
        self.deadband_px = float(deadband_px)
        self.max_distance_px = float(max_distance_px)
        self.track_timeout_sec = float(track_timeout_sec)
        self.count_cooldown_sec = float(count_cooldown_sec)

        self.count = 0
        self._next_track_id = 1
        self._tracks = {}

    def reset(self) -> None:
        """Reset tracks and count."""
        self.count = 0
        self._next_track_id = 1
        self._tracks = {}

    def make_count_msg(self) -> Int32:
        """Build std_msgs/Int32 count message."""
        msg = Int32()
        msg.data = int(self.count)
        return msg

    def update(self, targets, frame_w: int, frame_h: int) -> bool:
        """Update tracks and return True when count changed."""
        now = time.monotonic()
        centers = self._extract_target_centers_px(targets, frame_w, frame_h)

        stale_ids = []
        for track_id, track in self._tracks.items():
            if (now - track["last_seen"]) > self.track_timeout_sec:
                stale_ids.append(track_id)
        for track_id in stale_ids:
            self._tracks.pop(track_id, None)

        changed = False
        unmatched_track_ids = set(self._tracks.keys())
        for center in centers:
            best_track_id = None
            best_dist = float("inf")
            for track_id in unmatched_track_ids:
                track_center = self._tracks[track_id]["center"]
                dist = float(np.hypot(
                    center[0] - track_center[0],
                    center[1] - track_center[1],
                ))
                if dist < best_dist:
                    best_dist = dist
                    best_track_id = track_id

            if (
                best_track_id is not None
                and best_dist <= self.max_distance_px
            ):
                track_id = best_track_id
                unmatched_track_ids.discard(track_id)
            else:
                track_id = self._next_track_id
                self._next_track_id += 1
                self._tracks[track_id] = {
                    "center": center,
                    "side": self._side_of_virtual_line(center, frame_w, frame_h),
                    "last_seen": now,
                    "last_count_time": 0.0,
                }
                continue

            track = self._tracks[track_id]
            prev_side = int(track["side"])
            curr_side = self._side_of_virtual_line(center, frame_w, frame_h)
            if (
                prev_side != 0
                and curr_side != 0
                and prev_side != curr_side
                and (now - float(track["last_count_time"]))
                >= self.count_cooldown_sec
            ):
                self.count += 1
                changed = True
                track["last_count_time"] = now

            if curr_side != 0:
                track["side"] = curr_side
            track["center"] = center
            track["last_seen"] = now

        return changed

    def _extract_target_centers_px(self, targets, frame_w: int, frame_h: int):
        centers = []
        for target in targets:
            x_px = None
            y_px = None

            if hasattr(target, "tomato_center_px_depth"):
                tomato_center = getattr(target, "tomato_center_px_depth")
                tx = float(tomato_center.x)
                ty = float(tomato_center.y)
                if np.isfinite(tx) and np.isfinite(ty):
                    x_px = tx
                    y_px = ty

            if x_px is None or y_px is None:
                if not hasattr(target, "pose"):
                    continue
                pose = target.pose.pose.position
                px = float(pose.x)
                py = float(pose.y)
                if not (np.isfinite(px) and np.isfinite(py)):
                    continue
                if 0.0 <= px <= 1.0 and 0.0 <= py <= 1.0:
                    x_px = px * float(frame_w)
                    y_px = py * float(frame_h)
                else:
                    x_px = px
                    y_px = py

            if x_px is None or y_px is None:
                continue

            x_px = float(np.clip(x_px, 0.0, max(0.0, float(frame_w - 1))))
            y_px = float(np.clip(y_px, 0.0, max(0.0, float(frame_h - 1))))
            centers.append((x_px, y_px))
        return centers

    def _side_of_virtual_line(self, center, frame_w: int, frame_h: int):
        if self.axis == "x":
            line_pos = float(frame_w) * self.ratio
            value = float(center[0])
        else:
            line_pos = float(frame_h) * self.ratio
            value = float(center[1])

        delta = value - line_pos
        if abs(delta) <= self.deadband_px:
            return 0
        return 1 if delta > 0.0 else -1
