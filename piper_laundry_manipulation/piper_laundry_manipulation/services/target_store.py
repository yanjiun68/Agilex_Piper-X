"""感知目标缓存：管理目标、稳定状态、新鲜度和 reset 边界。"""
import copy
import math
import time


class TargetStore:
    """统一管理每个物体的最新目标，并在 reset 后只接受新检测。"""

    def __init__(self, object_names, lock, clock_now_ns, monotonic=time.monotonic):
        self._lock = lock
        self._clock_now_ns = clock_now_ns
        self._monotonic = monotonic
        self.targets = {name: None for name in object_names}
        self.target_times = {name: 0.0 for name in object_names}
        self.stable = {name: False for name in object_names}
        # reset 时记录的时间边界；早于它的检测一律丢弃。
        self._minimum_stamp_ns = {name: 0 for name in object_names}

    def update_target(self, name, message):
        """Store `message` only if captured strictly after the last reset for `name`."""
        stamp_ns = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        with self._lock:
            # reset 前的旧消息不能覆盖当前观察位得到的目标。
            if stamp_ns <= self._minimum_stamp_ns[name]:
                return
            self.targets[name] = message
            self.target_times[name] = self._monotonic()

    def update_stable(self, name, stable):
        """Record the detector's stability flag for `name`."""
        with self._lock:
            self.stable[name] = bool(stable)

    def reset(self, name):
        """Clear cached state and reject detections captured before the current clock time."""
        with self._lock:
            # 清空旧目标，并从此刻开始只接受新的相机检测。
            self._minimum_stamp_ns[name] = self._clock_now_ns()
            self.targets[name] = None
            self.target_times[name] = 0.0
            self.stable[name] = False

    def fresh_stable_target(self, name, max_age_s, planning_frame):
        """Return a deep copy of `name`'s pose when stable, fresh by both clocks, and in frame."""
        with self._lock:
            target = copy.deepcopy(self.targets[name])
            received_at = self.target_times[name]
            stable = self.stable[name]
        if target is None or not stable:
            return None
        stamp_ns = target.header.stamp.sec * 1_000_000_000 + target.header.stamp.nanosec
        capture_age_s = (self._clock_now_ns() - stamp_ns) / 1e9
        # Enforce both receipt-time age (monotonic) and capture-time age (ROS clock).
        if (not math.isfinite(max_age_s) or max_age_s <= 0.0 or
                self._monotonic() - received_at > max_age_s or
                not 0.0 <= capture_age_s <= max_age_s):
            return None
        # 只返回稳定、未过期、且坐标系正确的目标。
        if target.header.frame_id != planning_frame:
            return None
        return target
