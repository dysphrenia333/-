import math
import os
import random
import queue
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import mouse as mouse_backend
from mouse import Mouse, button_states
from capture_udp import get_frame, close_capture
from detection import find_best_target, load_model, set_classes, get_available_classes
from config import config


_aimbot_running = False
_aim_enabled = False
_last_button_state = False
fps = 0.0
makcu = None
head_classes: List[int] = []
body_classes: List[int] = []

_capture_thread = None
_detection_thread = None
_tracking_thread = None
_output_thread = None
_input_thread = None

_frame_lock = threading.Lock()
_latest_frame = None
_latest_frame_id = 0
_frame_queue = queue.Queue(maxsize=1)

_detection_lock = threading.Lock()
_latest_detection_packet = None


def _get_selected_bind_buttons() -> List[int]:
    selected = getattr(config, "mouse_buttons", None)
    if not isinstance(selected, (list, tuple, set)) or not selected:
        selected = [getattr(config, "mouse_button", 0)]

    out: List[int] = []
    for item in selected:
        try:
            idx = int(item)
        except Exception:
            continue
        if 0 <= idx <= 4 and idx not in out:
            out.append(idx)

    if not out:
        try:
            fallback = int(getattr(config, "mouse_button", 0))
        except Exception:
            fallback = 0
        out = [fallback]

    config.mouse_buttons = list(out)
    config.mouse_button = int(out[0])
    return out


def _bind_debug(msg: str):
    if bool(getattr(config, "debug", False)):
        print(f"[BIND DEBUG] {msg}")


def _push_latest_frame(frame, frame_id: int):
    packet = {"frame": frame, "frame_id": int(frame_id), "timestamp": time.perf_counter()}
    try:
        _frame_queue.put_nowait(packet)
        return
    except queue.Full:
        pass

    try:
        while True:
            _frame_queue.get_nowait()
    except queue.Empty:
        pass

    try:
        _frame_queue.put_nowait(packet)
    except queue.Full:
        pass


def _pop_latest_frame(timeout: float = 0.01):
    try:
        packet = _frame_queue.get(timeout=timeout)
    except queue.Empty:
        return None

    latest = packet
    while True:
        try:
            latest = _frame_queue.get_nowait()
        except queue.Empty:
            break
    return latest


shared_state: Dict[str, Any] = {
    "running": False,
    "enabled": False,
    "frame_id": 0,
    "fps": 0.0,
    "telemetry": {},
    "track_state": None,
    "last_target": None,
    "last_output": (0, 0),
    "mode": getattr(config, "mode", "normal"),
}


class Logger:
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"

    def __init__(self):
        self.level = getattr(config, "log_level", self.INFO)
        self._order = {self.DEBUG: 10, self.INFO: 20, self.WARN: 30, self.ERROR: 40}

    def _should_log(self, level: str) -> bool:
        current = self._order.get(str(getattr(config, "log_level", self.level)).upper(), 20)
        incoming = self._order.get(level, 20)
        return incoming >= current

    def log(self, level: str, event_type: str, frame_id: int = 0,
            target_id: Optional[int] = None, score: Optional[float] = None,
            dx: Optional[float] = None, dy: Optional[float] = None,
            latency: Optional[float] = None, extra: Optional[Dict[str, Any]] = None):
        if not self._should_log(level):
            return
        payload = {
            "timestamp": round(time.time(), 6),
            "frame_id": frame_id,
            "event_type": event_type,
            "target_id": target_id,
            "score": None if score is None else round(float(score), 4),
            "dx": None if dx is None else round(float(dx), 4),
            "dy": None if dy is None else round(float(dy), 4),
            "latency": None if latency is None else round(float(latency), 6),
        }
        if extra:
            payload.update(extra)
        print(f"[{level}] {payload}")


logger = Logger()


class TelemetryManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._data: Dict[str, float] = {
            "capture_latency": 0.0,
            "inference_latency": 0.0,
            "selection_latency": 0.0,
            "tracking_latency": 0.0,
            "controller_latency": 0.0,
            "output_latency": 0.0,
            "total_latency": 0.0,
        }

    def update(self, **kwargs):
        with self._lock:
            self._data.update(kwargs)
            shared_state["telemetry"] = dict(self._data)

    def get(self) -> Dict[str, float]:
        with self._lock:
            return dict(self._data)


telemetry = TelemetryManager()

_dynamic_mod_lock = threading.Lock()
_dynamic_mod_started = False
_dynamic_mod_start_ts = 0.0
_dynamic_mod_last_update_ts = 0.0
_dynamic_mod_base: Dict[str, float] = {}
_dynamic_mod_periods: Dict[str, float] = {}
_dynamic_mod_phases: Dict[str, float] = {}


def _reset_dynamic_runtime_params():
    """Reset slow runtime modulation bases when the pipeline starts/stops."""
    global _dynamic_mod_started, _dynamic_mod_start_ts, _dynamic_mod_last_update_ts
    with _dynamic_mod_lock:
        _dynamic_mod_started = False
        _dynamic_mod_start_ts = 0.0
        _dynamic_mod_last_update_ts = 0.0
        _dynamic_mod_base.clear()
        _dynamic_mod_periods.clear()
        _dynamic_mod_phases.clear()


def _update_dynamic_runtime_params():
    """Very slow +/- drift for selected movement params, updated once per second.

    This does not affect target selection.  It only slightly changes controller
    gain inputs over a 30-60 second period when runtime_drift_enabled is True.
    """
    global _dynamic_mod_started, _dynamic_mod_start_ts, _dynamic_mod_last_update_ts
    if not bool(getattr(config, "runtime_drift_enabled", True)):
        return

    now = time.perf_counter()
    if _dynamic_mod_last_update_ts and (now - _dynamic_mod_last_update_ts) < 1.0:
        return

    attrs = ("smoothing_factor", "normal_x_speed", "normal_y_speed")
    strength = float(np.clip(getattr(config, "runtime_drift_strength", 0.10), 0.0, 0.20))
    period_min = max(5.0, float(getattr(config, "runtime_drift_period_min", 30.0)))
    period_max = max(period_min, float(getattr(config, "runtime_drift_period_max", 60.0)))

    with _dynamic_mod_lock:
        if not _dynamic_mod_started:
            _dynamic_mod_started = True
            _dynamic_mod_start_ts = now
            rng = random.Random(int(now * 1000) ^ os.getpid())
            for attr in attrs:
                _dynamic_mod_base[attr] = float(getattr(config, attr))
                _dynamic_mod_periods[attr] = rng.uniform(period_min, period_max)
                _dynamic_mod_phases[attr] = rng.uniform(0.0, math.tau)

        elapsed = now - _dynamic_mod_start_ts
        for attr in attrs:
            base = _dynamic_mod_base.get(attr, float(getattr(config, attr)))
            period = max(1e-3, _dynamic_mod_periods.get(attr, period_min))
            phase = _dynamic_mod_phases.get(attr, 0.0)
            mod = 1.0 + strength * math.sin((math.tau * elapsed / period) + phase)
            setattr(config, attr, float(base * mod))

        _dynamic_mod_last_update_ts = now



class TrackStatus(Enum):
    TRACK_ACQUIRED = "TRACK_ACQUIRED"
    TRACK_CONFIRMED = "TRACK_CONFIRMED"
    TRACK_SOFT_LOST = "TRACK_SOFT_LOST"
    TRACK_HARD_LOST = "TRACK_HARD_LOST"


@dataclass
class Target:
    pos: np.ndarray
    type: str
    dist: float
    confidence: float = 1.0
    track_score: float = 0.0
    age: int = 0
    stable_key: int = 0
    bbox: Optional[Tuple[float, float, float, float]] = None
    cls_id: Optional[int] = None
    pseudo_id: Optional[int] = None
    match_quality: float = 0.0
    ema_confidence: float = 0.0


@dataclass
class TrackState:
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    confidence: float = 0.0
    track_age: int = 0
    missed_frames: int = 0
    last_update_time: float = 0.0
    locked_flag: bool = False
    status: TrackStatus = TrackStatus.TRACK_HARD_LOST
    target_type: Optional[str] = None
    target_id: Optional[int] = None
    locked_pseudo_id: Optional[int] = None
    locked_stable_key: Optional[int] = None
    score: float = 0.0
    commitment_remaining: int = 0
    last_measurement: Optional[np.ndarray] = None
    has_measurement: bool = False


class SnapEngine:
    def __init__(self):
        self.base_snap = 0.65
        self.base_micro = 0.35
        self.reset()

    def reset(self):
        self.carry_x = 0.0
        self.carry_y = 0.0
        self.smoothed_x = 0.0
        self.smoothed_y = 0.0

    def calculate_move(self, tx: float, ty: float, fw: float, fh: float) -> Tuple[int, int]:
        smooth = max(0.001, float(getattr(config, "smoothing_factor", 0.1)))
        speed_x = float(getattr(config, "normal_x_speed", 1.0))
        speed_y = float(getattr(config, "normal_y_speed", 1.0))

        dx = (tx - (fw / 2.0)) * speed_x
        dy = (ty - (fh / 2.0)) * speed_y
        dist = math.sqrt(dx * dx + dy * dy)
        if dist < 0.5:
            return 0, 0

        ratio = self.base_snap if dist > 12 else self.base_micro
        
        # Целевая скорость (без сглаживания)
        target_x = dx * ratio * 2.0
        target_y = dy * ratio * 2.0
        
        # Экспоненциальное сглаживание: smooth ближе к 0 = очень плавно, smooth ближе к 1+ = быстро
        # alpha определяет, насколько быстро выход стремится к целевому значению
        alpha = min(1.0, smooth)
        out_x = self.smoothed_x + alpha * (target_x - self.smoothed_x)
        out_y = self.smoothed_y + alpha * (target_y - self.smoothed_y)
        
        # Сохраняем сглаженное значение для следующего кадра
        self.smoothed_x = out_x
        self.smoothed_y = out_y

        max_v = float(getattr(config, "max_speed", 65.0))
        out_x = float(np.clip(out_x, -max_v, max_v))
        out_y = float(np.clip(out_y, -max_v, max_v))

        self.carry_x += out_x
        self.carry_y += out_y
        mx, my = int(self.carry_x), int(self.carry_y)
        self.carry_x -= mx
        self.carry_y -= my
        return mx, my


class KalmanFilter2D:
    """Constant-velocity Kalman filter for 2D position + velocity.

    State vector: [x, y, vx, vy].
    Measurement: [x, y].
    Tuned for 128x128 capture: R=3.0, velocity process noise Q[2,2]=Q[3,3]=1.5.
    """

    def __init__(self, measurement_noise: float = 3.0, velocity_process_noise: float = 1.5):
        self.measurement_noise = float(measurement_noise)
        self.velocity_process_noise = float(velocity_process_noise)
        self.initial_p = 100.0

        self.x = np.zeros(4, dtype=np.float32)
        self.P = np.eye(4, dtype=np.float32) * self.initial_p
        self.F = np.eye(4, dtype=np.float32)
        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        self.R = np.eye(2, dtype=np.float32) * self.measurement_noise
        self.initialized = False

    @property
    def pos(self) -> np.ndarray:
        return self.x[:2].copy()

    @pos.setter
    def pos(self, value) -> None:
        v = np.array(value, dtype=np.float32).reshape(2)
        self.x[0:2] = v

    @property
    def vel(self) -> np.ndarray:
        return self.x[2:4].copy()

    @vel.setter
    def vel(self, value) -> None:
        v = np.array(value, dtype=np.float32).reshape(2)
        self.x[2:4] = v

    def reset(self) -> None:
        self.x[:] = 0.0
        self.P = np.eye(4, dtype=np.float32) * self.initial_p
        self.initialized = False

    def _transition(self, dt: float) -> np.ndarray:
        dt = float(np.clip(dt, 1e-4, 0.25))
        F = np.eye(4, dtype=np.float32)
        F[0, 2] = dt
        F[1, 3] = dt
        return F

    def _process_noise(self, dt: float) -> np.ndarray:
        dt = float(np.clip(dt, 1e-4, 0.25))
        Q = np.zeros((4, 4), dtype=np.float32)
        # Small position noise keeps the filter able to follow real movement without
        # turning detection noise into aggressive position jumps.
        Q[0, 0] = 0.05 * dt
        Q[1, 1] = 0.05 * dt
        # Requested velocity process noise for 128x128 capture.
        Q[2, 2] = self.velocity_process_noise
        Q[3, 3] = self.velocity_process_noise
        return Q

    def predict(self, dt: float) -> np.ndarray:
        if not self.initialized:
            return self.pos
        self.F = self._transition(dt)
        Q = self._process_noise(dt)
        self.x = (self.F @ self.x).astype(np.float32)
        self.P = (self.F @ self.P @ self.F.T + Q).astype(np.float32)
        return self.pos

    def correct(self, measurement: Optional[np.ndarray]) -> np.ndarray:
        if measurement is None:
            return self.pos

        z = np.array(measurement, dtype=np.float32).reshape(2)
        if not self.initialized:
            self.x[:] = 0.0
            self.x[0:2] = z
            self.P = np.eye(4, dtype=np.float32) * self.initial_p
            self.initialized = True
            return self.pos

        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        try:
            K = self.P @ self.H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            K = self.P @ self.H.T @ np.linalg.pinv(S)

        self.x = (self.x + K @ y).astype(np.float32)
        I = np.eye(4, dtype=np.float32)
        # Joseph form improves numerical stability.
        self.P = ((I - K @ self.H) @ self.P @ (I - K @ self.H).T + K @ self.R @ K.T).astype(np.float32)
        return self.pos


class TargetSelector:
    def __init__(self):
        self._uid = 0
        self._pseudo_uid = 0
        self._switch_streak = 0
        self._last_switch_candidate_sig = None
        self._prev_targets: List[Target] = []

    def _next_key(self) -> int:
        self._uid += 1
        return self._uid

    def _next_pseudo_id(self) -> int:
        self._pseudo_uid += 1
        return self._pseudo_uid

    def _target_signature(self, tgt: Optional[Target]) -> Optional[Tuple[Any, ...]]:
        if tgt is None:
            return None
        if tgt.pseudo_id is not None:
            return ("pid", int(tgt.pseudo_id))
        x = int(round(float(tgt.pos[0]) / 8.0))
        y = int(round(float(tgt.pos[1]) / 8.0))
        return (tgt.type, tgt.cls_id, x, y)

    def _bbox_iou(
        self,
        a: Optional[Tuple[float, float, float, float]],
        b: Optional[Tuple[float, float, float, float]],
    ) -> float:
        if a is None or b is None:
            return 0.0
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        denom = area_a + area_b - inter
        return inter / denom if denom > 1e-6 else 0.0

    def _target_size(self, tgt: Target) -> Tuple[float, float]:
        if tgt.bbox is None:
            return (0.0, 0.0)
        x1, y1, x2, y2 = tgt.bbox
        return max(0.0, x2 - x1), max(0.0, y2 - y1)

    def _association_predicted_pos(self, prev: Target) -> np.ndarray:
        """Predict previous target center a tiny bit using current tracker velocity.

        Detection and selection run on different frames.  At 128x128 a few pixels
        matter, so the pseudo-id matcher uses a very short velocity projection
        instead of comparing only raw old centers.
        """
        pos = np.array(prev.pos, dtype=np.float32)
        try:
            tr = shared_state.get("track_state") or {}
            vel = tr.get("velocity")
            if isinstance(vel, (list, tuple)) and len(vel) == 2:
                v = np.array([float(vel[0]), float(vel[1])], dtype=np.float32)
                dt = float(getattr(config, "pseudo_id_prediction_dt", 1.0 / 120.0))
                dt = float(np.clip(dt, 0.0, 0.05))
                pos = pos + v * dt
        except Exception:
            pass
        return pos

    def _temporal_match_score(self, prev: Target, cur: Target) -> float:
        predicted_prev = self._association_predicted_pos(prev)
        center_dist = float(np.linalg.norm(cur.pos - predicted_prev))
        iou = self._bbox_iou(prev.bbox, cur.bbox)
        # On 128x128 tiny boxes make IoU unstable, so rely less on IoU and more
        # on size/type/class continuity.
        small_capture = max(float(getattr(config, "capture_width", 128)), float(getattr(config, "capture_height", 128))) <= 160.0
        if small_capture:
            iou *= 0.70
        same_cls = 1.0 if prev.cls_id == cur.cls_id and prev.cls_id is not None else 0.0
        same_type = 1.0 if prev.type == cur.type else 0.0
        pw, ph = self._target_size(prev)
        cw, ch = self._target_size(cur)
        if pw > 1e-3 and ph > 1e-3 and cw > 1e-3 and ch > 1e-3:
            size_ratio = min(cw / pw, pw / cw, ch / ph, ph / ch)
            size_score = max(0.0, min(1.0, size_ratio))
        else:
            size_score = 0.0
        return (1.8 * iou) + (0.6 * same_cls) + (0.4 * same_type) + (1.5 * size_score) - (0.018 * center_dist)

    def _assign_pseudo_ids(self, targets: List[Target]) -> None:
        if not targets:
            self._prev_targets = []
            return

        unmatched_prev = set(range(len(self._prev_targets)))
        proposals: List[Tuple[float, int, int]] = []
        for cur_idx, cur in enumerate(targets):
            for prev_idx, prev in enumerate(self._prev_targets):
                score = self._temporal_match_score(prev, cur)
                proposals.append((score, cur_idx, prev_idx))

        assigned_cur = set()
        for score, cur_idx, prev_idx in sorted(proposals, key=lambda x: x[0], reverse=True):
            if cur_idx in assigned_cur or prev_idx not in unmatched_prev:
                continue
            prev = self._prev_targets[prev_idx]
            cur = targets[cur_idx]
            predicted_prev = self._association_predicted_pos(prev)
            center_dist = float(np.linalg.norm(cur.pos - predicted_prev))
            iou = self._bbox_iou(prev.bbox, cur.bbox)
            max_match_dist = float(getattr(config, "pseudo_id_max_distance", 36.0))
            min_match_iou = float(getattr(config, "pseudo_id_min_iou", 0.05))
            accept = score >= float(getattr(config, "pseudo_id_min_score", 0.15))
            accept = accept and (center_dist <= max_match_dist or iou >= min_match_iou)
            if not accept:
                continue
            cur.pseudo_id = prev.pseudo_id if prev.pseudo_id is not None else self._next_pseudo_id()
            cur.age = int(prev.age) + 1
            cur.match_quality = max(0.0, min(1.0, (score + 1.0) / 3.0))
            ema_alpha = float(np.clip(getattr(config, "pseudo_id_confidence_ema_alpha", 0.55), 0.05, 0.95))
            prev_ema = float(prev.ema_confidence) if prev.ema_confidence > 0.0 else float(prev.confidence)
            cur.ema_confidence = ((1.0 - ema_alpha) * prev_ema) + (ema_alpha * float(cur.confidence))
            assigned_cur.add(cur_idx)
            unmatched_prev.remove(prev_idx)

        for cur_idx, cur in enumerate(targets):
            if cur_idx in assigned_cur:
                continue
            cur.pseudo_id = self._next_pseudo_id()
            cur.age = max(1, int(cur.age) or 1)
            cur.match_quality = 0.0
            cur.ema_confidence = float(cur.confidence)

        self._prev_targets = [
            Target(
                pos=np.array(t.pos, dtype=np.float32),
                type=t.type,
                dist=float(t.dist),
                confidence=float(t.confidence),
                track_score=float(t.track_score),
                age=int(t.age),
                stable_key=int(t.stable_key),
                bbox=t.bbox,
                cls_id=t.cls_id,
                pseudo_id=t.pseudo_id,
                match_quality=float(t.match_quality),
                ema_confidence=float(t.ema_confidence),
            )
            for t in targets
        ]

    def _find_lock_match(
        self,
        targets: List[Target],
        predicted: np.ndarray,
        lock_match_radius: float,
        locked_confidence_floor: float,
    ) -> Optional[Target]:
        best: Optional[Target] = None
        best_score = -1e9
        strong_match_quality = float(getattr(config, "lock_strong_match_quality", 0.55))
        min_match_quality = float(getattr(config, "lock_min_match_quality", 0.22))
        min_iou = float(getattr(config, "lock_min_iou", 0.06))
        iou_weight = float(getattr(config, "lock_iou_weight", 10.0))
        pid_bonus = float(getattr(config, "lock_pseudo_id_bonus", 4.0))
        match_quality_bonus = float(getattr(config, "lock_match_quality_bonus", 7.0))
        age_bonus = float(getattr(config, "lock_age_bonus", 0.7))
        for tgt in targets:
            conf_like = max(float(tgt.confidence), float(tgt.ema_confidence))
            dist = float(np.linalg.norm(tgt.pos - predicted))
            if dist > lock_match_radius:
                continue
            mq = float(tgt.match_quality)
            iou_like = max(0.0, min(1.0, (mq * 2.2) - 0.2))
            has_temporal_support = int(tgt.age) > 1 or mq >= strong_match_quality or iou_like >= min_iou
            if conf_like < locked_confidence_floor and not has_temporal_support:
                continue
            if mq < min_match_quality and not (conf_like >= locked_confidence_floor + 0.10 and dist <= lock_match_radius * 0.40):
                continue

            score = -(0.11 * dist)
            score += 2.0 * conf_like
            score += match_quality_bonus * mq
            score += iou_weight * iou_like
            score += age_bonus * min(float(tgt.age), 6.0)
            if tgt.pseudo_id is not None and int(tgt.age) > 1:
                score += pid_bonus
            if score > best_score:
                best = tgt
                best_score = score
        return best

    def normalize_targets(self, raw_targets: List[Dict[str, Any]]) -> List[Target]:
        targets: List[Target] = []
        for item in raw_targets or []:
            pos = np.array(item.get("pos", [0, 0]), dtype=np.float32)
            conf = item.get("confidence", item.get("conf", 1.0))
            conf = 1.0 if conf is None else float(conf)
            bbox = item.get("bbox")
            bbox_tuple = tuple(float(v) for v in bbox) if bbox is not None else None
            targets.append(Target(
                pos=pos,
                type=item.get("type", "BODY"),
                dist=float(item.get("dist", 0.0)),
                confidence=conf,
                track_score=float(item.get("track_score", 0.0)),
                age=int(item.get("age", 0)),
                stable_key=self._next_key(),
                bbox=bbox_tuple,
                cls_id=item.get("cls_id"),
            ))
        self._assign_pseudo_ids(targets)
        return targets

    def _score_target(self, tgt: Target, locked_pos: Optional[np.ndarray], center: np.ndarray) -> float:
        w_center = float(getattr(config, "w_center_distance", 0.020))
        w_prev = float(getattr(config, "w_prev_position_distance", 0.045))
        w_conf = float(getattr(config, "w_confidence", 6.0))
        head_bonus = float(getattr(config, "head_priority_bonus", 12.0))
        body_bonus = float(getattr(config, "body_priority_bonus", 0.0))
        continuity_bonus = float(getattr(config, "continuity_bonus", 8.0))
        continuity_radius = float(getattr(config, "continuity_radius", 40.0))
        locked_confidence_scale = float(getattr(config, "locked_confidence_scale", 0.35))
        pseudo_id_bonus = float(getattr(config, "pseudo_id_bonus", 6.0))
        match_quality_bonus = float(getattr(config, "match_quality_bonus", 7.0))
        ema_conf_scale = float(getattr(config, "ema_confidence_scale", 0.65))

        center_dist = float(np.linalg.norm(tgt.pos - center))
        conf_like = max(float(tgt.confidence), float(tgt.ema_confidence) * ema_conf_scale)
        score = -w_center * center_dist
        if locked_pos is not None:
            prev_dist = float(np.linalg.norm(tgt.pos - locked_pos))
            score -= w_prev * prev_dist
            if prev_dist <= continuity_radius:
                continuity = 1.0 - (prev_dist / max(continuity_radius, 1e-6))
                score += continuity_bonus * continuity
                score += (w_conf * locked_confidence_scale) * conf_like
            else:
                score += w_conf * conf_like
        else:
            score += w_conf * conf_like
        if tgt.pseudo_id is not None and int(tgt.age) > 1:
            score += pseudo_id_bonus
        score += match_quality_bonus * float(tgt.match_quality)
        score += head_bonus if tgt.type == "HEAD" else body_bonus
        return score

    def select(self, targets: List[Target], track_state: TrackState,
               frame_shape: Tuple[int, int], frame_id: int) -> Tuple[Optional[Target], List[Target]]:
        t0 = time.perf_counter()
        h, w = frame_shape[:2]
        center = np.array([w / 2.0, h / 2.0], dtype=np.float32)
        predicted = track_state.pos if track_state.locked_flag else None
        tracking_radius = float(getattr(config, "tracking_radius", 90.0))
        switch_delta = float(getattr(config, "switch_delta", 2.5))
        switch_margin = float(getattr(config, "switch_margin", 1.20))
        switch_confirm_frames = int(getattr(config, "switch_confirm_frames", 3))
        lock_match_radius = float(getattr(config, "lock_match_radius", 35.0))
        locked_confidence_floor = float(getattr(config, "locked_confidence_floor", 0.12))
        hard_switch_conf_advantage = float(getattr(config, "new_target_confidence_advantage_required", 0.20))
        mixed_match_radius = float(getattr(config, "mixed_match_radius", tracking_radius))
        commitment_remaining = int(track_state.commitment_remaining)

        for tgt in targets:
            tgt.track_score = self._score_target(tgt, predicted, center)

        if not targets:
            self._switch_streak = 0
            self._last_switch_candidate_sig = None
            telemetry.update(selection_latency=time.perf_counter() - t0)
            return None, []

        candidate_pool = targets
        nearby = targets
        current_match: Optional[Target] = None
        continuity_fallback: Optional[Target] = None
        if predicted is not None:
            nearby = [t for t in targets if float(np.linalg.norm(t.pos - predicted)) <= mixed_match_radius]
            current_match = self._find_lock_match(
                targets=targets,
                predicted=predicted,
                lock_match_radius=lock_match_radius,
                locked_confidence_floor=locked_confidence_floor,
            )
            if nearby:
                candidate_pool = nearby
                continuity_fallback = max(
                    nearby,
                    key=lambda t: (
                        t.match_quality,
                        -float(np.linalg.norm(t.pos - predicted)),
                        max(float(t.ema_confidence), float(t.confidence)),
                    ),
                )
            elif commitment_remaining > 0:
                self._switch_streak = 0
                self._last_switch_candidate_sig = None
                telemetry.update(selection_latency=time.perf_counter() - t0)
                return None, targets

        if bool(getattr(config, "aim_lock_until_lost", True)) and track_state.locked_flag and predicted is not None:
            # Hard lock-until-lost: keep the same identity while the track is
            # alive.  Do not switch to another target just because score/confidence
            # is better.  First search the full target list by persistent pseudo-id
            # or stable key, even when the object is outside lock_match_radius.
            self._switch_streak = 0
            self._last_switch_candidate_sig = None
            locked_choice: Optional[Target] = None
            locked_pid = getattr(track_state, "locked_pseudo_id", None)
            locked_key = getattr(track_state, "locked_stable_key", None)

            pid_matches = [t for t in targets if locked_pid is not None and t.pseudo_id == locked_pid]
            if pid_matches:
                locked_choice = max(
                    pid_matches,
                    key=lambda t: (
                        float(t.match_quality),
                        int(t.age),
                        max(float(t.ema_confidence), float(t.confidence)),
                        -float(np.linalg.norm(t.pos - predicted)),
                    ),
                )
            elif locked_key is not None:
                for t in targets:
                    if t.stable_key == locked_key:
                        locked_choice = t
                        break

            # Extra guard: if the current locked track is already close to the
            # center, ignore all other targets.  If the exact identity is not
            # visible this frame, return None so TargetTracker enters soft-lost
            # instead of snapping to a neighbor.
            center_guard = float(getattr(config, "lock_center_guard_radius", 30.0))
            current_center_dist = float(np.linalg.norm(np.array(track_state.pos, dtype=np.float32) - center))
            if locked_choice is None and current_center_dist < center_guard:
                telemetry.update(selection_latency=time.perf_counter() - t0)
                return None, targets

            telemetry.update(selection_latency=time.perf_counter() - t0)
            return locked_choice, targets

        head_pool = [t for t in candidate_pool if t.type == "HEAD"]
        body_pool = [t for t in candidate_pool if t.type != "HEAD"]

        def best_of(items: List[Target]) -> Optional[Target]:
            return max(items, key=lambda t: t.track_score) if items else None

        preferred = best_of(head_pool) or best_of(body_pool)
        if preferred is None:
            self._switch_streak = 0
            self._last_switch_candidate_sig = None
            telemetry.update(selection_latency=time.perf_counter() - t0)
            return None, targets

        if track_state.locked_flag and predicted is not None and current_match is not None:
            if track_state.target_type == "BODY":
                head_upgrade_margin = float(getattr(config, "head_upgrade_margin", 1.08))
                head_upgrade_conf_floor = float(getattr(config, "head_upgrade_confidence_floor", 0.24))
                head_upgrade_match_quality = float(getattr(config, "head_upgrade_match_quality", 0.18))
                head_upgrade_radius = float(getattr(config, "head_upgrade_radius", min(tracking_radius, lock_match_radius * 1.35)))
                nearby_heads = [
                    t for t in targets
                    if t.type == "HEAD" and float(np.linalg.norm(t.pos - predicted)) <= head_upgrade_radius
                ]
                if nearby_heads:
                    best_head = max(
                        nearby_heads,
                        key=lambda t: (
                            t.track_score,
                            max(float(t.confidence), float(t.ema_confidence)),
                            float(t.match_quality),
                        ),
                    )
                    head_conf_like = max(float(best_head.confidence), float(best_head.ema_confidence))
                    current_conf_like = max(float(current_match.confidence), float(current_match.ema_confidence))
                    current_score = float(current_match.track_score)
                    current_is_weak_body = (
                        current_conf_like < max(locked_confidence_floor + 0.04, 0.20)
                        or float(current_match.match_quality) < 0.20
                    )
                    better_head = (
                        head_conf_like >= head_upgrade_conf_floor
                        and float(best_head.match_quality) >= head_upgrade_match_quality
                        and (
                            best_head.track_score > current_score * head_upgrade_margin
                            or current_is_weak_body
                        )
                    )
                    if better_head:
                        self._switch_streak = 0
                        self._last_switch_candidate_sig = None
                        logger.log(Logger.INFO, "TRACK_HEAD_UPGRADE", frame_id=frame_id,
                                   target_id=best_head.stable_key, score=best_head.track_score,
                                   extra={
                                       "from_type": track_state.target_type,
                                       "to_type": best_head.type,
                                       "head_conf": round(head_conf_like, 3),
                                       "body_conf": round(current_conf_like, 3),
                                       "head_mq": round(float(best_head.match_quality), 3),
                                       "body_mq": round(float(current_match.match_quality), 3),
                                   })
                        telemetry.update(selection_latency=time.perf_counter() - t0)
                        return best_head, targets

            self._switch_streak = 0
            self._last_switch_candidate_sig = None
            telemetry.update(selection_latency=time.perf_counter() - t0)
            return current_match, targets

        if track_state.locked_flag and predicted is not None:
            current_score = float(track_state.score)
            preferred_dist = float(np.linalg.norm(preferred.pos - predicted))
            class_upgrade = track_state.target_type != "HEAD" and preferred.type == "HEAD"
            hard_geom = preferred_dist > tracking_radius
            hard_score = preferred.track_score > max(current_score + switch_delta, current_score * switch_margin)
            preferred_conf_like = max(float(preferred.confidence), float(preferred.ema_confidence))
            hard_conf = preferred_conf_like >= float(track_state.confidence) + hard_switch_conf_advantage
            persistent_candidate = int(preferred.age) >= int(getattr(config, "pseudo_id_switch_min_age", 2)) or float(preferred.match_quality) >= 0.45
            hard_evidence = hard_score and (class_upgrade or hard_geom or hard_conf) and persistent_candidate

            if not hard_evidence:
                self._switch_streak = 0
                self._last_switch_candidate_sig = None
                if continuity_fallback is not None and (
                    float(np.linalg.norm(continuity_fallback.pos - predicted)) <= mixed_match_radius
                    and (
                        max(float(continuity_fallback.confidence), float(continuity_fallback.ema_confidence)) >= locked_confidence_floor
                        or float(continuity_fallback.match_quality) >= 0.30
                    )
                ):
                    telemetry.update(selection_latency=time.perf_counter() - t0)
                    return continuity_fallback, targets
                logger.log(Logger.INFO, "TRACK_SWITCH_REJECTED", frame_id=frame_id,
                           target_id=preferred.stable_key, score=preferred.track_score,
                           extra={
                               "reason": "no_hard_evidence",
                               "preferred_dist": round(preferred_dist, 3),
                               "current_score": round(current_score, 3),
                               "preferred_age": int(preferred.age),
                               "match_quality": round(float(preferred.match_quality), 3),
                           })
                telemetry.update(selection_latency=time.perf_counter() - t0)
                return None, targets

            cand_sig = self._target_signature(preferred)
            if cand_sig == self._last_switch_candidate_sig:
                self._switch_streak += 1
            else:
                self._last_switch_candidate_sig = cand_sig
                self._switch_streak = 1

            if self._switch_streak < switch_confirm_frames:
                if continuity_fallback is not None and continuity_fallback is not preferred:
                    telemetry.update(selection_latency=time.perf_counter() - t0)
                    return continuity_fallback, targets
                logger.log(Logger.INFO, "TRACK_SWITCH_DELAYED", frame_id=frame_id,
                           target_id=preferred.stable_key, score=preferred.track_score,
                           extra={
                               "switch_streak": self._switch_streak,
                               "switch_confirm_frames": switch_confirm_frames,
                               "preferred_age": int(preferred.age),
                           })
                telemetry.update(selection_latency=time.perf_counter() - t0)
                return None, targets

            logger.log(Logger.INFO, "TRACK_SWITCH_ACCEPTED", frame_id=frame_id,
                       target_id=preferred.stable_key, score=preferred.track_score,
                       extra={
                           "switch_streak": self._switch_streak,
                           "preferred_dist": round(preferred_dist, 3),
                           "current_score": round(current_score, 3),
                           "preferred_age": int(preferred.age),
                           "match_quality": round(float(preferred.match_quality), 3),
                       })
            self._switch_streak = 0
            self._last_switch_candidate_sig = None

        telemetry.update(selection_latency=time.perf_counter() - t0)
        return preferred, targets


class TargetTracker:
    def __init__(self):
        self.state = TrackState()
        self.filter = KalmanFilter2D()
        self._target_uid = 0

    def _next_target_id(self) -> int:
        self._target_uid += 1
        return self._target_uid

    def reset(self, frame_id: int = 0):
        had_lock = self.state.locked_flag
        self.state = TrackState()
        self.filter.reset()
        shared_state["track_state"] = None
        if had_lock:
            logger.log(Logger.INFO, "TRACK_HARD_LOST", frame_id=frame_id)

    def update(self, target: Optional[Target], frame_shape: Tuple[int, int], frame_id: int) -> Optional[np.ndarray]:
        t0 = time.perf_counter()
        now = time.perf_counter()
        dt = max(1e-3, now - self.state.last_update_time) if self.state.last_update_time else (1.0 / 120.0)
        prediction = self.filter.predict(dt)

        lock_timeout = float(getattr(config, "lock_timeout", 0.6))
        max_missed = max(1, int(round(lock_timeout * 20.0)))
        confirm_frames = int(getattr(config, "confirm_frames", 3))
        commitment_frames = int(getattr(config, "commitment_window_frames", 8))
        weak_conf = float(getattr(config, "weak_confidence_threshold", 0.28))
        ghost_follow_frames = int(getattr(config, "ghost_follow_frames", 1))
        measurement_quality_floor = float(getattr(config, "measurement_quality_floor", 0.34))
        correction_quality_floor = float(getattr(config, "correction_quality_floor", 0.52))
        confidence_floor = float(getattr(config, "measurement_confidence_floor", max(0.18, weak_conf * 0.75)))
        hard_reject_dist = float(getattr(config, "measurement_hard_reject_distance", 26.0))
        far_reject_scale = float(getattr(config, "far_measurement_reject_scale", 1.15))
        weak_blend_scale = float(np.clip(getattr(config, "weak_measurement_blend_scale", 0.38), 0.05, 1.0))
        max_size_jump = float(getattr(config, "max_bbox_size_jump", 2.6))

        control_pos: Optional[np.ndarray] = None

        measurement_quality = 0.0
        measurement_valid = False
        measurement_strong = False
        bbox_jump_bad = False
        if target is not None:
            conf = float(target.confidence)
            conf_like = max(conf, float(target.ema_confidence))
            measurement_quality = float(target.match_quality)
            dist_to_prediction = float(np.linalg.norm(target.pos - prediction)) if self.filter.initialized else 0.0

            if target.bbox is not None and self.state.locked_flag and self.state.has_measurement:
                prev = shared_state.get("last_target") or {}
                prev_bbox = prev.get("bbox")
                if isinstance(prev_bbox, (list, tuple)) and len(prev_bbox) == 4:
                    x1, y1, x2, y2 = [float(v) for v in prev_bbox]
                    pw, ph = max(1e-3, x2 - x1), max(1e-3, y2 - y1)
                    tx1, ty1, tx2, ty2 = target.bbox
                    tw, th = max(1e-3, tx2 - tx1), max(1e-3, ty2 - ty1)
                    size_ratio = max(tw / pw, pw / tw, th / ph, ph / th)
                    bbox_jump_bad = size_ratio > max_size_jump

            measurement_valid = (
                conf_like >= confidence_floor
                or measurement_quality >= measurement_quality_floor
                or int(target.age) >= 2
            )
            if self.filter.initialized and dist_to_prediction > hard_reject_dist:
                measurement_valid = measurement_valid and (
                    measurement_quality >= correction_quality_floor
                    or conf_like >= confidence_floor + 0.12
                )
            if bbox_jump_bad and measurement_quality < correction_quality_floor:
                measurement_valid = False

            measurement_strong = measurement_valid and (
                measurement_quality >= correction_quality_floor
                or conf_like >= max(confidence_floor + 0.10, weak_conf)
            )
            if self.filter.initialized and dist_to_prediction > (hard_reject_dist * far_reject_scale):
                measurement_strong = False

        if target is not None and measurement_valid:
            conf = float(target.confidence)
            conf_like = max(conf, float(target.ema_confidence))
            alpha_scale = 0.45 if conf_like < weak_conf else 1.0
            if not measurement_strong:
                alpha_scale *= 0.55
            corrected = self.filter.correct(target.pos)
            kalman_velocity = self.filter.vel.copy()
            if self.state.track_age <= 1 or not np.all(np.isfinite(self.state.velocity)):
                self.state.velocity = kalman_velocity.astype(np.float32)
            else:
                vel_alpha = float(np.clip(getattr(config, "tracker_velocity_ema_alpha", 0.32), 0.05, 1.0))
                self.state.velocity = ((1.0 - vel_alpha) * self.state.velocity + vel_alpha * kalman_velocity).astype(np.float32)
                self.filter.vel = self.state.velocity.copy()
            self.state.pos = corrected.copy()
            self.state.confidence = conf_like
            self.state.track_age += 1
            self.state.missed_frames = 0
            self.state.last_update_time = now
            self.state.locked_flag = True
            self.state.target_type = target.type
            self.state.locked_pseudo_id = target.pseudo_id
            self.state.locked_stable_key = target.stable_key
            self.state.score = float(target.track_score)
            self.state.commitment_remaining = max(0, commitment_frames)
            self.state.last_measurement = np.array(target.pos, dtype=np.float32)
            self.state.has_measurement = True

            if self.state.target_id is None:
                self.state.target_id = self._next_target_id()

            if self.state.track_age == 1:
                self.state.status = TrackStatus.TRACK_ACQUIRED
                logger.log(Logger.INFO, "TRACK_ACQUIRED", frame_id=frame_id,
                           target_id=self.state.target_id, score=self.state.score)
            elif self.state.track_age >= confirm_frames:
                if self.state.status != TrackStatus.TRACK_CONFIRMED:
                    logger.log(Logger.INFO, "TRACK_CONFIRMED", frame_id=frame_id,
                               target_id=self.state.target_id, score=self.state.score)
                self.state.status = TrackStatus.TRACK_CONFIRMED

            blend = float(np.clip(getattr(config, "prediction_blend", 0.18), 0.0, 0.35))
            if conf_like < weak_conf:
                blend *= max(0.10, conf_like / max(weak_conf, 1e-6))
            if not measurement_strong:
                blend *= weak_blend_scale
            control_pos = (1.0 - blend) * target.pos + blend * corrected
        else:
            if target is not None and self.state.locked_flag:
                logger.log(Logger.DEBUG, "MEASUREMENT_REJECTED", frame_id=frame_id,
                           target_id=self.state.target_id, score=float(target.track_score),
                           extra={
                               "conf": round(float(target.confidence), 3),
                               "ema_conf": round(float(target.ema_confidence), 3),
                               "mq": round(float(target.match_quality), 3),
                           })
            if not self.state.locked_flag:
                telemetry.update(tracking_latency=time.perf_counter() - t0)
                return None

            self.state.missed_frames += 1
            self.state.last_update_time = now
            self.state.commitment_remaining = max(0, self.state.commitment_remaining - 1)
            self.state.has_measurement = False
            self.state.pos = prediction.copy()
            self.state.velocity *= float(getattr(config, "lost_velocity_damping", 0.20))
            self.filter.vel = self.state.velocity.copy()

            if self.state.missed_frames <= ghost_follow_frames:
                control_pos = prediction.copy()
            else:
                control_pos = None

            if self.state.missed_frames < max_missed:
                if self.state.status != TrackStatus.TRACK_SOFT_LOST:
                    logger.log(Logger.INFO, "TRACK_SOFT_LOST", frame_id=frame_id,
                               target_id=self.state.target_id, score=self.state.score)
                self.state.status = TrackStatus.TRACK_SOFT_LOST
            else:
                logger.log(Logger.INFO, "TRACK_HARD_LOST", frame_id=frame_id,
                           target_id=self.state.target_id, score=self.state.score)
                self.reset(frame_id=frame_id)
                telemetry.update(tracking_latency=time.perf_counter() - t0)
                return None

        shared_state["track_state"] = {
            "pos": tuple(float(v) for v in self.state.pos),
            "velocity": tuple(float(v) for v in self.state.velocity),
            "confidence": float(self.state.confidence),
            "track_age": int(self.state.track_age),
            "missed_frames": int(self.state.missed_frames),
            "last_update_time": float(self.state.last_update_time),
            "locked_flag": bool(self.state.locked_flag),
            "status": self.state.status.value,
            "target_type": self.state.target_type,
            "target_id": self.state.target_id,
            "locked_pseudo_id": None if self.state.locked_pseudo_id is None else int(self.state.locked_pseudo_id),
            "locked_stable_key": None if self.state.locked_stable_key is None else int(self.state.locked_stable_key),
            "score": float(self.state.score),
            "commitment_remaining": int(self.state.commitment_remaining),
            "has_measurement": bool(self.state.has_measurement),
        }
        telemetry.update(tracking_latency=time.perf_counter() - t0)
        return None if control_pos is None else np.array(control_pos, dtype=np.float32)


class MotionController:
    def __init__(self):
        self.snap = SnapEngine()
        self.prev_error = np.zeros(2, dtype=np.float32)
        self.prev_command = np.zeros(2, dtype=np.float32)
        self.settled = False
        self.last_tremor_time = 0.0

    def reset(self):
        self.snap.reset()
        self.prev_error[:] = 0.0
        self.prev_command[:] = 0.0
        self.settled = False
        self.last_tremor_time = 0.0

    def compute(self, control_pos: Optional[np.ndarray], frame_shape: Tuple[int, int], frame_id: int) -> Tuple[int, int]:
        t0 = time.perf_counter()
        if control_pos is None:
            self.reset()
            telemetry.update(controller_latency=time.perf_counter() - t0)
            return 0, 0

        h, w = frame_shape[:2]
        center = np.array([w / 2.0, h / 2.0], dtype=np.float32)
        error = np.array(control_pos, dtype=np.float32) - center

        micro_deadzone = float(getattr(config, "micro_deadzone", 0.35))
        near_target = float(getattr(config, "near_target_threshold", 6.0))
        pd_d = float(getattr(config, "pd_d", 0.12))
        damping_factor = float(getattr(config, "damping_factor", 0.45))
        max_acc = float(getattr(config, "max_acceleration", 14.0))
        delta_limit = float(getattr(config, "command_delta_limit", 18.0))
        settle_enabled = bool(getattr(config, "aim_settle_enabled", False))
        settle_radius = float(getattr(config, "aim_settle_radius", 0.8))
        release_radius = max(settle_radius + 0.1, float(getattr(config, "aim_release_radius", 1.6)))
        settle_stable_delta = float(getattr(config, "aim_settle_stable_delta", 0.45))
        near_cap_enabled = bool(getattr(config, "near_target_command_cap", False))

        error_len = float(np.linalg.norm(error))
        d_error_raw = error - self.prev_error
        error_delta_len = float(np.linalg.norm(d_error_raw))
        target_is_stable = error_delta_len <= settle_stable_delta

        # Soft settle: do not hard-stop in the settle zone.  When the target is
        # close, weaken the command later after normal controller math.  This
        # avoids a "locked mouse" feeling while still reducing center jitter.
        settle_zone = False
        if settle_enabled:
            settle_zone = (error_len <= settle_radius) or (self.settled and error_len <= release_radius)
            self.settled = bool(settle_zone)
        else:
            self.settled = False

        if abs(error[0]) < micro_deadzone:
            error[0] = 0.0
        if abs(error[1]) < micro_deadzone:
            error[1] = 0.0
        if error[0] == 0.0 and error[1] == 0.0 and not settle_zone:
            self.snap.reset()
            self.prev_error = error.copy()
            self.prev_command[:] = 0.0
            telemetry.update(controller_latency=time.perf_counter() - t0)
            return 0, 0

        base_dx, base_dy = self.snap.calculate_move(control_pos[0], control_pos[1], w, h)
        command = np.array([base_dx, base_dy], dtype=np.float32)

        d_error = d_error_raw
        command += pd_d * d_error

        if abs(error[0]) < near_target:
            command[0] *= 0.45
        if abs(error[1]) < near_target:
            command[1] *= 0.45

        # Near target, never ask for more movement than needed to enter the
        # settle radius.  This prevents high speed settings from generating a
        # command that flies through the target and then comes back next frame.
        if near_cap_enabled and error_len < near_target * 2.5:
            for i in range(2):
                allowed = max(0.0, abs(float(error[i])) - settle_radius)
                if allowed <= 0.0:
                    command[i] = 0.0
                else:
                    command[i] = float(np.clip(command[i], -allowed, allowed))

        if error[0] * self.prev_error[0] < 0:
            command[0] *= damping_factor
            logger.log(Logger.DEBUG, "OUTPUT_DAMPED", frame_id=frame_id, dx=command[0], dy=command[1])
        if error[1] * self.prev_error[1] < 0:
            command[1] *= damping_factor
            logger.log(Logger.DEBUG, "OUTPUT_DAMPED", frame_id=frame_id, dx=command[0], dy=command[1])

        command[0] = float(np.clip(command[0], self.prev_command[0] - max_acc, self.prev_command[0] + max_acc))
        command[1] = float(np.clip(command[1], self.prev_command[1] - max_acc, self.prev_command[1] + max_acc))
        command[0] = float(np.clip(command[0], self.prev_command[0] - delta_limit, self.prev_command[0] + delta_limit))
        command[1] = float(np.clip(command[1], self.prev_command[1] - delta_limit, self.prev_command[1] + delta_limit))

        if settle_zone:
            command *= 0.20
            now_tremor = time.perf_counter()
            if (now_tremor - self.last_tremor_time) >= 0.10 and random.random() < 0.05:
                command[0] += random.randint(-1, 1)
                command[1] += random.randint(-1, 1)
                self.last_tremor_time = now_tremor

        # Tiny non-deterministic 0-1 px variation, but only when the command is
        # already large enough to avoid amplifying near-zero jitter.
        if random.random() < 0.10:
            if abs(float(command[0])) >= 1.0:
                command[0] += random.randint(-1, 1)
            if abs(float(command[1])) >= 1.0:
                command[1] += random.randint(-1, 1)

        self.prev_error = error.copy()
        self.prev_command = command.copy()
        out = (int(round(command[0])), int(round(command[1])))
        telemetry.update(controller_latency=time.perf_counter() - t0)
        return out


class OutputExecutor:
    def __init__(self):
        self._lock = threading.Lock()
        self._latest_command: Optional[Tuple[int, int, str]] = None
        self._last_sent_ts = 0.0
        self._last_command = (0, 0)
        self._silent_last_click_ts = 0.0

    def submit(self, dx: int, dy: int, mode: str):
        with self._lock:
            self._latest_command = (int(dx), int(dy), str(mode))

    def get_latest(self) -> Optional[Tuple[int, int, str]]:
        with self._lock:
            cmd = self._latest_command
            self._latest_command = None
            return cmd

    def _filtered_command(self, dx: int, dy: int) -> Tuple[int, int, bool]:
        spike_limit = int(getattr(config, "spike_limit", 127))
        dx = int(np.clip(dx, -spike_limit, spike_limit))
        dy = int(np.clip(dy, -spike_limit, spike_limit))

        min_step = float(getattr(config, "output_min_step", 0.0))
        if abs(dx) < min_step:
            dx = 0
        if abs(dy) < min_step:
            dy = 0

        max_delta = int(getattr(config, "output_delta_limit", 127))
        prev_dx, prev_dy = self._last_command
        dx = int(np.clip(dx, prev_dx - max_delta, prev_dx + max_delta))
        dy = int(np.clip(dy, prev_dy - max_delta, prev_dy + max_delta))
        skipped = dx == 0 and dy == 0
        return dx, dy, skipped

    def send_now(self, dx: int, dy: int, mode: str, frame_id: int = 0):
        global makcu
        t0 = time.perf_counter()
        if makcu is None:
            telemetry.update(output_latency=time.perf_counter() - t0)
            return

        now = time.perf_counter()
        dx, dy, skipped = self._filtered_command(int(dx), int(dy))
        if skipped:
            telemetry.update(output_latency=time.perf_counter() - t0)
            return

        force_normal = bool(getattr(config, "stream_force_normal_moves", True))
        if mode == "bezier" and not force_normal:
            makcu.move_bezier(
                dx,
                dy,
                int(getattr(config, "bezier_segments", 5)),
                int(getattr(config, "bezier_ctrl_x", 20)),
                int(getattr(config, "bezier_ctrl_y", 20)),
            )
        else:
            makcu.move(dx, dy)

        if mode == "silent":
            silent_cd = float(getattr(config, "silent_cooldown", 0.18))
            if (now - self._silent_last_click_ts) >= silent_cd and hasattr(makcu, "click"):
                self._silent_last_click_ts = now

        self._last_command = (dx, dy)
        self._last_sent_ts = now
        shared_state["last_output"] = (dx, dy)
        telemetry.update(output_latency=time.perf_counter() - t0)

    def process_once(self, frame_id: int):
        cmd = self.get_latest()
        if cmd is None:
            return
        dx, dy, mode = cmd
        self.send_now(dx, dy, mode, frame_id=frame_id)




class SmoothCommandStreamer:
    """Streams old/controller dx-dy commands as small 1000 Hz reports.

    This intentionally has NO target prediction, NO velocity feedback loop and NO
    virtual-error dynamics.  Tracking computes the same legacy command once per
    detector update; this class only splits that already-computed command into
    tiny mouse reports so the output looks like normal 1000 Hz mouse movement.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self.reset()

    def reset(self):
        with getattr(self, "_lock", threading.RLock()):
            self.remaining = np.zeros(2, dtype=np.float32)
            self.frame_id = 0
            self.mode = "normal"
            self.last_submit_ts = 0.0
            self.active = False
            self.last_sign = np.zeros(2, dtype=np.int8)
            shared_state["command_streamer"] = {"active": False}

    def clear(self, reason: str = "clear", frame_id: int = 0):
        with self._lock:
            self.remaining[:] = 0.0
            self.active = False
            self.last_sign[:] = 0
            shared_state["command_streamer"] = {"active": False, "reason": str(reason), "frame_id": int(frame_id)}

    def submit(self, dx: int, dy: int, mode: str, frame_id: int = 0):
        dx = int(dx)
        dy = int(dy)
        with self._lock:
            if dx == 0 and dy == 0:
                self.remaining[:] = 0.0
                self.active = False
                self.last_sign[:] = 0
                shared_state["command_streamer"] = {"active": False, "reason": "zero_command", "frame_id": int(frame_id)}
                return

            # New tracker command replaces the old unspent command.  This avoids
            # fighting stale movement when the detector updates again.
            self.remaining = np.array([dx, dy], dtype=np.float32)
            self.frame_id = int(frame_id)
            self.mode = str(mode)
            self.last_submit_ts = time.perf_counter()
            self.active = True
            self.last_sign = np.sign(self.remaining).astype(np.int8)
            shared_state["command_streamer"] = {
                "active": True,
                "remaining": (float(self.remaining[0]), float(self.remaining[1])),
                "frame_id": int(frame_id),
            }

    def tick(self) -> Tuple[int, int, str, int]:
        with self._lock:
            if not self.active:
                return 0, 0, self.mode, self.frame_id

            timeout = float(getattr(config, "stream_command_timeout", 0.018))
            if (time.perf_counter() - self.last_submit_ts) > timeout:
                self.remaining[:] = 0.0
                self.active = False
                self.last_sign[:] = 0
                return 0, 0, self.mode, self.frame_id

            max_step = max(1, int(getattr(config, "stream_max_step_per_tick", 1)))
            min_abs = float(getattr(config, "stream_min_remaining", 0.35))

            out = np.zeros(2, dtype=np.int32)
            for i in range(2):
                rem = float(self.remaining[i])
                if abs(rem) <= min_abs:
                    self.remaining[i] = 0.0
                    continue
                if random.random() < 0.30 and max_step > 1:
                    step_cap = 1
                else:
                    step_cap = max_step
                step = int(np.sign(rem) * min(step_cap, max(1, math.ceil(abs(rem)))))
                out[i] = step
                self.remaining[i] -= step

            # If both axes finished, burn the command.  Nothing is resent.
            if abs(float(self.remaining[0])) <= min_abs and abs(float(self.remaining[1])) <= min_abs:
                self.remaining[:] = 0.0
                self.active = False
                self.last_sign[:] = 0

            shared_state["command_streamer"] = {
                "active": bool(self.active),
                "remaining": (float(self.remaining[0]), float(self.remaining[1])),
                "sent": (int(out[0]), int(out[1])),
                "frame_id": int(self.frame_id),
            }
            return int(out[0]), int(out[1]), self.mode, int(self.frame_id)



selector = TargetSelector()
tracker = TargetTracker()
controller = MotionController()
streamer = SmoothCommandStreamer()
executor = OutputExecutor()


def capture_loop():
    global _latest_frame, _latest_frame_id, fps
    frame_count = 0
    fps_start = time.perf_counter()
    while _aimbot_running:
        t0 = time.perf_counter()
        frame = get_frame()
        telemetry.update(capture_latency=time.perf_counter() - t0)
        if frame is None:
            time.sleep(0.0005)
            continue

        with _frame_lock:
            _latest_frame = frame
            _latest_frame_id += 1
            frame_id = _latest_frame_id
            shared_state["frame_id"] = frame_id

        _push_latest_frame(frame, frame_id)

        frame_count += 1
        elapsed = time.perf_counter() - fps_start
        if elapsed >= 1.0:
            fps = frame_count / elapsed
            shared_state["fps"] = fps
            tel = telemetry.get()
            print(
                f"[FPS] capture={fps:.1f} "
                f"| lat(ms): cap={tel.get('capture_latency', 0.0)*1000:.1f} "
                f"inf={tel.get('inference_latency', 0.0)*1000:.1f} "
                f"trk={tel.get('tracking_latency', 0.0)*1000:.1f} "
                f"out={tel.get('output_latency', 0.0)*1000:.1f}"
            )
            frame_count = 0
            fps_start = time.perf_counter()


def detection_loop():
    global _latest_detection_packet
    while _aimbot_running:
        packet = _pop_latest_frame(timeout=0.02)
        if packet is None:
            continue

        frame = packet["frame"]
        frame_id = packet["frame_id"]

        t0 = time.perf_counter()
        raw_targets = find_best_target(frame, head_classes=head_classes, body_classes=body_classes)
        telemetry.update(inference_latency=time.perf_counter() - t0)

        det_packet = {
            "frame": frame,
            "frame_id": frame_id,
            "targets": selector.normalize_targets(raw_targets),
            "timestamp": time.perf_counter(),
        }
        with _detection_lock:
            _latest_detection_packet = det_packet


def _update_bind_state(frame_id: int):
    global _aim_enabled, _last_button_state
    selected_buttons = _get_selected_bind_buttons()
    is_pressed = any(bool(button_states.get(idx, False)) for idx in selected_buttons)
    bind_mode = str(getattr(config, "bind_type", "toggle")).lower()
    previous_enabled = _aim_enabled

    if bind_mode == "toggle":
        if is_pressed and not _last_button_state:
            _aim_enabled = not _aim_enabled
            print(f"[AIMBOT] {'=== ON ===' if _aim_enabled else '=== OFF ==='}")
    else:
        _aim_enabled = is_pressed

    if previous_enabled != _aim_enabled or is_pressed != _last_button_state:
        _bind_debug(f"frame={frame_id} buttons={selected_buttons} pressed={is_pressed} enabled={_aim_enabled}")

    _last_button_state = is_pressed
    shared_state["enabled"] = _aim_enabled
    shared_state["mode"] = str(getattr(config, "mode", "normal"))
    if not _aim_enabled:
        tracker.reset(frame_id=frame_id)
        streamer.reset()
        controller.reset()


def input_loop():
    frame_id = 0
    while _aimbot_running:
        frame_id = int(shared_state.get("frame_id", frame_id))
        _update_bind_state(frame_id)
        time.sleep(0.002)


def tracking_loop():
    last_processed_id = -1
    while _aimbot_running:
        with _detection_lock:
            packet = _latest_detection_packet
        if packet is None or packet["frame_id"] == last_processed_id:
            time.sleep(0.001)
            continue

        frame = packet["frame"]
        frame_id = packet["frame_id"]
        targets = packet["targets"]
        last_processed_id = frame_id

        if not _aim_enabled:
            continue

        _update_dynamic_runtime_params()

        frame_shape = frame.shape[:2]
        selected, _ = selector.select(targets, tracker.state, frame_shape, frame_id)
        control_pos = tracker.update(selected, frame_shape, frame_id)
        shared_state["last_target"] = None if selected is None else {
            "pos": tuple(float(v) for v in selected.pos),
            "type": selected.type,
            "dist": float(selected.dist),
            "confidence": float(selected.confidence),
            "track_score": float(selected.track_score),
            "age": int(selected.age),
            "bbox": None if selected.bbox is None else tuple(float(v) for v in selected.bbox),
            "match_quality": float(selected.match_quality),
            "ema_confidence": float(selected.ema_confidence),
        }

        total_latency = sum(v for k, v in telemetry.get().items() if k != "total_latency")
        telemetry.update(total_latency=total_latency)

        dx, dy = controller.compute(control_pos, frame_shape, frame_id)
        mode = str(getattr(config, "mode", "normal"))
        if dx == 0 and dy == 0:
            # Burn only the unspent scripted movement.  Do not engage any
            # persistent lock and do not bias the next command; the next valid
            # tracking update can move immediately.
            streamer.clear(reason="deadzone_zero", frame_id=frame_id)
        else:
            streamer.submit(dx, dy, mode, frame_id=frame_id)


def output_loop():
    next_tick = time.perf_counter()
    while _aimbot_running:
        hz = float(getattr(config, "controller_hz", 1000.0))
        interval = 1.0 / max(1.0, hz)
        now = time.perf_counter()
        if now < next_tick:
            time.sleep(min(next_tick - now, 0.001))
            continue
        next_tick += interval
        if next_tick < now - interval:
            next_tick = now + interval

        dx, dy, mode, frame_id = streamer.tick()
        if dx != 0 or dy != 0:
            executor.send_now(dx, dy, mode, frame_id=frame_id)


def update_classes(h_list, b_list):
    global head_classes, body_classes
    all_c = get_available_classes()
    if not all_c:
        head_classes = []
        body_classes = []
        return
    cmap = {name: i for i, name in enumerate(all_c)}
    head_classes = [cmap[c] for c in (h_list or []) if c in cmap]
    body_classes = [cmap[c] for c in (b_list or []) if c in cmap]
    set_classes(head_classes + body_classes)


def set_mode(mode: str):
    config.mode = mode
    shared_state["mode"] = mode


def reload_profile():
    if hasattr(config, "load_profile") and hasattr(config, "current_profile"):
        try:
            if config.load_profile(config.current_profile):
                logger.log(Logger.INFO, "PROFILE_LOADED")
        except Exception:
            pass


def get_shared_state() -> Dict[str, Any]:
    return shared_state


def start_pipeline(model_path=None):
    start_aimbot(model_path)


def stop_pipeline():
    stop_aimbot()


def update_classes_runtime(head, body):
    update_classes(head, body)


def is_mouse_connected() -> bool:
    return bool(getattr(mouse_backend, "is_connected", False))


def connect_mouse() -> bool:
    global makcu
    if is_mouse_connected() and makcu is not None:
        return True
    try:
        makcu = Mouse()
        return is_mouse_connected()
    except Exception as e:
        print(f"[SYSTEM] Failed to connect MAKCU: {e}")
        makcu = None
        return False


def disconnect_mouse() -> None:
    global makcu
    if makcu is None:
        return
    try:
        cleanup = getattr(makcu, "cleanup", None)
        if callable(cleanup):
            cleanup()
    except Exception:
        pass
    makcu = None


def start_aimbot(path=None):
    global _aimbot_running, _aim_enabled, _last_button_state, makcu
    global _capture_thread, _detection_thread, _tracking_thread, _output_thread, _input_thread
    global _latest_frame, _latest_frame_id, _latest_detection_packet

    if path:
        ok = load_model(path)
        if ok is False:
            print(f"[SYSTEM] Failed to load model: {path}")
            return
        logger.log(Logger.INFO, "MODEL_SWITCHED", extra={"model_path": path})
        update_classes(getattr(config, "head_classes", []), getattr(config, "body_classes", []))

    if _aimbot_running:
        return

    _latest_frame = None
    _latest_frame_id = 0
    _latest_detection_packet = None
    try:
        while True:
            _frame_queue.get_nowait()
    except queue.Empty:
        pass
    controller.reset()
    streamer.reset()
    tracker.reset()
    _reset_dynamic_runtime_params()
    _aim_enabled = False
    _last_button_state = False
    shared_state["running"] = True
    shared_state["enabled"] = False

    if not is_mouse_connected():
        connect_mouse()

    _aimbot_running = True

    _input_thread = threading.Thread(target=input_loop, daemon=True)
    _capture_thread = threading.Thread(target=capture_loop, daemon=True)
    _detection_thread = threading.Thread(target=detection_loop, daemon=True)
    _tracking_thread = threading.Thread(target=tracking_loop, daemon=True)
    _output_thread = threading.Thread(target=output_loop, daemon=True)

    for t in (_input_thread, _capture_thread, _detection_thread, _tracking_thread, _output_thread):
        t.start()
    _bind_debug(
        f"start_aimbot | bind_type={getattr(config, 'bind_type', 'toggle')} "
        f"selected={_get_selected_bind_buttons()} "
        f"mouse_button={getattr(config, 'mouse_button', None)} "
        f"mouse_buttons={getattr(config, 'mouse_buttons', None)}"
    )
    print("[SYSTEM] Started.")


start_botbot = start_aimbot
start_pipeline = start_aimbot


def stop_aimbot():
    global _aimbot_running, _aim_enabled, _last_button_state
    _aimbot_running = False
    _aim_enabled = False
    _last_button_state = False
    shared_state["running"] = False
    shared_state["enabled"] = False
    controller.reset()
    streamer.reset()
    tracker.reset()
    close_capture()
    disconnect_mouse()
    print("[SYSTEM] Stopped.")


stop_botbot = stop_aimbot
stop_pipeline = stop_aimbot


def start():
    start_aimbot()


def stop():
    stop_aimbot()
