import json
import os
from copy import deepcopy

DEFAULT_CONFIG = {
    # General
    "makcu_connected": False,
    "mode": "bezier",
    "bind_type": "toggle",
    "mouse_button": 3,
    "mouse_buttons": [3],
    "debug": False,
    "log_level": "INFO",

    # Capture
    "capture_mode": "udp_myself",  # 1pc | obs | udp_myself
    "capture_width": 128,
    "capture_height": 128,
    "obs_bind_ip": "0.0.0.0",
    "obs_udp_port": 5000,
    "udp_bind_ip": "0.0.0.0",
    "udp_port": 12345,
    "udp_timeout_sec": 1.0,

    # Model / classes
    "current_model": "",
    "head_classes": [],
    "body_classes": [],
    "detection_confidence_threshold": 0.45,
    "max_detections": 6,

    # Movement
    "smoothing_factor": 0.14,
    "normal_x_speed": 1.0,
    "normal_y_speed": 1.0,
    "max_speed": 200.0,

    # Bezier
    "bezier_segments": 5,
    "bezier_ctrl_x": 20,
    "bezier_ctrl_y": 20,

    # Tracking / anti-switch tuned
    "lock_timeout": 1.2,
    "tracking_radius": 38.0,
    "lock_match_radius": 16.0,
    "locked_confidence_floor": 0.12,
    "continuity_bonus": 14.0,
    "continuity_radius": 56.0,
    "locked_confidence_scale": 0.35,
    "switch_margin": 1.38,
    "switch_confirm_frames": 18,
    "new_target_confidence_advantage_required": 0.26,
    "switch_delta": 3.4,
    "commitment_window_frames": 18,
    "confirm_frames": 5,
    "ghost_follow_frames": 6,
    "weak_confidence_threshold": 0.28,
    "prediction_blend": 0.18,
    "lost_velocity_damping": 0.20,

    # Selector tuning
    "w_confidence": 6.0,
    "w_prev_position_distance": 0.050,
    "w_center_distance": 0.020,
    "head_priority_bonus": 15.0,
    "head_upgrade_margin": 1.06,
    "head_upgrade_confidence_floor": 0.22,
    "head_upgrade_match_quality": 0.22,
    "body_priority_bonus": 0.0,
    "pseudo_id_bonus": 6.0,
    "match_quality_bonus": 7.0,
    "ema_confidence_scale": 0.65,
    "pseudo_id_max_distance": 14.0,
    "pseudo_id_min_iou": 0.08,
    "pseudo_id_min_score": 0.2,
    "pseudo_id_confidence_ema_alpha": 0.55,
    "pseudo_id_switch_min_age": 2,

    # Hard lock / lock-until-lost
    "aim_lock_until_lost": True,
    "hard_lock_radius": 48.0,
    "hard_lock_min_conf": 0.16,
    "hard_lock_min_match": 0.18,
    "prediction_weight": 0.10,
    "hard_lock_bias": 22.0,
    "hard_switch_min_match_quality": 0.42,
    "hard_switch_min_age": 3,

    # Target acquisition timeout
    "target_stale_timeout": 0.35,

    # Tracker filter
    "tracker_alpha": 0.66,
    "tracker_beta": 0.14,

    # Legacy controller stability
    "micro_deadzone": 1.0,
    "near_target_threshold": 5.0,
    "aim_settle_enabled": True,
    "aim_settle_radius": 2.5,
    "aim_release_radius": 5.0,
    "aim_settle_stable_delta": 0.45,
    "near_target_command_cap": False,
    "pd_d": 0.0,
    "damping_factor": 0.35,
    "max_acceleration": 200.0,
    "command_delta_limit": 200.0,

    "controller_hz": 1000.0,

    # Slow runtime modulation for movement parameters
    "runtime_drift_enabled": True,
    "runtime_drift_strength": 0.10,
    "runtime_drift_period_min": 30.0,
    "runtime_drift_period_max": 60.0,

    # 1000 Hz command streamer.  Legacy controller computes dx/dy once per
    # tracking update; streamer only splits that command into tiny reports.
    "stream_max_step_per_tick": 3,
    "stream_command_timeout": 0.014,
    "stream_min_remaining": 0.18,

    # Output
    "output_min_step": 0.0,
    "output_delta_limit": 32,
    "output_rate_hz": 220.0,
    "spike_limit": 127,

    # Shape / post filter
    "max_box_area_fraction": 0.55,
    "min_head_box_area": 14.0,
    "min_head_box_fraction": 0.00045,
    "max_head_box_fraction": 0.12,
    "head_min_aspect": 0.45,
    "head_max_aspect": 1.85,
    "head_detection_confidence_floor": 0.40,
    "min_body_box_area": 30.0,
    "min_body_box_fraction": 0.0012,
    "max_body_box_fraction": 0.65,
    "body_min_aspect": 0.22,
    "body_max_aspect": 1.25,
    "body_detection_confidence_floor": 0.35,
    "duplicate_iou_threshold": 0.62,
    "duplicate_center_distance": 10.0,
    "max_targets_after_filter": 8,
    "measurement_quality_floor": 0.34,
    "correction_quality_floor": 0.52,
    "measurement_confidence_floor": 0.18,
    "measurement_hard_reject_distance": 26.0,
    "far_measurement_reject_scale": 1.15,
    "weak_measurement_blend_scale": 0.38,
    "max_bbox_size_jump": 2.6,


    # 128x128 lock stability tuning
    "stream_force_normal_moves": True,
    "lock_center_guard_radius": 30.0,
    "pseudo_id_prediction_dt": 0.008333333333333333,
    "tracker_velocity_ema_alpha": 0.32,

    # Misc UI state
    "current_profile": 1,
}

CONFIG_FILE = "aimbot_profile.json"
PROFILES_DIR = "profiles"


class Config:
    def __init__(self):
        self.reset_to_defaults()

    def reset_to_defaults(self):
        for k, v in DEFAULT_CONFIG.items():
            setattr(self, k, deepcopy(v))

    def _apply_dict(self, d: dict):
        for k, default in DEFAULT_CONFIG.items():
            if k in d:
                setattr(self, k, deepcopy(d[k]))
            else:
                setattr(self, k, deepcopy(default))

    def save(self, path=CONFIG_FILE):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.as_dict(), f, indent=2, ensure_ascii=False)

    def load(self, path=CONFIG_FILE):
        if not os.path.exists(path):
            return False
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        self._apply_dict(d)
        return True

    def save_profile(self, profile_num):
        os.makedirs(PROFILES_DIR, exist_ok=True)
        profile_path = os.path.join(PROFILES_DIR, f"profile_{profile_num}.json")
        with open(profile_path, "w", encoding="utf-8") as f:
            json.dump(self.as_dict(), f, indent=2, ensure_ascii=False)

    def load_profile(self, profile_num):
        profile_path = os.path.join(PROFILES_DIR, f"profile_{profile_num}.json")
        if not os.path.exists(profile_path):
            return False
        with open(profile_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        self._apply_dict(d)
        return True

    def delete_profile(self, profile_num):
        profile_path = os.path.join(PROFILES_DIR, f"profile_{profile_num}.json")
        if os.path.exists(profile_path):
            os.remove(profile_path)
            return True
        return False

    def as_dict(self):
        return {k: deepcopy(getattr(self, k)) for k in DEFAULT_CONFIG.keys()}


config = Config()
