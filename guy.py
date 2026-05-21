import os
import customtkinter as ctk
import tkinter as tk
from tkinter import messagebox

import main
from config import config, PROFILES_DIR
from detection import get_available_classes, load_model
from mouse import test_move

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

MODELS_DIR = "models"
BUTTON_OPTIONS = [(0, "Left"), (1, "Right"), (2, "Middle"), (3, "Mouse 4"), (4, "Mouse 5")]
CAPTURE_MODES = [("1pc", "1PC"), ("obs", "OBS UDP"), ("udp_myself", "UDP Myself")]
AIMBOT_MODES = [("normal", "Normal"), ("bezier", "Bezier")]
CLASS_PLACEHOLDER = "Select class"
MODEL_PLACEHOLDER = "Select model"


class EventuriGUI(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("GOVNO AI")
        self.geometry("920x860")
        self.minsize(820, 740)
        self._building = True
        self.mouse_btn_vars = {}
        self.field_vars = {}
        self.slider_specs = {}
        self.build_ui()
        self._building = False
        self.refresh_fields(load_model_from_config=False)

    def build_ui(self):
        ctk.CTkLabel(self, text="GOVNO AI", font=("Segoe UI Bold", 24), text_color="#2d8659").pack(pady=(15, 2))
        self.status_label = ctk.CTkLabel(self, text="MAKCU: disconnected", text_color="#ff1414", font=("Segoe UI", 12))
        self.status_label.pack(pady=(0, 6))
        self.aimbot_label = ctk.CTkLabel(self, text="Aimbot OFF", text_color="#ff1414", font=("Segoe UI", 14))
        self.aimbot_label.pack(pady=(0, 8))

        top = ctk.CTkFrame(self)
        top.pack(fill="x", padx=10, pady=4)
        ctk.CTkButton(top, text="Connect MAKCU", command=self.on_connect, fg_color="#1f6a3a", hover_color="#19532d").pack(side="left", padx=8, pady=7)
        ctk.CTkButton(top, text="Test Move", command=self.on_test_move, fg_color="#1f6a3a", hover_color="#19532d").pack(side="left", padx=8)
        ctk.CTkButton(top, text="Reload Models", command=self.refresh_model_dropdown, fg_color="#1f6a3a", hover_color="#19532d").pack(side="left", padx=8)

        self.tabview = ctk.CTkTabview(self)
        self.tabview.pack(fill="both", expand=True, padx=10, pady=10)
        self.tab_settings = self.tabview.add("Settings")
        self.tab_capture = self.tabview.add("Capture")
        self.tab_aim = self.tabview.add("Aim")
        self.tab_tracking = self.tabview.add("Tracking")
        self.tab_profiles = self.tabview.add("Profiles")

        self.build_settings_tab()
        self.build_capture_tab()
        self.build_aim_tab()
        self.build_tracking_tab()
        self.build_profiles_tab()

        bottom = ctk.CTkFrame(self)
        bottom.pack(fill="x", padx=10, pady=8)
        ctk.CTkButton(bottom, text="Start Aimbot", command=self.on_start_aimbot, fg_color="#1f6a3a", hover_color="#19532d").pack(side="left", padx=5)
        ctk.CTkButton(bottom, text="Stop Aimbot", command=self.on_stop_aimbot, fg_color="#333").pack(side="left", padx=5)

    def build_settings_tab(self):
        root = ctk.CTkScrollableFrame(self.tab_settings)
        root.pack(fill="both", expand=True)

        self._radio_group(root, "Bind Type", tk.StringVar(value=getattr(config, "bind_type", "toggle")), [("toggle", "Toggle"), ("hold", "Hold")], self._set_bind_type, attr_name="bind_type_var")
        self._radio_group(root, "Aimbot Mode", tk.StringVar(value=getattr(config, "mode", "bezier")), AIMBOT_MODES, self._set_mode, attr_name="mode_var")

        ctk.CTkLabel(root, text="Bind Buttons", font=("Segoe UI", 12, "bold"), text_color="#2d8659").pack(anchor="w", padx=10, pady=(15, 5))
        ctk.CTkLabel(root, text="Можно выбрать сразу несколько кнопок. Сработает любая из выбранных.", font=("Segoe UI", 9), text_color="gray").pack(anchor="w", padx=10, pady=(0, 5))
        row = ctk.CTkFrame(root)
        row.pack(anchor="w", padx=10, pady=5)
        selected = getattr(config, "mouse_buttons", [getattr(config, "mouse_button", 3)])
        for idx, label in BUTTON_OPTIONS:
            var = tk.BooleanVar(value=idx in selected)
            self.mouse_btn_vars[idx] = var
            ctk.CTkCheckBox(row, text=label, variable=var, command=self.update_mouse_btns, fg_color="#1f6a3a", hover_color="#19532d", border_color="#1f6a3a").pack(side="left", padx=5)

        ctk.CTkLabel(root, text="YOLO Model", font=("Segoe UI", 12, "bold"), text_color="#2d8659").pack(anchor="w", padx=10, pady=(15, 5))
        self.model_var = tk.StringVar(value=MODEL_PLACEHOLDER)
        self.model_dropdown = ctk.CTkOptionMenu(root, values=self.get_model_list(), variable=self.model_var, command=self.on_model_change, fg_color="#1f6a3a", button_color="#1f6a3a", button_hover_color="#19532d")
        self.model_dropdown.pack(fill="x", padx=10, pady=5)
        self.model_status_label = ctk.CTkLabel(root, text="Model: not loaded", text_color="gray")
        self.model_status_label.pack(anchor="w", padx=10, pady=(0, 8))

        ctk.CTkLabel(root, text="Head Class", font=("Segoe UI", 11), text_color="#2d8659").pack(anchor="w", padx=10, pady=(10, 3))
        self.head_var = tk.StringVar(value=CLASS_PLACEHOLDER)
        self.head_dropdown = ctk.CTkOptionMenu(root, values=[CLASS_PLACEHOLDER], variable=self.head_var, command=self.on_class_change, fg_color="#1f6a3a", button_color="#1f6a3a", button_hover_color="#19532d")
        self.head_dropdown.pack(fill="x", padx=10, pady=3)

        ctk.CTkLabel(root, text="Body Class", font=("Segoe UI", 11), text_color="#2d8659").pack(anchor="w", padx=10, pady=(10, 3))
        self.body_var = tk.StringVar(value=CLASS_PLACEHOLDER)
        self.body_dropdown = ctk.CTkOptionMenu(root, values=[CLASS_PLACEHOLDER], variable=self.body_var, command=self.on_class_change, fg_color="#1f6a3a", button_color="#1f6a3a", button_hover_color="#19532d")
        self.body_dropdown.pack(fill="x", padx=10, pady=3)

    def build_capture_tab(self):
        root = ctk.CTkScrollableFrame(self.tab_capture)
        root.pack(fill="both", expand=True)
        self._radio_group(root, "Capture Mode", tk.StringVar(value=getattr(config, "capture_mode", "udp_myself")), CAPTURE_MODES, self._set_capture_mode, attr_name="capture_mode_var")
        self._entry_field(root, "Capture Width", "capture_width", int)
        self._entry_field(root, "Capture Height", "capture_height", int)
        self._entry_field(root, "OBS Bind IP", "obs_bind_ip", str)
        self._entry_field(root, "OBS UDP Port", "obs_udp_port", int)
        self._entry_field(root, "UDP Myself Bind IP", "udp_bind_ip", str)
        self._entry_field(root, "UDP Myself Port", "udp_port", int)

    def build_aim_tab(self):
        root = ctk.CTkScrollableFrame(self.tab_aim)
        root.pack(fill="both", expand=True)
        self._slider(root, "Detection Confidence", "detection_confidence_threshold", 0.05, 0.95, 2)
        self._slider(root, "Max Detections", "max_detections", 1, 20, 0, is_int=True)
        self._slider(root, "Smoothing", "smoothing_factor", 0.01, 10.0, 2)
        self._slider(root, "X Speed", "normal_x_speed", 0.3, 100.0, 2)
        self._slider(root, "Y Speed", "normal_y_speed", 0.3, 100.0, 2)
        self._slider(root, "Lock Timeout", "lock_timeout", 0.10, 100.0, 2)
        self._slider(root, "Bezier Segments", "bezier_segments", 1, 12, 0, is_int=True)
        self._slider(root, "Bezier Ctrl X", "bezier_ctrl_x", 0, 60, 0, is_int=True)
        self._slider(root, "Bezier Ctrl Y", "bezier_ctrl_y", 0, 60, 0, is_int=True)

    def build_tracking_tab(self):
        root = ctk.CTkScrollableFrame(self.tab_tracking)
        root.pack(fill="both", expand=True)
        self._slider(root, "Switch Confirm Frames", "switch_confirm_frames", 1, 30, 0, is_int=True)
        self._slider(root, "Switch Margin", "switch_margin", 1.00, 2.00, 2)
        self._slider(root, "Switch Delta", "switch_delta", 0.5, 6.0, 2)
        self._slider(root, "Continuity Bonus", "continuity_bonus", 0.0, 20.0, 1)
        self._slider(root, "Continuity Radius", "continuity_radius", 2.0, 60.0, 1)
        self._slider(root, "Lock Match Radius", "lock_match_radius", 2.0, 40.0, 1)
        self._slider(root, "Hard Lock Radius", "hard_lock_radius", 4.0, 60.0, 1)
        self._slider(root, "Prediction Weight", "prediction_weight", 0.01, 0.20, 2)
        self._slider(root, "Hard Lock Bias", "hard_lock_bias", 0.0, 30.0, 1)
        self._slider(root, "Head Priority Bonus", "head_priority_bonus", 0.0, 30.0, 1)
        self._slider(root, "Aim Settle Radius", "aim_settle_radius", 0.5, 8.0, 1)
        self._slider(root, "Aim Release Radius", "aim_release_radius", 1.0, 12.0, 1)
        self._slider(root, "Aim Settle Stable Delta", "aim_settle_stable_delta", 0.1, 3.0, 2)
        self._slider(root, "Lock Center Guard Radius", "lock_center_guard_radius", 5.0, 50.0, 1)
        self._slider(root, "Pseudo ID Max Distance", "pseudo_id_max_distance", 2.0, 40.0, 1)
        self._slider(root, "Pseudo ID Min IoU", "pseudo_id_min_iou", 0.00, 0.50, 2)
        self._slider(root, "Velocity EMA Alpha", "tracker_velocity_ema_alpha", 0.05, 1.00, 2)
        self._slider(root, "Stream Command Timeout", "stream_command_timeout", 0.001, 0.030, 3)
        self._slider(root, "Stream Max Step/Tick", "stream_max_step_per_tick", 1, 4, 0, is_int=True)
        self._slider(root, "Controller Hz", "controller_hz", 125.0, 1000.0, 0, is_int=True)
        self._slider(root, "Runtime Drift Strength", "runtime_drift_strength", 0.0, 0.20, 2)
        self._slider(root, "Runtime Drift Period Min", "runtime_drift_period_min", 10.0, 120.0, 0)
        self._slider(root, "Runtime Drift Period Max", "runtime_drift_period_max", 10.0, 120.0, 0)

    def build_profiles_tab(self):
        root = ctk.CTkScrollableFrame(self.tab_profiles)
        root.pack(fill="both", expand=True)
        ctk.CTkLabel(root, text="Profile Management", font=("Segoe UI", 12, "bold"), text_color="#2d8659").pack(anchor="w", padx=10, pady=(10, 15))
        for profile_num in range(1, 11):
            frame = ctk.CTkFrame(root)
            frame.pack(fill="x", padx=10, pady=5)
            ctk.CTkLabel(frame, text=f"Profile {profile_num}:").pack(side="left", padx=5)
            ctk.CTkButton(frame, text="Save", width=70, fg_color="#1f6a3a", hover_color="#19532d", command=lambda pn=profile_num: self.on_save_profile(pn)).pack(side="left", padx=5)
            ctk.CTkButton(frame, text="Load", width=70, fg_color="#1f6a3a", hover_color="#19532d", command=lambda pn=profile_num: self.on_load_profile(pn)).pack(side="left", padx=5)
            ctk.CTkButton(frame, text="Delete", width=70, fg_color="#cc3333", hover_color="#aa2222", command=lambda pn=profile_num: self.on_delete_profile(pn)).pack(side="left", padx=5)

    def _radio_group(self, parent, title, variable, options, callback, attr_name):
        setattr(self, attr_name, variable)
        ctk.CTkLabel(parent, text=title, font=("Segoe UI", 12, "bold"), text_color="#2d8659").pack(anchor="w", padx=10, pady=(10, 5))
        row = ctk.CTkFrame(parent)
        row.pack(anchor="w", padx=10, pady=5)
        for value, label in options:
            ctk.CTkRadioButton(row, text=label, variable=variable, value=value, command=lambda v=value: callback(v), fg_color="#1f6a3a", border_color="#1f6a3a", hover_color="#19532d").pack(side="left", padx=8)

    def _slider(self, parent, title, attr, start, end, digits, is_int=False):
        frame = ctk.CTkFrame(parent)
        frame.pack(fill="x", padx=10, pady=10)
        ctk.CTkLabel(frame, text=title, font=("Segoe UI", 11, "bold"), text_color="#2d8659").pack(anchor="w")
        var = tk.DoubleVar(value=float(getattr(config, attr)))
        slider = ctk.CTkSlider(frame, from_=start, to=end, variable=var, progress_color="#1f6a3a", button_color="#1f6a3a", button_hover_color="#19532d")
        slider.pack(fill="x", pady=5)
        val_label = ctk.CTkLabel(frame, text="", text_color="#2d8659")
        val_label.pack(anchor="e")

        def update(*_):
            value = var.get()
            stored = int(round(value)) if is_int else float(value)
            setattr(config, attr, stored)
            val_label.configure(text=str(stored) if is_int else f"{stored:.{digits}f}")

        var.trace_add("write", update)
        update()
        self.field_vars[attr] = var
        self.slider_specs[attr] = (is_int, digits)

    def _entry_field(self, parent, title, attr, caster):
        frame = ctk.CTkFrame(parent)
        frame.pack(fill="x", padx=10, pady=5)
        ctk.CTkLabel(frame, text=title).pack(side="left")
        var = tk.StringVar(value=str(getattr(config, attr)))
        entry = ctk.CTkEntry(frame, textvariable=var, width=160)
        entry.pack(side="right", padx=5)

        def update(*_):
            raw = var.get().strip()
            if raw == "":
                return
            try:
                setattr(config, attr, caster(raw))
            except Exception:
                pass

        var.trace_add("write", update)
        self.field_vars[attr] = var
        return entry

    def _set_bind_type(self, value):
        self.bind_type_var.set(value)
        config.bind_type = value

    def _set_mode(self, value):
        self.mode_var.set(value)
        config.mode = value
        main.set_mode(value)

    def _set_capture_mode(self, value):
        self.capture_mode_var.set(value)
        config.capture_mode = value

    def update_mouse_btns(self):
        selected = [idx for idx, var in self.mouse_btn_vars.items() if bool(var.get())]
        if not selected:
            self.mouse_btn_vars[BUTTON_OPTIONS[0][0]].set(True)
            selected = [BUTTON_OPTIONS[0][0]]
        config.mouse_buttons = selected
        config.mouse_button = selected[0]

    def on_connect(self):
        if main.connect_mouse():
            self.refresh_status_labels()
        else:
            messagebox.showerror("MAKCU", "Не удалось подключиться к MAKCU")
            self.refresh_status_labels()

    def on_test_move(self):
        test_move()

    def on_start_aimbot(self):
        model_name = self.model_var.get()
        if model_name == MODEL_PLACEHOLDER or not model_name:
            messagebox.showwarning("Model", "Сначала выбери модель")
            return
        model_path = os.path.join(MODELS_DIR, model_name)
        config.current_model = model_name
        main.update_classes([self.head_var.get()] if self.head_var.get() != CLASS_PLACEHOLDER else [], [self.body_var.get()] if self.body_var.get() != CLASS_PLACEHOLDER else [])
        main.start_aimbot(model_path)
        self.aimbot_label.configure(text="Aimbot ON", text_color="#2d8659")
        self.refresh_status_labels()

    def on_stop_aimbot(self):
        main.stop_aimbot()
        self.aimbot_label.configure(text="Aimbot OFF", text_color="#ff1414")
        self.refresh_status_labels()

    def on_save_profile(self, profile_num):
        self.update_mouse_btns()
        config.head_classes = [] if self.head_var.get() == CLASS_PLACEHOLDER else [self.head_var.get()]
        config.body_classes = [] if self.body_var.get() == CLASS_PLACEHOLDER else [self.body_var.get()]
        config.current_model = "" if self.model_var.get() == MODEL_PLACEHOLDER else self.model_var.get()
        config.current_profile = profile_num
        config.save_profile(profile_num)
        messagebox.showinfo("Saved", f"Profile {profile_num} saved")

    def on_load_profile(self, profile_num):
        if not config.load_profile(profile_num):
            messagebox.showerror("Error", f"Profile {profile_num} not found")
            return
        self.refresh_fields(load_model_from_config=True)
        messagebox.showinfo("Loaded", f"Profile {profile_num} loaded")

    def on_delete_profile(self, profile_num):
        path = os.path.join(PROFILES_DIR, f"profile_{profile_num}.json")
        if not os.path.exists(path):
            messagebox.showwarning("Not found", f"Profile {profile_num} doesn't exist")
            return
        if messagebox.askyesno("Delete", f"Delete profile {profile_num}?"):
            os.remove(path)
            messagebox.showinfo("Deleted", f"Profile {profile_num} deleted")

    def get_model_list(self):
        if not os.path.exists(MODELS_DIR):
            return [MODEL_PLACEHOLDER]
        models = sorted([f for f in os.listdir(MODELS_DIR) if f.lower().endswith((".pt", ".onnx", ".engine"))])
        return [MODEL_PLACEHOLDER] + models if MODEL_PLACEHOLDER not in models else models

    def refresh_model_dropdown(self):
        models = self.get_model_list()
        self.model_dropdown.configure(values=models)
        if self.model_var.get() not in models:
            self.model_var.set(MODEL_PLACEHOLDER)

    def on_model_change(self, model_name):
        if model_name == MODEL_PLACEHOLDER or not model_name:
            config.current_model = ""
            self._refresh_class_dropdowns([])
            self.model_status_label.configure(text="Model: not loaded", text_color="gray")
            return
        model_path = os.path.join(MODELS_DIR, model_name)
        ok = load_model(model_path)
        if not ok:
            self.model_status_label.configure(text="Model: load failed", text_color="#ff1414")
            return
        config.current_model = model_name
        classes = get_available_classes()
        self._refresh_class_dropdowns(classes)
        self.model_status_label.configure(text=f"Model: loaded ({len(classes)} classes)", text_color="#2d8659")

    def _refresh_class_dropdowns(self, classes):
        values = [CLASS_PLACEHOLDER] + list(classes) if classes else [CLASS_PLACEHOLDER]
        self.head_dropdown.configure(values=values)
        self.body_dropdown.configure(values=values)
        wanted_head = config.head_classes[0] if getattr(config, "head_classes", []) else None
        wanted_body = config.body_classes[0] if getattr(config, "body_classes", []) else None
        head_value = wanted_head if wanted_head in classes else (classes[0] if classes else CLASS_PLACEHOLDER)
        body_value = wanted_body if wanted_body in classes else (classes[1] if len(classes) > 1 else (classes[0] if classes else CLASS_PLACEHOLDER))
        self.head_var.set(head_value)
        self.body_var.set(body_value)
        self.on_class_change()

    def on_class_change(self, *_):
        head = [] if self.head_var.get() == CLASS_PLACEHOLDER else [self.head_var.get()]
        body = [] if self.body_var.get() == CLASS_PLACEHOLDER else [self.body_var.get()]
        config.head_classes = head
        config.body_classes = body
        main.update_classes(head, body)

    def refresh_status_labels(self):
        connected = main.is_mouse_connected()
        self.status_label.configure(text=f"MAKCU: {'connected' if connected else 'disconnected'}", text_color="#2d8659" if connected else "#ff1414")

    def refresh_fields(self, load_model_from_config=False):
        self._building = True
        self.bind_type_var.set(getattr(config, "bind_type", "toggle"))
        self.mode_var.set(getattr(config, "mode", "bezier"))
        self.capture_mode_var.set(getattr(config, "capture_mode", "udp_myself"))

        selected = getattr(config, "mouse_buttons", [getattr(config, "mouse_button", 3)])
        if isinstance(selected, int):
            selected = [selected]
        for idx, _ in BUTTON_OPTIONS:
            self.mouse_btn_vars[idx].set(idx in selected)
        self.update_mouse_btns()

        for attr, var in self.field_vars.items():
            value = getattr(config, attr)
            if isinstance(var, tk.StringVar):
                var.set(str(value))
            else:
                var.set(float(value))

        self.refresh_model_dropdown()
        model_name = getattr(config, "current_model", "")
        if model_name and model_name in self.get_model_list():
            self.model_var.set(model_name)
            if load_model_from_config:
                self.on_model_change(model_name)
            else:
                self.model_status_label.configure(text="Model: selected", text_color="gray")
        else:
            self.model_var.set(MODEL_PLACEHOLDER)
            self._refresh_class_dropdowns([])
            self.model_status_label.configure(text="Model: not loaded", text_color="gray")

        self.refresh_status_labels()
        self._building = False


def run():
    app = EventuriGUI()
    app.mainloop()


if __name__ == "__main__":
    run()
