import io
import socket
import struct
from typing import Dict, List, Optional

import numpy as np
from PIL import Image, ImageGrab

from config import config

MAX_PACKET_PAYLOAD = 1400


class _BaseCapture:
    def read(self):
        raise NotImplementedError

    def region(self):
        w = int(getattr(config, "capture_width", 128))
        h = int(getattr(config, "capture_height", 128))
        return (0, 0, w, h)

    def close(self):
        return None


class _ScreenCapture(_BaseCapture):
    def read(self):
        width = int(getattr(config, "capture_width", 128))
        height = int(getattr(config, "capture_height", 128))
        screen = ImageGrab.grab(all_screens=False)
        sw, sh = screen.size
        left = max(0, (sw - width) // 2)
        top = max(0, (sh - height) // 2)
        right = min(sw, left + width)
        bottom = min(sh, top + height)
        crop = screen.crop((left, top, right, bottom)).convert("RGB")
        return np.array(crop, dtype=np.uint8)[:, :, ::-1].copy()


class _RawUdpCapture(_BaseCapture):
    def __init__(self):
        self.sock = None
        self.bound = None
        self.frame_buffer: Dict[int, List[Optional[bytes]]] = {}

    def _ensure_socket(self):
        bind_ip = str(getattr(config, "udp_bind_ip", "0.0.0.0"))
        port = int(getattr(config, "udp_port", 12345))
        timeout = float(getattr(config, "udp_timeout_sec", 1.0))
        target = (bind_ip, port)
        if self.sock is not None and self.bound == target:
            self.sock.settimeout(timeout)
            return
        self.close()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(target)
        self.sock.settimeout(timeout)
        self.bound = target
        self.frame_buffer = {}

    def read(self):
        self._ensure_socket()
        width = int(getattr(config, "capture_width", 128))
        height = int(getattr(config, "capture_height", 128))
        while True:
            try:
                data, _ = self.sock.recvfrom(MAX_PACKET_PAYLOAD + 6)
            except socket.timeout:
                return None
            except OSError:
                return None
            if len(data) < 6:
                continue
            try:
                frame_id, packet_id, total_packets = struct.unpack("!IBB", data[:6])
            except struct.error:
                continue
            if packet_id >= total_packets:
                continue
            payload = data[6:]
            if frame_id not in self.frame_buffer:
                self.frame_buffer[frame_id] = [None] * total_packets
            self.frame_buffer[frame_id][packet_id] = payload
            packets = self.frame_buffer[frame_id]
            if all(p is not None for p in packets):
                full_data = b"".join(packets)
                del self.frame_buffer[frame_id]
                try:
                    img = np.frombuffer(full_data, dtype=np.uint8).reshape((height, width, 4))
                    return img[:, :, :3].copy()
                except Exception:
                    return None

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
        self.sock = None
        self.bound = None
        self.frame_buffer = {}


class _ObsUdpCapture(_BaseCapture):
    def __init__(self):
        self.sock = None
        self.bound = None
        self.buffer = bytearray()

    def _ensure_socket(self):
        bind_ip = str(getattr(config, "obs_bind_ip", "0.0.0.0"))
        port = int(getattr(config, "obs_udp_port", 5000))
        timeout = float(getattr(config, "udp_timeout_sec", 1.0))
        target = (bind_ip, port)
        if self.sock is not None and self.bound == target:
            self.sock.settimeout(timeout)
            return
        self.close()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(target)
        self.sock.settimeout(timeout)
        self.bound = target
        self.buffer = bytearray()

    def read(self):
        self._ensure_socket()
        while True:
            try:
                packet, _ = self.sock.recvfrom(65535)
            except socket.timeout:
                return None
            except OSError:
                return None
            if not packet:
                continue
            self.buffer.extend(packet)
            start = self.buffer.find(b"\xff\xd8")
            end = self.buffer.find(b"\xff\xd9", start + 2 if start != -1 else 0)
            if start == -1 or end == -1:
                if len(self.buffer) > 2_000_000:
                    self.buffer = self.buffer[-256_000:]
                continue
            jpg = bytes(self.buffer[start:end + 2])
            del self.buffer[:end + 2]
            try:
                img = Image.open(io.BytesIO(jpg)).convert("RGB")
                return np.array(img, dtype=np.uint8)[:, :, ::-1].copy()
            except Exception:
                continue

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
        self.sock = None
        self.bound = None
        self.buffer = bytearray()


_current_backend = None
_current_mode = None


def _get_backend():
    global _current_backend, _current_mode
    mode = str(getattr(config, "capture_mode", "udp_myself")).lower()
    if _current_backend is not None and _current_mode == mode:
        return _current_backend
    if _current_backend is not None:
        try:
            _current_backend.close()
        except Exception:
            pass
    if mode == "1pc":
        _current_backend = _ScreenCapture()
    elif mode == "obs":
        _current_backend = _ObsUdpCapture()
    else:
        _current_backend = _RawUdpCapture()
    _current_mode = mode
    return _current_backend


def get_frame():
    return _get_backend().read()


def get_region():
    return _get_backend().region()


def close_capture():
    global _current_backend, _current_mode
    if _current_backend is not None:
        try:
            _current_backend.close()
        except Exception:
            pass
    _current_backend = None
    _current_mode = None
