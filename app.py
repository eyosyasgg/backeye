"""
app.py — BackEye Motion Monitor (Linux / Hyprland / V4L2 Edition)
==================================================================
A desktop application that connects to an IP camera stream or local V4L2
camera (built-in or external USB), displays an interactive 20×20 grid overlay
for zone-based motion monitoring, and sends native desktop notifications via
libnotify/SwayNC when motion is detected inside user-selected zones.

Architecture
------------
- Main thread   : CustomTkinter GUI + Canvas rendering (coalesced 1-slot frame
                  delivery, no blocking I/O).
- Grabber thread: Tight loop — drains OpenCV's internal FIFO buffer at camera
                  FPS, overwriting a single shared `_latest_frame` slot.
- Worker thread : Reads from `_latest_frame` at ~20 FPS, runs NumPy/OpenCV
                  mask compositing and rolling-EMA motion detection, and
                  pushes frames/alerts back to the GUI thread.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import fcntl
import glob
import json
import os
from pathlib import Path
import queue
import shutil
import site
import struct
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request


def _ensure_local_venv_site_packages() -> None:
    """Allow `python app.py` with system Python to resolve `.venv` packages."""
    venv_lib = Path(__file__).resolve().parent / ".venv" / "lib"
    if not venv_lib.is_dir():
        return
    ver_dir = venv_lib / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    candidates = [ver_dir, *sorted(venv_lib.glob("python*/site-packages"))]
    for site_dir in candidates:
        if site_dir.is_dir() and str(site_dir) not in sys.path:
            site.addsitedir(str(site_dir))
            return


_ensure_local_venv_site_packages()

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk

# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────
APP_NAME: str = "BackEye"
APP_SUBTITLE: str = "Linux / V4L2 Edition"

FRAME_W: int = 640                    # Processing / display width (pixels)
FRAME_H: int = 360                    # Processing / display height (pixels)
GRID_COLS: int = 20                   # Horizontal grid divisions
GRID_ROWS: int = 20                   # Vertical grid divisions
BLOCK_W: int = FRAME_W // GRID_COLS   # 32 px
BLOCK_H: int = FRAME_H // GRID_ROWS   # 18 px

PIXEL_NOISE_FLOOR: int = 15           # Per-pixel diff below this is sensor noise (0-255)
MIN_CHANGED_PIXELS: int = 20          # Default active-zone pixels to trigger alert
NOTIFICATION_COOLDOWN: float = 8.0    # Seconds between successive notifications
WORKER_SLEEP: float = 0.05            # ~20 FPS worker loop cap
BASELINE_ALPHA: float = 0.02          # Rolling baseline EMA weight (≈50-frame window)
FIRST_FRAME_TIMEOUT: float = 8.0      # Seconds to wait for first frame after open
MAX_GRAB_FAILURES: int = 8            # Consecutive read failures before stream error

DEFAULT_IP_URL: str = "http://192.168.1.100:8080/video"
SOURCE_OPTIONS: tuple[str, ...] = ("IP Camera", "Built-in", "USB")

GRID_LINE_COLOR: str = "#2a2a3a"
ACTIVE_CELL_COLOR: str = "#00e5ff"

# Linux V4L2 ioctl constants (x86_64/arm64 struct v4l2_capability = 104 bytes)
VIDIOC_QUERYCAP: int = 0x80685600
V4L2_CAP_VIDEO_CAPTURE: int = 0x00000001
V4L2_CAP_DEVICE_CAPS: int = 0x80000000

ALERT_SOUND_CANDIDATES: tuple[str, ...] = (
    "/usr/share/sounds/freedesktop/stereo/message-new-instant.oga",
    "/usr/share/sounds/freedesktop/stereo/bell.oga",
    "/usr/share/sounds/freedesktop/stereo/dialog-warning.oga",
)


# ──────────────────────────────────────────────────────────────
# XDG Paths & Persistent Configuration
# ──────────────────────────────────────────────────────────────
def _xdg_dir(env_var: str, fallback_rel: str) -> Path:
    base = os.environ.get(env_var, "").strip()
    root = Path(base) if base else (Path.home() / fallback_rel)
    return root / "backeye"


def get_config_path() -> Path:
    return _xdg_dir("XDG_CONFIG_HOME", ".config") / "config.json"


def get_snapshot_path() -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if runtime:
        return Path(runtime) / "backeye-motion.jpg"
    cache_dir = _xdg_dir("XDG_CACHE_HOME", ".cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "motion.jpg"


def load_app_config(path: Path | None = None) -> dict:
    cfg_path = path or get_config_path()
    defaults: dict = {
        "source_type": "IP Camera",
        "url": DEFAULT_IP_URL,
        "builtin_device": "",
        "usb_device": "",
        "threshold": float(MIN_CHANGED_PIXELS),
        "sound_enabled": False,
    }
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            defaults.update({k: raw[k] for k in defaults if k in raw})
    except (OSError, ValueError, TypeError):
        pass
    if defaults["source_type"] not in SOURCE_OPTIONS:
        defaults["source_type"] = "IP Camera"
    try:
        defaults["threshold"] = max(2.0, min(200.0, float(defaults["threshold"])))
    except (TypeError, ValueError):
        defaults["threshold"] = float(MIN_CHANGED_PIXELS)
    defaults["sound_enabled"] = bool(defaults["sound_enabled"])
    return defaults


def save_app_config(data: dict, path: Path | None = None) -> None:
    cfg_path = path or get_config_path()
    try:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cfg_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(cfg_path)
    except OSError:
        pass


# ──────────────────────────────────────────────────────────────
# V4L2 Camera Discovery (Linux)
# ──────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class CameraDevice:
    """Represents a real V4L2 video capture node (excluding metadata nodes)."""

    path: str
    index: int
    card: str
    bus_info: str
    is_builtin: bool
    is_ir: bool

    @property
    def short_name(self) -> str:
        name = self.card.strip() or f"Camera {self.index}"
        # Many ThinkPad/UVC cameras report "Integrated Camera: Integrated C"
        if ":" in name:
            left, right = [part.strip() for part in name.split(":", 1)]
            if right and right.lower().startswith(left.lower().split()[0]):
                name = right
        if self.is_ir and "ir" not in name.lower():
            name = f"{name} [IR]"
        elif name.lower() == "integrated i":
            name = "Integrated I [IR]"
        return name

    @property
    def display_label(self) -> str:
        return f"{self.short_name} ({self.path})"


def _video_index(dev_path: str) -> int:
    name = os.path.basename(dev_path)
    suffix = name.removeprefix("video")
    return int(suffix) if suffix.isdigit() else 9999


def _read_sysfs_removable(dev_name: str, sysfs_root: Path) -> str:
    dev_link = sysfs_root / dev_name / "device"
    if not dev_link.exists():
        return ""
    try:
        resolved = dev_link.resolve()
        for parent in (resolved, resolved.parent):
            rem = parent / "removable"
            if rem.is_file():
                return rem.read_text(encoding="utf-8").strip().lower()
    except OSError:
        pass
    return ""


def _query_v4l2_cap(dev_path: str) -> tuple[str, str, int] | None:
    """Return (card, bus_info, effective_caps) via VIDIOC_QUERYCAP, or None."""
    try:
        fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        buf = bytearray(104)
        fcntl.ioctl(fd, VIDIOC_QUERYCAP, buf)
        _driver, card_b, bus_b, _ver, caps, dev_caps, _res = struct.unpack(
            "<16s32s32sIII12s", buf,
        )
        eff_caps = dev_caps if (caps & V4L2_CAP_DEVICE_CAPS) else caps
        card = card_b.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
        bus = bus_b.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
        return card, bus, eff_caps
    except OSError:
        return None
    finally:
        os.close(fd)


def _classify_camera(card: str, removable: str) -> tuple[bool, bool]:
    card_l = card.lower()
    is_ir = (
        "integrated i" in card_l
        or card_l.endswith(" ir")
        or " ir " in card_l
        or "infrared" in card_l
    )
    is_builtin = (
        removable == "fixed"
        or any(tok in card_l for tok in ("integrated", "internal", "built-in", "facetime"))
    )
    return is_builtin, is_ir


def discover_v4l2_devices(
    dev_glob: str = "/dev/video*",
    sysfs_root: Path = Path("/sys/class/video4linux"),
) -> list[CameraDevice]:
    """
    Enumerate real V4L2 video capture devices on Linux, skipping metadata nodes.
    Ordered with RGB cameras first, IR cameras after, and lower /dev/videoN first.
    """
    if not sys.platform.startswith("linux"):
        return []

    devices: list[CameraDevice] = []
    for dev_path in sorted(glob.glob(dev_glob), key=_video_index):
        cap_info = _query_v4l2_cap(dev_path)
        if cap_info is None:
            continue
        card, bus_info, eff_caps = cap_info
        if not (eff_caps & V4L2_CAP_VIDEO_CAPTURE):
            continue

        dev_name = os.path.basename(dev_path)
        removable = _read_sysfs_removable(dev_name, sysfs_root)
        is_builtin, is_ir = _classify_camera(card, removable)
        devices.append(
            CameraDevice(
                path=dev_path,
                index=_video_index(dev_path),
                card=card,
                bus_info=bus_info,
                is_builtin=is_builtin,
                is_ir=is_ir,
            )
        )

    devices.sort(key=lambda d: (d.is_ir, d.index))
    return devices


# ──────────────────────────────────────────────────────────────
# Frame & Stream Helpers
# ──────────────────────────────────────────────────────────────
def _ensure_bgr(frame: np.ndarray) -> np.ndarray:
    """Normalize 2D grayscale or 4-channel frames to 3-channel uint8 BGR."""
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 1:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def _resize_letterbox(
    frame: np.ndarray, target_w: int, target_h: int,
) -> np.ndarray:
    """
    Resize *frame* to fit within *target_w* × *target_h* while preserving
    aspect ratio, then centre the result on a black canvas of that size.
    """
    frame = _ensure_bgr(frame)
    h, w = frame.shape[:2]
    if w == target_w and h == target_h:
        return frame
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x_off = (target_w - new_w) // 2
    y_off = (target_h - new_h) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas


def _open_capture(source: str | int) -> cv2.VideoCapture:
    """Open a local V4L2 device or IP stream with Linux-appropriate backends."""
    is_local_v4l2 = isinstance(source, int) or (
        isinstance(source, str) and source.startswith("/dev/video")
    )

    if is_local_v4l2:
        if sys.platform.startswith("linux") and hasattr(cv2, "CAP_V4L2"):
            cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        return cap

    if hasattr(cv2, "CAP_FFMPEG"):
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        if cap.isOpened():
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()

    cap = cv2.VideoCapture(source)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


# ──────────────────────────────────────────────────────────────
# IP Webcam (Android) Lens & Zoom HTTP Control
# ──────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class IpWebcamCapabilities:
    """Available lens and zoom controls reported by IP Webcam's status.json."""

    lens_key: str
    lens_options: tuple[tuple[str, str], ...]
    current_lens: str
    zoom_supported: bool
    zoom_min: float
    zoom_max: float
    zoom_step: float
    current_zoom: float
    zoom_is_float: bool


def _ip_webcam_base_url(stream_url: str) -> tuple[str, dict[str, str]] | None:
    """Extract HTTP(S) base URL and optional Basic Auth header from a stream URL."""
    parsed = urllib.parse.urlparse(stream_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None

    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    host_port = f"{host}:{parsed.port}" if parsed.port is not None else host
    headers: dict[str, str] = {}
    if parsed.username is not None:
        creds = f"{urllib.parse.unquote(parsed.username)}:{urllib.parse.unquote(parsed.password or '')}"
        token = base64.b64encode(creds.encode("utf-8")).decode("ascii")
        headers["Authorization"] = f"Basic {token}"
    return f"{parsed.scheme}://{host_port}", headers


def _http_get_bytes(url: str, headers: dict[str, str], timeout: float = 2.5) -> bytes:
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _parse_lens_options(
    avail: dict[str, Any],
    curvals: dict[str, Any],
) -> tuple[str, tuple[tuple[str, str], ...], str]:
    raw_cam = avail.get("camera")
    if isinstance(raw_cam, list) and raw_cam:
        options: list[tuple[str, str]] = []
        for item in raw_cam:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                val, lbl = str(item[0]), str(item[1])
            elif isinstance(item, dict):
                val = str(item.get("value", item.get("id", "")))
                lbl = str(item.get("label", item.get("name", val)))
            else:
                val = str(item)
                lbl = f"Camera {val}" if val.isdigit() else val
            if val:
                options.append((val, lbl))
        if options:
            current = str(curvals.get("camera", options[0][0]))
            return "camera", tuple(options), current

    raw_ffc = avail.get("ffc")
    if isinstance(raw_ffc, list) and raw_ffc:
        ffc_labels = {"off": "Back Camera (off)", "on": "Front Camera (on)"}
        options = [(str(v), ffc_labels.get(str(v), str(v))) for v in raw_ffc]
        current = str(curvals.get("ffc", options[0][0]))
        return "ffc", tuple(options), current

    return "", (), ""


def _parse_zoom_info(
    avail: dict[str, Any],
    curvals: dict[str, Any],
) -> tuple[bool, float, float, float, float, bool]:
    raw_avail = avail.get("zoom")
    raw_cur = curvals.get("zoom")
    numeric_vals: list[float] = []
    has_decimal = False

    if isinstance(raw_avail, list):
        for item in raw_avail:
            s = str(item).strip()
            try:
                numeric_vals.append(float(s))
                if "." in s and not s.endswith(".0"):
                    has_decimal = True
            except ValueError:
                continue

    try:
        cur_val = float(str(raw_cur)) if raw_cur is not None else None
        if raw_cur is not None and "." in str(raw_cur) and not str(raw_cur).endswith(".0"):
            has_decimal = True
    except ValueError:
        cur_val = None

    if numeric_vals:
        z_min = min(numeric_vals)
        z_max = max(numeric_vals)
        if z_max <= z_min:
            return False, 0.0, 0.0, 1.0, z_min, has_decimal
        step = 0.1 if has_decimal else 1.0
        current = cur_val if cur_val is not None else z_min
        current = max(z_min, min(z_max, current))
        return True, z_min, z_max, step, current, has_decimal

    if cur_val is not None:
        z_min = min(0.0, cur_val)
        z_max = max(100.0, cur_val)
        step = 0.1 if has_decimal else 1.0
        return True, z_min, z_max, step, cur_val, has_decimal

    return False, 0.0, 100.0, 1.0, 0.0, False


def fetch_ip_webcam_capabilities(
    stream_url: str,
    timeout: float = 2.5,
) -> IpWebcamCapabilities:
    """Query IP Webcam's /status.json?show_avail=1 for cameras and zoom range."""
    base_info = _ip_webcam_base_url(stream_url)
    if base_info is None:
        raise ValueError("URL must use http:// or https:// to query IP Webcam controls.")
    base_url, headers = base_info
    raw = _http_get_bytes(f"{base_url}/status.json?show_avail=1", headers, timeout=timeout)
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Unexpected response from IP Webcam status.json.")

    curvals = data.get("curvals") if isinstance(data.get("curvals"), dict) else {}
    avail = data.get("avail") if isinstance(data.get("avail"), dict) else {}
    lens_key, lens_options, current_lens = _parse_lens_options(avail, curvals)
    zoom_supported, z_min, z_max, z_step, cur_zoom, z_float = _parse_zoom_info(avail, curvals)
    return IpWebcamCapabilities(
        lens_key=lens_key,
        lens_options=lens_options,
        current_lens=current_lens,
        zoom_supported=zoom_supported,
        zoom_min=z_min,
        zoom_max=z_max,
        zoom_step=z_step,
        current_zoom=cur_zoom,
        zoom_is_float=z_float,
    )


def set_ip_webcam_setting(
    stream_url: str,
    key: str,
    value: str,
    timeout: float = 2.5,
) -> None:
    """Send a /settings/<key>?set=<value> command to IP Webcam."""
    base_info = _ip_webcam_base_url(stream_url)
    if base_info is None:
        raise ValueError("URL must use http:// or https://.")
    base_url, headers = base_info
    encoded = urllib.parse.quote(str(value), safe="")
    _http_get_bytes(f"{base_url}/settings/{key}?set={encoded}", headers, timeout=timeout)


# ──────────────────────────────────────────────────────────────
# Desktop Notification & Audio Alert (SwayNC / libnotify)
# ──────────────────────────────────────────────────────────────
def _run_detached_command(cmd: list[str]) -> None:
    def _runner() -> None:
        try:
            subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    threading.Thread(target=_runner, daemon=True).start()


def send_motion_notification(
    score: int,
    snapshot_bgr: np.ndarray | None = None,
) -> None:
    """Send a native Linux desktop notification (SwayNC-compatible)."""
    body = f"Movement detected in monitored zone ({score} px changed)."
    snapshot_file: Path | None = None

    if snapshot_bgr is not None:
        candidate = get_snapshot_path()
        try:
            ok, encoded = cv2.imencode(
                ".jpg", snapshot_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85],
            )
            if ok:
                tmp = candidate.with_suffix(".tmp.jpg")
                tmp.write_bytes(encoded.tobytes())
                tmp.replace(candidate)
                snapshot_file = candidate
        except OSError:
            snapshot_file = None

    notify_bin = shutil.which("notify-send")
    if notify_bin:
        cmd = [
            notify_bin,
            f"--app-name={APP_NAME}",
            "--urgency=normal",
            "--expire-time=5000",
            "--icon=camera-web",
            "--hint=string:x-canonical-private-synchronous:backeye-motion",
        ]
        if snapshot_file is not None:
            cmd.append(f"--hint=string:image-path:{snapshot_file}")
        cmd.extend(["Motion Detected", body])
        _run_detached_command(cmd)
        return

    # Optional non-Linux fallback
    try:
        from plyer import notification  # type: ignore[import-not-found]

        notification.notify(
            title="Motion Detected",
            message=body,
            app_name=APP_NAME,
            timeout=5,
        )
    except Exception:  # noqa: BLE001
        pass


def play_alert_sound() -> None:
    """Play a brief freedesktop notification chime via PipeWire/PulseAudio."""
    sound_file = next((p for p in ALERT_SOUND_CANDIDATES if os.path.isfile(p)), None)
    if sound_file is None:
        return
    for player in ("pw-play", "paplay"):
        exe = shutil.which(player)
        if exe:
            _run_detached_command([exe, sound_file])
            return


# ──────────────────────────────────────────────────────────────
# Interactive Grid Canvas
# ──────────────────────────────────────────────────────────────
class GridCanvas(tk.Canvas):
    """
    A tkinter Canvas fixed at FRAME_W × FRAME_H pixels.

    Supports left-click/drag to paint active zones and right-click/drag to erase.
    Maintains pre-cached (FRAME_H, FRAME_W, 3) masks rebuilt only on grid edits.
    """

    def __init__(self, parent: tk.Widget, **kwargs) -> None:
        super().__init__(
            parent,
            width=FRAME_W,
            height=FRAME_H,
            bg="#0d0d12",
            highlightthickness=1,
            highlightbackground="#1e1e2e",
            cursor="crosshair",
            **kwargs,
        )
        self.cell_state: np.ndarray = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.uint8)
        self._rendered_state: np.ndarray = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.uint8)

        self.cached_mask: np.ndarray = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        self.cached_mask_inv: np.ndarray = np.full(
            (FRAME_H, FRAME_W, 3), 255, dtype=np.uint8,
        )
        self.mask_lock: threading.Lock = threading.Lock()
        self.on_mask_change: Callable[[], None] | None = None

        self._photo: ImageTk.PhotoImage | None = None
        self._bg_item: int | None = None
        self._overlay_rects: list[list[int]] = []
        self._grid_lines: list[int] = []
        self._build_static_overlay()

        # Single-slot thread-safe frame mailbox (written by Worker, read by GUI)
        self._frame_lock = threading.Lock()
        self._pending_frame: np.ndarray | None = None

        # Mouse bindings: Left-drag paints active, Right-drag erases
        self.bind("<Button-1>", lambda e: self._on_mouse_press(e, 1))
        self.bind("<B1-Motion>", lambda e: self._on_mouse_drag(e, 1))
        self.bind("<Button-3>", lambda e: self._on_mouse_press(e, 0))
        self.bind("<B3-Motion>", lambda e: self._on_mouse_drag(e, 0))

        self._last_toggled: tuple[int, int, int] | None = None

    def _rebuild_mask(self) -> None:
        mask_2d: np.ndarray = (
            np.repeat(
                np.repeat(self.cell_state, BLOCK_H, axis=0),
                BLOCK_W,
                axis=1,
            ).astype(np.uint8)
            * 255
        )
        mask_3ch = np.stack([mask_2d, mask_2d, mask_2d], axis=-1)
        mask_inv_3ch = cv2.bitwise_not(mask_3ch)

        with self.mask_lock:
            self.cached_mask = mask_3ch
            self.cached_mask_inv = mask_inv_3ch

        if self.on_mask_change is not None:
            self.on_mask_change()

    def _build_static_overlay(self) -> None:
        for row in range(GRID_ROWS):
            row_items: list[int] = []
            for col in range(GRID_COLS):
                x0 = col * BLOCK_W
                y0 = row * BLOCK_H
                rect_id = self.create_rectangle(
                    x0,
                    y0,
                    x0 + BLOCK_W,
                    y0 + BLOCK_H,
                    fill="",
                    outline="",
                    stipple="gray25",
                )
                row_items.append(rect_id)
            self._overlay_rects.append(row_items)

        for row in range(GRID_ROWS + 1):
            y = row * BLOCK_H
            self._grid_lines.append(
                self.create_line(0, y, FRAME_W, y, fill=GRID_LINE_COLOR, width=1),
            )
        for col in range(GRID_COLS + 1):
            x = col * BLOCK_W
            self._grid_lines.append(
                self.create_line(x, 0, x, FRAME_H, fill=GRID_LINE_COLOR, width=1),
            )

    # ------------------------------------------------------------------
    # Thread-safe single-slot frame mailbox (no Tk calls from workers)
    # ------------------------------------------------------------------
    def enqueue_frame(self, bgr_frame: np.ndarray) -> None:
        """Store the newest BGR frame for the GUI poll loop (thread-safe, no Tk calls)."""
        with self._frame_lock:
            self._pending_frame = bgr_frame

    def flush_pending_frame(self) -> bool:
        """Render the latest pending BGR frame on the GUI thread, if one exists."""
        with self._frame_lock:
            frame = self._pending_frame
            self._pending_frame = None
        if frame is None:
            return False
        if self.winfo_exists():
            self.update_frame(frame)
            return True
        return False

    def update_frame(self, bgr_frame: np.ndarray) -> None:
        """Render a BGR NumPy frame onto the canvas (GUI thread only)."""
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        self._photo = ImageTk.PhotoImage(image=pil_img)
        if self._bg_item is None:
            self._bg_item = self.create_image(0, 0, anchor="nw", image=self._photo, tags="bg")
            self.tag_lower("bg")
        else:
            self.itemconfig(self._bg_item, image=self._photo)

    def clear_frame(self) -> None:
        """Clear displayed video frame when disconnected."""
        with self._frame_lock:
            self._pending_frame = None
        if self._bg_item is not None:
            self.delete(self._bg_item)
            self._bg_item = None
        self._photo = None

    def refresh_overlay(self) -> None:
        """Sync changed Canvas cell highlights and rebuild cached masks."""
        changed = self.cell_state != self._rendered_state
        rows, cols = np.where(changed)
        for row, col in zip(rows.tolist(), cols.tolist()):
            fill = ACTIVE_CELL_COLOR if self.cell_state[row, col] else ""
            self.itemconfig(self._overlay_rects[row][col], fill=fill)
            self._rendered_state[row, col] = self.cell_state[row, col]
        self._rebuild_mask()

    def clear_grid(self) -> None:
        self.cell_state[:] = 0
        self.refresh_overlay()

    def select_all(self) -> None:
        self.cell_state[:] = 1
        self.refresh_overlay()

    # ------------------------------------------------------------------
    # Mouse event handlers
    # ------------------------------------------------------------------
    def _canvas_to_cell(self, cx: int, cy: int) -> tuple[int, int] | None:
        if cx < 0 or cy < 0 or cx >= FRAME_W or cy >= FRAME_H:
            return None
        col = min(int(cx // BLOCK_W), GRID_COLS - 1)
        row = min(int(cy // BLOCK_H), GRID_ROWS - 1)
        return row, col

    def _paint_cell(self, cx: int, cy: int, value: int) -> None:
        cell = self._canvas_to_cell(cx, cy)
        if cell is None:
            return
        token = (cell[0], cell[1], value)
        if token == self._last_toggled:
            return
        self._last_toggled = token
        if self.cell_state[cell[0], cell[1]] != value:
            self.cell_state[cell[0], cell[1]] = value
            self.refresh_overlay()

    def _on_mouse_press(self, event: tk.Event, value: int) -> None:
        self._last_toggled = None
        self._paint_cell(event.x, event.y, value)

    def _on_mouse_drag(self, event: tk.Event, value: int) -> None:
        self._paint_cell(event.x, event.y, value)


# ──────────────────────────────────────────────────────────────
# Frame Grabber Sub-Thread (OpenCV buffer drain)
# ──────────────────────────────────────────────────────────────
class FrameGrabber(threading.Thread):
    """Drains OpenCV's internal FIFO buffer at full camera FPS."""

    def __init__(self, cap: cv2.VideoCapture, stop_event: threading.Event) -> None:
        super().__init__(daemon=True)
        self._cap = cap
        self._stop = stop_event
        self._latest_frame: np.ndarray | None = None
        self._frame_lock = threading.Lock()
        self.error: str | None = None

    def get_latest(self) -> np.ndarray | None:
        with self._frame_lock:
            return self._latest_frame

    def run(self) -> None:
        failures = 0
        while not self._stop.is_set():
            ret, frame = self._cap.read()
            if not ret or frame is None:
                failures += 1
                if failures >= MAX_GRAB_FAILURES:
                    self.error = "Stream lost.\nCheck the camera device or URL connection."
                    break
                time.sleep(0.02)
                continue
            failures = 0
            with self._frame_lock:
                self._latest_frame = frame


# ──────────────────────────────────────────────────────────────
# Background Worker Thread
# ──────────────────────────────────────────────────────────────
class CameraWorker(threading.Thread):
    """
    Processing daemon thread (~20 FPS).
    Wait-releases any prior worker before opening V4L2/network capture so
    rapid reconnects never hit Linux V4L2 EBUSY errors.
    """

    def __init__(
        self,
        source: str | int,
        canvas: GridCanvas,
        initial_threshold: float,
        generation: int,
        ui_queue: queue.SimpleQueue[tuple[str, int, Any]],
        previous_worker: "CameraWorker | None" = None,
    ) -> None:
        super().__init__(daemon=True)
        self.source = source
        self.canvas = canvas
        self._generation = generation
        self._ui_queue = ui_queue
        self._previous_worker = previous_worker

        self._stop_event = threading.Event()
        self._monitoring = threading.Event()
        self._threshold_lock = threading.Lock()
        self._threshold: float = float(initial_threshold)

        self._baseline_gray: np.ndarray | None = None
        self._baseline_reset = threading.Event()
        self._last_notification_time: float = 0.0
        self._last_score_ui_time: float = 0.0

    def set_threshold(self, value: float) -> None:
        with self._threshold_lock:
            self._threshold = float(value)

    def _get_threshold(self) -> float:
        with self._threshold_lock:
            return self._threshold

    def stop(self) -> None:
        self._stop_event.set()

    def start_monitoring(self) -> None:
        self._baseline_gray = None
        self._baseline_reset.clear()
        self._monitoring.set()

    def stop_monitoring(self) -> None:
        self._monitoring.clear()
        self._baseline_gray = None

    def _emit_event(self, kind: str, payload: Any = None) -> None:
        """Push an event for the GUI thread without touching any Tkinter APIs."""
        if not self._stop_event.is_set() or kind == "error":
            self._ui_queue.put((kind, self._generation, payload))

    def _compute_motion(
        self,
        frame_gray_1ch: np.ndarray,
        active_mask_2d: np.ndarray,
    ) -> int | None:
        if not active_mask_2d.any():
            self._baseline_gray = None
            return None

        if self._baseline_gray is None:
            self._baseline_gray = frame_gray_1ch.astype(np.float32)
            return None

        baseline_u8 = np.clip(self._baseline_gray, 0, 255).astype(np.uint8)
        diff = cv2.absdiff(frame_gray_1ch, baseline_u8)
        changed_count = int(np.count_nonzero(diff[active_mask_2d] > PIXEL_NOISE_FLOOR))

        cv2.accumulateWeighted(frame_gray_1ch, self._baseline_gray, BASELINE_ALPHA)
        return changed_count

    def run(self) -> None:
        # Ensure any previous worker releases V4L2 device before opening anew
        if self._previous_worker is not None:
            self._previous_worker.stop()
            if self._previous_worker.is_alive():
                self._previous_worker.join(timeout=3.0)
            self._previous_worker = None

        if self._stop_event.is_set():
            return

        cap = _open_capture(self.source)
        if not cap.isOpened():
            cap.release()
            self._emit_event(
                "error",
                f"Cannot open camera source:\n{self.source}\n\n"
                "Check the URL, device permissions, or camera selection.",
            )
            return

        grabber = FrameGrabber(cap, self._stop_event)
        grabber.start()
        connected_notified = False
        wait_start = time.monotonic()

        try:
            while not self._stop_event.is_set():
                if grabber.error is not None:
                    self._emit_event("error", grabber.error)
                    break

                raw_frame = grabber.get_latest()
                if raw_frame is None:
                    if not connected_notified and (time.monotonic() - wait_start) > FIRST_FRAME_TIMEOUT:
                        self._emit_event(
                            "error",
                            f"Timed out waiting for frames from:\n{self.source}",
                        )
                        break
                    time.sleep(0.01)
                    continue

                if not connected_notified:
                    connected_notified = True
                    self._emit_event("connected")

                frame_color = _resize_letterbox(raw_frame, FRAME_W, FRAME_H)

                with self.canvas.mask_lock:
                    mask = self.canvas.cached_mask
                    mask_inv = self.canvas.cached_mask_inv

                gray_1ch = cv2.cvtColor(frame_color, cv2.COLOR_BGR2GRAY)
                frame_gray = cv2.cvtColor(gray_1ch, cv2.COLOR_GRAY2BGR)

                color_zones = cv2.bitwise_and(frame_color, mask)
                gray_zones = cv2.bitwise_and(frame_gray, mask_inv)
                displayed_frame = cv2.add(color_zones, gray_zones)

                if self._monitoring.is_set():
                    if self._baseline_reset.is_set():
                        self._baseline_gray = None
                        self._baseline_reset.clear()

                    active_mask_2d = mask[:, :, 0] == 255
                    motion_score = self._compute_motion(gray_1ch, active_mask_2d)

                    now = time.monotonic()
                    if (now - self._last_score_ui_time) >= 0.2:
                        self._last_score_ui_time = now
                        self._emit_event("score", motion_score)

                    if motion_score is not None and motion_score >= self._get_threshold():
                        if (now - self._last_notification_time) > NOTIFICATION_COOLDOWN:
                            self._last_notification_time = now
                            self._emit_event("motion", (motion_score, displayed_frame.copy()))

                self.canvas.enqueue_frame(displayed_frame)
                time.sleep(WORKER_SLEEP)

        except Exception as exc:  # noqa: BLE001
            self._emit_event("error", f"Unexpected error:\n{exc}")
        finally:
            self._stop_event.set()
            grabber.join(timeout=2.0)
            cap.release()


# ──────────────────────────────────────────────────────────────
# Main Application Window
# ──────────────────────────────────────────────────────────────
class MotionMonitorApp(ctk.CTk):
    """Root application window (Hyprland/XWayland friendly)."""

    def __init__(self) -> None:
        super().__init__(className=APP_NAME)
        self.title(f"{APP_NAME} — Motion Monitor")
        self.resizable(True, True)
        self.minsize(884, 468)
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self._config: dict = load_app_config()
        self._worker: CameraWorker | None = None
        self._monitoring_active: bool = False
        self._connect_generation: int = 0
        self._status_flash_after_id: str | None = None
        self._ui_queue: queue.SimpleQueue[tuple[str, int, Any]] = queue.SimpleQueue()
        self._ui_poll_after_id: str | None = None
        self._is_closing: bool = False

        self._v4l2_devices: list[CameraDevice] = []
        self._device_label_to_path: dict[str, str] = {}

        self._ip_caps: IpWebcamCapabilities | None = None
        self._lens_label_to_option: dict[str, tuple[str, str]] = {}
        self._ip_probe_generation: int = 0
        self._zoom_after_id: str | None = None
        self._updating_ip_ui: bool = False

        self._build_ui()
        self._refresh_device_lists(initial=True)
        self._on_source_change(self._source_var.get())
        self._schedule_ui_poll()

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        sidebar = ctk.CTkFrame(self, width=224, corner_radius=0, fg_color="#0f0f1a")
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        # Only row 19 acts as flexible bottom spacer so controls stay tightly packed
        sidebar.grid_rowconfigure(19, weight=1)

        ctk.CTkLabel(
            sidebar,
            text=f"🎥 {APP_NAME}",
            height=22,
            font=ctk.CTkFont(family="Courier New", size=16, weight="bold"),
            text_color="#00e5ff",
        ).grid(row=0, column=0, padx=16, pady=(6, 0), sticky="w")

        ctk.CTkLabel(
            sidebar,
            text=APP_SUBTITLE,
            height=14,
            font=ctk.CTkFont(size=10),
            text_color="#667799",
        ).grid(row=1, column=0, padx=16, pady=(0, 4), sticky="w")

        self._section_label(sidebar, "STREAM SOURCE", row=2)

        self._source_var = tk.StringVar(value=self._config["source_type"])
        self._source_selector = ctk.CTkSegmentedButton(
            sidebar,
            values=list(SOURCE_OPTIONS),
            variable=self._source_var,
            command=self._on_source_change,
            width=192,
            height=24,
            font=ctk.CTkFont(size=11),
        )
        self._source_selector.grid(row=3, column=0, padx=16, pady=(2, 4), sticky="w")

        # IP Camera URL widgets
        self._url_label = ctk.CTkLabel(sidebar, text="Camera URL", height=16, font=ctk.CTkFont(size=11))
        self._url_label.grid(row=4, column=0, padx=16, pady=(0, 2), sticky="w")
        self._url_var = tk.StringVar(value=self._config["url"])
        self._url_entry = ctk.CTkEntry(
            sidebar,
            textvariable=self._url_var,
            width=192,
            height=26,
            placeholder_text="http://x.x.x.x:8080/video",
            font=ctk.CTkFont(size=11),
        )
        self._url_entry.grid(row=5, column=0, padx=16, pady=(0, 4), sticky="w")

        # IP Webcam Lens & Zoom controls (visible only when IP Camera is selected)
        self._ip_controls_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        self._ip_controls_frame.grid(row=6, column=0, padx=16, pady=(0, 4), sticky="w")

        lens_row = ctk.CTkFrame(self._ip_controls_frame, fg_color="transparent")
        lens_row.pack(fill="x", pady=(0, 3))
        self._lens_var = tk.StringVar(value="Lens: click ↻")
        self._lens_menu = ctk.CTkOptionMenu(
            lens_row,
            variable=self._lens_var,
            values=["Lens: click ↻"],
            command=self._on_lens_selected,
            width=158,
            height=26,
            dynamic_resizing=False,
            state="disabled",
            font=ctk.CTkFont(size=11),
        )
        self._lens_menu.pack(side="left")
        self._probe_btn = ctk.CTkButton(
            lens_row,
            text="↻",
            width=30,
            height=26,
            command=lambda: self._probe_ip_webcam(show_errors=True),
            fg_color="#1d2436",
            hover_color="#2a3550",
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self._probe_btn.pack(side="left", padx=(4, 0))

        self._zoom_var = tk.DoubleVar(value=0.0)
        self._zoom_label = ctk.CTkLabel(
            self._ip_controls_frame,
            text="Zoom: —",
            height=14,
            font=ctk.CTkFont(size=10),
            text_color="#7788aa",
        )
        self._zoom_label.pack(anchor="w")
        self._zoom_slider = ctk.CTkSlider(
            self._ip_controls_frame,
            from_=0,
            to=100,
            variable=self._zoom_var,
            command=self._on_zoom_slider_change,
            width=192,
            height=14,
            state="disabled",
            button_color="#00e5ff",
            button_hover_color="#00b8cc",
        )
        self._zoom_slider.pack(anchor="w", pady=(1, 0))

        # Local V4L2 camera selector widgets (Built-in / USB)
        self._device_label = ctk.CTkLabel(sidebar, text="V4L2 Device", height=16, font=ctk.CTkFont(size=11))
        self._device_label.grid(row=4, column=0, padx=16, pady=(0, 2), sticky="w")

        self._device_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        self._device_row.grid(row=5, column=0, padx=16, pady=(0, 4), sticky="w")
        self._device_var = tk.StringVar(value="Scanning…")
        self._device_menu = ctk.CTkOptionMenu(
            self._device_row,
            variable=self._device_var,
            values=["Scanning…"],
            width=158,
            height=26,
            dynamic_resizing=False,
            font=ctk.CTkFont(size=11),
        )
        self._device_menu.pack(side="left")
        self._refresh_btn = ctk.CTkButton(
            self._device_row,
            text="↻",
            width=30,
            height=26,
            command=lambda: self._refresh_device_lists(initial=False),
            fg_color="#1d2436",
            hover_color="#2a3550",
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self._refresh_btn.pack(side="left", padx=(4, 0))

        self._connect_btn = ctk.CTkButton(
            sidebar,
            text="Connect Camera",
            command=self._on_connect,
            width=192,
            height=28,
            fg_color="#1a3a5c",
            hover_color="#1e5080",
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self._connect_btn.grid(row=7, column=0, padx=16, pady=(0, 4), sticky="w")

        self._section_label(sidebar, "MONITORING", row=8)

        self._monitor_btn = ctk.CTkButton(
            sidebar,
            text="▶  Start Monitoring",
            command=self._on_toggle_monitoring,
            width=192,
            height=28,
            state="disabled",
            fg_color="#1a4a2a",
            hover_color="#1e6030",
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self._monitor_btn.grid(row=9, column=0, padx=16, pady=(0, 3), sticky="w")

        zone_btns = ctk.CTkFrame(sidebar, fg_color="transparent")
        zone_btns.grid(row=10, column=0, padx=16, pady=(0, 4), sticky="w")

        self._select_all_btn = ctk.CTkButton(
            zone_btns,
            text="All Zones",
            command=self._on_select_all,
            width=92,
            height=26,
            fg_color="#1b2b3a",
            hover_color="#253c52",
            font=ctk.CTkFont(size=11),
        )
        self._select_all_btn.pack(side="left")

        self._clear_btn = ctk.CTkButton(
            zone_btns,
            text="✕ Clear",
            command=self._on_clear_grid,
            width=92,
            height=26,
            fg_color="#3a1a1a",
            hover_color="#5a2020",
            font=ctk.CTkFont(size=11),
        )
        self._clear_btn.pack(side="left", padx=(8, 0))

        self._section_label(sidebar, "SENSITIVITY", row=11)

        self._threshold_var = tk.DoubleVar(value=self._config["threshold"])
        self._threshold_label = ctk.CTkLabel(
            sidebar,
            text=f"Threshold: {int(round(self._config['threshold']))} px",
            height=16,
            font=ctk.CTkFont(size=11),
            text_color="#00e5ff",
        )
        self._threshold_label.grid(row=12, column=0, padx=16, pady=(0, 0), sticky="w")

        self._threshold_slider = ctk.CTkSlider(
            sidebar,
            from_=2,
            to=200,
            variable=self._threshold_var,
            width=192,
            height=14,
            button_color="#00e5ff",
            button_hover_color="#00b8cc",
        )
        self._threshold_slider.grid(row=13, column=0, padx=16, pady=(2, 2), sticky="w")
        self._threshold_var.trace_add("write", self._on_threshold_change)

        self._live_score_label = ctk.CTkLabel(
            sidebar,
            text="Live delta: —",
            height=14,
            font=ctk.CTkFont(size=10),
            text_color="#7788aa",
        )
        self._live_score_label.grid(row=14, column=0, padx=16, pady=(0, 4), sticky="w")

        self._sound_var = tk.BooleanVar(value=self._config["sound_enabled"])
        self._sound_switch = ctk.CTkSwitch(
            sidebar,
            text="Alert sound",
            variable=self._sound_var,
            command=self._persist_config,
            height=20,
            font=ctk.CTkFont(size=11),
            progress_color="#00e5ff",
        )
        self._sound_switch.grid(row=15, column=0, padx=16, pady=(0, 2), sticky="w")

        ctk.CTkLabel(
            sidebar,
            text="Left-drag: paint zones\nRight-drag: erase zones",
            height=24,
            font=ctk.CTkFont(size=10),
            text_color="#5a607a",
            justify="left",
        ).grid(row=16, column=0, padx=16, pady=(2, 0), sticky="w")

        self._status_var = tk.StringVar(value="◉  Disconnected")
        self._status_label = ctk.CTkLabel(
            sidebar,
            textvariable=self._status_var,
            height=18,
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#ff4444",
        )
        self._status_label.grid(row=20, column=0, padx=16, pady=(2, 4), sticky="sw")

        # Center video canvas frame (centers 640x360 cleanly even when tiled)
        center = ctk.CTkFrame(self, fg_color="#07070f", corner_radius=0)
        center.grid(row=0, column=1, sticky="nsew")

        self.grid_canvas = GridCanvas(center)
        self.grid_canvas.pack(expand=True, padx=12, pady=12)

    def _section_label(self, parent: ctk.CTkFrame, text: str, row: int) -> None:
        ctk.CTkLabel(
            parent,
            text=text,
            height=14,
            font=ctk.CTkFont(size=9, weight="bold"),
            text_color="#445577",
        ).grid(row=row, column=0, padx=16, pady=(4, 0), sticky="w")

    # ------------------------------------------------------------------
    # Camera enumeration & source selection
    # ------------------------------------------------------------------
    def _devices_for_mode(self, mode: str) -> list[CameraDevice]:
        if mode == "Built-in":
            builtin = [d for d in self._v4l2_devices if d.is_builtin]
            return builtin if builtin else list(self._v4l2_devices)
        if mode == "USB":
            external = [d for d in self._v4l2_devices if not d.is_builtin]
            return external
        return []

    def _refresh_device_lists(self, initial: bool = False) -> None:
        self._v4l2_devices = discover_v4l2_devices()
        if not initial:
            self._populate_device_menu(self._source_var.get())

    def _populate_device_menu(self, mode: str) -> None:
        devices = self._devices_for_mode(mode)
        self._device_label_to_path.clear()
        if not devices:
            placeholder = (
                "No USB camera found" if mode == "USB" else "No local camera found"
            )
            self._device_menu.configure(values=[placeholder], state="disabled")
            self._device_var.set(placeholder)
            return

        labels = []
        for dev in devices:
            label = dev.display_label
            self._device_label_to_path[label] = dev.path
            labels.append(label)

        saved_path = (
            self._config.get("builtin_device", "")
            if mode == "Built-in"
            else self._config.get("usb_device", "")
        )
        selected_label = next(
            (lbl for lbl, path in self._device_label_to_path.items() if path == saved_path),
            labels[0],
        )
        self._device_menu.configure(values=labels, state="normal")
        self._device_var.set(selected_label)

    def _on_source_change(self, selected: str) -> None:
        if selected == "IP Camera":
            self._device_label.grid_remove()
            self._device_row.grid_remove()
            self._url_label.grid()
            self._url_entry.grid()
            self._ip_controls_frame.grid()
        else:
            self._url_label.grid_remove()
            self._url_entry.grid_remove()
            self._ip_controls_frame.grid_remove()
            self._device_label.grid()
            self._device_row.grid()
            self._populate_device_menu(selected)

    # ------------------------------------------------------------------
    # IP Webcam lens & zoom controls
    # ------------------------------------------------------------------
    def _reset_ip_controls(self, message: str = "Lens: click ↻") -> None:
        self._ip_caps = None
        self._lens_label_to_option.clear()
        self._lens_menu.configure(values=[message], state="disabled")
        self._lens_var.set(message)
        self._zoom_label.configure(text="Zoom: —")
        self._updating_ip_ui = True
        try:
            self._zoom_slider.configure(state="disabled", from_=0, to=100)
            self._zoom_var.set(0.0)
        finally:
            self._updating_ip_ui = False

    def _format_zoom_text(self, value: float, caps: IpWebcamCapabilities | None) -> str:
        if caps is not None and caps.zoom_is_float:
            return f"Zoom: {value:.1f}x"
        return f"Zoom: {int(round(value))}"

    def _probe_ip_webcam(self, show_errors: bool = False) -> None:
        url = self._url_var.get().strip()
        if _ip_webcam_base_url(url) is None:
            self._reset_ip_controls("HTTP URL required")
            if show_errors:
                messagebox.showwarning(
                    "IP Webcam Controls",
                    "Enter an http:// or https:// IP Webcam URL to probe lenses and zoom.",
                )
            return

        self._ip_probe_generation += 1
        gen = self._ip_probe_generation
        self._probe_btn.configure(state="disabled")

        def _worker() -> None:
            try:
                caps = fetch_ip_webcam_capabilities(url)
                self._ui_queue.put(("ip_caps", gen, caps))
            except Exception as exc:  # noqa: BLE001
                self._ui_queue.put(("ip_caps_err", gen, (show_errors, str(exc))))

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_ip_capabilities(self, caps: IpWebcamCapabilities, generation: int) -> None:
        if generation != self._ip_probe_generation:
            return
        self._probe_btn.configure(state="normal")
        self._ip_caps = caps
        self._lens_label_to_option.clear()

        if caps.lens_options:
            labels: list[str] = []
            selected_label: str | None = None
            for val, lbl in caps.lens_options:
                unique_lbl = lbl if lbl not in self._lens_label_to_option else f"{lbl} ({val})"
                self._lens_label_to_option[unique_lbl] = (caps.lens_key, val)
                labels.append(unique_lbl)
                if val == caps.current_lens:
                    selected_label = unique_lbl
            self._lens_menu.configure(values=labels, state="normal")
            self._lens_var.set(selected_label or labels[0])
        else:
            self._lens_menu.configure(values=["No lenses reported"], state="disabled")
            self._lens_var.set("No lenses reported")

        self._updating_ip_ui = True
        try:
            if caps.zoom_supported:
                steps = max(1, int(round((caps.zoom_max - caps.zoom_min) / caps.zoom_step)))
                self._zoom_slider.configure(
                    from_=caps.zoom_min,
                    to=caps.zoom_max,
                    number_of_steps=steps,
                    state="normal",
                )
                self._zoom_var.set(caps.current_zoom)
                self._zoom_label.configure(text=self._format_zoom_text(caps.current_zoom, caps))
            else:
                self._zoom_slider.configure(state="disabled", from_=0, to=100)
                self._zoom_var.set(0.0)
                self._zoom_label.configure(text="Zoom: unavailable")
        finally:
            self._updating_ip_ui = False

    def _on_ip_probe_error(self, payload: tuple[bool, str], generation: int) -> None:
        if generation != self._ip_probe_generation:
            return
        self._probe_btn.configure(state="normal")
        show_errors, message = payload
        self._reset_ip_controls("IP Webcam unreachable")
        if show_errors:
            messagebox.showwarning(
                "IP Webcam Probe Failed",
                f"Could not query IP Webcam controls:\n{message}",
            )

    def _on_lens_selected(self, label: str) -> None:
        option = self._lens_label_to_option.get(label)
        if option is None:
            return
        key, value = option
        url = self._url_var.get().strip()
        if _ip_webcam_base_url(url) is None:
            return

        gen = self._ip_probe_generation

        def _worker() -> None:
            try:
                set_ip_webcam_setting(url, key, value)
                time.sleep(0.35)
                caps = fetch_ip_webcam_capabilities(url)
                self._ui_queue.put(("ip_caps", gen, caps))
            except Exception as exc:  # noqa: BLE001
                self._ui_queue.put(("ip_ctrl_err", gen, str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_zoom_slider_change(self, value: float) -> None:
        if self._updating_ip_ui or self._ip_caps is None or not self._ip_caps.zoom_supported:
            return
        self._zoom_label.configure(text=self._format_zoom_text(float(value), self._ip_caps))
        if self._zoom_after_id is not None:
            try:
                self.after_cancel(self._zoom_after_id)
            except tk.TclError:
                pass
        self._zoom_after_id = self.after(120, self._apply_zoom_debounced)

    def _apply_zoom_debounced(self) -> None:
        self._zoom_after_id = None
        if self._is_closing or self._ip_caps is None or not self._ip_caps.zoom_supported:
            return
        url = self._url_var.get().strip()
        if _ip_webcam_base_url(url) is None:
            return
        val = float(self._zoom_var.get())
        formatted = f"{val:.1f}" if self._ip_caps.zoom_is_float else str(int(round(val)))
        gen = self._ip_probe_generation

        def _worker() -> None:
            try:
                set_ip_webcam_setting(url, "zoom", formatted)
            except Exception as exc:  # noqa: BLE001
                self._ui_queue.put(("ip_ctrl_err", gen, str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------
    def _resolve_source(self) -> str | int | None:
        source_type = self._source_var.get()
        if source_type == "IP Camera":
            url = self._url_var.get().strip()
            if not url:
                messagebox.showerror(
                    "Invalid URL",
                    "Please enter a valid IP camera stream URL.",
                )
                return None
            return url

        label = self._device_var.get()
        dev_path = self._device_label_to_path.get(label)
        if dev_path is None:
            self._refresh_device_lists(initial=False)
            label = self._device_var.get()
            dev_path = self._device_label_to_path.get(label)
        if dev_path is None:
            messagebox.showwarning(
                "No Camera Available",
                f"No {source_type} V4L2 capture device was found.\n"
                "Plug in a camera and click ↻ to rescan.",
            )
            return None
        return dev_path

    def _on_connect(self) -> None:
        source = self._resolve_source()
        if source is None:
            return

        self._persist_config()
        self._connect_generation += 1
        gen = self._connect_generation

        prev_worker = self._detach_worker()
        self._set_status("◉  Connecting…", "#ffaa00")
        self._connect_btn.configure(state="disabled")
        self._live_score_label.configure(text="Live delta: —")

        worker = CameraWorker(
            source=source,
            canvas=self.grid_canvas,
            initial_threshold=self._threshold_var.get(),
            generation=gen,
            ui_queue=self._ui_queue,
            previous_worker=prev_worker,
        )
        self._worker = worker
        self.grid_canvas.on_mask_change = worker._baseline_reset.set
        worker.start()

        if self._source_var.get() == "IP Camera":
            self._probe_ip_webcam(show_errors=False)

    def _detach_worker(self) -> CameraWorker | None:
        """Stop monitoring UI state and return active worker for background join."""
        self._cancel_status_flash()
        prev = self._worker
        if prev is not None:
            if self._monitoring_active:
                prev.stop_monitoring()
            prev.stop()
            self._worker = None
        self.grid_canvas.on_mask_change = None
        self._monitoring_active = False
        self._monitor_btn.configure(
            text="▶  Start Monitoring",
            fg_color="#1a4a2a",
            hover_color="#1e6030",
            state="disabled",
        )
        self._live_score_label.configure(text="Live delta: —")
        return prev

    def _disconnect_sync(self) -> None:
        """Stop and wait for worker teardown (used on window close)."""
        self._connect_generation += 1
        prev = self._detach_worker()
        if prev is not None and prev.is_alive():
            prev.join(timeout=3.0)

    def _on_toggle_monitoring(self) -> None:
        if self._worker is None:
            return

        if not self._monitoring_active:
            if not self.grid_canvas.cell_state.any():
                messagebox.showwarning(
                    "No Zones Selected",
                    "Paint at least one monitoring zone on the video feed first.",
                )
                return
            self._monitoring_active = True
            self._worker.start_monitoring()
            self._monitor_btn.configure(
                text="⏹  Stop Monitoring",
                fg_color="#4a1a1a",
                hover_color="#701a1a",
            )
            self._set_status("◉  Monitoring Active", "#00e5ff")
        else:
            self._monitoring_active = False
            self._cancel_status_flash()
            self._worker.stop_monitoring()
            self._monitor_btn.configure(
                text="▶  Start Monitoring",
                fg_color="#1a4a2a",
                hover_color="#1e6030",
            )
            self._live_score_label.configure(text="Live delta: —")
            self._set_status("◉  Connected", "#00e566")

    def _on_clear_grid(self) -> None:
        self.grid_canvas.clear_grid()

    def _on_select_all(self) -> None:
        self.grid_canvas.select_all()

    def _on_threshold_change(self, *_) -> None:
        val = int(round(self._threshold_var.get()))
        self._threshold_label.configure(text=f"Threshold: {val} px")
        if self._worker is not None:
            self._worker.set_threshold(val)

    # ------------------------------------------------------------------
    # GUI-thread event pump (worker -> GUI thread safely)
    # ------------------------------------------------------------------
    def _schedule_ui_poll(self) -> None:
        if self._is_closing:
            return
        self._ui_poll_after_id = self.after(16, self._poll_worker_events)

    def _poll_worker_events(self) -> None:
        self._ui_poll_after_id = None
        if self._is_closing:
            return

        self.grid_canvas.flush_pending_frame()

        while True:
            try:
                kind, gen, payload = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "connected":
                self._on_worker_connected(gen)
            elif kind == "score":
                self._on_motion_score(payload, gen)
            elif kind == "motion":
                score, frame_bgr = payload
                self._on_motion_detected(score, frame_bgr, gen)
            elif kind == "error":
                self._on_stream_error(payload, gen)
            elif kind == "ip_caps":
                self._apply_ip_capabilities(payload, gen)
            elif kind == "ip_caps_err":
                self._on_ip_probe_error(payload, gen)
            elif kind == "ip_ctrl_err":
                if gen == self._ip_probe_generation:
                    self._set_status("⚠  IP control error", "#ffaa00")

        self._schedule_ui_poll()

    # ------------------------------------------------------------------
    # Callbacks from worker queue (always executed on GUI thread)
    # ------------------------------------------------------------------
    def _on_worker_connected(self, generation: int) -> None:
        if generation != self._connect_generation:
            return
        self._set_status("◉  Connected", "#00e566")
        self._connect_btn.configure(state="normal", text="Reconnect")
        self._monitor_btn.configure(state="normal")

    def _on_stream_error(self, message: str, generation: int) -> None:
        if generation != self._connect_generation:
            return
        self._detach_worker()
        self.grid_canvas.clear_frame()
        self._set_status("◉  Disconnected", "#ff4444")
        self._connect_btn.configure(state="normal", text="Connect Camera")
        messagebox.showerror("Stream Error", message)

    def _on_motion_score(self, score: int | None, generation: int) -> None:
        if generation != self._connect_generation or not self._monitoring_active:
            return
        if score is None:
            self._live_score_label.configure(text="Live delta: calibrating…")
        else:
            self._live_score_label.configure(text=f"Live delta: {score} px")

    def _on_motion_detected(
        self, score: int, frame_bgr: np.ndarray, generation: int,
    ) -> None:
        if generation != self._connect_generation or not self._monitoring_active:
            return

        send_motion_notification(score, snapshot_bgr=frame_bgr)
        if self._sound_var.get():
            play_alert_sound()

        self._cancel_status_flash()
        self._set_status(f"⚠  MOTION ({score} px)", "#ff2200")
        self._status_flash_after_id = self.after(2000, self._restore_monitoring_status)

    def _restore_monitoring_status(self) -> None:
        self._status_flash_after_id = None
        if self._monitoring_active:
            self._set_status("◉  Monitoring Active", "#00e5ff")

    def _cancel_status_flash(self) -> None:
        if self._status_flash_after_id is not None:
            try:
                self.after_cancel(self._status_flash_after_id)
            except tk.TclError:
                pass
            self._status_flash_after_id = None

    def _set_status(self, text: str, color: str) -> None:
        self._status_var.set(text)
        self._status_label.configure(text_color=color)

    def _persist_config(self) -> None:
        mode = self._source_var.get()
        selected_path = self._device_label_to_path.get(self._device_var.get(), "")
        if mode == "Built-in" and selected_path:
            self._config["builtin_device"] = selected_path
        elif mode == "USB" and selected_path:
            self._config["usb_device"] = selected_path
        self._config["source_type"] = mode
        self._config["url"] = self._url_var.get().strip() or DEFAULT_IP_URL
        self._config["threshold"] = float(round(self._threshold_var.get()))
        self._config["sound_enabled"] = bool(self._sound_var.get())
        save_app_config(self._config)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def on_closing(self) -> None:
        self._is_closing = True
        if self._ui_poll_after_id is not None:
            try:
                self.after_cancel(self._ui_poll_after_id)
            except tk.TclError:
                pass
            self._ui_poll_after_id = None
        self._cancel_status_flash()
        if self._zoom_after_id is not None:
            try:
                self.after_cancel(self._zoom_after_id)
            except tk.TclError:
                pass
            self._zoom_after_id = None
        self._persist_config()
        self._disconnect_sync()
        self.destroy()


def main() -> None:
    app = MotionMonitorApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()


if __name__ == "__main__":
    main()
