import json
from pathlib import Path
import queue
import sys
import tempfile
import threading
import tkinter as tk
import unittest
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app


class FrameTransformTests(unittest.TestCase):
    def test_resize_letterbox_handles_2d_grayscale_and_bgra(self) -> None:
        gray_2d = np.full((360, 640), 120, dtype=np.uint8)
        out_gray = app._resize_letterbox(gray_2d, app.FRAME_W, app.FRAME_H)
        self.assertEqual(out_gray.shape, (360, 640, 3))
        self.assertTrue(np.all(out_gray == 120))

        bgra = np.full((480, 640, 4), 200, dtype=np.uint8)
        out_bgra = app._resize_letterbox(bgra, app.FRAME_W, app.FRAME_H)
        self.assertEqual(out_bgra.shape, (360, 640, 3))
        # 640x480 -> scaled to 480x360 centered horizontally (80px black bars left/right)
        self.assertTrue(np.all(out_bgra[:, :79] == 0))
        self.assertTrue(np.all(out_bgra[:, 81:559] == 200))

    def test_resize_letterbox_exact_size_fast_path(self) -> None:
        bgr = np.zeros((360, 640, 3), dtype=np.uint8)
        bgr[10, 20] = [1, 2, 3]
        out = app._resize_letterbox(bgr, app.FRAME_W, app.FRAME_H)
        self.assertIs(out, bgr)


class V4L2DiscoveryTests(unittest.TestCase):
    def test_discover_filters_metadata_and_sorts_builtin_and_usb(self) -> None:
        caps_by_path = {
            "/dev/video0": ("Integrated Camera: Integrated C", "usb-0", app.V4L2_CAP_VIDEO_CAPTURE),
            "/dev/video1": ("Integrated Camera: Integrated C", "usb-0", 0x00800000),  # metadata only
            "/dev/video2": ("Integrated Camera: Integrated I", "usb-0", app.V4L2_CAP_VIDEO_CAPTURE),
            "/dev/video4": ("Logitech C920", "usb-1", app.V4L2_CAP_VIDEO_CAPTURE),
        }
        removable_by_name = {
            "video0": "fixed",
            "video2": "fixed",
            "video4": "removable",
        }

        with (
            mock.patch.object(app.glob, "glob", return_value=list(caps_by_path.keys())),
            mock.patch.object(app, "_query_v4l2_cap", side_effect=lambda p: caps_by_path[p]),
            mock.patch.object(
                app,
                "_read_sysfs_removable",
                side_effect=lambda name, _root: removable_by_name[name],
            ),
        ):
            found = app.discover_v4l2_devices()

        self.assertEqual([d.path for d in found], ["/dev/video0", "/dev/video4", "/dev/video2"])
        self.assertTrue(found[0].is_builtin and not found[0].is_ir)
        self.assertFalse(found[1].is_builtin or found[1].is_ir)
        self.assertTrue(found[2].is_builtin and found[2].is_ir)
        self.assertEqual(found[0].display_label, "Integrated C (/dev/video0)")
        self.assertEqual(found[2].display_label, "Integrated I [IR] (/dev/video2)")

    def test_live_system_v4l2_skips_metadata_nodes(self) -> None:
        if not Path("/dev/video0").exists():
            self.skipTest("/dev/video0 not present")
        found = app.discover_v4l2_devices()
        paths = [d.path for d in found]
        self.assertIn("/dev/video0", paths)
        self.assertNotIn("/dev/video1", paths)
        self.assertNotIn("/dev/video3", paths)
        self.assertEqual(paths[0], "/dev/video0")


class ConfigTests(unittest.TestCase):
    def test_config_roundtrip_and_clamping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            self.assertEqual(app.load_app_config(cfg_path)["source_type"], "IP Camera")

            app.save_app_config(
                {
                    "source_type": "Built-in",
                    "url": "http://10.0.0.5:8080/video",
                    "builtin_device": "/dev/video0",
                    "usb_device": "",
                    "threshold": 999.0,
                    "sound_enabled": True,
                },
                cfg_path,
            )
            loaded = app.load_app_config(cfg_path)
            self.assertEqual(loaded["source_type"], "Built-in")
            self.assertEqual(loaded["builtin_device"], "/dev/video0")
            self.assertEqual(loaded["threshold"], 200.0)
            self.assertTrue(loaded["sound_enabled"])

            cfg_path.write_text("{bad json", encoding="utf-8")
            fallback = app.load_app_config(cfg_path)
            self.assertEqual(fallback["source_type"], "IP Camera")


class MotionDetectionTests(unittest.TestCase):
    def _make_worker(self) -> app.CameraWorker:
        dummy_canvas = mock.Mock()
        return app.CameraWorker(
            source="/dev/video0",
            canvas=dummy_canvas,
            initial_threshold=20,
            generation=1,
            ui_queue=queue.SimpleQueue(),
        )

    def test_compute_motion_respects_active_mask(self) -> None:
        worker = self._make_worker()
        mask_2d = np.zeros((app.FRAME_H, app.FRAME_W), dtype=bool)
        self.assertIsNone(worker._compute_motion(np.zeros((app.FRAME_H, app.FRAME_W), dtype=np.uint8), mask_2d))

        mask_2d[0:18, 0:32] = True  # single grid cell
        base = np.full((app.FRAME_H, app.FRAME_W), 50, dtype=np.uint8)
        self.assertIsNone(worker._compute_motion(base, mask_2d))

        # Motion ONLY outside the active mask -> 0
        outside = base.copy()
        outside[100:150, 100:150] = 200
        self.assertEqual(worker._compute_motion(outside, mask_2d), 0)

        # Motion INSIDE the active mask (25 pixels > PIXEL_NOISE_FLOOR)
        inside = base.copy()
        inside[0:5, 0:5] = 180
        self.assertEqual(worker._compute_motion(inside, mask_2d), 25)

    def test_set_threshold_is_thread_safe(self) -> None:
        worker = self._make_worker()
        worker.set_threshold(75.0)
        self.assertEqual(worker._get_threshold(), 75.0)


class NotificationTests(unittest.TestCase):
    def test_send_motion_notification_uses_notify_send_and_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap_path = Path(tmp) / "backeye-motion.jpg"
            launched: list[list[str]] = []
            done = threading.Event()

            def fake_run(cmd, **_kwargs):
                launched.append(cmd)
                done.set()

            frame = np.full((360, 640, 3), 64, dtype=np.uint8)
            with (
                mock.patch.object(app, "get_snapshot_path", return_value=snap_path),
                mock.patch.object(app.shutil, "which", return_value="/usr/bin/notify-send"),
                mock.patch.object(app.subprocess, "run", side_effect=fake_run),
            ):
                app.send_motion_notification(42, snapshot_bgr=frame)
                self.assertTrue(done.wait(timeout=2.0))

            self.assertTrue(snap_path.is_file())
            cmd = launched[0]
            self.assertEqual(cmd[0], "/usr/bin/notify-send")
            self.assertIn("--app-name=BackEye", cmd)
            self.assertIn(f"--hint=string:image-path:{snap_path}", cmd)
            self.assertEqual(cmd[-2], "Motion Detected")
            self.assertIn("42 px", cmd[-1])


class GuiTests(unittest.TestCase):
    def test_grid_canvas_paint_erase_and_mask(self) -> None:
        root = tk.Tk(className="BackEyeTest")
        root.withdraw()
        try:
            canvas = app.GridCanvas(root)
            calls = []
            canvas.on_mask_change = lambda: calls.append(1)

            canvas._paint_cell(10, 10, 1)
            self.assertEqual(int(canvas.cell_state[0, 0]), 1)
            self.assertEqual(int(canvas.cached_mask[0, 0, 0]), 255)
            self.assertEqual(len(calls), 1)

            canvas._paint_cell(10, 10, 0)
            self.assertEqual(int(canvas.cell_state[0, 0]), 0)
            self.assertEqual(int(canvas.cached_mask[0, 0, 0]), 0)

            canvas.select_all()
            self.assertEqual(int(canvas.cell_state.sum()), 400)
            canvas.clear_grid()
            self.assertEqual(int(canvas.cell_state.sum()), 0)

            # Frame mailbox coalescing
            frame = np.zeros((app.FRAME_H, app.FRAME_W, 3), dtype=np.uint8)
            canvas.enqueue_frame(frame)
            self.assertTrue(canvas.flush_pending_frame())
            self.assertFalse(canvas.flush_pending_frame())
            self.assertIsNotNone(canvas._bg_item)
        finally:
            root.destroy()

    def test_app_instantiation_and_source_switching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            with mock.patch.object(app, "get_config_path", return_value=cfg):
                win = app.MotionMonitorApp()
                win.withdraw()
                try:
                    win.update_idletasks()
                    win.update()
                    self.assertGreaterEqual(win.winfo_reqwidth(), 860)
                    self.assertLessEqual(win.winfo_reqheight(), 540)

                    win._source_var.set("Built-in")
                    win._on_source_change("Built-in")
                    if Path("/dev/video0").exists():
                        self.assertIn("/dev/video0", win._device_var.get())

                    win._source_var.set("USB")
                    win._on_source_change("USB")
                    win._source_var.set("IP Camera")
                    win._on_source_change("IP Camera")
                    win.update_idletasks()
                    status_bottom = win._status_label.winfo_y() + win._status_label.winfo_height()
                    self.assertLessEqual(status_bottom, 468)
                finally:
                    win.on_closing()

    def test_apply_ip_capabilities_populates_lens_and_zoom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            with mock.patch.object(app, "get_config_path", return_value=cfg):
                win = app.MotionMonitorApp()
                win.withdraw()
                try:
                    caps = app.IpWebcamCapabilities(
                        lens_key="camera",
                        lens_options=(("0", "Camera 0"), ("2", "Camera 2 (Ultrawide)")),
                        current_lens="2",
                        zoom_supported=True,
                        zoom_min=0.5,
                        zoom_max=2.0,
                        zoom_step=0.1,
                        current_zoom=0.5,
                        zoom_is_float=True,
                    )
                    win._apply_ip_capabilities(caps, win._ip_probe_generation)
                    self.assertEqual(win._lens_var.get(), "Camera 2 (Ultrawide)")
                    self.assertEqual(win._zoom_label.cget("text"), "Zoom: 0.5x")
                    self.assertAlmostEqual(win._zoom_var.get(), 0.5, places=2)
                finally:
                    win.on_closing()


class IpWebcamControlTests(unittest.TestCase):
    def test_base_url_extraction_and_auth(self) -> None:
        self.assertEqual(
            app._ip_webcam_base_url("http://192.168.1.100:8080/video"),
            ("http://192.168.1.100:8080", {}),
        )
        base, headers = app._ip_webcam_base_url("https://admin:secret@10.0.0.2:8443/videofeed")
        self.assertEqual(base, "https://10.0.0.2:8443")
        self.assertIn("Authorization", headers)
        self.assertTrue(headers["Authorization"].startswith("Basic "))
        self.assertIsNone(app._ip_webcam_base_url("rtsp://192.168.1.100:554/live"))

    def test_fetch_capabilities_camera_and_float_zoom(self) -> None:
        payload = {
            "curvals": {"camera": "2", "zoom": "0.5"},
            "avail": {
                "camera": ["0", "1", "2"],
                "zoom": ["0.5", "0.6", "1.0", "2.0"],
            },
        }
        raw = json.dumps(payload).encode("utf-8")
        with mock.patch.object(app, "_http_get_bytes", return_value=raw) as get_mock:
            caps = app.fetch_ip_webcam_capabilities("http://192.168.1.100:8080/video")

        get_mock.assert_called_once()
        self.assertEqual(caps.lens_key, "camera")
        self.assertEqual(caps.current_lens, "2")
        self.assertEqual(len(caps.lens_options), 3)
        self.assertTrue(caps.zoom_supported)
        self.assertTrue(caps.zoom_is_float)
        self.assertEqual(caps.zoom_min, 0.5)
        self.assertEqual(caps.zoom_max, 2.0)
        self.assertEqual(caps.current_zoom, 0.5)

    def test_fetch_capabilities_ffc_fallback_and_int_zoom(self) -> None:
        payload = {
            "curvals": {"ffc": "off", "zoom": "10"},
            "avail": {"ffc": ["off", "on"], "zoom": ["0", "50", "100"]},
        }
        raw = json.dumps(payload).encode("utf-8")
        with mock.patch.object(app, "_http_get_bytes", return_value=raw):
            caps = app.fetch_ip_webcam_capabilities("http://192.168.1.100:8080/video")

        self.assertEqual(caps.lens_key, "ffc")
        self.assertEqual(caps.current_lens, "off")
        self.assertEqual(caps.lens_options[0], ("off", "Back Camera (off)"))
        self.assertTrue(caps.zoom_supported)
        self.assertFalse(caps.zoom_is_float)
        self.assertEqual(caps.current_zoom, 10.0)

    def test_set_ip_webcam_setting_builds_expected_url(self) -> None:
        with mock.patch.object(app, "_http_get_bytes", return_value=b"Ok") as get_mock:
            app.set_ip_webcam_setting("http://192.168.1.100:8080/video", "camera", "2")
        called_url = get_mock.call_args[0][0]
        self.assertEqual(called_url, "http://192.168.1.100:8080/settings/camera?set=2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
