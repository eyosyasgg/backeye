# AGENTS.md

## Architecture

Single-file app (`app.py`, 994 lines). Three-thread desktop app using CustomTkinter + OpenCV + NumPy.

```
Main (GUI) ── Canvas 640×360, 20×20 grid, controls
  └─ CameraWorker (~20 FPS throttled processing)
       └─ FrameGrabber (daemon, no-sleep buffer drain at camera FPS)
```

**Key constraint**: `cv2.VideoCapture` has an internal FIFO — without the dedicated Grabber thread, processing delays compound unboundedly. Grabber always overwrites one shared `_latest_frame` slot; Worker always reads the newest.

**Grid → frame mapping**: 32×18 px cells. `col = cx // 32`, `row = cy // 18`. Mask arrays pre-cached, rebuilt only on grid change (not per frame).

## Running

```sh
# entrypoint
python app.py

# build (PyInstaller) — already has .venv
pyinstaller app.spec
# output: dist/app.exe
```

Dependencies (fresh install):
```sh
pip install customtkinter opencv-python numpy plyer Pillow
```

## Conventions

- No tests, no CI, no linter, no formatter config
- Dark mode always (`ctk.set_appearance_mode("dark")`)
- Motion detection uses rolling EMA baseline (α=0.02, ~50-frame window) — resets on grid repaint via `threading.Event`
- Motion metric: count of active-zone pixels exceeding `PIXEL_NOISE_FLOOR` (not mean) — avoids diluting sparse changes
- Camera source selector: `CTkSegmentedButton` — "IP Camera" (URL), "Built-in" (index 0), "USB" (index 1)
- Frame resize uses letterbox (`_resize_letterbox`) to preserve aspect ratio on black canvas
- Default camera URL: `http://192.168.1.100:8080/video`
- Desktop notifications via `plyer.notification` (may be silent on some Linux DEs)
- Canvas compositing uses `cv2.bitwise_and` + `cv2.add` (not `np.where`) for SIMD-optimized performance
- App is not resizable (`resizable(False, False)`)
