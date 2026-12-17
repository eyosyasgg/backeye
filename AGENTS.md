# AGENTS.md

## Architecture

Desktop app (`app.py`) adapted for Linux (Garuda / Hyprland / SwayNC / V4L2). Three-thread design using CustomTkinter + OpenCV + NumPy:

```
Main (GUI) ── GridCanvas 640×360, 20×20 grid, 1-slot mailbox + SimpleQueue poll
  └─ CameraWorker (~20 FPS throttled processing)
       └─ FrameGrabber (daemon, FIFO buffer drain at camera FPS)
```

**Key constraints**:
- Background threads (`CameraWorker`, `FrameGrabber`) must NEVER call Tkinter APIs (`root.after`, `Variable.get()`, etc.) directly — Python 3.14 `_tkinter` raises `RuntimeError` outside the main loop. All worker → GUI events flow through `queue.SimpleQueue` and `GridCanvas.enqueue_frame()`, drained by `MotionMonitorApp._poll_worker_events()`.
- `CameraWorker.run()` stops and joins any `previous_worker` before opening `cv2.VideoCapture` so Linux V4L2 devices (`/dev/video0`, `/dev/video2`) are released before reopening (avoiding `EBUSY`).
- Local camera discovery (`discover_v4l2_devices()`) queries `VIDIOC_QUERYCAP` via `fcntl.ioctl` and sysfs `removable` to filter out V4L2 metadata nodes (`/dev/video1`, `/dev/video3`) and separate built-in RGB/IR cameras from removable USB cameras.
- **Grid → frame mapping**: 32×18 px cells (`col = cx // 32`, `row = cy // 18`). Mask arrays are pre-cached and rebuilt only on grid edits.

## Running & Testing

```sh
# run via launcher (auto-provisions .venv with --system-site-packages if missing)
./backeye
# or installed PATH command
backeye

# run automated tests
.venv/bin/python -m unittest discover -s tests -v

# optional PyInstaller Linux binary build
pyinstaller app.spec
```

## Conventions

- Dark mode always (`ctk.set_appearance_mode("dark")`), `className="BackEye"` for Hyprland `WM_CLASS` and `.desktop` `StartupWMClass`.
- Window is resizable (`minsize(884, 468)`) with centered `GridCanvas` so Hyprland tiling and floating modes both preserve the 640×360 canvas geometry.
- Desktop notifications use `notify-send` (`--app-name=BackEye`, synchronous hint, JPEG snapshot `image-path` hint in `$XDG_RUNTIME_DIR/backeye-motion.jpg`) for SwayNC; `plyer` is an optional fallback only.
- Optional alert sound uses `pw-play` / `paplay` with freedesktop stereo `.oga` chimes.
- User settings persist in `$XDG_CONFIG_HOME/backeye/config.json`.
