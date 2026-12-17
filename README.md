# BackEye — IP Webcam & V4L2 Motion Monitor

A desktop application that connects to an IP camera stream or local Linux V4L2 camera (built-in RGB/IR or external USB), displays a live feed with an interactive 20×20 zone grid, and fires native desktop notifications via `notify-send` (SwayNC) when motion is detected inside user-selected zones.

Built with **CustomTkinter**, **OpenCV**, and **NumPy**.

## Features

- **Multi-source input** — IP camera (`http://`, `rtsp://`, etc. via `CAP_FFMPEG`), **Built-in** V4L2 cameras, or **USB** V4L2 cameras
- **Linux V4L2 auto-discovery** — Enumerates `/dev/video*` capture nodes via `VIDIOC_QUERYCAP`, automatically skipping metadata nodes (e.g., `/dev/video1`, `/dev/video3`) and distinguishing fixed integrated RGB/IR cameras from removable USB cameras
- **Interactive grid overlay** — 20×20 zone grid; left-click/drag to paint monitored areas, right-click/drag to erase, plus **All Zones** and **Clear** controls
- **Motion detection** — Count-based per-pixel change detection with adaptive rolling EMA baseline and live changed-pixel delta readout
- **Native SwayNC / libnotify alerts** — Sends desktop notifications with JPEG motion snapshots via `notify-send`, plus an optional PipeWire/PulseAudio sound chime
- **Persistent preferences** — Saves source selection, URL, device choice, threshold, and sound toggle in `$XDG_CONFIG_HOME/backeye/config.json`
- **Zero-latency grabber** — Dedicated `FrameGrabber` thread drains OpenCV's internal FIFO buffer at camera FPS while `CameraWorker` processes at ~20 FPS and hands frames to the GUI via a thread-safe 1-slot mailbox

## Requirements

- Linux (Arch / Garuda / Hyprland) with Python 3.10+
- System packages: `python-opencv`, `python-numpy`, `python-pillow`, `tk`, `libnotify`, and `swaync` (or compatible `org.freedesktop.Notifications` daemon)
- Virtualenv package: `customtkinter` (installed in `.venv` with `--system-site-packages`)

## Setup & Usage

Launch directly via the installed command or desktop entry (`BackEye`):

```sh
backeye
```

Or run from the repository:

```sh
python app.py
# or
./backeye
```

If `.venv` does not exist yet, `./backeye` creates it automatically with `uv venv --system-site-packages .venv` (reusing system `cv2`, `numpy`, `PIL`, and `tkinter`) and installs `customtkinter`.

1. Choose **IP Camera** (enter a URL like `http://192.168.1.100:8080/video`), **Built-in**, or **USB** (click `↻` to rescan V4L2 devices)
2. Click **Connect Camera**
3. Left-drag on the video to paint monitored zones (right-drag to erase)
4. Click **▶ Start Monitoring**
5. Adjust the **Motion Threshold** slider (`2–200` px) using the **Live delta** readout

## Tests

```sh
.venv/bin/python -m unittest discover -s tests -v
```

## Architecture

```
Main (GUI) ── GridCanvas 640×360, 20×20 grid, Queue/1-slot UI pump (~60 Hz poll)
  └─ CameraWorker (~20 FPS throttled processing, thread-safe Queue events)
       └─ FrameGrabber (daemon, FIFO drain at camera FPS)
```

## License

MIT
