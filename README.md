# BackEye — IP Webcam Motion Monitor

A desktop application that connects to an IP camera or local webcam, displays a live feed with an interactive zone grid, and fires desktop notifications when motion is detected inside user-selected zones.

Built with **CustomTkinter**, **OpenCV**, and **NumPy** in a single Python file.

## Features

- **Multi-source input** — IP camera (URL), built-in laptop camera, or USB camera
- **Interactive grid overlay** — 20×20 zone grid; click and drag to paint monitored areas
- **Motion detection** — Count-based per-pixel change detection with adaptive rolling baseline, ignoring sensor noise while catching real movement
- **Native notifications** — Desktop alerts via `plyer` when motion exceeds the threshold
- **Adjustable sensitivity** — Slider controls the minimum number of changed pixels required to trigger
- **Aspect-ratio preservation** — Letterboxes non-16:9 camera feeds on the 640×360 canvas
- **Zero latency** — Dedicated grabber thread drains OpenCV's internal buffer at camera FPS, preventing frame accumulation delays

## Requirements

- Python 3.10+
- OpenCV-compatible camera (IP, USB, or built-in)

## Installation

```sh
pip install customtkinter opencv-python numpy plyer Pillow
```

## Usage

```sh
python app.py
```

1. Select the camera source: **IP Camera** (enter a URL like `http://192.168.1.100:8080/video`), **Built-in** (index 0), or **USB** (index 1)
2. Click **Connect Camera**
3. Click and drag on the video to paint the zones you want to monitor
4. Click **Start Monitoring**
5. Motion in painted zones triggers a desktop notification

Adjust the **sensitivity slider** to control how many changed pixels are required before an alert fires (lower = more sensitive).

## Build

```sh
pyinstaller app.spec
```

Output: `dist/app.exe`

## Architecture

```
Main (GUI) ── Canvas 640×360, 20×20 grid, controls
  └─ CameraWorker (~20 FPS throttled processing)
       └─ FrameGrabber (daemon, no-sleep buffer drain at camera FPS)
```

OpenCV's `cv2.VideoCapture` maintains an internal FIFO. Without the dedicated grabber thread, processing delays would cause frames to accumulate unboundedly. The grabber continuously drains this buffer; the worker always reads the newest frame.

## License

MIT
