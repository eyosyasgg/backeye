"""
app.py — IP Webcam Motion Monitor
==================================
A production-ready desktop application that connects to an IP Webcam stream,
displays an interactive 20x20 grid overlay for zone-based motion monitoring,
and fires native desktop notifications when motion is detected.

Architecture
------------
- Main thread   : CustomTkinter GUI + Canvas rendering (no blocking I/O)
- Grabber thread: Tight loop — drains OpenCV's internal buffer at full camera
                  FPS, always overwrites a single shared `_latest_frame` slot.
                  No processing, no sleep. Keeps latency at zero by ensuring
                  the buffer never accumulates stale frames.
- Worker thread : Reads from `_latest_frame` at a throttled ~20 FPS, runs all
                  NumPy / OpenCV processing, pushes the result to the GUI.

OpenCV Buffer Problem (why the Grabber thread is mandatory)
-----------------------------------------------------------
`cv2.VideoCapture` maintains an internal FIFO queue. A 30 FPS camera pushes
one frame every ~33 ms. If the processing loop sleeps 50 ms between reads,
frames accumulate faster than they are consumed, producing a compounding
delay that grows unboundedly. The Grabber thread drains the queue
continuously; the Worker thread always picks up the newest slot.

Grid ↔ Frame coordinate mapping
--------------------------------
The canvas is fixed at 640 × 360 pixels.
The 20 × 20 grid therefore divides into cells of:
    block_w = 640 / 20 = 32  pixels wide
    block_h = 360 / 20 = 18  pixels tall

A mouse click at canvas pixel (cx, cy) maps to grid cell (col, row):
    col = int(cx // 32)   ∈ [0, 19]
    row = int(cy // 18)   ∈ [0, 19]

That grid cell occupies the following slice of the (360, 640, 3) frame array:
    y_start = row * 18          y_end = y_start + 18
    x_start = col * 32          x_end = x_start + 32
    frame[y_start:y_end, x_start:x_end]

Dependencies
------------
    pip install customtkinter opencv-python numpy plyer Pillow
"""

import threading
import time
import tkinter as tk
from tkinter import messagebox

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk
from plyer import notification

# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────
FRAME_W: int = 640          # Processing / display width  (pixels)
FRAME_H: int = 360          # Processing / display height (pixels)
GRID_COLS: int = 20         # Horizontal grid divisions
GRID_ROWS: int = 20         # Vertical grid divisions
BLOCK_W: int = FRAME_W // GRID_COLS   # 32 px
BLOCK_H: int = FRAME_H // GRID_ROWS  # 18 px
MOTION_THRESHOLD: float = 15.0        # Mean pixel delta to trigger alert
NOTIFICATION_COOLDOWN: float = 8.0    # Seconds between successive notifications
WORKER_SLEEP: float = 0.05            # ~20 FPS worker loop cap
BASELINE_ALPHA: float = 0.02          # Rolling baseline EMA weight (≈50-frame window)
GRID_LINE_COLOR: str = "#2a2a3a"      # Subtle dark-blue grid lines
ACTIVE_CELL_COLOR: str = "#00e5ff"    # Cyan tint drawn on active cells


# ──────────────────────────────────────────────────────────────
# Interactive Grid Canvas
# ──────────────────────────────────────────────────────────────
class GridCanvas(tk.Canvas):
    """
    A tkinter Canvas fixed at FRAME_W × FRAME_H pixels.

    Responsibilities
    ----------------
    - Renders the processed video frame (PIL ImageTk, updated from the GUI
      thread via `update_frame`).
    - Maintains a (GRID_ROWS, GRID_COLS) boolean NumPy array `cell_state`
      representing which monitoring zones the user has activated.
    - Paints an overlay of semi-transparent cyan rectangles on active cells
      and light grid lines on top of the video.
    - Handles <Button-1> and <B1-Motion> to let users paint / toggle cells.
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
        # Boolean state matrix: 0 = inactive, 1 = active
        self.cell_state: np.ndarray = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.uint8)

        # ── Cached mask arrays (rebuilt only on grid state change) ────
        # cached_mask     : (FRAME_H, FRAME_W, 3) uint8, active pixels = 255
        # cached_mask_inv : (FRAME_H, FRAME_W, 3) uint8, active pixels = 0
        #
        # Mathematical derivation
        # -----------------------
        # cell_state has shape (20, 20).
        # Each cell covers BLOCK_H=18 rows × BLOCK_W=32 cols of the frame.
        #
        # Step 1 – Expand rows:
        #     np.repeat(cell_state, BLOCK_H, axis=0)  → shape (360, 20)
        # Step 2 – Expand cols:
        #     np.repeat(...,        BLOCK_W, axis=1)  → shape (360, 640)
        # Step 3 – Scale to 0/255 and add channel dim:
        #     mask_2d * 255  (boolean 0/1 → 0/255)
        #     np.stack([mask_2d]*3, axis=-1)          → shape (360, 640, 3)
        #
        # The inverse mask is simply cv2.bitwise_not(cached_mask).
        # Both are pre-cached so the per-frame compositing loop never touches
        # np.repeat / np.stack again — only cv2.bitwise_and + cv2.add.
        self.cached_mask: np.ndarray = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        self.cached_mask_inv: np.ndarray = np.full(
            (FRAME_H, FRAME_W, 3), 255, dtype=np.uint8
        )
        # Thread-safe lock: mask arrays are read by the Worker thread and
        # written by the GUI thread on mouse events.
        self.mask_lock: threading.Lock = threading.Lock()

        # Optional callback invoked after every mask rebuild.
        # The App sets this to `worker._baseline_reset.set` so that when the
        # user repaints zones while monitoring is active, the Worker discards
        # its stale rolling baseline and re-initialises against the new zones.
        self.on_mask_change: callable | None = None

        # Holds the current PhotoImage reference (must persist to avoid GC)
        self._photo: ImageTk.PhotoImage | None = None

        # Pre-build canvas item IDs for the overlay rectangles (one per cell)
        # This avoids recreating Canvas items every frame.
        self._overlay_rects: list[list[int]] = []
        self._grid_lines: list[int] = []
        self._build_static_overlay()

        # Mouse bindings
        self.bind("<Button-1>", self._on_mouse_press)
        self.bind("<B1-Motion>", self._on_mouse_drag)

        # Track last toggled cell to avoid re-triggering on slow drags
        self._last_toggled: tuple[int, int] | None = None

    def _rebuild_mask(self) -> None:
        """
        Recompute and cache both mask arrays from the current `cell_state`.

        Called ONLY when grid selection changes (mouse paint or clear).
        Never called inside the per-frame processing loop.

        Compositing recipe used by the Worker thread
        --------------------------------------------
        Given:
            mask     = cached_mask      (255 where active, 0 elsewhere)
            mask_inv = cached_mask_inv  (0   where active, 255 elsewhere)

        Then, per frame:
            color_zones = cv2.bitwise_and(frame_color, mask)
                          → keeps colour pixels only in active cells, zeros rest
            gray_zones  = cv2.bitwise_and(frame_gray,  mask_inv)
                          → keeps gray  pixels only in inactive cells, zeros rest
            displayed   = cv2.add(color_zones, gray_zones)
                          → merges the two disjoint layers in compiled C++

        This replaces `np.where(mask==255, frame_color, frame_gray)` which
        performs an element-wise Python-level conditional over ~700 k indices.
        cv2.bitwise_and + cv2.add operate entirely in OpenCV's C++ layer with
        SIMD vectorisation and no per-element Python overhead.
        """
        mask_2d: np.ndarray = np.repeat(
            np.repeat(self.cell_state, BLOCK_H, axis=0),
            BLOCK_W, axis=1,
        ).astype(np.uint8) * 255                              # (360, 640) ∈ {0,255}
        mask_3ch = np.stack([mask_2d, mask_2d, mask_2d], axis=-1)  # (360,640,3)
        mask_inv_3ch = cv2.bitwise_not(mask_3ch)

        with self.mask_lock:
            self.cached_mask = mask_3ch
            self.cached_mask_inv = mask_inv_3ch

        # Notify the Worker that zone geometry changed.
        # If monitoring is active it must discard its rolling baseline;
        # otherwise the stale reference produces invalid deltas for the
        # newly selected pixel region.
        if self.on_mask_change is not None:
            self.on_mask_change()

    # ------------------------------------------------------------------
    # One-time Canvas item creation
    # ------------------------------------------------------------------
    def _build_static_overlay(self) -> None:
        """
        Pre-create all grid-line and cell-rectangle Canvas items.
        Grid lines are drawn permanently; cell rectangles are shown/hidden
        by toggling their fill colour — far cheaper than repeated create/delete.
        """
        # Active-cell highlight rectangles (GRID_ROWS × GRID_COLS)
        for row in range(GRID_ROWS):
            row_items: list[int] = []
            for col in range(GRID_COLS):
                x0 = col * BLOCK_W
                y0 = row * BLOCK_H
                x1 = x0 + BLOCK_W
                y1 = y0 + BLOCK_H
                rect_id = self.create_rectangle(
                    x0, y0, x1, y1,
                    fill="",           # transparent by default
                    outline="",
                    stipple="gray25",  # semi-transparent feel
                )
                row_items.append(rect_id)
            self._overlay_rects.append(row_items)

        # Horizontal grid lines
        for row in range(GRID_ROWS + 1):
            y = row * BLOCK_H
            line_id = self.create_line(
                0, y, FRAME_W, y,
                fill=GRID_LINE_COLOR, width=1,
            )
            self._grid_lines.append(line_id)

        # Vertical grid lines
        for col in range(GRID_COLS + 1):
            x = col * BLOCK_W
            line_id = self.create_line(
                x, 0, x, FRAME_H,
                fill=GRID_LINE_COLOR, width=1,
            )
            self._grid_lines.append(line_id)

    # ------------------------------------------------------------------
    # Public API called by the worker thread (via `after`)
    # ------------------------------------------------------------------
    def update_frame(self, bgr_frame: np.ndarray) -> None:
        """
        Render a BGR NumPy frame onto the canvas.

        This method **must** be called from the main (GUI) thread,
        typically via `root.after(0, canvas.update_frame, frame)`.

        Parameters
        ----------
        bgr_frame : np.ndarray  shape (FRAME_H, FRAME_W, 3), dtype uint8, BGR
        """
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        self._photo = ImageTk.PhotoImage(image=pil_img)
        # Draw image at canvas origin; tag "bg" keeps it below overlay items
        if not hasattr(self, "_bg_item"):
            self._bg_item = self.create_image(0, 0, anchor="nw", image=self._photo, tags="bg")
            self.tag_lower("bg")          # push behind everything else
        else:
            self.itemconfig(self._bg_item, image=self._photo)

    def refresh_overlay(self) -> None:
        """
        Sync the Canvas rectangle colours with the current `cell_state` matrix,
        then rebuild the cached mask arrays so the Worker thread immediately
        picks up the new zone geometry without any per-frame recomputation.
        Called whenever a cell is toggled.
        """
        for row in range(GRID_ROWS):
            for col in range(GRID_COLS):
                fill = ACTIVE_CELL_COLOR if self.cell_state[row, col] else ""
                self.itemconfig(self._overlay_rects[row][col], fill=fill)
        # Rebuild mask cache AFTER updating cell_state — O(1) amortised cost
        self._rebuild_mask()

    def clear_grid(self) -> None:
        """Deactivate every cell, refresh the overlay, and rebuild masks."""
        self.cell_state[:] = 0
        self.refresh_overlay()  # calls _rebuild_mask internally

    # ------------------------------------------------------------------
    # Mouse event handlers
    # ------------------------------------------------------------------
    def _canvas_to_cell(self, cx: int, cy: int) -> tuple[int, int] | None:
        """
        Convert canvas pixel coordinates to (row, col) grid indices.

        Mathematical derivation
        -----------------------
        Given canvas click at (cx, cy):
            col = clamp(int(cx // BLOCK_W), 0, GRID_COLS-1)
            row = clamp(int(cy // BLOCK_H), 0, GRID_ROWS-1)

        Returns None if the coordinate is outside the canvas bounds.
        """
        if cx < 0 or cy < 0 or cx >= FRAME_W or cy >= FRAME_H:
            return None
        col = min(int(cx // BLOCK_W), GRID_COLS - 1)
        row = min(int(cy // BLOCK_H), GRID_ROWS - 1)
        return row, col

    def _toggle_cell(self, cx: int, cy: int) -> None:
        """Toggle the cell under canvas position (cx, cy) to active=1."""
        cell = self._canvas_to_cell(cx, cy)
        if cell is None or cell == self._last_toggled:
            return
        row, col = cell
        # Paint mode: always activate (drag-to-paint UX)
        self.cell_state[row, col] = 1
        self._last_toggled = cell
        self.refresh_overlay()

    def _on_mouse_press(self, event: tk.Event) -> None:
        self._last_toggled = None
        self._toggle_cell(event.x, event.y)

    def _on_mouse_drag(self, event: tk.Event) -> None:
        self._toggle_cell(event.x, event.y)


# ──────────────────────────────────────────────────────────────
# Frame Grabber Sub-Thread  (Fix 1: OpenCV buffer drain)
# ──────────────────────────────────────────────────────────────
class FrameGrabber(threading.Thread):
    """
    Ultra-lightweight daemon thread whose sole job is to drain OpenCV's
    internal frame buffer as fast as the camera produces frames.

    Why this is necessary
    ---------------------
    `cv2.VideoCapture` maintains an internal FIFO queue. A 30 FPS camera
    pushes one frame every ~33 ms. If the processing loop sleeps 50 ms
    between `cap.read()` calls, the buffer grows by one frame every ~17 ms,
    creating a delay that compounds to seconds or minutes over time.

    Solution: run `cap.grab()` in a tight loop with no sleep. `cap.grab()`
    advances OpenCV's read pointer without decoding the frame (near-zero CPU).
    When the Worker thread needs the newest frame it calls `cap.retrieve()`
    to decode only that one frame, discarding everything older.

    Alternatively we use `cap.read()` here and store into `_latest_frame`
    protected by a `threading.Lock`, which is simpler and equally effective
    because `cap.read()` itself is a thin wrapper and the Worker only ever
    reads the *most recently written* slot — all intermediate frames are
    silently overwritten before the Worker wakes up.

    Shared state
    ------------
    _latest_frame : np.ndarray | None  — most recent raw BGR frame (not resized)
    _frame_lock   : threading.Lock     — guards _latest_frame for thread safety
    _error        : str | None         — set on stream loss, read by Worker
    """

    def __init__(self, cap: cv2.VideoCapture, stop_event: threading.Event) -> None:
        super().__init__(daemon=True)
        self._cap = cap
        self._stop = stop_event

        # Shared latest-frame slot written here, read by Worker thread
        self._latest_frame: np.ndarray | None = None
        self._frame_lock = threading.Lock()
        self.error: str | None = None

    def get_latest(self) -> np.ndarray | None:
        """Return a reference to the most recently grabbed raw frame, or None."""
        with self._frame_lock:
            return self._latest_frame

    def run(self) -> None:
        """Tight grab loop — no sleep, no processing, no GUI calls."""
        while not self._stop.is_set():
            ret, frame = self._cap.read()
            if not ret or frame is None:
                self.error = "Stream lost.\nCheck the IP camera connection."
                break
            with self._frame_lock:
                self._latest_frame = frame   # overwrite; Worker gets newest


# ──────────────────────────────────────────────────────────────
# Background Worker Thread
# ──────────────────────────────────────────────────────────────
class CameraWorker(threading.Thread):
    """
    Processing daemon thread.  Reads the newest frame from `FrameGrabber`
    at a throttled ~20 FPS, applies the visual pipeline, detects motion,
    and pushes results to the GUI thread via `root.after`.

    Thread hierarchy
    ----------------
    Main thread
        └─ CameraWorker (this class)      — throttled at ~20 FPS
               └─ FrameGrabber           — runs at full camera FPS, no sleep

    Per-frame processing pipeline
    ------------------------------
    1.  Read `_latest_frame` from FrameGrabber (lock-protected).
    2.  Resize to FRAME_W × FRAME_H with cv2.INTER_LINEAR.
    3.  Snapshot `cached_mask` and `cached_mask_inv` from GridCanvas
        (these are recomputed only on grid state changes, never here).
    4.  Build grayscale layer: cv2.cvtColor BGR→GRAY→BGR.
    5.  Compose hybrid frame using two cv2.bitwise_and + cv2.add
        (Fix 3 — replaces the element-wise np.where call):
            color_zones = bitwise_and(frame_color, mask)
            gray_zones  = bitwise_and(frame_gray,  mask_inv)
            displayed   = add(color_zones, gray_zones)
    6.  If monitoring, compute motion delta inside active zones.
    7.  Push frame to GUI; fire notification if threshold exceeded.
    8.  Sleep WORKER_SLEEP seconds to cap at ~20 FPS.
    """

    def __init__(
        self,
        url: str,
        root: ctk.CTk,
        canvas: "GridCanvas",
        on_stream_error: callable,
        on_motion: callable,
        threshold_var: tk.DoubleVar,
    ) -> None:
        super().__init__(daemon=True)
        self.url = url
        self.root = root
        self.canvas = canvas
        self.on_stream_error = on_stream_error
        self.on_motion = on_motion
        self._threshold_var = threshold_var

        # Control flags (written from GUI thread, read here)
        self._stop_event = threading.Event()
        self._monitoring = threading.Event()

        # Motion detection state
        # _baseline_gray : float32 (FRAME_H, FRAME_W) rolling reference frame.
        #                  None means "needs initialisation on next frame".
        # _baseline_reset: set by GridCanvas._rebuild_mask() whenever the zone
        #                  selection changes while monitoring is active, forcing
        #                  a clean baseline recapture against the new geometry.
        self._baseline_gray: np.ndarray | None = None
        self._baseline_reset: threading.Event = threading.Event()
        self._last_notification_time: float = 0.0

    # ------------------------------------------------------------------
    # Public control methods (called from GUI thread)
    # ------------------------------------------------------------------
    def stop(self) -> None:
        """Signal the worker (and its grabber) to exit."""
        self._stop_event.set()

    def start_monitoring(self) -> None:
        """Enable motion detection; baseline will be initialised on next frame."""
        self._baseline_gray = None      # force clean initialisation
        self._baseline_reset.clear()
        self._monitoring.set()

    def stop_monitoring(self) -> None:
        """Disable motion detection and discard the rolling baseline."""
        self._monitoring.clear()
        self._baseline_gray = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _compute_motion(
        self,
        frame_gray_1ch: np.ndarray,
        active_mask_2d: np.ndarray,
    ) -> float | None:
        """
        Return the mean motion intensity *inside active zones only*, or None.

        Why grayscale-only comparison
        ------------------------------
        The baseline and current frame are compared in single-channel grayscale.
        This eliminates false triggers from JPEG chroma noise and camera
        auto-white-balance shifts, which affect colour channels independently
        but average out in luminance.

        Why a rolling (adaptive) baseline
        ----------------------------------
        A static snapshot baseline accumulates error against slow scene changes:
        lighting drift, camera auto-exposure settling, background movement (e.g.
        trees in wind, TV screen). These cause the mean delta inside the zone to
        creep upward and eventually cross the threshold even with no real motion.

        The rolling baseline blends each incoming frame into the reference with
        a small weight (BASELINE_ALPHA = 0.02), equivalent to a 50-frame
        exponential moving average at 20 FPS (~2.5 seconds). Slow background
        drift is absorbed; fast transient motion (a person walking) creates a
        spike that the adapted baseline cannot follow in time, so it registers.

        Formula:  baseline = (1 - α) * baseline  +  α * current_frame
        OpenCV:   cv2.accumulateWeighted(src, dst, alpha)
                  — dst must be float32; src is uint8, cast happens internally.

        Why boolean-index mean instead of a full-frame mean
        ----------------------------------------------------
        np.mean(diff[active_mask_2d]) averages only the pixels inside active
        cells. A full-frame mean would dilute real motion in a small zone to
        near-zero (e.g. 10 active cells out of 400 total ≈ 2.5% of pixels),
        requiring an impossibly low threshold to fire.

        Why the baseline must be reset when the mask changes
        -----------------------------------------------------
        If the user repaints zones while monitoring, the active pixel set
        changes. The old baseline contains values calibrated to the previous
        zone geometry. Diffing new zone pixels against old zone baselines
        produces random delta values unrelated to actual motion. The fix:
        `_rebuild_mask()` in GridCanvas calls `canvas.request_baseline_reset`,
        a threading.Event the Worker checks at the top of each frame.

        Parameters
        ----------
        frame_gray_1ch : (FRAME_H, FRAME_W) uint8  current grayscale frame
        active_mask_2d : (FRAME_H, FRAME_W) bool   True where zone is active

        Returns
        -------
        float   mean pixel delta inside active zones (0.0–255.0)
        None    if no active zones, or on the first call (baseline init frame)
        """
        if not active_mask_2d.any():
            self._baseline_gray = None
            return None

        if self._baseline_gray is None:
            # First valid frame: initialise the float32 rolling baseline.
            # Cast to float32 because cv2.accumulateWeighted requires it.
            self._baseline_gray = frame_gray_1ch.astype(np.float32)
            return None  # no delta on initialisation frame

        # ── Compute absolute delta vs rolling baseline ────────────────
        # Convert baseline to uint8 for absdiff (avoids float comparison noise)
        baseline_u8: np.ndarray = np.clip(self._baseline_gray, 0, 255).astype(np.uint8)
        diff: np.ndarray = cv2.absdiff(frame_gray_1ch, baseline_u8)  # (H,W) uint8

        # ── Mean delta inside active zones only ───────────────────────
        # Boolean-index extracts only the zone pixels as a 1-D array.
        # np.mean on that 1-D array is strictly zone-aware.
        zone_delta: float = float(np.mean(diff[active_mask_2d]))

        # ── Roll the baseline forward (adaptive reference update) ─────
        # accumulateWeighted: baseline = (1-α)*baseline + α*frame
        # alpha=0.02 → ~50-frame EMA at 20 FPS ≈ 2.5 s adaptation window.
        # This absorbs slow drift; fast motion creates a transient spike.
        cv2.accumulateWeighted(
            frame_gray_1ch, self._baseline_gray, BASELINE_ALPHA
        )

        return zone_delta

    # ------------------------------------------------------------------
    # Thread entry point
    # ------------------------------------------------------------------
    def run(self) -> None:
        """Open stream, launch FrameGrabber, run throttled processing loop."""
        cap = cv2.VideoCapture(self.url)
        if not cap.isOpened():
            self.root.after(
                0, self.on_stream_error,
                "Cannot open stream.\nCheck the URL and network connection.",
            )
            return

        # Launch the FrameGrabber sub-thread to continuously drain the buffer
        grabber = FrameGrabber(cap, self._stop_event)
        grabber.start()

        try:
            while not self._stop_event.is_set():
                # ── Check grabber health ──────────────────────────────
                if grabber.error is not None:
                    self.root.after(0, self.on_stream_error, grabber.error)
                    break

                # ── Get newest frame from the shared slot ─────────────
                raw_frame = grabber.get_latest()
                if raw_frame is None:
                    # Grabber hasn't produced its first frame yet
                    time.sleep(0.01)
                    continue

                # ── Resize to processing resolution ───────────────────
                frame_color: np.ndarray = cv2.resize(
                    raw_frame, (FRAME_W, FRAME_H), interpolation=cv2.INTER_LINEAR
                )

                # ── Snapshot cached masks (Fix 2: no per-frame rebuild) ─
                with self.canvas.mask_lock:
                    mask: np.ndarray = self.canvas.cached_mask
                    mask_inv: np.ndarray = self.canvas.cached_mask_inv

                # ── Grayscale layer (same 3-channel shape as color) ───
                gray_1ch: np.ndarray = cv2.cvtColor(frame_color, cv2.COLOR_BGR2GRAY)
                frame_gray: np.ndarray = cv2.cvtColor(gray_1ch, cv2.COLOR_GRAY2BGR)

                # ── Hybrid frame composition (Fix 3: cv2 ops, not np.where) ──
                #
                # np.where(mask==255, frame_color, frame_gray) iterates over
                # ~700 k indices in Python and triggers NumPy micro-allocations.
                #
                # Replacement: two bitwise_and calls zero out the "off" layer
                # in each source, then cv2.add merges the two disjoint layers.
                # Both operations run inside OpenCV's SIMD-optimised C++ loop.
                #
                #   color_zones : active cell pixels in colour, zeros elsewhere
                #   gray_zones  : inactive cell pixels in gray, zeros elsewhere
                #   displayed   : pixel-perfect union with no overlap (disjoint)
                color_zones: np.ndarray = cv2.bitwise_and(frame_color, mask)
                gray_zones: np.ndarray = cv2.bitwise_and(frame_gray, mask_inv)
                displayed_frame: np.ndarray = cv2.add(color_zones, gray_zones)

                # ── Motion detection ───────────────────────────────────
                if self._monitoring.is_set():
                    # If the zone mask was repainted while monitoring is active,
                    # the existing rolling baseline is calibrated to the old zone
                    # geometry and will produce invalid deltas for the new zones.
                    # _baseline_reset is set by GridCanvas._rebuild_mask() to
                    # signal that a clean re-initialisation is required.
                    if self._baseline_reset.is_set():
                        self._baseline_gray = None
                        self._baseline_reset.clear()

                    # Derive the boolean zone selector from the already-locked
                    # mask snapshot taken above — no second lock needed.
                    active_mask_2d: np.ndarray = mask[:, :, 0] == 255

                    # Pass single-channel grayscale to _compute_motion.
                    # Comparing luminance only eliminates false triggers from
                    # JPEG chroma noise and auto-white-balance colour drift.
                    motion_score = self._compute_motion(gray_1ch, active_mask_2d)

                    if motion_score is not None and motion_score > self._threshold_var.get():
                        now = time.monotonic()
                        if now - self._last_notification_time > NOTIFICATION_COOLDOWN:
                            self._last_notification_time = now
                            self.root.after(0, self.on_motion)

                # ── Push frame to GUI thread ───────────────────────────
                self.root.after(0, self.canvas.update_frame, displayed_frame)

                # ── Throttle Worker to ~20 FPS ────────────────────────
                # The Grabber continues running at full camera FPS while
                # this thread sleeps, so the buffer stays drained.
                time.sleep(WORKER_SLEEP)

        except Exception as exc:  # noqa: BLE001
            self.root.after(0, self.on_stream_error, f"Unexpected error:\n{exc}")
        finally:
            self._stop_event.set()   # ensure grabber exits too
            grabber.join(timeout=2)
            cap.release()


# ──────────────────────────────────────────────────────────────
# Main Application Window
# ──────────────────────────────────────────────────────────────
class MotionMonitorApp(ctk.CTk):
    """
    Root application window.

    Layout
    ------
    ┌─────────────┬──────────────────────────────────┐
    │  Left       │                                  │
    │  Sidebar    │   GridCanvas  640 × 360          │
    │  (controls) │                                  │
    └─────────────┴──────────────────────────────────┘
    """

    def __init__(self) -> None:
        super().__init__()
        self.title("IP Webcam Motion Monitor")
        self.resizable(False, False)
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # Worker reference
        self._worker: CameraWorker | None = None
        self._monitoring_active: bool = False

        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        # ── Root grid ────────────────────────────────────────────────
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ── Left sidebar ─────────────────────────────────────────────
        sidebar = ctk.CTkFrame(self, width=220, corner_radius=0, fg_color="#0f0f1a")
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_rowconfigure(10, weight=1)  # pushes items to top

        # App title
        ctk.CTkLabel(
            sidebar,
            text="🎥 Motion Monitor",
            font=ctk.CTkFont(family="Courier New", size=15, weight="bold"),
            text_color="#00e5ff",
        ).grid(row=0, column=0, padx=16, pady=(20, 4), sticky="w")

        ctk.CTkLabel(
            sidebar,
            text="IP Webcam Edition",
            font=ctk.CTkFont(size=10),
            text_color="#555577",
        ).grid(row=1, column=0, padx=16, pady=(0, 16), sticky="w")

        # Separator label
        self._section_label(sidebar, "STREAM SOURCE", row=2)

        # URL entry
        ctk.CTkLabel(sidebar, text="Camera URL", font=ctk.CTkFont(size=11)).grid(
            row=3, column=0, padx=16, pady=(4, 2), sticky="w"
        )
        self._url_var = tk.StringVar(value="http://192.168.1.100:8080/video")
        self._url_entry = ctk.CTkEntry(
            sidebar,
            textvariable=self._url_var,
            width=188,
            placeholder_text="http://x.x.x.x:8080/video",
            font=ctk.CTkFont(size=11),
        )
        self._url_entry.grid(row=4, column=0, padx=16, pady=(0, 8), sticky="w")

        # Connect button
        self._connect_btn = ctk.CTkButton(
            sidebar,
            text="Connect Camera",
            command=self._on_connect,
            width=188,
            fg_color="#1a3a5c",
            hover_color="#1e5080",
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self._connect_btn.grid(row=5, column=0, padx=16, pady=(0, 16), sticky="w")

        # Separator
        self._section_label(sidebar, "MONITORING", row=6)

        # Start / Stop toggle
        self._monitor_btn = ctk.CTkButton(
            sidebar,
            text="▶  Start Monitoring",
            command=self._on_toggle_monitoring,
            width=188,
            state="disabled",
            fg_color="#1a4a2a",
            hover_color="#1e6030",
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self._monitor_btn.grid(row=7, column=0, padx=16, pady=(4, 8), sticky="w")

        # Clear Grid button
        self._clear_btn = ctk.CTkButton(
            sidebar,
            text="✕  Clear Grid",
            command=self._on_clear_grid,
            width=188,
            fg_color="#3a1a1a",
            hover_color="#5a2020",
            font=ctk.CTkFont(size=12),
        )
        self._clear_btn.grid(row=8, column=0, padx=16, pady=(0, 8), sticky="w")

        # Threshold control
        self._section_label(sidebar, "SENSITIVITY", row=9)

        ctk.CTkLabel(
            sidebar,
            text="Motion Threshold",
            font=ctk.CTkFont(size=11),
        ).grid(row=10, column=0, padx=16, pady=(4, 0), sticky="w")

        self._threshold_var = tk.DoubleVar(value=MOTION_THRESHOLD)
        self._threshold_slider = ctk.CTkSlider(
            sidebar,
            from_=2,
            to=60,
            variable=self._threshold_var,
            width=188,
            button_color="#00e5ff",
            button_hover_color="#00b8cc",
        )
        self._threshold_slider.grid(row=11, column=0, padx=16, pady=(4, 2), sticky="w")

        self._threshold_label = ctk.CTkLabel(
            sidebar,
            textvariable=tk.StringVar(value="15"),
            font=ctk.CTkFont(size=10),
            text_color="#00e5ff",
        )
        self._threshold_label.grid(row=12, column=0, padx=16, pady=(0, 8), sticky="w")
        self._threshold_var.trace_add("write", self._on_threshold_change)

        # Status bar at bottom of sidebar
        self._status_var = tk.StringVar(value="◉  Disconnected")
        self._status_label = ctk.CTkLabel(
            sidebar,
            textvariable=self._status_var,
            font=ctk.CTkFont(size=10),
            text_color="#ff4444",
        )
        self._status_label.grid(row=20, column=0, padx=16, pady=(0, 20), sticky="sw")
        sidebar.grid_rowconfigure(20, weight=1)

        # Hint label
        ctk.CTkLabel(
            sidebar,
            text="Click/drag on video\nto paint monitor zones",
            font=ctk.CTkFont(size=9),
            text_color="#444466",
            justify="left",
        ).grid(row=13, column=0, padx=16, pady=(16, 0), sticky="w")

        # ── Center video canvas frame ─────────────────────────────────
        center = ctk.CTkFrame(self, fg_color="#07070f", corner_radius=0)
        center.grid(row=0, column=1, sticky="nsew")

        # Embed the interactive grid canvas
        self.grid_canvas = GridCanvas(center)
        self.grid_canvas.pack(padx=12, pady=12)

    def _section_label(self, parent: ctk.CTkFrame, text: str, row: int) -> None:
        ctk.CTkLabel(
            parent,
            text=text,
            font=ctk.CTkFont(size=9, weight="bold"),
            text_color="#334455",
        ).grid(row=row, column=0, padx=16, pady=(8, 0), sticky="w")

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------
    def _on_connect(self) -> None:
        """
        Stop any existing worker, parse the URL, and launch a new CameraWorker.
        Performs lightweight URL validation before attempting a connection.
        """
        url = self._url_var.get().strip()
        if not url:
            messagebox.showerror("Invalid URL", "Please enter a valid IP Webcam stream URL.")
            return

        # Tear down existing worker if running
        self._disconnect()

        self._set_status("◉  Connecting…", "#ffaa00")
        self._connect_btn.configure(state="disabled")

        # Start the worker thread
        self._worker = CameraWorker(
            url=url,
            root=self,
            canvas=self.grid_canvas,
            on_stream_error=self._on_stream_error,
            on_motion=self._on_motion_detected,
            threshold_var=self._threshold_var,
        )
        self._worker.start()

        # Wire the canvas mask-change hook so that repainting zones while
        # monitoring is active forces a clean baseline recapture in the Worker.
        self.grid_canvas.on_mask_change = self._worker._baseline_reset.set

        self._set_status("◉  Connected", "#00e566")
        self._connect_btn.configure(state="normal", text="Reconnect")
        self._monitor_btn.configure(state="normal")

    def _disconnect(self) -> None:
        """Gracefully stop the background worker if active."""
        if self._worker is not None and self._worker.is_alive():
            if self._monitoring_active:
                self._worker.stop_monitoring()
            self._worker.stop()
            self._worker = None
        self.grid_canvas.on_mask_change = None   # sever hook to dead worker
        self._monitoring_active = False
        self._monitor_btn.configure(
            text="▶  Start Monitoring",
            fg_color="#1a4a2a",
            hover_color="#1e6030",
            state="disabled",
        )

    def _on_toggle_monitoring(self) -> None:
        """Toggle between monitoring active and inactive states."""
        if self._worker is None:
            return

        if not self._monitoring_active:
            # Ensure at least one cell is active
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
            self._worker.stop_monitoring()
            self._monitor_btn.configure(
                text="▶  Start Monitoring",
                fg_color="#1a4a2a",
                hover_color="#1e6030",
            )
            self._set_status("◉  Connected", "#00e566")

    def _on_clear_grid(self) -> None:
        """Deactivate all grid cells and signal the Worker to reset its baseline."""
        self.grid_canvas.clear_grid()   # internally calls _rebuild_mask → on_mask_change

    def _on_threshold_change(self, *_) -> None:
        """Sync the threshold slider value to the display label."""
        val = round(self._threshold_var.get(), 1)
        self._threshold_label.configure(text=f"{val}")

    # ------------------------------------------------------------------
    # Callbacks from worker thread (scheduled via root.after → GUI thread)
    # ------------------------------------------------------------------
    def _on_stream_error(self, message: str) -> None:
        """Handle stream loss / connection errors gracefully."""
        self._disconnect()
        self._set_status("◉  Disconnected", "#ff4444")
        self._connect_btn.configure(state="normal", text="Connect Camera")
        messagebox.showerror("Stream Error", message)

    def _on_motion_detected(self) -> None:
        """Trigger a native desktop notification for a motion event."""
        threshold = self._threshold_var.get()
        # Re-validate threshold at notification time (slider may have moved)
        # This is a no-op guard; actual threshold gating is in the worker.
        try:
            notification.notify(
                title="Motion Detected",
                message="Movement detected in monitored zone!",
                app_name="IP Webcam Motion Monitor",
                timeout=5,
            )
        except Exception:  # noqa: BLE001
            # plyer may fail silently on some Linux DEs; acceptable fallback
            pass

        # Visual flash on the status label
        self._set_status("⚠  MOTION DETECTED", "#ff2200")
        self.after(2000, lambda: self._set_status("◉  Monitoring Active", "#00e5ff"))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _set_status(self, text: str, color: str) -> None:
        self._status_var.set(text)
        self._status_label.configure(text_color=color)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def on_closing(self) -> None:
        """Clean up the worker thread before destroying the window."""
        self._disconnect()
        self.destroy()


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────
def main() -> None:
    app = MotionMonitorApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()


if __name__ == "__main__":
    main()