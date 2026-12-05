"""Interactive playback of a dam-break run: particles as tiny shaded spheres.

    python play_particles.py                          # outputs/dambreak_T2
    python play_particles.py outputs/dambreak_T2
    python play_particles.py <dir> --stride 4 --fps 30      # every 4th particle
    python play_particles.py <dir> --frame-stride 10        # every 10th frame

Record instead of playing (needs ffmpeg on PATH):

    python play_particles.py <dir> --save-video out.mp4
    python play_particles.py <dir> --save-video out.mp4 --time-range 180 200

Drag the slider to scrub, or:
    space = play/pause,  left/right = step,  r = reset view,  q = quit
    mouse = orbit,  wheel = zoom,  shift+drag = pan
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import vispy

vispy.use("pyside6")
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402
from vispy import scene  # noqa: E402
from vispy.color import get_colormap  # noqa: E402


class Player(QtWidgets.QMainWindow):
    def __init__(self, out: Path, stride: int, fps: int, vmax: float | None,
                 size_scale: float = 1.6, frame_stride: int = 1,
                 up: str = "+y", show_boundary: bool = False,
                 elevation: float = 10.0, azimuth: float = 75.0,
                 distance_scale: float = 1.9, track: bool = False):
        super().__init__()
        self.paths = sorted(glob.glob(str(out / "snapshot_*.npz")))
        if not self.paths:
            raise SystemExit(f"no snapshot_*.npz in {out}")
        # Temporal decimation, independent of the per-particle `stride`. A
        # save-every-step run is thousands of frames; keeping them all makes the
        # slider useless at one frame per pixel and stalls playback on IO.
        self.n_available = len(self.paths)
        self.frame_stride = max(1, frame_stride)
        self.paths = self.paths[:: self.frame_stride]
        cfg_file = out / "config.json"
        cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
        self.lo = np.asarray(cfg.get("domain_min", [0, 0, 0]), float)
        self.hi = np.asarray(cfg.get("domain_max", [1, 1, 1]), float)
        self.diameter = float(cfg.get("particle_diameter", 0.01))
        self.stride = max(1, stride)
        self.vmax = vmax
        self.size_scale = size_scale
        self.index = 0
        self.playing = True
        self._times: np.ndarray | None = None
        self.setWindowTitle(f"particles — {out.name}")

        self.canvas = scene.SceneCanvas(keys=None, bgcolor="#ffffff", show=False)
        view = self.canvas.central_widget.add_view()
        # up="+y": gravity is -Y in the solver, but vispy's TurntableCamera
        # defaults to up="+z", which lays the container on its side.
        # Tracking reframes on the particles every step, so the camera
        # distance has to come from how big *they* are, not from the domain:
        # a scene where the fluid travels a hundred metres has a domain two
        # orders of magnitude larger than the thing being looked at.
        self.track = track
        span = float(np.max(self.hi - self.lo))
        if track:
            first = np.load(sorted(glob.glob(str(out / "snapshot_*.npz")))[0])
            extent = np.ptp(first["positions"], axis=0)
            span = float(np.max(extent)) or span
        view.camera = scene.cameras.TurntableCamera(
            fov=38,
            distance=distance_scale * span,
            elevation=elevation, azimuth=azimuth, up=up,
            center=tuple(0.5 * (self.lo + self.hi)),
        )
        self.view = view
        self.home = view.camera.get_state()

        c = np.array([[self.lo[0], self.lo[1], self.lo[2]], [self.hi[0], self.lo[1], self.lo[2]],
                      [self.hi[0], self.hi[1], self.lo[2]], [self.lo[0], self.hi[1], self.lo[2]],
                      [self.lo[0], self.lo[1], self.hi[2]], [self.hi[0], self.lo[1], self.hi[2]],
                      [self.hi[0], self.hi[1], self.hi[2]], [self.lo[0], self.hi[1], self.hi[2]]])
        e = [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7]
        scene.visuals.Line(pos=c[e], connect="segments", color=(1, 1, 1, 0.5),
                           parent=view.scene)

        # spherical=True shades each marker as a real sphere; scaling="scene"
        # sizes it in world units so it stays physically sized while zooming.
        # Boundary samples first, so the fluid draws over them. They never
        # move, so this is set once rather than per frame. Drawn flat grey and
        # a little smaller than the fluid: the wall should read as a surface
        # the fluid sits on, not compete with it for attention.
        boundary_file = out / "boundary.npz"
        if show_boundary and boundary_file.exists():
            b = np.load(boundary_file)["positions"]
            scene.visuals.Markers(
                parent=view.scene, scaling="scene", spherical=True,
                pos=b, face_color=(0.62, 0.64, 0.68, 1.0), edge_width=0,
                size=float(b.dtype.type(self.diameter)) * 0.8 * self.size_scale,
            )
            self.n_boundary = len(b)
        else:
            if show_boundary:
                print(f"no boundary.npz in {out}; drawing fluid only")
            self.n_boundary = 0

        self.pts = scene.visuals.Markers(parent=view.scene, scaling="scene",
                                         spherical=True)
        self.cmap = get_colormap("turbo")

        self.btn = QtWidgets.QPushButton("Pause")
        self.btn.setFixedWidth(72)
        self.btn.clicked.connect(self.toggle)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, len(self.paths) - 1)
        self.slider.valueChanged.connect(self.seek)
        self.label = QtWidgets.QLabel()
        self.label.setStyleSheet("color:#c8ccd4;font-family:monospace")

        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(self.btn)
        bar.addWidget(self.slider, 1)
        root = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(root)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(self.canvas.native, 1)
        lay.addLayout(bar)
        lay.addWidget(self.label)
        self.setCentralWidget(root)
        self.resize(1100, 860)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.advance)
        self.timer.start(int(1000 / max(fps, 1)))
        self.draw()

    def draw(self) -> None:
        s = np.load(self.paths[self.index])
        p = s["positions"][::self.stride]
        v = np.linalg.norm(s["velocities"][::self.stride], axis=1)
        top = self.vmax or max(float(np.percentile(v, 99)), 1e-3)
        self.pts.set_data(p, face_color=self.cmap.map(np.clip(v / top, 0, 1)),
                          size=self.diameter * self.size_scale, edge_width=0)
        if self.track:
            # Orbit about the particles rather than a fixed point, so they stay
            # framed while they travel. Only the centre moves; the user's own
            # orbit, zoom and pan are all preserved.
            self.view.camera.center = tuple(p.mean(axis=0))
        self.label.setText(
            f"frame {self.index + 1:>4}/{len(self.paths)}"
            f"{f' (of {self.n_available} every {self.frame_stride})' if self.frame_stride > 1 else ''}"
            f"   t={float(s['time']):6.3f}s   "
            f"N={len(p):,}"
            f"{f' (+{self.n_boundary:,} boundary)' if self.n_boundary else ''}"
            f"   max|v|={v.max():.2f} m/s"
            f"{'' if self.playing else '   [paused]'}"
        )
        self.canvas.update()

    def frame_times(self) -> np.ndarray:
        """Simulation time of every loaded frame.

        npz members decompress lazily, so this reads only the time array out of
        each file rather than the positions.
        """
        if self._times is None:
            self._times = np.array(
                [float(np.load(p)["time"]) for p in self.paths]
            )
        return self._times

    def grab_frame(self) -> np.ndarray:
        """The widget's own colour buffer as an (h, w, 3) uint8 RGB array."""
        # repaint() draws synchronously; update() only queues a paint event,
        # which would let the grab race ahead and capture the previous frame.
        self.canvas.native.repaint()
        image = self.canvas.native.grabFramebuffer().convertToFormat(
            QtGui.QImage.Format_RGB888
        )
        buffer = np.frombuffer(image.constBits(), dtype=np.uint8)
        # Qt pads each row to a 4-byte boundary, so index by bytesPerLine
        # rather than assuming the rows are contiguous.
        return buffer.reshape(image.height(), image.bytesPerLine() // 3, 3)[
            :, : image.width()
        ]

    def export_video(self, path: Path, span: tuple[float, float] | None,
                     fps: int) -> None:
        """Render frames within a simulation-time span to a video file.

        Frames are piped to ffmpeg as raw RGB rather than going through an
        encoder library, so this needs no extra Python dependency -- but it
        does need ffmpeg on PATH.

        Frames come from grabFramebuffer() on the live widget, not from
        canvas.render(). render() re-draws into a fresh FBO of its own, which
        does not reproduce the on-screen result for spherical markers -- every
        sphere picks up a bright rim and the field turns into white netting.
        Grabbing the widget's own buffer records exactly what is displayed.
        """
        if shutil.which("ffmpeg") is None:
            raise SystemExit("ffmpeg not found on PATH; cannot write video")

        times = self.frame_times()
        if span is None:
            frames = np.arange(len(self.paths))
        else:
            start, stop = span
            (frames,) = np.nonzero((times >= start) & (times <= stop))
        if len(frames) == 0:
            raise SystemExit(
                f"no frames in t = {span[0]:g}..{span[1]:g}; "
                f"available range is {times[0]:g}..{times[-1]:g}"
            )

        # h264 with yuv420p needs even dimensions, so the odd row/column is
        # cropped rather than letting ffmpeg fail on an odd size.
        self.index = int(frames[0])
        self.draw()
        height, width = self.grab_frame().shape[:2]
        width -= width % 2
        height -= height % 2

        print(f"encoding {len(frames)} frames "
              f"(t = {times[frames[0]]:g}..{times[frames[-1]]:g}) "
              f"at {width}x{height}, {fps} fps -> {path}")
        encoder = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
             "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
             str(path)],
            stdin=subprocess.PIPE,
        )
        try:
            for count, frame in enumerate(frames, start=1):
                self.index = int(frame)
                self.draw()
                image = self.grab_frame()[:height, :width]
                encoder.stdin.write(np.ascontiguousarray(image).tobytes())
                if count % 100 == 0:
                    print(f"  {count}/{len(frames)}", flush=True)
        finally:
            encoder.stdin.close()
            encoder.wait()
        if encoder.returncode != 0:
            raise SystemExit(f"ffmpeg exited with {encoder.returncode}")
        print(f"wrote {path}")

    def seek(self, i: int) -> None:
        self.index = int(i)
        self.draw()

    def toggle(self) -> None:
        self.playing = not self.playing
        self.btn.setText("Pause" if self.playing else "Play")
        self.draw()

    def advance(self) -> None:
        if self.playing:
            self.slider.setValue((self.index + 1) % len(self.paths))

    def keyPressEvent(self, ev) -> None:
        k = ev.key()
        if k == QtCore.Qt.Key_Space:
            self.toggle()
        elif k == QtCore.Qt.Key_Right:
            self.playing = False; self.btn.setText("Play")
            self.slider.setValue(min(self.index + 1, len(self.paths) - 1))
        elif k == QtCore.Qt.Key_Left:
            self.playing = False; self.btn.setText("Play")
            self.slider.setValue(max(self.index - 1, 0))
        elif k == QtCore.Qt.Key_R:
            self.view.camera.set_state(self.home)
        elif k in (QtCore.Qt.Key_Q, QtCore.Qt.Key_Escape):
            self.close()
        else:
            super().keyPressEvent(ev)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("output_dir", nargs="?", default="outputs/dambreak_T2")
    ap.add_argument("--track", action="store_true",
                    help="keep the camera centred on the particles as they move")
    ap.add_argument("--elevation", type=float, default=10.0,
                    help="camera elevation; a near-horizontal default looks "
                         "along a tilted plane edge-on")
    ap.add_argument("--azimuth", type=float, default=75.0)
    ap.add_argument("--distance-scale", type=float, default=1.9)
    ap.add_argument("--boundary", action="store_true",
                    help="draw the static boundary samples from boundary.npz")
    ap.add_argument("--up", default="+y", choices=("+x", "+y", "+z"),
                    help="world axis pointing up. The dam break runs under "
                         "gravity along -y, but a scene spinning about z wants "
                         "+z or its rotation axis lies sideways.")
    ap.add_argument("--stride", type=int, default=1,
                    help="spatial: draw every Nth particle within a frame")
    ap.add_argument("--frame-stride", type=int, default=1,
                    help="temporal: load every Nth snapshot (skips frames)")
    ap.add_argument("--fps", type=int, default=4)
    ap.add_argument("--vmax", type=float, default=None, help="speed for the top colour")
    ap.add_argument("--size-scale", type=float, default=3.5,
                    help="sphere diameter as a multiple of the true particle "
                         "diameter (1.0 = physically exact, but leaves visible "
                         "gaps because only the packed core is opaque)")
    ap.add_argument("--save-video", type=Path, metavar="PATH",
                    help="render to a video file and exit instead of playing")
    ap.add_argument("--time-range", type=float, nargs=2,
                    metavar=("START", "STOP"),
                    help="simulation-time span to record (default: all frames)")
    ap.add_argument("--video-fps", type=int, default=30,
                    help="playback rate of the written video")
    ap.add_argument("--video-size", type=int, nargs=2, default=(1280, 860),
                    metavar=("W", "H"), help="window size used while recording")
    a = ap.parse_args()

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = Player(Path(a.output_dir), a.stride, a.fps, a.vmax, a.size_scale,
               a.frame_stride, a.up, a.boundary,
               a.elevation, a.azimuth, a.distance_scale, a.track)

    if a.save_video:
        # The canvas needs a realized GL context before render() returns
        # anything, so the window is shown and the event loop pumped once even
        # though playback never starts.
        w.resize(*a.video_size)
        w.show()
        app.processEvents()
        w.timer.stop()
        w.playing = False
        w.export_video(a.save_video, a.time_range, a.video_fps)
        return

    w.show()
    print(f"{len(w.paths)} frames — slider to scrub, space=play/pause, arrows=step, r=reset, q=quit")
    app.exec()


if __name__ == "__main__":
    main()
