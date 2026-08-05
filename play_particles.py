"""Interactive playback of a dam-break run: particles as tiny shaded spheres.

    python play_particles.py                          # outputs/dambreak_T2
    python play_particles.py outputs/dambreak_T2
    python play_particles.py <dir> --stride 4 --fps 30      # every 4th particle
    python play_particles.py <dir> --frame-stride 10        # every 10th frame

Drag the slider to scrub, or:
    space = play/pause,  left/right = step,  r = reset view,  q = quit
    mouse = orbit,  wheel = zoom,  shift+drag = pan
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import vispy

vispy.use("pyside6")
from PySide6 import QtCore, QtWidgets  # noqa: E402
from vispy import scene  # noqa: E402
from vispy.color import get_colormap  # noqa: E402


class Player(QtWidgets.QMainWindow):
    def __init__(self, out: Path, stride: int, fps: int, vmax: float | None,
                 size_scale: float = 1.6, frame_stride: int = 1):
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
        self.setWindowTitle(f"particles — {out.name}")

        self.canvas = scene.SceneCanvas(keys=None, bgcolor="#0d0f13", show=False)
        view = self.canvas.central_widget.add_view()
        # up="+y": gravity is -Y in the solver, but vispy's TurntableCamera
        # defaults to up="+z", which lays the container on its side.
        view.camera = scene.cameras.TurntableCamera(
            fov=45, distance=1.9 * float(np.max(self.hi - self.lo)),
            elevation=18, azimuth=130, up="+y",
            center=tuple(0.5 * (self.lo + self.hi)),
        )
        self.view = view
        self.home = view.camera.get_state()

        c = np.array([[self.lo[0], self.lo[1], self.lo[2]], [self.hi[0], self.lo[1], self.lo[2]],
                      [self.hi[0], self.hi[1], self.lo[2]], [self.lo[0], self.hi[1], self.lo[2]],
                      [self.lo[0], self.lo[1], self.hi[2]], [self.hi[0], self.lo[1], self.hi[2]],
                      [self.hi[0], self.hi[1], self.hi[2]], [self.lo[0], self.hi[1], self.hi[2]]])
        e = [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7]
        scene.visuals.Line(pos=c[e], connect="segments", color=(1, 1, 1, 0.2),
                           parent=view.scene)

        # spherical=True shades each marker as a real sphere; scaling="scene"
        # sizes it in world units so it stays physically sized while zooming.
        self.pts = scene.visuals.Markers(parent=view.scene, scaling="scene",
                                         spherical=True)
        self.cmap = get_colormap("cool")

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
        self.resize(1280, 860)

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
        self.label.setText(
            f"frame {self.index + 1:>4}/{len(self.paths)}"
            f"{f' (of {self.n_available} every {self.frame_stride})' if self.frame_stride > 1 else ''}"
            f"   t={float(s['time']):6.3f}s   "
            f"N={len(p):,}   max|v|={v.max():.2f} m/s"
            f"{'' if self.playing else '   [paused]'}"
        )
        self.canvas.update()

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
    ap.add_argument("--stride", type=int, default=1,
                    help="spatial: draw every Nth particle within a frame")
    ap.add_argument("--frame-stride", type=int, default=1,
                    help="temporal: load every Nth snapshot (skips frames)")
    ap.add_argument("--fps", type=int, default=4)
    ap.add_argument("--vmax", type=float, default=None, help="speed for the top colour")
    ap.add_argument("--size-scale", type=float, default=1.6,
                    help="sphere diameter as a multiple of the true particle "
                         "diameter (1.0 = physically exact, but leaves visible "
                         "gaps because only the packed core is opaque)")
    a = ap.parse_args()

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = Player(Path(a.output_dir), a.stride, a.fps, a.vmax, a.size_scale,
               a.frame_stride)
    w.show()
    print(f"{len(w.paths)} frames — slider to scrub, space=play/pause, arrows=step, r=reset, q=quit")
    app.exec()


if __name__ == "__main__":
    main()
