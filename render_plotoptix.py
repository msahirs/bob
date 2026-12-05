from __future__ import annotations

"""PlotOptiX water renderer from particle data.

The liquid bulk is reconstructed into one smooth triangle surface from particle
positions, while diffuse spray / foam / bubbles stay as particles. PlotOptiX
does not expose a native SPH fluid surface primitive, so this is the minimal
representation that gives coherent refraction instead of a cloud of beads.
"""

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

_PLOTOPTIX_WORKER_ENV = "PLOTOPTIX_INTERNAL_WORKER"
_PLOTOPTIX_SUCCESS_MARKER_ENV = "PLOTOPTIX_SUCCESS_MARKER"

# Keep the ray-traced renderer on the same visual palette as render_vispy.py.
# PlotOptiX applies these RGB values as primitive colours, while each material
# below supplies the physical response appropriate to that particle type.
VISPY_WATER_SHALLOW = (0.64, 0.84, 1.02)
VISPY_WATER_DEEP = (0.34, 0.56, 0.72)

VISPY_SPRAY = (1.00, 1.00, 1.00)
VISPY_FOAM = (1.00, 1.00, 1.00)
VISPY_BUBBLES = (0.80, 0.88, 0.95)


@dataclass(slots=True)
class PlotOptiXRenderOptions:
    width: int = 1600
    height: int = 900
    fps: int = 30
    stride: int = 1
    max_frames: int = 0
    accum_frames: int = 16
    # Samples per raytracing launch. Smaller launches keep each one under the
    # GPU driver watchdog on heavy frames; the accumulated result is identical.
    accum_step: int = 10
    use_denoiser: bool = True
    # 0 means denoiser-only output. Retaining even a small fraction of the raw
    # HDR buffer leaves the isolated high-energy samples (fireflies) visible.
    denoiser_blend: float = 0.0
    path_segment_range: tuple[int, int] = (18, 40)
    # This grid resolves the simulation particle spacing. Keep it as the
    # production default; use --surface-dims only for an explicitly requested
    # diagnostic override.
    surface_dims: tuple[int, int, int] = (280, 160, 160)
    surface_splat_scale: float = 3
    # Field blur and mesh-smoothing iterations were raised from 1.4 / 12 to
    # 2.0 / 40 to remove per-particle crinkle on the reconstructed surface. That
    # crinkle sits in the sparse fringe of the density field and reshuffles
    # every frame, which read as the water "flickering" / boiling in motion even
    # when the bulk is nearly still. Larger values smooth the surface spatially
    # without touching the separate foam/spray particle geometry.
    surface_sigma: float = 2.2
    surface_iso_ratio: float = 0.22
    surface_iso_floor: float = 0.03
    surface_iso_peak_blend: float = 0.16
    field_diffusion_iterations: int = 0
    field_diffusion_factor: float = 0.16
    field_diffusion_threshold: float = 1.4
    laplacian_iterations: int = 40  # raised from 12; see surface_sigma note above
    laplacian_relaxation: float = 0.2
    decimate_reduction: float = 0.00
    water_attenuation: tuple[float, float, float] = VISPY_WATER_SHALLOW
    spray_radius_scale: float = 0.38*1.25
    foam_radius_scale: float = 0.32*1.25
    bubble_radius_scale: float = 0.24*1.25


@dataclass(slots=True)
class MeshData:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray | None
    colors: np.ndarray | None = None


@dataclass(slots=True)
class CameraStateLite:
    position: tuple[float, float, float]
    focal_point: tuple[float, float, float]
    view_up: tuple[float, float, float]

    @classmethod
    def from_json(cls, path: Path) -> "CameraStateLite":
        data = json.loads(path.read_text())
        return cls(
            position=tuple(float(v) for v in data["position"]),
            focal_point=tuple(float(v) for v in data["focal_point"]),
            view_up=tuple(float(v) for v in data["view_up"]),
        )


@dataclass(slots=True)
class FluidConfigLite:
    domain_min: np.ndarray
    domain_max: np.ndarray
    particle_diameter: float

    @property
    def particle_radius(self) -> float:
        return 0.5 * self.particle_diameter

    @classmethod
    def from_json(cls, path: Path) -> "FluidConfigLite":
        data = json.loads(path.read_text())
        return cls(
            domain_min=np.asarray(data["domain_min"], dtype=np.float32),
            domain_max=np.asarray(data["domain_max"], dtype=np.float32),
            particle_diameter=float(data["particle_diameter"]),
        )


@dataclass(slots=True)
class FluidFrameLite:
    step: int
    positions: np.ndarray


@dataclass(slots=True)
class DiffuseStateLite:
    positions: np.ndarray
    kinds: np.ndarray
    ids: np.ndarray


def _load_frame_by_step_lite(input_dir: Path, step: int) -> FluidFrameLite:
    path = input_dir / f"snapshot_{step:05d}.npz"
    if not path.exists():
        path = input_dir / "data" / f"snapshot_{step:05d}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Snapshot not found: {path}")
    return _load_frame_path_lite(path)


def _load_frame_path_lite(path: Path) -> FluidFrameLite:
    with np.load(path) as data:
        return FluidFrameLite(
            step=int(data["step"]),
            positions=data["positions"].astype(np.float32),
        )


def _empty_diffuse_state() -> DiffuseStateLite:
    return DiffuseStateLite(
        positions=np.empty((0, 3), dtype=np.float32),
        kinds=np.empty((0,), dtype=np.uint8),
        ids=np.empty((0,), dtype=np.uint32),
    )


def _is_cuda_device_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return (
        "cuda" in message and "device" in message
        or "no cuda-capable device" in message
        or "cuda_error_no_device" in message
    )


def _make_cuda_import_error(exc: BaseException) -> ImportError:
    err = ImportError(
        "PlotOptiX could not start because no CUDA-capable device was detected. "
        "Check that the NVIDIA driver is installed and that this process can see the discrete GPU."
    )
    err.__cause__ = exc
    return err


def _import_plotoptix():
    try:
        from plotoptix import NpOptiX
    except Exception as exc:
        if _is_cuda_device_error(exc):
            raise _make_cuda_import_error(exc)
        raise
    return NpOptiX


def _require_plotoptix_scene(rt: object) -> None:
    if getattr(rt, "_is_scene_created", False):
        return
    raise _make_cuda_import_error(
        RuntimeError("PlotOptiX scene initialization failed before a usable CUDA device became available.")
    )


def encode_mp4(frame_dir: Path, output_path: Path, fps: int) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frame_dir / "frame_%05d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "17",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def make_environment_map(width: int = 512, height: int = 256) -> np.ndarray:
    """Bright studio sky used both as backdrop and as the source that the water
    refracts/reflects. A high, hard, bright band near the top gives the surface
    something intense to bend toward the floor so caustics can actually form,
    while the lower hemisphere stays comparatively dark for contrast."""
    u = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]

    top = np.array([0.32, 0.34, 0.40], dtype=np.float32)
    bottom = np.array([0.18, 0.20, 0.25], dtype=np.float32)
    env = bottom[None, None, :] * (1.0 - v[..., None]) + top[None, None, :] * v[..., None]
    env = np.repeat(env, width, axis=1)

    def add_panel(cx: float, cy: float, sx: float, sy: float, color: tuple[float, float, float], strength: float) -> None:
        du = np.minimum(np.abs(u - cx), 1.0 - np.abs(u - cx))
        dv = np.abs(v - cy)
        panel = np.exp(-0.5 * ((du / sx) ** 2 + (dv / sy) ** 2)).astype(np.float32)
        env[:] += strength * panel[..., None] * np.asarray(color, dtype=np.float32)

    add_panel(0.70, 0.18, 0.028, 0.08, (1.0, 0.99, 0.97), 0.38)
    add_panel(0.53, 0.14, 0.040, 0.055, (1.0, 1.0, 1.0), 0.26)
    add_panel(0.18, 0.32, 0.055, 0.10, (0.92, 0.96, 1.0), 0.05)

    rgba = np.ones((height, width, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(env, 0.0, 6.0)
    return rgba


def make_foam_sprite(size: int = 32) -> np.ndarray:
    """Soft alpha mask for flat foam-film particles."""
    coord = (np.arange(size, dtype=np.float32) + 0.5) / size * 2.0 - 1.0
    x, y = np.meshgrid(coord, coord)
    coverage = np.clip(1.0 - x * x - y * y, 0.0, 1.0) ** 1.7
    sprite = np.ones((size, size, 4), dtype=np.float32)
    sprite[..., 3] = 0.28 * coverage
    return sprite


def make_domain_box_graph(domain_min: np.ndarray, domain_max: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = (float(v) for v in domain_min)
    x1, y1, z1 = (float(v) for v in domain_max)
    vertices = np.asarray(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    edges = np.asarray(
        [
            [0, 1], [1, 2], [2, 3], [3, 0],
            [4, 5], [5, 6], [6, 7], [7, 4],
            [0, 4], [1, 5], [2, 6], [3, 7],
        ],
        dtype=np.int32,
    )
    return vertices, edges


class DensitySurfaceExtractor:
    """Exact-grid particle density reconstruction shared by water and foam.

    Binning all particles into the target grid followed by a separable Gaussian
    convolution is equivalent to splatting a common kernel, but avoids VTK's
    per-particle CPU Gaussian-splat loop. The grid resolution is unchanged.
    """

    def __init__(
        self,
        config: FluidConfig,
        options: PlotOptiXRenderOptions,
        *,
        iso_ratio: float | None = None,
        iso_floor: float | None = None,
        temporal_field_blend: float = 1.0,
        keep_largest_region: bool = True,
        clip_to_domain: bool = True,
        field_sigma: float | None = None,
    ) -> None:
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

        self._vtk = vtk
        self._numpy_to_vtk = numpy_to_vtk
        self._vtk_to_numpy = vtk_to_numpy
        self.config = config
        self.options = options
        self.iso_ratio = options.surface_iso_ratio if iso_ratio is None else iso_ratio
        self.iso_floor = options.surface_iso_floor if iso_floor is None else iso_floor
        self.temporal_field_blend = temporal_field_blend
        self.keep_largest_region = keep_largest_region
        self.field_sigma = options.surface_sigma if field_sigma is None else field_sigma
        self._smoothed_field_peak: float | None = None
        pad = config.particle_diameter * options.surface_splat_scale * 2.0
        base_dims = np.asarray(options.surface_dims, dtype=np.int32)
        base_span = config.domain_max - config.domain_min
        self.model_min = (config.domain_min - pad).astype(np.float32)
        self.model_max = (config.domain_max + pad).astype(np.float32)
        padded_span = self.model_max - self.model_min
        voxel_size = base_span / np.maximum(base_dims - 1, 1)
        padded_dims = np.ceil(padded_span / voxel_size).astype(np.int32) + 1
        self.sample_dims = tuple(int(v) for v in np.maximum(padded_dims, 8))

        self.grid_shape = (self.sample_dims[2], self.sample_dims[1], self.sample_dims[0])
        self._counts = np.zeros(self.grid_shape, dtype=np.float32)
        self._density = np.zeros(self.grid_shape, dtype=np.float32)
        self._previous_density = np.zeros(self.grid_shape, dtype=np.float32)
        self._has_previous_density = False
        self._grid_scale = (np.asarray(self.sample_dims, dtype=np.float32) - 1.0) / (self.model_max - self.model_min)

        # Confine the fluid to the domain on the FIELD rather than on the mesh:
        # voxels outside the domain box are zeroed before contouring, so the
        # isosurface closes itself along the boundary and no mesh clip is
        # needed. vtkClipClosedSurface dominated extraction (88-93% of it) and
        # was wildly variable, because it re-triangulates cap polygons for all
        # six planes. Measured over 8 frames: clip mean 7.90s / max 18.39s vs
        # mask mean 1.26s / max 1.46s -- 6.6s/frame faster and flat. Render time
        # is unaffected (A/B from equal GPU temperature: 66.0s clip vs 66.9s
        # mask), and the mask also yields a genuinely watertight surface, where
        # the clip left 12-15 boundary edges (holes in a refractive volume).
        #
        # Beware when timing this on a thermally throttled laptop GPU: render
        # time drifts by tens of percent with GPU temperature, which can easily
        # be mistaken for an effect of a code change. Always A/B from the same
        # thermal baseline.
        if clip_to_domain:
            axis_coords = [
                np.linspace(float(self.model_min[a]), float(self.model_max[a]), int(self.sample_dims[a]))
                for a in range(3)
            ]
            inside = [
                (axis_coords[a] >= float(config.domain_min[a])) & (axis_coords[a] <= float(config.domain_max[a]))
                for a in range(3)
            ]
            self._domain_mask = (
                inside[2][:, None, None] & inside[1][None, :, None] & inside[0][None, None, :]
            ).astype(np.float32)
        else:
            self._domain_mask = None

        self.image = vtk.vtkImageData()
        self.image.SetDimensions(*self.sample_dims)
        self.image.SetOrigin(*[float(value) for value in self.model_min])
        spacing = (self.model_max - self.model_min) / (np.asarray(self.sample_dims, dtype=np.float32) - 1.0)
        self.image.SetSpacing(*[float(value) for value in spacing])
        self.field_source = vtk.vtkTrivialProducer()
        self.field_source.SetOutput(self.image)

        self.contour = vtk.vtkFlyingEdges3D()
        self.contour.SetInputConnection(self.field_source.GetOutputPort())
        self.contour.SetValue(0, self.iso_floor)

        self.connectivity = vtk.vtkConnectivityFilter()
        self.connectivity.SetInputConnection(self.contour.GetOutputPort())
        if keep_largest_region:
            self.connectivity.SetExtractionModeToLargestRegion()
        else:
            self.connectivity.SetExtractionModeToAllRegions()

        self.triangles = vtk.vtkTriangleFilter()
        self.triangles.SetInputConnection(self.connectivity.GetOutputPort())

        self.clean = vtk.vtkCleanPolyData()
        self.clean.SetInputConnection(self.triangles.GetOutputPort())

        self.laplacian = vtk.vtkSmoothPolyDataFilter()
        self.laplacian.SetInputConnection(self.clean.GetOutputPort())
        self.laplacian.SetNumberOfIterations(options.laplacian_iterations)
        self.laplacian.SetRelaxationFactor(options.laplacian_relaxation)
        self.laplacian.SetConvergence(0.0)
        self.laplacian.BoundarySmoothingOn()
        self.laplacian.FeatureEdgeSmoothingOff()

        # No mesh-space clipping: update_density() has already masked the field
        # to the domain, so the contour comes out closed. See the note above.
        mesh_output = self.laplacian.GetOutputPort()
        self.domain_clip = None
        self.clip_surface = None

        if options.decimate_reduction > 0.0:
            self.decimate = vtk.vtkQuadricDecimation()
            self.decimate.SetInputConnection(mesh_output)
            self.decimate.SetTargetReduction(options.decimate_reduction)
            mesh_output = self.decimate.GetOutputPort()
        else:
            self.decimate = None

        self.normals = vtk.vtkPolyDataNormals()
        self.normals.SetInputConnection(mesh_output)
        self.normals.SetFeatureAngle(80.0)
        self.normals.ConsistencyOn()
        self.normals.SplittingOff()
        self.normals.AutoOrientNormalsOn()

    def update_density(self, points: np.ndarray) -> None:
        points = np.ascontiguousarray(points.astype(np.float32, copy=False))
        grid_points = np.floor((points - self.model_min) * self._grid_scale).astype(np.int32)
        valid = np.all((grid_points >= 0) & (grid_points < np.asarray(self.sample_dims, dtype=np.int32)), axis=1)
        grid_points = grid_points[valid]
        self._counts.fill(0.0)
        # Scatter each particle into its voxel. np.add.at is an unbuffered
        # scatter and is very slow for ~600k points; flattening to a linear
        # index and using np.bincount does the identical accumulation an order
        # of magnitude faster. self._counts has shape (nz, ny, nx), i.e. C order
        # with z the slowest axis, so the linear index matches ravel order.
        flat = (
            (grid_points[:, 2].astype(np.int64) * self._counts.shape[1] + grid_points[:, 1])
            * self._counts.shape[2]
            + grid_points[:, 0]
        )
        counts_flat = np.bincount(flat, minlength=self._counts.size).astype(np.float32)
        self._counts.reshape(-1)[:] = counts_flat
        gaussian_filter(
            self._counts,
            sigma=(self.field_sigma,) * 3,
            output=self._density,
            mode="constant",
            truncate=2.5,
        )
        if self._domain_mask is not None:
            # Zero everything outside the domain box so the isosurface closes
            # along the boundary instead of needing a mesh clip afterwards.
            self._density *= self._domain_mask
        if self._has_previous_density and self.temporal_field_blend < 1.0:
            blend = self.temporal_field_blend
            self._density *= blend
            self._density += (1.0 - blend) * self._previous_density
        self._previous_density[...] = self._density
        self._has_previous_density = True
        peak = max(float(self._density.max()), 1.0e-6)
        if self._smoothed_field_peak is None:
            self._smoothed_field_peak = peak
        else:
            blend = self.options.surface_iso_peak_blend
            self._smoothed_field_peak = blend * peak + (1.0 - blend) * self._smoothed_field_peak

    @property
    def smoothed_peak(self) -> float:
        if self._smoothed_field_peak is None:
            raise RuntimeError("Density peak is unavailable before the first update.")
        return self._smoothed_field_peak

    def sample_density(self, points: np.ndarray) -> np.ndarray:
        grid_points = np.rint((points - self.model_min) * self._grid_scale).astype(np.int32)
        valid = np.all((grid_points >= 0) & (grid_points < np.asarray(self.sample_dims, dtype=np.int32)), axis=1)
        values = np.zeros(points.shape[0], dtype=np.float32)
        selected = grid_points[valid]
        values[valid] = self._density[selected[:, 2], selected[:, 1], selected[:, 0]]
        return values

    def extract(self, points: np.ndarray) -> MeshData:
        self.update_density(points)

        vtk_scalars = self._numpy_to_vtk(np.ascontiguousarray(self._density).ravel(), deep=True)
        vtk_scalars.SetName("density")
        self.image.GetPointData().SetScalars(vtk_scalars)
        self.image.Modified()
        self.field_source.Modified()

        iso = max(self.iso_floor, self.iso_ratio * self._smoothed_field_peak)
        self.contour.SetValue(0, iso)

        self.normals.Update()
        poly = self.normals.GetOutput()
        if poly.GetNumberOfPoints() == 0 or poly.GetNumberOfPolys() == 0:
            raise RuntimeError("Extracted surface mesh is empty.")

        vertices = self._vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float32, copy=False)
        faces = self._vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).astype(np.int32, copy=False).reshape(-1, 3)
        vtk_normals = poly.GetPointData().GetNormals()
        normals = None
        if vtk_normals is not None:
            normals = self._vtk_to_numpy(vtk_normals).astype(np.float32, copy=False)
        return MeshData(vertices=vertices, faces=faces, normals=normals)


class PlotOptiXRenderer:
    def __init__(self, config: FluidConfig, camera: CameraState, options: PlotOptiXRenderOptions) -> None:
        NpOptiX = _import_plotoptix()

        self.config = config
        self.options = options
        # Synchronisation follows PlotOptiX's
        # examples/2_animations_and_callbacks/0_wait_for_raytracing_done.py:
        # the scene is changed from the main thread, which triggers ray
        # tracing, and on_rt_accum_done sets an Event that the main thread
        # waits on before reading/saving the image.
        #
        # Uploading from on_rt_completed instead -- the callback the docs
        # suggest for GPU uploads -- was measured to deadlock for this batch
        # use case: it belongs to the compute cycle, which stops running once
        # accumulation reaches max_accumulation_frames and the engine idles, so
        # a frame queued for it is never picked up. That callback is for
        # continuously animating scenes (see 6_direct_data_update.py), not for
        # rendering discrete frames to disk.
        self._accum_done = threading.Event()
        self._started = False
        self._mesh_ready = False
        try:
            self.rt = NpOptiX(
                on_rt_accum_done=self._on_accum_done,
                width=options.width,
                height=options.height,
                log_level="WARN",
            )
        except Exception as exc:
            if _is_cuda_device_error(exc):
                raise _make_cuda_import_error(exc)
            raise
        _require_plotoptix_scene(self.rt)
        self._configure_scene(camera)

    def _on_accum_done(self, _rt: NpOptiX) -> None:
        """Accumulation finished; signal the waiting main thread. Kept to the
        one line PlotOptiX's own synchronisation example uses."""
        self._accum_done.set()

    def _configure_scene(self, camera: CameraState) -> None:
        from plotoptix.enums import DenoiserKind, MaterialType
        from plotoptix.materials import m_matt_glass, make_material

        rt = self.rt
        # Split the accumulation into several launches instead of running all
        # accum_frames in one. The total number of samples -- and therefore the
        # image -- is unchanged, but each individual launch is short enough to
        # stay under the GPU driver's watchdog. With one 250-sample launch, the
        # growing whitewater particle count (0 -> 770k over the run) pushed a
        # single launch past the watchdog, the driver killed it ("RT launch
        # timed out."), the accum-done callback never fired and the run wedged.
        step = max(1, min(self.options.accum_frames, self.options.accum_step))
        rt.set_param(
            min_accumulation_step=step,
            max_accumulation_frames=self.options.accum_frames,
            light_shading="Hard",
        )
        rt.set_uint("path_seg_range", *self.options.path_segment_range)
        rt.set_float("tonemap_exposure", 1.60)
        rt.set_float("tonemap_gamma", 2.2)
        if self.options.use_denoiser:
            # Start denoising in the final fifth of the accumulation. This lets
            # OIDN stabilize the last passes while preserving the caustics that
            # form during the bulk of the render (64 for an 80-spp frame).
            denoiser_start = max(1, math.ceil(0.8 * self.options.accum_frames))
            rt.set_uint("denoiser_start", denoiser_start)
            rt.set_float("denoiser_blend", self.options.denoiser_blend)
            # Albedo and normal guidance let OIDN reject isolated high-energy
            # samples on the static diffuse floor at only 80 accumulated passes.
            rt.set_int("denoiser_kind", DenoiserKind.RgbAlbedoNormal.value)
            # OIDN's offline HDR model is more robust than the interactive
            # denoiser for sparse high-energy caustic samples.
            rt.add_postproc("OIDenoiserHDR")
        else:
            rt.add_postproc("Gamma")

        rt.set_background_mode("TextureEnvironment")
        rt.set_background(make_environment_map())
        # Keep ambient disabled, as in the reference glass examples, so the
        # explicit area lights retain contrast and directionality.
        rt.set_ambient([0.0, 0.0, 0.0], refresh=False)
        rt.set_texture_2d("foam_sprite", make_foam_sprite())

        # Use PlotOptiX's rough transmissive glass program so the requested
        # roughness and volume scattering are active shader inputs. Primitive
        # RGB remains the Beer-Lambert attenuation length used by this shader.
        water = copy.deepcopy(m_matt_glass)
        water["VarFloat3"]["refraction_index"] = [1.333, 1.333, 1.333]
        water["VarFloat"]["base_roughness"] = 0.00075
        water["VarFloat"]["radiation_length"] = 1.5 * float(
            np.max(self.config.domain_max - self.config.domain_min)
        )
        water["VarFloat3"]["subsurface_color"] = [0.72, 0.86, 1.0]
        rt.setup_material("water", water)
        foam = make_material(
            MaterialType.TransparentDiffuse,
            color=[1.0, 1.0, 1.0, 0.8],
            color_tex="foam_sprite",
            roughness=0.48,
            albedo_color=[1.0, 1.0, 1.0],
            light_emission=0.05,
        )
        rt.setup_material("foam", foam)
        bubble = make_material(
            MaterialType.ThinWalled,
            color=[1.0, 1.0, 1.0, 0.15],
            roughness=0.035,
            refraction_index=1.05,
            albedo_color=[0.90, 0.95, 1.0],
            light_emission=0.0,
        )
        rt.setup_material("bubble", bubble)
        spray = make_material(
            MaterialType.ThinWalled,
            color=[1.0, 1.0, 1.0, 0.28],
            roughness=0.025,
            refraction_index=1.333,
            albedo_color=[1.0, 1.0, 1.0],
            light_emission=0.02,
        )
        rt.setup_material("spray", spray)
        # Frosted glass frame: the rods holding the tank are solid glass, but
        # deliberately different from the water -- a distinctly higher refraction
        # index (1.62, crystal/heavy-glass rather than water's 1.333) so it does
        # not read as "more water", a moderate roughness so the surface is
        # frosted/satin rather than mirror-clear, and a little light_emission so
        # the frame itself glows and lifts the surrounding scene.
        box_glass = make_material(
            MaterialType.Transmissive,
            color=[1.0, 1.0, 1.0, 1.0],
            roughness=0.02,
            refraction_index=1.5,
            albedo_color=[1.0, 1.0, 1.0],
            subsurface_color=[1.0, 1.0, 1.0],
            radiation_length=0.0,
            light_emission=0.4,
        )
        rt.setup_material("box_wire", box_glass)

        span = self.config.domain_max - self.config.domain_min
        floor_y = float(self.config.domain_min[1]) - 0.1 * float(span[1])
        wall_height = 2.35 * float(span[1])
        x_pad = 1.55 * float(span[0])
        z_front_pad = 1.45 * float(span[2])
        z_back_pad = 1.35 * float(span[2])
        floor_pos = [
            float(self.config.domain_min[0] - x_pad),
            floor_y,
            float(self.config.domain_min[2] - z_back_pad),
        ]
        floor_u = [float(span[0] + 2.0 * x_pad), 0.0, 0.0]
        floor_v = [0.0, 0.0, float(span[2] + z_front_pad + z_back_pad)]
        rt.set_data("floor", geom="Parallelograms", pos=[floor_pos], u=floor_u, v=floor_v, c=[0.22, 0.24, 0.29])

        back_wall_pos = [
            float(self.config.domain_min[0] - x_pad),
            floor_y,
            float(self.config.domain_min[2] - z_back_pad),
        ]
        back_wall_u = [float(span[0] + 2.0 * x_pad), 0.0, 0.0]
        back_wall_v = [0.0, wall_height, 0.0]
        rt.set_data("back_wall", geom="Parallelograms", pos=[back_wall_pos], u=back_wall_u, v=back_wall_v, c=[0.30, 0.32, 0.38])

        side_wall_pos = [
            float(self.config.domain_max[0] + x_pad),
            floor_y,
            float(self.config.domain_min[2] - z_back_pad),
        ]
        side_wall_u = [0.0, 0.0, float(span[2] + z_front_pad + z_back_pad)]
        side_wall_v = [0.0, wall_height, 0.0]
        rt.set_data("side_wall", geom="Parallelograms", pos=[side_wall_pos], u=side_wall_u, v=side_wall_v, c=[0.27, 0.29, 0.35])

        box_vertices, box_edges = make_domain_box_graph(self.config.domain_min, self.config.domain_max)
        # Thicker than the old wireframe so the glass rods actually refract and
        # read as glass rather than near-invisible threads. The large per-channel
        # `c=` values are attenuation lengths (as for the water): nearly clear
        # with a faint cool tint over the rod thickness.
        box_radius = np.asarray([0.0075 * float(np.max(span))], dtype=np.float32)
        rt.set_graph("domain_box", pos=box_vertices, edges=box_edges, r=box_radius, c=[6.0, 8.0, 11.0], mat="box_wire")

        # Restore the external three-panel placement from plotoptix_lighting_nice.
        # The compact overhead panel sharpens coherent water-light bands;
        # denoising and noise-balanced sampling provide stability.
        rt.setup_light(
            "key",
            light_type="Parallelogram",
            pos=[
                float(self.config.domain_min[0] + 0.66 * span[0]),
                float(self.config.domain_max[1] + 0.36 * span[1]),
                float(self.config.domain_max[2] + 0.10 * span[2]),
            ],
            u=[float(0.06 * span[0]), 0.0, 0.0],
            v=[0.0, 0.0, float(0.06 * span[2])],
            color=[44.0, 45.0, 48.0],
            in_geometry=False,
        )
        # Two external, aimed parallelograms send narrow beams through only part
        # of the water. Their targets are below the free surface, so they create
        # transmitted caustic bands instead of adding broad frontal glare.
        rt.setup_area_light(
            "caustic_warm",
            center=[
                float(self.config.domain_min[0] - 0.20 * span[0]),
                float(self.config.domain_max[1] + 0.55 * span[1]),
                float(self.config.domain_max[2] + 0.65 * span[2]),
            ],
            target=[
                float(self.config.domain_min[0] + 0.55 * span[0]),
                float(self.config.domain_min[1] - 0.08 * span[1]),
                float(self.config.domain_min[2] + 0.55 * span[2]),
            ],
            u=float(0.10 * np.max(span)),
            v=float(0.035 * np.max(span)),
            color=[190.0, 76.0, 16.0],
            in_geometry=False,
        )
        rt.setup_area_light(
            "caustic_cool",
            center=[
                float(self.config.domain_max[0] + 0.18 * span[0]),
                float(self.config.domain_max[1] + 0.42 * span[1]),
                float(self.config.domain_min[2] - 0.35 * span[2]),
            ],
            target=[
                float(self.config.domain_min[0] + 0.72 * span[0]),
                float(self.config.domain_min[1] + 0.02 * span[1]),
                float(self.config.domain_min[2] + 0.48 * span[2]),
            ],
            u=float(0.08 * np.max(span)),
            v=float(0.035 * np.max(span)),
            color=[12.0, 32.0, 72.0],
            in_geometry=False,
        )
        rt.setup_area_light(
            "sunset_graze",
            center=[
                float(self.config.domain_min[0] - 0.42 * span[0]),
                float(self.config.domain_max[1] + 0.28 * span[1]),
                float(self.config.domain_max[2] + 0.45 * span[2]),
            ],
            target=[
                float(self.config.domain_min[0] + 0.34 * span[0]),
                float(self.config.domain_min[1] + 0.30 * span[1]),
                float(self.config.domain_min[2] + 0.48 * span[2]),
            ],
            u=float(0.30 * np.max(span)),
            v=float(0.20 * np.max(span)),
            color=[10.0, 4.8, 1.8],
            in_geometry=False,
        )
        rt.setup_light(
            "fill",
            light_type="Parallelogram",
            pos=[
                float(self.config.domain_max[0] + 0.50 * span[0]),
                float(self.config.domain_max[1] + 0.25 * span[1]),
                float(self.config.domain_min[2] + 0.86 * span[2]),
            ],
            u=[0.0, float(-0.85 * span[1]), 0.0],
            v=[0.0, 0.0, float(-0.80 * span[2])],
            color=[0.80, 0.88, 1.05],
            in_geometry=False,
        )
        rt.setup_light(
            "rim",
            light_type="Parallelogram",
            pos=[
                float(self.config.domain_min[0] - 0.18 * span[0]),
                float(self.config.domain_max[1] + 0.40 * span[1]),
                float(self.config.domain_min[2] - 0.20 * span[2]),
            ],
            u=[float(0.55 * span[0]), 0.0, 0.0],
            v=[0.0, float(-0.55 * span[1]), 0.0],
            color=[0.22, 0.26, 0.34],
            in_geometry=False,
        )

        rt.setup_camera(
            "cam1",
            eye=list(camera.position),
            target=list(camera.focal_point),
            up=list(camera.view_up),
            fov=26.0,
            work_distribution="AbsNoiseBalanced",
            make_current=True,
        )

    def _particle_payload(
        self,
        diffuse: DiffuseState,
        kind: int,
        radius_scale: float,
        base_color: tuple[float, float, float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mask = diffuse.kinds == kind
        points = diffuse.positions[mask]
        if points.shape[0] == 0:
            return (
                np.asarray([[1.0e6, 1.0e6, 1.0e6]], dtype=np.float32),
                np.asarray([self.config.particle_radius * radius_scale], dtype=np.float32),
                np.asarray([base_color], dtype=np.float32),
        )
        # Every particle of a given kind is the same flat colour, so hand
        # PlotOptiX a single RGB triplet instead of allocating, copying and
        # uploading an (N, 3) array for up to ~800k particles every frame. This
        # is the dominant cost in update_s (tens of seconds on heavy-foam
        # frames) and the single colour is visually identical.
        colors = np.asarray(base_color, dtype=np.float32)
        return (
            np.ascontiguousarray(points.astype(np.float32, copy=False)),
            np.asarray([self.config.particle_radius * radius_scale], dtype=np.float32),
            colors,
        )

    def _upload_frame(self, mesh: MeshData, diffuse: DiffuseState) -> None:
        """Push one frame's geometry to the GPU, before its pass is started."""
        if not self._mesh_ready:
            self.rt.set_mesh(
                "water_surface",
                mesh.vertices,
                mesh.faces,
                c=np.asarray(self.options.water_attenuation, dtype=np.float32),
                normals=mesh.normals,
                mat="water",
            )
            self._set_or_create_diffuse(diffuse, create=True)
            self._mesh_ready = True
            return

        self.rt.update_mesh(
            "water_surface",
            pos=mesh.vertices,
            faces=mesh.faces,
            normals=mesh.normals,
            c=np.asarray(self.options.water_attenuation, dtype=np.float32),
        )
        self._set_or_create_diffuse(diffuse, create=False)

    def _set_or_create_diffuse(self, diffuse: DiffuseState, create: bool) -> None:
        spray, spray_radius, spray_color = self._particle_payload(
            diffuse, 0, self.options.spray_radius_scale, VISPY_SPRAY
        )
        foam, foam_radius, foam_color = self._particle_payload(
            diffuse, 1, self.options.foam_radius_scale, VISPY_FOAM
        )
        bubbles, bubble_radius, bubble_color = self._particle_payload(
            diffuse, 2, self.options.bubble_radius_scale, VISPY_BUBBLES
        )

        if create:
            self.rt.set_data("spray", pos=spray, r=spray_radius, geom="ParticleSetConstSize", c=spray_color, mat="spray")
            self.rt.set_data("foam", pos=foam, r=foam_radius, geom="ParticleSetTextured", c=foam_color, mat="foam")
            self.rt.set_data("bubbles", pos=bubbles, r=bubble_radius, geom="ParticleSetConstSize", c=bubble_color, mat="bubble")
            return

        self.rt.update_data("spray", pos=spray, r=spray_radius, c=spray_color, mat="spray")
        self.rt.update_data("foam", pos=foam, r=foam_radius, c=foam_color, mat="foam")
        self.rt.update_data("bubbles", pos=bubbles, r=bubble_radius, c=bubble_color, mat="bubble")

    def render_frame(self, mesh: MeshData, diffuse: DiffuseState, output_path: Path) -> None:
        """Render one frame to output_path, returning once it has been written."""
        # This follows PlotOptiX's 0_wait_for_raytracing_done example exactly:
        # clear the event, change the scene, wait for the accum-done callback,
        # then save from here. As that example states, "any update to the scene
        # will trigger ray tracing", so the uploads below start the pass on
        # their own -- calling refresh_scene() as well would start a *second*
        # pass, and its extra completion is what previously let a truncated,
        # under-accumulated image be saved (render_s ~1.5s, dark frames).
        self._accum_done.clear()
        self._upload_frame(mesh, diffuse)
        if not self._started:
            self.rt.start()
            self._started = True

        # Once this returns the accumulation is finished and the buffers are
        # safe to read, which is when the example saves the image.
        self._accum_done.wait()
        self.rt.save_image(str(output_path))

    def close(self) -> None:
        if self._started:
            self.rt.close()

    def close_without_destroy(self) -> None:
        if not self._started:
            return
        with self.rt._padlock:
            self.rt._is_scene_created = False
            self.rt._is_started = False
            self.rt._optix.stop_rt()
            self.rt._is_closed = True
        self.rt.join(timeout=5.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PlotOptiX water renderer using particle-based surface reconstruction.")
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/dambreak_dt0002_64000p_2500steps_nu1em3"))
    parser.add_argument("--camera-json", type=Path, default=Path("outputs/render_test_camera.json"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--step", type=int, default=None, help="Render a single snapshot step, e.g. 500")
    parser.add_argument(
        "--snapshot-files",
        type=Path,
        nargs="+",
        default=None,
        help="Render these snapshot files in one persistent PlotOptiX context, in supplied order.",
    )
    parser.add_argument(
        "--diffuse-mode",
        choices=("splishsplash", "fast", "temporal", "none"),
        default="splishsplash",
        help="Use precomputed SPlisHSPlasH FoamGenerator particles by default.",
    )
    parser.add_argument(
        "--splishsplash-dir",
        type=Path,
        default=None,
        help="Directory created by prepare_splishsplash_foam.py (default: <input-dir>/splishsplash_foam).",
    )
    parser.add_argument("--spp", type=int, default=16, help="Accumulation frames per rendered frame.")
    parser.add_argument(
        "--surface-sigma",
        type=float,
        default=None,
        help="Gaussian blur (in voxels) of the particle density field before contouring. Larger "
        "values give a spatially smoother water surface with less per-particle crinkle.",
    )
    parser.add_argument(
        "--laplacian-iterations",
        type=int,
        default=None,
        help="Number of Laplacian mesh-smoothing iterations applied to the extracted surface.",
    )
    parser.add_argument(
        "--foam-radius-scale",
        type=float,
        default=None,
        help="Multiplier on foam particle radius. Raise to make foam read more strongly against a "
        "smoothed water surface.",
    )
    parser.add_argument(
        "--spray-radius-scale",
        type=float,
        default=None,
        help="Multiplier on spray particle radius.",
    )
    parser.add_argument(
        "--preview-fast",
        action="store_true",
        help="Use the optimized low-cost mesh and accumulation settings intended for short validation renders.",
    )
    parser.add_argument(
        "--surface-dims",
        type=int,
        nargs=3,
        metavar=("NX", "NY", "NZ"),
        default=None,
        help="Override the surface reconstruction grid dimensions.",
    )
    parser.add_argument(
        "--max-diffuse-particles",
        type=int,
        default=None,
        help="Cap generated spray, foam, and bubbles; useful for fast validation renders.",
    )
    parser.add_argument(
        "--temporal-blend",
        type=float,
        default=1.0,
        help="Exponential blend of each frame's reconstructed density with the previous frame's, "
        "in (0, 1]. 1.0 = no temporal smoothing (default, but flickery); ~0.5 damps surface "
        "boiling. Only valid when frames are rendered in time order.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip frames whose PNG already exists in the output directory, so an interrupted run can be resumed without re-rendering or overwriting completed frames.",
    )
    parser.add_argument("--no-denoiser", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.step is not None and args.snapshot_files is not None:
        parser.error("--step and --snapshot-files cannot be used together.")
    return args


def _load_splishsplash_diffuse(whitewater_root: Path, step: int) -> DiffuseStateLite:
    """Load SPlisHSPlasH's split FoamGenerator output for one simulation step."""
    frame_map_path = whitewater_root / "frame_map.json"
    if not frame_map_path.is_file():
        raise FileNotFoundError(
            f"SPlisHSPlasH frame map is missing: {frame_map_path}. "
            "Run prepare_splishsplash_foam.py for this simulation first."
        )
    frame_map = json.loads(frame_map_path.read_text())
    matching = [entry for entry in frame_map["frames"] if int(entry["simulation_step"]) == step]
    if len(matching) != 1:
        raise KeyError(f"No unique SPlisHSPlasH whitewater frame is mapped to simulation step {step}.")

    from vtk.util.numpy_support import vtk_to_numpy
    import vtk

    generator_frame = int(matching[0]["generator_frame"])
    parts: list[np.ndarray] = []
    kinds: list[np.ndarray] = []
    ids: list[np.ndarray] = []
    for kind, suffix in enumerate(("spray", "foam", "bubbles")):
        path = whitewater_root / "whitewater" / f"whitewater_{generator_frame:05d}_{suffix}.vtk"
        if not path.is_file():
            continue
        reader = vtk.vtkUnstructuredGridReader()
        reader.SetFileName(str(path))
        reader.Update()
        output = reader.GetOutput()
        points = output.GetPoints()
        if points is None or points.GetNumberOfPoints() == 0:
            continue
        positions = np.ascontiguousarray(vtk_to_numpy(points.GetData()).astype(np.float32, copy=False))
        id_array = output.GetPointData().GetArray("id")
        if id_array is None:
            raise RuntimeError(f"SPlisHSPlasH whitewater file has no particle IDs: {path}")
        parts.append(positions)
        kinds.append(np.full(positions.shape[0], kind, dtype=np.uint8))
        ids.append(np.ascontiguousarray(vtk_to_numpy(id_array).astype(np.uint32, copy=False)))

    if not parts:
        return _empty_diffuse_state()
    return DiffuseStateLite(
        positions=np.concatenate(parts, axis=0),
        kinds=np.concatenate(kinds, axis=0),
        ids=np.concatenate(ids, axis=0),
    )


def compute_output_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    output_dir = args.output_dir or (args.input_dir / "plotoptix_render")
    frame_dir = output_dir / "frames"
    return output_dir, frame_dir


def _is_internal_worker() -> bool:
    return os.environ.get(_PLOTOPTIX_WORKER_ENV) == "1"


def _success_marker_path() -> Path | None:
    value = os.environ.get(_PLOTOPTIX_SUCCESS_MARKER_ENV)
    return Path(value) if value else None


def run_parent_worker(args: argparse.Namespace) -> None:
    output_dir, _ = compute_output_paths(args)
    marker = output_dir / ".plotoptix_worker_success.json"
    if marker.exists():
        marker.unlink()

    env = os.environ.copy()
    env[_PLOTOPTIX_WORKER_ENV] = "1"
    env[_PLOTOPTIX_SUCCESS_MARKER_ENV] = str(marker)
    cmd = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
    proc = subprocess.Popen(cmd, env=env)
    marker_seen = False

    try:
        while True:
            rc = proc.poll()
            if marker.exists():
                marker_seen = True
                break
            if rc is not None:
                if rc == 0:
                    return
                raise SystemExit(rc)
            time.sleep(0.05)

        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
    finally:
        if marker_seen and marker.exists():
            marker.unlink()

    return


def run_render(args: argparse.Namespace) -> None:
    run_t0 = time.perf_counter()
    render_options = PlotOptiXRenderOptions(
        width=args.width,
        height=args.height,
        fps=args.fps,
        stride=args.stride,
        max_frames=args.max_frames,
        accum_frames=args.spp,
        use_denoiser=not args.no_denoiser,
    )
    if args.preview_fast:
        render_options.surface_dims = (160, 96, 96)
        render_options.accum_frames = min(render_options.accum_frames, 2)
    if args.surface_dims is not None:
        render_options.surface_dims = tuple(int(value) for value in args.surface_dims)
    if args.surface_sigma is not None:
        render_options.surface_sigma = args.surface_sigma
    if args.laplacian_iterations is not None:
        render_options.laplacian_iterations = args.laplacian_iterations
    if args.foam_radius_scale is not None:
        render_options.foam_radius_scale = args.foam_radius_scale
    if args.spray_radius_scale is not None:
        render_options.spray_radius_scale = args.spray_radius_scale
    output_dir, frame_dir = compute_output_paths(args)
    frame_dir.mkdir(parents=True, exist_ok=True)

    write_step_names = args.step is not None or args.snapshot_files is not None
    if args.step is not None and args.diffuse_mode == "none":
        config = FluidConfigLite.from_json(args.input_dir / "config.json")
        camera = CameraStateLite.from_json(args.camera_json)
        frames = [_load_frame_by_step_lite(args.input_dir, args.step)]
        simulator = None
    else:
        from hagelslag.rendering import (
            CameraState,
            DiffuseOptions,
            DiffuseState,
            SPlisWhitewaterSimulator,
            FluidConfig,
            classify_whitewater_fast,
            load_frame_by_step,
            load_frames,
            load_frames_from_paths,
            load_frames_until_step,
        )

        config = FluidConfig.from_json(args.input_dir / "config.json")
        camera = CameraState.from_json(args.camera_json)
        diffuse_options = DiffuseOptions(frame_dt=1.0 / args.fps)
        if args.preview_fast:
            diffuse_options.max_particles = 100_000
        if args.max_diffuse_particles is not None:
            if args.max_diffuse_particles <= 0:
                raise ValueError("--max-diffuse-particles must be positive.")
            diffuse_options.max_particles = int(args.max_diffuse_particles)
        if args.snapshot_files is not None:
            frames = load_frames_from_paths(args.snapshot_files)
        elif args.step is not None:
            if args.diffuse_mode == "temporal":
                frames = load_frames_until_step(args.input_dir, args.step)
            else:
                frames = [load_frame_by_step(args.input_dir, args.step)]
        else:
            frames = load_frames(args.input_dir, args.stride, args.max_frames)
        simulator = SPlisWhitewaterSimulator(config, diffuse_options) if args.diffuse_mode == "temporal" else None
        if simulator is not None:
            whitewater_t0 = time.perf_counter()
            simulator.prepare(frames)
            print(
                f"whitewater_prepare_s={time.perf_counter() - whitewater_t0:.3f} "
                f"frames={len(frames)}",
                flush=True,
            )

    # Temporal density blending damps surface "boiling": each frame's density
    # field is an exponential moving average with the previous frame's, so the
    # reconstructed surface cannot flip its fine facets from one frame to the
    # next just because a few particles jittered. blend=1.0 disables it (each
    # frame independent -> flickery); lower values smooth more but lag fast
    # motion slightly. Only meaningful when frames are processed in time order,
    # i.e. the full-directory / stepwise loop, not arbitrary --snapshot-files.
    extractor = DensitySurfaceExtractor(
        config, render_options, temporal_field_blend=args.temporal_blend
    )
    renderer = PlotOptiXRenderer(config, camera, render_options)

    try:
        for frame_idx, frame in enumerate(frames):
            frame_t0 = time.perf_counter()

            # Resume support: if this frame's PNG is already on disk, skip it
            # before doing any of the expensive work (whitewater load, surface
            # extraction, rendering). Existing frames are never overwritten.
            if args.skip_existing:
                existing_name = (
                    f"frame_{frame.step:05d}.png" if write_step_names else f"frame_{frame_idx:05d}.png"
                )
                if (frame_dir / existing_name).exists():
                    continue

            classify_t0 = time.perf_counter()
            if args.diffuse_mode == "temporal":
                assert simulator is not None
                surface_positions, diffuse = frame.positions, simulator.step(frame)
            elif args.diffuse_mode == "splishsplash":
                surface_positions = frame.positions
                diffuse = _load_splishsplash_diffuse(args.splishsplash_dir or args.input_dir / "splishsplash_foam", frame.step)
            elif args.diffuse_mode == "fast":
                surface_positions, diffuse = classify_whitewater_fast(frame, config)
            else:
                surface_positions, diffuse = frame.positions, _empty_diffuse_state()
            classify_dt = time.perf_counter() - classify_t0

            extract_t0 = time.perf_counter()
            mesh = extractor.extract(surface_positions)
            extract_dt = time.perf_counter() - extract_t0

            update_dt = 0.0
            render_dt = 0.0
            should_write = True if args.snapshot_files is not None else (not write_step_names or frame_idx == len(frames) - 1)
            if should_write:
                output_name = f"frame_{frame.step:05d}.png" if write_step_names else f"frame_{frame_idx:05d}.png"
                render_t0 = time.perf_counter()
                # Upload + accumulation + save all happen on the raytracing
                # thread, so this single call covers what used to be split
                # between update_s and render_s.
                renderer.render_frame(mesh, diffuse, frame_dir / output_name)
                render_dt = time.perf_counter() - render_t0

            frame_dt = time.perf_counter() - frame_t0

            print(
                f"frame={frame_idx + 1}/{len(frames)} step={frame.step} "
                f"surface={surface_positions.shape[0]} diffuse={diffuse.positions.shape[0]} "
                f"verts={mesh.vertices.shape[0]} faces={mesh.faces.shape[0]} mode={args.diffuse_mode} "
                f"classify_s={classify_dt:.3f} extract_s={extract_dt:.3f} "
                f"update_s={update_dt:.3f} render_s={render_dt:.3f} total_s={frame_dt:.3f}",
                flush=True,
            )
    finally:
        if render_options.use_denoiser:
            renderer.close_without_destroy()
        else:
            renderer.close()

    if (not args.no_video) and (not write_step_names):
        encode_t0 = time.perf_counter()
        encode_mp4(frame_dir, output_dir / f"{args.input_dir.name}_plotoptix_diffuse.mp4", args.fps)
        print(f"encode_s={time.perf_counter() - encode_t0:.3f}", flush=True)

    success_marker = _success_marker_path()
    if success_marker is not None:
        success_marker.write_text(json.dumps({"ok": True}))
    print(f"run_total_s={time.perf_counter() - run_t0:.3f}", flush=True)


def main() -> None:
    args = parse_args()
    try:
        if _is_internal_worker():
            run_render(args)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        if not args.no_denoiser:
            run_parent_worker(args)
            return
        run_render(args)
    except ImportError as exc:
        if "cuda-capable device" not in str(exc).lower():
            raise
        print(f"ImportError: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
