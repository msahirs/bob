"""Fast VTK renderer for SPH water snapshots.

Goals:
- smooth bulk water surface from the dense particle set,
- foam and spray driven by free-surface exposure and support deficit,
- preview mode that saves the camera on close,
- single-frame step rendering for inspection.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from glob import glob
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

try:
    import vtk
    from vtk.util import numpy_support
except Exception:
    print("Failed to import vtk. Activate the .venv with vtk installed.")
    raise


def load_snapshot(path: str) -> dict:
    data = np.load(path, allow_pickle=True)

    def pick(keys):
        for key in keys:
            if key in data:
                return data[key]
        return None

    positions = pick(("positions", "pos", "x", "positions_float", "xyz"))
    velocities = pick(("velocities", "v", "vel"))
    densities = pick(("densities", "rho", "density"))
    step = pick(("step", "frame", "index"))
    time = pick(("time", "t"))
    if positions is None:
        raise RuntimeError(f"No positions array found in {path}; found keys: {list(data.keys())}")

    return {
        "step": None if step is None else int(np.asarray(step).item()),
        "time": None if time is None else float(np.asarray(time).item()),
        "positions": np.asarray(positions, dtype=np.float64),
        "velocities": None if velocities is None else np.asarray(velocities, dtype=np.float64),
        "densities": None if densities is None else np.asarray(densities, dtype=np.float64),
    }


def load_scene_config(snapshot_path: Optional[str], input_dir: Optional[str]) -> dict:
    cfg: dict = {}
    candidates: list[str] = []
    if input_dir:
        candidates.append(os.path.join(input_dir, "config.json"))
    if snapshot_path:
        candidates.append(os.path.join(os.path.dirname(snapshot_path), "config.json"))

    for cfg_path in candidates:
        if not os.path.exists(cfg_path):
            continue
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg.update(json.load(f))
            break
        except Exception:
            continue
    return cfg


def estimate_support_radius(positions: np.ndarray, cfg: dict) -> float:
    radius = cfg.get("support_radius")
    if radius is not None:
        return float(radius)
    if positions.shape[0] < 2:
        return 0.01
    tree = cKDTree(positions)
    nn = tree.query(positions, k=2, workers=-1)[0][:, 1]
    median_nn = float(np.median(nn[np.isfinite(nn)])) if np.isfinite(nn).any() else 0.01
    return max(1e-3, 2.0 * median_nn)


def estimate_particle_spacing(positions: np.ndarray, cfg: dict) -> float:
    spacing = cfg.get("sampling_spacing")
    if spacing is not None:
        return float(spacing)

    diameter = cfg.get("particle_diameter")
    if diameter is not None:
        return float(diameter)

    support_radius = cfg.get("support_radius")
    if support_radius is not None:
        return 0.5 * float(support_radius)

    if positions.shape[0] < 2:
        return 0.01

    tree = cKDTree(positions)
    nn = tree.query(positions, k=2, workers=-1)[0][:, 1]
    median_nn = float(np.median(nn[np.isfinite(nn)])) if np.isfinite(nn).any() else 0.01
    return max(1e-3, median_nn)


def compute_sample_dimensions(
    padded_min: np.ndarray,
    padded_max: np.ndarray,
    voxel_size: float,
    min_dim: int,
    max_dim: int,
) -> np.ndarray:
    extent = np.maximum(padded_max - padded_min, voxel_size)
    dims = np.ceil(extent / max(voxel_size, 1.0e-5)).astype(np.int32) + 1
    return np.clip(dims, min_dim, max_dim)


def vertical_axis(cfg: dict) -> int:
    gravity = np.asarray(cfg.get("gravity", [0.0, -1.0, 0.0]), dtype=np.float64)
    if np.any(gravity):
        return int(np.argmax(np.abs(gravity)))
    return 1


def make_polydata(positions: np.ndarray) -> vtk.vtkPolyData:
    pts = vtk.vtkPoints()
    pts.SetData(numpy_support.numpy_to_vtk(positions.astype(np.float32), deep=1))
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    verts = vtk.vtkCellArray()
    verts.AllocateExact(positions.shape[0], positions.shape[0] * 2)
    for idx in range(positions.shape[0]):
        verts.InsertNextCell(1)
        verts.InsertCellPoint(idx)
    poly.SetVerts(verts)
    return poly


def make_point_actor(
    positions: np.ndarray,
    radius: float,
    color: tuple[float, float, float],
    opacity: float,
) -> vtk.vtkActor:
    poly = make_polydata(positions)
    rgba = np.empty((positions.shape[0], 4), dtype=np.uint8)
    rgba[:, 0] = np.uint8(np.clip(round(color[0] * 255.0), 0, 255))
    rgba[:, 1] = np.uint8(np.clip(round(color[1] * 255.0), 0, 255))
    rgba[:, 2] = np.uint8(np.clip(round(color[2] * 255.0), 0, 255))
    rgba[:, 3] = np.uint8(np.clip(round(opacity * 255.0), 0, 255))
    scalars = numpy_support.numpy_to_vtk(rgba, deep=1, array_type=vtk.VTK_UNSIGNED_CHAR)
    scalars.SetName("RGBA")
    poly.GetPointData().SetScalars(scalars)

    mapper = vtk.vtkPointGaussianMapper()
    mapper.SetInputData(poly)
    mapper.SetScaleFactor(float(radius))
    mapper.SetScalarModeToUsePointData()
    mapper.SelectColorArray("RGBA")
    mapper.SetColorModeToDirectScalars()
    try:
        mapper.EmissiveOn()
    except AttributeError:
        pass

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetOpacity(1.0)
    return actor


def classify_particles(
    positions: np.ndarray,
    velocities: Optional[np.ndarray],
    densities: Optional[np.ndarray],
    cfg: dict,
) -> dict:
    support_radius = estimate_support_radius(positions, cfg)
    vaxis = vertical_axis(cfg)
    height = positions[:, vaxis]

    tree = cKDTree(positions)
    counts = tree.query_ball_point(positions, 1.5 * support_radius, workers=-1, return_length=True).astype(np.float64)

    if densities is not None and densities.size:
        density0 = float(cfg.get("density0", np.median(densities)))
        density_ratio = densities.astype(np.float64) / max(density0, 1e-12)
    else:
        density_ratio = np.ones(positions.shape[0], dtype=np.float64)

    density_deficit = np.clip(1.0 - density_ratio, 0.0, 1.0)
    support_ref = max(float(np.quantile(counts, 0.80)), 1.0)
    support_deficit = np.clip((support_ref - counts) / support_ref, 0.0, 1.0)
    agitation = 0.70 * support_deficit + 0.30 * density_deficit

    surface_level = float(np.quantile(height, 0.88))
    height_excess = height - surface_level

    if velocities is not None and velocities.size:
        velocities = velocities.astype(np.float64, copy=False)
        speed = np.linalg.norm(velocities, axis=1)
        upward_speed = np.maximum(velocities[:, vaxis], 0.0)
        k = min(16, positions.shape[0])
        if k > 1:
            _, nn_idx = tree.query(positions, k=k, workers=-1)
            if nn_idx.ndim == 1:
                nn_idx = nn_idx[:, None]
            neighbor_idx = nn_idx[:, 1:] if nn_idx.shape[1] > 1 else nn_idx
            neighbor_velocity = velocities[neighbor_idx].mean(axis=1)
            velocity_mismatch = np.linalg.norm(velocities - neighbor_velocity, axis=1)
        else:
            velocity_mismatch = speed.copy()
    else:
        speed = np.zeros(positions.shape[0], dtype=np.float64)
        upward_speed = np.zeros(positions.shape[0], dtype=np.float64)
        velocity_mismatch = agitation.copy()

    mismatch_ref = max(float(np.quantile(velocity_mismatch, 0.94)), 1.0e-6)
    upspeed_ref = max(float(np.quantile(upward_speed, 0.95)), 1.0e-6)
    mismatch_score = np.clip(velocity_mismatch / mismatch_ref, 0.0, 1.0)
    upspeed_score = np.clip(upward_speed / upspeed_ref, 0.0, 1.0)
    height_score = np.clip((height_excess + 0.16 * support_radius) / (0.34 * support_radius), 0.0, 1.0)
    exposure = np.clip(0.58 * support_deficit + 0.20 * density_deficit + 0.22 * height_score, 0.0, 1.0)
    foam_score = 0.62 * exposure + 0.38 * mismatch_score
    spray_score = 0.36 * exposure + 0.30 * mismatch_score + 0.34 * np.maximum(upspeed_score, 0.35 * height_score)
    surface_band = height_excess > -0.12 * support_radius
    crest_band = height_excess > 0.03 * support_radius

    # Whitewater should track exposed, locally breaking crests rather than bulk motion.
    spray = crest_band & (spray_score > 0.52) & ((upspeed_score > 0.08) | (mismatch_score > 0.55))
    foam = (~spray) & surface_band & (foam_score > 0.47) & (mismatch_score > 0.10)
    bulk = ~(foam | spray)

    return {
        "support_radius": support_radius,
        "vertical_axis": vaxis,
        "counts": counts,
        "density_ratio": density_ratio,
        "density_deficit": density_deficit,
        "support_deficit": support_deficit,
        "agitation": agitation,
        "surface_level": surface_level,
        "height_excess": height_excess,
        "speed": speed,
        "upward_speed": upward_speed,
        "velocity_mismatch": velocity_mismatch,
        "mismatch_score": mismatch_score,
        "exposure": exposure,
        "foam_score": foam_score,
        "spray_score": spray_score,
        "bulk_mask": bulk,
        "foam_mask": foam,
        "spray_mask": spray,
    }


def make_water_surface_actor(positions: np.ndarray, cfg: dict):
    particle_spacing = estimate_particle_spacing(positions, cfg)
    domain_min = np.asarray(cfg["domain_min"], dtype=np.float64)
    domain_max = np.asarray(cfg["domain_max"], dtype=np.float64)
    voxel_size = float(cfg.get("surface_voxel_size", 0.65 * particle_spacing))
    splat_radius = float(cfg.get("surface_splat_radius", 1.55 * particle_spacing))
    padded_min = domain_min - 1.80 * splat_radius
    padded_max = domain_max + 1.80 * splat_radius
    dims = compute_sample_dimensions(
        padded_min,
        padded_max,
        voxel_size,
        int(cfg.get("surface_min_resolution", 120)),
        int(cfg.get("surface_max_resolution", 420)),
    )

    poly = make_polydata(positions)
    splatter = vtk.vtkGaussianSplatter()
    splatter.SetInputData(poly)
    splatter.SetModelBounds(
        float(padded_min[0]),
        float(padded_max[0]),
        float(padded_min[1]),
        float(padded_max[1]),
        float(padded_min[2]),
        float(padded_max[2]),
    )
    splatter.SetSampleDimensions(int(dims[0]), int(dims[1]), int(dims[2]))
    splatter.SetRadius(splat_radius)
    splatter.SetExponentFactor(float(cfg.get("surface_exponent_factor", -12.0)))
    splatter.ScalarWarpingOff()
    field_smooth = vtk.vtkImageGaussianSmooth()
    field_smooth.SetInputConnection(splatter.GetOutputPort())
    sigma = float(cfg.get("surface_field_sigma", 1.75))
    field_smooth.SetStandardDeviations(sigma, sigma, sigma)
    radius_factor = float(cfg.get("surface_field_radius_factor", 2.2))
    field_smooth.SetRadiusFactors(radius_factor, radius_factor, radius_factor)
    field_input = field_smooth

    median_kernel = int(cfg.get("surface_median_kernel", 3))
    if median_kernel > 1:
        if median_kernel % 2 == 0:
            median_kernel += 1
        field_median = vtk.vtkImageMedian3D()
        field_median.SetInputConnection(field_smooth.GetOutputPort())
        field_median.SetKernelSize(median_kernel, median_kernel, median_kernel)
        field_input = field_median

    field_input.Update()

    scalars = field_input.GetOutput().GetPointData().GetScalars()
    iso_value = float(cfg.get("surface_iso_floor", 0.025))
    if scalars is not None:
        rng = scalars.GetRange()
        iso_ratio = float(cfg.get("surface_iso_ratio", 0.25))
        iso_value = max(float(cfg.get("surface_iso_floor", 0.025)), iso_ratio * float(rng[1]))

    contour = vtk.vtkContourFilter()
    contour.SetInputConnection(field_input.GetOutputPort())
    contour.SetValue(0, iso_value)

    connectivity = vtk.vtkConnectivityFilter()
    connectivity.SetInputConnection(contour.GetOutputPort())
    connectivity.SetExtractionModeToLargestRegion()

    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(connectivity.GetOutputPort())

    smooth = vtk.vtkWindowedSincPolyDataFilter()
    smooth.SetInputConnection(tri.GetOutputPort())
    smooth.SetNumberOfIterations(int(cfg.get("surface_smooth_iterations", 52)))
    smooth.SetPassBand(float(cfg.get("surface_smooth_passband", 0.050)))
    smooth.FeatureEdgeSmoothingOff()
    smooth.BoundarySmoothingOn()
    smooth.NonManifoldSmoothingOn()
    smooth.NormalizeCoordinatesOn()

    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(smooth.GetOutputPort())
    normals.SetFeatureAngle(80.0)
    normals.ConsistencyOn()
    normals.SplittingOff()
    normals.AutoOrientNormalsOn()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(normals.GetOutputPort())
    mapper.ScalarVisibilityOff()

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(0.10, 0.42, 0.82)
    prop.SetOpacity(float(cfg.get("surface_opacity", 0.48)))
    prop.SetAmbientColor(0.01, 0.04, 0.08)
    prop.SetDiffuseColor(0.10, 0.42, 0.82)
    prop.SetSpecularColor(0.98, 0.99, 1.0)
    prop.SetMetallic(0.0)
    prop.SetRoughness(float(cfg.get("surface_roughness", 0.025)))
    prop.SetCoatStrength(float(cfg.get("surface_coat_strength", 0.70)))
    prop.SetCoatRoughness(float(cfg.get("surface_coat_roughness", 0.012)))
    try:
        prop.SetInterpolationToPBR()
    except AttributeError:
        pass
    return actor


def make_water_volume_actor(positions: np.ndarray, cfg: dict):
    particle_spacing = estimate_particle_spacing(positions, cfg)
    domain_min = np.asarray(cfg["domain_min"], dtype=np.float64)
    domain_max = np.asarray(cfg["domain_max"], dtype=np.float64)
    voxel_size = float(cfg.get("volume_voxel_size", 0.75 * particle_spacing))
    splat_radius = float(cfg.get("volume_splat_radius", 1.25 * particle_spacing))
    padded_min = domain_min - 1.60 * splat_radius
    padded_max = domain_max + 1.60 * splat_radius
    dims = compute_sample_dimensions(
        padded_min,
        padded_max,
        voxel_size,
        int(cfg.get("volume_min_resolution", 96)),
        int(cfg.get("volume_max_resolution", 260)),
    )

    poly = make_polydata(positions)
    splatter = vtk.vtkGaussianSplatter()
    splatter.SetInputData(poly)
    splatter.SetModelBounds(
        float(padded_min[0]),
        float(padded_max[0]),
        float(padded_min[1]),
        float(padded_max[1]),
        float(padded_min[2]),
        float(padded_max[2]),
    )
    splatter.SetSampleDimensions(int(dims[0]), int(dims[1]), int(dims[2]))
    splatter.SetRadius(splat_radius)
    splatter.SetExponentFactor(float(cfg.get("volume_exponent_factor", -12.0)))
    splatter.ScalarWarpingOff()
    splatter.Update()

    scalars = splatter.GetOutput().GetPointData().GetScalars()
    maxv = 1.0
    if scalars is not None:
        rng = scalars.GetRange()
        maxv = max(float(rng[1]), 1e-6)

    mapper = vtk.vtkSmartVolumeMapper()
    mapper.SetInputConnection(splatter.GetOutputPort())
    mapper.SetBlendModeToComposite()

    ctf = vtk.vtkColorTransferFunction()
    ctf.AddRGBPoint(0.06 * maxv, 0.02, 0.12, 0.28)
    ctf.AddRGBPoint(0.30 * maxv, 0.05, 0.30, 0.68)
    ctf.AddRGBPoint(0.70 * maxv, 0.18, 0.62, 0.95)

    otf = vtk.vtkPiecewiseFunction()
    otf.AddPoint(0.00 * maxv, 0.00)
    otf.AddPoint(0.06 * maxv, 0.00)
    otf.AddPoint(0.18 * maxv, 0.004)
    otf.AddPoint(0.35 * maxv, 0.014)
    otf.AddPoint(0.55 * maxv, 0.032)
    otf.AddPoint(0.80 * maxv, 0.055)
    otf.AddPoint(1.00 * maxv, 0.082)

    vprop = vtk.vtkVolumeProperty()
    vprop.SetColor(ctf)
    vprop.SetScalarOpacity(otf)
    vprop.SetInterpolationTypeToLinear()
    vprop.ShadeOn()
    vprop.SetAmbient(0.08)
    vprop.SetDiffuse(0.78)
    vprop.SetSpecular(0.18)
    vprop.SetSpecularPower(26.0)

    volume = vtk.vtkVolume()
    volume.SetMapper(mapper)
    volume.SetProperty(vprop)
    return volume


def make_domain_wireframe(min_pt, max_pt):
    cube = vtk.vtkCubeSource()
    center = 0.5 * (np.array(min_pt, dtype=np.float64) + np.array(max_pt, dtype=np.float64))
    lengths = np.array(max_pt, dtype=np.float64) - np.array(min_pt, dtype=np.float64)
    cube.SetCenter(center.tolist())
    cube.SetXLength(float(lengths[0]))
    cube.SetYLength(float(lengths[1]))
    cube.SetZLength(float(lengths[2]))
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(cube.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetRepresentationToWireframe()
    actor.GetProperty().SetColor(0.82, 0.88, 0.98)
    actor.GetProperty().SetOpacity(0.15)
    actor.GetProperty().SetLineWidth(1.25)
    return actor


def setup_renderer() -> tuple[vtk.vtkRenderer, vtk.vtkRenderWindow]:
    renderer = vtk.vtkRenderer()
    render_window = vtk.vtkRenderWindow()
    render_window.AddRenderer(renderer)
    render_window.SetMultiSamples(0)
    render_window.SetAlphaBitPlanes(1)

    renderer.GradientBackgroundOn()
    renderer.SetBackground(0.07, 0.11, 0.16)
    renderer.SetBackground2(0.82, 0.89, 0.95)
    renderer.UseDepthPeelingOn()
    renderer.SetMaximumNumberOfPeels(32)
    renderer.SetOcclusionRatio(0.08)
    renderer.AutomaticLightCreationOff()

    key = vtk.vtkLight()
    key.SetLightTypeToSceneLight()
    key.SetPosition(2.6, 3.0, 2.0)
    key.SetFocalPoint(0.65, 0.28, 0.30)
    key.SetIntensity(1.00)
    renderer.AddLight(key)

    fill = vtk.vtkLight()
    fill.SetLightTypeToSceneLight()
    fill.SetPosition(-1.8, 1.4, 2.6)
    fill.SetFocalPoint(0.65, 0.28, 0.30)
    fill.SetIntensity(0.36)
    renderer.AddLight(fill)

    rim = vtk.vtkLight()
    rim.SetLightTypeToSceneLight()
    rim.SetPosition(0.5, 4.0, -2.0)
    rim.SetFocalPoint(0.65, 0.28, 0.30)
    rim.SetIntensity(0.18)
    renderer.AddLight(rim)
    return renderer, render_window


def compute_default_camera(positions: np.ndarray, cfg: dict) -> dict:
    if cfg.get("domain_min") is not None and cfg.get("domain_max") is not None:
        domain_min = np.asarray(cfg["domain_min"], dtype=np.float64)
        domain_max = np.asarray(cfg["domain_max"], dtype=np.float64)
    else:
        domain_min = positions.min(axis=0)
        domain_max = positions.max(axis=0)

    center = 0.5 * (domain_min + domain_max)
    span = np.maximum(domain_max - domain_min, 1.0e-3)
    position = center + np.array([1.65 * span[0], 1.18 * span[1], 1.95 * span[2]])
    focal_point = center + np.array([-0.08 * span[0], -0.12 * span[1], 0.05 * span[2]])
    dist = float(np.linalg.norm(span))
    return {
        "position": position.tolist(),
        "focal_point": focal_point.tolist(),
        "view_up": [0.0, 1.0, 0.0],
        "clipping_range": [max(0.01, 0.02 * dist), 10.0 * dist],
    }


def save_camera(camera: vtk.vtkCamera, path: str):
    obj = {
        "position": list(camera.GetPosition()),
        "focal_point": list(camera.GetFocalPoint()),
        "view_up": list(camera.GetViewUp()),
        "clipping_range": list(camera.GetClippingRange()),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_camera(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def apply_camera(camera: vtk.vtkCamera, camdict: dict):
    camera.SetPosition(*camdict["position"])
    camera.SetFocalPoint(*camdict["focal_point"])
    camera.SetViewUp(*camdict["view_up"])
    camera.SetClippingRange(*camdict["clipping_range"])


def write_png(render_window: vtk.vtkRenderWindow, path: str, size=None):
    if size is not None:
        render_window.SetSize(int(size[0]), int(size[1]))
    w2if = vtk.vtkWindowToImageFilter()
    w2if.SetInput(render_window)
    w2if.SetScale(1)
    w2if.SetInputBufferTypeToRGBA()
    w2if.ReadFrontBufferOff()
    w2if.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(path)
    writer.SetInputConnection(w2if.GetOutputPort())
    writer.Write()


def build_scene(
    positions: np.ndarray,
    velocities: Optional[np.ndarray],
    densities: Optional[np.ndarray],
    cfg: dict,
    show_domain: bool = False,
):
    stats = classify_particles(positions, velocities, densities, cfg)
    support_radius = stats["support_radius"]

    props: list[vtk.vtkProp] = []
    # Excluding classified whitewater keeps the liquid shell from inheriting exposed crest blobs.
    if bool(cfg.get("surface_include_foam", False)):
        surface_positions = positions[~stats["spray_mask"]]
    else:
        surface_positions = positions[stats["bulk_mask"]]
    if surface_positions.size:
        if bool(cfg.get("render_volume", False)):
            props.append(make_water_volume_actor(surface_positions, cfg))
        props.append(make_water_surface_actor(surface_positions, cfg))

    foam_positions = positions[stats["foam_mask"]]
    if foam_positions.size:
        props.append(make_point_actor(foam_positions, 0.026 * support_radius, (0.82, 0.92, 1.0), 0.06))
        props.append(make_point_actor(foam_positions, 0.012 * support_radius, (0.95, 0.98, 1.0), 0.18))

    spray_positions = positions[stats["spray_mask"]]
    if spray_positions.size:
        props.append(make_point_actor(spray_positions, 0.018 * support_radius, (0.86, 0.95, 1.0), 0.10))
        props.append(make_point_actor(spray_positions, 0.008 * support_radius, (1.0, 1.0, 1.0), 0.72))

    if show_domain and cfg.get("domain_min") is not None and cfg.get("domain_max") is not None:
        props.append(make_domain_wireframe(cfg["domain_min"], cfg["domain_max"]))

    return props, stats


def render_snapshot(
    snapshot_path: str,
    camera_file: str,
    cfg: dict,
    out_png: Optional[str] = None,
    size=(1280, 720),
    show_domain: bool = False,
    interactive: bool = False,
):
    camera_path = os.path.abspath(camera_file)
    data = load_snapshot(snapshot_path)
    positions = data["positions"]
    velocities = data.get("velocities")
    densities = data.get("densities")

    renderer, render_window = setup_renderer()
    render_window.SetSize(int(size[0]), int(size[1]))
    if not interactive:
        render_window.OffScreenRenderingOn()

    props, stats = build_scene(positions, velocities, densities, cfg, show_domain=show_domain)
    for prop in props:
        if isinstance(prop, vtk.vtkVolume):
            renderer.AddVolume(prop)
        else:
            renderer.AddActor(prop)

    if os.path.exists(camera_path):
        camdict = load_camera(camera_path)
    else:
        camdict = compute_default_camera(positions, cfg)
    apply_camera(renderer.GetActiveCamera(), camdict)
    renderer.ResetCameraClippingRange()

    if interactive:
        iren = vtk.vtkRenderWindowInteractor()
        iren.SetRenderWindow(render_window)
        iren.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())

        def save_current_camera():
            save_camera(renderer.GetActiveCamera(), camera_path)
            print(f"Saved camera to {camera_path}")

        def on_keypress(obj, ev):
            key = obj.GetKeySym()
            if key == "s":
                save_current_camera()
                iren.ExitCallback()
            elif key == "p":
                preview_path = os.path.splitext(camera_path)[0] + "_preview.png"
                render_window.Render()
                write_png(render_window, preview_path, size=size)
                print(f"Saved preview image to {preview_path}")

        def on_close(obj, ev):
            save_current_camera()
            iren.TerminateApp()

        iren.AddObserver("KeyPressEvent", on_keypress)
        render_window.AddObserver("WindowCloseEvent", on_close)
        print(
            "Particle split:",
            f"bulk={int(stats['bulk_mask'].sum())}",
            f"foam={int(stats['foam_mask'].sum())}",
            f"spray={int(stats['spray_mask'].sum())}",
            f"agitation_mean={float(np.mean(stats['agitation'])):.3f}",
        )
        render_window.Render()
        iren.Initialize()
        iren.Start()
        # Ensure camera is persisted even if WindowCloseEvent is not emitted.
        save_current_camera()
        return

    render_window.Render()
    if out_png is not None:
        write_png(render_window, out_png, size=size)


def resolve_snapshot_paths(input_dir: str, steps: list[int]) -> tuple[list[str], list[int]]:
    paths: list[str] = []
    chosen_steps: list[int] = []
    for step in steps:
        snap = os.path.join(input_dir, f"snapshot_{step:05d}.npz")
        if os.path.exists(snap):
            paths.append(snap)
            chosen_steps.append(step)
    return paths, chosen_steps


def batch_render(
    input_dir: str,
    start: int,
    end: int,
    step: int,
    frame: Optional[int],
    camera_file: str,
    outdir: str,
    cfg: dict,
    ffmpeg_output: Optional[str],
    size=(1280, 720),
    show_domain: bool = False,
):
    camera_path = os.path.abspath(camera_file)
    os.makedirs(outdir, exist_ok=True)

    snaps = sorted(glob(os.path.join(input_dir, "snapshot_*.npz")))
    if not snaps:
        raise RuntimeError(f"No snapshot_*.npz in {input_dir}")

    steps = [frame] if frame is not None else list(range(start, end + 1, step))
    chosen_paths, chosen_steps = resolve_snapshot_paths(input_dir, steps)
    if not chosen_paths:
        raise RuntimeError("No matching snapshots found for the requested steps")

    first_data = load_snapshot(chosen_paths[0])
    if os.path.exists(camera_path):
        camdict = load_camera(camera_path)
    else:
        camdict = compute_default_camera(first_data["positions"], cfg)
        with open(camera_path, "w", encoding="utf-8") as f:
            json.dump(camdict, f, indent=2)
        print(f"Camera file not found; wrote default camera to {camera_path}")

    renderer, render_window = setup_renderer()
    render_window.OffScreenRenderingOn()
    render_window.SetSize(int(size[0]), int(size[1]))

    for idx, (snap, snap_step) in enumerate(zip(chosen_paths, chosen_steps)):
        data = load_snapshot(snap)
        positions = data["positions"]
        velocities = data.get("velocities")
        densities = data.get("densities")
        print(f"Rendering step {snap_step:05d} from {snap} ({idx + 1}/{len(chosen_paths)})")

        renderer.RemoveAllViewProps()
        props, stats = build_scene(positions, velocities, densities, cfg, show_domain=show_domain)
        for prop in props:
            if isinstance(prop, vtk.vtkVolume):
                renderer.AddVolume(prop)
            else:
                renderer.AddActor(prop)
        apply_camera(renderer.GetActiveCamera(), camdict)
        renderer.ResetCameraClippingRange()
        render_window.Render()

        outpath = os.path.join(outdir, f"frame_{idx:05d}.png")
        write_png(render_window, outpath, size=size)
        print(
            "  split:",
            f"bulk={int(stats['bulk_mask'].sum())}",
            f"foam={int(stats['foam_mask'].sum())}",
            f"spray={int(stats['spray_mask'].sum())}",
        )

    if ffmpeg_output and frame is None:
        cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            "30",
            "-i",
            os.path.join(outdir, "frame_%05d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            ffmpeg_output,
        ]
        print("Running ffmpeg to assemble video...")
        subprocess.check_call(cmd)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=str, help="Single snapshot file for preview")
    p.add_argument("--input-dir", type=str, help="Directory with snapshot_*.npz files")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--render", action="store_true")
    p.add_argument("--frame", type=int, default=None, help="Render exactly one snapshot step from --input-dir")
    p.add_argument("--camera-file", type=str, default="camera.json")
    p.add_argument("--outdir", type=str, default="frames")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=500)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--ffmpeg-output", type=str, default=None)
    p.add_argument("--size", type=int, nargs=2, default=(1280, 720))
    p.add_argument("--show-domain", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_scene_config(args.snapshot, args.input_dir)

    if args.preview:
        if not args.snapshot:
            print("Provide --snapshot for preview")
            sys.exit(1)
        render_snapshot(
            args.snapshot,
            args.camera_file,
            cfg,
            size=tuple(args.size),
            show_domain=args.show_domain,
            interactive=True,
        )
        print("Preview finished. Use the saved camera file to render with --render.")
        return

    if args.render:
        if not args.input_dir:
            print("Provide --input-dir for batch render")
            sys.exit(1)
        batch_render(
            args.input_dir,
            args.start,
            args.end,
            args.step,
            args.frame,
            args.camera_file,
            args.outdir,
            cfg,
            args.ffmpeg_output,
            size=tuple(args.size),
            show_domain=args.show_domain,
        )
        print("Render complete.")
        return

    print("Nothing to do. Use --preview or --render.")


if __name__ == "__main__":
    main()
