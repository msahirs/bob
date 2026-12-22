from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

from hagelslag.rendering import (
    CameraState,
    DiffuseState,
    FluidConfig,
    classify_whitewater_fast,
    load_frame,
    load_frame_positions,
    snapshot_path,
)
from render_plotoptix import DensitySurfaceExtractor, PlotOptiXRenderOptions


def mesh_to_polydata(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray | None) -> vtk.vtkPolyData:
    poly = vtk.vtkPolyData()

    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(vertices, dtype=np.float32), deep=True))
    poly.SetPoints(points)

    connectivity = numpy_to_vtkIdTypeArray(np.ascontiguousarray(faces.reshape(-1), dtype=np.int64), deep=True)
    offsets = numpy_to_vtkIdTypeArray(np.arange(0, 3 * faces.shape[0] + 1, 3, dtype=np.int64), deep=True)
    cells = vtk.vtkCellArray()
    cells.SetData(offsets, connectivity)
    poly.SetPolys(cells)

    if normals is not None:
        vtk_normals = numpy_to_vtk(np.ascontiguousarray(normals, dtype=np.float32), deep=True)
        vtk_normals.SetName("Normals")
        poly.GetPointData().SetNormals(vtk_normals)

    return poly


def make_poly_actor(poly: vtk.vtkPolyData, color: tuple[float, float, float], opacity: float = 1.0) -> vtk.vtkActor:
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*color)
    prop.SetOpacity(opacity)
    prop.SetInterpolationToPhong()
    prop.SetSpecular(0.35)
    prop.SetSpecularPower(32.0)
    prop.SetDiffuse(0.85)
    prop.SetAmbient(0.08)
    return actor


def make_domain_actor(config: FluidConfig) -> vtk.vtkActor:
    cube = vtk.vtkCubeSource()
    center = 0.5 * (config.domain_min + config.domain_max)
    span = config.domain_max - config.domain_min
    cube.SetCenter(float(center[0]), float(center[1]), float(center[2]))
    cube.SetXLength(float(span[0]))
    cube.SetYLength(float(span[1]))
    cube.SetZLength(float(span[2]))

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(cube.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetRepresentationToWireframe()
    prop.SetColor(0.72, 0.76, 0.82)
    prop.SetLineWidth(2.2)
    prop.SetOpacity(1.0)
    return actor


def make_plane_actor(origin: tuple[float, float, float], p1: tuple[float, float, float], p2: tuple[float, float, float], color: tuple[float, float, float]) -> vtk.vtkActor:
    plane = vtk.vtkPlaneSource()
    plane.SetOrigin(*origin)
    plane.SetPoint1(*p1)
    plane.SetPoint2(*p2)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(plane.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*color)
    prop.SetInterpolationToPhong()
    prop.SetSpecular(0.05)
    prop.SetDiffuse(0.9)
    prop.SetAmbient(0.15)
    return actor


def add_room_actors(renderer: vtk.vtkRenderer, config: FluidConfig) -> None:
    span = config.domain_max - config.domain_min
    floor_y = float(config.domain_min[1]) - 0.005 * float(span[1])
    wall_height = 2.35 * float(span[1])
    x_pad = 1.55 * float(span[0])
    z_front_pad = 1.45 * float(span[2])
    z_back_pad = 1.35 * float(span[2])

    floor_origin = (
        float(config.domain_min[0] - x_pad),
        floor_y,
        float(config.domain_min[2] - z_back_pad),
    )
    floor_p1 = (
        float(config.domain_max[0] + x_pad),
        floor_y,
        float(config.domain_min[2] - z_back_pad),
    )
    floor_p2 = (
        float(config.domain_min[0] - x_pad),
        floor_y,
        float(config.domain_max[2] + z_front_pad),
    )
    renderer.AddActor(make_plane_actor(floor_origin, floor_p1, floor_p2, (0.88, 0.89, 0.90)))

    back_origin = floor_origin
    back_p1 = (
        float(config.domain_max[0] + x_pad),
        floor_y,
        float(config.domain_min[2] - z_back_pad),
    )
    back_p2 = (
        float(config.domain_min[0] - x_pad),
        floor_y + wall_height,
        float(config.domain_min[2] - z_back_pad),
    )
    renderer.AddActor(make_plane_actor(back_origin, back_p1, back_p2, (0.94, 0.95, 0.96)))

    side_origin = (
        float(config.domain_max[0] + x_pad),
        floor_y,
        float(config.domain_min[2] - z_back_pad),
    )
    side_p1 = (
        float(config.domain_max[0] + x_pad),
        floor_y,
        float(config.domain_max[2] + z_front_pad),
    )
    side_p2 = (
        float(config.domain_max[0] + x_pad),
        floor_y + wall_height,
        float(config.domain_min[2] - z_back_pad),
    )
    renderer.AddActor(make_plane_actor(side_origin, side_p1, side_p2, (0.90, 0.92, 0.94)))


def add_diffuse_actor(renderer: vtk.vtkRenderer, diffuse: DiffuseState) -> None:
    if diffuse.positions.shape[0] == 0:
        return

    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(diffuse.positions, dtype=np.float32), deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)

    glyph = vtk.vtkVertexGlyphFilter()
    glyph.SetInputData(poly)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(glyph.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(0.98, 0.98, 1.0)
    prop.SetPointSize(3.0)
    prop.RenderPointsAsSpheresOn()
    renderer.AddActor(actor)


def add_lights(renderer: vtk.vtkRenderer, config: FluidConfig) -> None:
    span = config.domain_max - config.domain_min
    center = 0.5 * (config.domain_min + config.domain_max)

    key = vtk.vtkLight()
    key.SetPositional(True)
    key.SetPosition(
        float(config.domain_min[0] + 0.66 * span[0]),
        float(config.domain_max[1] + 0.36 * span[1]),
        float(config.domain_max[2] + 0.10 * span[2]),
    )
    key.SetFocalPoint(float(center[0]), float(center[1]), float(center[2]))
    key.SetConeAngle(28.0)
    key.SetIntensity(1.35)
    key.SetColor(1.0, 0.98, 0.94)
    renderer.AddLight(key)

    fill = vtk.vtkLight()
    fill.SetPositional(True)
    fill.SetPosition(
        float(config.domain_max[0] + 0.50 * span[0]),
        float(config.domain_max[1] + 0.25 * span[1]),
        float(config.domain_min[2] + 0.86 * span[2]),
    )
    fill.SetFocalPoint(float(center[0]), float(center[1]), float(center[2]))
    fill.SetConeAngle(55.0)
    fill.SetIntensity(0.18)
    fill.SetColor(0.85, 0.90, 1.0)
    renderer.AddLight(fill)

    rim = vtk.vtkLight()
    rim.SetPositional(True)
    rim.SetPosition(
        float(config.domain_min[0] - 0.18 * span[0]),
        float(config.domain_max[1] + 0.40 * span[1]),
        float(config.domain_min[2] - 0.20 * span[2]),
    )
    rim.SetFocalPoint(float(center[0]), float(center[1]), float(center[2]))
    rim.SetConeAngle(45.0)
    rim.SetIntensity(0.08)
    rim.SetColor(0.75, 0.82, 1.0)
    renderer.AddLight(rim)


def save_camera(renderer: vtk.vtkRenderer, camera_json: Path) -> None:
    renderer.ResetCameraClippingRange()
    state = CameraState.from_vtk_camera(renderer.GetActiveCamera())
    state.to_json(camera_json)
    print(f"Saved camera to {camera_json}")


def apply_camera(renderer: vtk.vtkRenderer, camera_json: Path) -> None:
    camera = renderer.GetActiveCamera()
    if camera_json.exists():
        state = CameraState.from_json(camera_json)
        camera.SetPosition(*state.position)
        camera.SetFocalPoint(*state.focal_point)
        camera.SetViewUp(*state.view_up)
        camera.SetClippingRange(*state.clipping_range)
    else:
        renderer.ResetCamera()
    renderer.ResetCameraClippingRange()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive camera preview and saver.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--camera-json", type=Path, default=Path("outputs/render_test_camera.json"))
    parser.add_argument("--step", type=int, default=500)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--diffuse-mode", choices=("fast", "none"), default="fast")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = FluidConfig.from_json(args.input_dir / "config.json")
    path = snapshot_path(args.input_dir, args.step)

    if args.diffuse_mode == "fast":
        frame = load_frame(path)
        surface_positions, diffuse = classify_whitewater_fast(frame, config)
    else:
        surface_positions, diffuse = load_frame_positions(path).positions, DiffuseState()

    extractor = DensitySurfaceExtractor(config, PlotOptiXRenderOptions())
    mesh = extractor.extract(surface_positions)
    poly = mesh_to_polydata(mesh.vertices, mesh.faces, mesh.normals)

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0.90, 0.92, 0.96)
    renderer.SetBackground2(0.78, 0.82, 0.88)
    renderer.GradientBackgroundOn()
    renderer.UseFXAAOn()

    add_room_actors(renderer, config)
    renderer.AddActor(make_domain_actor(config))
    renderer.AddActor(make_poly_actor(poly, (0.58, 0.78, 0.96), opacity=0.34))
    add_diffuse_actor(renderer, diffuse)
    add_lights(renderer, config)

    render_window = vtk.vtkRenderWindow()
    render_window.SetWindowName("Camera Preview")
    render_window.SetSize(args.width, args.height)
    render_window.AddRenderer(renderer)

    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(render_window)
    style = vtk.vtkInteractorStyleTrackballCamera()
    interactor.SetInteractorStyle(style)

    help_actor = vtk.vtkTextActor()
    help_actor.SetInput(
        "Mouse: orbit / pan / zoom\n"
        "s: save camera now\n"
        "q or close window: save and exit"
    )
    help_actor.SetPosition(20, 20)
    help_prop = help_actor.GetTextProperty()
    help_prop.SetFontSize(20)
    help_prop.SetColor(1.0, 1.0, 1.0)
    help_prop.SetBackgroundColor(0.0, 0.0, 0.0)
    help_prop.SetBackgroundOpacity(0.35)
    renderer.AddActor2D(help_actor)

    def on_key_press(_obj: object, _event: str) -> None:
        key = interactor.GetKeySym()
        if key.lower() == "s":
            save_camera(renderer, args.camera_json)
            help_actor.SetInput(
                f"Saved to {args.camera_json}\n"
                "Mouse: orbit / pan / zoom\n"
                "q or close window: save and exit"
            )
            render_window.Render()

    style.AddObserver("KeyPressEvent", on_key_press)

    apply_camera(renderer, args.camera_json)
    render_window.Render()
    interactor.Initialize()
    interactor.Start()
    save_camera(renderer, args.camera_json)


if __name__ == "__main__":
    main()
