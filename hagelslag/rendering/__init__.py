from __future__ import annotations

from importlib import import_module


_DATASET_EXPORTS = {
    "CameraState",
    "FluidConfig",
    "FluidFrame",
    "load_frame_by_step",
    "load_frame_path",
    "load_frames",
    "load_frames_from_paths",
    "load_frames_until_step",
}
_DIFFUSE_EXPORTS = {
    "DiffuseOptions",
    "DiffuseSimulator",
    "SPlisWhitewaterSimulator",
    "DiffuseState",
    "classify_whitewater_fast",
}

__all__ = sorted(_DATASET_EXPORTS | _DIFFUSE_EXPORTS)


def __getattr__(name: str):
    module_name = "dataset" if name in _DATASET_EXPORTS else "diffuse" if name in _DIFFUSE_EXPORTS else None
    if module_name is None:
        raise AttributeError(name)
    value = getattr(import_module(f"{__name__}.{module_name}"), name)
    globals()[name] = value
    return value
