from __future__ import annotations

"""Pure-GPU marching-cubes fluid renderer for SPH snapshots + SPlisHSPlasH foam.

The fluid surface is reconstructed every frame entirely on the GPU:

1. Particles are additively splatted into a density field held as a 2-D atlas
   of Z-slices (vispy's FBOs can only attach Texture2D, so a 3-D texture is
   emulated as tiled slices).
2. The field is smoothed with GPU weighted-Laplacian passes.
3. Marching cubes runs as a vertex-pulling draw: one draw of
   ``num_voxels * 15`` vertices, each vertex looking up the MC triangle table
   and placing itself on the isosurface by interpolating the voxel's corner
   densities. Real triangles with geometric derivative normals come out, giving the
   crisp refractive surface a volumetric raymarch cannot.
4. The mesh is shaded with Fresnel reflection/refraction, Beer-Lambert depth
   colour, a studio environment, a glass tank, and a fluid-cast floor shadow.

Whitewater (spray/foam/bubbles) stays particle data, drawn as alpha-composited
billboards. Everything is GPU-resident; the CPU only loads files and uploads
raw particle arrays.
"""

import argparse
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from vispy import app, gloo

from render_plotoptix import (
    CameraStateLite,
    FluidConfigLite,
    _load_frame_path_lite,
    _load_splishsplash_diffuse,
    encode_mp4,
)
from marching_cubes_tables import CORNER_OFFSETS, EDGE_VERTS, TRI_TABLE


# --------------------------------------------------------------------------
# Camera helpers
# --------------------------------------------------------------------------
def make_view_matrix(camera: CameraStateLite) -> np.ndarray:
    eye = np.asarray(camera.position, dtype=np.float32)
    target = np.asarray(camera.focal_point, dtype=np.float32)
    up = np.asarray(camera.view_up, dtype=np.float32)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    side = np.cross(forward, up)
    side /= np.linalg.norm(side)
    corrected_up = np.cross(side, forward)
    matrix = np.eye(4, dtype=np.float32)
    matrix[0, :3] = side
    matrix[1, :3] = corrected_up
    matrix[2, :3] = -forward
    matrix[0, 3] = -np.dot(side, eye)
    matrix[1, 3] = -np.dot(corrected_up, eye)
    matrix[2, 3] = np.dot(forward, eye)
    return matrix.T.copy()


def make_projection_matrix(width: int, height: int, fov_degrees: float = 45.0) -> np.ndarray:
    near, far = 0.008, 16.0
    focal = 1.0 / np.tan(np.deg2rad(fov_degrees) * 0.5)
    aspect = width / height
    matrix = np.zeros((4, 4), dtype=np.float32)
    matrix[0, 0] = focal / aspect
    matrix[1, 1] = focal
    matrix[2, 2] = (far + near) / (near - far)
    matrix[2, 3] = (2.0 * far * near) / (near - far)
    matrix[3, 2] = -1.0
    return matrix.T.copy()


# --------------------------------------------------------------------------
# Density field construction (particle splat + weighted-Laplacian smoothing)
# --------------------------------------------------------------------------
SPLAT_VERTEX = """
#version 120
attribute vec3 a_position;
uniform vec3 u_domain_min;
uniform vec3 u_domain_max;
uniform vec3 u_grid;
uniform vec2 u_atlas_size;
uniform float u_tiles_x;
uniform float u_splat_voxels;
varying float v_slice_frac;
void main() {
    vec3 q = clamp((a_position - u_domain_min) / (u_domain_max - u_domain_min), 0.0, 1.0);
    float slice_f = q.z * (u_grid.z - 1.0);
    float slice = floor(slice_f + 0.5);
    v_slice_frac = slice_f - slice;
    float tile_x = mod(slice, u_tiles_x);
    float tile_y = floor(slice / u_tiles_x);
    vec2 pixel = vec2(tile_x * u_grid.x + q.x * (u_grid.x - 1.0),
                      tile_y * u_grid.y + q.y * (u_grid.y - 1.0));
    gl_Position = vec4(pixel / u_atlas_size * 2.0 - 1.0, 0.0, 1.0);
    gl_PointSize = 2.0 * u_splat_voxels;
}
"""

SPLAT_FRAGMENT = """
#version 120
varying float v_slice_frac;
void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(p, p);
    if (r2 > 1.0) discard;
    float radial = exp(-2.2 * r2);
    float axial = exp(-2.2 * v_slice_frac * v_slice_frac);
    gl_FragColor = vec4(radial * axial, 0.0, 0.0, 1.0);
}
"""

QUAD_VERTEX = """
#version 120
attribute vec2 a_position;
varying vec2 v_uv;
void main() { gl_Position = vec4(a_position, 0.0, 1.0); v_uv = 0.5 * (a_position + 1.0); }
"""

SMOOTH_FRAGMENT = """
#version 120
uniform sampler2D u_source;
uniform vec2 u_atlas_size;
uniform vec3 u_grid;
uniform float u_tiles_x;
varying vec2 v_uv;
float fetch3(vec3 c) {
    c = clamp(c, vec3(0.0), u_grid - 1.0);
    float tile_x = mod(c.z, u_tiles_x);
    float tile_y = floor(c.z / u_tiles_x);
    vec2 pixel = vec2(tile_x * u_grid.x + c.x + 0.5, tile_y * u_grid.y + c.y + 0.5);
    return texture2D(u_source, pixel / u_atlas_size).r;
}
void main() {
    vec2 pixel = floor(v_uv * u_atlas_size);
    float tile_x = floor(pixel.x / u_grid.x);
    float tile_y = floor(pixel.y / u_grid.y);
    vec3 c = vec3(mod(pixel.x, u_grid.x), mod(pixel.y, u_grid.y), tile_y * u_tiles_x + tile_x);
    // One Jacobi step of an isotropic weighted 3-D Laplacian. Unlike
    // axis-separable Gaussian filtering this smooths all six voxel neighbours
    // equally, removing the directional stair-stepping visible on the fluid
    // boundary before marching cubes extracts it.
    float centre = fetch3(c);
    float neighbours = fetch3(c + vec3(1.0, 0.0, 0.0))
                     + fetch3(c - vec3(1.0, 0.0, 0.0))
                     + fetch3(c + vec3(0.0, 1.0, 0.0))
                     + fetch3(c - vec3(0.0, 1.0, 0.0))
                     + fetch3(c + vec3(0.0, 0.0, 1.0))
                     + fetch3(c - vec3(0.0, 0.0, 1.0));
    float d = 0.40 * centre + 0.10 * neighbours;
    gl_FragColor = vec4(d, 0.0, 0.0, 1.0);
}
"""


# --------------------------------------------------------------------------
# GPU marching cubes (vertex pulling) + surface shading
# --------------------------------------------------------------------------
# Shared GLSL: sample the density atlas (nearest-sampled, so trilinear is done
# by hand) and derive world position / normal on the isosurface.
MC_COMMON = """
uniform sampler2D u_density;
uniform vec2 u_atlas_size;
uniform vec3 u_grid;
uniform float u_tiles_x;
uniform vec3 u_domain_min;
uniform vec3 u_domain_max;

float texel(vec3 c) {
    // Force density to zero in the one-voxel shell at the grid boundary so the
    // isosurface always finds a crossing there: this CAPS the fluid against the
    // domain walls/floor, closing the mesh into a solid body instead of an open
    // shell that reads as hollow when seen edge-on through a wall.
    if (any(lessThan(c, vec3(0.5))) || any(greaterThan(c, u_grid - 1.5)))
        return 0.0;
    c = clamp(c, vec3(0.0), u_grid - 1.0);
    float tx = mod(c.z, u_tiles_x);
    float ty = floor(c.z / u_tiles_x);
    vec2 uv = vec2(tx * u_grid.x + c.x + 0.5, ty * u_grid.y + c.y + 0.5) / u_atlas_size;
    return texture2D(u_density, uv).r;
}

// Trilinear density sample at grid coordinate c (may be fractional).
float sample_density(vec3 c) {
    vec3 c0 = floor(c);
    vec3 f = c - c0;
    float x0 = c0.x, y0 = c0.y, z0 = c0.z;
    float x1 = x0 + 1.0, y1 = y0 + 1.0, z1 = z0 + 1.0;
    float c000 = texel(vec3(x0, y0, z0));
    float c100 = texel(vec3(x1, y0, z0));
    float c010 = texel(vec3(x0, y1, z0));
    float c110 = texel(vec3(x1, y1, z0));
    float c001 = texel(vec3(x0, y0, z1));
    float c101 = texel(vec3(x1, y0, z1));
    float c011 = texel(vec3(x0, y1, z1));
    float c111 = texel(vec3(x1, y1, z1));
    float a = mix(mix(c000, c100, f.x), mix(c010, c110, f.x), f.y);
    float b = mix(mix(c001, c101, f.x), mix(c011, c111, f.x), f.y);
    return mix(a, b, f.z);
}

"""

MC_VERTEX = """
#version 330
""" + MC_COMMON + """
in float a_dummy;               // one entry per emitted vertex, sets draw count
uniform sampler2D u_tri_table;  // 16 x 256, edge indices (float), -1 terminated
uniform sampler2D u_edge_verts; // 2 x 12, the two corner ids per edge
uniform sampler2D u_corner_off; // 3 x 8, corner (x,y,z) offsets
uniform sampler2D u_tank_positions;
uniform sampler2D u_tank_normals;
uniform int u_fluid_vertex_count;
uniform int u_show_tank;
uniform vec3 u_active_min;
uniform vec3 u_active_max;
uniform float u_iso;
uniform mat4 u_view;
uniform mat4 u_projection;

out vec3 v_world;
flat out int v_valid;
flat out int v_tank;
flat out vec3 v_tank_normal;

float tri_entry(int cube, int i) {
    return texture(u_tri_table, (vec2(float(i), float(cube)) + 0.5) / vec2(16.0, 256.0)).r;
}
vec3 corner_offset(int corner) {
    return vec3(
        texture(u_corner_off, (vec2(0.5, float(corner) + 0.5)) / vec2(3.0, 8.0)).r,
        texture(u_corner_off, (vec2(1.5, float(corner) + 0.5)) / vec2(3.0, 8.0)).r,
        texture(u_corner_off, (vec2(2.5, float(corner) + 0.5)) / vec2(3.0, 8.0)).r);
}
vec2 edge_corners(int edge) {
    return vec2(
        texture(u_edge_verts, (vec2(0.5, float(edge) + 0.5)) / vec2(2.0, 12.0)).r,
        texture(u_edge_verts, (vec2(1.5, float(edge) + 0.5)) / vec2(2.0, 12.0)).r);
}

void main() {
    int id = gl_VertexID;
    if (id >= u_fluid_vertex_count) {
        if (u_show_tank == 0) {
            v_valid = 0;
            v_tank = 0;
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
        }
        int tank_vertex = id - u_fluid_vertex_count;
        v_world = texelFetch(u_tank_positions, ivec2(tank_vertex, 0), 0).xyz;
        v_tank_normal = texelFetch(u_tank_normals, ivec2(tank_vertex, 0), 0).xyz;
        v_tank = 1;
        v_valid = 1;
        gl_Position = u_projection * u_view * vec4(v_world, 1.0);
        return;
    }
    v_tank = 0;
    v_tank_normal = vec3(0.0);
    int voxel = id / 15;
    int slot = id % 15;

    // Decode voxel index into integer grid coordinates over the active region.
    ivec3 cells = ivec3(max(u_active_max - u_active_min, vec3(1.0)));
    int nx = cells.x, ny = cells.y;
    ivec3 vc = ivec3(voxel % nx, (voxel / nx) % ny, voxel / (nx * ny));
    vec3 base = u_active_min + vec3(vc);

    // Cube configuration from the 8 corner densities.
    int cube = 0;
    for (int i = 0; i < 8; ++i) {
        vec3 gc = base + corner_offset(i);
        if (sample_density(gc) > u_iso) cube |= (1 << i);
    }

    float e = tri_entry(cube, slot);
    if (e < 0.0) { v_valid = 0; gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    v_valid = 1;

    int edge = int(e + 0.5);
    vec2 ec = edge_corners(edge);
    vec3 ca = base + corner_offset(int(ec.x + 0.5));
    vec3 cb = base + corner_offset(int(ec.y + 0.5));
    float da = sample_density(ca);
    float db = sample_density(cb);
    float t = clamp((u_iso - da) / (db - da + 1e-6), 0.0, 1.0);
    vec3 gc = mix(ca, cb, t);           // grid-space isosurface vertex

    // Grid coord -> world.
    vec3 world = u_domain_min + gc / (u_grid - 1.0) * (u_domain_max - u_domain_min);
    v_world = world;

    gl_Position = u_projection * u_view * vec4(world, 1.0);
}
"""

MC_FRAGMENT = """
#version 330
""" + MC_COMMON + """
uniform vec3 u_eye;
in vec3 v_world;
flat in int v_valid;
flat in int v_tank;
flat in vec3 v_tank_normal;
out vec4 o_color;

// ---- environment ----
vec3 sky(vec3 d) {
    float h = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 zenith  = vec3(0.55, 0.70, 0.92);
    vec3 mid     = vec3(0.82, 0.89, 0.97);
    vec3 horizon = vec3(0.97, 0.98, 1.00);
    vec3 col = h > 0.5 ? mix(mid, zenith, (h - 0.5) * 2.0) : mix(horizon, mid, h * 2.0);
    vec3 key = normalize(vec3(-0.3, 0.7, 0.5));
    col += vec3(0.28, 0.26, 0.20) * pow(max(dot(d, key), 0.0), 6.0);
    return col;
}

vec3 ground(vec3 p) {
    vec2 c = 0.5 * (u_domain_min.xz + u_domain_max.xz);
    float radial = length(p.xz - c);
    float extent = max(u_domain_max.x - u_domain_min.x, u_domain_max.z - u_domain_min.z);
    float pool = 1.0 - smoothstep(0.0, 2.4 * extent, radial);
    vec3 col = mix(vec3(0.70, 0.75, 0.82), vec3(0.92, 0.94, 0.97), pool);
    return col;
}

vec3 environment(vec3 origin, vec3 d) {
    if (d.y < -0.0005) {
        float t = (u_domain_min.y - 0.02 - origin.y) / d.y;
        if (t > 0.0) {
            vec3 hit = origin + d * t;
            float grazing = smoothstep(0.0, 0.12, -d.y);
            return mix(sky(d), ground(hit), grazing);
        }
    }
    return sky(d);
}

// Estimate how much water is behind this surface point along a direction, by
// marching the density field, for Beer-Lambert depth colour.
float water_thickness(vec3 world, vec3 dir) {
    vec3 scale = (u_grid - 1.0) / (u_domain_max - u_domain_min);
    float span = max(u_domain_max.x - u_domain_min.x, u_domain_max.y - u_domain_min.y);
    float step = span / 48.0;
    float thick = 0.0;
    vec3 s = world + dir * step * 0.5;
    for (int i = 0; i < 48; ++i) {
        if (any(lessThan(s, u_domain_min)) || any(greaterThan(s, u_domain_max))) break;
        vec3 gc = (s - u_domain_min) * scale;
        if (sample_density(gc) > 0.5) thick += step;
        s += dir * step;
    }
    return thick;
}

void main() {
    if (v_valid == 0) discard;
    if (v_tank != 0) {
        vec3 light_dir = normalize(vec3(-0.3, 0.7, 0.5));
        float diffuse = 0.35 + 0.65 * abs(dot(normalize(v_tank_normal), light_dir));
        o_color = vec4(vec3(0.72, 0.80, 0.88) * diffuse, 1.0);
        return;
    }
    vec3 view_dir = normalize(u_eye - v_world);
    // Field gradients are noisy at atlas tile boundaries even when the MC
    // triangles themselves are continuous. Derive the shading normal from the
    // generated surface, which is stable across the complete triangle mesh.
    vec3 n = normalize(cross(dFdx(v_world), dFdy(v_world)));
    if (dot(n, view_dir) < 0.0) n = -n;
    vec3 d = -view_dir;

    float cos_i = clamp(dot(n, view_dir), 0.0, 1.0);
    float r0 = 0.02;
    float fresnel = r0 + (1.0 - r0) * pow(1.0 - cos_i, 5.0);

    vec3 reflect_dir = reflect(d, n);
    vec3 refract_dir = refract(d, n, 1.0 / 1.333);
    bool tir = dot(refract_dir, refract_dir) < 1e-6;

    vec3 reflected = environment(v_world, reflect_dir);

    // Depth colour with a thickness floor so even a shallow, clear pool keeps a
    // visible aqua body instead of dissolving into the ground/sky seen through
    // it. A distinct base tint dominates so water always reads as water.
    float thickness = water_thickness(v_world, tir ? d : refract_dir) + 0.06;
    vec3 absorption = exp(-thickness * vec3(6.0, 2.6, 1.6));
    vec3 behind = environment(v_world, tir ? reflect_dir : refract_dir);
    vec3 deep_tint = vec3(0.025, 0.14, 0.23);
    vec3 shallow_tint = vec3(0.17, 0.49, 0.63);
    // Blend from the shallow aqua (thin water) toward deep blue (thick water).
    vec3 body = mix(deep_tint, shallow_tint, absorption);
    // Keep only a little of the true background transmission so the strong body
    // colour is never fully washed out by a bright floor behind thin water.
    vec3 refracted = mix(body, behind, 0.38 * absorption);

    vec3 light = normalize(vec3(-0.35, 0.55, 1.0));
    float spec = pow(max(dot(n, normalize(view_dir + light)), 0.0), 220.0);

    // Cap the Fresnel reflection so grazing surfaces don't blow out to pure sky
    // and vanish against the bright background.
    float reflect_weight = tir ? 1.0 : min(fresnel, 0.5);
    vec3 col = mix(refracted, reflected, reflect_weight);
    col += 1.1 * spec * vec3(1.0, 0.98, 0.94);
    o_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


# --------------------------------------------------------------------------
# Background pass (environment behind / around the mesh) + glass tank
# --------------------------------------------------------------------------
BACKGROUND_FRAGMENT = """
#version 330
""" + MC_COMMON + """
uniform vec3 u_eye;
uniform vec3 u_forward;
uniform vec3 u_right;
uniform vec3 u_up;
uniform float u_aspect;
uniform float u_tan_half_fov;
uniform float u_show_glass;
in vec2 v_uv;
out vec4 o_color;

vec3 sky(vec3 d) {
    float h = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 zenith  = vec3(0.55, 0.70, 0.92);
    vec3 mid     = vec3(0.82, 0.89, 0.97);
    vec3 horizon = vec3(0.97, 0.98, 1.00);
    vec3 col = h > 0.5 ? mix(mid, zenith, (h - 0.5) * 2.0) : mix(horizon, mid, h * 2.0);
    vec3 key = normalize(vec3(-0.3, 0.7, 0.5));
    col += vec3(0.28, 0.26, 0.20) * pow(max(dot(d, key), 0.0), 6.0);
    return col;
}
vec3 ground(vec3 p) {
    vec2 c = 0.5 * (u_domain_min.xz + u_domain_max.xz);
    float radial = length(p.xz - c);
    float extent = max(u_domain_max.x - u_domain_min.x, u_domain_max.z - u_domain_min.z);
    float pool = 1.0 - smoothstep(0.0, 2.4 * extent, radial);
    vec3 col = mix(vec3(0.70, 0.75, 0.82), vec3(0.92, 0.94, 0.97), pool);
    return col;
}
vec3 environment(vec3 origin, vec3 d) {
    if (d.y < -0.0005) {
        float t = (u_domain_min.y - 0.02 - origin.y) / d.y;
        if (t > 0.0) {
            vec3 hit = origin + d * t;
            float grazing = smoothstep(0.0, 0.12, -d.y);
            return mix(sky(d), ground(hit), grazing);
        }
    }
    return sky(d);
}

bool box(vec3 o, vec3 d, out float a, out float b) {
    vec3 t0 = (u_domain_min - o) / d;
    vec3 t1 = (u_domain_max - o) / d;
    vec3 lo = min(t0, t1), hi = max(t0, t1);
    a = max(max(lo.x, lo.y), lo.z);
    b = min(min(hi.x, hi.y), hi.z);
    return b > max(a, 0.0);
}
vec3 box_face_normal(vec3 q) {
    vec3 c = (u_domain_min + u_domain_max) * 0.5;
    vec3 hs = (u_domain_max - u_domain_min) * 0.5;
    vec3 r = (q - c) / hs;
    vec3 a = abs(r);
    if (a.x >= a.y && a.x >= a.z) return vec3(sign(r.x), 0.0, 0.0);
    if (a.y >= a.z)               return vec3(0.0, sign(r.y), 0.0);
    return vec3(0.0, 0.0, sign(r.z));
}
float box_edge(vec3 q) {
    vec3 dist = min(abs(q - u_domain_min), abs(q - u_domain_max));
    float m0 = min(min(dist.x, dist.y), dist.z);
    float m2 = max(max(dist.x, dist.y), dist.z);
    float m1 = dist.x + dist.y + dist.z - m0 - m2;
    float w = 0.008 * max(u_domain_max.x - u_domain_min.x, u_domain_max.y - u_domain_min.y);
    return 1.0 - smoothstep(0.0, w, m1);
}
vec4 glass(vec3 q, vec3 view_dir) {
    vec3 n = box_face_normal(q);
    float fr = pow(1.0 - abs(dot(n, view_dir)), 3.0);
    float edge = box_edge(q);
    // The structural frame is rendered separately as physical geometry. Do
    // not add a second screen-space edge highlight around the same boundary;
    // that creates the halo seen around the frame.
    vec3 col = vec3(0.78, 0.87, 0.95);
    float alpha = 0.008 + 0.028 * fr;
    return vec4(col, alpha);
}

void main() {
    vec2 p = v_uv * 2.0 - 1.0;
    vec3 d = normalize(u_forward
        + p.x * u_aspect * u_tan_half_fov * u_right
        + p.y * u_tan_half_fov * u_up);
    vec3 col = environment(u_eye, d);
    float a, b;
    if (box(u_eye, d, a, b) && u_show_glass > 0.5) {
        vec4 back = glass(u_eye + d * b, -d);
        col = mix(col, back.rgb, back.a);
        vec4 front = glass(u_eye + d * max(a, 0.0), -d);
        col = mix(col, front.rgb, front.a);
    }
    o_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""

# --------------------------------------------------------------------------
# Whitewater (foam / spray / bubbles) camera-facing billboards
# --------------------------------------------------------------------------
# Whitewater (spray + foam + bubbles) as soft camera-facing billboards, after
# SebLague/Fluid-Sim's BillboardFoam: each particle is a soft round splat with
# per-particle coverage. Composited with ALPHA-OVER (not additive), so stacking
# N particles saturates asymptotically toward the foam colour instead of
# summing past white -- this is why hundreds of thousands of particles read as a
# natural foam film rather than a blown-out wash. Class-dependent size, depth
# bias and colour are selected in the GPU vertex shader from solver-provided
# diffuse type IDs, so all diffuse particles transfer and draw in one pass.
WHITEWATER_VERTEX = """
#version 120
attribute vec3 a_position;
attribute float a_kind;
uniform mat4 u_view;
uniform mat4 u_projection;
uniform float u_particle_radius;
uniform float u_viewport_height;
varying float v_jitter;
varying vec4 v_color;
float hash(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 45.164))) * 43758.5453); }
void main() {
    vec4 view_position = u_view * vec4(a_position, 1.0);
    v_jitter = hash(a_position);
    float size_jitter = 0.7 + 0.6 * v_jitter;
    float radius_scale;
    float depth_bias;
    if (a_kind < 0.5) {
        radius_scale = 0.55;
        depth_bias = 0.0;
        v_color = vec4(0.98, 0.99, 1.00, 0.60);
    } else if (a_kind < 1.5) {
        radius_scale = 0.32;
        depth_bias = 2.0e-4;
        v_color = vec4(0.95, 0.97, 0.99, 0.22);
    } else {
        radius_scale = 0.24;
        depth_bias = 8.0e-5;
        v_color = vec4(0.80, 0.88, 0.95, 0.14);
    }
    gl_Position = u_projection * view_position;
    // Surface foam is stored at the liquid interface, where it can otherwise
    // lose the depth test to the marching-cubes triangles by one ULP.
    gl_Position.z -= depth_bias * gl_Position.w;
    gl_PointSize = u_particle_radius * radius_scale * size_jitter * u_projection[1][1]
                 * u_viewport_height / -view_position.z;
}
"""

WHITEWATER_FRAGMENT = """
#version 120
varying float v_jitter;
varying vec4 v_color;
void main() {
    vec2 offset = gl_PointCoord * 2.0 - vec2(1.0);
    float r2 = dot(offset, offset);
    if (r2 > 1.0) discard;
    float shade = 0.8 + 0.2 * v_jitter;
    float coverage = pow(1.0 - r2, 1.7);
    if (coverage < 0.035) discard;
    gl_FragColor = vec4(v_color.rgb * shade, v_color.a * coverage);
}
"""

TANK_FRAME_VERTEX = """
#version 330
in vec3 a_position;
in vec3 a_normal;
uniform mat4 u_view;
uniform mat4 u_projection;
out vec3 v_normal;
out vec3 v_world;
void main() {
    v_normal = a_normal;
    v_world = a_position;
    gl_Position = u_projection * u_view * vec4(v_world, 1.0);
}
"""

TANK_FRAME_FRAGMENT = """
#version 330
in vec3 v_normal;
in vec3 v_world;
uniform vec3 u_eye;
out vec4 o_color;
void main() {
    vec3 n = normalize(v_normal);
    vec3 light_dir = normalize(vec3(-0.45, 0.8, 0.65));
    vec3 view_dir = normalize(u_eye - v_world);
    float diffuse = 0.88 + 0.5 * max(dot(n, light_dir), 0.0);
    float specular = pow(max(dot(n, normalize(light_dir + view_dir)), 0.0), 50.0);
    vec3 material = vec3(0.92, 0.94, 0.97) * diffuse + vec3(1.0) * 0.95 * specular;
    o_color = vec4(clamp(material, 0.0, 1.0), 0.70);
}
"""

class IntegerFrameBufferCanvas(app.Canvas):
    """Work around VisPy's float HiDPI renderbuffer dimensions on Windows."""

    @property
    def physical_size(self) -> tuple[int, int]:
        return tuple(int(round(value)) for value in super().physical_size)


class GpuMarchingCubesRenderer:
    """Purely-GPU fluid renderer: particle splat -> smooth -> marching cubes."""

    def __init__(
        self,
        config: FluidConfigLite,
        camera: CameraStateLite,
        width: int,
        height: int,
        *,
        show: bool = True,
        grid_resolution: int = 320,
    ) -> None:
        self.config, self.width, self.height = config, width, height
        # Match the tighter framing used by the PlotOptiX renderer while
        # retaining the same eye/target and interactive orbit controls.
        self.fov_degrees = 28.0
        self.canvas = IntegerFrameBufferCanvas(
            size=(width, height), title="GPU marching-cubes fluid", show=show, keys="interactive",
            config={"samples": 4},
        )
        self.canvas.set_current()
        self.capture_fbo = gloo.FrameBuffer(
            gloo.RenderBuffer((height, width)), gloo.RenderBuffer((height, width))
        )

        span = config.domain_max - config.domain_min
        longest = float(np.max(span))
        self.grid = np.maximum(np.ceil(span / longest * grid_resolution).astype(np.int32), 8)
        self.voxel_size = longest / grid_resolution
        self.tiles_x = int(np.ceil(np.sqrt(self.grid[2])))
        self.tiles_y = int(np.ceil(self.grid[2] / self.tiles_x))
        self.atlas_size = (int(self.tiles_x * self.grid[0]), int(self.tiles_y * self.grid[1]))

        zeros = np.zeros((self.atlas_size[1], self.atlas_size[0]), dtype=np.float32)
        self.textures = [gloo.Texture2D(zeros, interpolation="nearest", internalformat="r32f") for _ in range(2)]
        self.fbos = [gloo.FrameBuffer(t) for t in self.textures]
        self.quad = gloo.VertexBuffer(np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=np.float32))
        self.points = gloo.VertexBuffer(np.empty((0, 3), dtype=np.float32))

        # --- density build programs ---
        self.splat = gloo.Program(SPLAT_VERTEX, SPLAT_FRAGMENT)
        self.splat["a_position"] = self.points
        self.smooth = gloo.Program(QUAD_VERTEX, SMOOTH_FRAGMENT)
        self.smooth["a_position"] = self.quad
        for prog in (self.splat, self.smooth):
            prog["u_grid"] = tuple(float(v) for v in self.grid)
            prog["u_atlas_size"] = tuple(float(v) for v in self.atlas_size)
            prog["u_tiles_x"] = float(self.tiles_x)
        self.splat["u_domain_min"] = config.domain_min
        self.splat["u_domain_max"] = config.domain_max
        # The splat footprint must grow with grid resolution. At 320 cells on
        # the long axis the solver spacing spans ~1.9 voxels; a radius-sized
        # footprint leaves empty samples between particles, which marching
        # cubes faithfully turns into holes. Use a 3.3-spacing support radius
        # so neighbouring SPH kernels overlap before the Laplacian passes.
        self.splat["u_splat_voxels"] = max(2.5, config.particle_diameter / self.voxel_size * 1.65)

        # --- marching cubes lookup-table textures (float, nearest) ---
        self.tri_tex = gloo.Texture2D(
            TRI_TABLE.astype(np.float32), interpolation="nearest", internalformat="r32f"
        )
        self.edge_tex = gloo.Texture2D(
            EDGE_VERTS.astype(np.float32), interpolation="nearest", internalformat="r32f"
        )
        self.corner_tex = gloo.Texture2D(
            CORNER_OFFSETS.astype(np.float32), interpolation="nearest", internalformat="r32f"
        )

        # --- marching cubes draw program (allocated per active-region size) ---
        self.mc = gloo.Program(MC_VERTEX, MC_FRAGMENT)
        self.mc["u_tri_table"] = self.tri_tex
        self.mc["u_edge_verts"] = self.edge_tex
        self.mc["u_corner_off"] = self.corner_tex
        self.mc["u_iso"] = 0.5
        self._mc_dummy_count = 0
        # Keep the vertex-pulling draw buffer alive. Program uniform/attribute
        # assignment does not own a Python reference to its Buffer, so a local
        # buffer can be collected after the first offline frame.
        self._mc_vertices = gloo.VertexBuffer(np.empty((0, 1), dtype=np.float32))
        self.mc["a_dummy"] = self._mc_vertices
        self._set_mc_static(config)

        # --- background + glass programs ---
        self.background = gloo.Program(QUAD_VERTEX.replace("#version 120", "#version 330").replace("attribute", "in").replace("varying", "out"), BACKGROUND_FRAGMENT)
        self.background["a_position"] = self.quad
        for prog in (self.background,):
            prog["u_domain_min"] = config.domain_min
            prog["u_domain_max"] = config.domain_max
            prog["u_grid"] = tuple(float(v) for v in self.grid)
            prog["u_atlas_size"] = tuple(float(v) for v in self.atlas_size)
            prog["u_tiles_x"] = float(self.tiles_x)

        # --- whitewater ---
        self.whitewater = gloo.VertexBuffer(np.empty((0, 3), dtype=np.float32))
        self.whitewater_kinds = gloo.VertexBuffer(np.empty((0, 1), dtype=np.float32))
        self.foam = gloo.Program(WHITEWATER_VERTEX, WHITEWATER_FRAGMENT)
        self.foam["a_position"] = self.whitewater
        self.foam["a_kind"] = self.whitewater_kinds
        self.foam["u_particle_radius"] = config.particle_radius

        # Cylindrical beams make the frame read as physical structure, with
        # rounded highlights instead of flat screen-like strips.
        lo, hi = config.domain_min, config.domain_max
        beam_radius = float(config.particle_diameter * 0.25)
        frame_gap = float(config.particle_diameter * 0.10)
        corners = np.array([
            [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]],
            [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]],
            [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]],
        ], dtype=np.float32)
        edges = ((0, 1), (1, 2), (2, 3), (3, 0),
                 (4, 5), (5, 6), (6, 7), (7, 4),
                 (0, 4), (1, 5), (2, 6), (3, 7))
        frame_positions, frame_normals = [], []
        sides = 10
        for start, end in edges:
            a, b = corners[start].copy(), corners[end].copy()
            axis = int(np.argmax(np.abs(b - a)))
            other = [dim for dim in range(3) if dim != axis]
            for dim in other:
                sign = -1.0 if a[dim] == lo[dim] else 1.0
                a[dim] += sign * frame_gap
                b[dim] += sign * frame_gap
            basis_a = np.zeros(3, dtype=np.float32)
            basis_b = np.zeros(3, dtype=np.float32)
            basis_a[other[0]] = 1.0
            basis_b[other[1]] = 1.0
            for segment in range(sides):
                t0 = 2.0 * np.pi * segment / sides
                t1 = 2.0 * np.pi * (segment + 1) / sides
                n0 = np.cos(t0) * basis_a + np.sin(t0) * basis_b
                n1 = np.cos(t1) * basis_a + np.sin(t1) * basis_b
                p0, p1 = a + beam_radius * n0, b + beam_radius * n0
                p2, p3 = b + beam_radius * n1, a + beam_radius * n1
                frame_positions.extend((p0, p1, p2, p0, p2, p3))
                frame_normals.extend((n0, n0, n1, n0, n1, n1))
        tank_positions = np.ascontiguousarray(np.asarray(frame_positions), dtype=np.float32)
        tank_normals = np.ascontiguousarray(np.asarray(frame_normals), dtype=np.float32)
        self.tank_vertex_count = int(len(tank_positions))
        self.tank_frame = gloo.Program(TANK_FRAME_VERTEX, TANK_FRAME_FRAGMENT)
        self.tank_frame["a_position"] = gloo.VertexBuffer(tank_positions)
        self.tank_frame["a_normal"] = gloo.VertexBuffer(tank_normals)
        self.tank_position_texture = gloo.Texture2D(
            tank_positions.reshape(1, self.tank_vertex_count, 3), interpolation="nearest"
        )
        self.tank_normal_texture = gloo.Texture2D(
            tank_normals.reshape(1, self.tank_vertex_count, 3), interpolation="nearest"
        )
        self.mc["u_tank_positions"] = self.tank_position_texture
        self.mc["u_tank_normals"] = self.tank_normal_texture
        self.mc["u_fluid_vertex_count"] = 0
        self.mc["u_show_tank"] = 1

        self._positions = np.empty((0, 3), dtype=np.float32)
        self._diffuse = None
        self._draw_whitewater = True
        self._show_domain = True
        self._dirty = True
        self._active_min = config.domain_min.astype(np.float32)
        self._active_max = config.domain_max.astype(np.float32)
        self._set_camera(camera)
        self.canvas.events.draw.connect(self._draw)

    def _set_mc_static(self, config: FluidConfigLite) -> None:
        self.mc["u_domain_min"] = config.domain_min
        self.mc["u_domain_max"] = config.domain_max
        self.mc["u_grid"] = tuple(float(v) for v in self.grid)
        self.mc["u_atlas_size"] = tuple(float(v) for v in self.atlas_size)
        self.mc["u_tiles_x"] = float(self.tiles_x)

    def _set_camera(self, camera: CameraStateLite) -> None:
        eye = np.asarray(camera.position, dtype=np.float32)
        forward = np.asarray(camera.focal_point, dtype=np.float32) - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, np.asarray(camera.view_up, dtype=np.float32))
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        view = make_view_matrix(camera)
        proj = make_projection_matrix(self.width, self.height, self.fov_degrees)
        tan_half_fov = float(np.tan(np.deg2rad(self.fov_degrees) * 0.5))
        aspect = float(self.width / self.height)

        self.mc["u_view"] = view
        self.mc["u_projection"] = proj
        self.mc["u_eye"] = eye
        self.tank_frame["u_view"] = view
        self.tank_frame["u_projection"] = proj
        self.tank_frame["u_eye"] = eye
        for prog in (self.background,):
            prog["u_eye"] = eye
            prog["u_forward"] = forward
            prog["u_right"] = right
            prog["u_up"] = up
            prog["u_aspect"] = aspect
            prog["u_tan_half_fov"] = tan_half_fov
        self.foam["u_view"] = view
        self.foam["u_projection"] = proj
        self.foam["u_viewport_height"] = float(self.height)

    def set_camera(self, position, focal_point, view_up) -> None:
        self._set_camera(CameraStateLite(tuple(position), tuple(focal_point), tuple(view_up)))
        self.canvas.update()

    def set_scene(self, fluid_positions, diffuse=None, *, draw_whitewater=True, show_domain=True) -> None:
        self._positions = fluid_positions
        self._diffuse = diffuse
        self._draw_whitewater = draw_whitewater
        self._show_domain = show_domain
        # Active region snapped to integer grid cells, padded a little.
        scale = (self.grid - 1) / (self.config.domain_max - self.config.domain_min)
        pmin = (np.min(fluid_positions, axis=0) - self.config.domain_min) * scale
        pmax = (np.max(fluid_positions, axis=0) - self.config.domain_min) * scale
        lo = np.clip(np.floor(pmin) - 2, 0, self.grid - 1).astype(np.int32)
        hi = np.clip(np.ceil(pmax) + 2, 1, self.grid - 1).astype(np.int32)
        self._active_min = lo.astype(np.float32)
        self._active_max = hi.astype(np.float32)
        cells = np.maximum(hi - lo, 1)
        num_voxels = int(cells[0] * cells[1] * cells[2])
        fluid_vertices = num_voxels * 15
        needed = fluid_vertices
        if needed != self._mc_dummy_count:
            self._mc_vertices = gloo.VertexBuffer(np.zeros((needed, 1), dtype=np.float32))
            self.mc["a_dummy"] = self._mc_vertices
            self._mc_dummy_count = needed
        self.mc["u_fluid_vertex_count"] = fluid_vertices
        self.mc["u_active_min"] = self._active_min
        self.mc["u_active_max"] = self._active_max
        self._dirty = True

    _LAPLACIAN_PASSES = 6

    def _build_field(self) -> None:
        self.points.set_data(np.ascontiguousarray(self._positions, dtype=np.float32))
        self.splat["a_position"] = self.points
        self.fbos[0].activate()
        self.canvas.context.flush_commands()
        try:
            gloo.set_viewport(0, 0, *self.atlas_size)
            gloo.clear(color=True)
            gloo.set_state(depth_test=False, blend=True, blend_func=("one", "one"))
            self.splat.draw("points")
        finally:
            self.fbos[0].deactivate()
            self.canvas.context.flush_commands()
        source = 0
        for _ in range(self._LAPLACIAN_PASSES):
            target = 1 - source
            self.fbos[target].activate()
            self.canvas.context.flush_commands()
            try:
                gloo.set_viewport(0, 0, *self.atlas_size)
                gloo.set_state(depth_test=False, blend=False)
                self.smooth["u_source"] = self.textures[source]
                self.smooth.draw("triangle_strip")
            finally:
                self.fbos[target].deactivate()
                self.canvas.context.flush_commands()
            source = target
        density = self.textures[source]
        self.mc["u_density"] = density
        self.background["u_density"] = density
        self._dirty = False

    def _draw(self, event) -> None:
        if self._dirty:
            self._build_field()
            self.canvas.context.flush_commands()
        self._render_scene()

    def _render_scene(self) -> None:
        w, h = self.canvas.physical_size
        gloo.set_viewport(0, 0, w, h)
        # The front-glass pass disables depth writes. Restore the baseline
        # before clearing so every frame gets a fresh depth buffer.
        gloo.set_state(depth_test=False, depth_mask=True, blend=False, cull_face=False)
        gloo.clear(color=True, depth=True)

        # 1. Environment + glass (behind everything), no depth.
        # The tank frame is the physical container geometry. The former
        # ray-marched shell duplicated its edges and produced a low-quality
        # halo, so keep that screen-space shell disabled.
        self.background["u_show_glass"] = 0.0
        gloo.set_state(depth_test=False, depth_mask=False, blend=False)
        self.background.draw("triangle_strip")

        # 2. Marching-cubes fluid mesh, real depth test.
        gloo.set_state(depth_test=True, depth_mask=True, blend=False, cull_face=False)
        self.mc["u_show_tank"] = 0
        if self._mc_dummy_count > 0:
            self.mc.draw("triangles")

        # 3. Render each diffuse class with its own optical scale. The solver's
        #    split spray/foam/bubble files already encode the classification;
        #    preserve it rather than turning all classes into one foam sheet.
        if self._draw_whitewater and self._diffuse is not None and len(self._diffuse.positions):
            gloo.set_state(depth_test=True, depth_mask=False, blend=True,
                           blend_func=("src_alpha", "one_minus_src_alpha"), cull_face=False)
            self.whitewater.set_data(np.ascontiguousarray(self._diffuse.positions, dtype=np.float32))
            self.whitewater_kinds.set_data(
                np.ascontiguousarray(self._diffuse.kinds, dtype=np.float32).reshape(-1, 1)
            )
            self.foam["a_position"] = self.whitewater
            self.foam["a_kind"] = self.whitewater_kinds
            self.foam.draw("points")

        # Structural tank frame: actual depth-tested geometry. Near rails and
        # uprights sit in front of the water, while far edges are occluded by
        # the fluid depth buffer.
        if self._show_domain:
            gloo.set_state(
                depth_test=True, depth_mask=False, blend=True,
                blend_func=("src_alpha", "one_minus_src_alpha"), cull_face=False,
            )
            self.tank_frame.draw("triangles")

    def render_frame(self) -> np.ndarray:
        if self._dirty:
            self._build_field()
            self.canvas.context.flush_commands()
        self.capture_fbo.activate()
        self.canvas.context.flush_commands()
        try:
            self._render_scene()
            self.canvas.context.flush_commands()
            return self.capture_fbo.read(alpha=False)
        finally:
            self.capture_fbo.deactivate()
            self.canvas.context.flush_commands()

    def close(self) -> None:
        self.canvas.close()


class InteractivePlayer:
    """Persistent viewer that streams NPZ fluid snapshots + optional whitewater."""

    def __init__(
        self,
        renderer: GpuMarchingCubesRenderer,
        snapshots: list[Path],
        fps: int,
        show_domain: bool,
        camera: CameraStateLite,
        prefetch_frames: int = 12,
        whitewater_dir: Path | None = None,
    ) -> None:
        self.renderer = renderer
        self.snapshots = snapshots
        self.show_domain = show_domain
        self.whitewater_dir = whitewater_dir
        self.draw_whitewater = whitewater_dir is not None
        self.index = 0
        self.playing = True
        self.prefetch_frames = prefetch_frames
        self._loader = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sph-npz-loader")
        self._cache: dict[int, Future] = {}
        self._drag_position: tuple[float, float] | None = None
        self._last_step = 0
        self._eye = np.asarray(camera.position, dtype=np.float32)
        self._target = np.asarray(camera.focal_point, dtype=np.float32)
        self._up = np.asarray(camera.view_up, dtype=np.float32)
        self.timer = app.Timer(interval=1.0 / fps, connect=self._advance, start=False)
        self.renderer.canvas.events.key_press.connect(self._on_key_press)
        self.renderer.canvas.events.mouse_press.connect(self._on_mouse_press)
        self.renderer.canvas.events.mouse_move.connect(self._on_mouse_move)
        self.renderer.canvas.events.mouse_release.connect(self._on_mouse_release)
        self.renderer.canvas.events.mouse_wheel.connect(self._on_mouse_wheel)
        self._display_frame(self._load_frame(self.snapshots[self.index]))
        self._prefetch_from(self.index + 1)

    def _load_frame(self, path: Path):
        frame = _load_frame_path_lite(path)
        diffuse = _load_splishsplash_diffuse(self.whitewater_dir, frame.step) if self.whitewater_dir else None
        return frame, diffuse

    def _display_frame(self, loaded) -> None:
        frame, diffuse = loaded
        self._last_step = frame.step
        self._last_loaded = loaded
        self.renderer.set_scene(
            frame.positions, diffuse, draw_whitewater=self.draw_whitewater, show_domain=self.show_domain
        )
        self.renderer.canvas.update()
        self._update_title()

    def _update_title(self) -> None:
        state = "PLAYING" if self.playing else "PAUSED"
        whitewater = "on" if self.draw_whitewater else "off"
        self.renderer.canvas.title = (
            f"GPU MC fluid | {state} | step {self._last_step} | {self.index + 1}/{len(self.snapshots)} "
            f"| whitewater:{whitewater} (W) | Space/P: pause | left-drag: orbit | wheel: zoom"
        )

    def _prefetch_from(self, start_index: int) -> None:
        wanted = {(start_index + off) % len(self.snapshots) for off in range(self.prefetch_frames)}
        for index in wanted:
            if index not in self._cache:
                self._cache[index] = self._loader.submit(self._load_frame, self.snapshots[index])
        for index, future in list(self._cache.items()):
            if index not in wanted and (future.done() or future.cancel()):
                del self._cache[index]

    def _show_index_if_ready(self, index: int) -> bool:
        index %= len(self.snapshots)
        future = self._cache.get(index)
        if future is None or not future.done():
            return False
        self.index = index
        self._display_frame(future.result())
        del self._cache[index]
        self._prefetch_from(self.index + 1)
        return True

    def _advance(self, event) -> None:
        if self.playing:
            self._show_index_if_ready(self.index + 1)

    def _on_key_press(self, event) -> None:
        if event.key in ("Space", " ") or event.text == " " or event.key == "P":
            self.playing = not self.playing
            self._update_title()
        elif event.key == "W" and self.whitewater_dir is not None:
            self.draw_whitewater = not self.draw_whitewater
            self._display_frame(self._last_loaded)
        elif event.key == "Left":
            self.playing = False
            self._prefetch_from(self.index - 1)
            self._show_index_if_ready(self.index - 1)
        elif event.key == "Right":
            self.playing = False
            self._prefetch_from(self.index + 1)
            self._show_index_if_ready(self.index + 1)
        elif event.key == "Escape":
            self.renderer.close()

    @staticmethod
    def _rotate(vector: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
        axis = axis / np.linalg.norm(axis)
        return (
            vector * np.cos(angle)
            + np.cross(axis, vector) * np.sin(angle)
            + axis * np.dot(axis, vector) * (1.0 - np.cos(angle))
        ).astype(np.float32)

    def _apply_camera(self) -> None:
        self.renderer.set_camera(self._eye, self._target, self._up)

    def _on_mouse_press(self, event) -> None:
        if event.button == 2:
            self.playing = not self.playing
            self._update_title()
        elif event.button == 1:
            self._drag_position = tuple(float(v) for v in event.pos)

    def _on_mouse_move(self, event) -> None:
        if self._drag_position is None:
            return
        current = tuple(float(v) for v in event.pos)
        dx = current[0] - self._drag_position[0]
        dy = current[1] - self._drag_position[1]
        self._drag_position = current
        orbit = self._eye - self._target
        forward = -orbit / np.linalg.norm(orbit)
        self._eye = self._target + self._rotate(orbit, self._up, -dx * 0.006)
        right = np.cross(forward, self._up)
        right /= np.linalg.norm(right)
        orbit = self._eye - self._target
        self._eye = self._target + self._rotate(orbit, right, -dy * 0.006)
        self._up = self._rotate(self._up, right, -dy * 0.006)
        self._apply_camera()

    def _on_mouse_release(self, event) -> None:
        self._drag_position = None

    def _on_mouse_wheel(self, event) -> None:
        orbit = self._eye - self._target
        self._eye = self._target + orbit * np.exp(-0.12 * float(event.delta[1]))
        self._apply_camera()

    def run(self) -> None:
        self.timer.start()
        try:
            app.run()
        finally:
            self.timer.stop()
            self._loader.shutdown(wait=False, cancel_futures=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pure-GPU marching-cubes fluid renderer.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("glfw",), default="glfw")
    parser.add_argument("--camera-json", type=Path, default=Path("outputs/render_test_camera.json"))
    parser.add_argument("--splishsplash-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--grid-resolution", type=int, default=320)
    parser.add_argument("--snapshot-files", type=Path, nargs="+", default=None)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--no-whitewater", action="store_true")
    args = parser.parse_args()
    if args.step is not None and args.snapshot_files is not None:
        parser.error("--step and --snapshot-files cannot be used together.")
    return args


def select_snapshots(args: argparse.Namespace) -> list[Path]:
    if args.snapshot_files:
        paths = list(args.snapshot_files)
    elif args.step is not None:
        paths = [args.input_dir / "data" / f"snapshot_{args.step:05d}.npz"]
    else:
        paths = sorted((args.input_dir / "data").glob("snapshot_*.npz"))[:: args.stride]
        if args.max_frames > 0:
            paths = paths[: args.max_frames]
    if not paths:
        raise FileNotFoundError(f"No snapshots found below {args.input_dir / 'data'}")
    missing = next((p for p in paths if not p.is_file()), None)
    if missing is not None:
        raise FileNotFoundError(f"Snapshot does not exist: {missing}")
    return paths


def _resolve_whitewater_dir(args: argparse.Namespace) -> Path | None:
    if args.no_whitewater:
        return None
    candidate = args.splishsplash_dir or (args.input_dir / "splishsplash_foam_100fps_stable")
    if candidate.is_dir():
        return candidate
    if args.splishsplash_dir is not None:
        raise FileNotFoundError(f"SPlisHSPlasH whitewater directory does not exist: {candidate}")
    return None


def main() -> None:
    args = parse_args()
    app.use_app(args.backend)
    config = FluidConfigLite.from_json(args.input_dir / "config.json")
    camera = CameraStateLite.from_json(args.camera_json)
    snapshots = select_snapshots(args)
    whitewater_dir = _resolve_whitewater_dir(args)

    if args.interactive:
        renderer = GpuMarchingCubesRenderer(
            config, camera, args.width, args.height, grid_resolution=args.grid_resolution
        )
        print(
            f"VisPy backend: {args.backend}; GPU marching-cubes fluid; "
            f"whitewater={'on' if whitewater_dir else 'off'}",
            flush=True,
        )
        try:
            InteractivePlayer(
                renderer, snapshots, args.fps, show_domain=True,
                camera=camera, whitewater_dir=whitewater_dir,
            ).run()
        finally:
            renderer.close()
        return

    output_dir = args.output_dir or (args.input_dir / "vispy_marching_cubes")
    frame_dir = output_dir / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    renderer = GpuMarchingCubesRenderer(
        config, camera, args.width, args.height, show=False, grid_resolution=args.grid_resolution
    )
    try:
        for index, path in enumerate(snapshots):
            frame = _load_frame_path_lite(path)
            diffuse = None if whitewater_dir is None else _load_splishsplash_diffuse(whitewater_dir, frame.step)
            renderer.set_scene(frame.positions, diffuse, draw_whitewater=diffuse is not None, show_domain=True)
            t0 = time.perf_counter()
            image = renderer.render_frame()
            Image.fromarray(image).save(frame_dir / f"frame_{index:05d}.png")
            print(f"[{index + 1}/{len(snapshots)}] step={frame.step} draw={time.perf_counter() - t0:.3f}s", flush=True)
    finally:
        renderer.close()
    if not args.no_video and len(snapshots) > 1:
        encode_mp4(frame_dir, output_dir / "render.mp4", args.fps)


if __name__ == "__main__":
    main()
