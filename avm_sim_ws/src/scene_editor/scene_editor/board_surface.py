"""Opaque surfaces for planar grid-sampled boards in the 3D editor."""
from collections.abc import Iterator

import numpy as np
import trimesh
from gs_renderer.gaussian import GaussianScene


def _grid_axis(coordinates: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    values, inverse = np.unique(coordinates, return_inverse=True)
    if len(values) < 2:
        return None
    offsets = values.astype(np.float64) - values[0]
    steps = np.rint(offsets / np.diff(offsets).min())
    if steps[-1] >= 4096:
        return None
    # Refit the pitch using the full span to avoid accumulated float32 error.
    pitch = float(offsets[-1] / steps[-1])
    if np.max(np.abs(offsets / pitch - steps)) > .02:
        return None
    return steps[inverse].astype(np.int32), float(values[0]) - pitch / 2, pitch


def _rectangles(grid: np.ndarray) -> Iterator[tuple[int, int, int, int, int]]:
    """Merge runs of the same color across rows, leaving empty cells open."""
    active = {}
    for y, row in enumerate(grid):
        edges = np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1, len(row)]
        current = {}
        for left, right in zip(edges[:-1], edges[1:]):
            color = row[left]
            if color:
                run = (left, right, color)
                current[run] = active.pop(run, y)
        for (left, right, color), bottom in active.items():
            yield left, right, bottom, y, color
        active = current
    for (left, right, color), bottom in active.items():
        yield left, right, bottom, len(grid), color


def planar_board_glb(gaussians: GaussianScene) -> bytes | None:
    """Convert an opaque, axis-aligned sample grid in the source PLY to a mesh.

    Viser discards small projected splats. A continuous surface keeps these
    authored boards visible at oblique angles and writes depth for occlusion.
    """
    if len(gaussians.means) < 4 or np.any(gaussians.opacities < .98):
        return None
    order = np.argsort(np.ptp(gaussians.means, axis=0))
    normal, *plane = order
    layers, layer_indices = np.unique(gaussians.means[:, normal], return_inverse=True)
    if len(layers) > 2:
        return None
    u = _grid_axis(gaussians.means[:, plane[0]])
    v = _grid_axis(gaussians.means[:, plane[1]])
    if u is None or v is None:
        return None
    cols, x0, dx = u
    rows, y0, dy = v
    if np.ptp(layers) > .5 * min(dx, dy):
        return None
    stddev = np.sqrt(gaussians.covariances[:, order, order])
    pitch = np.array([dx, dy])
    if np.any(stddev[:, 0] > .5 * pitch.min()) or np.any(stddev[:, 1:] < .3 * pitch):
        return None

    colors = np.rint(gaussians.colors * 255).astype(np.uint8)
    palette, indices = np.unique(colors, axis=0, return_inverse=True)
    if len(palette) > 16:
        return None
    width, height = int(cols.max() + 1), int(rows.max() + 1)
    if width * height > 4 * len(cols):
        return None
    grids = np.zeros((len(layers), height, width), dtype=np.uint8)
    grids[layer_indices, rows, cols] = indices + 1
    if np.count_nonzero(grids) != len(cols) or not np.array_equal(grids[0], grids[-1]):
        return None

    vertices, faces, vertex_colors = [], [], []
    height_on_normal = float(layers.mean())
    for left, right, bottom, top, color in _rectangles(grids[0]):
        if len(faces) >= 32_768:
            return None
        quad = np.full((4, 3), height_on_normal)
        quad[:, plane[0]] = x0 + dx * np.array([left, right, right, left])
        quad[:, plane[1]] = y0 + dy * np.array([bottom, bottom, top, top])
        start = len(vertices)
        vertices.extend(quad)
        faces.extend(((start, start + 1, start + 2), (start, start + 2, start + 3)))
        vertex_colors.extend([palette[color - 1]] * 4)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vertex_colors, process=False)

    def set_material(tree):
        tree["extensionsUsed"] = ["KHR_materials_unlit"]
        tree["materials"] = [{"doubleSided": True, "extensions": {"KHR_materials_unlit": {}}}]
        tree["meshes"][0]["primitives"][0]["material"] = 0

    return trimesh.exchange.gltf.export_glb(mesh, tree_postprocessor=set_material)
