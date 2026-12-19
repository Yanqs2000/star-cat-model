"""Check both exported figures. Run Blender -b --python-exit-code 1 -P tests/verify_hand_sections.py."""

import math
from itertools import pairwise
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
MIN_SHAFT_MM = 2.0


def digit_paths(torso, side):
    """Recover the digit axes from the control cage, independent of palm pose and scale."""
    group = torso.vertex_groups[f"Hand_{side}"].index
    mesh = torso.data
    adjacent = {v.index: set() for v in mesh.vertices}
    for edge in mesh.edges:
        a, b = edge.vertices
        adjacent[a].add(b)
        adjacent[b].add(a)

    # _build_open_hand closes each tip with a triangle fan. Walk back from
    # its pole through the two cap rings, cap base and remaining shaft rings.
    tips = [
        v.index
        for v in mesh.vertices
        if len(adjacent[v.index]) > 10 and any(g.group == group for g in v.groups)
    ]
    if sorted(len(adjacent[i]) for i in tips) != [14, 14, 14, 14, 18]:
        raise ValueError(f"{side}: expected four finger caps and a thumb cap")

    names = iter(("index", "middle", "ring", "little"))
    for tip in sorted(tips, key=lambda i: mesh.vertices[i].co.y):
        size = len(adjacent[tip])
        thumb = size == 18
        seen = ring = {tip}
        centers = []
        for _ in range(5 if thumb else 4):
            ring = set().union(*(adjacent[i] for i in ring)) - seen
            if len(ring) != size:
                raise ValueError(f"{side}: incomplete shaft ring at pole {tip}")
            seen = seen | ring
            center = sum((mesh.vertices[i].co for i in ring), Vector()) / size
            centers.append(torso.matrix_world @ center)
        yield ("thumb" if thumb else next(names)), centers[2:][::-1]


def minimum_chord(path, tree):
    """Sample the first 85% of the shaft, excluding the rounded cap."""
    segments = [(a, b, (b - a).length) for a, b in pairwise(path)]
    length = sum(d for _, _, d in segments)
    minimum = math.inf
    for step in range(341):
        distance = length * (step / 400)
        for a, b, d in segments:
            if distance <= d:
                break
            distance -= d
        point = a.lerp(b, distance / d)
        axis = (b - a).normalized()
        u = axis.orthogonal().normalized()
        v = axis.cross(u)
        for degrees in range(0, 180, 2):
            angle = math.radians(degrees)
            direction = math.cos(angle) * u + math.sin(angle) * v
            chord = 0.0
            for ray in (direction, -direction):
                _, normal, _, depth = tree.ray_cast(point, ray)
                if normal is None or normal.dot(ray) <= 0:
                    raise ValueError(f"Expected a solid finger at {point}")
                chord += depth
            minimum = min(minimum, chord)
    return minimum


def verify(stl, torso):
    # Restrict the acceleration structure to the hand region of each binary STL.
    dtype = [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
    triangles = np.fromfile(stl, dtype=dtype, offset=84)["vertices"]
    for side in ("L", "R"):
        paths = dict(digit_paths(torso, side))
        points = np.array([point[:] for path in paths.values() for point in path])
        lo, hi = points.min(axis=0) - 6.0, points.max(axis=0) + 6.0
        nearby = triangles[((triangles >= lo) & (triangles <= hi)).all(axis=2).any(axis=1)]
        faces = np.arange(nearby.size // 3).reshape(-1, 3)
        tree = BVHTree.FromPolygons(nearby.reshape(-1, 3).tolist(), faces.tolist(), all_triangles=True)
        for name, path in paths.items():
            width = minimum_chord(path, tree)
            print(f"{stl.name} {side} {name}: {width:.4f} mm")
            if width < MIN_SHAFT_MM:
                raise ValueError(f"{side} {name} shaft below {MIN_SHAFT_MM} mm")


if __name__ == "__main__":
    bpy.ops.wm.open_mainfile(filepath=str(ROOT / "CH_Afei_v2_master.blend"))
    body = bpy.data.objects["SM_Afei_Torso"]
    verify(ROOT / "exports/CH_Afei_110mm_OnePiece_Watertight.stl", body)
    verify(ROOT / "exports/CH_Afei_110mm_Pegged_With_StarBase/CH_Afei_110mm_Pegged.stl", body)
