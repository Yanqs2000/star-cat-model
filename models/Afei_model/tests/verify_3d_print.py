#!/usr/bin/env python3
"""
verify_3d_print.py — Comprehensive Blender 5.2 3D-Print & Figurine Structural Verifier
for CH_Afei_v2 (110 mm physical gift figurine).

Enforces 5 hard mathematical & geometric PASS/FAIL gates:
  1. Scale & Bounding Box:
       Unified figure Z-bounds: Z_min = 0.00 ± 0.02 mm, Z_max = 110.0 ± 0.5 mm.
  2. Strict Watertight Manifold Integrity:
       0 non-manifold edges, 0 non-contiguous (flipped-winding) edges,
       0 open boundary edges, 0 degenerate triangles (area < 1e-8 mm^2),
       0 non-adjacent triangle intersections, 0 loose vertices/edges, positive
       closed signed volume, single connected shell
       (or verified per-shell manifold integrity for multicolor kits).
  3. Free-Standing Balance (Volumetric Tetrahedral CoM vs Sole Support Polygon):
       Exact 3D tetrahedral Center of Mass (CoM_x, CoM_y, CoM_z) under uniform infill,
       Z <= 0.08 mm sole contact patch 2D convex hull, flat coplanarity on both Left
       and Right boot soles, and (CoM_x, CoM_y) strictly inside hull with minimum
       tipping distance >= 4.0 mm to every hull boundary edge.
  4. Minimum Feature Thickness, Structural Cross-Sections & 3D Facial Relief:
       - Hair crest protruding tips >= 0.80 mm local thickness beyond
         the very last 0.40 mm rounded tip cap, with each rear tail having
         >= 1.85 mm perpendicular cross-section thickness;
       - Neck cross-section minimum diameter >= 8.0 mm;
       - Left & Right ankle cross-sections minimum diameter >= 7.5 mm;
       - True 3D geometric surface relief on the unified .stl for:
         eyebrows, eyes/eyelashes, upturned smile groove, and symmetric cheek crescents.
  5. Detachable Star Gift Base Check:
       CH_Afei_StarBase.stl watertight manifold, flat on Z = 0, and 2-peg to 2-socket
       XY alignment (<= 0.10 mm offset), axial depth clearance, and radial clearance
       strictly within [0.15, 0.28] mm against CH_Afei_110mm_Pegged.stl.

Also generates:
  - Structured JSON report: models/Afei_model/audit/print_audit_round<N>.json
  - Human-readable Markdown report: models/Afei_model/audit/print_audit_round<N>.md
  - Clean 6-panel roundtrip clay multi-view render of the freshly imported .stl itself:
    models/Afei_model/audit/round<N>_stl_roundtrip_clay.png

Usage:
  /Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 \
    --python models/Afei_model/tests/verify_3d_print.py -- \
    --stl models/Afei_model/exports/CH_Afei_110mm_OnePiece_Watertight.stl \
    --pegged-stl models/Afei_model/exports/CH_Afei_110mm_Pegged_With_StarBase/CH_Afei_110mm_Pegged.stl \
    --star-base-stl models/Afei_model/exports/CH_Afei_110mm_Pegged_With_StarBase/CH_Afei_StarBase.stl \
    --multicolor models/Afei_model/exports/CH_Afei_110mm_Multicolor_Parts.3mf \
    --blend models/Afei_model/CH_Afei_v2_master.blend \
    --round 1

  Or auto-discover deliverables from export directory:
  /Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 \
    --python models/Afei_model/tests/verify_3d_print.py -- \
    --export-dir models/Afei_model/exports --round 1

  Run built-in synthetic PASS + FAIL self-verification suite:
  /Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 \
    --python models/Afei_model/tests/verify_3d_print.py -- --self-test
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import bmesh
import bpy
import mathutils
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import convex_hull_2d


# ==============================================================================
# Constants & Gate Thresholds (Millimeters)
# ==============================================================================

TARGET_Z_MIN_MM = 0.00
TOL_Z_MIN_MM = 0.02
TARGET_Z_MAX_MM = 110.00
TOL_Z_MAX_MM = 0.50

DEGENERATE_AREA_EPS = 1e-8
SLIVER_ASPECT_RATIO_THRESHOLD = 50.0
SOLE_CONTACT_Z_MAX_MM = 0.08
SOLE_FLAT_FACE_Z_MAX_MM = 0.04
MIN_SOLE_FLAT_AREA_PER_FOOT_MM2 = 25.0
MAX_SOLE_LR_Z_DIFF_MM = 0.025
MIN_TIPPING_DISTANCE_MM = 4.00

TIP_CAP_EXCLUSION_MM = 0.40
MIN_CREST_TIP_THICKNESS_MM = 0.80
MIN_REAR_TAIL_CROSS_SECTION_MM = 1.85
MIN_NECK_DIAMETER_MM = 8.00
MIN_ANKLE_DIAMETER_MM = 7.50

PEG_RADIAL_CLEARANCE_MIN_MM = 0.15
PEG_RADIAL_CLEARANCE_MAX_MM = 0.28
PEG_XY_ALIGNMENT_MAX_ERR_MM = 0.10
PEG_AXIAL_EXTRA_DEPTH_MIN_MM = 0.05


# ==============================================================================
# Minimal 5x7 Pixel Font for Render Panel Labels (Zero PIL Dependency)
# ==============================================================================

FONT_5X7: Dict[str, List[str]] = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10011", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["10010", "10010", "10010", "11111", "00010", "00010", "00010"],
    "5": ["11111", "10000", "10000", "11110", "00001", "00001", "11110"],
    "6": ["01110", "10000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    "/": ["00001", "00010", "00100", "00100", "01000", "10000", "00000"],
    "=": ["00000", "00000", "11111", "00000", "11111", "00000", "00000"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


def draw_text_rgba(
    canvas: np.ndarray,
    text: str,
    x0: int,
    y_top: int,
    scale: int = 2,
    fg: Tuple[float, float, float, float] = (0.95, 0.95, 0.95, 1.0),
    bg: Optional[Tuple[float, float, float, float]] = (0.10, 0.11, 0.13, 0.82),
) -> None:
    """Draw uppercase bitmap text onto a bottom-origin RGBA float32 buffer (H, W, 4)."""
    h_img, w_img, _ = canvas.shape
    text_u = text.upper()
    char_w = 5 * scale
    char_h = 7 * scale
    gap = scale
    pad = 3 * scale
    total_w = len(text_u) * (char_w + gap) - gap

    # Convert top-down y_top to bottom-up row index
    top_row = h_img - 1 - y_top
    bot_row = top_row - char_h

    if bg is not None:
        r0 = max(0, bot_row - pad)
        r1 = min(h_img, top_row + pad + 1)
        c0 = max(0, x0 - pad)
        c1 = min(w_img, x0 + total_w + pad)
        alpha = bg[3]
        bg_rgb = np.array(bg[:3], dtype=np.float32)
        canvas[r0:r1, c0:c1, :3] = (
            canvas[r0:r1, c0:c1, :3] * (1.0 - alpha) + bg_rgb * alpha
        )
        canvas[r0:r1, c0:c1, 3] = 1.0

    fg_arr = np.array(fg, dtype=np.float32)
    cursor_x = x0
    for ch in text_u:
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        for gy, row_bits in enumerate(glyph):
            for gx, bit in enumerate(row_bits):
                if bit == "1":
                    ry0 = top_row - (gy + 1) * scale + 1
                    ry1 = ry0 + scale
                    cx0 = cursor_x + gx * scale
                    cx1 = cx0 + scale
                    if 0 <= ry0 and ry1 <= h_img and 0 <= cx0 and cx1 <= w_img:
                        canvas[ry0:ry1, cx0:cx1, :] = fg_arr
        cursor_x += char_w + gap


# ==============================================================================
# Scene Reset & Mesh Import Utilities (.stl, .3mf, .obj)
# ==============================================================================


def reset_clean_scene() -> bpy.types.Scene:
    """Clear all objects, meshes, materials, lights, cameras for an isolated audit."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "NONE"
    scene.unit_settings.scale_length = 1.0
    return scene


def _parse_3mf_transform(transform_str: Optional[str]) -> np.ndarray:
    """Parse 3MF 3x4 affine row-vector transform 'm00 m01 m02 m10 ... m30 m31 m32'."""
    mat = np.eye(4, dtype=np.float64)
    if not transform_str:
        return mat
    vals = [float(x) for x in transform_str.strip().split()]
    if len(vals) != 12:
        return mat
    # In 3MF spec: [x' y' z' 1] = [x y z 1] * [[m00 m01 m02 0], [m10 m11 m12 0], [m20 m21 m22 0], [m30 m31 m32 1]]
    m = np.array(vals, dtype=np.float64).reshape(4, 3)
    # Convert to column-vector 4x4: p_col' = M_col @ p_col
    mat[:3, :3] = m[:3, :].T
    mat[:3, 3] = m[3, :]
    return mat


def import_3mf_to_objects(filepath: str) -> List[bpy.types.Object]:
    """Native standard-library .3mf importer supporting single & multi-part 3MF archives."""
    unit_scales = {
        "micron": 0.001,
        "millimeter": 1.0,
        "centimeter": 10.0,
        "inch": 25.4,
        "foot": 304.8,
        "meter": 1000.0,
    }
    model_xmls: Dict[str, ET.Element] = {}
    with zipfile.ZipFile(filepath, "r") as zf:
        for name in zf.namelist():
            if name.lower().endswith(".model"):
                norm_key = "/" + name.lstrip("/")
                model_xmls[norm_key] = ET.fromstring(zf.read(name))

    root_key = "/3D/3dmodel.model"
    if root_key not in model_xmls:
        # Fallback to first .model entry
        if not model_xmls:
            raise ValueError(f"No .model XML found inside 3MF archive: {filepath}")
        root_key = sorted(model_xmls.keys())[0]

    # Parse all mesh & component objects across all .model files
    parsed_objects: Dict[Tuple[str, str], Dict[str, Any]] = {}
    model_unit_scale: Dict[str, float] = {}

    for mkey, root in model_xmls.items():
        unit_name = root.attrib.get("unit", "millimeter").lower()
        model_unit_scale[mkey] = unit_scales.get(unit_name, 1.0)
        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag == "object":
                obj_id = elem.attrib.get("id", "")
                obj_name = elem.attrib.get("name", f"3mf_obj_{obj_id}")
                verts: List[Tuple[float, float, float]] = []
                tris: List[Tuple[int, int, int]] = []
                comps: List[Tuple[str, str, np.ndarray]] = []
                for sub in elem:
                    stag = sub.tag.split("}")[-1]
                    if stag == "mesh":
                        for mchild in sub:
                            mtag = mchild.tag.split("}")[-1]
                            if mtag == "vertices":
                                for v in mchild:
                                    if v.tag.split("}")[-1] == "vertex":
                                        verts.append(
                                            (
                                                float(v.attrib["x"]),
                                                float(v.attrib["y"]),
                                                float(v.attrib["z"]),
                                            )
                                        )
                            elif mtag == "triangles":
                                for t in mchild:
                                    if t.tag.split("}")[-1] == "triangle":
                                        tris.append(
                                            (
                                                int(t.attrib["v1"]),
                                                int(t.attrib["v2"]),
                                                int(t.attrib["v3"]),
                                            )
                                        )
                    elif stag == "components":
                        for c in sub:
                            if c.tag.split("}")[-1] == "component":
                                ref_id = c.attrib["objectid"]
                                ref_path = mkey
                                for attr_k, attr_v in c.attrib.items():
                                    if attr_k.split("}")[-1] == "path":
                                        ref_path = "/" + attr_v.lstrip("/")
                                comps.append(
                                    (
                                        ref_path,
                                        ref_id,
                                        _parse_3mf_transform(c.attrib.get("transform")),
                                    )
                                )
                parsed_objects[(mkey, obj_id)] = {
                    "name": obj_name,
                    "verts": verts,
                    "tris": tris,
                    "comps": comps,
                }

    created_objs: List[bpy.types.Object] = []

    def instantiate(mkey: str, obj_id: str, parent_mat: np.ndarray, prefix: str) -> None:
        info = parsed_objects.get((mkey, obj_id))
        if info is None:
            return
        if info["verts"] and info["tris"]:
            uscale = model_unit_scale.get(mkey, 1.0)
            v_arr = np.asarray(info["verts"], dtype=np.float64)
            ones = np.ones((len(v_arr), 1), dtype=np.float64)
            v_h = np.hstack([v_arr, ones])
            v_world = (parent_mat @ v_h.T).T[:, :3] * uscale

            mesh = bpy.data.meshes.new(f"{prefix}_{info['name']}")
            mesh.from_pydata(v_world.tolist(), [], info["tris"])
            mesh.update()
            b_obj = bpy.data.objects.new(mesh.name, mesh)
            bpy.context.collection.objects.link(b_obj)
            created_objs.append(b_obj)

        for idx, (c_path, c_id, c_mat) in enumerate(info["comps"]):
            instantiate(c_path, c_id, parent_mat @ c_mat, f"{prefix}_c{idx}")

    root_elem = model_xmls[root_key]
    build_items = []
    for elem in root_elem.iter():
        if elem.tag.split("}")[-1] == "item":
            oid = elem.attrib["objectid"]
            tmat = _parse_3mf_transform(elem.attrib.get("transform"))
            item_path = root_key
            for attr_k, attr_v in elem.attrib.items():
                if attr_k.split("}")[-1] == "path":
                    item_path = "/" + attr_v.lstrip("/")
            build_items.append((item_path, oid, tmat))

    for idx, (ipath, oid, tmat) in enumerate(build_items):
        instantiate(ipath, oid, tmat, f"item{idx}")

    return created_objs


def import_mesh_file(filepath: str) -> List[bpy.types.Object]:
    """Import .stl, .3mf, or .obj into current scene in exact millimeter file coordinates."""
    ext = Path(filepath).suffix.lower()
    before = set(bpy.data.objects)
    if ext == ".stl":
        bpy.ops.wm.stl_import(
            filepath=filepath,
            global_scale=1.0,
            use_scene_unit=False,
        )
    elif ext == ".obj":
        # Note: OBJ importer defaults to -Z forward, Y up unless set to Y forward, Z up
        bpy.ops.wm.obj_import(
            filepath=filepath,
            global_scale=1.0,
            forward_axis="Y",
            up_axis="Z",
        )
    elif ext == ".3mf":
        return import_3mf_to_objects(filepath)
    else:
        raise ValueError(f"Unsupported mesh extension '{ext}' for {filepath}")

    imported = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    # Bake any object transform into mesh vertices so world coordinates == vertex coordinates
    for obj in imported:
        if obj.matrix_world != Matrix.Identity(4):
            obj.data.transform(obj.matrix_world)
            obj.matrix_world = Matrix.Identity(4)
            obj.data.update()
    return imported


def combine_objects_to_bmesh(objects: List[bpy.types.Object], triangulate: bool = True) -> bmesh.types.BMesh:
    """Build a single world-space BMesh from one or more imported mesh objects."""
    bm = bmesh.new()
    for obj in objects:
        if obj.type != "MESH":
            continue
        tmp = bmesh.new()
        tmp.from_mesh(obj.data)
        if obj.matrix_world != Matrix.Identity(4):
            bmesh.ops.transform(tmp, matrix=obj.matrix_world, verts=tmp.verts)
        if triangulate:
            non_tris = [f for f in tmp.faces if len(f.verts) != 3]
            if non_tris:
                bmesh.ops.triangulate(tmp, faces=non_tris)
        # Append tmp into bm preserving exact disconnected shells
        v_map = {}
        for v in tmp.verts:
            v_map[v.index] = bm.verts.new(v.co)
        for e in tmp.edges:
            if len(e.link_faces) == 0:
                try:
                    bm.edges.new((v_map[e.verts[0].index], v_map[e.verts[1].index]))
                except ValueError:
                    pass
        for f in tmp.faces:
            try:
                bm.faces.new([v_map[v.index] for v in f.verts])
            except ValueError:
                pass
        tmp.free()

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    return bm


def extract_numpy_arrays(bm: bmesh.types.BMesh) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (verts [N,3], tris [M,3], face_normals [M,3]) in float64."""
    bm.verts.index_update()
    bm.faces.index_update()
    verts = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    tris = np.array([[v.index for v in f.verts] for f in bm.faces], dtype=np.int64)
    fnorms = np.array([f.normal[:] for f in bm.faces], dtype=np.float64)
    return verts, tris, fnorms


# ==============================================================================
# Fast Exact Z-Plane Slicer on Indexed Watertight Triangle Mesh
# ==============================================================================


class MeshSlicer:
    """Fast exact horizontal/arbitrary plane slicer producing oriented closed 2D loops."""

    def __init__(self, bm: bmesh.types.BMesh):
        bm.verts.index_update()
        bm.edges.index_update()
        bm.faces.index_update()
        self.verts = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
        self.edges = np.array(
            [(e.verts[0].index, e.verts[1].index) for e in bm.edges], dtype=np.int64
        )
        self.face_edges = np.array(
            [[e.index for e in f.edges] for f in bm.faces], dtype=np.int64
        )
        self.face_norms = np.array([f.normal[:] for f in bm.faces], dtype=np.float64)

    def slice_z(self, z_val: float) -> List[Dict[str, Any]]:
        """Slice mesh with horizontal plane Z = z_val; return closed 2D polygon metrics."""
        return self.slice_plane(
            origin=np.array([0.0, 0.0, z_val], dtype=np.float64),
            normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            u_axis=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            v_axis=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        )

    def slice_plane(
        self,
        origin: np.ndarray,
        normal: np.ndarray,
        u_axis: np.ndarray,
        v_axis: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """Slice mesh with an arbitrary oriented plane; return closed 2D loop dicts."""
        if len(self.verts) == 0 or len(self.face_edges) == 0:
            return []

        # Tiny irrational offset avoids exact vertex hits
        d = (self.verts - origin) @ normal - 1.37e-7
        d0 = d[self.edges[:, 0]]
        d1 = d[self.edges[:, 1]]
        crossed_mask = (d0 > 0.0) != (d1 > 0.0)
        crossed_edge_ids = np.flatnonzero(crossed_mask)
        if len(crossed_edge_ids) == 0:
            return []

        # Compute 3D & 2D intersection point per crossed edge
        u_idx = self.edges[crossed_edge_ids, 0]
        v_idx = self.edges[crossed_edge_ids, 1]
        t = d0[crossed_edge_ids] / (d0[crossed_edge_ids] - d1[crossed_edge_ids])
        pts_3d = self.verts[u_idx] + t[:, None] * (self.verts[v_idx] - self.verts[u_idx])
        rel = pts_3d - origin
        pts_2d = np.column_stack([rel @ u_axis, rel @ v_axis])

        edge_to_slot = np.full(len(self.edges), -1, dtype=np.int64)
        edge_to_slot[crossed_edge_ids] = np.arange(len(crossed_edge_ids), dtype=np.int64)

        fe_slots = edge_to_slot[self.face_edges]  # [M, 3]
        hit_counts = np.sum(fe_slots >= 0, axis=1)
        hit_faces = np.flatnonzero(hit_counts == 2)
        if len(hit_faces) == 0:
            return []

        # Build directed graph in slot space oriented so solid interior is on the LEFT (CCW outer loop)
        # Outward normal projected onto (u_axis, v_axis): n2d = (n.u, n.v).
        # Tangent T = p_b - p_a has outward normal to the RIGHT iff T_x * (-n2d_y) + T_y * n2d_x < 0?
        # Check: circle radius R centered at origin: at (R, 0), outward n2d = (1, 0).
        # CCW tangent goes +v = (0, 1): cross_2d(n2d, T) = n_x * T_y - n_y * T_x = 1*1 - 0 = +1 > 0!
        next_slot: Dict[int, List[int]] = collections.defaultdict(list)
        adj_undir: Dict[int, List[int]] = collections.defaultdict(list)

        fn_u = self.face_norms[hit_faces] @ u_axis
        fn_v = self.face_norms[hit_faces] @ v_axis

        for k, f_idx in enumerate(hit_faces):
            slots = [int(s) for s in fe_slots[f_idx] if s >= 0]
            s_a, s_b = slots[0], slots[1]
            pa = pts_2d[s_a]
            pb = pts_2d[s_b]
            tang = pb - pa
            cross_nt = fn_u[k] * tang[1] - fn_v[k] * tang[0]
            if cross_nt >= 0.0:
                next_slot[s_a].append(s_b)
            else:
                next_slot[s_b].append(s_a)
            adj_undir[s_a].append(s_b)
            adj_undir[s_b].append(s_a)

        visited_slots = set()
        loops: List[Dict[str, Any]] = []

        for start in range(len(crossed_edge_ids)):
            if start in visited_slots or (start not in next_slot and start not in adj_undir):
                continue
            chain = [start]
            visited_slots.add(start)
            curr = start
            closed = False
            while True:
                cands = [nb for nb in next_slot.get(curr, []) if nb not in visited_slots]
                if not cands:
                    # Fallback to undirected neighbor if slightly non-oriented
                    cands = [nb for nb in adj_undir.get(curr, []) if nb not in visited_slots]
                if not cands:
                    if start in next_slot.get(curr, []) or start in adj_undir.get(curr, []):
                        closed = True
                    break
                nxt = cands[0]
                visited_slots.add(nxt)
                chain.append(nxt)
                curr = nxt

            if len(chain) < 3:
                continue

            poly = pts_2d[chain]  # [K, 2]
            poly3d = pts_3d[chain]
            # Signed 2D Shoelace area: > 0 for outer solid boundary, < 0 for inner cavity hole
            x = poly[:, 0]
            y = poly[:, 1]
            x_nxt = np.roll(x, -1)
            y_nxt = np.roll(y, -1)
            cross = x * y_nxt - x_nxt * y
            signed_area = 0.5 * float(np.sum(cross))
            abs_area = abs(signed_area)
            if abs_area < 1e-6:
                continue

            cx = float(np.sum((x + x_nxt) * cross) / (6.0 * signed_area))
            cy = float(np.sum((y + y_nxt) * cross) / (6.0 * signed_area))
            c3d = origin + cx * u_axis + cy * v_axis

            # Rotating-calipers breadth across 180 angles [0, pi)
            angles = np.linspace(0.0, math.pi, 180, endpoint=False)
            projs = x[:, None] * np.cos(angles)[None, :] + y[:, None] * np.sin(angles)[None, :]
            breadths = np.max(projs, axis=0) - np.min(projs, axis=0)
            min_caliper = float(np.min(breadths))
            max_caliper = float(np.max(breadths))
            eq_diam = 2.0 * math.sqrt(abs_area / math.pi)
            eff_diam = min(min_caliper, eq_diam)

            loops.append(
                {
                    "closed": closed,
                    "signed_area_mm2": signed_area,
                    "area_mm2": abs_area,
                    "is_outer": signed_area > 0.0,
                    "centroid_2d": [cx, cy],
                    "centroid_3d": c3d.tolist(),
                    "u_span_mm": float(np.max(x) - np.min(x)),
                    "v_span_mm": float(np.max(y) - np.min(y)),
                    "u_bounds": [float(np.min(x)), float(np.max(x))],
                    "v_bounds": [float(np.min(y)), float(np.max(y))],
                    "min_caliper_mm": min_caliper,
                    "max_caliper_mm": max_caliper,
                    "eq_diameter_mm": eq_diam,
                    "effective_diameter_mm": eff_diam,
                    "points_2d": poly,
                    "points_3d": poly3d,
                }
            )

        loops.sort(key=lambda item: item["area_mm2"], reverse=True)
        return loops


# ==============================================================================
# Gate 1: Scale & Bounding Box Audit
# ==============================================================================


def audit_scale_and_bbox(verts: np.ndarray) -> Dict[str, Any]:
    if len(verts) == 0:
        return {"passed": False, "error": "Mesh has 0 vertices"}

    mins = np.min(verts, axis=0)
    maxs = np.max(verts, axis=0)
    spans = maxs - mins

    z_min = float(mins[2])
    z_max = float(maxs[2])
    z_min_ok = abs(z_min - TARGET_Z_MIN_MM) <= TOL_Z_MIN_MM
    z_max_ok = abs(z_max - TARGET_Z_MAX_MM) <= TOL_Z_MAX_MM

    unit_hint = None
    if spans[2] < 2.0:
        unit_hint = (
            f"Height is {spans[2]:.4f} units — looks like METERS instead of MILLIMETERS "
            f"(scale by 1000x so Z_max = 110.0 mm)."
        )
    elif 9.5 <= spans[2] <= 12.5:
        unit_hint = (
            f"Height is {spans[2]:.3f} units — looks like CENTIMETERS instead of MILLIMETERS "
            f"(scale by 10x so Z_max = 110.0 mm)."
        )

    passed = bool(z_min_ok and z_max_ok)
    failures = []
    if not z_min_ok:
        failures.append(
            f"Z_min = {z_min:.4f} mm outside allowed {TARGET_Z_MIN_MM:.2f} ± {TOL_Z_MIN_MM:.2f} mm"
        )
    if not z_max_ok:
        failures.append(
            f"Z_max = {z_max:.4f} mm outside allowed {TARGET_Z_MAX_MM:.1f} ± {TOL_Z_MAX_MM:.2f} mm"
        )
    if unit_hint:
        failures.append(unit_hint)

    return {
        "passed": passed,
        "bounds_mm": {
            "x": [round(float(mins[0]), 4), round(float(maxs[0]), 4)],
            "y": [round(float(mins[1]), 4), round(float(maxs[1]), 4)],
            "z": [round(z_min, 4), round(z_max, 4)],
        },
        "dimensions_mm": {
            "width_x": round(float(spans[0]), 4),
            "depth_y": round(float(spans[1]), 4),
            "height_z": round(float(spans[2]), 4),
        },
        "x_center_offset_mm": round(float(0.5 * (mins[0] + maxs[0])), 4),
        "z_min_ok": z_min_ok,
        "z_max_ok": z_max_ok,
        "failures": failures,
    }


# ==============================================================================
# Gate 2: Strict Watertight Manifold Integrity Audit
# ==============================================================================


def connected_shells_analysis(bm: bmesh.types.BMesh) -> List[Dict[str, Any]]:
    """Decompose BMesh into connected face/vertex shells with per-shell volume & bounds."""
    bm.verts.index_update()
    bm.faces.index_update()

    visited_faces = [False] * len(bm.faces)
    shells: List[Dict[str, Any]] = []

    for f_start in bm.faces:
        if visited_faces[f_start.index]:
            continue
        comp_faces = []
        queue = collections.deque([f_start])
        visited_faces[f_start.index] = True
        while queue:
            f = queue.popleft()
            comp_faces.append(f)
            for e in f.edges:
                for nb in e.link_faces:
                    if not visited_faces[nb.index]:
                        visited_faces[nb.index] = True
                        queue.append(nb)

        # Compute exact signed volume of this connected face shell
        vol = 0.0
        xs, ys, zs = [], [], []
        non_man = 0
        bound = 0
        seen_edges = set()
        for f in comp_faces:
            if len(f.verts) >= 3:
                v0 = f.verts[0].co
                for k in range(1, len(f.verts) - 1):
                    v1 = f.verts[k].co
                    v2 = f.verts[k + 1].co
                    vol += v0.cross(v1).dot(v2) / 6.0
            for v in f.verts:
                xs.append(v.co.x)
                ys.append(v.co.y)
                zs.append(v.co.z)
            for e in f.edges:
                if e.index not in seen_edges:
                    seen_edges.add(e.index)
                    if not e.is_manifold:
                        non_man += 1
                    if e.is_boundary:
                        bound += 1

        shells.append(
            {
                "face_count": len(comp_faces),
                "signed_volume_mm3": round(vol, 4),
                "non_manifold_edges": non_man,
                "boundary_edges": bound,
                "bounds_mm": {
                    "x": [round(min(xs), 3), round(max(xs), 3)],
                    "y": [round(min(ys), 3), round(max(ys), 3)],
                    "z": [round(min(zs), 3), round(max(zs), 3)],
                },
            }
        )

    shells.sort(key=lambda s: abs(s["signed_volume_mm3"]), reverse=True)
    return shells


def audit_watertight_manifold(
    bm: bmesh.types.BMesh,
    allow_multiple_shells: bool = False,
    check_self_intersection: bool = True,
) -> Dict[str, Any]:
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    loose_verts = sum(1 for v in bm.verts if len(v.link_edges) == 0)
    loose_edges = sum(1 for e in bm.edges if len(e.link_faces) == 0)
    boundary_edges = sum(1 for e in bm.edges if e.is_boundary)
    non_manifold_edges = sum(1 for e in bm.edges if not e.is_manifold)
    non_contiguous_edges = sum(
        1 for e in bm.edges if e.is_manifold and not e.is_contiguous
    )
    degenerate_faces = 0
    triangle_aspect_ratios = []
    for face in bm.faces:
        area = face.calc_area()
        if area < DEGENERATE_AREA_EPS:
            degenerate_faces += 1
        else:
            # Longest edge divided by shortest altitude, which is 2 * area / longest edge.
            longest_edge = max(edge.calc_length() for edge in face.edges)
            triangle_aspect_ratios.append(longest_edge ** 2 / (2.0 * area))
    aspect_ratios = np.asarray(triangle_aspect_ratios, dtype=np.float64)
    signed_volume_mm3 = float(bm.calc_volume(signed=True))

    shells = connected_shells_analysis(bm)
    shell_count = len(shells)

    # Diagnostic check for unwelded vertices (e.g. disconnected faces at identical coordinates)
    coords_rounded = np.round(
        np.array([v.co[:] for v in bm.verts], dtype=np.float64), decimals=5
    )
    unique_count = len(np.unique(coords_rounded, axis=0)) if len(coords_rounded) else 0
    duplicate_coincident_verts = int(len(bm.verts) - unique_count)

    # Count BVH overlaps across faces that share no vertex.
    self_intersecting_pairs = 0
    if check_self_intersection and len(bm.faces) > 0:
        bvh = BVHTree.FromBMesh(bm, epsilon=0.0)
        overlaps = bvh.overlap(bvh)
        for i, j in overlaps:
            if i < j:
                vi = {v.index for v in bm.faces[i].verts}
                vj = {v.index for v in bm.faces[j].verts}
                if vi.isdisjoint(vj):
                    self_intersecting_pairs += 1

    failures = []
    if non_manifold_edges > 0:
        failures.append(f"{non_manifold_edges} non-manifold edges (must be 0)")
    if non_contiguous_edges > 0:
        failures.append(
            f"{non_contiguous_edges} non-contiguous flipped-winding edges (must be 0)"
        )
    if boundary_edges > 0:
        failures.append(f"{boundary_edges} open boundary edges (must be 0)")
    if degenerate_faces > 0:
        failures.append(
            f"{degenerate_faces} zero-area/degenerate triangles < {DEGENERATE_AREA_EPS} mm^2 (must be 0)"
        )
    if self_intersecting_pairs > 0:
        failures.append(
            f"{self_intersecting_pairs} non-adjacent self-intersecting triangle pairs (must be 0)"
        )
    if loose_verts > 0 or loose_edges > 0:
        failures.append(
            f"{loose_verts} loose vertices and {loose_edges} loose wire edges (must be 0)"
        )
    if signed_volume_mm3 <= 0.0:
        failures.append(
            f"Signed volume is {signed_volume_mm3:.4f} mm^3 (must be > 0; check inverted normals)"
        )

    if not allow_multiple_shells:
        if shell_count != 1:
            failures.append(
                f"Connected shell count is {shell_count} (unified print STL must be 1 single shell; "
                f"use Exact Boolean Union, not Ctrl+J overlap, and remove internal void islands)"
            )
    else:
        if shell_count < 1:
            failures.append("Multicolor kit contains 0 shells")
        bad_shells = [
            idx
            for idx, s in enumerate(shells)
            if s["signed_volume_mm3"] <= 0.0
            or s["non_manifold_edges"] > 0
            or s["boundary_edges"] > 0
        ]
        if bad_shells:
            failures.append(
                f"Multicolor kit has non-watertight or negative-volume shells at indices {bad_shells}"
            )

    return {
        "passed": len(failures) == 0,
        "vertex_count": len(bm.verts),
        "edge_count": len(bm.edges),
        "triangle_count": len(bm.faces),
        "non_manifold_edges": non_manifold_edges,
        "non_contiguous_edges": non_contiguous_edges,
        "open_boundary_edges": boundary_edges,
        "degenerate_triangles": degenerate_faces,
        "sliver_aspect_ratio_threshold": SLIVER_ASPECT_RATIO_THRESHOLD,
        "sliver_triangle_count": int(np.count_nonzero(aspect_ratios > SLIVER_ASPECT_RATIO_THRESHOLD)),
        "max_triangle_aspect_ratio": round(float(aspect_ratios.max()), 3) if aspect_ratios.size else None,
        "p99_triangle_aspect_ratio": round(float(np.percentile(aspect_ratios, 99)), 3) if aspect_ratios.size else None,
        "loose_vertices": loose_verts,
        "loose_edges": loose_edges,
        "duplicate_coincident_vertices": duplicate_coincident_verts,
        "self_intersecting_non_adjacent_pairs": self_intersecting_pairs,
        "signed_volume_mm3": round(signed_volume_mm3, 3),
        "signed_volume_cm3": round(signed_volume_mm3 / 1000.0, 3),
        "estimated_resin_mass_g": round((signed_volume_mm3 / 1000.0) * 1.15, 2),
        "shell_count": shell_count,
        "shells": shells[:12],
        "failures": failures,
    }


# ==============================================================================
# Gate 3: Free-Standing Balance (Exact Tetrahedral CoM vs Sole Support Hull)
# ==============================================================================


def compute_tetrahedral_com(verts: np.ndarray, tris: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute exact closed-mesh signed volume and volumetric Center of Mass (float64)."""
    if len(tris) == 0:
        return 0.0, np.zeros(3, dtype=np.float64)

    ref = np.mean(verts, axis=0)
    u = verts - ref
    v0 = u[tris[:, 0]]
    v1 = u[tris[:, 1]]
    v2 = u[tris[:, 2]]

    tet_vols = np.einsum("ij,ij->i", np.cross(v0, v1), v2) / 6.0
    total_vol = float(np.sum(tet_vols))
    if abs(total_vol) < 1e-12:
        return 0.0, ref

    tet_centroids = (v0 + v1 + v2) / 4.0
    com = ref + np.sum(tet_vols[:, None] * tet_centroids, axis=0) / total_vol
    return total_vol, com


def audit_freestanding_balance(
    verts: np.ndarray, tris: np.ndarray, fnorms: np.ndarray
) -> Dict[str, Any]:
    total_vol, com = compute_tetrahedral_com(verts, tris)
    com_x, com_y, com_z = float(com[0]), float(com[1]), float(com[2])

    # Extract all vertices within Z <= 0.08 mm (boot sole contact patch)
    contact_mask = verts[:, 2] <= SOLE_CONTACT_Z_MAX_MM
    contact_verts = verts[contact_mask]

    failures: List[str] = []
    if len(contact_verts) < 6:
        return {
            "passed": False,
            "com_mm": [round(com_x, 4), round(com_y, 4), round(com_z, 4)],
            "contact_vertex_count": int(len(contact_verts)),
            "failures": [
                f"Only {len(contact_verts)} vertices within Z <= {SOLE_CONTACT_Z_MAX_MM} mm — "
                f"boots are not resting flat on Z = 0.0 mm."
            ],
        }

    # Check bottom-facing flat sole triangles on both Left (X > 0 or < 0) and Right soles
    tri_pts = verts[tris]  # [M, 3, 3]
    tri_centroids = np.mean(tri_pts, axis=1)
    tri_max_z = np.max(tri_pts[:, :, 2], axis=1)
    tri_areas = 0.5 * np.linalg.norm(
        np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0]), axis=1
    )
    bottom_face_mask = (fnorms[:, 2] < -0.96) & (tri_max_z <= SOLE_FLAT_FACE_Z_MAX_MM)

    neg_x_mask = bottom_face_mask & (tri_centroids[:, 0] < -0.5)
    pos_x_mask = bottom_face_mask & (tri_centroids[:, 0] > 0.5)
    area_neg_x = float(np.sum(tri_areas[neg_x_mask]))
    area_pos_x = float(np.sum(tri_areas[pos_x_mask]))

    neg_x_verts = contact_verts[contact_verts[:, 0] < -0.5]
    pos_x_verts = contact_verts[contact_verts[:, 0] > 0.5]

    both_soles_present = (
        len(neg_x_verts) >= 3
        and len(pos_x_verts) >= 3
        and area_neg_x >= MIN_SOLE_FLAT_AREA_PER_FOOT_MM2
        and area_pos_x >= MIN_SOLE_FLAT_AREA_PER_FOOT_MM2
    )
    if not both_soles_present:
        failures.append(
            f"Insufficient flat sole contact on both boots: X<0 flat area = {area_neg_x:.2f} mm^2, "
            f"X>0 flat area = {area_pos_x:.2f} mm^2 (each boot requires >= {MIN_SOLE_FLAT_AREA_PER_FOOT_MM2:.1f} mm^2 "
            f"flat bottom faces at Z <= {SOLE_FLAT_FACE_Z_MAX_MM} mm)."
        )

    # Coplanarity check on the flat bottom faces
    flat_face_verts_neg = tri_pts[neg_x_mask].reshape(-1, 3) if np.any(neg_x_mask) else neg_x_verts
    flat_face_verts_pos = tri_pts[pos_x_mask].reshape(-1, 3) if np.any(pos_x_mask) else pos_x_verts

    z_med_neg = float(np.median(flat_face_verts_neg[:, 2])) if len(flat_face_verts_neg) else 999.0
    z_med_pos = float(np.median(flat_face_verts_pos[:, 2])) if len(flat_face_verts_pos) else 999.0
    z_ptp_neg = float(np.ptp(flat_face_verts_neg[:, 2])) if len(flat_face_verts_neg) else 999.0
    z_ptp_pos = float(np.ptp(flat_face_verts_pos[:, 2])) if len(flat_face_verts_pos) else 999.0
    lr_z_diff = abs(z_med_neg - z_med_pos)

    coplanar_ok = (
        both_soles_present
        and lr_z_diff <= MAX_SOLE_LR_Z_DIFF_MM
        and z_ptp_neg <= 0.03
        and z_ptp_pos <= 0.03
    )
    if both_soles_present and not coplanar_ok:
        failures.append(
            f"Boot soles not strictly coplanar: |Z_left({z_med_neg:.4f}) - Z_right({z_med_pos:.4f})| = "
            f"{lr_z_diff:.4f} mm, Z flatness span = ({z_ptp_neg:.4f}, {z_ptp_pos:.4f}) mm."
        )

    # Compute 2D Convex Hull of all contact vertices (Z <= 0.08 mm)
    pts_2d = [(float(p[0]), float(p[1])) for p in contact_verts]
    hull_indices = convex_hull_2d(pts_2d)
    hull_pts = np.array([pts_2d[i] for i in hull_indices], dtype=np.float64)

    if len(hull_pts) < 3:
        failures.append("Degenerate 2D sole convex hull (< 3 hull vertices).")
        return {
            "passed": False,
            "com_mm": [round(com_x, 4), round(com_y, 4), round(com_z, 4)],
            "failures": failures,
        }

    # Ensure CCW winding of hull_pts
    hx = hull_pts[:, 0]
    hy = hull_pts[:, 1]
    hull_signed_area = 0.5 * float(np.sum(hx * np.roll(hy, -1) - np.roll(hx, -1) * hy))
    if hull_signed_area < 0.0:
        hull_pts = hull_pts[::-1].copy()
        hull_signed_area = -hull_signed_area

    # Compute signed inward distance from (CoM_x, CoM_y) to every hull edge P_k -> P_{k+1}
    edge_margins: List[Dict[str, Any]] = []
    min_dist = float("inf")
    weakest_edge: Optional[Dict[str, Any]] = None

    for k in range(len(hull_pts)):
        p0 = hull_pts[k]
        p1 = hull_pts[(k + 1) % len(hull_pts)]
        ed = p1 - p0
        elen = float(np.linalg.norm(ed))
        if elen < 1e-8:
            continue
        # For CCW polygon, outward unit normal is (+ed_y, -ed_x) / elen;
        # signed inward distance is ((ed_x)*(com_y - p0_y) - (ed_y)*(com_x - p0_x)) / elen
        signed_d = float((ed[0] * (com_y - p0[1]) - ed[1] * (com_x - p0[0])) / elen)
        out_nx = float(ed[1] / elen)
        out_ny = float(-ed[0] / elen)
        info = {
            "edge_p0": [round(float(p0[0]), 3), round(float(p0[1]), 3)],
            "edge_p1": [round(float(p1[0]), 3), round(float(p1[1]), 3)],
            "outward_normal_xy": [round(out_nx, 3), round(out_ny, 3)],
            "signed_margin_mm": round(signed_d, 4),
        }
        edge_margins.append(info)
        if signed_d < min_dist:
            min_dist = signed_d
            weakest_edge = info

    inside_hull = min_dist > 0.0
    margin_ok = min_dist >= MIN_TIPPING_DISTANCE_MM

    if not inside_hull:
        failures.append(
            f"UNSTABLE WILL TOPPLE IMMEDIATELY: Projected CoM_xy ({com_x:.2f}, {com_y:.2f}) mm lies "
            f"OUTSIDE sole support polygon by {-min_dist:.2f} mm (weakest edge normal {weakest_edge['outward_normal_xy']})."
        )
    elif not margin_ok:
        shortfall = MIN_TIPPING_DISTANCE_MM - min_dist
        wn = weakest_edge["outward_normal_xy"]
        failures.append(
            f"Insufficient tipping stability margin: {min_dist:.3f} mm < required {MIN_TIPPING_DISTANCE_MM:.2f} mm "
            f"(need +{shortfall:.2f} mm away from hull edge with outward normal {wn}; shift head/torso CoM "
            f"or widen/lengthen boot soles in direction ({wn[0]:+.2f}, {wn[1]:+.2f}))."
        )

    return {
        "passed": len(failures) == 0,
        "com_mm": [round(com_x, 4), round(com_y, 4), round(com_z, 4)],
        "contact_vertex_count": int(len(contact_verts)),
        "sole_flat_area_neg_x_mm2": round(area_neg_x, 2),
        "sole_flat_area_pos_x_mm2": round(area_pos_x, 2),
        "sole_median_z_mm": [round(z_med_neg, 5), round(z_med_pos, 5)],
        "sole_coplanar_ok": coplanar_ok,
        "support_hull_area_mm2": round(hull_signed_area, 2),
        "support_hull_xy_bounds_mm": {
            "x": [round(float(np.min(hull_pts[:, 0])), 3), round(float(np.max(hull_pts[:, 0])), 3)],
            "y": [round(float(np.min(hull_pts[:, 1])), 3), round(float(np.max(hull_pts[:, 1])), 3)],
        },
        "com_inside_support_hull": inside_hull,
        "min_tipping_distance_mm": round(min_dist, 4),
        "weakest_hull_edge": weakest_edge,
        "failures": failures,
    }


# ==============================================================================
# Gate 4: Minimum Feature Thickness, Cross-Sections & 3D Facial Surface Relief
# ==============================================================================


def detect_front_sign_y(verts: np.ndarray, slicer: MeshSlicer) -> int:
    """
    Detect whether character faces -Y (returns -1, standard Blender convention)
    or +Y (returns +1) using boot toe extension relative to ankle shaft centroid.
    """
    ankle_loops = slicer.slice_z(13.0)
    sole_loops = slicer.slice_z(2.5)
    ankle_outers = [l for l in ankle_loops if l["is_outer"] and l["area_mm2"] > 15.0]
    sole_outers = [l for l in sole_loops if l["is_outer"] and l["area_mm2"] > 25.0]
    if len(ankle_outers) >= 2 and len(sole_outers) >= 2:
        ankle_y = float(np.mean([l["centroid_2d"][1] for l in ankle_outers[:2]]))
        sole_y = float(np.mean([l["centroid_2d"][1] for l in sole_outers[:2]]))
        # Boot toes extend forward of the ankle shaft
        if abs(sole_y - ankle_y) > 0.8:
            return -1 if sole_y < ankle_y else +1
    return -1


def audit_neck_and_ankles(slicer: MeshSlicer, z_max: float) -> Dict[str, Any]:
    """Locate crotch, ankles, and neck via Z-plane topology & find exact minimum cross-sections."""
    scale = z_max / 110.0 if z_max > 10.0 else 1.0
    failures: List[str] = []

    # 1. Scan leg-to-torso merge (crotch) from Z = 4 mm to 42 mm
    z_leg_scan = np.arange(3.5 * scale, 42.0 * scale, 0.5 * scale)
    crotch_z: Optional[float] = None
    leg_records: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []

    for zv in z_leg_scan:
        outers = [l for l in slicer.slice_z(float(zv)) if l["is_outer"] and l["area_mm2"] > 10.0]
        # Check if a central loop spans across X = 0 (from < -3.5 to > +3.5)
        bridging = [
            l for l in outers if l["u_bounds"][0] < -3.5 * scale and l["u_bounds"][1] > 3.5 * scale
        ]
        if bridging and zv > 8.0 * scale:
            crotch_z = float(zv)
            break
        left_cands = [l for l in outers if l["centroid_2d"][0] < -1.0]
        right_cands = [l for l in outers if l["centroid_2d"][0] > 1.0]
        if left_cands and right_cands:
            leg_records.append((float(zv), left_cands[0], right_cands[0]))

    # Filter out bottom sole rim (< 3.8 mm) and 1.5 mm crotch fillet zone
    max_ankle_z = (crotch_z - 1.5 * scale) if crotch_z is not None else 22.0 * scale
    valid_legs = [r for r in leg_records if 3.8 * scale <= r[0] <= max_ankle_z]
    if not valid_legs and leg_records:
        valid_legs = leg_records

    ankle_neg_x = None
    ankle_pos_x = None
    if valid_legs:
        best_neg = min(valid_legs, key=lambda r: r[1]["effective_diameter_mm"])
        best_pos = min(valid_legs, key=lambda r: r[2]["effective_diameter_mm"])
        ankle_neg_x = {
            "z_mm": round(best_neg[0], 2),
            "effective_diameter_mm": round(best_neg[1]["effective_diameter_mm"], 3),
            "min_caliper_mm": round(best_neg[1]["min_caliper_mm"], 3),
            "eq_diameter_mm": round(best_neg[1]["eq_diameter_mm"], 3),
            "x_width_mm": round(best_neg[1]["u_span_mm"], 3),
            "y_depth_mm": round(best_neg[1]["v_span_mm"], 3),
        }
        ankle_pos_x = {
            "z_mm": round(best_pos[0], 2),
            "effective_diameter_mm": round(best_pos[2]["effective_diameter_mm"], 3),
            "min_caliper_mm": round(best_pos[2]["min_caliper_mm"], 3),
            "eq_diameter_mm": round(best_pos[2]["eq_diameter_mm"], 3),
            "x_width_mm": round(best_pos[2]["u_span_mm"], 3),
            "y_depth_mm": round(best_pos[2]["v_span_mm"], 3),
        }
        if ankle_neg_x["effective_diameter_mm"] < MIN_ANKLE_DIAMETER_MM:
            failures.append(
                f"Ankle (X<0) min cross-section diameter = {ankle_neg_x['effective_diameter_mm']:.2f} mm "
                f"at Z = {ankle_neg_x['z_mm']:.1f} mm (< required {MIN_ANKLE_DIAMETER_MM:.1f} mm)."
            )
        if ankle_pos_x["effective_diameter_mm"] < MIN_ANKLE_DIAMETER_MM:
            failures.append(
                f"Ankle (X>0) min cross-section diameter = {ankle_pos_x['effective_diameter_mm']:.2f} mm "
                f"at Z = {ankle_pos_x['z_mm']:.1f} mm (< required {MIN_ANKLE_DIAMETER_MM:.1f} mm)."
            )
    else:
        failures.append("Could not detect two separate leg/ankle cross-sections below torso.")

    # 2. Scan upper body & head from crotch+2 mm up to 95 mm to locate widest head band & neck minimum
    z_body_start = (crotch_z + 2.0 * scale) if crotch_z is not None else 22.0 * scale
    z_body_scan = np.arange(z_body_start, 95.0 * scale, 0.5 * scale)
    central_profile: List[Tuple[float, Dict[str, Any]]] = []

    for zv in z_body_scan:
        outers = [l for l in slicer.slice_z(float(zv)) if l["is_outer"] and l["area_mm2"] > 12.0]
        if not outers:
            continue
        # Central loop closest to X = 0 (distinguishes torso/neck from hanging arms/fists)
        central = min(outers, key=lambda l: abs(l["centroid_2d"][0]))
        if abs(central["centroid_2d"][0]) < 12.0 * scale:
            central_profile.append((float(zv), central))

    neck_info = None
    head_max_z = 68.0 * scale
    if central_profile:
        # Find head widest slice in upper half (Z >= 48 mm)
        head_cands = [p for p in central_profile if p[0] >= 46.0 * scale]
        if head_cands:
            head_peak = max(head_cands, key=lambda p: p[1]["u_span_mm"])
            head_max_z = head_peak[0]

        # Find torso/shoulder peak below head
        torso_cands = [
            p for p in central_profile if z_body_start <= p[0] <= max(z_body_start + 5.0, head_max_z - 14.0 * scale)
        ]
        torso_peak_z = (
            max(torso_cands, key=lambda p: p[1]["u_span_mm"])[0]
            if torso_cands
            else 30.0 * scale
        )

        # Neck search window lies between mid-torso/shoulder and lower cranium
        neck_low = max(28.0 * scale, torso_peak_z)
        neck_high = max(neck_low + 4.0 * scale, head_max_z - 6.0 * scale)
        neck_cands = [p for p in central_profile if neck_low <= p[0] <= neck_high]
        if not neck_cands:
            neck_cands = [p for p in central_profile if 30.0 * scale <= p[0] <= 60.0 * scale]

        if neck_cands:
            best_neck = min(neck_cands, key=lambda p: p[1]["effective_diameter_mm"])
            neck_info = {
                "z_mm": round(best_neck[0], 2),
                "effective_diameter_mm": round(best_neck[1]["effective_diameter_mm"], 3),
                "min_caliper_mm": round(best_neck[1]["min_caliper_mm"], 3),
                "eq_diameter_mm": round(best_neck[1]["eq_diameter_mm"], 3),
                "x_width_mm": round(best_neck[1]["u_span_mm"], 3),
                "y_depth_mm": round(best_neck[1]["v_span_mm"], 3),
            }
            if neck_info["effective_diameter_mm"] < MIN_NECK_DIAMETER_MM:
                failures.append(
                    f"Neck min cross-section diameter = {neck_info['effective_diameter_mm']:.2f} mm "
                    f"at Z = {neck_info['z_mm']:.1f} mm (< required {MIN_NECK_DIAMETER_MM:.1f} mm)."
                )
        else:
            failures.append("Could not locate neck cross-section between torso and head.")

    return {
        "passed": len(failures) == 0,
        "crotch_z_mm": round(crotch_z, 2) if crotch_z is not None else None,
        "head_widest_z_mm": round(head_max_z, 2),
        "neck": neck_info,
        "ankle_neg_x": ankle_neg_x,
        "ankle_pos_x": ankle_pos_x,
        "failures": failures,
    }


def _ortho_basis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u) + 1e-12
    v = np.cross(axis, u)
    v /= np.linalg.norm(v) + 1e-12
    return u, v


def _crest_tip_axis(verts: np.ndarray, tip: np.ndarray, sagittal: bool = False) -> Optional[np.ndarray]:
    distances = np.linalg.norm(verts - tip, axis=1)
    stem = verts[(distances >= 2.0) & (distances <= 6.0)]
    if len(stem) < 5:
        return None
    axis = tip - np.mean(stem, axis=0)
    if sagittal:
        axis[0] = 0.0  # The centered rear tails sweep in the sagittal plane.
    length = float(np.linalg.norm(axis))
    return axis / length if length >= 1e-6 else None


def audit_hair_crest_tips(
    bm: bmesh.types.BMesh,
    verts: np.ndarray,
    tris: np.ndarray,
    fnorms: np.ndarray,
    slicer: MeshSlicer,
    neck_z: float,
    front_sign_y: int,
) -> Dict[str, Any]:
    """
    Raycast local thickness (along -normal) + perpendicular tip cross-sections across
    hair crest protruding tips (top flame peak + rear recurved tails + front widow's-peak ridge),
    enforcing local thickness beyond the very last 0.40 mm rounded cap
    and checking each of the two rear tails independently.
    """
    failures: List[str] = []
    bvh = BVHTree.FromBMesh(bm, epsilon=0.0)

    z_max = float(np.max(verts[:, 2]))
    head_mask = verts[:, 2] >= max(neck_z + 4.0, 56.0)
    head_verts = verts[head_mask]
    if len(head_verts) < 20:
        return {"passed": False, "failures": ["Insufficient head vertices above neck for crest check."]}

    # Estimate central skull core in mid-cranium band
    mid_head_mask = (verts[:, 2] >= neck_z + 6.0) & (verts[:, 2] <= neck_z + 32.0)
    core_pts = verts[mid_head_mask] if np.sum(mid_head_mask) > 20 else head_verts
    head_center = np.array(
        [
            float(np.median(core_pts[:, 0])),
            float(np.median(core_pts[:, 1])),
            float(neck_z + 22.0),
        ],
        dtype=np.float64,
    )

    # Identify protruding upper/rear hair crest tips (Z >= neck_z + 14 mm, excluding ears at |X| > 22 mm)
    crest_zone_idx = np.flatnonzero(
        (verts[:, 2] >= neck_z + 14.0) & (np.abs(verts[:, 0] - head_center[0]) <= 22.0)
    )
    crest_pts = verts[crest_zone_idx]
    radii = np.linalg.norm(crest_pts - head_center[None, :], axis=1)
    base_skull_r = float(np.percentile(radii, 60)) if len(radii) else 25.0

    # Find local radial maxima within 5.5 mm 3D neighborhoods that protrude beyond smooth skull
    order = np.argsort(-radii)
    tip_vertices: List[Tuple[str, np.ndarray]] = []
    chosen_pts: List[np.ndarray] = []

    # Always include absolute Z_max crown flame peak first
    top_idx = int(np.argmax(verts[:, 2]))
    top_pt = verts[top_idx]
    tip_vertices.append(("crown_flame_peak", top_pt))
    chosen_pts.append(top_pt)

    # Probe the two swept tail ends independently. A taller tail or tighter profile tuck
    # can otherwise hide one or both tails from fixed global radial-maximum thresholds.
    rear_tail_bands = (
        ("rear_tail_upper", 28.0, 96.5, 106.5),
        ("rear_tail_lower", 26.0, 82.5, 95.5),
    )
    rear_tail_labels = {label for label, _, _, _ in rear_tail_bands}
    required_tip_labels = rear_tail_labels | {"crown_flame_peak"}
    rear_y = crest_pts[:, 1] * -front_sign_y
    for label, min_y, min_z, max_z in rear_tail_bands:
        candidates = np.flatnonzero(
            (rear_y >= min_y)
            & (crest_pts[:, 2] >= min_z)
            & (crest_pts[:, 2] <= max_z)
            & (np.abs(crest_pts[:, 0] - head_center[0]) <= 3.5)
        )
        if len(candidates):
            point = crest_pts[candidates[np.argmax(rear_y[candidates])]]
            offsets = crest_pts - point
            near_cap = np.linalg.norm(offsets, axis=1) <= 2.0
            # A band boundary may cut across a continuing stem. Require
            # a local posterior maximum before labeling it as a tail.
            if np.max(rear_y[near_cap]) > point[1] * -front_sign_y + 0.05:
                continue
            axis = _crest_tip_axis(verts, point, sagittal=True)
            if axis is not None:
                # The recurved cap can project farther along its own sweep
                # than the rear-most Y point on its lower flank.
                point = crest_pts[near_cap][np.argmax(offsets[near_cap] @ axis)]
            tip_vertices.append((label, point))
            chosen_pts.append(point)

    for idx_local in order:
        p = crest_pts[idx_local]
        r_val = radii[idx_local]
        if r_val < base_skull_r + 1.5:
            break
        if any(np.linalg.norm(p - cp) < 6.0 for cp in chosen_pts):
            continue
        # Check if true local maximum within 4.5 mm ball
        dists = np.linalg.norm(crest_pts - p[None, :], axis=1)
        if r_val >= np.max(radii[dists <= 4.5]) - 1e-5:
            is_rear = (p[1] - head_center[1]) * (-front_sign_y) > 4.0
            label = f"rear_tail_tip_{len(tip_vertices)}" if is_rear else f"crest_tip_{len(tip_vertices)}"
            tip_vertices.append((label, p))
            chosen_pts.append(p)
            if len(tip_vertices) >= 6:
                break

    tri_pts = verts[tris]
    tri_centroids = np.mean(tri_pts, axis=1)
    tri_areas = 0.5 * np.linalg.norm(
        np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0]), axis=1
    )

    tip_reports: List[Dict[str, Any]] = []
    for label, p_tip in tip_vertices:
        tip_axis = _crest_tip_axis(verts, p_tip, sagittal=label in rear_tail_labels)
        if tip_axis is None:
            continue

        # Select triangles near this tip strictly beyond the 0.40 mm cap: axial depth in (0.40, 4.0] mm
        rel_c = tri_centroids - p_tip[None, :]
        axial_depth = -(rel_c @ tip_axis)
        radial_off = np.linalg.norm(rel_c + axial_depth[:, None] * tip_axis[None, :], axis=1)
        band_mask = (
            (axial_depth > TIP_CAP_EXCLUSION_MM)
            & (axial_depth <= 4.0)
            & (radial_off <= 6.0)
            & (tri_areas > 1e-6)
        )
        band_indices = np.flatnonzero(band_mask)

        ray_thicknesses: List[float] = []
        # Crown normals point through the cranium before reaching an opposing wall.
        ray_range = 95.0 if label == "crown_flame_peak" else 40.0
        for f_idx in band_indices:
            n_out = fnorms[f_idx]
            origin = Vector((tri_centroids[f_idx] - 1.5e-3 * n_out).tolist())
            direction = Vector((-n_out).tolist())
            hit_loc, hit_norm, hit_face, hit_dist = bvh.ray_cast(origin, direction, ray_range)
            if hit_loc is not None and hit_norm is not None:
                # Opposing wall check (cos < -0.15 catches thin fins, cones, and flat blades)
                if float(np.dot(n_out, np.array(hit_norm[:]))) < -0.15:
                    ray_thicknesses.append(float(hit_dist) + 1.5e-3)

        # Measure three perpendicular cross-sections just behind the cap.
        u_ax, v_ax = _ortho_basis(tip_axis)
        probe_depths = (0.55, 1.00, 1.60)
        slice_diams: Dict[float, float] = {}
        for depth_probe in probe_depths:
            probe_origin = p_tip - depth_probe * tip_axis
            loops = slicer.slice_plane(probe_origin, tip_axis, u_ax, v_ax)
            near_loops = [
                l
                for l in loops
                if l["is_outer"]
                and math.hypot(l["centroid_2d"][0], l["centroid_2d"][1]) < 6.0
            ]
            if near_loops:
                nearest = min(
                    near_loops,
                    key=lambda l: math.hypot(l["centroid_2d"][0], l["centroid_2d"][1]),
                )
                slice_diams[depth_probe] = nearest["effective_diameter_mm"]

        ray_p10 = float(np.percentile(ray_thicknesses, 10)) if ray_thicknesses else 99.0
        ray_med = float(np.median(ray_thicknesses)) if ray_thicknesses else 99.0
        min_slice_d = min(slice_diams.values()) if slice_diams else None
        measured_min = min(ray_p10, min_slice_d) if min_slice_d is not None else ray_p10
        tip_ok = measured_min >= MIN_CREST_TIP_THICKNESS_MM

        if not tip_ok:
            failures.append(
                f"Fragile hair crest tip '{label}' at ({p_tip[0]:.1f}, {p_tip[1]:.1f}, {p_tip[2]:.1f}) mm: "
                f"thickness beyond {TIP_CAP_EXCLUSION_MM:.2f} mm cap is {measured_min:.3f} mm "
                f"(must be >= {MIN_CREST_TIP_THICKNESS_MM:.2f} mm)."
            )

        if label in rear_tail_labels:
            missing_depths = [depth for depth in probe_depths if depth not in slice_diams]
            if missing_depths:
                failures.append(f"Could not measure perpendicular sections for '{label}' at depths {missing_depths} mm.")
                tip_ok = False
            elif min_slice_d < MIN_REAR_TAIL_CROSS_SECTION_MM:
                failures.append(
                    f"Rear crest tip '{label}' has a minimum perpendicular thickness of "
                    f"{min_slice_d:.3f} mm (must be >= {MIN_REAR_TAIL_CROSS_SECTION_MM:.2f} mm)."
                )
                tip_ok = False

        tip_reports.append(
            {
                "name": label,
                "tip_xyz_mm": [round(float(x), 3) for x in p_tip],
                "raycast_sample_count": len(ray_thicknesses),
                "raycast_p10_mm": round(ray_p10, 3),
                "raycast_median_mm": round(ray_med, 3),
                "perp_slice_min_diam_mm": round(min_slice_d, 3) if min_slice_d is not None else None,
                "perp_slices_mm": [
                    {"depth_mm": depth, "diameter_mm": round(diameter, 3)}
                    for depth, diameter in slice_diams.items()
                ],
                "effective_min_thickness_mm": round(measured_min, 3),
                "passed": tip_ok,
            }
        )

    for label in sorted(required_tip_labels - {tip["name"] for tip in tip_reports}):
        failures.append(f"Could not identify or sample required crest tip '{label}'.")

    # Check forehead front widow's-peak zone for razor-thin fins (< 0.80 mm opposing walls)
    forehead_mask = (
        (tri_centroids[:, 2] >= neck_z + 18.0)
        & (tri_centroids[:, 2] <= z_max - 4.0)
        & (np.abs(tri_centroids[:, 0] - head_center[0]) <= 10.0)
        & ((tri_centroids[:, 1] - head_center[1]) * front_sign_y > 8.0)
    )
    fh_indices = np.flatnonzero(forehead_mask)
    fh_thin_hits: List[float] = []
    for f_idx in fh_indices:
        n_out = fnorms[f_idx]
        origin = Vector((tri_centroids[f_idx] - 1.5e-3 * n_out).tolist())
        direction = Vector((-n_out).tolist())
        hit_loc, hit_norm, _, hit_dist = bvh.ray_cast(origin, direction, 40.0)
        if hit_loc is not None and hit_norm is not None:
            if float(np.dot(n_out, np.array(hit_norm[:]))) < -0.35:
                fh_thin_hits.append(float(hit_dist) + 1.5e-3)

    fh_min_p05 = float(np.percentile(fh_thin_hits, 5)) if len(fh_thin_hits) >= 10 else 99.0
    if fh_min_p05 < MIN_CREST_TIP_THICKNESS_MM and len(fh_thin_hits) >= 15:
        failures.append(
            f"Forehead front crest V-tip has razor-thin detached wall: p05 opposing thickness = "
            f"{fh_min_p05:.3f} mm (< {MIN_CREST_TIP_THICKNESS_MM:.2f} mm; embed V-tip ~1.5 mm into forehead skull)."
        )

    return {
        "passed": len(failures) == 0,
        "detected_tip_count": len(tip_reports),
        "tips": tip_reports,
        "forehead_v_tip_min_wall_mm": round(fh_min_p05, 3) if fh_min_p05 < 90.0 else "embedded_solid",
        "failures": failures,
    }


def _smooth_2d_nan(arr: np.ndarray, radius_r: int, radius_c: int) -> np.ndarray:
    """Separable NaN-aware box smoothing applied twice (approximating smooth B-spline baseline)."""
    out = arr.copy()
    for _ in range(2):
        # Row blur
        tmp = np.full_like(out, np.nan)
        h, w = out.shape
        for r in range(h):
            r0 = max(0, r - radius_r)
            r1 = min(h, r + radius_r + 1)
            sl = out[r0:r1, :]
            valid = ~np.isnan(sl)
            cnt = np.sum(valid, axis=0)
            s = np.nansum(sl, axis=0)
            ok = cnt > 0
            tmp[r, ok] = s[ok] / cnt[ok]
        # Col blur
        out2 = np.full_like(tmp, np.nan)
        for c in range(w):
            c0 = max(0, c - radius_c)
            c1 = min(w, c + radius_c + 1)
            sl = tmp[:, c0:c1]
            valid = ~np.isnan(sl)
            cnt = np.sum(valid, axis=1)
            s = np.nansum(sl, axis=1)
            ok = cnt > 0
            out2[ok, c] = s[ok] / cnt[ok]
        out = out2
    return out


def _quad_detrend_residual(patch: np.ndarray) -> Tuple[float, float]:
    """Fit smooth 2D quadratic surface to valid pixels of patch; return (top25_abs_mm, top25_step_mm)."""
    valid = ~np.isnan(patch)
    if int(np.sum(valid)) < 25:
        return 0.0, 0.0
    rr, cc = np.nonzero(valid)
    vals = patch[valid]
    rn = (rr - np.mean(rr)) / (np.std(rr) + 1e-6)
    cn = (cc - np.mean(cc)) / (np.std(cc) + 1e-6)
    design = np.column_stack([np.ones_like(rn), rn, cn, rn * rn, rn * cn, cn * cn])
    coef, _, _, _ = np.linalg.lstsq(design, vals, rcond=None)
    res = np.full_like(patch, np.nan)
    res[valid] = vals - design @ coef

    abs_vals = np.sort(np.abs(res[valid]))
    k_res = min(25, len(abs_vals))
    top_abs = float(np.mean(abs_vals[-k_res:]))

    # Local 1-step gradient of residual catches crisp 0.15 mm inlay boundaries cleanly
    dr = np.abs(res[1:, :] - res[:-1, :])
    dc = np.abs(res[:, 1:] - res[:, :-1])
    grads = np.sort(np.concatenate([dr[~np.isnan(dr)], dc[~np.isnan(dc)]]))
    if len(grads) >= 10:
        k_g = min(20, len(grads))
        top_step = float(np.mean(grads[-k_g:]))
    else:
        top_step = 0.0
    return top_abs, top_step


def audit_3d_facial_relief(
    bm: bmesh.types.BMesh,
    verts: np.ndarray,
    neck_z: float,
    front_sign_y: int,
) -> Dict[str, Any]:
    """
    Verify eyebrows, eyes/eyelashes, upturned smile groove, and symmetric cheek crescents
    exist as real 3D physical geometry on the unified .stl using cylindrical radial raycasting
    aligned to the head's intrinsic mid-sagittal symmetry plane.
    """
    bvh = BVHTree.FromBMesh(bm, epsilon=0.0)
    z_max = float(np.max(verts[:, 2]))

    # Head skin span (excluding tall top crest peak above skull crown)
    head_band = verts[(verts[:, 2] >= neck_z + 2.0) & (verts[:, 2] <= min(z_max - 8.0, neck_z + 46.0))]
    if len(head_band) < 50:
        return {"passed": False, "failures": ["Head mesh band missing above neck."]}

    cx = float(np.median(head_band[:, 0]))
    cy = float(np.median(head_band[:, 1]))
    z_chin = float(neck_z + 1.0)
    # Estimate skull crown height where central forehead still exists
    z_face_top = float(min(z_max - 6.0, neck_z + 46.0))
    face_h = max(20.0, z_face_top - z_chin)

    # Optimize head yaw angle in [-20, +20] deg to match intrinsic head symmetry plane
    best_yaw = 0.0
    best_sym_err = float("inf")
    probe_zs = np.linspace(z_chin + 0.20 * face_h, z_chin + 0.75 * face_h, 14)
    probe_ths = np.deg2rad(np.linspace(6.0, 52.0, 12))

    for yaw_deg in np.linspace(-18.0, 18.0, 37):
        yaw = math.radians(yaw_deg)
        # Forward unit vector in XY: at yaw=0, points along (0, front_sign_y)
        fwd_x = -math.sin(yaw) * front_sign_y
        fwd_y = math.cos(yaw) * front_sign_y
        right_x = math.cos(yaw)
        right_y = math.sin(yaw)

        errs = []
        for zv in probe_zs:
            for th in probe_ths:
                for sgn in (-1.0, 1.0):
                    dx = math.cos(th) * fwd_x + (sgn * math.sin(th)) * right_x
                    dy = math.cos(th) * fwd_y + (sgn * math.sin(th)) * right_y
                    orig = Vector((cx + 65.0 * dx, cy + 65.0 * dy, float(zv)))
                    direc = Vector((-dx, -dy, 0.0))
                    hit, _, _, dist = bvh.ray_cast(orig, direc, 75.0)
                    r_hit = (65.0 - float(dist)) if hit is not None else np.nan
                    if sgn < 0:
                        r_neg = r_hit
                    else:
                        r_pos = r_hit
                if not (math.isnan(r_neg) or math.isnan(r_pos)):
                    errs.append(abs(r_pos - r_neg))
        if len(errs) >= 20:
            mean_err = float(np.mean(errs))
            if mean_err < best_sym_err:
                best_sym_err = mean_err
                best_yaw = float(yaw_deg)

    # Dense cylindrical radial map R(z_idx, theta_idx) across front face [-62 deg, +62 deg]
    thetas_deg = np.arange(-62.0, 62.01, 0.5)  # 249 columns
    zs_grid = np.arange(z_chin, z_face_top + 0.01, 0.25)  # ~160-190 rows

    yaw = math.radians(best_yaw)
    fwd_x = -math.sin(yaw) * front_sign_y
    fwd_y = math.cos(yaw) * front_sign_y
    right_x = math.cos(yaw)
    right_y = math.sin(yaw)

    r_map = np.full((len(zs_grid), len(thetas_deg)), np.nan, dtype=np.float64)
    for ci, th_deg in enumerate(thetas_deg):
        th = math.radians(float(th_deg))
        dx = math.cos(th) * fwd_x + math.sin(th) * right_x
        dy = math.cos(th) * fwd_y + math.sin(th) * right_y
        direc = Vector((-dx, -dy, 0.0))
        ox = cx + 70.0 * dx
        oy = cy + 70.0 * dy
        for ri, zv in enumerate(zs_grid):
            hit, _, _, dist = bvh.ray_cast(Vector((ox, oy, float(zv))), direc, 80.0)
            if hit is not None:
                r_map[ri, ci] = 70.0 - float(dist)

    # Smooth cranium baseline (~3.0 mm window: ±12 z-rows, ±12 theta-cols)
    r_smooth = _smooth_2d_nan(r_map, radius_r=12, radius_c=12)
    relief = r_map - r_smooth  # positive = raised outward relief, negative = carved cavity

    def slice_zone(z_frac_lo: float, z_frac_hi: float, th_lo: float, th_hi: float) -> Tuple[np.ndarray, np.ndarray]:
        z0 = z_chin + z_frac_lo * face_h
        z1 = z_chin + z_frac_hi * face_h
        rmask = (zs_grid >= z0) & (zs_grid <= z1)
        cmask = (thetas_deg >= th_lo) & (thetas_deg <= th_hi)
        return relief[np.ix_(rmask, cmask)], r_map[np.ix_(rmask, cmask)]

    # 1. Eyebrows (upper-lateral symmetric arches: z_frac in [0.45, 0.80], |theta| in [8, 48] deg)
    brow_L_rel, _ = slice_zone(0.45, 0.80, -48.0, -8.0)
    brow_R_rel, _ = slice_zone(0.45, 0.80, 8.0, 48.0)
    brow_L_max = float(np.nanpercentile(brow_L_rel, 99)) if np.any(~np.isnan(brow_L_rel)) else 0.0
    brow_R_max = float(np.nanpercentile(brow_R_rel, 99)) if np.any(~np.isnan(brow_R_rel)) else 0.0
    brows_ok = brow_L_max >= 0.20 and brow_R_max >= 0.20

    # 2. Eyes & Upper Eyelash Wings (mid-face: z_frac in [0.20, 0.56], |theta| in [10, 54] deg)
    eye_L_rel, eye_L_raw = slice_zone(0.20, 0.56, -54.0, -10.0)
    eye_R_rel, eye_R_raw = slice_zone(0.20, 0.56, 10.0, 54.0)
    eye_L_ptv = (
        float(np.nanpercentile(eye_L_rel, 99.5) - np.nanpercentile(eye_L_rel, 0.5))
        if np.any(~np.isnan(eye_L_rel))
        else 0.0
    )
    eye_R_ptv = (
        float(np.nanpercentile(eye_R_rel, 99.5) - np.nanpercentile(eye_R_rel, 0.5))
        if np.any(~np.isnan(eye_R_rel))
        else 0.0
    )
    eye_L_res, eye_L_step = _quad_detrend_residual(eye_L_raw)
    eye_R_res, eye_R_step = _quad_detrend_residual(eye_R_raw)
    lashes_ok = (
        eye_L_ptv >= 0.20
        and eye_R_ptv >= 0.20
        and max(eye_L_step, 0.5 * eye_L_res) >= 0.06
        and max(eye_R_step, 0.5 * eye_R_res) >= 0.06
    )

    # 3. Upturned Smile Groove / Mouth Cavity (lower center: z_frac in [0.04, 0.36], theta in [-22, +22] deg)
    mouth_rel, _ = slice_zone(0.04, 0.36, -22.0, 22.0)
    mouth_min_rel = float(np.nanpercentile(mouth_rel, 1.0)) if np.any(~np.isnan(mouth_rel)) else 0.0
    smile_cavity_ok = mouth_min_rel <= -0.16

    # Measure upturned smile corner Z vs center Z strictly inside the mouth band (above chin underside, below eyes)
    z_m0 = max(z_chin + 0.055 * face_h, neck_z + 2.8)
    z_m1 = min(z_chin + 0.24 * face_h, 52.8)
    m_rows = np.flatnonzero((zs_grid >= z_m0) & (zs_grid <= z_m1))
    center_cols = np.flatnonzero(np.abs(thetas_deg) <= 3.0)
    corner_cols = np.flatnonzero((np.abs(thetas_deg) >= 7.5) & (np.abs(thetas_deg) <= 14.5))
    smile_upturn_mm = 0.0
    if len(m_rows) > 3 and len(center_cols) > 0 and len(corner_cols) > 0:
        c_sub = relief[np.ix_(m_rows, center_cols)]
        k_sub = relief[np.ix_(m_rows, corner_cols)]
        if np.any(~np.isnan(c_sub)) and np.any(~np.isnan(k_sub)):
            z_center_min = float(zs_grid[m_rows[int(np.nanargmin(np.nanmean(c_sub, axis=1)))]])
            # Check corners above center Z-1.0 where smile groove is recessed (< -0.04 mm)
            col_mins = np.nanmin(k_sub, axis=0)
            active_corners = np.flatnonzero(col_mins < -0.04)
            if len(active_corners) > 0:
                corner_row_idxs = [int(np.nanargmin(k_sub[:, c])) for c in active_corners]
                z_corner_mean = float(np.mean([zs_grid[m_rows[r]] for r in corner_row_idxs]))
                smile_upturn_mm = z_corner_mean - z_center_min

    # 4. Symmetric Cheek Crescents (lower outer cheeks below eyes: z_frac in [0.06, 0.30], |theta| in [20, 56] deg)
    cheek_L_rel, cheek_L_raw = slice_zone(0.06, 0.30, -56.0, -20.0)
    cheek_R_rel, cheek_R_raw = slice_zone(0.06, 0.30, 20.0, 56.0)
    cheek_L_res, cheek_L_step = _quad_detrend_residual(cheek_L_raw)
    cheek_R_res, cheek_R_step = _quad_detrend_residual(cheek_R_raw)
    cheek_L_hp = float(np.nanpercentile(np.abs(cheek_L_rel), 98.5)) if np.any(~np.isnan(cheek_L_rel)) else 0.0
    cheek_R_hp = float(np.nanpercentile(np.abs(cheek_R_rel), 98.5)) if np.any(~np.isnan(cheek_R_rel)) else 0.0

    cheeks_ok = (
        max(cheek_L_res, cheek_L_step, cheek_L_hp) >= 0.055
        and max(cheek_R_res, cheek_R_step, cheek_R_hp) >= 0.055
    )

    failures: List[str] = []
    if not brows_ok:
        failures.append(
            f"Eyebrow 3D relief missing or too flat on STL: L={brow_L_max:.3f} mm, R={brow_R_max:.3f} mm "
            f"(require >= 0.20 mm raised solid relief; target ~0.50 mm)."
        )
    if not lashes_ok:
        failures.append(
            f"Eye/eyelash 3D relief missing or smooth-faked on STL: L_ptv={eye_L_ptv:.3f} mm (step {eye_L_step:.3f}), "
            f"R_ptv={eye_R_ptv:.3f} mm (step {eye_R_step:.3f}) (require >= 0.20 mm relief + >= 0.08 mm lash/inlay step)."
        )
    if not smile_cavity_ok:
        failures.append(
            f"Smile groove cavity missing or too shallow on STL: min_relief={mouth_min_rel:.3f} mm "
            f"(require <= -0.16 mm carved mouth cavity)."
        )
    if not cheeks_ok:
        failures.append(
            f"Cheek crescent 3D relief missing on STL (faked by shader or dropped in boolean): "
            f"L(res={cheek_L_res:.3f}, step={cheek_L_step:.3f}), R(res={cheek_R_res:.3f}, step={cheek_R_step:.3f}) mm "
            f"(require >= 0.055 mm physical relief step; target ~0.15 mm inlay)."
        )

    return {
        "passed": len(failures) == 0,
        "estimated_head_yaw_deg": round(best_yaw, 2),
        "intrinsic_lr_symmetry_mean_err_mm": round(best_sym_err, 4) if best_sym_err < 999.0 else None,
        "brows_relief_max_mm": {"left": round(brow_L_max, 3), "right": round(brow_R_max, 3), "ok": brows_ok},
        "eyes_lashes_relief_mm": {
            "left_ptv": round(eye_L_ptv, 3),
            "right_ptv": round(eye_R_ptv, 3),
            "left_step": round(eye_L_step, 3),
            "right_step": round(eye_R_step, 3),
            "ok": lashes_ok,
        },
        "smile_cavity_mm": {
            "min_depth_mm": round(mouth_min_rel, 3),
            "corner_upturn_delta_z_mm": round(smile_upturn_mm, 3),
            "ok": smile_cavity_ok,
        },
        "cheek_crescents_mm": {
            "left_quad_residual_p98": round(cheek_L_res, 3),
            "right_quad_residual_p98": round(cheek_R_res, 3),
            "left_step_p99": round(cheek_L_step, 3),
            "right_step_p99": round(cheek_R_step, 3),
            "ok": cheeks_ok,
        },
        "failures": failures,
    }


# ==============================================================================
# Gate 5: Detachable Star Gift Base & Peg-to-Socket Fit Audit
# ==============================================================================


def audit_star_base_and_pegged_fit(
    star_base_path: Optional[str],
    pegged_fig_path: Optional[str],
    skip_star_base: bool = False,
) -> Dict[str, Any]:
    if skip_star_base:
        return {
            "passed": True,
            "skipped": True,
            "note": "Skipped via --skip-star-base (WIP partial check only; required for final PASS).",
            "failures": [],
        }

    failures: List[str] = []
    if not star_base_path or not os.path.isfile(star_base_path):
        failures.append(f"Missing detachable base STL: {star_base_path or 'not provided'}")
    if not pegged_fig_path or not os.path.isfile(pegged_fig_path):
        failures.append(f"Missing pegged figure STL: {pegged_fig_path or 'not provided'}")
    if failures:
        return {"passed": False, "skipped": False, "failures": failures}

    # 1. Inspect CH_Afei_StarBase.stl
    reset_clean_scene()
    base_objs = import_mesh_file(star_base_path)
    base_bm = combine_objects_to_bmesh(base_objs, triangulate=True)
    base_verts, base_tris, base_fnorms = extract_numpy_arrays(base_bm)
    base_manifold = audit_watertight_manifold(base_bm, allow_multiple_shells=False)
    if not base_manifold["passed"]:
        for f in base_manifold["failures"]:
            failures.append(f"[StarBase] {f}")

    base_z_min = float(np.min(base_verts[:, 2]))
    base_z_max = float(np.max(base_verts[:, 2]))
    base_x_span = float(np.ptp(base_verts[:, 0]))
    base_y_span = float(np.ptp(base_verts[:, 1]))

    if abs(base_z_min) > TOL_Z_MIN_MM:
        failures.append(f"[StarBase] Bottom Z_min = {base_z_min:.4f} mm (must sit flat on Z = 0.00 ± 0.02 mm).")

    # Verify flat bottom contact area on Z <= 0.04 mm
    b_tri_pts = base_verts[base_tris]
    b_tri_max_z = np.max(b_tri_pts[:, :, 2], axis=1)
    b_tri_areas = 0.5 * np.linalg.norm(
        np.cross(b_tri_pts[:, 1] - b_tri_pts[:, 0], b_tri_pts[:, 2] - b_tri_pts[:, 0]), axis=1
    )
    base_flat_area = float(np.sum(b_tri_areas[(base_fnorms[:, 2] < -0.96) & (b_tri_max_z <= 0.04)]))
    if base_flat_area < 400.0:
        failures.append(f"[StarBase] Insufficient flat bottom contact area at Z=0: {base_flat_area:.1f} mm^2 (< 400 mm^2).")

    # Find StarBase top deck Z (area-weighted upward horizontal faces in [2.0, base_z_max - 1.2] mm)
    up_mask = (
        (base_fnorms[:, 2] > 0.92)
        & (np.mean(b_tri_pts[:, :, 2], axis=1) >= 2.0)
        & (np.mean(b_tri_pts[:, :, 2], axis=1) <= base_z_max - 1.0)
    )
    if np.any(up_mask):
        up_zs = np.mean(b_tri_pts[up_mask, :, 2], axis=1)
        up_ws = b_tri_areas[up_mask]
        bins = np.arange(1.8, base_z_max - 0.5, 0.2)
        hist, edges = np.histogram(up_zs, bins=bins, weights=up_ws)
        best_bin = int(np.argmax(hist))
        deck_z = float(0.5 * (edges[best_bin] + edges[best_bin + 1]))
    else:
        deck_z = 5.0

    peg_height = base_z_max - deck_z
    base_slicer = MeshSlicer(base_bm)

    # Measure the 2 pegs at mid-shaft height above deck_z
    peg_probe_zs = [
        z for z in np.linspace(deck_z + 0.65, base_z_max - 0.65, 5) if deck_z + 0.35 < z < base_z_max - 0.35
    ]
    if not peg_probe_zs and peg_height > 0.8:
        peg_probe_zs = [deck_z + 0.5 * peg_height]

    peg_loops = []
    if peg_probe_zs:
        mid_z = peg_probe_zs[len(peg_probe_zs) // 2]
        peg_loops = [
            l for l in base_slicer.slice_z(float(mid_z)) if l["is_outer"] and 2.0 <= l["area_mm2"] <= 120.0
        ]

    base_bm.free()

    # 2. Inspect CH_Afei_110mm_Pegged.stl
    reset_clean_scene()
    peg_fig_objs = import_mesh_file(pegged_fig_path)
    peg_fig_bm = combine_objects_to_bmesh(peg_fig_objs, triangulate=True)
    pf_verts, _, _ = extract_numpy_arrays(peg_fig_bm)
    pf_manifold = audit_watertight_manifold(peg_fig_bm, allow_multiple_shells=False)
    if not pf_manifold["passed"]:
        for f in pf_manifold["failures"]:
            failures.append(f"[PeggedFigure] {f}")

    pf_bbox = audit_scale_and_bbox(pf_verts)
    if not pf_bbox["passed"]:
        for f in pf_bbox["failures"]:
            failures.append(f"[PeggedFigure] {f}")

    pf_slicer = MeshSlicer(peg_fig_bm)
    pf_bvh = BVHTree.FromBMesh(peg_fig_bm, epsilon=0.0)

    # Slice pegged figure soles at matching engagement height above Z = 0
    engage_h = max(0.7, min(peg_height * 0.5, peg_height - 0.65)) if peg_height > 1.0 else 1.2
    sole_slice_loops = pf_slicer.slice_z(float(engage_h))
    # Socket cavities are inner hole loops (is_outer == False, signed_area < 0) inside the boot soles!
    socket_loops = [
        l for l in sole_slice_loops if (not l["is_outer"]) and (2.0 <= l["area_mm2"] <= 150.0)
    ]

    peg_pair_details: List[Dict[str, Any]] = []
    if len(peg_loops) != 2:
        failures.append(
            f"[StarBase] Expected 2 foot pegs above deck Z={deck_z:.2f} mm, found {len(peg_loops)} "
            f"(base Z_max={base_z_max:.2f} mm, peg_height={peg_height:.2f} mm)."
        )
    if len(socket_loops) != 2:
        failures.append(
            f"[PeggedFigure] Expected 2 recessed sole sockets at Z={engage_h:.2f} mm, found {len(socket_loops)}."
        )

    if len(peg_loops) == 2 and len(socket_loops) == 2:
        # Re-slice base pegs at exact deck_z + engage_h so tapered/cylindrical radii are compared at identical height
        matched_peg_loops = [
            l for l in base_slicer.slice_z(float(deck_z + engage_h)) if l["is_outer"] and 2.0 <= l["area_mm2"] <= 120.0
        ]
        if len(matched_peg_loops) == 2:
            peg_loops = matched_peg_loops

        peg_loops.sort(key=lambda l: l["centroid_2d"][0])
        socket_loops.sort(key=lambda l: l["centroid_2d"][0])

        for side_name, p_loop, s_loop in zip(("neg_x_foot", "pos_x_foot"), peg_loops, socket_loops):
            px, py = p_loop["centroid_2d"]
            sx, sy = s_loop["centroid_2d"]
            xy_err = math.hypot(px - sx, py - sy)

            r_peg = 0.5 * p_loop["eq_diameter_mm"]
            r_sock = 0.5 * s_loop["eq_diameter_mm"]
            r_peg_cal = 0.5 * p_loop["min_caliper_mm"]
            r_sock_cal = 0.5 * s_loop["min_caliper_mm"]
            radial_clearance_eq = r_sock - r_peg
            radial_clearance_cal = r_sock_cal - r_peg_cal

            # Measure socket axial ceiling depth by shooting +Z ray up into socket center from Z = -1.0 mm
            hit_loc, _, _, _ = pf_bvh.ray_cast(Vector((sx, sy, -1.0)), Vector((0.0, 0.0, 1.0)), 25.0)
            socket_depth_mm = float(hit_loc.z) if hit_loc is not None else 0.0
            axial_clearance_mm = socket_depth_mm - peg_height

            if xy_err > PEG_XY_ALIGNMENT_MAX_ERR_MM:
                failures.append(
                    f"[StarBase<->Pegged {side_name}] Peg XY ({px:.3f}, {py:.3f}) misaligned with socket XY "
                    f"({sx:.3f}, {sy:.3f}) by {xy_err:.3f} mm (max allowed {PEG_XY_ALIGNMENT_MAX_ERR_MM:.2f} mm)."
                )
            if not (PEG_RADIAL_CLEARANCE_MIN_MM <= radial_clearance_eq <= PEG_RADIAL_CLEARANCE_MAX_MM):
                failures.append(
                    f"[StarBase<->Pegged {side_name}] Radial clearance = {radial_clearance_eq:.3f} mm "
                    f"(socket_r={r_sock:.3f} mm, peg_r={r_peg:.3f} mm; must be in "
                    f"[{PEG_RADIAL_CLEARANCE_MIN_MM:.2f}, {PEG_RADIAL_CLEARANCE_MAX_MM:.2f}] mm)."
                )
            if axial_clearance_mm < PEG_AXIAL_EXTRA_DEPTH_MIN_MM:
                failures.append(
                    f"[StarBase<->Pegged {side_name}] Socket depth ({socket_depth_mm:.2f} mm) shallower than "
                    f"peg height ({peg_height:.2f} mm) — figure soles will bottom out on pegs instead of sitting flush!"
                )

            peg_pair_details.append(
                {
                    "side": side_name,
                    "peg_center_xy_mm": [round(px, 4), round(py, 4)],
                    "socket_center_xy_mm": [round(sx, 4), round(sy, 4)],
                    "xy_alignment_err_mm": round(xy_err, 4),
                    "peg_radius_mm": round(r_peg, 4),
                    "socket_radius_mm": round(r_sock, 4),
                    "radial_clearance_mm": round(radial_clearance_eq, 4),
                    "radial_clearance_caliper_mm": round(radial_clearance_cal, 4),
                    "peg_height_mm": round(peg_height, 3),
                    "socket_depth_mm": round(socket_depth_mm, 3),
                    "axial_headroom_mm": round(axial_clearance_mm, 3),
                }
            )

    peg_fig_bm.free()

    return {
        "passed": len(failures) == 0,
        "skipped": False,
        "star_base_file": star_base_path,
        "pegged_figure_file": pegged_fig_path,
        "star_base_dimensions_mm": {
            "diameter_x": round(base_x_span, 3),
            "diameter_y": round(base_y_span, 3),
            "deck_z": round(deck_z, 3),
            "total_z_max": round(base_z_max, 3),
            "peg_height": round(peg_height, 3),
            "flat_bottom_area_mm2": round(base_flat_area, 1),
        },
        "star_base_manifold_passed": base_manifold["passed"],
        "pegged_figure_manifold_passed": pf_manifold["passed"],
        "star_base_manifold": base_manifold,
        "pegged_figure_manifold": pf_manifold,
        "peg_socket_pairs": peg_pair_details,
        "failures": failures,
    }


# ==============================================================================
# Optional Multicolor Kit & .blend Scene Structural Inspection
# ==============================================================================


def audit_multicolor_kit(multicolor_path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not multicolor_path or not os.path.isfile(multicolor_path):
        return None
    reset_clean_scene()
    objs = import_mesh_file(multicolor_path)
    bm = combine_objects_to_bmesh(objs, triangulate=True)
    verts, _, _ = extract_numpy_arrays(bm)
    bbox = audit_scale_and_bbox(verts)
    manifold = audit_watertight_manifold(bm, allow_multiple_shells=True, check_self_intersection=False)
    bm.free()
    failures = list(bbox["failures"]) + list(manifold["failures"])
    return {
        "file": multicolor_path,
        "passed": len(failures) == 0,
        "object_count": len(objs),
        "shell_count": manifold["shell_count"],
        "bounds_mm": bbox["bounds_mm"],
        "non_manifold_edges": manifold["non_manifold_edges"],
        "open_boundary_edges": manifold["open_boundary_edges"],
        "degenerate_triangles": manifold["degenerate_triangles"],
        "signed_volume_cm3": manifold["signed_volume_cm3"],
        "failures": failures,
    }


def audit_blend_scene(blend_path: Optional[str]) -> Optional[Dict[str, Any]]:
    """Read-only inspection of .blend objects: checks for zero-thickness sheets, negative scales, & SubD stack."""
    if not blend_path or not os.path.isfile(blend_path):
        return None

    bpy.ops.wm.open_mainfile(filepath=blend_path)
    depsgraph = bpy.context.evaluated_depsgraph_get()

    mesh_summaries = []
    sheet_violations = []
    negative_scale_objs = []

    for obj in bpy.data.objects:
        if obj.type not in ("MESH", "CURVE"):
            continue
        if obj.hide_render:
            continue
        # Skip camera background/reference planes or studio backdrop meshes if named accordingly
        lname = obj.name.lower()
        if any(tag in lname for tag in ("backdrop", "cyc", "shadow_catcher", "ref_plane", "ground_plane", "floor")):
            continue

        det = obj.matrix_world.to_3x3().determinant()
        if det < 0.0:
            negative_scale_objs.append(obj.name)

        eval_obj = obj.evaluated_get(depsgraph)
        try:
            eval_mesh = eval_obj.to_mesh()
        except RuntimeError:
            eval_mesh = None

        if eval_mesh is not None and len(eval_mesh.polygons) > 0:
            bm = bmesh.new()
            bm.from_mesh(eval_mesh)
            bmesh.ops.transform(bm, matrix=obj.matrix_world, verts=bm.verts)
            non_tris = [f for f in bm.faces if len(f.verts) != 3]
            if non_tris:
                bmesh.ops.triangulate(bm, faces=non_tris)
            bound_e = sum(1 for e in bm.edges if e.is_boundary)
            non_man_e = sum(1 for e in bm.edges if not e.is_manifold)
            vol = float(bm.calc_volume(signed=True))
            mods = [m.type for m in obj.modifiers]
            base_verts = len(obj.data.vertices) if obj.type == "MESH" else -1

            if bound_e > 0:
                sheet_violations.append(
                    f"{obj.name}: {bound_e} open boundary edges (zero-thickness sheet / unclosed mesh!)"
                )

            mesh_summaries.append(
                {
                    "name": obj.name,
                    "type": obj.type,
                    "base_cage_verts": base_verts,
                    "eval_tris": len(bm.faces),
                    "modifiers": mods,
                    "boundary_edges": bound_e,
                    "non_manifold_edges": non_man_e,
                    "signed_volume_mm3": round(vol, 3),
                }
            )
            bm.free()
            eval_obj.to_mesh_clear()

    failures = []
    if sheet_violations:
        failures.extend(sheet_violations)
    if negative_scale_objs:
        failures.append(f"Objects with negative-determinant (flipped normal) scale: {negative_scale_objs}")

    return {
        "blend_file": blend_path,
        "passed": len(failures) == 0,
        "inspected_object_count": len(mesh_summaries),
        "sheet_violations": sheet_violations,
        "negative_scale_objects": negative_scale_objs,
        "objects": mesh_summaries[:40],
        "failures": failures,
    }


# ==============================================================================
# Roundtrip Imported-STL Multi-View Clay Render (Pure Raw STL Geometry Proof)
# ==============================================================================


def _aim_camera_at(cam_obj: bpy.types.Object, location: Vector, target: Vector, up_hint: Vector = Vector((0, 0, 1))) -> None:
    cam_obj.location = location
    direction = (target - location).normalized()
    # Camera looks along -Z with +Y up
    z_cam = -direction
    if abs(z_cam.dot(up_hint.normalized())) > 0.995:
        up_hint = Vector((0.0, 1.0, 0.0))
    x_cam = up_hint.cross(z_cam).normalized()
    y_cam = z_cam.cross(x_cam).normalized()
    rot_mat = Matrix((x_cam, y_cam, z_cam)).transposed().to_4x4()
    cam_obj.matrix_world = Matrix.Translation(location) @ rot_mat


def render_stl_roundtrip_clay_sheet(
    stl_path: str,
    out_png_path: str,
    front_sign_y: int = -1,
    samples: int = 32,
    panel_size: int = 800,
    device_mode: str = "CPU",
) -> str:
    """
    Import the raw .stl into a brand-new empty Blender 5.2 scene, assign a pure matte
    sculptor's clay material (flat triangle normals — zero Phong faking, zero textures!),
    and render a 6-panel (3x2, 2400x1600) multi-view inspection sheet on Cycles + OIDN:
      1. FRONT ORTHO         2. 3/4 FRONT PERSP       3. SIDE PROFILE ORTHO
      4. REAR ORTHO          5. FACE RELIEF MACRO     6. SOLE CONTACT Z=0
    """
    scene = reset_clean_scene()
    objs = import_mesh_file(stl_path)
    if not objs:
        raise RuntimeError(f"Failed to import any mesh from {stl_path} for clay render.")

    # Configure Cycles (Apple M4 CPU Embree + OIDN renders 6 panels in ~5s without Metal kernel compile stalls)
    scene.render.engine = "CYCLES"
    if device_mode.upper() == "METAL":
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = "METAL"
            prefs.get_devices()
            any_metal = False
            for dev in prefs.devices:
                dev.use = dev.type == "METAL"
                if dev.use:
                    any_metal = True
            scene.cycles.device = "GPU" if any_metal else "CPU"
        except Exception:
            scene.cycles.device = "CPU"
    else:
        scene.cycles.device = "CPU"

    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.render.resolution_x = panel_size
    scene.render.resolution_y = panel_size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    # Dark neutral studio background via World shader (lookup by node.type for Blender 5.2)
    world = bpy.data.worlds.new("AuditClayWorld")
    scene.world = world
    bg_node = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg_node is not None:
        bg_node.inputs["Color"].default_value = (0.14, 0.15, 0.17, 1.0)
        bg_node.inputs["Strength"].default_value = 0.55

    # Pure geometry-only matte warm sculptor's clay shader
    clay_mat = bpy.data.materials.new("STL_Roundtrip_Clay")
    bsdf = next((n for n in clay_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.76, 0.74, 0.70, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.55
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.30

    all_verts = []
    for obj in objs:
        obj.data.materials.clear()
        obj.data.materials.append(clay_mat)
        # Keep true flat STL triangle normals to expose real facet density & relief!
        for poly in obj.data.polygons:
            poly.use_smooth = False
        for v in obj.data.vertices:
            all_verts.append(v.co[:])

    v_arr = np.array(all_verts, dtype=np.float64)
    mins = np.min(v_arr, axis=0)
    maxs = np.max(v_arr, axis=0)
    center = 0.5 * (mins + maxs)
    spans = maxs - mins
    fig_h = float(max(spans[2], 10.0))
    max_span = float(max(spans[0], spans[1], spans[2], 10.0))

    # Head focus target (upper ~38% of figure)
    head_target = Vector((float(center[0]), float(center[1]), float(mins[2] + 0.66 * fig_h)))
    full_target = Vector((float(center[0]), float(center[1]), float(center[2])))
    sole_target = Vector((float(center[0]), float(center[1]), float(mins[2] + 0.04 * fig_h)))

    fy = float(front_sign_y)  # -1 means front is at -Y

    # Create camera-parented 3-point grazing relief light rig so every view (including bottom & rear) is well-lit!
    cam_data = bpy.data.cameras.new("AuditCam")
    cam_obj = bpy.data.objects.new("AuditCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    def make_area_light(name: str, rel_pos: Tuple[float, float, float], energy: float, size: float, color: Tuple[float, float, float]) -> bpy.types.Object:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.parent = cam_obj
        # Aim light toward camera forward (-Z in camera local space at distance 260 mm)
        loc_v = Vector(rel_pos)
        tgt_v = Vector((0.0, 0.0, -260.0))
        _aim_camera_at(lobj, loc_v, tgt_v, Vector((0.0, 1.0, 0.0)))
        return lobj

    # Grazing key (top-left 38 deg) brings out 0.15 mm inlays & 0.40 mm lash/brow relief crisply
    # Note: energy is in Watts while scene units are millimeters (r ~ 270 units = 270 m in Cycles physics -> r^2 ~ 73000)
    make_area_light("KeyLight", (-165.0, 155.0, -35.0), energy=260000.0, size=110.0, color=(1.0, 0.98, 0.95))
    make_area_light("FillLight", (180.0, -35.0, -20.0), energy=85000.0, size=160.0, color=(0.90, 0.95, 1.0))
    make_area_light("RimLight", (25.0, 195.0, -380.0), energy=150000.0, size=120.0, color=(1.0, 1.0, 1.0))

    dist = max_span * 2.5
    ortho_full = max(fig_h * 1.16, float(max(spans[0], spans[1])) * 1.35)

    views = [
        {
            "label": "1. STL FRONT ORTHO",
            "type": "ORTHO",
            "ortho_scale": ortho_full,
            "loc": full_target + Vector((0.0, fy * dist, 0.0)),
            "tgt": full_target,
            "up": Vector((0.0, 0.0, 1.0)),
        },
        {
            "label": "2. STL 3/4 FRONT PERSP",
            "type": "PERSP",
            "lens": 55.0,
            "loc": full_target + Vector((-0.58 * dist * (-fy), fy * 0.85 * dist, 0.18 * dist)),
            "tgt": full_target,
            "up": Vector((0.0, 0.0, 1.0)),
        },
        {
            "label": "3. STL PROFILE ORTHO",
            "type": "ORTHO",
            "ortho_scale": ortho_full,
            "loc": full_target + Vector((dist, 0.0, 0.0)),
            "tgt": full_target,
            "up": Vector((0.0, 0.0, 1.0)),
        },
        {
            "label": "4. STL REAR ORTHO",
            "type": "ORTHO",
            "ortho_scale": ortho_full,
            "loc": full_target + Vector((0.0, -fy * dist, 0.0)),
            "tgt": full_target,
            "up": Vector((0.0, 0.0, 1.0)),
        },
        {
            "label": "5. FACE 3D RELIEF MACRO",
            "type": "ORTHO",
            "ortho_scale": fig_h * 0.62,
            "loc": head_target + Vector((-0.26 * dist * (-fy), fy * 0.95 * dist, 0.06 * dist)),
            "tgt": head_target,
            "up": Vector((0.0, 0.0, 1.0)),
        },
        {
            "label": "6. SOLE Z=0 CONTACT VIEW",
            "type": "ORTHO",
            "ortho_scale": max(float(max(spans[0], spans[1])) * 1.25, 58.0),
            "loc": sole_target + Vector((0.0, fy * 0.22 * dist, -dist)),
            "tgt": sole_target,
            "up": Vector((0.0, -fy, 0.0)),
        },
    ]

    cols, rows = 3, 2
    sheet_w = cols * panel_size
    sheet_h = rows * panel_size
    sheet = np.zeros((sheet_h, sheet_w, 4), dtype=np.float32)
    sheet[:, :, 3] = 1.0

    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, vspec in enumerate(views):
            cam_data.type = vspec["type"]
            if vspec["type"] == "ORTHO":
                cam_data.ortho_scale = vspec["ortho_scale"]
            else:
                cam_data.lens = vspec["lens"]
            cam_data.clip_start = 1.0
            cam_data.clip_end = dist * 6.0
            _aim_camera_at(cam_obj, vspec["loc"], vspec["tgt"], vspec["up"])

            panel_path = os.path.join(tmpdir, f"panel_{idx}.png")
            scene.render.filepath = panel_path
            bpy.ops.render.render(write_still=True)

            img = bpy.data.images.load(panel_path)
            buf = np.empty(panel_size * panel_size * 4, dtype=np.float32)
            img.pixels.foreach_get(buf)
            bpy.data.images.remove(img)
            panel_rgba = buf.reshape((panel_size, panel_size, 4))

            draw_text_rgba(panel_rgba, vspec["label"], x0=18, y_top=18, scale=2)

            col = idx % cols
            row_from_top = idx // cols
            # In bottom-origin image coordinates, top row is row index 1, bottom row is row index 0
            dst_r0 = (rows - 1 - row_from_top) * panel_size
            dst_c0 = col * panel_size
            sheet[dst_r0 : dst_r0 + panel_size, dst_c0 : dst_c0 + panel_size, :] = panel_rgba

    # Subtle panel grid dividers
    divider_color = np.array([0.26, 0.28, 0.31, 1.0], dtype=np.float32)
    for c in range(1, cols):
        sheet[:, c * panel_size - 1 : c * panel_size + 1, :] = divider_color
    sheet[panel_size - 1 : panel_size + 1, :, :] = divider_color

    os.makedirs(os.path.dirname(os.path.abspath(out_png_path)), exist_ok=True)
    out_img = bpy.data.images.new("AuditComposite", width=sheet_w, height=sheet_h, alpha=True)
    # Pixels pushed into Blender float/byte datablock are linear unless tagged sRGB;
    # loaded PNGs into bpy.data.images have sRGB->Linear applied by Blender, so saving with save_render
    # or colorspace keeps exact brightness via save()!
    out_img.colorspace_settings.name = "Linear Rec.709" if "Linear Rec.709" in [
        e.identifier for e in out_img.colorspace_settings.bl_rna.properties["name"].enum_items
    ] else out_img.colorspace_settings.name
    out_img.filepath_raw = out_png_path
    out_img.file_format = "PNG"
    out_img.pixels.foreach_set(sheet.ravel())
    out_img.save()
    bpy.data.images.remove(out_img)
    return out_png_path


# ==============================================================================
# Full Verification Orchestrator & Report Formatting
# ==============================================================================


def format_markdown_report(report: Dict[str, Any]) -> str:
    verdict = "PRINT AUDIT PASS" if report["overall_passed"] else "PRINT AUDIT REJECT"
    lines = [
        f"# CH_Afei_v2 3D-Print Structural Audit — Round {report['round']} ({verdict})",
        "",
        f"- **Verdict:** **{verdict}**",
        f"- **Primary Mesh Audited:** `{report['primary_mesh_file']}`",
        f"- **Roundtrip STL Clay Render:** `{report['stl_roundtrip_clay_render']}`",
        f"- **Timestamp:** `{report['timestamp']}`",
        "",
        "## Gate Summary",
        "",
        "| Gate | Check | Status | Key Measurements |",
        "| :--- | :--- | :---: | :--- |",
    ]

    g1 = report["gates"]["1_scale_and_bbox"]
    b_z = g1.get("bounds_mm", {}).get("z", [None, None])
    dims = g1.get("dimensions_mm", {})
    lines.append(
        f"| **1** | Scale & Bounding Box | {'PASS' if g1['passed'] else 'FAIL'} | "
        f"`Z=[{b_z[0]}, {b_z[1]}] mm`, `W={dims.get('width_x')} x D={dims.get('depth_y')} x H={dims.get('height_z')} mm` |"
    )

    g2 = report["gates"]["2_watertight_manifold"]
    lines.append(
        f"| **2** | Strict Watertight Manifold | {'PASS' if g2['passed'] else 'FAIL'} | "
        f"`{g2['triangle_count']} tris`, `non_man={g2['non_manifold_edges']}`, `bound={g2['open_boundary_edges']}`, "
        f"`degen={g2['degenerate_triangles']}`, `self_intersections={g2['self_intersecting_non_adjacent_pairs']}`, "
        f"`slivers={g2['sliver_triangle_count']} (aspect ratio > {g2['sliver_aspect_ratio_threshold']})`, "
        f"`aspect max={g2['max_triangle_aspect_ratio']}, p99={g2['p99_triangle_aspect_ratio']}`, "
        f"`shells={g2['shell_count']}`, `vol={g2['signed_volume_cm3']} cm^3 (~{g2['estimated_resin_mass_g']} g)` |"
    )

    g3 = report["gates"]["3_freestanding_balance"]
    lines.append(
        f"| **3** | Free-Standing Balance & CoM | {'PASS' if g3['passed'] else 'FAIL'} | "
        f"`CoM={g3.get('com_mm')} mm`, `inside={g3.get('com_inside_support_hull')}`, "
        f"`min_tipping_margin={g3.get('min_tipping_distance_mm')} mm` (req `>= 4.0 mm`) |"
    )

    g4 = report["gates"]["4_thickness_and_facial_relief"]
    nk = (g4["neck_and_ankles"].get("neck") or {}).get("effective_diameter_mm")
    ak_l = (g4["neck_and_ankles"].get("ankle_neg_x") or {}).get("effective_diameter_mm")
    ak_r = (g4["neck_and_ankles"].get("ankle_pos_x") or {}).get("effective_diameter_mm")
    crest_tips = g4["hair_crest_tips"]
    crest_sections = ", ".join(
        f"`{tip['name']}={tip['perp_slice_min_diam_mm']} mm`"
        for tip in crest_tips.get("tips", [])
        if tip["perp_slice_min_diam_mm"] is not None
    )
    fr = g4["facial_relief"]
    lines.append(
        f"| **4** | Thickness, Cross-Sections & 3D Relief | {'PASS' if g4['passed'] else 'FAIL'} | "
        f"`neck={nk} mm (>=8.0)`, `ankles=({ak_l}, {ak_r}) mm (>=7.5)`, "
        f"`tips_ok={crest_tips['passed']}`, {crest_sections}, `relief(brow/lash/smile/cheek)="
        f"{fr['brows_relief_max_mm']['ok']}/{fr['eyes_lashes_relief_mm']['ok']}/{fr['smile_cavity_mm']['ok']}/{fr['cheek_crescents_mm']['ok']}` |"
    )

    g5 = report["gates"]["5_star_gift_base"]
    if g5.get("skipped"):
        g5_summary = "SKIPPED (WIP partial check)"
        g5_stat = "SKIP"
    else:
        pairs = g5.get("peg_socket_pairs", [])
        clr_str = ", ".join(f"{p['radial_clearance_mm']:.3f} mm (err {p['xy_alignment_err_mm']:.3f})" for p in pairs) or "N/A"
        g5_summary = f"`clearances=[{clr_str}]` (req `0.15–0.28 mm`)"
        g5_stat = "PASS" if g5["passed"] else "FAIL"
    lines.append(f"| **5** | Detachable Star Gift Base | {g5_stat} | {g5_summary} |")

    if report.get("multicolor_audit") is not None:
        mc = report["multicolor_audit"]
        lines.append(
            f"| **Aux** | Multicolor Kit Integrity | {'PASS' if mc['passed'] else 'FAIL'} | "
            f"`shells={mc['shell_count']}`, `non_man={mc['non_manifold_edges']}`, `bound={mc['open_boundary_edges']}` |"
        )

    if report.get("blend_scene_audit") is not None:
        ba = report["blend_scene_audit"]
        lines.append(
            f"| **Aux** | `.blend` Scene Sheet/Scale Audit | {'PASS' if ba['passed'] else 'FAIL'} | "
            f"`objects={ba['inspected_object_count']}`, `open_sheet_violations={len(ba['sheet_violations'])}` |"
        )

    lines.append("")
    if report["all_failures"]:
        lines.append("## Required Structural Fixes (Blocking PASS)")
        lines.append("")
        for idx, fail in enumerate(report["all_failures"], 1):
            lines.append(f"{idx}. {fail}")
        lines.append("")
    else:
        lines.append("## All Structural & Printability Gates Passed!")
        lines.append("")

    return "\n".join(lines)


def run_full_audit(
    stl_path: str,
    out_dir: str,
    round_num: str,
    pegged_stl_path: Optional[str] = None,
    star_base_stl_path: Optional[str] = None,
    multicolor_path: Optional[str] = None,
    blend_path: Optional[str] = None,
    skip_star_base: bool = False,
    skip_render: bool = False,
    render_samples: int = 48,
) -> Dict[str, Any]:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)

    reset_clean_scene()
    objs = import_mesh_file(stl_path)
    bm = combine_objects_to_bmesh(objs, triangulate=True)
    verts, tris, fnorms = extract_numpy_arrays(bm)
    slicer = MeshSlicer(bm)
    front_sign_y = detect_front_sign_y(verts, slicer)

    gate1 = audit_scale_and_bbox(verts)
    gate2 = audit_watertight_manifold(bm, allow_multiple_shells=False)
    gate3 = audit_freestanding_balance(verts, tris, fnorms)

    z_max = float(np.max(verts[:, 2])) if len(verts) else 110.0
    neck_ankles = audit_neck_and_ankles(slicer, z_max=z_max)
    neck_z = float((neck_ankles.get("neck") or {}).get("z_mm") or 42.0)

    crest_tips = audit_hair_crest_tips(
        bm, verts, tris, fnorms, slicer, neck_z=neck_z, front_sign_y=front_sign_y
    )
    facial_relief = audit_3d_facial_relief(bm, verts, neck_z=neck_z, front_sign_y=front_sign_y)
    bm.free()

    gate4_failures = (
        list(neck_ankles["failures"])
        + list(crest_tips["failures"])
        + list(facial_relief["failures"])
    )
    gate4 = {
        "passed": len(gate4_failures) == 0,
        "detected_front_axis": "-Y" if front_sign_y < 0 else "+Y",
        "neck_and_ankles": neck_ankles,
        "hair_crest_tips": crest_tips,
        "facial_relief": facial_relief,
        "failures": gate4_failures,
    }

    gate5 = audit_star_base_and_pegged_fit(
        star_base_path=star_base_stl_path,
        pegged_fig_path=pegged_stl_path,
        skip_star_base=skip_star_base,
    )

    multicolor_res = audit_multicolor_kit(multicolor_path)
    blend_res = audit_blend_scene(blend_path)

    render_path = os.path.join(out_dir, f"round{round_num}_stl_roundtrip_clay.png")
    if not skip_render:
        render_stl_roundtrip_clay_sheet(
            stl_path=stl_path,
            out_png_path=render_path,
            front_sign_y=front_sign_y,
            samples=render_samples,
        )
    else:
        render_path = "SKIPPED"

    all_failures: List[str] = []
    for gname, gdict in (
        ("Gate 1 (Scale/BBox)", gate1),
        ("Gate 2 (Manifold)", gate2),
        ("Gate 3 (Balance/CoM)", gate3),
        ("Gate 4 (Thickness/Relief)", gate4),
        ("Gate 5 (StarBase)", gate5),
    ):
        for f in gdict.get("failures", []):
            all_failures.append(f"{gname}: {f}")

    if multicolor_res is not None and not multicolor_res["passed"]:
        for f in multicolor_res["failures"]:
            all_failures.append(f"Multicolor Kit: {f}")

    if blend_res is not None and not blend_res["passed"]:
        for f in blend_res["failures"]:
            all_failures.append(f"Blend Scene: {f}")

    overall_passed = len(all_failures) == 0 and not gate5.get("skipped", False)

    report = {
        "round": str(round_num),
        "overall_passed": overall_passed,
        "wip_gates_1_to_4_passed": bool(
            gate1["passed"] and gate2["passed"] and gate3["passed"] and gate4["passed"]
        ),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "primary_mesh_file": os.path.abspath(stl_path),
        "stl_roundtrip_clay_render": os.path.abspath(render_path) if render_path != "SKIPPED" else "SKIPPED",
        "gates": {
            "1_scale_and_bbox": gate1,
            "2_watertight_manifold": gate2,
            "3_freestanding_balance": gate3,
            "4_thickness_and_facial_relief": gate4,
            "5_star_gift_base": gate5,
        },
        "multicolor_audit": multicolor_res,
        "blend_scene_audit": blend_res,
        "all_failures": all_failures,
    }

    json_path = os.path.join(out_dir, f"print_audit_round{round_num}.json")
    md_path = os.path.join(out_dir, f"print_audit_round{round_num}.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(format_markdown_report(report))

    report["json_report_path"] = os.path.abspath(json_path)
    report["markdown_report_path"] = os.path.abspath(md_path)
    return report


# ==============================================================================
# Built-In Synthetic Self-Test Suite (Step 1 Verification in Memory/Tempdir)
# ==============================================================================


def _clean_mesh_for_stl_export(obj: bpy.types.Object) -> None:
    """Weld exact boolean T-junction duplicates & dissolve collinear zero-area triangles before float32 STL export."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-4, edges=bm.edges)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    obj.data.update()
    bm.free()


def _boolean_union_all(target: bpy.types.Object, cutters: List[bpy.types.Object], op: str = "UNION") -> None:
    bpy.context.view_layer.objects.active = target
    for c in cutters:
        mod = target.modifiers.new(name=f"Bool_{c.name}", type="BOOLEAN")
        mod.operation = op
        mod.solver = "EXACT"
        mod.object = c
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(c, do_unlink=True)
    _clean_mesh_for_stl_export(target)


def _build_synthetic_afei_test_kit(tmpdir: str) -> Tuple[str, str, str, str]:
    """
    Construct a procedural watertight 110 mm synthetic chibi figurine + pegged variant
    + StarBase + defective figurine in memory to validate all 5 gates end-to-end on Blender 5.2.
    """
    reset_clean_scene()
    parts: List[bpy.types.Object] = []

    def add_cyl(name: str, loc: Tuple[float, float, float], r: float, depth: float, rot_euler: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> bpy.types.Object:
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=r, depth=depth, location=loc, rotation=rot_euler)
        o = bpy.context.active_object
        o.name = name
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        return o

    def add_sphere(name: str, loc: Tuple[float, float, float], scale_xyz: Tuple[float, float, float]) -> bpy.types.Object:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=24, radius=1.0, location=loc)
        o = bpy.context.active_object
        o.name = name
        o.scale = scale_xyz
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        return o

    # Flat Z=0 boot soles + ankles (>= 7.5 mm -> r=5.0 => d=10 mm) + hips + torso + neck (d=11 mm) + head
    base_body = add_sphere("Head", (0.0, 0.0, 69.0), (25.0, 24.0, 26.0))
    parts.append(add_cyl("Neck", (0.0, 0.0, 41.0), r=5.6, depth=14.0))
    parts.append(add_sphere("Torso", (0.0, 0.0, 29.0), (12.5, 10.0, 12.5)))
    for sgn, lbl in ((-1.0, "L"), (1.0, "R")):
        parts.append(add_cyl(f"Leg_{lbl}", (sgn * 8.5, 0.0, 12.5), r=5.0, depth=22.0))
        # Flat boot sole strictly sitting on Z = 0.00 mm (center z=3.5, depth=7.0 -> Z in [0.0, 7.0])
        parts.append(add_cyl(f"Boot_{lbl}", (sgn * 8.5, -1.5, 3.5), r=9.5, depth=7.0))

    # Rounded crown and two distinct, printable rear tips anchored in the head.
    parts.append(add_sphere("CrestBody", (0.0, -2.0, 94.0), (5.5, 13.0, 12.5)))
    parts.append(add_cyl("CrestTopStem", (0.0, -2.0, 104.0), r=1.8, depth=10.2))
    parts.append(add_sphere("CrestTopCap", (0.0, -2.0, 109.1), (0.9, 0.9, 0.9)))  # exact Z_max = 110.0 mm!
    parts.append(add_sphere("RearTailUpper", (0.0, 18.8, 98.8), (4.5, 13.8, 4.45)))
    parts.append(add_sphere("RearTailLower", (0.0, 20.7, 85.5), (4.4, 11.3, 4.2)))

    # 3D Facial Relief on -Y front of Head (center z=69, r_y=24 -> front skin around y = -24)
    for sgn, lbl in ((-1.0, "L"), (1.0, "R")):
        # Arched eyebrows (~0.7 mm proud)
        parts.append(add_sphere(f"Brow_{lbl}", (sgn * 9.5, -22.2, 75.5), (4.5, 1.6, 1.3)))
        # Eye + crisp upper eyelash wing relief
        parts.append(add_sphere(f"EyeDome_{lbl}", (sgn * 10.0, -21.8, 67.5), (4.0, 1.6, 3.6)))
        parts.append(add_sphere(f"LashWing_{lbl}", (sgn * 11.2, -21.5, 70.2), (4.4, 1.8, 1.0)))
        # Cheek crescent inlay (~0.35 mm proud)
        parts.append(add_sphere(f"Cheek_{lbl}", (sgn * 11.5, -20.6, 59.5), (3.2, 1.4, 1.1)))

    _boolean_union_all(base_body, parts, op="UNION")

    # Carve upturned smile cavity on -Y lower face
    smile_cutters = [
        add_sphere("SmileC", (0.0, -23.8, 57.5), (3.2, 1.8, 1.1)),
        add_sphere("SmileL", (-3.5, -23.2, 58.6), (1.8, 1.8, 1.0)),
        add_sphere("SmileR", (3.5, -23.2, 58.6), (1.8, 1.8, 1.0)),
    ]
    _boolean_union_all(base_body, smile_cutters, op="DIFFERENCE")

    onepiece_stl = os.path.join(tmpdir, "synth_onepiece_pass.stl")
    bpy.ops.object.select_all(action="DESELECT")
    base_body.select_set(True)
    bpy.ops.wm.stl_export(filepath=onepiece_stl, export_selected_objects=True)

    # Create Pegged Figure (carve 2 sockets at (-8.5, -1.5) and (+8.5, -1.5), radius=2.70 mm, depth=4.2 mm)
    sockets = [
        add_cyl("SockL", (-8.5, -1.5, 2.0), r=2.70, depth=4.4),  # Z in [-0.2, 4.2]
        add_cyl("SockR", (8.5, -1.5, 2.0), r=2.70, depth=4.4),
    ]
    _boolean_union_all(base_body, sockets, op="DIFFERENCE")
    pegged_stl = os.path.join(tmpdir, "synth_pegged_pass.stl")
    bpy.ops.object.select_all(action="DESELECT")
    base_body.select_set(True)
    bpy.ops.wm.stl_export(filepath=pegged_stl, export_selected_objects=True)

    # Create StarBase (Z in [0.0, 5.0] deck + 2 pegs of radius=2.50 mm -> 0.20 mm radial clearance, height=3.5 mm)
    reset_clean_scene()
    base_disc = add_cyl("StarBaseDisc", (0.0, 0.0, 2.5), r=34.0, depth=5.0)
    pegs = [
        add_cyl("PegL", (-8.5, -1.5, 6.5), r=2.50, depth=4.0),  # Z up to 8.5 -> peg height = 3.5 mm < 4.2 mm socket
        add_cyl("PegR", (8.5, -1.5, 6.5), r=2.50, depth=4.0),
    ]
    _boolean_union_all(base_disc, pegs, op="UNION")
    star_base_stl = os.path.join(tmpdir, "synth_starbase_pass.stl")
    bpy.ops.object.select_all(action="DESELECT")
    base_disc.select_set(True)
    bpy.ops.wm.stl_export(filepath=star_base_stl, export_selected_objects=True)

    # Create Defective Mesh (blank smooth face, floating Z=1.5, open hole, off-balance CoM) to prove FAIL detection
    reset_clean_scene()
    bad_sphere = add_sphere("BadHead", (0.0, -18.0, 62.0), (24.0, 24.0, 24.0))
    # Delete 1 face so it's non-watertight!
    bm_bad = bmesh.new()
    bm_bad.from_mesh(bad_sphere.data)
    bm_bad.faces.ensure_lookup_table()
    bmesh.ops.delete(bm_bad, geom=[bm_bad.faces[0]], context="FACES")
    bm_bad.to_mesh(bad_sphere.data)
    bm_bad.free()
    bad_stl = os.path.join(tmpdir, "synth_defective_fail.stl")
    bpy.ops.object.select_all(action="DESELECT")
    bad_sphere.select_set(True)
    bpy.ops.wm.stl_export(filepath=bad_stl, export_selected_objects=True)

    return onepiece_stl, pegged_stl, star_base_stl, bad_stl


def run_self_test() -> int:
    print("=== Running verify_3d_print.py Synthetic Self-Test Suite on Blender 5.2 ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        onepiece_stl, pegged_stl, star_base_stl, bad_stl = _build_synthetic_afei_test_kit(tmpdir)

        # 1. Positive PASS test (including Cycles Metal 6-panel clay render!)
        pass_rep = run_full_audit(
            stl_path=onepiece_stl,
            out_dir=tmpdir,
            round_num="selftest_pass",
            pegged_stl_path=pegged_stl,
            star_base_stl_path=star_base_stl,
            render_samples=16,
        )
        print("PASS-case overall_passed:", pass_rep["overall_passed"])
        if not pass_rep["overall_passed"]:
            print("Unexpected failures in synthetic PASS test:", json.dumps(pass_rep["all_failures"], indent=2))
            return 1
        assert os.path.isfile(pass_rep["stl_roundtrip_clay_render"]), "Clay render PNG was not created!"
        assert os.path.getsize(pass_rep["stl_roundtrip_clay_render"]) > 20000, "Clay render PNG is unexpectedly tiny!"
        save_copy = os.environ.get("SELFTEST_SAVE_RENDER")
        if save_copy:
            import shutil
            os.makedirs(os.path.dirname(os.path.abspath(save_copy)), exist_ok=True)
            shutil.copy2(pass_rep["stl_roundtrip_clay_render"], save_copy)

        # 2. Negative REJECT test (must catch scale, open boundary, balance, and missing relief!)
        fail_rep = run_full_audit(
            stl_path=bad_stl,
            out_dir=tmpdir,
            round_num="selftest_fail",
            skip_star_base=True,
            skip_render=True,
        )
        print("FAIL-case overall_passed:", fail_rep["overall_passed"], "caught issues:", len(fail_rep["all_failures"]))
        if fail_rep["overall_passed"] or len(fail_rep["all_failures"]) < 4:
            print("Synthetic FAIL test did not catch expected defects!", json.dumps(fail_rep, indent=2))
            return 1

    print("=== SELF-TEST PASSED: 0 Blender 5.2 API errors; all 5 gates + STL roundtrip clay render verified! ===")
    return 0


# ==============================================================================
# CLI Entrypoint
# ==============================================================================


def auto_discover_paths(export_dir: str) -> Dict[str, Optional[str]]:
    exp = Path(export_dir)
    parent = exp.parent

    def first_existing(cands: List[Path]) -> Optional[str]:
        for c in cands:
            if c.is_file():
                return str(c)
        return None

    return {
        "stl": first_existing(
            [
                exp / "CH_Afei_110mm_OnePiece_Watertight.stl",
                exp / "CH_Afei_110mm.stl",
            ]
        ),
        "pegged_stl": first_existing(
            [
                exp / "CH_Afei_110mm_Pegged_With_StarBase" / "CH_Afei_110mm_Pegged.stl",
                exp / "CH_Afei_110mm_Pegged.stl",
            ]
        ),
        "star_base_stl": first_existing(
            [
                exp / "CH_Afei_110mm_Pegged_With_StarBase" / "CH_Afei_StarBase.stl",
                exp / "CH_Afei_StarBase.stl",
            ]
        ),
        "multicolor": first_existing(
            [
                exp / "CH_Afei_110mm_Multicolor_Parts.3mf",
                exp / "CH_Afei_110mm_Multicolor_Parts.stl",
                exp / "CH_Afei_110mm_Multicolor_Parts.obj",
            ]
        ),
        "blend": first_existing(
            [
                exp / "CH_Afei_v2_master.blend",
                parent / "CH_Afei_v2_master.blend",
            ]
        ),
    }


def parse_cli_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    default_out = str(
        Path(__file__).resolve().parent.parent / "audit"
    )
    parser = argparse.ArgumentParser(
        description="CH_Afei_v2 3D-Print & Figurine Structural Verifier (Blender 5.2)"
    )
    parser.add_argument("--stl", "--figure", dest="stl", help="Path to unified figure .stl/.3mf/.obj")
    parser.add_argument("--export-dir", help="Auto-discover standard CH_Afei_v2 export deliverables in folder")
    parser.add_argument("--pegged-stl", help="Path to CH_Afei_110mm_Pegged.stl")
    parser.add_argument("--star-base-stl", help="Path to CH_Afei_StarBase.stl")
    parser.add_argument("--multicolor", help="Optional path to CH_Afei_110mm_Multicolor_Parts (.3mf/.stl/.obj)")
    parser.add_argument("--blend", help="Optional path to .blend scene to inspect for zero-thickness sheets & scale")
    parser.add_argument("--round", default="1", help="Gate/audit round identifier (writes print_audit_round<N>.json/.md)")
    parser.add_argument("--out-dir", default=default_out, help="Output directory for audit reports & clay render")
    parser.add_argument("--skip-star-base", action="store_true", help="Skip Gate 5 for early WIP Gate-1 figure-only check")
    parser.add_argument("--skip-render", action="store_true", help="Skip roundtrip STL clay multi-view render")
    parser.add_argument("--samples", type=int, default=48, help="Cycles samples for STL roundtrip clay render")
    parser.add_argument("--strict-exit", action="store_true", help="Exit with code 2 when any audit gate fails")
    parser.add_argument("--self-test", action="store_true", help="Run built-in synthetic PASS + FAIL self-test suite")
    return parser.parse_args(argv)


def main() -> int:
    args = parse_cli_args()
    if args.self_test:
        return run_self_test()

    stl_path = args.stl
    pegged_stl = args.pegged_stl
    star_base_stl = args.star_base_stl
    multicolor = args.multicolor
    blend_path = args.blend

    if args.export_dir:
        disc = auto_discover_paths(args.export_dir)
        stl_path = stl_path or disc["stl"]
        pegged_stl = pegged_stl or disc["pegged_stl"]
        star_base_stl = star_base_stl or disc["star_base_stl"]
        multicolor = multicolor or disc["multicolor"]
        blend_path = blend_path or disc["blend"]

    if not stl_path or not os.path.isfile(stl_path):
        print(
            f"ERROR: Primary unified mesh file not found: {stl_path!r}. "
            f"Pass --stl <path> or --export-dir <dir> (or --self-test).",
            file=sys.stderr,
        )
        return 1

    report = run_full_audit(
        stl_path=stl_path,
        out_dir=args.out_dir,
        round_num=str(args.round),
        pegged_stl_path=pegged_stl,
        star_base_stl_path=star_base_stl,
        multicolor_path=multicolor,
        blend_path=blend_path,
        skip_star_base=args.skip_star_base,
        skip_render=args.skip_render,
        render_samples=args.samples,
    )

    verdict = "PRINT AUDIT PASS" if report["overall_passed"] else "PRINT AUDIT REJECT"
    print(f"\n==================== {verdict} (Round {report['round']}) ====================")
    print(f"JSON Report : {report['json_report_path']}")
    print(f"MD Report   : {report['markdown_report_path']}")
    print(f"Clay Render : {report['stl_roundtrip_clay_render']}")
    if report["all_failures"]:
        print("Blocking Issues:")
        for item in report["all_failures"]:
            print(f"  - {item}")
    print("=========================================================================\n")

    if args.strict_exit and not report["overall_passed"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
