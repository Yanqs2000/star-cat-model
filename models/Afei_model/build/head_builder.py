"""Parametric SubD skull, carved orbits, curved eyes, flame crest and ears."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Vector
from mathutils.bvhtree import BVHTree

from common_utils import (
    add_subsurf,
    assign_smooth_shading,
    link_exclusively,
    mirror_copy_object,
)


def _smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def _round_cube_unit(x: float, y: float, z: float) -> Vector:
    x2, y2, z2 = x * x, y * y, z * z
    sx = x * math.sqrt(max(0.0, 1.0 - 0.5 * y2 - 0.5 * z2 + (y2 * z2) / 3.0))
    sy = y * math.sqrt(max(0.0, 1.0 - 0.5 * z2 - 0.5 * x2 + (z2 * x2) / 3.0))
    sz = z * math.sqrt(max(0.0, 1.0 - 0.5 * x2 - 0.5 * y2 + (x2 * y2) / 3.0))
    v = Vector((sx, sy, sz))
    return v.normalized() if v.length > 1e-8 else Vector((0.0, 0.0, 1.0))


def _cranium_target(u: Vector) -> Vector:
    """Shape the oblate forehead, full temples, and softly convex lower face."""
    ux, uy, uz = u.x, u.y, u.z
    shrink_comp = 1.032

    if uz >= 0.0:
        z = 68.65 + (uz ** 0.84) * 22.79 * shrink_comp
    else:
        z = 68.65 - ((-uz) ** 0.71) * 24.65 * shrink_comp

    if uz > 0.0:
        temple_arc = 0.066 * math.sin(math.pi * uz)
        crown_taper = 0.017 * (uz ** 1.92)
        temple_factor = 1.0 + temple_arc - crown_taper
    else:
        cheek_bell = math.exp(-(((uz + 0.48) / 0.45) ** 2))
        jaw_round = 0.022 * ((-uz) ** 2.05)
        temple_factor = 1.0 + 0.029 * cheek_bell - jaw_round

    rx = 26.89 * temple_factor * shrink_comp
    x = ux * rx

    meridian = math.hypot(ux, uy)
    lower_tuck = 2.36 * math.exp(-(((uz + 0.91) / 0.29) ** 2))
    y = uy * (23.85 * shrink_comp - lower_tuck)
    if uy < 0.0:
        forward = -uy / meridian
        lateral_sq = (ux / meridian) ** 2
        crown_turn = 1.0 - _smoothstep(0.27, 0.85, uz)
        chin_turn = _smoothstep(-1.00, -0.70, uz)
        face_weight = _smoothstep(0.0, 0.48, forward)
        chin_drop = 1.65 * math.exp(-(((uz + 0.85) / 0.14) ** 2))
        z -= chin_drop * face_weight * forward**2
        # Retain the full elliptical temple tangent. The anterior section
        # cushions the ellipse by only 40%, tapering out before the equator.
        ellipse_cushion = 0.40 * lateral_sq * (0.50 + lateral_sq * (0.375 + 0.3125 * lateral_sq))
        cross_section = forward * (1.0 + ellipse_cushion * face_weight * crown_turn * chin_turn)
        # Keep the lower cheeks full, then rotate the jaw continuously from
        # the lower lip into the neck. At the pole the section closes to zero.
        profile = meridian + 0.82 * (0.995 - meridian) * crown_turn * chin_turn
        face_y = -23.65 * shrink_comp * profile * cross_section
        x_abs = abs(x)
        glabella = 0.63 * math.exp(-((x_abs / 6.6) ** 2 + ((z - 69.3) / 6.2) ** 2))
        # Compensate for coarse cage smoothing: the evaluated cradle and
        # cheek each retain about 56–59% of the control-point displacement.
        orbital_cradle = 1.78 * math.exp(-(((x_abs - 13.1) / 9.2) ** 2 + ((z - 62.0) / 4.7) ** 2))
        malar = 2.95 * math.exp(-(((x_abs - 13.2) / 8.2) ** 2 + ((z - 54.2) / 5.3) ** 2))
        # Keep the mouth profile convex through the whole lower face.
        lower_face = 1.92 * math.exp(-((x_abs / 16.8) ** 2 + ((z - 49.4) / 8.1) ** 2))
        face_y += orbital_cradle - glabella - malar - lower_face
        y += (face_y - y) * face_weight

    # Fill the lateral middle of the oval while leaving the face mapping in
    # its original X/Z frame and tapering off before the jaw and crown.
    lateral = _smoothstep(0.83, 1.0, abs(ux))
    temple_bow = 0.75 * lateral * math.exp(-(((uz - 0.16) / 0.33) ** 2))
    return Vector((x + math.copysign(temple_bow, ux), y, z))


def _bvh_front_hit(bvh_skull: BVHTree, x: float, z: float) -> Tuple[Vector, Vector]:
    """Preserve the front-ortho X/Z landmarks when registering face parts."""
    ray_dir = Vector((0.0, 1.0, 0.0))
    hit_loc, hit_norm, _, _ = bvh_skull.ray_cast(Vector((x, -75.0, z)), ray_dir, 100.0)
    if hit_loc is not None and hit_norm is not None:
        normal = hit_norm.normalized()
        return hit_loc, -normal if normal.dot(ray_dir) > 0.0 else normal
    raise ValueError(f"Facial feature missed the skull at X={x:.3f}, Z={z:.3f}")


SMILE_HALF_WIDTH = 5.75
SMILE_CORNER_LIMIT = 1.09
SMILE_CENTER_Z = 48.78
SMILE_RISE = 1.53
FACE_MAP_CENTER_Z = 57.0
FACE_MAP_RADIUS = 26.0
EYE_CENTER = (13.25, 60.45)
EYE_RADII = (7.67, 6.60)
EYE_UPPER_RADIUS = 6.91
EYE_TILT = math.radians(3.5)
EYE_CORNEA_RADIUS = 14.3
EYE_SOCKET_DEPTH = 1.94


@dataclass(frozen=True)
class FaceSurfaces:
    cranium: BVHTree
    sculpted: BVHTree


def _smile_z(u: float) -> float:
    return SMILE_CENTER_Z + SMILE_RISE * u * u


def _eye_coordinates(x, z):
    """Return the local axes of the mirrored, tilted apertures."""
    dx = x - EYE_CENTER[0]
    dz = z - EYE_CENTER[1]
    ca, sa = math.cos(EYE_TILT), math.sin(EYE_TILT)
    return dx * ca + dz * sa, dz * ca - dx * sa


def _build_face_relief_texture() -> bpy.types.Texture:
    """Pack the continuous smile bowl, recessed sockets, and eyelid folds."""
    resolution = 1024
    axis = (2.0 * (np.arange(resolution, dtype=np.float32) + 0.5) / resolution - 1.0)
    xs = FACE_MAP_RADIUS * axis[None, :]
    zs = FACE_MAP_CENTER_Z + FACE_MAP_RADIUS * axis[:, None]
    u = xs / SMILE_HALF_WIDTH
    dz = zs - _smile_z(u)

    def smootherstep(t: np.ndarray) -> np.ndarray:
        t = np.clip(t, 0.0, 1.0)
        return t**3 * (10.0 + t * (-15.0 + 6.0 * t))

    # Taper the cavity into the turning cheek and soften its lower edge.
    u_abs = np.abs(u)
    bowl_depth = 0.68 * smootherstep((0.99 - u_abs) / 0.72)
    bowl_depth += 0.32 * smootherstep((SMILE_CORNER_LIMIT - u_abs) / 0.29)
    cup_width = 0.42 + 0.26 * np.clip(1.0 - u * u, 0.0, 1.0)
    bowl = -1.05 * np.exp(-((dz / cup_width) ** 2)) * bowl_depth
    lower_lip = 0.28 * np.exp(-((u / 0.58) ** 2 + ((dz + 1.02) / 0.84) ** 2))
    eye_x, eye_z = _eye_coordinates(np.abs(xs), zs)
    eye_rx = EYE_RADII[0]
    eye_rz = np.where(eye_z > 0.0, EYE_UPPER_RADIUS, EYE_RADII[1])
    radius = np.hypot(eye_x / eye_rx, eye_z / eye_rz)
    normalized_eye_z = eye_z / eye_rz
    socket = -(EYE_SOCKET_DEPTH - 0.10 * np.minimum(radius**2, 1.0))
    socket *= 1.0 - smootherstep((radius - 0.88) / 0.29)
    upper_shelf = 0.65 * smootherstep(normalized_eye_z / 0.70)
    upper_shelf *= np.exp(-(((radius - 1.105) / 0.125) ** 2))
    lower_lid = 0.15 * smootherstep(-normalized_eye_z / 0.67)
    lower_lid *= np.exp(-(((radius - 1.095) / 0.193) ** 2))

    rgba = np.ones((resolution, resolution, 4), dtype=np.float32)
    depth = bowl + lower_lip + socket + upper_shelf + lower_lid
    rgba[:, :, :3] = (0.5 + depth)[:, :, None]

    image = bpy.data.images.new(
        "IMG_Afei_FaceRelief", width=resolution, height=resolution, alpha=False, float_buffer=True,
    )
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(rgba.ravel())
    image.file_format = "OPEN_EXR"
    image.pack()

    texture = bpy.data.textures.new("TEX_Afei_FaceRelief", type="IMAGE")
    texture.image = image
    texture.extension = "EXTEND"
    return texture


def _evaluated_head_bvh(head: bpy.types.Object) -> BVHTree:
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bm = bmesh.new()
    bm.from_object(head.evaluated_get(depsgraph), depsgraph)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


def _build_mouth_inlay(
    col: bpy.types.Collection, muzzle: BVHTree, skull: BVHTree,
) -> bpy.types.Object:
    """Follow the evaluated bowl with a closed crescent whose rim is seated in skin."""
    bm = bmesh.new()
    rings = []
    segments, sides = 72, 40
    forward = Vector((0.0, 1.0, 0.0))
    color_corner = 1.005

    def vertex(x: float, z: float, offset_y: float, lift: float = 0.0) -> bmesh.types.BMVert:
        hit, _, _, _ = muzzle.ray_cast(Vector((x, -70.0, z)), forward, 70.0)
        if hit is None:
            raise ValueError(f"Mouth inlay missed the muzzle at X={x:.3f}, Z={z:.3f}")
        y = hit.y + offset_y
        if lift:
            bare_face, _ = _bvh_front_hit(skull, x, z)
            # Reveal the tint up the groove wall near the commissure while
            # keeping its outermost surface inside the uncarved cheek.
            y -= max(0.0, y - bare_face.y - 0.08) * lift
        return bm.verts.new((x, y, z))

    for i in range(1, segments):
        t = math.pi * i / segments
        u = -color_corner * math.cos(t)
        x = SMILE_HALF_WIDTH * u
        spine = _smile_z(u)
        width = math.sin(t) ** 1.10
        reveal = (0.23 + 0.19 * u * u) * width
        ring = []
        for j in range(sides):
            theta = 2.0 * math.pi * j / sides
            sine, cosine = math.sin(theta), math.cos(theta)
            half_height = 0.34 if sine >= 0.0 else 0.46
            z = spine + half_height * width * sine
            # This ellipse crosses the skin near its outer face. A buried rim
            # avoids exposed thickness and closes the tapered ends in the cheek.
            y_offset = 0.04 * width - (reveal + 0.04 * width) * cosine
            if cosine < 0.0:
                y_offset -= 0.36 * width * cosine
            lift = _smoothstep(0.0, 0.63, cosine) * _smoothstep(0.0, 0.28, width)
            ring.append(vertex(x, z, y_offset, lift))
        rings.append(ring)

    for a, b in zip(rings, rings[1:]):
        for j in range(sides):
            k = (j + 1) % sides
            bm.faces.new((a[j], b[j], b[k], a[k]))
    for endpoint, ring in ((-color_corner, rings[0]), (color_corner, rings[-1])):
        cap = vertex(SMILE_HALF_WIDTH * endpoint, _smile_z(endpoint), 0.015)
        for j in range(sides):
            bm.faces.new((cap, ring[j], ring[(j + 1) % sides]))

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new("SM_Afei_MouthInlay_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    assign_smooth_shading(mesh)
    mouth = bpy.data.objects.new("SM_Afei_MouthInlay", mesh)
    link_exclusively(mouth, col)
    return mouth


def build_head_subd(
    col: bpy.types.Collection, mat_skin: bpy.types.Material
) -> Tuple[bpy.types.Object, bpy.types.Object, List[bpy.types.Object], FaceSurfaces]:
    """Build the quad skull, sculpt its orbital relief, and seat the mouth inlay."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=4, use_grid_fill=True)
    bm.verts.ensure_lookup_table()

    for v in bm.verts:
        u = _round_cube_unit(v.co.x, v.co.y, v.co.z)
        v.co = _cranium_target(u)

    bm.normal_update()
    mesh = bpy.data.meshes.new("SM_Afei_Head_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    assign_smooth_shading(mesh)

    head = bpy.data.objects.new("SM_Afei_Head", mesh)
    head.data.materials.append(mat_skin)
    front = head.vertex_groups.new(name="VG_FrontFace")
    for v in mesh.vertices:
        weight = _smoothstep(0.0, 6.0, -v.co.y)
        if weight > 0.0:
            front.add([v.index], weight, "REPLACE")

    add_subsurf(head, levels=5, render_levels=5)
    link_exclusively(head, col)
    bvh_skull = _evaluated_head_bvh(head)

    coords = bpy.data.objects.new("EMP_Afei_SmileCoords", None)
    coords.location = (0.0, -25.0, FACE_MAP_CENTER_Z)
    coords.rotation_euler.x = math.pi / 2.0
    coords.scale = (FACE_MAP_RADIUS,) * 3
    coords.empty_display_size = 0.12
    link_exclusively(coords, col)
    coords.hide_set(True)

    # Displace along Y so the evaluated X/Z positions stay registered with
    # the field even on the sharply turning lower lip and corners.
    sculpt = head.modifiers.new(name="SculptSmileAndOrbitalSockets", type="DISPLACE")
    sculpt.texture = _build_face_relief_texture()
    sculpt.texture_coords = "OBJECT"
    sculpt.texture_coords_object = coords
    sculpt.direction = "Y"
    sculpt.mid_level = 0.5
    sculpt.strength = -1.0
    sculpt.vertex_group = front.name

    sculpted = _evaluated_head_bvh(head)
    mouth = _build_mouth_inlay(col, sculpted, bvh_skull)
    print(f"[HeadBuilder] {len(mesh.vertices)}-vertex quad cage with sculpted smile and orbital sockets")
    return head, mouth, [], FaceSurfaces(cranium=bvh_skull, sculpted=sculpted)


def _eval_cubic_bezier(p0: Vector, p1: Vector, p2: Vector, p3: Vector, t: float) -> Tuple[Vector, Vector]:
    mt = 1.0 - t
    pos = (mt ** 3) * p0 + 3.0 * (mt ** 2) * t * p1 + 3.0 * mt * (t ** 2) * p2 + (t ** 3) * p3
    tan = (
        3.0 * (mt ** 2) * (p1 - p0)
        + 6.0 * mt * t * (p2 - p1)
        + 3.0 * (t ** 2) * (p3 - p2)
    )
    return pos, tan.normalized() if tan.length > 1e-8 else Vector((0.0, 1.0, 0.0))


def _eval_bezier_chain(segments: List[Tuple[Vector, Vector, Vector, Vector]], s: float) -> Tuple[Vector, Vector]:
    n = len(segments)
    scaled = min(float(n) - 1e-7, max(0.0, s * n))
    idx = int(scaled)
    local_t = scaled - idx
    return _eval_cubic_bezier(*segments[idx], local_t)


def _crest_guides(coords: List[Tuple[float, float]]) -> List[Tuple[Vector, Vector, Vector, Vector]]:
    points = [Vector((0.0, y, z)) for y, z in coords]
    return [tuple(points[i : i + 4]) for i in range(0, len(points) - 1, 3)]


def _sweep_crest_envelopes(
    mesh_name: str,
    upper: List[Tuple[Vector, Vector, Vector, Vector]],
    lower: List[Tuple[Vector, Vector, Vector, Vector]],
    half_width,
    center_fraction: float,
    n_along: int,
    n_ring: int,
    rear_cap_radius: float,
    rear_shoulder_round_mm: float = 0.0,
) -> Tuple[bpy.types.Mesh, List[Tuple[Vector, Vector, Vector, Vector]]]:
    """Loft between profile guides with rounded caps at both ends."""
    spine = [
        tuple(top.lerp(bottom, center_fraction) for top, bottom in zip(upper_seg, lower_seg))
        for upper_seg, lower_seg in zip(upper, lower)
    ]
    bm = bmesh.new()
    rings: List[List[bmesh.types.BMVert]] = []
    front_cap_radius = 0.92
    caps = (0.31, 0.63, 0.94, 1.25)
    samples = [(0.0, math.cos(angle), -front_cap_radius * math.sin(angle)) for angle in reversed(caps)]
    samples.extend((i / n_along, 1.0, 0.0) for i in range(n_along + 1))
    samples.extend((1.0, math.cos(angle), rear_cap_radius * math.sin(angle)) for angle in caps)

    for s, radius_scale, cap_offset in samples:
        top, _ = _eval_bezier_chain(upper, s)
        bottom, _ = _eval_bezier_chain(lower, s)
        center, tangent = _eval_bezier_chain(spine, s)
        ring_center = center + tangent * cap_offset
        width = half_width(s)
        rear_shoulder_round = (
            rear_shoulder_round_mm
            * _smoothstep(0.36, 0.56, s)
            * (1.0 - _smoothstep(0.58, 0.80, s))
        )
        ring = []
        for j in range(n_ring):
            angle = 2.0 * math.pi * j / n_ring
            sin_a, cos_a = math.sin(angle), math.cos(angle)
            x = width * sin_a
            vertical = ((top if cos_a >= 0.0 else bottom) - center) * abs(cos_a)
            vertical.x = x
            # Roll the back-facing shoulders into the dome without changing
            # the front outline or the centerline crown height.
            vertical.y -= rear_shoulder_round * sin_a * sin_a
            ring.append(bm.verts.new(ring_center + vertical * radius_scale))
        rings.append(ring)

    for current, following in zip(rings, rings[1:]):
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            bm.faces.new((current[j], current[jn], following[jn], following[j]))

    start, start_dir = _eval_bezier_chain(spine, 0.0)
    end, end_dir = _eval_bezier_chain(spine, 1.0)
    start_cap = bm.verts.new(start - start_dir * front_cap_radius)
    end_cap = bm.verts.new(end + end_dir * rear_cap_radius)
    for j in range(n_ring):
        jn = (j + 1) % n_ring
        bm.faces.new((start_cap, rings[0][jn], rings[0][j]))
        bm.faces.new((end_cap, rings[-1][j], rings[-1][jn]))

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new(mesh_name)
    bm.to_mesh(mesh)
    bm.free()
    assign_smooth_shading(mesh)
    return mesh, spine


def build_hair_crest_bezier(
    col: bpy.types.Collection, mat_red: bpy.types.Material
) -> List[bpy.types.Object]:
    """Loft the single crown arch into a pair of centered, recurved rear tails."""
    # A flat tangent at X=0 preserves the calibrated crown height with one
    # smooth dome. The rear trough turns back up into a shorter, recurved tail.
    crown_top = _crest_guides([
        (-24.70, 75.80), (-21.55, 87.50), (-13.30, 102.53), (-2.65, 102.53),
        (9.15, 102.53), (17.80, 92.90), (24.82, 92.90),
        (28.12, 92.90), (29.19, 94.76), (30.27, 96.26),
    ])
    crown_bottom = _crest_guides([
        (-21.60, 75.35), (-20.25, 82.05), (-8.30, 86.40), (0.00, 85.55),
        (14.25, 84.10), (18.10, 76.39), (24.16, 78.06),
        (29.15, 79.45), (32.32, 93.02), (33.40, 94.52),
    ])

    def crown_width(s: float) -> float:
        tip_radius = 1.15 + 0.35 * _smoothstep(0.0, 0.06, s) + 0.64 * _smoothstep(0.86, 1.0, s)
        return tip_radius + 8.90 * (s / 0.36) ** 1.20 * ((1.0 - s) / 0.64) ** 2.05

    mesh_main, spine = _sweep_crest_envelopes(
        "SM_Afei_HairCrest_Main_Mesh", crown_top, crown_bottom, crown_width,
        center_fraction=0.40, n_along=114, n_ring=64, rear_cap_radius=0.88,
        rear_shoulder_round_mm=1.12,
    )
    obj_main = bpy.data.objects.new("SM_Afei_HairCrest", mesh_main)
    obj_main.data.materials.append(mat_red)
    add_subsurf(obj_main, levels=2, render_levels=2)
    link_exclusively(obj_main, col)

    cdata = bpy.data.curves.new("CV_Afei_HairSpine_Data", type="CURVE")
    cdata.dimensions = "3D"
    spline = cdata.splines.new("BEZIER")
    spline.bezier_points.add(len(spine))
    for idx, point in enumerate(spline.bezier_points):
        previous = spine[idx - 1] if idx else None
        following = spine[idx] if idx < len(spine) else None
        point.co = previous[3] if previous else following[0]
        point.handle_left_type = "FREE"
        point.handle_right_type = "FREE"
        point.handle_left = previous[2] if previous else point.co
        point.handle_right = following[1] if following else point.co
    cobj = bpy.data.objects.new("CV_Afei_HairSpine", cdata)
    cobj.hide_render = True
    cobj.hide_viewport = True
    link_exclusively(cobj, col)

    # The lower teardrop shares the buried rear mass before separating.
    low_top = _crest_guides([
        (12.50, 84.00), (17.85, 87.50), (22.45, 86.94), (25.33, 83.54),
        (28.21, 80.14), (27.00, 81.68), (29.55, 84.68),
    ])
    low_bottom = _crest_guides([
        (13.40, 76.00), (19.10, 75.00), (21.35, 73.25), (24.20, 74.66),
        (27.05, 76.07), (29.40, 79.98), (31.95, 82.98),
    ])

    def low_width(s: float) -> float:
        return 1.46 + 4.10 * math.sin(math.pi * (0.16 + 0.84 * s)) ** 0.90 + 0.58 * _smoothstep(0.86, 1.0, s)

    mesh_low, _ = _sweep_crest_envelopes(
        "SM_Afei_HairCrest_LowerTail_Mesh", low_top, low_bottom, low_width,
        center_fraction=0.50, n_along=64, n_ring=48, rear_cap_radius=0.87,
    )
    obj_low = bpy.data.objects.new("SM_Afei_HairCrest_LowerTail", mesh_low)
    obj_low.data.materials.append(mat_red)
    add_subsurf(obj_low, levels=2, render_levels=2)
    link_exclusively(obj_low, col)

    return [obj_main, obj_low]


def build_ears_subd(
    col: bpy.types.Collection, mat_skin: bpy.types.Material
) -> List[bpy.types.Object]:
    """Sculpt the rolled helix and concha into a single closed quad shell."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=28, use_grid_fill=True)
    bm.verts.ensure_lookup_table()

    for v in bm.verts:
        u = _round_cube_unit(v.co.x, v.co.y, v.co.z)
        # Keep the back of the ear convex through the lobe. All relief is
        # sculpted on the anterior surface of this closed oval shell.
        lower_round = _smoothstep(0.10, 0.85, -u.z)
        heel_turn = lower_round * _smoothstep(0.05, 0.90, u.y)
        lx = u.x * (7.25 - 0.48 * lower_round) + 0.23 * u.z
        lz = u.z * (7.85 - 0.15 * u.z) + 0.36 * heel_turn
        ly = u.y * (6.65 - 1.05 * u.y) + 0.26 * lower_round - 0.42 * heel_turn

        dx, dz = lx - 0.35, lz - 0.30
        radius = math.hypot(dx / 5.95, dz / 7.25)
        anterior = _smoothstep(0.18, 0.89, -dx / 5.95)
        rim = math.exp(-(((radius - 0.79) / 0.25) ** 2))
        posterior = _smoothstep(0.30, 0.84, dx / 5.95) * math.exp(-((dz / 4.0) ** 2))
        helix = 1.55 * rim * (1.0 - 0.72 * anterior - 0.42 * posterior)
        lobe = 0.72 * math.exp(-((lx / 3.7) ** 2 + ((lz + 5.2) / 2.0) ** 2))
        # Open the floor toward the side view. The outer rim still follows
        # the original oval while the inner ridge separates from that rim.
        concha_radius = math.hypot(dx / 6.65, dz / 7.33)
        bowl = (-4.28 - ly) * (1.0 - _smoothstep(0.47, 0.76, concha_radius))

        # The antihelix follows the outer wall of the concha. The narrow,
        # curved valley separates its lower turn from the rounded tragus.
        angle = math.atan2(dz, dx)
        arc_weight = math.exp((math.cos(angle + 0.30) - 1.0) / 0.88)
        inner_radius = math.hypot(dx, dz)
        arc_radius = 2.84 + 0.45 * math.sin(angle)
        antihelix = 2.26 * math.exp(-(((inner_radius - arc_radius) / 0.88) ** 2)) * arc_weight
        tragus = 2.38 * math.exp(-(((lx + 1.94) / 1.18) ** 2 + ((lz + 0.52) / 1.40) ** 2))
        channel_x = lx - (0.34 + 0.16 * lz)
        channel = 2.61 * math.exp(-((channel_x / 1.20) ** 4 + ((lz + 0.40) / 2.66) ** 2))
        rim_fold = 1.02 * math.exp(-(((inner_radius - 4.04) / 0.65) ** 2)) * arc_weight

        front_weight = _smoothstep(0.20, 0.61, -u.y)
        ly += front_weight * (bowl + channel + rim_fold - helix - lobe - antihelix - tragus)

        v.co = Vector((lx, ly, lz))

    bm.normal_update()
    mesh_l = bpy.data.meshes.new("SM_Afei_Ear_L_Mesh")
    bm.to_mesh(mesh_l)
    bm.free()
    assign_smooth_shading(mesh_l)

    ear_l = bpy.data.objects.new("SM_Afei_Ear_L", mesh_l)
    ear_l.data.materials.append(mat_skin)
    # Maintain overlap at the hidden rear root and keep the concha floor clear
    # of the cranium so its two reliefs remain visible after the print union.
    ear_l.location = Vector((25.85, 3.50, 55.30))
    ear_l.rotation_euler = Euler((math.radians(-7.5), math.radians(8.0), math.radians(46.5)), "XYZ")
    add_subsurf(ear_l, levels=2, render_levels=3)
    link_exclusively(ear_l, col)

    ear_r = mirror_copy_object(ear_l, "SM_Afei_Ear_R", col)
    ear_r.data.materials.clear()
    ear_r.data.materials.append(mat_skin)
    return [ear_l, ear_r]


def _create_blended_relief_ribbon(
    name: str,
    bvh_skull: BVHTree,
    spine_pts: List[Tuple[float, float, float, float]],
    relief_mm: float,
    embed_mm: float,
    skirt_flare_mm: float = 0.16,
    surface_fn=None,
    smooth_tip_taper: bool = False,
    dome_power: float = 1.02,
    vertical_sections: bool = False,
) -> bpy.types.Mesh:
    bm = bmesh.new()
    n_ring = 20
    rings: List[List[bmesh.types.BMVert]] = []

    n_pts = len(spine_pts)
    for i, (sx, sz, hw_up, hw_lo) in enumerate(spine_pts):
        if i == 0:
            tx, tz = spine_pts[1][0] - sx, spine_pts[1][1] - sz
        elif i == n_pts - 1:
            tx, tz = sx - spine_pts[i - 1][0], sz - spine_pts[i - 1][1]
        else:
            tx, tz = spine_pts[i + 1][0] - spine_pts[i - 1][0], spine_pts[i + 1][1] - spine_pts[i - 1][1]
        tlen = max(1e-6, math.hypot(tx, tz))
        px, pz = -tz / tlen, tx / tlen
        if vertical_sections:
            # Keep sections at distinct X coordinates through tight turns.
            # Perpendicular profile sections can cross inside the turn.
            px, pz = 0.0, 1.0 / max(0.70, abs(pz))

        if smooth_tip_taper:
            u_along = i / max(1.0, n_pts - 1)
            end_rel_scale = 0.03 + 0.97 * (math.sin(math.pi * u_along) ** 0.72)
        else:
            t_end = min(i / max(1.0, n_pts - 1), (n_pts - 1 - i) / max(1.0, n_pts - 1))
            end_rel_scale = min(1.0, 0.18 + 2.8 * t_end)

        ring = []
        for j in range(n_ring):
            ang = 2.0 * math.pi * j / n_ring
            w_sin = math.sin(ang)
            n_cos = math.cos(ang)
            hw = hw_up if w_sin >= 0.0 else hw_lo
            skirt = skirt_flare_mm * (1.0 - abs(n_cos)) * (0.24 if n_cos >= 0.0 else 0.10)
            qx = sx + px * (hw + skirt) * w_sin
            qz = sz + pz * (hw + skirt) * w_sin
            surf_pt, surf_n = surface_fn(qx, qz) if surface_fn else _bvh_front_hit(bvh_skull, qx, qz)
            if n_cos >= 0.0:
                disp = (relief_mm * 1.05 * end_rel_scale) * (n_cos ** dome_power)
            else:
                disp = -embed_mm * (-n_cos)
            ring.append(bm.verts.new(surf_pt + surf_n * disp))
        rings.append(ring)

    for i in range(len(rings) - 1):
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            bm.faces.new((rings[i][j], rings[i + 1][j], rings[i + 1][jn], rings[i][jn]))

    for cap_ring, flip in ((rings[0], True), (rings[-1], False)):
        c = sum((v.co for v in cap_ring), Vector((0.0, 0.0, 0.0))) / len(cap_ring)
        vc = bm.verts.new(c)
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            if flip:
                bm.faces.new((vc, cap_ring[jn], cap_ring[j]))
            else:
                bm.faces.new((vc, cap_ring[j], cap_ring[jn]))

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    assign_smooth_shading(mesh)
    return mesh


def _projected_eye_solid(
    name: str, cx: float, cz: float, rx: float, rz: float, tilt: float,
    anterior_y, posterior_y, upper_rz: float | None = None,
) -> bpy.types.Mesh:
    """Close an optical dome through its buried rim and rounded posterior shell."""
    bm = bmesh.new()
    ca, sa = math.cos(tilt), math.sin(tilt)
    sides = 80
    angles = [2.0 * math.pi * i / sides for i in range(sides)]
    front_radii = [i / 15.0 for i in range(1, 15)] + [0.957, 0.980, 1.0]
    back_radii = [0.971, 0.90, 0.75, 0.54, 0.32, 0.16]
    rings = []

    def ring_at(radius, depth):
        ring = []
        for angle in angles:
            dx = radius * rx * math.cos(angle)
            sine = math.sin(angle)
            vertical_radius = upper_rz if upper_rz is not None and sine > 0.0 else rz
            dz = radius * vertical_radius * sine
            x, z = cx + dx * ca - dz * sa, cz + dx * sa + dz * ca
            ring.append(bm.verts.new((x, depth(x, z, radius), z)))
        return ring

    for radii, depth in ((front_radii, anterior_y), (back_radii, posterior_y)):
        rings.extend(ring_at(radius, depth) for radius in radii)
    for a, b in zip(rings, rings[1:]):
        for i in range(sides):
            j = (i + 1) % sides
            bm.faces.new((a[i], b[i], b[j], a[j]))
    for ring, depth in ((rings[0], anterior_y), (rings[-1], posterior_y)):
        pole = bm.verts.new((cx, depth(cx, cz, 0.0), cz))
        for i in range(sides):
            bm.faces.new((pole, ring[i], ring[(i + 1) % sides]))

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    assign_smooth_shading(mesh)
    return mesh


def build_facial_relief(
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
    surfaces: FaceSurfaces,
) -> Dict[str, List[bpy.types.Object]]:
    """Seat the hooded eye openings, converged gaze and cheek crescents on the skull."""
    bvh_skull = surfaces.sculpted
    groups: Dict[str, List[bpy.types.Object]] = {
        "Pure_White": [],
        "Jet_Black": [],
        "Cheek_Purple": [],
    }

    eye_cx, eye_cz = EYE_CENTER
    eye_rx, eye_rz = EYE_RADII

    eye_center, eye_normal = _bvh_front_hit(surfaces.cranium, eye_cx, eye_cz)
    tangent_x = -eye_normal.x / eye_normal.y
    tangent_z = -eye_normal.z / eye_normal.y
    apex_y = eye_center.y + 0.24
    radius_curvature = EYE_CORNEA_RADIUS

    def cornea_y(x: float, z: float) -> float:
        # A circular convex cap in the tilted orbital frame. Its shape and
        # front slope are independent of the surrounding carved skin.
        dx, dz = abs(x) - eye_cx, z - eye_cz
        sag = radius_curvature - math.sqrt(radius_curvature**2 - dx**2 - dz**2)
        return apex_y + tangent_x * dx + tangent_z * dz + sag

    def sclera_front(x, z, r):
        y = cornea_y(x, z)
        rim_tuck = _smoothstep(0.956, 1.0, r)
        if rim_tuck:
            skin, _ = _bvh_front_hit(bvh_skull, x, z)
            y += rim_tuck * max(0.24, skin.y + 0.22 - y)
        return y

    def sclera_back(x, z, r):
        # The entire globe remains seated through the socket floor.
        return cornea_y(x, z) + 2.46 + 1.37 * math.sqrt(1.0 - r * r)

    rim_scale = 1.037
    sclera_mesh_l = _projected_eye_solid(
        "SM_Afei_EyeWhite_L", eye_cx, eye_cz, eye_rx * rim_scale, eye_rz * rim_scale, EYE_TILT,
        sclera_front, sclera_back, upper_rz=EYE_UPPER_RADIUS * rim_scale,
    )
    eye_white_l = bpy.data.objects.new("SM_Afei_EyeWhite_L", sclera_mesh_l)
    eye_white_l.data.materials.append(mats["Pure_White"])
    link_exclusively(eye_white_l, col)
    eye_white_r = mirror_copy_object(eye_white_l, "SM_Afei_EyeWhite_R", col)
    eye_white_r.data.materials.append(mats["Pure_White"])
    groups["Pure_White"].extend([eye_white_l, eye_white_r])

    # The medial shifts mirror across the bridge. Both eye highlights retain
    # the same screen-space orientation and are seated on the corneal dome.
    iris_cx, iris_cz = eye_cx - 0.65, eye_cz + 0.11
    iris_rx, iris_rz = 5.55, 5.91
    iris_tilt = math.radians(1.5)
    iris_ca, iris_sa = math.cos(iris_tilt), math.sin(iris_tilt)

    def iris_front(x, z, r):
        relief = 0.13 + 0.05 * max(0.0, 1.0 - r * r)
        tuck = _smoothstep(0.97, 1.0, r)
        return cornea_y(x, z) - relief + 0.29 * tuck

    iris_mesh_l = _projected_eye_solid(
        "SM_Afei_Iris_L", iris_cx, iris_cz, iris_rx, iris_rz, iris_tilt,
        iris_front, lambda x, z, r: cornea_y(x, z) + 0.92,
    )
    iris_l = bpy.data.objects.new("SM_Afei_Iris_L", iris_mesh_l)
    iris_l.data.materials.append(mats["Jet_Black"])
    link_exclusively(iris_l, col)
    iris_r = mirror_copy_object(iris_l, "SM_Afei_Iris_R", col)
    iris_r.data.materials.append(mats["Jet_Black"])
    groups["Jet_Black"].extend([iris_l, iris_r])

    def iris_surface_y(x, z):
        dx, dz = abs(x) - iris_cx, z - iris_cz
        u = (dx * iris_ca + dz * iris_sa) / iris_rx
        v = (dz * iris_ca - dx * iris_sa) / iris_rz
        return iris_front(x, z, math.hypot(u, v))

    def highlight_front(x, z, r):
        return iris_surface_y(x, z) - 0.12 + 0.23 * _smoothstep(0.96, 1.0, r)

    highlight_positions = (
        ("SM_Afei_HighlightA", -2.23, 2.46, 1.40, 1.55, math.radians(12.0)),
        ("SM_Afei_HighlightB", +1.57, -2.65, 0.59, 0.62, 0.0),
    )
    for base, dx, dz, rx, rz, tilt in highlight_positions:
        for suffix, icx in (("_L", +iris_cx), ("_R", -iris_cx)):
            mesh = _projected_eye_solid(
                base + suffix, icx + dx, iris_cz + dz, rx, rz, tilt,
                highlight_front, lambda x, z, r: iris_surface_y(x, z) + 0.83,
            )
            highlight = bpy.data.objects.new(base + suffix, mesh)
            highlight.data.materials.append(mats["Pure_White"])
            link_exclusively(highlight, col)
            groups["Pure_White"].append(highlight)

    def lash_seat(qx, qz):
        skin, _ = _bvh_front_hit(bvh_skull, qx, qz)
        dx, dz = _eye_coordinates(qx, qz)
        rz = EYE_UPPER_RADIUS if dz > 0.0 else eye_rz
        r = math.hypot(dx / eye_rx, dz / rz) / rim_scale
        if r < 1.0:
            skin.y = min(skin.y, sclera_front(qx, qz, r))
        # Use a fixed relief axis so the aperture, dome and eyelid share the
        # same X/Z registration even at the beveled socket wall.
        return skin, Vector((0.0, -1.0, 0.0))

    ca, sa = math.cos(EYE_TILT), math.sin(EYE_TILT)
    lash_spine = []
    for i in range(25):
        t = i / 24.0
        angle = math.radians(165.0 - 161.0 * t)
        lx = 0.990 * eye_rx * math.cos(angle)
        lz = 0.990 * EYE_UPPER_RADIUS * math.sin(angle)
        x = eye_cx + lx * ca - lz * sa
        z = eye_cz + lx * sa + lz * ca
        fullness = math.sin(math.pi * t) ** 0.72
        tail = _smoothstep(0.63, 1.0, t)
        lash_spine.append((x, z, 0.24 + 0.48 * fullness + 0.38 * tail, 0.12 + 0.48 * fullness + 0.38 * tail))
    outer_x, outer_z, _, _ = lash_spine[-1]
    lash_spine.extend((
        (outer_x + 0.34, outer_z + 0.05, 0.59, 0.44),
        (outer_x + 0.79, outer_z + 0.25, 0.45, 0.32),
        (outer_x + 1.20, outer_z + 0.57, 0.29, 0.17),
        (outer_x + 1.62, outer_z + 1.07, 0.10, 0.06),
    ))
    lash_mesh_l = _create_blended_relief_ribbon(
        "SM_Afei_Eyelash_L", bvh_skull, lash_spine, relief_mm=0.59, embed_mm=1.56,
        skirt_flare_mm=0.08, surface_fn=lash_seat, vertical_sections=True,
    )
    lash_l = bpy.data.objects.new("SM_Afei_Eyelash_L", lash_mesh_l)
    lash_l.data.materials.append(mats["Jet_Black"])
    add_subsurf(lash_l, levels=2, render_levels=2)
    link_exclusively(lash_l, col)
    lash_r = mirror_copy_object(lash_l, "SM_Afei_Eyelash_R", col)
    lash_r.data.materials.append(mats["Jet_Black"])
    groups["Jet_Black"].extend([lash_l, lash_r])

    brow_spine = [
        (5.25, 67.98, 0.29, 0.24),
        (5.52, 68.14, 0.64, 0.51),
        (5.76, 68.27, 0.89, 0.66),
        (7.32, 69.05, 1.26, 0.76),
        (10.0, 70.37, 1.69, 0.90),
        (12.85, 71.62, 1.94, 1.00),
        (15.50, 72.19, 2.00, 1.03),
        (16.92, 72.22, 1.60, 0.85),
        (17.94, 72.08, 0.87, 0.50),
        (18.27, 71.99, 0.25, 0.19),
    ]
    brow_mesh_l = _create_blended_relief_ribbon(
        "SM_Afei_Brow_L", bvh_skull, brow_spine, relief_mm=0.45, embed_mm=1.70, skirt_flare_mm=0.11,
    )
    brow_l = bpy.data.objects.new("SM_Afei_Brow_L", brow_mesh_l)
    brow_l.data.materials.append(mats["Jet_Black"])
    add_subsurf(brow_l, levels=2, render_levels=2)
    link_exclusively(brow_l, col)
    brow_r = mirror_copy_object(brow_l, "SM_Afei_Brow_R", col)
    brow_r.data.materials.append(mats["Jet_Black"])
    groups["Jet_Black"].extend([brow_l, brow_r])

    # Keep the cheek crescents below the taller orbital aperture.
    cheek_spine: List[Tuple[float, float, float, float]] = []
    n_cheek = 26
    for i in range(n_cheek + 1):
        t = i / n_cheek
        ang_orb = math.radians(-103.0 + 62.0 * t)
        qx = eye_cx + 7.50 * math.cos(ang_orb)
        qz = eye_cz + 7.75 * math.sin(ang_orb) - 0.45
        belly = math.sin(math.pi * t) ** 0.78
        hw_up = 0.14 + 0.48 * belly
        hw_lo = 0.16 + 1.28 * belly
        cheek_spine.append((qx, qz, hw_up, hw_lo))

    def cheek_seat(qx, qz):
        skin, _ = _bvh_front_hit(bvh_skull, qx, qz)
        return skin, Vector((0.0, -1.0, 0.0))

    cheek_mesh_l = _create_blended_relief_ribbon(
        "SM_Afei_Cheek_L",
        bvh_skull,
        cheek_spine,
        relief_mm=0.24,
        embed_mm=1.6,
        skirt_flare_mm=0.12,
        surface_fn=cheek_seat,
        smooth_tip_taper=True,
        dome_power=0.78,
        vertical_sections=True,
    )
    cheek_l = bpy.data.objects.new("SM_Afei_Cheek_L", cheek_mesh_l)
    cheek_l.data.materials.append(mats["Cheek_Purple"])
    add_subsurf(cheek_l, levels=2, render_levels=3)
    link_exclusively(cheek_l, col)
    cheek_r = mirror_copy_object(cheek_l, "SM_Afei_Cheek_R", col)
    cheek_r.data.materials.append(mats["Cheek_Purple"])
    groups["Cheek_Purple"].extend([cheek_l, cheek_r])

    return groups
