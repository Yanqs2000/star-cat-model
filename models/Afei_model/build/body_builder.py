"""SubD torso, fitted overalls, open hands, trousers, and print-ready boots."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

from common_utils import (
    add_subsurf,
    assign_smooth_shading,
    link_exclusively,
    mirror_copy_object,
)


SHOULDER_PATCH_ROWS = (3, 7)
SHOULDER_PATCH_HALF_WIDTH = 6


def _smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def _create_lofted_tube_mesh(
    name: str,
    rings_spec: List[Tuple[Vector, float, float, float]],
    n_seg: int = 48,
    power_xy: float = 1.0,
    *,
    front_lifts: Sequence[float] | None = None,
    hand_vertices: dict[str, list[int]] | None = None,
) -> bpy.types.Mesh:
    bm = bmesh.new()
    loops: List[List[bmesh.types.BMVert]] = []
    attach_arms = hand_vertices is not None

    for i, (c, rx, ry_f, ry_b) in enumerate(rings_spec):
        front_lift = front_lifts[i] if front_lifts is not None else 0.0
        ring = []
        for j in range(n_seg):
            ang = 2.0 * math.pi * j / n_seg
            sa = math.sin(ang)
            ca = math.cos(ang)
            s_pow = math.copysign(abs(sa) ** power_xy, sa)
            c_pow = math.copysign(abs(ca) ** power_xy, ca)
            px = c.x + rx * s_pow
            if abs(c.x) < 1e-6 and abs(px) < 1e-5:
                px = 0.0
            py = c.y + (ry_b * c_pow if c_pow >= 0.0 else ry_f * c_pow)
            pz = c.z + front_lift * max(0.0, -ca) ** 1.7
            ring.append(bm.verts.new((px, py, pz)))
        loops.append(ring)

    shoulder_bottom, shoulder_top = SHOULDER_PATCH_ROWS
    shoulder_centers = (n_seg // 4, 3 * n_seg // 4)
    open_segments = {
        j for center in shoulder_centers
        for j in range(center - SHOULDER_PATCH_HALF_WIDTH, center + SHOULDER_PATCH_HALF_WIDTH)
    } if attach_arms else set()
    for i in range(len(loops) - 1):
        for j in range(n_seg):
            if shoulder_bottom <= i < shoulder_top and j in open_segments:
                continue
            jn = (j + 1) % n_seg
            bm.faces.new((loops[i][j], loops[i][jn], loops[i + 1][jn], loops[i + 1][j]))

    v_bot = bm.verts.new(Vector(rings_spec[0][0]))
    v_top = bm.verts.new(Vector(rings_spec[-1][0]))
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        bm.faces.new((v_bot, loops[0][jn], loops[0][j]))
        bm.faces.new((v_top, loops[-1][j], loops[-1][jn]))

    if hand_vertices is not None:
        hands = _join_torso_arms(bm, loops, shoulder_centers[0], n_seg)
        bmesh.ops.delete(bm, geom=[vert for vert in bm.verts if not vert.link_edges], context="VERTS")
        bm.verts.index_update()
        hand_vertices.update({side: [v.index for v in vertices] for side, vertices in hands.items()})

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    assign_smooth_shading(mesh)
    return mesh


def build_torso_and_back_vest(
    col: bpy.types.Collection,
    mat_skin: bpy.types.Material,
    mat_red: bpy.types.Material,
) -> Tuple[bpy.types.Object, bpy.types.Object]:
    """Build the branched torso/arms and fit a continuous two-strap top."""
    torso_slices = [
        (Vector((0.0, -0.45, 25.8)), 10.0, 7.80, 7.25),
        (Vector((0.0, -0.90, 29.8)), 10.75, 8.85, 7.65),
        (Vector((0.0, -1.09, 33.6)), 11.30, 9.31, 7.80),
        (Vector((0.0, -1.18, 37.0)), 11.35, 9.56, 7.85),
        (Vector((0.0, -0.95, 39.0)), 11.01, 9.14, 7.99),
        (Vector((0.0, -0.60, 40.7)), 10.49, 8.81, 8.11),
        (Vector((0.0, -0.26, 42.0)), 9.85, 8.39, 8.00),
        (Vector((0.0, 0.00, 43.23)), 8.62, 7.77, 7.62),
        (Vector((0.0, 0.11, 44.55)), 7.14, 6.83, 7.00),
        (Vector((0.0, 0.14, 47.3)), 6.96, 6.84, 7.03),
        (Vector((0.0, 0.19, 51.15)), 8.58, 7.85, 7.75),
    ]
    hand_vertices: dict[str, list[int]] = {}
    torso_mesh = _create_lofted_tube_mesh(
        "SM_Afei_Torso", torso_slices, n_seg=44, power_xy=1.04, hand_vertices=hand_vertices,
    )
    torso_obj = bpy.data.objects.new("SM_Afei_Torso", torso_mesh)
    torso_obj.data.materials.append(mat_skin)
    for side, vertices in hand_vertices.items():
        group = torso_obj.vertex_groups.new(name=f"Hand_{side}")
        group.add(vertices, 1.0, "REPLACE")
    add_subsurf(torso_obj, levels=3, render_levels=3)
    link_exclusively(torso_obj, col)

    bpy.context.view_layer.update()
    torso_surface = BVHTree.FromObject(torso_obj, bpy.context.evaluated_depsgraph_get())
    vest_mesh = _fit_overalls(torso_surface)
    vest_obj = bpy.data.objects.new("SM_Afei_BackVest", vest_mesh)
    vest_obj.data.materials.append(mat_red)
    add_subsurf(vest_obj, levels=2, render_levels=2)
    link_exclusively(vest_obj, col)
    return torso_obj, vest_obj


def _fit_overalls(torso_surface: BVHTree) -> bpy.types.Mesh:
    """Fit the bib, sides, back and shoulder bands as one closed garment."""
    bm = bmesh.new()
    inner_by_outer = {}
    # Closely spaced edge loops retain the physical step after subdivision.
    band_across = (0.0, 0.12, 0.26, 0.50, 0.74, 0.88, 1.0)
    hem_z = 27.75
    cloth_relief = 0.68
    waist_axis_y = -0.75

    def cloth_pair(skin: Vector, normal: Vector, relief: float, shoulder_tilt: float = 0.0):
        normal.normalize()
        outer = bm.verts.new(skin + relief * normal)
        inward = Vector((skin.x, skin.y - waist_axis_y, 0.0)).normalized()
        inward = inward.lerp(normal, shoulder_tilt).normalized()
        inner_by_outer[outer] = bm.verts.new(skin - 0.70 * inward)
        return outer

    def shoulder_hit(x: float, y: float, z: float, angle: float):
        outward = Vector((0.0, math.cos(angle), math.sin(angle)))
        aim = Vector((abs(x), y, z))
        skin, normal, _, _ = torso_surface.ray_cast(aim + 22.0 * outward, -outward, 28.0)
        if skin is None:
            raise ValueError(f"Overalls missed the torso at ({x:.2f}, {y:.2f}, {z:.2f}), angle={angle:.2f}")
        if x == 0.0:
            skin.x = normal.x = 0.0
        elif x < 0.0:
            skin.x, normal.x = -skin.x, -normal.x
        return skin, normal

    def radial_pair(angle: float, z: float, side: int, relief: float):
        outward = Vector((math.cos(angle), math.sin(angle), 0.0))
        skin, normal, _, _ = torso_surface.ray_cast(Vector((0.0, waist_axis_y, z)), outward, 20.0)
        if skin is None:
            raise ValueError(f"Overalls missed the torso at z={z:.2f}, angle={angle:.2f}")
        skin.x *= side
        normal.x *= side
        return cloth_pair(skin, normal, relief)

    def bridge(previous, current):
        for a, b, c, d in zip(previous, previous[1:], current[1:], current):
            bm.faces.new((a, b, c, d))
            bm.faces.new(tuple(inner_by_outer[v] for v in (d, c, b, a)))

    shoulder_band_width = 3.18
    front_band_width = 3.19
    back_medial = 6.32
    front_medial = 6.12
    back_width = back_medial + shoulder_band_width
    front_width = front_medial + front_band_width
    band_count = len(band_across)

    def panel_columns(medial: float, band_width: float) -> list[float]:
        half_row = [
            *(medial * u for u in (0.0, 0.14, 0.29, 0.44, 0.59, 0.72, 0.84, 0.95)),
            *(medial + band_width * u for u in band_across),
        ]
        return [-x for x in reversed(half_row[1:])] + half_row

    def panel_angles(columns: list[float], top: list[float], ray_angle: float):
        stations = []
        for x, z in zip(columns, top):
            skin, _ = shoulder_hit(x, 0.0, z, ray_angle)
            angle = math.atan2(skin.y - waist_axis_y, abs(skin.x))
            stations.append((angle, z, 1 if x >= 0.0 else -1))
        return stations

    def side_row(front, back, height: float, side: int, relief: float):
        a, front_top, _ = front_columns[-1]
        b, back_top, _ = back_columns[-1]
        row = [front]
        for u in (0.035, 0.075, 0.13, 0.21, 0.31, 0.41, 0.50, 0.59, 0.69, 0.79, 0.87, 0.925, 0.965):
            eased = u ** 3 * (10.0 - 15.0 * u + 6.0 * u ** 2)
            t = u + 0.85 * (eased - u)
            angle = (1.0 - t) * a + t * b
            # Leave extra space behind the deltoid so the fabric follows the ribcage
            # through the armhole instead of catching the swept shoulder graft.
            cut = 8.65 * (1.0 + 0.5 * u ** 4) * math.sin(math.pi * u) ** 1.40
            z = (1.0 - u) * front_top + u * back_top - cut
            row.append(radial_pair(angle, hem_z + height * (z - hem_z), side, relief))
        return [*row, back]

    back_x = panel_columns(back_medial, shoulder_band_width)
    front_x = panel_columns(front_medial, front_band_width)
    # Use the neckline to register the angular columns all the way down to
    # the waist. Fixed angles prevent the side patches folding into the panels.
    back_collar = [
        40.90 + 0.83 * _smoothstep(0.34 * back_width, back_medial, abs(x))
        + 0.24 * _smoothstep(back_medial - 1.4, back_medial, abs(x))
        for x in back_x
    ]
    bib_neckline = [
        40.08 + 0.32 * _smoothstep(0.15 * front_width, front_medial, abs(x))
        + 0.43 * _smoothstep(front_medial - 1.45, front_medial, abs(x))
        for x in front_x
    ]
    back_columns = panel_angles(back_x, back_collar, 0.0)
    front_columns = panel_angles(front_x, bib_neckline, math.pi)
    back_row = None
    front_row = None
    side_rows = None
    for height in (0.0, 0.027, *(i / 16 for i in range(1, 16)), 0.972, 1.0):
        relief = 0.56 + (cloth_relief - 0.56) * _smoothstep(0.0, 0.20, height)
        back_next = [radial_pair(a, hem_z + height * (z - hem_z), s, relief) for a, z, s in back_columns]
        front_next = [radial_pair(a, hem_z + height * (z - hem_z), s, relief) for a, z, s in front_columns]
        side_next = (
            side_row(front_next[0], back_next[0], height, -1, relief),
            side_row(front_next[-1], back_next[-1], height, 1, relief),
        )
        if back_row is not None:
            bridge(back_row, back_next)
            bridge(front_row, front_next)
            for previous, current in zip(side_rows, side_next):
                bridge(previous, current)
        back_row, front_row, side_rows = back_next, front_next, side_next

    # The section stations rotate the projection around the deltoid as the
    # bands cross the shoulder from the back panel to the raised front bib.
    stations = [
        # Keep the rear turn above the armhole edge as the band rolls forward.
        (8.02,  7.10, 42.54,  12.0),
        (8.46,  5.60, 43.25,  30.0),
        (8.74,  3.55, 43.64,  54.0),
        (9.01,  1.22, 43.83,  78.0),
        (9.19, -1.22, 43.79, 103.0),
        (9.21, -3.42, 43.46, 125.0),
        (8.98, -5.28, 42.96, 145.0),
        (8.43, -6.72, 42.27, 165.0),
        (7.99, -7.66, 41.55, 180.0),
    ]
    for side, previous, front_band in (
        (1, back_row[-band_count:], front_row[-band_count:]),
        (-1, list(reversed(back_row[:band_count])), list(reversed(front_row[:band_count]))),
    ):
        for center_x, y, z, angle in stations:
            # The chest turns with X. A narrower projected band there keeps
            # the width measured along the cloth consistent with the shoulder.
            width = shoulder_band_width - (shoulder_band_width - front_band_width) * _smoothstep(145.0, 180.0, angle)
            tilt = math.radians(angle)
            current = []
            for u in band_across:
                skin, normal = shoulder_hit(side * (center_x + (u - 0.5) * width), y, z, tilt)
                shoulder_roll = math.sin(tilt) ** 2
                edge_rounding = shoulder_roll * (0.10 + 0.20 * abs(2.0 * u - 1.0) ** 2)
                current.append(cloth_pair(skin, normal, cloth_relief - edge_rounding, shoulder_roll))
            bridge(previous, current)
            previous = current
        bridge(previous, front_band)

    # Close the rendered fabric against a layer embedded in the skin, all
    # around the hem, armhole, and the continuous front/back neckline.
    for edge in list(bm.edges):
        a, b = edge.verts
        if edge.is_boundary and a in inner_by_outer and b in inner_by_outer:
            bm.faces.new((b, a, inner_by_outer[a], inner_by_outer[b]))

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    vest_mesh = bpy.data.meshes.new("SM_Afei_BackVest_Mesh")
    bm.to_mesh(vest_mesh)
    bm.free()
    assign_smooth_shading(vest_mesh)

    return vest_mesh


def _hand_frame() -> Tuple[Vector, Matrix]:
    # Turn the thumb slightly inward. The palm edge stays visible in the hero view.
    rotation = Euler(tuple(map(math.radians, (-10.0, -13.5, -23.0))), "XYZ").to_matrix()
    return Vector((18.58, -2.44, 27.67)), rotation


def _bridge_rings(bm: bmesh.types.BMesh, previous, current) -> None:
    for j in range(len(previous)):
        k = (j + 1) % len(previous)
        bm.faces.new((previous[j], previous[k], current[k], current[j]))


def _build_open_hand(bm: bmesh.types.BMesh, wrist, side: int):
    """Graft the palm and all five digits as branches of one subdivision cage."""
    origin, rotation = _hand_frame()

    def new_vert(point):
        point = origin + rotation @ Vector(point)
        vert = bm.verts.new((side * point.x, point.y, point.z))
        hand.append(vert)
        return vert

    hand = list(wrist)
    count = len(wrist)
    # The distal ring transitions from an oval to four adjacent finger patches.
    # Indices -6..6 run along the back of the hand. 10..22 run along the palm.
    palm_sections = [
        (-1.12, 0.12, 3.40, 3.79, 0.01),
        (-2.56, 0.35, 3.64, 4.52, 0.04),
        (-3.82, 0.52, 3.36, 4.93, 0.12),
        (-5.03, 0.60, 2.76, 4.98, 0.30),
        (-6.03, 0.76, 1.96, 4.63, 1.00),
    ]
    thumb_top, thumb_bottom = 1, 4
    thumb_front, thumb_back = 21, 27
    rings = [wrist]
    for i, (z, x_center, thickness, width, squared) in enumerate(palm_sections):
        ring = []
        for j in range(count):
            theta = math.tau * j / count
            if j < 6 or j >= 26:
                u = j if j < 6 else j - 32
                patch_x, patch_y = 1.0, u / 6.0
            elif j < 10:
                patch_x, patch_y = (8.0 - j) / 2.0, 1.0
            elif j < 22:
                patch_x, patch_y = -1.0, (16.0 - j) / 6.0
            else:
                patch_x, patch_y = (j - 24.0) / 2.0, -1.0
            x = thickness * ((1.0 - squared) * math.cos(theta) + squared * patch_x)
            y = width * ((1.0 - squared) * math.sin(theta) + squared * patch_y)
            # Round the knuckle arc, cup the palm and keep the thumb pad full.
            across = y / width
            swell = math.sin(math.pi * (-z / 6.5))
            x -= (0.22 + 0.34 * squared) * across ** 2
            if x < 0.0:
                pad = math.exp(-((across + 0.57) / 0.43) ** 2)
                x += swell * (0.38 * (1.0 - across ** 2) - 0.63 * pad)
            x *= 1.0 - squared * 0.28 * across ** 4
            rise = squared * (0.32 * across ** 2 + 0.47 * max(0.0, across) ** 2)
            ring.append(new_vert((x_center + x, y, z + rise)))
        previous = rings[-1]
        for j in range(count):
            if thumb_top <= i < thumb_bottom and thumb_front <= j < thumb_back:
                continue
            k = (j + 1) % count
            bm.faces.new((previous[j], previous[k], ring[k], ring[j]))
        rings.append(ring)

    def digit(border, angles, stations, diameter, tip, axis_zero, root_depth=1.0):
        # Align cross sections to the curved digit, then close on a round cap.
        centers = [Vector(center) for center in stations]
        tip = Vector(tip)
        previous = border
        for i, center in enumerate(centers):
            toward_tip = centers[i + 1] if i + 1 < len(centers) else tip
            toward_root = centers[i - 1] if i else center
            tangent = toward_tip - toward_root
            tangent.normalize()
            axis = (axis_zero - tangent * axis_zero.dot(tangent)).normalized()
            across = axis.cross(tangent)
            radius = 0.5 * diameter
            if i == len(centers) - 2:
                radius *= 0.86
            elif i == len(centers) - 1:
                radius *= 0.52
            # Oval proximal sections carry the palm into each knuckle.
            depth = root_depth if i == 0 else 1.0
            current = [
                new_vert(center + radius * (depth * math.cos(a) * axis + math.sin(a) * across))
                for a in angles
            ]
            _bridge_rings(bm, previous, current)
            previous = current
        endpoint = new_vert(tip)
        for j in range(len(previous)):
            bm.faces.new((endpoint, previous[j], previous[(j + 1) % len(previous)]))

    tip_ring = rings[-1]
    seams = [list(reversed(tip_ring[22:27]))]
    for boundary in (-3, 0, 3):
        dorsal = tip_ring[boundary % count]
        volar = tip_ring[16 - boundary]
        # A common rounded web joins each pair of neighboring finger roots.
        seam = [dorsal]
        for u in (0.25, 0.50, 0.75):
            point = dorsal.co.lerp(volar.co, u)
            local = rotation.transposed() @ (Vector((side * point.x, point.y, point.z)) - origin)
            local.z -= 0.24 * math.sin(math.pi * u)
            seam.append(new_vert(local))
        seams.append([*seam, volar])
    seams.append(tip_ring[6:11])
    finger_angles = [
        math.radians(angle) for angle in
        (-45, -15, 15, 45, 67.5, 90, 112.5, 135, 165, 195, 225, 247.5, 270, 292.5)
    ]
    # Stagger the relaxed fingertips along an arc from index to little finger.
    finger_specs = [
        ((0.58, -3.98, -7.28), (-0.04, -4.12, -9.09), (-1.03, -4.17, -10.15), 2.60),
        ((0.97, -1.31, -7.54), ( 0.28, -1.38, -9.72), (-0.83, -1.39, -10.80), 2.67),
        ((0.84,  1.37, -7.42), ( 0.07,  1.42, -9.43), (-1.09,  1.44, -10.38), 2.64),
        ((0.32,  4.00, -6.89), (-0.48,  4.10, -8.49), (-1.58,  4.13,  -9.31), 2.48),
    ]
    for i, (knuckle, cap_base, tip, diameter) in enumerate(finger_specs):
        start = 3 * i - 6
        border = [
            *(tip_ring[j % count] for j in range(start, start + 3)),
            *seams[i + 1][:-1],
            *(tip_ring[j] for j in range(13 - start, 16 - start)),
            *list(reversed(seams[i]))[:-1],
        ]
        cap_start = Vector(cap_base)
        cap_end = Vector(tip)
        stations = [knuckle, cap_base, cap_start.lerp(cap_end, 0.46), cap_start.lerp(cap_end, 0.79)]
        digit(border, finger_angles, stations, diameter, tip, Vector((1.0, 0.0, 0.0)), root_depth=1.30)

    thumb = [
        *(rings[thumb_top][j] for j in range(24, thumb_back)),
        *(rings[i][thumb_back] for i in range(thumb_top, thumb_bottom)),
        *(rings[thumb_bottom][j] for j in range(thumb_back, thumb_front, -1)),
        *(rings[i][thumb_front] for i in range(thumb_bottom, thumb_top, -1)),
        *(rings[thumb_top][j] for j in range(thumb_front, 24)),
    ]
    thumb_angles = [
        math.radians(angle) for angle in
        (0, 15, 30, 45, 75, 105, 135, 150, 165, 180, 195, 210, 225, 255, 285, 315, 330, 345)
    ]
    digit(
        thumb, thumb_angles,
        [(-0.39, -5.38, -3.00), (-1.12, -6.28, -3.83),
         (-1.76, -6.49, -5.28), (-2.05, -6.48, -5.98), (-2.25, -6.45, -6.51)],
        3.36, (-2.39, -6.42, -6.86), Vector((0.0, 0.0, 1.0)),
    )
    return [vert for vert in hand if vert.link_edges]


def _arm_loft_rings(ring_segments: int) -> List[List[Vector]]:
    """Round the deltoid, soften the elbow and narrow the wrist before the palm."""
    arm_sections = [
        # Keep the first ring oblique at the shoulder graft, then unwind into the palm.
        ((11.96, -0.35, 38.48), 4.24, 4.31, -4.0, -44.0, -3.0, 0.71, 2.45),
        ((13.40, -0.50, 37.12), 4.17, 4.20, -5.0, -40.0, -3.0, 0.80, 1.62),
        ((14.80, -0.71, 35.58), 4.03, 4.04, -6.0, -34.0, -4.0, 0.91, 0.64),
        ((16.02, -1.04, 33.83), 3.93, 3.91, -8.0, -28.0, -5.0, 0.98, 0.17),
        ((17.24, -1.50, 31.94), 3.81, 3.78, -13.0, -19.0, -8.0, 1.00, 0.00),
        ((18.06, -2.09, 29.60), 3.45, 3.50, -18.0, -16.0, -9.0, 1.00, 0.00),
    ]
    arm_rings = []
    for center, radius_x, radius_y, yaw, pitch, roll, inner_scale, clearance in arm_sections:
        rotation = Euler(tuple(map(math.radians, (roll, pitch, yaw))), "XYZ").to_matrix()
        ring = []
        for j in range(ring_segments):
            angle = math.tau * j / ring_segments
            cosine = math.cos(angle)
            x = radius_x * cosine * (inner_scale if cosine < 0.0 else 1.0)
            point = Vector(center) + rotation @ Vector((x, radius_y * math.sin(angle), 0.0))
            # Ease the medial arcs outside the ribcage below the graft.
            point.x += clearance * max(0.0, -cosine)
            ring.append(point)
        arm_rings.append(ring)

    hand_origin, hand_rot = _hand_frame()
    wrist = []
    for j in range(ring_segments):
        angle = math.tau * j / ring_segments
        offset = Vector((3.18 * math.cos(angle), 3.35 * math.sin(angle), 0.0))
        wrist.append(hand_origin + hand_rot @ offset)
    arm_rings.append(wrist)
    return arm_rings


def _join_torso_arms(
    bm: bmesh.types.BMesh,
    torso_rings: List[List[bmesh.types.BMVert]],
    side_center: int,
    torso_segments: int,
) -> dict[str, list[bmesh.types.BMVert]]:
    """Bridge the torso side openings to both arms with shared quad edges."""
    bottom, top = SHOULDER_PATCH_ROWS
    front = side_center + SHOULDER_PATCH_HALF_WIDTH
    back = side_center - SHOULDER_PATCH_HALF_WIDTH
    # Start on the upper deltoid and sweep toward the back then around the axilla.
    border = [
        *((top, j) for j in range(side_center, back - 1, -1)),
        *((i, back) for i in range(top - 1, bottom - 1, -1)),
        *((bottom, j) for j in range(back + 1, front + 1)),
        *((i, front) for i in range(bottom + 1, top + 1)),
        *((top, j) for j in range(front - 1, side_center, -1)),
    ]
    bmesh.ops.delete(bm, geom=[vert for vert in bm.verts if not vert.link_edges], context="VERTS")
    arm_rings = _arm_loft_rings(len(border))
    hands = {}
    for side, side_name in ((1, "L"), (-1, "R")):
        previous = [torso_rings[i][(side * j) % torso_segments] for i, j in border]
        for ring in arm_rings:
            current = [bm.verts.new((side * point.x, point.y, point.z)) for point in ring]
            _bridge_rings(bm, previous, current)
            previous = current
        hands[side_name] = _build_open_hand(bm, previous, side)
    return hands


def _build_unified_branching_pants(mat_red: bpy.types.Material, col: bpy.types.Collection) -> bpy.types.Object:
    bm = bmesh.new()

    xs_base = [-11.8, -7.2, -2.70, 2.70, 7.2, 11.8]
    ys_base = [-7.0, 0.0, 7.1]

    pelvis_z_levels = [
        (15.5, 1.01, 0.99, -0.32),
        (20.0, 1.03, 1.02, -0.35),
        (24.0, 0.99, 0.98, -0.38),
        (27.8, 0.86, 0.85, -0.38),
    ]

    grid_verts = []
    for z_idx, (zv, sx, sy, y_off) in enumerate(pelvis_z_levels):
        layer = []
        for r_idx, yv in enumerate(ys_base):
            row = []
            for c_idx, xv in enumerate(xs_base):
                nx = xv / 11.8
                ny = yv / 7.1
                r_corr = 1.0 / math.sqrt(max(1.0, 0.50 * (nx * nx) * (ny * ny) + 0.86))
                px = xv * sx * r_corr
                py = y_off + yv * sy * r_corr
                crotch_lift = 1.40 if (z_idx == 0 and c_idx in (2, 3)) else 0.0
                row.append(bm.verts.new((px, py, zv + crotch_lift)))
            layer.append(row)
        grid_verts.append(layer)

    top = grid_verts[-1]
    for r in range(2):
        for c in range(5):
            bm.faces.new((top[r][c], top[r][c + 1], top[r + 1][c + 1], top[r + 1][c]))

    for zi in range(len(pelvis_z_levels) - 1):
        g0, g1 = grid_verts[zi], grid_verts[zi + 1]
        for c in range(5):
            bm.faces.new((g0[0][c], g0[0][c + 1], g1[0][c + 1], g1[0][c]))
            bm.faces.new((g0[2][c + 1], g0[2][c], g1[2][c], g1[2][c + 1]))
        for r in range(2):
            bm.faces.new((g0[r + 1][0], g0[r][0], g1[r][0], g1[r + 1][0]))
            bm.faces.new((g0[r][5], g0[r + 1][5], g1[r + 1][5], g1[r][5]))

    bot = grid_verts[0]
    for r in range(2):
        bm.faces.new((bot[r + 1][2], bot[r + 1][3], bot[r][3], bot[r][2]))

    def build_leg_from_patch(cols_3: List[int], sign_x: float) -> None:
        c0, c1, c2 = cols_3[0], cols_3[1], cols_3[2]
        ring0 = [
            bot[0][c0], bot[0][c1], bot[0][c2],
            bot[1][c2], bot[2][c2],
            bot[2][c1], bot[2][c0],
            bot[1][c0],
        ]
        ring_dirs = [
            (-0.7071, -0.7071), (0.0, -1.0), (0.7071, -0.7071),
            (1.0, 0.0), (0.7071, 0.7071),
            (0.0, 1.0), (-0.7071, 0.7071),
            (-1.0, 0.0),
        ]
        # Start under the pelvis patch and taper the section as its center
        # shifts outward, so the outer edge runs continuously to the cuff.
        leg_levels = [
            (sign_x * 7.27, -0.34, 14.0, 5.25, 5.65),
            (sign_x * 7.57, -0.35, 11.8, 5.18, 5.47),
            (sign_x * 7.77, -0.35, 9.6, 5.03, 5.31),
            (sign_x * 7.91, -0.35, 7.6, 4.96, 5.21),
            (sign_x * 8.00, -0.35, 5.8, 4.85, 5.12),
        ]
        prev_ring = ring0
        for lx, ly, lz, rx, ry in leg_levels:
            new_ring = [bm.verts.new((lx + dx * rx, ly + dy * ry, lz)) for dx, dy in ring_dirs]
            for k in range(8):
                kn = (k + 1) % 8
                bm.faces.new((prev_ring[kn], prev_ring[k], new_ring[k], new_ring[kn]))
            prev_ring = new_ring

        center_v = bm.verts.new((sign_x * 8.00, -0.35, 5.6))
        bm.faces.new((prev_ring[0], prev_ring[7], center_v, prev_ring[1]))
        bm.faces.new((prev_ring[1], center_v, prev_ring[3], prev_ring[2]))
        bm.faces.new((prev_ring[3], center_v, prev_ring[5], prev_ring[4]))
        bm.faces.new((prev_ring[5], center_v, prev_ring[7], prev_ring[6]))

    build_leg_from_patch([3, 4, 5], sign_x=+1.0)
    build_leg_from_patch([0, 1, 2], sign_x=-1.0)

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    pants_mesh = bpy.data.meshes.new("SM_Afei_Pants_Mesh")
    bm.to_mesh(pants_mesh)
    bm.free()
    assign_smooth_shading(pants_mesh)

    pants_obj = bpy.data.objects.new("SM_Afei_Pants", pants_mesh)
    pants_obj.data.materials.append(mat_red)
    add_subsurf(pants_obj, levels=3, render_levels=3)
    link_exclusively(pants_obj, col)
    return pants_obj


def build_waist_pants_boots_soles(
    col: bpy.types.Collection,
    mat_red: bpy.types.Material,
    mat_black: bpy.types.Material,
) -> Tuple[List[bpy.types.Object], List[bpy.types.Object]]:
    """Loft rounded toes and blended boot cuffs over planar outsoles."""
    red_parts: List[bpy.types.Object] = []
    black_parts: List[bpy.types.Object] = []

    waist_slices = [
        (Vector((0.0, -0.64, 25.6)), 10.70, 8.30, 7.78),
        (Vector((0.0, -0.64, 26.3)), 11.35, 9.28, 8.22),
        (Vector((0.0, -0.64, 27.7)), 11.47, 9.44, 8.38),
        (Vector((0.0, -0.64, 28.9)), 11.36, 9.35, 8.24),
        (Vector((0.0, -0.64, 29.6)), 10.66, 8.35, 7.70),
    ]
    waist_mesh = _create_lofted_tube_mesh("SM_Afei_Waistband", waist_slices, n_seg=48, power_xy=1.00)
    waist_obj = bpy.data.objects.new("SM_Afei_Waistband", waist_mesh)
    waist_obj.data.materials.append(mat_red)
    add_subsurf(waist_obj, levels=2, render_levels=3)
    link_exclusively(waist_obj, col)
    red_parts.append(waist_obj)

    pants_obj = _build_unified_branching_pants(mat_red, col)
    red_parts.append(pants_obj)

    foot_pos = Vector((8.00, -0.35, 0.0))
    # The figure faces -Y, so +Z rotation points the positive-X toe outward.
    foot_rot = Euler((0.0, 0.0, math.radians(6.0)), "XYZ")

    # Keep the toe and heel over the contact footprint as the vamp rises into
    # the low collar. The last ring is buried in the trouser leg.
    boot_slices: List[Tuple[Vector, float, float, float]] = [
        (Vector((0.0, -2.46, 1.12)), 5.73, 9.53, 8.04),
        (Vector((0.0, -2.58, 1.79)), 6.02, 9.86, 8.35),
        (Vector((0.0, -2.50, 2.64)), 6.05, 9.96, 8.36),
        (Vector((0.0, -2.13, 3.48)), 5.98, 9.60, 8.10),
        (Vector((0.0, -1.30, 4.28)), 5.78, 8.45, 7.49),
        (Vector((0.0, -0.55, 5.13)), 5.53, 7.20, 6.79),
        (Vector((0.0, -0.14, 5.94)), 5.39, 6.24, 6.13),
        (Vector((0.0, -0.03, 6.61)), 5.35, 5.70, 5.64),
        (Vector((0.0, 0.00, 7.18)), 5.38, 5.51, 5.47),
        (Vector((0.0, 0.00, 7.69)), 5.32, 5.42, 5.39),
        (Vector((0.0, 0.00, 8.12)), 5.11, 5.29, 5.25),
        (Vector((0.0, 0.00, 8.35)), 4.79, 5.03, 4.99),
        (Vector((0.0, 0.00, 8.42)), 4.46, 4.62, 4.60),
    ]
    # Raise the forefoot dome while keeping the toe/sole contact ring in place.
    toe_lifts = (0.0, 0.0, 0.38, 0.67, 0.58, 0.22, 0.06) + (0.0,) * (len(boot_slices) - 7)

    boot_mesh_l = _create_lofted_tube_mesh(
        "SM_Afei_Boot_L", boot_slices, n_seg=48, front_lifts=toe_lifts,
    )
    boot_l = bpy.data.objects.new("SM_Afei_Boot_L", boot_mesh_l)
    boot_l.location = foot_pos
    boot_l.rotation_euler = foot_rot
    boot_l.data.materials.append(mat_red)
    add_subsurf(boot_l, levels=2, render_levels=3)
    link_exclusively(boot_l, col)
    boot_r = mirror_copy_object(boot_l, "SM_Afei_Boot_R", col)
    boot_r.data.materials.append(mat_red)
    red_parts.extend([boot_l, boot_r])

    bm_s = bmesh.new()
    n_sole = 48
    sole_layers = [
        (0.0000, 5.86, 9.65, 8.04),
        (0.2800, 6.04, 9.89, 8.29),
        (1.7200, 6.05, 9.92, 8.34),
        (2.0300, 5.86, 9.64, 8.06),
        (2.2700, 5.35, 8.71, 7.30),
    ]
    s_loops = []
    for z_val, rx, ry_f, ry_b in sole_layers:
        ring = []
        for j in range(n_sole):
            ang = 2.0 * math.pi * j / n_sole
            sa, ca = math.sin(ang), math.cos(ang)
            px = rx * sa
            py = -2.46 + (ry_b * ca if ca >= 0.0 else ry_f * ca)
            ring.append(bm_s.verts.new((px, py, z_val)))
        s_loops.append(ring)
    for i in range(len(s_loops) - 1):
        for j in range(n_sole):
            jn = (j + 1) % n_sole
            bm_s.faces.new((s_loops[i][j], s_loops[i][jn], s_loops[i + 1][jn], s_loops[i + 1][j]))
    f_bot = bm_s.faces.new(list(reversed(s_loops[0])))
    f_top = bm_s.faces.new(s_loops[-1])
    bmesh.ops.triangulate(bm_s, faces=[f_bot, f_top], quad_method="BEAUTY", ngon_method="BEAUTY")
    bmesh.ops.recalc_face_normals(bm_s, faces=list(bm_s.faces))
    sole_mesh_l = bpy.data.meshes.new("SM_Afei_Sole_L_Mesh")
    bm_s.to_mesh(sole_mesh_l)
    bm_s.free()
    assign_smooth_shading(sole_mesh_l)

    sole_l = bpy.data.objects.new("SM_Afei_Sole_L", sole_mesh_l)
    sole_l.location = foot_pos
    sole_l.rotation_euler = foot_rot
    sole_l.data.materials.append(mat_black)
    link_exclusively(sole_l, col)
    sole_r = mirror_copy_object(sole_l, "SM_Afei_Sole_R", col)
    sole_r.data.materials.append(mat_black)
    black_parts.extend([sole_l, sole_r])

    return red_parts, black_parts


def build_star_gift_base_and_socket_cutters(
    col_base: bpy.types.Collection,
    mat_base: bpy.types.Material,
    peg_xy_left: Tuple[float, float] = (10.45, -3.15),
    peg_radius: float = 2.20,
    peg_height: float = 4.00,
    clearance_radial: float = 0.20,
) -> Tuple[bpy.types.Object, List[bpy.types.Object]]:
    from mathutils.geometry import delaunay_2d_cdt

    bm = bmesh.new()
    n_seg = 96
    peg_segments = 36
    px, py = peg_xy_left
    peg_sides = (("L", px), ("R", -px))
    peg_centers = [Vector((sx, py)) for _, sx in peg_sides]
    star_cx, star_cy = 0.0, -23.2
    r_out, r_in = 4.6, 2.0

    def circle_xy(radius, count, cx=0.0, cy=0.0):
        for j in range(count):
            angle = math.tau * j / count
            yield cx + radius * math.sin(angle), cy + radius * math.cos(angle)

    def star_xy(scale):
        for j in range(10):
            angle = -math.pi / 2.0 + math.tau * j / 10
            radius = (r_out if j % 2 == 0 else r_in) * scale
            yield star_cx + radius * math.cos(angle), star_cy + radius * math.sin(angle)

    def triangulate_cap(rim, radius, z_val, *, deck=False):
        points = []
        constraints = []

        def add_outline(outline):
            start = len(points)
            points.extend(Vector(xy) for xy in outline)
            count = len(points) - start
            constraints.extend((start + j, start + (j + 1) % count) for j in range(count))

        add_outline((vert.co.x, vert.co.y) for vert in rim)
        if deck:
            # Align deck edges to the attachment profiles so Exact Boolean
            # need not cut the cap triangles at the peg and motif seams.
            for cx, cy in peg_centers:
                add_outline(circle_xy(peg_radius, peg_segments, cx, cy))
                for scale, divisor in ((1.23, 1), (1.60, 2), (2.00, 3)):
                    points.extend(Vector(xy) for xy in circle_xy(peg_radius * scale, peg_segments // divisor, cx, cy))
            add_outline(star_xy(1.0))

        # Coarsen the concentric support points towards the center.
        for fraction, count in ((0.92, 64), (0.83, 48), (0.68, 40), (0.54, 30), (0.39, 24), (0.25, 14), (0.12, 8)):
            for x, y in circle_xy(radius * fraction, count):
                if deck and (
                    any(math.hypot(x - cx, y - cy) < peg_radius * 2.15 for cx, cy in peg_centers)
                    or math.hypot(x - star_cx, y - star_cy) < r_out + 0.4
                ):
                    continue
                points.append(Vector((x, y)))
        points.append(Vector((0.0, 0.0)))

        coords, _, triangles, original_vertices, _, _ = delaunay_2d_cdt(points, constraints, [], 0, 1e-5)
        vertices = [
            rim[orig[0]] if orig and orig[0] < len(rim) else bm.verts.new((*co, z_val))
            for co, orig in zip(coords, original_vertices)
        ]
        for triangle in triangles:
            bm.faces.new(tuple(vertices[i] for i in triangle))

    disc_layers = [
        (0.0000, 33.70),
        (0.3000, 34.00),
        (3.8000, 34.00),
        (5.0000, 32.80),
        (5.0000, 30.40),
        (4.5500, 30.00),
        (4.5500, 28.80),
        (5.0000, 28.40),
    ]
    rings = [
        [bm.verts.new((*xy, z_val)) for xy in circle_xy(rad, n_seg)]
        for z_val, rad in disc_layers
    ]

    for i in range(len(rings) - 1):
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            bm.faces.new((rings[i][j], rings[i][jn], rings[i + 1][jn], rings[i + 1][j]))
    for index, is_deck in ((0, False), (-1, True)):
        z_val, radius = disc_layers[index]
        triangulate_cap(rings[index], radius, z_val, deck=is_deck)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    base_mesh = bpy.data.meshes.new("SM_Afei_StarBase_Disc_Mesh")
    bm.to_mesh(base_mesh)
    bm.free()
    assign_smooth_shading(base_mesh)
    base_disc = bpy.data.objects.new("SM_Afei_StarBase_Disc", base_mesh)
    base_disc.data.materials.append(mat_base)
    link_exclusively(base_disc, col_base)

    bm_star = bmesh.new()
    star_layers = [(4.20, 1.02), (5.00, 1.00), (5.55, 0.90)]
    s_rings = [[bm_star.verts.new((*xy, z_v)) for xy in star_xy(sc)] for z_v, sc in star_layers]
    for i in range(len(s_rings) - 1):
        for k in range(10):
            kn = (k + 1) % 10
            bm_star.faces.new((s_rings[i][k], s_rings[i][kn], s_rings[i + 1][kn], s_rings[i + 1][k]))
    sb = bm_star.verts.new((star_cx, star_cy, 4.20))
    st = bm_star.verts.new((star_cx, star_cy, 5.55))
    for k in range(10):
        kn = (k + 1) % 10
        bm_star.faces.new((sb, s_rings[0][kn], s_rings[0][k]))
        bm_star.faces.new((st, s_rings[-1][k], s_rings[-1][kn]))
    bmesh.ops.recalc_face_normals(bm_star, faces=list(bm_star.faces))
    star_m = bpy.data.meshes.new("SM_Afei_StarMotif_Mesh")
    bm_star.to_mesh(star_m)
    bm_star.free()
    star_obj = bpy.data.objects.new("SM_Afei_StarMotif", star_m)
    star_obj.data.materials.append(mat_base)
    link_exclusively(star_obj, col_base)

    peg_objs: List[bpy.types.Object] = [base_disc, star_obj]
    cutter_objs: List[bpy.types.Object] = []

    for side_name, sx in peg_sides:
        peg_layers = [
            (Vector((sx, py, 3.50)), peg_radius, peg_radius, peg_radius),
            (Vector((sx, py, 5.00)), peg_radius, peg_radius, peg_radius),
            (Vector((sx, py, 5.00 + peg_height - 0.45)), peg_radius, peg_radius, peg_radius),
            (Vector((sx, py, 5.00 + peg_height)), peg_radius - 0.45, peg_radius - 0.45, peg_radius - 0.45),
        ]
        pm = _create_lofted_tube_mesh(f"SM_Afei_BasePeg_{side_name}", peg_layers, n_seg=peg_segments)
        po = bpy.data.objects.new(f"SM_Afei_BasePeg_{side_name}", pm)
        po.data.materials.append(mat_base)
        link_exclusively(po, col_base)
        peg_objs.append(po)

        soc_r = peg_radius + clearance_radial
        soc_h = peg_height + 0.60
        cut_layers = [
            (Vector((sx, py, -1.20)), soc_r, soc_r, soc_r),
            (Vector((sx, py, 0.00)), soc_r, soc_r, soc_r),
            (Vector((sx, py, soc_h - 0.40)), soc_r, soc_r, soc_r),
            (Vector((sx, py, soc_h)), soc_r - 0.40, soc_r - 0.40, soc_r - 0.40),
        ]
        cm = _create_lofted_tube_mesh(f"CUT_Afei_PegSocket_{side_name}", cut_layers, n_seg=peg_segments)
        co = bpy.data.objects.new(f"CUT_Afei_PegSocket_{side_name}", cm)
        link_exclusively(co, col_base)
        cutter_objs.append(co)

    return base_disc, peg_objs + cutter_objs
