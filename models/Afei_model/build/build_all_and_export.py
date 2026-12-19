"""Master assembly, 110.0mm height & CoM calibration, and watertight STL/3MF/OBJ exporter for CH_Afei_v2."""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Dict, List, Tuple

import bmesh
import bpy
from mathutils import Vector

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from body_builder import (
    build_star_gift_base_and_socket_cutters,
    build_torso_and_back_vest,
    build_waist_pants_boots_soles,
)
from common_utils import (
    PALETTE_SRGB_HEX,
    build_palette_materials,
    clean_manifold_bmesh,
    compute_com_and_support,
    configure_cycles_metal,
    ensure_collection,
    exact_boolean_union_many,
    export_3mf_multicolor,
    link_exclusively,
    reset_scene_mm,
    setup_studio_lighting,
)
from head_builder import (
    EYE_CENTER,
    build_ears_subd,
    build_facial_relief,
    build_hair_crest_bezier,
    build_head_subd,
)

V2_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
EXPORTS_DIR = os.path.join(V2_ROOT, "exports")
PEGGED_DIR = os.path.join(EXPORTS_DIR, "CH_Afei_110mm_Pegged_With_StarBase")
MASTER_BLEND = os.path.join(V2_ROOT, "CH_Afei_v2_master.blend")
TARGET_HEIGHT_MM = 110.0
MIN_TIPPING_MARGIN_MM = 4.5
HEAD_STANCE_LIFT_MM = 0.60
HEAD_HEIGHT_FRACTION = 0.560
# Preserve the approved head profile as a single assembly, including the crest.
ORIGINAL_HEAD_HEIGHT_FRACTION = 0.611
# Normalize the previous body uniformly to keep the 110 mm figure height.
BODY_RESCALE = (1.0 - HEAD_HEIGHT_FRACTION) / (1.0 - 0.576)
BODY_XY_SCALE = (1.21 * BODY_RESCALE, 1.20 * BODY_RESCALE)


def setup_reference_cameras(col_cams: bpy.types.Collection) -> None:
    """
    Create calibrated perspective cameras matching r9-004 (Q1..Q4) + Orthographic Front/Side/Rear cameras.
    Framing distance 252 mm matches r9-004's ~88% subject vertical fill!
    """
    target = Vector((0.0, 0.0, 54.8))
    persp_specs = [
        ("CAM_Q1_Front34", -31.5, 11.5, 252.0, 72.0),
        ("CAM_Q2_Side34", 66.5, 8.8, 252.0, 72.0),
        ("CAM_Q3_Back34", 118.0, 8.2, 252.0, 72.0),
        ("CAM_Q4_Back", -149.0, 8.5, 252.0, 72.0),
    ]
    for cname, az_deg, el_deg, dist, lens in persp_specs:
        cdata = bpy.data.cameras.new(cname)
        cdata.type = "PERSP"
        cdata.lens = lens
        cdata.sensor_width = 36.0
        cdata.clip_start = 5.0
        cdata.clip_end = 2000.0
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        cx = dist * math.cos(el) * math.sin(az)
        cy = -dist * math.cos(el) * math.cos(az)
        cz = target.z + dist * math.sin(el)
        cobj = bpy.data.objects.new(cname, cdata)
        cobj.location = Vector((cx, cy, cz))
        cobj.rotation_euler = (target - cobj.location).to_track_quat("-Z", "Y").to_euler()
        link_exclusively(cobj, col_cams)

    # Orthographic head-focused cameras matching generated-head-019/front-rear-profiles.png & rear-crest-corrected.png
    head_target = Vector((0.0, 0.0, 71.8))
    ortho_specs = [
        ("CAM_Ortho_Head_Front", 0.0, 0.0, 260.0, 86.0),
        ("CAM_Ortho_Head_Left", 90.0, 0.0, 260.0, 86.0),
        ("CAM_Ortho_Head_Right", -90.0, 0.0, 260.0, 86.0),
        ("CAM_Ortho_Head_Rear", 180.0, 0.0, 260.0, 86.0),
        # Also full-body orthographic views!
        ("CAM_Ortho_Full_Front", 0.0, 0.0, 260.0, 126.0),
        ("CAM_Ortho_Full_Left", 90.0, 0.0, 260.0, 126.0),
        ("CAM_Ortho_Full_Rear", 180.0, 0.0, 260.0, 126.0),
        ("CAM_Ortho_Full_Right", 270.0, 0.0, 260.0, 126.0),
    ]
    for cname, az_deg, el_deg, dist, oscale in ortho_specs:
        tgt = head_target if "Head" in cname else target
        cdata = bpy.data.cameras.new(cname)
        cdata.type = "ORTHO"
        cdata.ortho_scale = oscale
        cdata.clip_start = 5.0
        cdata.clip_end = 2000.0
        az = math.radians(az_deg)
        cx = dist * math.sin(az)
        cy = -dist * math.cos(az)
        cz = tgt.z
        cobj = bpy.data.objects.new(cname, cdata)
        cobj.location = Vector((cx, cy, cz))
        cobj.rotation_euler = (tgt - cobj.location).to_track_quat("-Z", "Y").to_euler()
        link_exclusively(cobj, col_cams)

    bpy.context.scene.camera = bpy.data.objects["CAM_Q1_Front34"]


def evaluated_z_bounds(objs: List[bpy.types.Object]) -> Tuple[float, float]:
    """Measure the vertical extent after subdivision and displacement."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    z_min = math.inf
    z_max = -math.inf
    for obj in objs:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            world = evaluated.matrix_world
            for vertex in mesh.vertices:
                z = (world @ vertex.co).z
                z_min = min(z_min, z)
                z_max = max(z_max, z)
        finally:
            evaluated.to_mesh_clear()
    return z_min, z_max


def calibrate_stance(
    scene: bpy.types.Scene,
    col: bpy.types.Collection,
    skull: bpy.types.Object,
    crest: List[bpy.types.Object],
    head_parts: List[bpy.types.Object],
    body_parts: List[bpy.types.Object],
) -> Dict[str, float | tuple[float, float]]:
    """Fit the two assemblies between the flat soles and the 110 mm crest peak."""
    bpy.context.view_layer.update()
    raw_chin, raw_crown = evaluated_z_bounds([skull])
    _, raw_peak = evaluated_z_bounds(crest)
    chin_z = TARGET_HEIGHT_MM * (1.0 - HEAD_HEIGHT_FRACTION)
    body_scale = chin_z / (raw_chin + HEAD_STANCE_LIFT_MM)
    head_scale = (TARGET_HEIGHT_MM - chin_z) / (raw_peak - raw_chin)
    head_xy = HEAD_HEIGHT_FRACTION / ORIGINAL_HEAD_HEIGHT_FRACTION
    head_offset = chin_z - head_scale * raw_chin
    eye_center_z = EYE_CENTER[1] * head_scale + head_offset
    crown_z = raw_crown * head_scale + head_offset

    # Keep the facial relief, its displacement coordinates, and its inlays
    # registered under the same transform as the head.
    for name, parts, scale, offset in (
        ("EMP_Afei_BodyCalibration", body_parts, (*BODY_XY_SCALE, body_scale), 0.0),
        ("EMP_Afei_HeadCalibration", head_parts, (head_xy, head_xy, head_scale), head_offset),
    ):
        root = bpy.data.objects.new(name, None)
        root.scale = scale
        root.location.z = offset
        root.empty_display_size = 1.0
        link_exclusively(root, col)
        for obj in parts:
            obj.parent = root

    scene["Afei_FigureZScale"] = body_scale
    scene["Afei_HeadZScale"] = head_scale
    scene["Afei_HeadZOffset"] = head_offset
    return {
        "raw_peak_z_mm": raw_peak,
        "body_xy_scale": BODY_XY_SCALE,
        "body_z_scale": body_scale,
        "head_xy_scale": head_xy,
        "head_z_scale": head_scale,
        "head_z_offset_mm": head_offset,
        "head_lift_relative_to_body_mm": HEAD_STANCE_LIFT_MM * body_scale,
        "chin_z_mm": chin_z,
        "head_to_total_height_ratio": HEAD_HEIGHT_FRACTION,
        "skull_crown_z_mm": crown_z,
        "eye_center_z_mm": eye_center_z,
        "skull_above_eye_height_fraction": (crown_z - eye_center_z) / (crown_z - chin_z),
        "crest_peak_z_mm": TARGET_HEIGHT_MM,
        "crest_prominence_mm": (raw_peak - raw_crown) * head_scale,
    }


def export_selected_stl(objs: List[bpy.types.Object], filepath: str) -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.hide_set(False)
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.wm.stl_export(
        filepath=filepath,
        export_selected_objects=True,
        global_scale=1.0,
        use_scene_unit=False,
        apply_modifiers=True,
        forward_axis="Y",
        up_axis="Z",
    )


def export_selected_obj(objs: List[bpy.types.Object], filepath: str) -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.hide_set(False)
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.wm.obj_export(
        filepath=filepath,
        export_selected_objects=True,
        global_scale=1.0,
        apply_modifiers=True,
        export_triangulated_mesh=True,
        export_materials=True,
        forward_axis="Y",
        up_axis="Z",
    )


def boolean_subtract_cutters(
    src_obj: bpy.types.Object, cutters: List[bpy.types.Object], out_name: str, col: bpy.types.Collection
) -> Tuple[bpy.types.Object, Dict[str, int | float]]:
    mesh_copy = src_obj.data.copy()
    mesh_copy.name = out_name + "_PreCutMesh"
    pegged = bpy.data.objects.new(out_name, mesh_copy)
    link_exclusively(pegged, col)

    for c in cutters:
        mod = pegged.modifiers.new(name="SocketSubtract", type="BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.solver = "EXACT"
        mod.operand_type = "OBJECT"
        mod.object = c
        mod.use_self = False
        mod.use_hole_tolerant = False
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        eval_obj = pegged.evaluated_get(deps)
        step_mesh = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=False, depsgraph=deps)
        pegged.modifiers.clear()
        old_m = pegged.data
        pegged.data = step_mesh
        bpy.data.meshes.remove(old_m, do_unlink=True)

    final_mesh = pegged.data
    final_mesh.name = out_name + "_Mesh"
    bm = bmesh.new()
    bm.from_mesh(final_mesh)
    for v in bm.verts:
        if abs(v.co.z) < 1e-3:
            v.co.z = 0.0
    stats = clean_manifold_bmesh(bm)
    bm.to_mesh(final_mesh)
    bm.free()
    return pegged, stats


def require_clean_export(name: str, stats: Dict[str, int | float]) -> None:
    defect_keys = (
        "non_manifold_edges", "non_contiguous_edges", "boundary_edges",
        "degenerate_faces", "sliver_faces",
    )
    defects = {key: stats[key] for key in defect_keys if stats[key]}
    if defects:
        raise ValueError(f"{name} has invalid geometry after STL cleanup: {defects}")


def require_figure_extrema(name: str, objs: List[bpy.types.Object]) -> None:
    """Check the exact millimeter coordinates that will be stored in the STL."""
    z_min = math.inf
    z_max = -math.inf
    for obj in objs:
        for vertex in obj.data.vertices:
            z = vertex.co.z
            z_min = min(z_min, z)
            z_max = max(z_max, z)
    if (z_min, z_max) != (0.0, TARGET_HEIGHT_MM):
        raise ValueError(f"{name} has Z extrema [{z_min}, {z_max}] mm")


def sole_contact_center(sole: bpy.types.Object) -> Tuple[float, float]:
    """Return the XY area centroid of the flat, triangulated contact patch."""
    sole.data.calc_loop_triangles()
    positions = [sole.matrix_world @ vertex.co for vertex in sole.data.vertices]
    weighted_center = Vector((0.0, 0.0, 0.0))
    contact_area = 0.0
    for triangle in sole.data.loop_triangles:
        a, b, c = (positions[index] for index in triangle.vertices)
        if max(abs(a.z), abs(b.z), abs(c.z)) > 1e-5:
            continue
        area = 0.5 * abs((b - a).cross(c - a).z)
        weighted_center += area * (a + b + c) / 3.0
        contact_area += area
    if contact_area <= 0.0:
        raise ValueError(f"{sole.name} has no flat contact patch at Z = 0 mm")
    center = weighted_center / contact_area
    return round(center.x, 4), round(center.y, 4)


def frame_figurine(scene: bpy.types.Scene) -> None:
    """Open on the whole figure, with the same square crop as the review views."""
    scene.render.resolution_x = scene.render.resolution_y = 1200
    layout = bpy.data.screens.get("Layout")
    if layout is None:
        return
    for area in layout.areas:
        if area.type != "VIEW_3D":
            continue
        space = area.spaces.active
        space.overlay.show_extras = False
        space.overlay.show_floor = False
        space.overlay.show_axis_x = space.overlay.show_axis_y = False
        space.shading.color_type = "MATERIAL"
        view = space.region_3d
        view.view_rotation = scene.camera.rotation_euler.to_quaternion()
        view.view_location = (0.0, 0.0, TARGET_HEIGHT_MM * 0.5)
        view.view_distance = 145.0
        view.view_perspective = "ORTHO"


def main() -> None:
    os.makedirs(EXPORTS_DIR, exist_ok=True)
    os.makedirs(PEGGED_DIR, exist_ok=True)

    scene = reset_scene_mm()
    configure_cycles_metal(scene, samples=64)

    col_fig = ensure_collection("COL_Afei_Figurine")
    col_base = ensure_collection("COL_Afei_StarBase")
    col_lights = ensure_collection("COL_Studio_Lights")
    col_cams = ensure_collection("COL_Cameras")

    mats = build_palette_materials()
    setup_studio_lighting(scene, col_lights)
    setup_reference_cameras(col_cams)

    # Build the skull, crest and socketed facial assembly.
    head_obj, mouth_inlay, smile_cutters, bvh_skull = build_head_subd(col_fig, mats["Peach_Skin"])
    mouth_inlay.data.materials.append(mats["Mouth_Warm"])

    hair_objs = build_hair_crest_bezier(col_fig, mats["Scarlet_Red"])
    ear_objs = build_ears_subd(col_fig, mats["Peach_Skin"])
    facial_groups = build_facial_relief(col_fig, mats, bvh_skull)

    # Build the continuous torso, arms and open hands, clothing and flat contact soles.
    torso_obj, vest_obj = build_torso_and_back_vest(col_fig, mats["Peach_Skin"], mats["Scarlet_Red"])
    red_lower_objs, black_sole_objs = build_waist_pants_boots_soles(
        col_fig, mats["Scarlet_Red"], mats["Jet_Black"]
    )

    # Color groupings (closed watertight solids per color)
    color_groups: Dict[str, List[bpy.types.Object]] = {
        "Peach_Skin": [head_obj, torso_obj] + ear_objs,
        "Scarlet_Red": hair_objs + [vest_obj] + red_lower_objs,
        "Jet_Black": facial_groups["Jet_Black"] + black_sole_objs,
        "Pure_White": facial_groups["Pure_White"],
        "Cheek_Purple": facial_groups["Cheek_Purple"],
        "Mouth_Warm": [mouth_inlay],
    }

    head_parts = [head_obj, mouth_inlay] + hair_objs + ear_objs + smile_cutters
    for face_parts in facial_groups.values():
        head_parts.extend(face_parts)
    head_parts.extend(bpy.data.objects[name] for name in ("CV_Afei_HairSpine", "EMP_Afei_SmileCoords"))
    body_parts = [torso_obj, vest_obj] + red_lower_objs + black_sole_objs
    height_calibration = calibrate_stance(scene, col_fig, head_obj, hair_objs, head_parts, body_parts)
    bpy.context.view_layer.update()
    print(f"[Calibrate] {json.dumps(height_calibration)}")

    # Keep the previous peg spacing so the figure still seats on the same base.
    sole_x, sole_y = sole_contact_center(black_sole_objs[0])
    peg_xy_left = (round(sole_x / BODY_RESCALE, 4), round(sole_y / BODY_RESCALE, 4))
    peg_clearance_radial = 0.200
    _, base_and_cutters = build_star_gift_base_and_socket_cutters(
        col_base, mats["Star_Base"], peg_xy_left=peg_xy_left, peg_radius=2.20,
        peg_height=4.00, clearance_radial=peg_clearance_radial,
    )
    base_parts = [o for o in base_and_cutters if not o.name.startswith("CUT_")]
    socket_cutters = [o for o in base_and_cutters if o.name.startswith("CUT_")]

    # Hide StarBase collection in master scene render/viewport so beauty/clay renders show free-standing figurine
    for o in base_and_cutters:
        o.hide_render = True
        o.hide_viewport = True

    # Save clean Master .blend BEFORE generating temporary export boolean meshes!
    frame_figurine(scene)
    bpy.ops.wm.save_as_mainfile(filepath=MASTER_BLEND, compress=True)
    print(f"[Master] Saved clean parametric scene to {MASTER_BLEND}")

    # 5. Export Deliverable 3: Multicolor Closed Manifold Parts (.stl, .3mf, .obj)
    col_exp = ensure_collection("_COL_Exports")
    multicolor_fused: List[Tuple[str, str, bpy.types.Object]] = []
    multicolor_stats: Dict[str, object] = {}

    for cname, gobjs in color_groups.items():
        clamp_z0 = cname == "Jet_Black"
        fused_obj, st = exact_boolean_union_many(
            gobjs, f"CH_Afei_Color_{cname}", col_exp, clamp_sole_z0=clamp_z0,
            peak_z=TARGET_HEIGHT_MM if cname == "Scarlet_Red" else None,
        )
        require_clean_export(cname, st)
        fused_obj.data.materials.append(mats[cname])
        multicolor_fused.append((cname, PALETTE_SRGB_HEX[cname], fused_obj))
        multicolor_stats[cname] = st
        print(f"[Multicolor] {cname}: {st}")

    mc_objs = [t[2] for t in multicolor_fused]
    require_figure_extrema("CH_Afei_110mm_Multicolor_Parts", mc_objs)
    export_selected_stl(mc_objs, os.path.join(EXPORTS_DIR, "CH_Afei_110mm_Multicolor_Parts.stl"))
    export_selected_obj(mc_objs, os.path.join(EXPORTS_DIR, "CH_Afei_110mm_Multicolor_Parts.obj"))

    # Sclera under the iris, highlights above it. They share a base color
    # but must keep their own position in the 3MF component priority order.
    white_sources = facial_groups["Pure_White"]
    sclera, sclera_stats = exact_boolean_union_many(
        [obj for obj in white_sources if obj.name.startswith("SM_Afei_EyeWhite_")],
        "CH_Afei_Color_Pure_White_Sclera", col_exp,
    )
    highlights, highlights_stats = exact_boolean_union_many(
        [obj for obj in white_sources if obj.name.startswith("SM_Afei_Highlight")],
        "CH_Afei_Color_Pure_White_Highlights", col_exp,
    )
    require_clean_export(sclera.name, sclera_stats)
    require_clean_export(highlights.name, highlights_stats)
    skin_part, red_part, black_part, _, purple_part, mouth_part = multicolor_fused
    white_hex = PALETTE_SRGB_HEX["Pure_White"]
    export_3mf_multicolor(
        os.path.join(EXPORTS_DIR, "CH_Afei_110mm_Multicolor_Parts.3mf"),
        [
            skin_part, red_part, ("Pure_White", white_hex, sclera),
            black_part, ("Pure_White", white_hex, highlights), purple_part, mouth_part,
        ],
    )

    # The skin already carries the continuous smile bowl. The cosmetic inlay
    # intersects it for color registration and would leave a seam in a single-color print.
    print_solids = [obj for color, _, obj in multicolor_fused if color != "Mouth_Warm"]
    onepiece_obj, onepiece_stats = exact_boolean_union_many(
        print_solids, "CH_Afei_110mm_OnePiece_Watertight", col_exp, clamp_sole_z0=True,
        peak_z=TARGET_HEIGHT_MM, solver="MANIFOLD",
    )
    require_clean_export(onepiece_obj.name, onepiece_stats)
    require_figure_extrema(onepiece_obj.name, [onepiece_obj])
    com_report = compute_com_and_support(onepiece_obj)
    if com_report["min_tipping_margin_mm"] < MIN_TIPPING_MARGIN_MM:
        raise ValueError(f"Insufficient free-standing tipping margin: {com_report}")
    print(f"[OnePiece] Manifold: {onepiece_stats}")
    print(f"[OnePiece] CoM & Balance: {json.dumps(com_report, indent=2)}")

    export_selected_stl(
        [onepiece_obj], os.path.join(EXPORTS_DIR, "CH_Afei_110mm_OnePiece_Watertight.stl")
    )

    # 7. Export Deliverable 2: Pegged Variant + Detachable Star Gift Base
    for o in base_parts + socket_cutters:
        o.hide_viewport = False
    starbase_obj, starbase_stats = exact_boolean_union_many(
        base_parts, "CH_Afei_StarBase", col_exp, clamp_sole_z0=True
    )
    pegged_obj, pegged_stats = boolean_subtract_cutters(
        onepiece_obj, socket_cutters, "CH_Afei_110mm_Pegged", col_exp
    )
    require_clean_export(starbase_obj.name, starbase_stats)
    require_clean_export(pegged_obj.name, pegged_stats)
    require_figure_extrema(pegged_obj.name, [pegged_obj])
    print(f"[StarBase] Manifold: {starbase_stats}")
    print(f"[Pegged] Manifold: {pegged_stats}")

    export_selected_stl([starbase_obj], os.path.join(PEGGED_DIR, "CH_Afei_StarBase.stl"))
    export_selected_stl([pegged_obj], os.path.join(PEGGED_DIR, "CH_Afei_110mm_Pegged.stl"))

    metrics = {
        "height_calibration": height_calibration,
        "head_cage_vertices": len(head_obj.data.vertices),
        "onepiece_manifold": onepiece_stats,
        "onepiece_com_balance": com_report,
        "pegged_manifold": pegged_stats,
        "starbase_manifold": starbase_stats,
        "starbase_peg_fit": {
            "positive_x_center_mm": peg_xy_left,
            "nominal_radial_clearance_mm": peg_clearance_radial,
        },
        "multicolor_manifolds": multicolor_stats,
    }
    metrics_path = os.path.join(EXPORTS_DIR, "build_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Done] Wrote full export metrics to {metrics_path}")


if __name__ == "__main__":
    main()
