"""Render 4-view Beauty, 4-view Clay, Orthographic Front/Profile/Rear, and STL Roundtrip Clay sheets."""

from __future__ import annotations

import math
import os
import re
import sys

import bpy
from mathutils import Matrix, Vector

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from common_utils import (
    assign_smooth_shading,
    configure_cycles_metal,
    ensure_collection,
    get_or_create_principled_material,
    link_exclusively,
    reset_scene_mm,
    rgba_srgb,
    setup_studio_lighting,
)
from build_all_and_export import setup_reference_cameras

V2_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
MASTER_BLEND = os.path.join(V2_ROOT, "CH_Afei_v2_master.blend")
RENDERS_DIR = os.path.join(V2_ROOT, "renders")
ONEPIECE_STL = os.path.join(V2_ROOT, "exports", "CH_Afei_110mm_OnePiece_Watertight.stl")


def add_closeup_camera(
    name: str,
    collection: bpy.types.Collection,
    target: tuple[float, float, float],
    offset: Vector,
    width_mm: float,
) -> None:
    data = bpy.data.cameras.new(name)
    data.type = "ORTHO"
    data.ortho_scale = width_mm
    camera = bpy.data.objects.new(name, data)
    camera.location = Vector(target) + offset
    camera.rotation_euler = (-offset).to_track_quat("-Z", "Y").to_euler()
    link_exclusively(camera, collection)


def point_bounds(points: list[Vector]) -> tuple[Vector, Vector]:
    return (
        Vector(tuple(min(point[axis] for point in points) for axis in range(3))),
        Vector(tuple(max(point[axis] for point in points) for axis in range(3))),
    )


def evaluated_bounds(objects: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    """Return world-space bounds for framing parts after pose calibration."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = [obj.evaluated_get(depsgraph) for obj in objects]
    return point_bounds([obj.matrix_world @ Vector(corner) for obj in evaluated for corner in obj.bound_box])


def evaluated_hand_group(torso: bpy.types.Object, side: str) -> list[Vector]:
    """Locate the evaluated palm and digits on the continuous body mesh."""
    evaluated = torso.evaluated_get(bpy.context.evaluated_depsgraph_get())
    group = evaluated.vertex_groups.get(f"Hand_{side}") or evaluated.vertex_groups.get(f"Fist_{side}")
    if group is None:
        return []
    return [
        evaluated.matrix_world @ vertex.co
        for vertex in evaluated.data.vertices
        if any(weight.group == group.index and weight.weight > 0.5 for weight in vertex.groups)
    ]


def hand_camera_frame(points: list[Vector], offset: Vector) -> tuple[tuple[float, float, float], float]:
    """Center the wrist-to-fingertip bounds in the orthographic image plane."""
    rotation = (-offset).to_track_quat("-Z", "Y")
    inverse = rotation.inverted()
    minimum, maximum = point_bounds([inverse @ point for point in points])
    center = rotation @ ((minimum + maximum) * 0.5)
    extent = maximum - minimum
    return tuple(center), max(14.0, 1.43 * max(extent.x, extent.y))


def render_cam_set(
    scene: bpy.types.Scene,
    cams: list[tuple[str, str]],
    out_dir: str,
    res_x: int = 800,
    res_y: int = 800,
    samples: int = 64,
    transparent: bool = True,
    studio_lights: bpy.types.Collection | None = None,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = transparent
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    scene.cycles.samples = samples

    lights = {light: light.matrix_world.copy() for light in studio_lights.objects} if studio_lights else {}
    if lights:
        hero = bpy.data.objects["CAM_Q1_Front34"].location
        hero_azimuth = math.atan2(hero.y, hero.x)
    try:
        for cam_name, filename in cams:
            cam_obj = bpy.data.objects[cam_name]
            if lights:
                # Match the reference turntable's screen-space key and fill as the view orbits.
                position = cam_obj.location
                delta = math.atan2(position.y, position.x) - hero_azimuth
                rotation = Matrix.Rotation(delta, 4, "Z")
                for light, transform in lights.items():
                    light.matrix_world = rotation @ transform
            scene.camera = cam_obj
            scene.render.filepath = os.path.join(out_dir, filename)
            bpy.ops.render.render(write_still=True)
    finally:
        for light, transform in lights.items():
            light.matrix_world = transform


def main() -> None:
    gate_tag = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv and len(sys.argv) > sys.argv.index("--") + 1 else "gate1"
    gate_number = int(gate_tag[4:]) if re.fullmatch(r"gate[0-9]+", gate_tag) else 0
    open_hands = gate_number >= 25
    overalls_review = gate_number >= 18
    full_diagnostics = gate_number >= 17
    detailed_review = gate_number >= 15
    pure_ortho = gate_number >= 16
    if detailed_review and not os.path.isfile(ONEPIECE_STL):
        raise FileNotFoundError(f"Build the one-piece STL before rendering {gate_tag}: {ONEPIECE_STL}")
    out_dir = os.path.join(RENDERS_DIR, gate_tag)
    os.makedirs(out_dir, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=MASTER_BLEND)
    scene = bpy.context.scene
    figure_z_scale = scene.get("Afei_FigureZScale", 1.0)
    head_z_scale = scene.get("Afei_HeadZScale", figure_z_scale) if overalls_review else figure_z_scale
    head_z_offset = scene.get("Afei_HeadZOffset", 0.0) if overalls_review else 0.0
    shoulder_views = [
        ("CAM_Shoulders_Front", "shoulders_front.png", Vector((0.0, -260.0, 0.0))),
        ("CAM_Shoulders_Rear", "shoulders_rear.png", Vector((0.0, 260.0, 0.0))),
    ]
    shoulder_target = (0.0, 0.0, 37.5 * figure_z_scale)
    shoulder_width = 48.0
    fist_z = (24.7 if full_diagnostics else 23.0) * figure_z_scale
    fist_targets = {"R": (-17.5, -3.7, fist_z), "L": (17.5, -3.7, fist_z)}
    fist_width = 18.0
    hand_points: dict[str, list[Vector]] = {}
    if overalls_review:
        garment_prefixes = ("SM_Afei_BackVest", "SM_Afei_OverallsStrap_")
        garment = [obj for obj in scene.objects if obj.name.startswith(garment_prefixes)]
        minimum, maximum = evaluated_bounds(garment)
        shoulder_target = (0.0, 0.0, (minimum.z + maximum.z) * 0.5 - 2.0)
        shoulder_width = max(52.0, 2.15 * (maximum.x - minimum.x))
        torso = scene.objects.get("SM_Afei_Torso")
        for side in fist_targets:
            points = evaluated_hand_group(torso, side) if torso and torso.type == "MESH" else []
            if open_hands:
                if not points:
                    raise ValueError(f"Missing open hand framing vertices for side {side}")
                hand_points[side] = points
                continue
            digits = [
                obj for obj in scene.objects
                if obj.type == "MESH"
                and obj.name.startswith(("SM_Afei_Finger", "SM_Afei_Thumb_"))
                and obj.name.endswith(f"_{side}")
            ]
            if digits:
                minimum, maximum = evaluated_bounds(digits)
            elif points:
                minimum, maximum = point_bounds(points)
            else:
                continue
            fist_targets[side] = tuple((minimum + maximum) * 0.5)
        fist_width = 17.0
    configure_cycles_metal(scene, samples=48)
    # Use fast M-series CPU + OpenImageDenoise in headless CLI batch mode to avoid Metal shader compile stalls
    scene.cycles.device = "CPU"

    # Large shadow-catcher ground plane at Z=0.000 mm (4000mm avoids visible plane horizon border!)
    bpy.ops.mesh.primitive_plane_add(size=4000.0, location=(0.0, 0.0, 0.0))
    ground = bpy.context.active_object
    ground.name = "SM_ShadowCatcher"
    ground.is_shadow_catcher = True

    persp_cams = [
        ("CAM_Q1_Front34", "beauty_Q1.png"),
        ("CAM_Q2_Side34", "beauty_Q2.png"),
        ("CAM_Q3_Back34", "beauty_Q3.png"),
        ("CAM_Q4_Back", "beauty_Q4.png"),
    ]
    ortho_cams = [
        ("CAM_Ortho_Head_Front", "beauty_ortho_head_front.png"),
        ("CAM_Ortho_Head_Left", "beauty_ortho_head_left.png"),
        ("CAM_Ortho_Head_Right", "beauty_ortho_head_right.png"),
        ("CAM_Ortho_Head_Rear", "beauty_ortho_head_rear.png"),
        ("CAM_Ortho_Full_Front", "beauty_ortho_full_front.png"),
        ("CAM_Ortho_Full_Left", "beauty_ortho_full_left.png"),
        ("CAM_Ortho_Full_Rear", "beauty_ortho_full_rear.png"),
    ]

    studio_lights = bpy.data.collections["COL_Studio_Lights"]
    render_cam_set(scene, persp_cams, out_dir, res_x=760, res_y=760, samples=72, studio_lights=studio_lights)
    if pure_ortho:
        ortho_cams.append(("CAM_Ortho_Full_Right", "beauty_ortho_full_right.png"))
        ground.hide_render = True
    render_cam_set(scene, ortho_cams, out_dir, res_x=720, res_y=720, samples=64, studio_lights=studio_lights)
    ground.hide_render = False

    # Clay override renders (untextured matte sculptor clay showing raw SubD continuity & 3D relief!)
    clay_mat = bpy.data.materials.get("M_Review_Clay") or get_or_create_principled_material(
        "M_Review_Clay", rgba_srgb(196, 194, 190), roughness=0.52, specular_ior_level=0.32
    )
    view_layer = bpy.context.view_layer
    view_layer.material_override = clay_mat

    clay_persp = [(c, fn.replace("beauty_", "clay_")) for c, fn in persp_cams]
    clay_ortho = [
        ("CAM_Ortho_Head_Front", "clay_ortho_head_front.png"),
        ("CAM_Ortho_Head_Left", "clay_ortho_head_left.png"),
        ("CAM_Ortho_Head_Rear", "clay_ortho_head_rear.png"),
        ("CAM_Ortho_Full_Front", "clay_ortho_full_front.png"),
    ]
    if full_diagnostics:
        for name, filename, offset in shoulder_views:
            add_closeup_camera(name, scene.collection, shoulder_target, offset, shoulder_width)
            clay_ortho.append((name, f"clay_{filename}"))
    render_cam_set(scene, clay_persp + clay_ortho, out_dir, res_x=720, res_y=720, samples=56, studio_lights=studio_lights)
    if detailed_review:
        add_closeup_camera(
            "CAM_Open_Orbit", scene.collection, (13.0, -20.0, 62.0 * head_z_scale + head_z_offset),
            Vector((105.0, -238.0, 16.0)), 29.0,
        )
        # Remove the eye assembly in this transient view so the underlying recess and lids can be inspected.
        prefixes = ("SM_Afei_EyeWhite_", "SM_Afei_Iris_", "SM_Afei_Highlight", "SM_Afei_Eyelash_")
        eye_parts = {obj: obj.hide_render for obj in scene.objects if obj.name.startswith(prefixes)}
        try:
            for obj in eye_parts:
                obj.hide_render = True
            render_cam_set(
                scene, [("CAM_Open_Orbit", "clay_open_orbit.png")], out_dir,
                res_x=720, res_y=720, samples=56, studio_lights=studio_lights,
            )
        finally:
            for obj, hide_render in eye_parts.items():
                obj.hide_render = hide_render
    view_layer.material_override = None

    # Roundtrip STL Clay Verification in a blank Blender scene!
    if os.path.exists(ONEPIECE_STL):
        scene2 = reset_scene_mm()
        configure_cycles_metal(scene2, samples=48)
        scene2.cycles.device = "CPU"
        col_lgt = ensure_collection("COL_Lights")
        col_cam = ensure_collection("COL_Cams")
        setup_studio_lighting(scene2, col_lgt)
        setup_reference_cameras(col_cam)

        q1, q2, q3 = (
            bpy.data.objects[name].rotation_euler.to_matrix() @ Vector((0.0, 0.0, 260.0))
            for name in ("CAM_Q1_Front34", "CAM_Q2_Side34", "CAM_Q3_Back34")
        )
        smile_target = (0.0, -22.0, 51.5 * head_z_scale + head_z_offset)
        macro_views = [
            ("CAM_STL_Face_Macro", "stl_clay_face_macro.png", smile_target, Vector((-56.0, -260.0, 10.0)), 29.0),
            ("CAM_STL_Smile_Side", "stl_clay_smile_side.png", smile_target, q2, 29.0),
        ]
        if detailed_review:
            macro_views.append((
                "CAM_STL_Eye_Ear", "stl_clay_eye_ear_Q2.png",
                (20.0, -10.0, 60.0 * head_z_scale + head_z_offset), q2, 46.0,
            ))
            # An inward-turned thumb reveals the near hand in Q1.
            q1_side = "L" if open_hands and gate_number < 28 else "R"
            for view, side, offset in (("Q1", q1_side, q1), ("Q2", "L", q2), ("Q3", "L", q3)):
                target, width = (
                    hand_camera_frame(hand_points[side], offset) if open_hands else (fist_targets[side], fist_width)
                )
                macro_views.append((f"CAM_STL_Hand_{view}", f"stl_clay_fist_{view}.png", target, offset, width))
        if full_diagnostics:
            macro_views.extend(
                (name, f"stl_clay_{filename}", shoulder_target, offset, shoulder_width)
                for name, filename, offset in shoulder_views
            )
        for name, _, target, offset, width_mm in macro_views:
            add_closeup_camera(name, col_cam, target, offset, width_mm)

        bpy.ops.wm.stl_import(filepath=ONEPIECE_STL)
        stl_obj = bpy.context.selected_objects[0]
        # Smooth display normals make the form legible without modifying any imported triangles.
        # The strict print audit supplies an independent flat-normal roundtrip sheet.
        assign_smooth_shading(stl_obj.data)
        stl_clay = get_or_create_principled_material(
            "M_STL_Clay", rgba_srgb(194, 196, 200), roughness=0.50, specular_ior_level=0.34
        )
        stl_obj.data.materials.append(stl_clay)

        bpy.ops.mesh.primitive_plane_add(size=4000.0, location=(0.0, 0.0, 0.0))
        gc = bpy.context.active_object
        gc.is_shadow_catcher = True

        stl_cams = [
            ("CAM_Q1_Front34", "stl_clay_Q1.png"),
            ("CAM_Q2_Side34", "stl_clay_Q2.png"),
            ("CAM_Q3_Back34", "stl_clay_Q3.png"),
            ("CAM_Q4_Back", "stl_clay_Q4.png"),
            ("CAM_Ortho_Head_Front", "stl_clay_ortho_front.png"),
            ("CAM_Ortho_Head_Left", "stl_clay_ortho_head_left.png"),
        ]
        stl_full_ortho = [
            ("CAM_Ortho_Full_Left", "stl_clay_ortho_profile.png"),
            ("CAM_Ortho_Full_Rear", "stl_clay_ortho_rear.png"),
        ]
        if not full_diagnostics:
            stl_cams.extend(stl_full_ortho)
        stl_cams.extend((name, filename) for name, filename, _, _, _ in macro_views)
        render_cam_set(scene2, stl_cams, out_dir, res_x=720, res_y=720, samples=56, studio_lights=col_lgt)
        if pure_ortho:
            gc.hide_render = True
            stl_pure_cams = [("CAM_Ortho_Head_Right", "stl_clay_ortho_head_right.png")]
            if full_diagnostics:
                stl_pure_cams.extend(stl_full_ortho + [
                    ("CAM_Ortho_Full_Front", "stl_clay_ortho_full_front.png"),
                    ("CAM_Ortho_Full_Right", "stl_clay_ortho_full_right.png"),
                ])
            render_cam_set(
                scene2, stl_pure_cams,
                out_dir, res_x=720, res_y=720, samples=56, studio_lights=col_lgt,
            )


if __name__ == "__main__":
    main()
