"""Common Blender 5.2 utilities, materials, lighting, manifold boolean, CoM, and 3MF export."""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
import zipfile
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector


# Reference-calibrated sRGB colors -> linear RGB for Standard view transform
def srgb_to_linear(c: float) -> float:
    c = max(0.0, min(1.0, c))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rgba_srgb(r255: float, g255: float, b255: float, a: float = 1.0) -> Tuple[float, float, float, float]:
    return (
        srgb_to_linear(r255 / 255.0),
        srgb_to_linear(g255 / 255.0),
        srgb_to_linear(b255 / 255.0),
        a,
    )


PALETTE_SRGB_HEX = {
    "Peach_Skin": "#F4AE92FF",
    "Scarlet_Red": "#D70508FF",
    "Jet_Black": "#111114FF",
    "Pure_White": "#FAFAFAFF",
    "Cheek_Purple": "#B84CA8FF",
    "Mouth_Warm": "#761C1EFF",
}


def reset_scene_mm() -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    # 1 Blender Unit = 1.0 mm directly for high-precision manifold booleans and 1:1 STL/3MF export
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 0.001
    scene.unit_settings.length_unit = "MILLIMETERS"

    # Standard view transform keeps saturated peach & scarlet faithful to r9-004
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    return scene


def configure_cycles_metal(scene: bpy.types.Scene, samples: int = 64) -> None:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences
    cprefs = prefs.addons["cycles"].preferences
    cprefs.compute_device_type = "METAL"
    cprefs.get_devices()
    for dev in cprefs.devices:
        # Enable ONLY Metal GPU on Apple Silicon (adding CPU slows renders ~2x)
        dev.use = dev.type == "METAL"
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 2
    scene.render.use_persistent_data = True


def ensure_collection(name: str, parent: Optional[bpy.types.Collection] = None) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        target_parent = parent if parent is not None else bpy.context.scene.collection
        target_parent.children.link(col)
    return col


def link_exclusively(obj: bpy.types.Object, col: bpy.types.Collection) -> None:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def get_or_create_principled_material(
    name: str,
    base_rgba: Tuple[float, float, float, float],
    roughness: float = 0.35,
    specular_ior_level: float = 0.5,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.12,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True

    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if out is None:
        out = nt.nodes.new("ShaderNodeOutputMaterial")
    if not any(l.from_node == bsdf and l.to_node == out for l in nt.links):
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bsdf.inputs["Base Color"].default_value = base_rgba
    bsdf.inputs["Roughness"].default_value = roughness
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular_ior_level
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    mat.diffuse_color = base_rgba
    return mat


def build_palette_materials() -> Dict[str, bpy.types.Material]:
    skin = get_or_create_principled_material(
        "M_Afei_Skin", rgba_srgb(244, 174, 146), roughness=0.46, specular_ior_level=0.42
    )
    skin_shader = next(node for node in skin.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    skin_shader.inputs["Subsurface Weight"].default_value = 0.09
    skin_shader.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.20)
    skin_shader.inputs["Subsurface Scale"].default_value = 1.8

    return {
        "Peach_Skin": skin,
        "Scarlet_Red": get_or_create_principled_material(
            "M_Afei_Red", rgba_srgb(215, 5, 8), roughness=0.31, specular_ior_level=0.08,
            coat_weight=0.14, coat_roughness=0.31,
        ),
        # Deep ink jet-black for irises, lashes, brows, and boot soles (low broad specular prevents grey washout!)
        "Jet_Black": get_or_create_principled_material(
            "M_Afei_Black", rgba_srgb(5, 5, 7), roughness=0.32, specular_ior_level=0.06, coat_weight=0.0
        ),
        # Pure glossy white for sclera & catchlights
        "Pure_White": get_or_create_principled_material(
            "M_Afei_White", rgba_srgb(252, 252, 254), roughness=0.15, specular_ior_level=0.52, coat_weight=0.18
        ),
        # Lavender-purple cheek crescents matching r9-004 [192, 81, 177]
        "Cheek_Purple": get_or_create_principled_material(
            "M_Afei_Purple", rgba_srgb(196, 82, 180), roughness=0.36, specular_ior_level=0.40
        ),
        # A deep warm rose tint follows the shallow smile recess.
        "Mouth_Warm": get_or_create_principled_material(
            "M_Afei_Mouth", rgba_srgb(118, 28, 30), roughness=0.52, specular_ior_level=0.08
        ),
        # Neutral bright sculptor inspection clay
        "Clay": get_or_create_principled_material(
            "M_Review_Clay", rgba_srgb(212, 210, 206), roughness=0.50, specular_ior_level=0.32
        ),
        # Gift StarBase warm pearl ivory
        "Star_Base": get_or_create_principled_material(
            "M_Afei_StarBase", rgba_srgb(238, 235, 228), roughness=0.36, specular_ior_level=0.42
        ),
    }


def setup_studio_lighting(scene: bpy.types.Scene, col_lights: bpy.types.Collection) -> None:
    world = bpy.data.worlds.get("AfeiStudioWorld") or bpy.data.worlds.new("AfeiStudioWorld")
    scene.world = world
    if bpy.app.version < (5, 0, 0):
        world.use_nodes = True
    nt = world.node_tree
    bg = next((n for n in nt.nodes if n.type == "BACKGROUND" and n.name != "Glossy Surround"), None)
    world_out = next((n for n in nt.nodes if n.type == "OUTPUT_WORLD"), None)
    if bg is not None:
        # Broader peach bounce reaches the chin and nape between the softboxes.
        bg.inputs["Color"].default_value = (1.0, 0.86, 0.81, 1.0)
        bg.inputs["Strength"].default_value = 0.35
    if bg is not None and world_out is not None:
        # Dark studio flags leave the softboxes as the main reflections in the crimson vinyl.
        glossy_bg = nt.nodes.get("Glossy Surround") or nt.nodes.new("ShaderNodeBackground")
        glossy_bg.name = "Glossy Surround"
        glossy_bg.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        glossy_bg.inputs["Strength"].default_value = 0.025
        ray = nt.nodes.get("Studio Ray Split") or nt.nodes.new("ShaderNodeLightPath")
        ray.name = "Studio Ray Split"
        mix = nt.nodes.get("Studio Surround Mix") or nt.nodes.new("ShaderNodeMixShader")
        mix.name = "Studio Surround Mix"
        nt.links.new(ray.outputs["Is Glossy Ray"], mix.inputs[0])
        nt.links.new(bg.outputs[0], mix.inputs[1])
        nt.links.new(glossy_bg.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], world_out.inputs["Surface"])

    lights_spec = [
        ("LGT_Key", (-70.0, -60.0, 195.0), (0.0, 0.0, 72.0), 442000.0, 300.0, (1.0, 0.99, 0.97), 0.10),
        # Keep the key's soft highlight footprint and raise its ratio to fill by 15%.
        ("LGT_Fill", (145.0, -125.0, 105.0), (0.0, 0.0, 61.0), 81500.0 / 1.15, 115.0, (1.0, 0.97, 0.96), 0.08),
        ("LGT_RimBack", (110.0, 163.0, 179.0), (0.0, 0.0, 74.0), 140000.0, 85.0, (1.0, 0.98, 0.96), 0.07),
    ]
    for lname, loc, tgt, power, size, color, specular in lights_spec:
        ldata = bpy.data.lights.new(name=lname, type="AREA")
        ldata.energy = power
        ldata.shape = "DISK"
        ldata.size = size
        ldata.color = color
        ldata.specular_factor = specular
        lobj = bpy.data.objects.new(lname, ldata)
        lobj.location = Vector(loc)
        direction = Vector(tgt) - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        link_exclusively(lobj, col_lights)


def assign_smooth_shading(mesh: bpy.types.Mesh) -> None:
    for p in mesh.polygons:
        p.use_smooth = True


def add_subsurf(obj: bpy.types.Object, levels: int = 3, render_levels: Optional[int] = None) -> bpy.types.Modifier:
    mod = obj.modifiers.new(name="Subsurf", type="SUBSURF")
    mod.levels = levels
    mod.render_levels = render_levels if render_levels is not None else levels
    mod.uv_smooth = "PRESERVE_BOUNDARIES"
    return mod


def mirror_copy_object(
    src: bpy.types.Object, new_name: str, col: bpy.types.Collection
) -> bpy.types.Object:
    """Create a strict X=0 mirrored right-side object with positive determinant and outward normals."""
    dst_mesh = src.data.copy()
    dst_mesh.name = new_name + "_Mesh"
    # Mirror mesh vertices directly in X and flip polygon winding so scale stays positive (+1, +1, +1)
    bm = bmesh.new()
    bm.from_mesh(dst_mesh)
    for v in bm.verts:
        v.co.x = -v.co.x
    bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
    bm.normal_update()
    bm.to_mesh(dst_mesh)
    bm.free()
    assign_smooth_shading(dst_mesh)

    dst = bpy.data.objects.new(new_name, dst_mesh)
    # Build transform explicitly from location/rotation_euler/scale (never rely on un-updated matrix_world!)
    src_mat = Matrix.LocRotScale(src.location, src.rotation_euler, src.scale)
    m_mirror = Matrix.Scale(-1.0, 4, Vector((1.0, 0.0, 0.0)))
    world_mirrored = m_mirror @ src_mat @ m_mirror
    loc, rot_q, scl = world_mirrored.decompose()
    dst.location = loc
    dst.rotation_euler = rot_q.to_euler("XYZ")
    dst.scale = scl

    for m in src.modifiers:
        nm = dst.modifiers.new(name=m.name, type=m.type)
        if m.type == "SUBSURF":
            nm.levels = m.levels
            nm.render_levels = m.render_levels
            nm.uv_smooth = m.uv_smooth
    link_exclusively(dst, col)
    return dst


def create_evaluated_mesh_object(
    src_obj: bpy.types.Object, name: str, depsgraph: bpy.types.Depsgraph, triangulate: bool = False
) -> bpy.types.Object:
    """Bake modifiers and world transform into a clean world-space mesh object."""
    eval_obj = src_obj.evaluated_get(depsgraph)
    mesh = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=True, depsgraph=depsgraph)
    mesh.name = name + "_Mesh"
    mesh.transform(src_obj.matrix_world)

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-4)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    if triangulate:
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    assign_smooth_shading(mesh)

    out = bpy.data.objects.new(name, mesh)
    return out


def _triangles_below_area(
    bm: bmesh.types.BMesh, limit: float,
) -> List[Tuple[bmesh.types.BMFace, float]]:
    """Measure float32 export coordinates in float64 to catch near-collinear faces."""
    bm.verts.index_update()
    points = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    faces = list(bm.faces)
    if not faces:
        return []
    indices = np.array([tuple(v.index for v in face.verts) for face in faces], dtype=np.int32)
    a, b, c = points[indices].transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) * 0.5
    return [(faces[i], float(areas[i])) for i in np.flatnonzero(areas < limit)]


def clean_manifold_bmesh(bm: bmesh.types.BMesh, merge_dist: float = 2e-4) -> Dict[str, int | float]:
    """Clean degenerate float32 STL slivers after Exact Boolean without creating duplicate-triangle folds."""
    sliver_area = 1e-7
    for _ in range(8):
        for v in bm.verts:
            v.co.x = float(np.float32(v.co.x))
            v.co.y = float(np.float32(v.co.y))
            v.co.z = float(np.float32(v.co.z))

        bmesh.ops.dissolve_degenerate(bm, dist=5e-4, edges=list(bm.edges))
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=merge_dist)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))

        # Remove any exact duplicate triangles (same 3 vertices) that would trigger STL importer removal
        bm.verts.index_update()
        seen_tris: Dict[Tuple[int, int, int], bmesh.types.BMFace] = {}
        dup_faces: List[bmesh.types.BMFace] = []
        for f in bm.faces:
            if len(f.verts) == 3:
                key = tuple(sorted(v.index for v in f.verts))
                if key in seen_tris:
                    dup_faces.append(f)
                    dup_faces.append(seen_tris[key])
                else:
                    seen_tris[key] = f
        if dup_faces:
            unique_dups = list({f for f in dup_faces if f.is_valid})
            bmesh.ops.delete(bm, geom=unique_dups, context="FACES_ONLY")
            bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=8)
            bmesh.ops.triangulate(bm, faces=list(bm.faces))

        # Safe collinear sliver cleanup:
        # 1) If shortest edge < 1.5e-3 mm, dissolve_degenerate on that short edge.
        # 2) If collinear cap triangle (A, B, C) has B along a long edge AC
        #    shared with (A, C, D), rotate that diagonal straight to B-D.
        short_degen_edges = set()
        long_slivers = []
        slivers = _triangles_below_area(bm, sliver_area)
        for f, _ in slivers:
            shortest = min(f.edges, key=lambda e: e.calc_length())
            if shortest.calc_length() < 1.5e-3:
                short_degen_edges.add(shortest)
            else:
                long_slivers.append(f)

        # Repair short slivers before switching longer diagonals. In the
        # per-face loop a long sliver could defer an entire batch of short ones.
        if short_degen_edges:
            bmesh.ops.dissolve_degenerate(bm, dist=1.6e-3, edges=list(short_degen_edges))
            bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])

        for f in long_slivers:
            if not f.is_valid or len(f.verts) != 3:
                continue
            longest = max(f.edges, key=lambda e: e.calc_length())
            if len(longest.link_faces) != 2:
                continue
            neighbor = next(face for face in longest.link_faces if face != f)
            if len(neighbor.verts) != 3:
                continue
            v_mid = next(v for v in f.verts if v not in longest.verts)
            v_opp = next(v for v in neighbor.verts if v not in longest.verts)
            if v_mid == v_opp or bm.edges.get((v_mid, v_opp)) is not None:
                continue
            # Local edge rotation keeps both triangles and avoids walking the
            # full export mesh for every individual sliver.
            bmesh.utils.edge_rotate(longest)

        if not slivers and not any(not e.is_manifold for e in bm.edges):
            break

    # Final float32 snap check
    for v in bm.verts:
        v.co.x = float(np.float32(v.co.x))
        v.co.y = float(np.float32(v.co.y))
        v.co.z = float(np.float32(v.co.z))

    # Delete any loose wire edges or isolated vertices
    loose_edges = [e for e in bm.edges if len(e.link_faces) == 0]
    if loose_edges:
        bmesh.ops.delete(bm, geom=loose_edges, context="EDGES")
    loose_verts = [v for v in bm.verts if len(v.link_faces) == 0]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    non_contig = sum(1 for e in bm.edges if e.is_manifold and not e.is_contiguous)
    boundary = sum(1 for e in bm.edges if e.is_boundary)
    slivers = _triangles_below_area(bm, sliver_area)
    degen = sum(area < 1e-8 for _, area in slivers)
    vol = bm.calc_volume(signed=True)
    return {
        "verts": len(bm.verts),
        "faces": len(bm.faces),
        "non_manifold_edges": non_manifold,
        "non_contiguous_edges": non_contig,
        "boundary_edges": boundary,
        "degenerate_faces": degen,
        "sliver_faces": len(slivers),
        "signed_volume_mm3": round(float(vol), 2),
    }


def exact_boolean_union_many(
    sources: Sequence[bpy.types.Object],
    out_name: str,
    col: bpy.types.Collection,
    clamp_sole_z0: bool = False,
    peak_z: float | None = None,
    *,
    solver: str = "EXACT",
) -> Tuple[bpy.types.Object, Dict[str, int | float]]:
    """Combine evaluated solids into a watertight mesh with sequential Boolean unions."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    temp_col = ensure_collection("_TMP_BOOL")
    baked_objs: List[bpy.types.Object] = []
    for i, src in enumerate(sources):
        bo = create_evaluated_mesh_object(src, f"_tmp_part_{i}", depsgraph, triangulate=True)
        temp_col.objects.link(bo)
        baked_objs.append(bo)

    def _mesh_vol(m: bpy.types.Mesh) -> float:
        bm_v = bmesh.new()
        bm_v.from_mesh(m)
        val = abs(float(bm_v.calc_volume(signed=True)))
        bm_v.free()
        return val

    # Retry with Exact self-intersection handling if a union unexpectedly drops volume.
    attempts = (("EXACT", False), ("EXACT", True))
    if solver == "MANIFOLD":
        attempts = ((solver, False), *attempts)
    base = baked_objs[0]
    for bo in baked_objs[1:]:
        v_prev = max(_mesh_vol(base.data), _mesh_vol(bo.data))
        step_mesh = None
        for method, try_self in attempts:
            mod = base.modifiers.new(name="ExactUnionStep", type="BOOLEAN")
            mod.operation = "UNION"
            mod.solver = method
            mod.operand_type = "OBJECT"
            mod.object = bo
            mod.use_self = try_self
            mod.use_hole_tolerant = False
            bpy.context.view_layer.update()
            deps_step = bpy.context.evaluated_depsgraph_get()
            eval_step = base.evaluated_get(deps_step)
            cand_mesh = bpy.data.meshes.new_from_object(eval_step, preserve_all_data_layers=False, depsgraph=deps_step)
            base.modifiers.clear()
            if _mesh_vol(cand_mesh) >= 0.96 * v_prev or try_self:
                step_mesh = cand_mesh
                break
            bpy.data.meshes.remove(cand_mesh, do_unlink=True)
        old_m = base.data
        base.data = step_mesh
        bpy.data.meshes.remove(old_m, do_unlink=True)

    out_mesh = base.data.copy()
    out_mesh.name = out_name + "_Mesh"

    bm = bmesh.new()
    bm.from_mesh(out_mesh)
    if clamp_sole_z0 or peak_z is not None:
        # Snap only float32 drift at the calibrated extrema.
        for v in bm.verts:
            if clamp_sole_z0 and abs(v.co.z) < 1e-3:
                v.co.z = 0.0
            if peak_z is not None and abs(v.co.z - peak_z) <= 2e-5:
                v.co.z = peak_z
    stats = clean_manifold_bmesh(bm)
    bm.to_mesh(out_mesh)
    bm.free()

    for bo in baked_objs:
        m = bo.data
        bpy.data.objects.remove(bo, do_unlink=True)
        bpy.data.meshes.remove(m, do_unlink=True)
    bpy.data.collections.remove(temp_col)

    out_obj = bpy.data.objects.new(out_name, out_mesh)
    link_exclusively(out_obj, col)
    return out_obj, stats


def compute_com_and_support(mesh_obj: bpy.types.Object) -> Dict[str, object]:
    """Compute exact 3D tetrahedral Center of Mass and 2D convex hull margin on Z<=0.08mm sole patch."""
    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bm.transform(mesh_obj.matrix_world)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))

    total_vol = 0.0
    weighted_com = Vector((0.0, 0.0, 0.0))
    zs = [v.co.z for v in bm.verts]
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]

    for f in bm.faces:
        v0, v1, v2 = f.verts[0].co, f.verts[1].co, f.verts[2].co
        vol6 = v0.dot(v1.cross(v2))
        vol = vol6 / 6.0
        total_vol += vol
        weighted_com += vol * ((v0 + v1 + v2) / 4.0)

    com = weighted_com / total_vol if abs(total_vol) > 1e-9 else Vector((0.0, 0.0, 0.0))

    sole_pts = [(v.co.x, v.co.y) for v in bm.verts if v.co.z <= 0.08]
    bm.free()

    # Monotone chain 2D convex hull
    pts = sorted(set((round(x, 4), round(y, 4)) for x, y in sole_pts))
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]

    min_signed_dist = -999.0
    if len(hull) >= 3:
        dists = []
        cx, cy = com.x, com.y
        for i in range(len(hull)):
            ax, ay = hull[i]
            bx, by = hull[(i + 1) % len(hull)]
            ex, ey = bx - ax, by - ay
            elen = math.hypot(ex, ey)
            if elen > 1e-9:
                # For CCW hull, inward signed distance is cross(A->B, A->C) / |AB|
                sd = (ex * (cy - ay) - ey * (cx - ax)) / elen
                dists.append(sd)
        min_signed_dist = min(dists) if dists else -999.0

    return {
        "bbox_min_mm": [round(min(xs), 3), round(min(ys), 3), round(min(zs), 4)],
        "bbox_max_mm": [round(max(xs), 3), round(max(ys), 3), round(max(zs), 4)],
        "height_mm": round(max(zs) - min(zs), 4),
        "volume_mm3": round(total_vol, 2),
        "com_mm": [round(com.x, 3), round(com.y, 3), round(com.z, 3)],
        "sole_contact_verts": len(sole_pts),
        "hull_vertices": len(hull),
        "min_tipping_margin_mm": round(min_signed_dist, 3),
    }


def export_3mf_multicolor(
    filepath: str,
    color_objects: Sequence[Tuple[str, str, bpy.types.Object]],
) -> None:
    """Write one registered 3MF assembly with separately assigned base materials."""
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        "</Relationships>"
    )

    ns = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    ET.register_namespace("", ns)
    model_el = ET.Element(f"{{{ns}}}model", {"unit": "millimeter", "xml:lang": "en-US"})
    resources_el = ET.SubElement(model_el, f"{{{ns}}}resources")
    basemats_el = ET.SubElement(resources_el, f"{{{ns}}}basematerials", {"id": "1"})
    build_el = ET.SubElement(model_el, f"{{{ns}}}build")

    material_indices: Dict[str, int] = {}
    for object_index, (color_name, hex_rgba, obj) in enumerate(color_objects):
        if color_name not in material_indices:
            material_indices[color_name] = len(material_indices)
            ET.SubElement(basemats_el, f"{{{ns}}}base", {"name": color_name, "displaycolor": hex_rgba})
        obj_id = str(object_index + 2)
        obj_el = ET.SubElement(
            resources_el,
            f"{{{ns}}}object",
            {
                "id": obj_id, "name": obj.name, "type": "model", "pid": "1",
                "pindex": str(material_indices[color_name]),
            },
        )
        mesh_el = ET.SubElement(obj_el, f"{{{ns}}}mesh")
        verts_el = ET.SubElement(mesh_el, f"{{{ns}}}vertices")
        tris_el = ET.SubElement(mesh_el, f"{{{ns}}}triangles")

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.transform(obj.matrix_world)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        for v in bm.verts:
            ET.SubElement(
                verts_el,
                f"{{{ns}}}vertex",
                {"x": f"{v.co.x:.5f}", "y": f"{v.co.y:.5f}", "z": f"{v.co.z:.5f}"},
            )
        for f in bm.faces:
            ET.SubElement(
                tris_el,
                f"{{{ns}}}triangle",
                {
                    "v1": str(f.verts[0].index),
                    "v2": str(f.verts[1].index),
                    "v3": str(f.verts[2].index),
                },
            )
        bm.free()
    # A build item could be repositioned independently by a consumer.
    # Components keep skin and inlays registered. In an overlap, the last
    # component has priority under the 3MF core components rule.
    assembly_id = str(len(color_objects) + 2)
    assembly_el = ET.SubElement(
        resources_el, f"{{{ns}}}object",
        {"id": assembly_id, "name": "CH_Afei_110mm", "type": "model"},
    )
    components_el = ET.SubElement(assembly_el, f"{{{ns}}}components")
    for object_index in range(len(color_objects)):
        ET.SubElement(components_el, f"{{{ns}}}component", {"objectid": str(object_index + 2)})
    ET.SubElement(build_el, f"{{{ns}}}item", {"objectid": assembly_id})

    xml_bytes = b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(model_el, encoding="utf-8")
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with zipfile.ZipFile(filepath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", xml_bytes)
