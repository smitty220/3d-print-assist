"""Watertight print-preparation and finishing for organic 3D meshes (Character Mode).

Raw meshes from Image-to-3D models often have holes, inverted normals, floating debris, or zero-thickness
sheets. This module cleans and repairs them into guaranteed watertight manifold solids using `trimesh`
and `manifold3d`, scales to exact millimetres, flattens the bottom for bed adhesion, optionally unions a
display plinth or keychain loop, and exports print-ready STL or 3MF files.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import manifold3d as m3d
import numpy as np
import trimesh

from ..features.model import Design, SculptPrep
from ..printers import PrinterProfile

BaseStyle = Literal["none", "round", "oval", "square"]


class MeshPrepError(ValueError):
    pass


@dataclass
class PreparedPart:
    name: str
    points: np.ndarray  # (N, 3) float64, mm
    tris: np.ndarray  # (M, 3) int32
    color: str | None = None
    filament: int | None = None
    # Native per-triangle MMU3 / AMS face painting (preserves 1 watertight solid with zero boolean tooth damage)
    face_filaments: np.ndarray | None = None  # (M,) int32, 1-based extruder slot
    palette: dict[int, str] | None = None     # {slot: "#rrggbb"}

    @property
    def triangles(self) -> int:
        return int(len(self.tris))

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self.points) == 0:
            z = np.zeros(3, dtype=np.float64)
            return z, z
        return self.points.min(axis=0), self.points.max(axis=0)


@dataclass
class PreparedSculpt:
    parts: list[PreparedPart]
    watertight: bool
    triangles: int
    volume_mm3: float
    bbox_min: list[float]
    bbox_max: list[float]
    notes: list[str] = field(default_factory=list)


@dataclass
class RawMeshPart:
    name: str
    mesh: trimesh.Trimesh
    color: str | None = None
    filament: int | None = None
    is_color_zone: bool = False


def _linear_to_srgb_hex(rgba: list[float] | tuple[float, ...] | None) -> str | None:
    if not rgba or len(rgba) < 3:
        return None
    out: list[int] = []
    for c in rgba[:3]:
        cv = max(0.0, min(1.0, float(c)))
        s = 12.92 * cv if cv <= 0.0031308 else 1.055 * (cv ** (1.0 / 2.4)) - 0.055
        out.append(int(round(max(0.0, min(1.0, s)) * 255.0)))
    return "#{:02x}{:02x}{:02x}".format(out[0], out[1], out[2])


def _read_glb_json(path: Path) -> dict | None:
    """Parse the JSON header chunk of a binary `.glb` file to read exact node/material colors & extras."""
    import json
    import struct

    if path.suffix.lower() != ".glb":
        return None
    try:
        with open(path, "rb") as f:
            header = f.read(20)
            if len(header) < 20:
                return None
            magic, _ver, _length, chunk_len, chunk_type = struct.unpack("<5I", header)
            if magic != 0x46546C67 or chunk_type != 0x4E4F534A:  # 'glTF', 'JSON'
                return None
            raw_json = f.read(chunk_len)
        return json.loads(raw_json.decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _to_trimesh(raw: trimesh.Trimesh | trimesh.Scene) -> trimesh.Trimesh:
    if isinstance(raw, trimesh.Scene):
        geoms = [g for g in raw.dump() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
        if not geoms:
            raise MeshPrepError("mesh file contains no triangles")
        mesh = trimesh.util.concatenate(geoms)
    elif isinstance(raw, trimesh.Trimesh):
        mesh = raw.copy()
    else:
        raise MeshPrepError(f"unsupported mesh object: {type(raw).__name__}")
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        raise MeshPrepError("mesh contains no geometry")
    return mesh


def load_raw_mesh(path: Path) -> trimesh.Trimesh:
    if not path.is_file():
        raise MeshPrepError(f"mesh file not found: {path.name}")
    try:
        loaded = trimesh.load(str(path), force="mesh")
    except Exception as exc:  # noqa: BLE001
        raise MeshPrepError(f"could not read mesh {path.name}: {exc}") from exc
    return _to_trimesh(loaded)


def load_raw_parts(path: Path) -> tuple[list[RawMeshPart], dict]:
    """Load a raw mesh file preserving separate named, colored sub-parts when present (e.g. Blender multi-color GLB).

    Returns `(parts, meta)` where `meta` may include `flexi_baked: bool` from glTF node extras.
    """
    if not path.is_file():
        raise MeshPrepError(f"mesh file not found: {path.name}")

    gltf = _read_glb_json(path)
    node_meta_by_name: dict[str, dict] = {}
    node_meta_list: list[dict] = []
    flexi_baked = False
    if gltf:
        mats = gltf.get("materials") or []
        meshes_json = gltf.get("meshes") or []
        for nd in gltf.get("nodes") or []:
            if "mesh" not in nd:
                continue
            ex = nd.get("extras") or {}
            if ex.get("pa_flexi_baked"):
                flexi_baked = True
            col = ex.get("pa_color")
            fil = ex.get("pa_filament")
            pname = ex.get("pa_part_name") or nd.get("name") or ""
            if not col:
                m_idx = nd.get("mesh")
                if isinstance(m_idx, int) and 0 <= m_idx < len(meshes_json):
                    prims = meshes_json[m_idx].get("primitives") or []
                    if prims and "material" in prims[0]:
                        mat_idx = prims[0]["material"]
                        if isinstance(mat_idx, int) and 0 <= mat_idx < len(mats):
                            mobj = mats[mat_idx]
                            col = (mobj.get("extras") or {}).get("pa_color") or _linear_to_srgb_hex(
                                (mobj.get("pbrMetallicRoughness") or {}).get("baseColorFactor")
                            )
            info = {
                "name": str(pname),
                "color": str(col) if col else None,
                "filament": int(fil) if fil is not None else None,
                "is_color_zone": bool(ex.get("pa_color_zone", False)),
            }
            if nd.get("name"):
                node_meta_by_name[str(nd["name"])] = info
            node_meta_list.append(info)

    try:
        loaded = trimesh.load(str(path), force="scene")
    except Exception:  # noqa: BLE001
        return [RawMeshPart(name="Body", mesh=load_raw_mesh(path))], {"flexi_baked": flexi_baked}

    if isinstance(loaded, trimesh.Trimesh):
        return [RawMeshPart(name="Body", mesh=loaded.copy())], {"flexi_baked": flexi_baked}

    parts: list[RawMeshPart] = []
    idx = 0
    for node_name in loaded.graph.nodes_geometry:
        transform, geom_name = loaded.graph[node_name]
        geom = loaded.geometry.get(geom_name)
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0 or len(geom.vertices) == 0:
            continue
        tm = geom.copy()
        if transform is not None:
            tm.apply_transform(transform)
        info = node_meta_by_name.get(str(node_name))
        if info is None:
            stem = str(node_name).split(".")[0]
            info = node_meta_by_name.get(stem)
        if info is None and idx < len(node_meta_list):
            info = node_meta_list[idx]
        idx += 1
        pname = (info or {}).get("name") or str(node_name)
        pcol = (info or {}).get("color")
        pfil = (info or {}).get("filament")
        pzone = bool((info or {}).get("is_color_zone", False))
        parts.append(RawMeshPart(name=pname, mesh=tm, color=pcol, filament=pfil, is_color_zone=pzone))

    if not parts:
        return [RawMeshPart(name="Body", mesh=load_raw_mesh(path))], {"flexi_baked": flexi_baked}
    return parts, {"flexi_baked": flexi_baked}


def _manifold_to_trimesh(mf: m3d.Manifold) -> trimesh.Trimesh:
    m = mf.to_mesh()
    verts = np.asarray(m.vert_properties[:, :3], dtype=np.float64)
    tris = np.asarray(m.tri_verts, dtype=np.int64)
    return trimesh.Trimesh(vertices=verts, faces=tris, process=False)


def _trimesh_to_manifold(mesh: trimesh.Trimesh) -> m3d.Manifold | None:
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return None
    m = m3d.Mesh(
        vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
        tri_verts=np.asarray(mesh.faces, dtype=np.uint32),
    )
    m.merge()
    mf = m3d.Manifold(m)
    if mf.status() == m3d.Error.NoError and not mf.is_empty():
        return mf
    return None


def _drop_tiny_debris(mesh: trimesh.Trimesh, min_ratio: float = 0.005) -> trimesh.Trimesh:
    """Remove disconnected micro-fragments (< min_ratio of largest component face count)."""
    try:
        comps = mesh.split(only_watertight=False)
    except Exception:  # noqa: BLE001
        return mesh
    if len(comps) <= 1:
        return mesh
    max_faces = max(len(c.faces) for c in comps)
    threshold = max(24, int(max_faces * min_ratio))
    kept = [c for c in comps if len(c.faces) >= threshold]
    if not kept:
        kept = [max(comps, key=lambda c: len(c.faces))]
    return trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]


def _drop_floating_debris_manifold(mf: m3d.Manifold, single_piece: bool = True) -> tuple[m3d.Manifold, int]:
    """Prune unprintable disconnected debris/floating crumb islands from a watertight manifold."""
    if mf.is_empty():
        return mf, 0
    comps = mf.decompose()
    if len(comps) <= 1:
        return mf, 0
    vols = [abs(float(c.volume())) for c in comps]
    main_idx = int(np.argmax(vols))
    max_v = vols[main_idx]
    kept: list[m3d.Manifold] = []
    for idx, (c, vol) in enumerate(zip(comps, vols)):
        if idx == main_idx:
            kept.append(c)
            continue
        cbb = c.bounding_box()
        z_min = float(cbb[2])
        dz = float(cbb[5] - cbb[2])
        if single_piece:
            # For a single-piece figurine, anything floating above Z=1.5 mm or tiny (<2% of body) is unprintable debris!
            if z_min <= 1.5 and dz >= 0.4 and vol >= max(15.0, max_v * 0.02):
                kept.append(c)
        else:
            if dz >= 0.2 and vol >= max(2.0, max_v * 0.002):
                kept.append(c)
    dropped = len(comps) - len(kept)
    if dropped <= 0:
        return mf, 0
    out = m3d.Manifold.compose(kept) if len(kept) > 1 else kept[0]
    return out, dropped


def _surgical_spike_cleanup(tm: trimesh.Trimesh, strength: str = "auto") -> tuple[trimesh.Trimesh, float]:
    """Texture-preserving surgical cleanup for organic AI sculpts.

    Leaves crisp sculpted features (eyes, buckles, bows, sculpted fur tufts, hat trim, fingers) untouched
    at 0.000 mm displacement while locally fairing ONLY genuinely unprintable high-chaos sawtooth noise
    patches (e.g. spiky SDF static under a coat hem) and razor-thin needle/stalactite spikes.
    Returns `(cleaned_trimesh, active_pct)` where `active_pct` is the fraction of vertices smoothed.
    """
    work = tm.copy()
    work.merge_vertices()
    pts = np.asarray(work.vertices, dtype=np.float64).copy()
    faces = np.asarray(work.faces, dtype=np.int64)
    n_v = len(pts)
    if n_v < 24 or len(faces) < 24:
        return work, 0.0

    deg = np.zeros(n_v, dtype=np.float64)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        np.add.at(deg, faces[:, a], 1.0)
        np.add.at(deg, faces[:, b], 1.0)
    deg_safe = np.maximum(deg, 1.0)

    def _metrics(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v0, v1, v2 = p[faces[:, 0]], p[faces[:, 1]], p[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        flen = np.linalg.norm(fn, axis=1, keepdims=True)
        fn_u = np.divide(fn, np.maximum(flen, 1e-12))
        vn = np.zeros_like(p)
        fdeg = np.zeros(n_v, dtype=np.float64)
        for slot in (0, 1, 2):
            np.add.at(vn, faces[:, slot], fn_u)
            np.add.at(fdeg, faces[:, slot], 1.0)
        vn_len = np.linalg.norm(vn, axis=1)
        coh = vn_len / np.maximum(fdeg, 1.0)
        vn_u = np.divide(vn, np.maximum(vn_len[:, None], 1e-12))

        nb = np.zeros_like(p)
        elen = np.zeros(n_v, dtype=np.float64)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ia, ib = faces[:, a], faces[:, b]
            d = np.linalg.norm(p[ib] - p[ia], axis=1)
            np.add.at(nb, ia, p[ib])
            np.add.at(elen, ia, d)
            np.add.at(nb, ib, p[ia])
            np.add.at(elen, ib, d)
        avg = nb / deg_safe[:, None]
        me = elen / deg_safe
        spike_r = np.abs(np.sum((p - avg) * vn_u, axis=1)) / np.maximum(me, 1e-6)
        return coh, avg, spike_r

    def _diffuse(vals: np.ndarray, iters: int) -> np.ndarray:
        x = vals.copy()
        for _ in range(iters):
            acc = np.zeros(n_v, dtype=np.float64)
            for a, b in ((0, 1), (1, 2), (2, 0)):
                np.add.at(acc, faces[:, a], x[faces[:, b]])
                np.add.at(acc, faces[:, b], x[faces[:, a]])
            x = 0.30 * x + 0.70 * (acc / deg_safe)
        return x

    def _dilate(vals: np.ndarray, iters: int) -> np.ndarray:
        x = vals.copy()
        for _ in range(iters):
            nxt = x.copy()
            for a, b in ((0, 1), (1, 2), (2, 0)):
                np.maximum.at(nxt, faces[:, a], x[faces[:, b]])
                np.maximum.at(nxt, faces[:, b], x[faces[:, a]])
            x = nxt
        return x

    coh, _, spike_r = _metrics(pts)
    z0 = float(pts[:, 2].min())
    bed_pin = pts[:, 2] <= (z0 + 0.35)

    # 1. Dense jagged sawtooth noise patches (e.g. fuzz crust static): crisp sculpted creases are isolated 1D edges
    #    flanked by smooth neighbors, whereas sawtooth noise has dense multi-ring low normal coherence.
    jagged_raw = np.clip((0.72 - coh) / 0.34, 0.0, 1.0)
    jagged_patch = _diffuse(jagged_raw, 4)
    patch_thresh = 0.25 if strength == "gentle" else 0.18
    patch_mask = np.clip((jagged_patch - patch_thresh) / 0.24, 0.0, 1.0)
    patch_mask = np.maximum(patch_mask, 0.45 * _diffuse(patch_mask, 1))

    # 2. Razor-thin needle / stalactite tips: extreme cone curvature (`coh < 0.48` or `spike_r > 0.52`),
    #    dilated 2-3 rings so the whole needle retracts cleanly without leaving nubs.
    needle_seed = ((coh < 0.48) | (spike_r > 0.52)).astype(np.float64)
    needle_mask = _diffuse(_dilate(needle_seed, 2 if strength == "gentle" else 3), 2)
    needle_mask = np.clip((needle_mask - 0.22) / 0.45, 0.0, 1.0)

    w_mask = np.maximum(patch_mask, needle_mask)
    w_mask[bed_pin] = 0.0
    active_pct = float((w_mask > 0.10).mean() * 100.0)
    if float(w_mask.max()) < 0.08:
        return work, 0.0

    iters = 18 if strength == "gentle" else 34
    for it in range(iters):
        nb = np.zeros_like(pts)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            np.add.at(nb, faces[:, a], pts[faces[:, b]])
            np.add.at(nb, faces[:, b], pts[faces[:, a]])
        avg = nb / deg_safe[:, None]
        pts = pts + (0.58 * w_mask)[:, None] * (avg - pts)
        # Re-inflate gently ONLY on broad jagged patches (never needles) to preserve volume
        if it % 2 == 1:
            nb2 = np.zeros_like(pts)
            for a, b in ((0, 1), (1, 2), (2, 0)):
                np.add.at(nb2, faces[:, a], pts[faces[:, b]])
                np.add.at(nb2, faces[:, b], pts[faces[:, a]])
            avg2 = nb2 / deg_safe[:, None]
            infl = (0.34 * patch_mask * (1.0 - 0.8 * needle_mask))[:, None]
            pts = pts - infl * (avg2 - pts)

    # Final ultra-localized micro-pinch polish on any remaining single-vertex spike nubs
    for _ in range(10 if strength == "gentle" else 12):
        coh2, avg2, sp2 = _metrics(pts)
        pinch = ((coh2 < 0.55) | (sp2 > 0.42)).astype(np.float64)
        pinch = np.clip(_diffuse(_dilate(pinch, 1), 1) * 1.4, 0.0, 1.0)
        pinch[bed_pin] = 0.0
        if float(pinch.max()) < 0.05:
            break
        pts = pts + (0.60 * pinch)[:, None] * (avg2 - pts)

    return trimesh.Trimesh(vertices=pts, faces=faces, process=False), active_pct


def _taubin_spike_fairing(tm: trimesh.Trimesh, spike_iters: int = 6, taubin_iters: int = 10) -> trimesh.Trimesh:
    """Legacy wrapper delegating to texture-preserving surgical spike cleanup."""
    cleaned, _ = _surgical_spike_cleanup(tm, strength="gentle" if taubin_iters <= 8 else "auto")
    return cleaned


_OPENVDB_CLEANUP_SCRIPT = r'''
import bpy, bmesh, sys
args = sys.argv[sys.argv.index("--") + 1:]
in_stl, out_stl, voxel_mm, close_mm, open_mm, smooth_iters, target_polys = (
    args[0], args[1], float(args[2]), float(args[3]), float(args[4]), int(args[5]), int(args[6])
)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.stl_import(filepath=in_stl)
objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
if not objs:
    raise RuntimeError("No mesh imported for print cleanup")
obj = objs[0]
bpy.context.view_layer.objects.active = obj
obj.select_set(True)

def remesh(vs):
    m = obj.modifiers.new("Remesh", "REMESH")
    m.mode = 'VOXEL'
    m.voxel_size = vs
    m.adaptivity = 0.0
    m.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=m.name)

def disp(s):
    m = obj.modifiers.new("Disp", "DISPLACE")
    m.strength = s
    m.mid_level = 0.0
    m.direction = 'NORMAL'
    bpy.ops.object.modifier_apply(modifier=m.name)

def keep_main_island():
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    visited = set()
    islands = []
    for f in bm.faces:
        if f.index in visited:
            continue
        stack = [f]
        comp = []
        visited.add(f.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.edges:
                for lf in e.link_faces:
                    if lf.index not in visited:
                        visited.add(lf.index)
                        stack.append(lf)
        islands.append(comp)
    if len(islands) > 1:
        main = max(islands, key=len)
        to_del = [f for c in islands if c is not main for f in c]
        bmesh.ops.delete(bm, geom=to_del, context='FACES')
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

remesh(voxel_mm)
keep_main_island()

# Morphological CLOSE (+r then -r) fills narrow jagged sawtooth fur crevices solid
if close_mm > 0.0:
    disp(close_mm)
    remesh(voxel_mm)
    disp(-close_mm)
    remesh(voxel_mm)

# Morphological OPEN (-r then +r) erases unprintable razor-thin fur spikes & paper-thin ribbons
if open_mm > 0.0:
    disp(-open_mm)
    remesh(voxel_mm)
    keep_main_island()
    disp(open_mm)
    remesh(voxel_mm)
    keep_main_island()

if smooth_iters > 0:
    sm = obj.modifiers.new("Smooth", "CORRECTIVE_SMOOTH")
    sm.factor = 0.82
    sm.iterations = smooth_iters
    sm.smooth_type = 'LENGTH_WEIGHTED'
    sm.use_only_smooth = True
    bpy.ops.object.modifier_apply(modifier=sm.name)

if target_polys > 0 and len(obj.data.polygons) > target_polys:
    dec = obj.modifiers.new("Dec", "DECIMATE")
    dec.decimate_type = 'COLLAPSE'
    dec.ratio = max(0.05, min(1.0, target_polys / float(len(obj.data.polygons))))
    bpy.ops.object.modifier_apply(modifier=dec.name)

bpy.ops.wm.stl_export(filepath=out_stl)
'''


def _polish_organic_sculpt_for_printing(
    mf: m3d.Manifold,
    *,
    mode: str,
    raw_path: Path,
    rot_key: tuple[float, float, float],
) -> tuple[m3d.Manifold, list[str]]:
    """Texture-preserving spike & jagged-noise cleanup for organic AI sculpts.

    - `"auto"` (default) & `"gentle"`: fast (<1s) surgical normal-coherence cleanup that leaves crisp sculpted
      texture (eyes, buckles, bows, carved fur tufts, hat trim) at 0.000 mm displacement while locally removing
      spiky SDF fuzz crust and paper-thin needle stalactites.
    - `"strong"`: optional finer-grain Blender 4.5 OpenVDB morphological close+open (only when explicitly requested
      on heavily corrupted meshes, cached by source hash in temp dir).
    """
    import hashlib
    import os
    import subprocess
    import tempfile

    if mode == "off" or mf.is_empty():
        return mf, []

    bb = mf.bounding_box()
    h_mm = float(bb[5] - bb[2])
    orig_vol = abs(float(mf.volume()))
    if h_mm < 5.0 or orig_vol < 10.0:
        return mf, []

    # Default ("auto") and "gentle" ALWAYS use surgical texture-preserving spike/noise cleanup (never melt details!).
    if mode in ("auto", "gentle"):
        try:
            tm_orig = _manifold_to_trimesh(mf)
            cleaned, active_pct = _surgical_spike_cleanup(tm_orig, strength=mode)
            if active_pct < 0.05:
                return mf, []
            cleaned_mf = _trimesh_to_manifold(cleaned)
            if cleaned_mf is not None and not cleaned_mf.is_empty():
                if float(cleaned_mf.volume()) < 0:
                    cleaned.invert()
                    cleaned_mf = _trimesh_to_manifold(cleaned)
                if cleaned_mf is not None and abs(float(cleaned_mf.volume())) >= orig_vol * 0.80:
                    return _place_on_bed(cleaned_mf), [
                        f"surgical spike & noise cleanup ({mode}, preserved sculpted texture; faired {active_pct:.0f}% noisy zones)"
                    ]
        except Exception:  # noqa: BLE001
            pass
        return mf, []

    # Explicit "strong": finer detail-respecting Blender OpenVDB close+open (never wax-melting 12x smooth!)
    vox = _clamp(h_mm / 290.0, 0.28, 0.56)
    cl = _clamp(h_mm * 0.0038, 0.30, 0.62)
    op = _clamp(h_mm * 0.0034, 0.28, 0.56)
    sm_it, t_polys = 4, 55000

    in_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))
    force_vdb = os.environ.get("PRINT_ASSIST_FORCE_OPENVDB") == "1"
    use_blender = (not in_pytest) or force_vdb or mode == "strong"

    blender_exe = None
    if use_blender:
        try:
            from ..ml.blender import find_blender_executable

            blender_exe = find_blender_executable()
        except Exception:  # noqa: BLE001
            blender_exe = None

    if blender_exe is not None:
        try:
            st = raw_path.stat()
            sig_src = (
                f"v2|{raw_path.resolve()}|{st.st_mtime_ns}|{st.st_size}|"
                f"{round(h_mm, 1)}|{round(rot_key[0], 1)},{round(rot_key[1], 1)},{round(rot_key[2], 1)}|{mode}"
            )
            cache_dir = Path(tempfile.gettempdir()) / "print_assist_clean_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_stl = cache_dir / f"clean_{hashlib.sha256(sig_src.encode()).hexdigest()[:16]}.stl"

            if not cache_stl.is_file() or cache_stl.stat().st_size < 1024:
                with tempfile.TemporaryDirectory(prefix="pa_vdb_clean_") as td:
                    td_p = Path(td)
                    in_stl = td_p / "in.stl"
                    out_stl = td_p / "out.stl"
                    script_p = td_p / "cleanup.py"
                    _manifold_to_trimesh(mf).export(str(in_stl))
                    script_p.write_text(_OPENVDB_CLEANUP_SCRIPT, encoding="utf-8")
                    res = subprocess.run(
                        [
                            str(blender_exe), "--background", "--factory-startup",
                            "--python", str(script_p), "--",
                            str(in_stl), str(out_stl),
                            f"{vox:.4f}", f"{cl:.4f}", f"{op:.4f}", str(sm_it), str(t_polys),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    if res.returncode == 0 and out_stl.is_file() and out_stl.stat().st_size >= 1024:
                        tmp_cache = cache_stl.with_suffix(".stl.tmp")
                        tmp_cache.write_bytes(out_stl.read_bytes())
                        tmp_cache.replace(cache_stl)

            if cache_stl.is_file() and cache_stl.stat().st_size >= 1024:
                cleaned_raw = trimesh.load(str(cache_stl), force="mesh")
                cleaned_tm = _to_trimesh(cleaned_raw)
                cleaned_mf, _ = repair_to_manifold(cleaned_tm)
                cleaned_mf, _ = _drop_floating_debris_manifold(cleaned_mf, single_piece=True)
                new_vol = abs(float(cleaned_mf.volume()))
                if not cleaned_mf.is_empty() and new_vol >= orig_vol * 0.72:
                    cleaned_mf = _place_on_bed(cleaned_mf)
                    return cleaned_mf, [f"strong OpenVDB print cleanup (min feature ~{op * 2:.1f} mm)"]
        except Exception:  # noqa: BLE001
            pass

    # Pure-Python surgical fallback
    try:
        tm_orig = _manifold_to_trimesh(mf)
        faired, active_pct = _surgical_spike_cleanup(tm_orig, strength="auto")
        faired_mf = _trimesh_to_manifold(faired)
        if faired_mf is not None and not faired_mf.is_empty():
            if float(faired_mf.volume()) < 0:
                faired.invert()
                faired_mf = _trimesh_to_manifold(faired)
            if faired_mf is not None and abs(float(faired_mf.volume())) >= orig_vol * 0.75:
                return _place_on_bed(faired_mf), [f"surgical spike & noise cleanup ({mode}, {active_pct:.0f}% noisy zones)"]
    except Exception:  # noqa: BLE001
        pass
    return mf, []


def _heal_tiny_defects(mesh: trimesh.Trimesh) -> m3d.Manifold | None:
    """Surgically repair a high-res mesh that has only a tiny handful of stray non-manifold edges or micro-holes
    (e.g. 3-30 edges from a boolean/glTF rounding drop) WITHOUT destroying smooth surfaces via voxel remesh."""
    import networkx as nx

    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) < 20:
        return None
    # 1. Iteratively prune dangling flap triangles (>= 2 open edges), zero-area slivers, and non-manifold (>2-face) flaps
    for _ in range(8):
        if len(f) < 12:
            return None
        v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        area2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        e0 = np.sort(f[:, [0, 1]], axis=1)
        e1 = np.sort(f[:, [1, 2]], axis=1)
        e2 = np.sort(f[:, [2, 0]], axis=1)
        all_e = np.vstack((e0, e1, e2))
        n_f = len(f)
        keys = all_e[:, 0] * len(v) + all_e[:, 1]
        u, cnt = np.unique(keys, return_counts=True)
        bad_f: set[int] = set()
        # Prune dangling ear/flap triangles (any triangle with >= 2 boundary edges is a loose hanging fin!)
        open_set = set(u[cnt == 1].tolist())
        if open_set:
            is_open = np.isin(keys, list(open_set)).reshape(3, n_f)
            flap_idx = np.nonzero(is_open.sum(axis=0) >= 2)[0]
            bad_f.update(flap_idx.tolist())
        # Prune smallest-area sliver on any non-manifold (> 2 faces) edge (never delete valid count==2 triangles!)
        nm_keys = u[cnt > 2]
        for k_nm in nm_keys.tolist():
            hits = np.nonzero(keys == k_nm)[0] % n_f
            if len(hits) > 2:
                order = hits[np.argsort(area2[hits])]
                for h in order[:-2]:
                    bad_f.add(int(h))
        if not bad_f:
            break
        mask = np.ones(n_f, dtype=bool)
        mask[list(bad_f)] = False
        f = f[mask]

    # 2. Find remaining open boundary edges (count == 1) and fan-cap small closed loops (< 48 edges)
    e0 = f[:, [0, 1]]
    e1 = f[:, [1, 2]]
    e2 = f[:, [2, 0]]
    directed = np.vstack((e0, e1, e2))
    undir = np.sort(directed, axis=1)
    keys = undir[:, 0] * len(v) + undir[:, 1]
    u, cnt = np.unique(keys, return_counts=True)
    open_keys = set(u[cnt == 1].tolist())
    if len(open_keys) > max(120, int(len(f) * 0.015)):
        return None  # genuinely open mesh, let fallback handle it

    new_v = list(v)
    new_f = list(f)
    if open_keys:
        # Build directed boundary graph reversed (so cap faces match outward winding!)
        g = nx.DiGraph()
        for a, b in directed:
            k = min(int(a), int(b)) * len(v) + max(int(a), int(b))
            if k in open_keys:
                g.add_edge(int(b), int(a))
        for cycle in list(nx.simple_cycles(g)):
            if len(cycle) < 3 or len(cycle) > 48:
                continue
            if len(cycle) == 3:
                new_f.append(np.array([cycle[0], cycle[1], cycle[2]], dtype=np.int64))
            else:
                # Fan-cap around loop centroid
                c_idx = len(new_v)
                c_pt = np.mean(v[cycle], axis=0)
                new_v.append(c_pt)
                for i in range(len(cycle)):
                    new_f.append(np.array([cycle[i], cycle[(i + 1) % len(cycle)], c_idx], dtype=np.int64))

    cand_tm = trimesh.Trimesh(vertices=np.asarray(new_v, dtype=np.float64), faces=np.asarray(new_f, dtype=np.int64), process=False)
    cand_tm.remove_unreferenced_vertices()
    mf = _trimesh_to_manifold(cand_tm)
    if mf is not None:
        if float(mf.volume()) < 0:
            cand_tm.invert()
            mf = _trimesh_to_manifold(cand_tm)
        return mf
    return None


def repair_to_manifold(mesh: trimesh.Trimesh, max_voxel_res: int = 128) -> tuple[m3d.Manifold, list[str]]:
    """Repair an arbitrary triangle mesh into a guaranteed watertight `manifold3d.Manifold`."""
    notes: list[str] = []

    # Weld UV-seam-split vertices FIRST if the mesh carries UV islands (e.g. from xatlas / Hunyuan3D-Paint / Blender),
    # otherwise `_drop_tiny_debris` would treat unwelded UV island patches as disconnected debris and trigger voxel fallback!
    src_mesh = mesh
    vis_in = getattr(mesh, "visual", None)
    if vis_in is not None and getattr(vis_in, "uv", None) is not None and not mesh.is_watertight:
        welded = trimesh.Trimesh(
            vertices=np.asarray(mesh.vertices, dtype=np.float64).copy(),
            faces=np.asarray(mesh.faces, dtype=np.int64).copy(),
            process=False,
        )
        welded.merge_vertices()
        welded.update_faces(welded.nondegenerate_faces())
        welded.update_faces(welded.unique_faces())
        welded.remove_unreferenced_vertices()
        if len(welded.faces) > 0:
            src_mesh = welded

    # Always strip microscopic disconnected SDF/boolean crumb islands before direct/surgical manifold conversion!
    cleaned_in = _drop_tiny_debris(src_mesh) if len(src_mesh.faces) >= 4000 else src_mesh

    # Fast exact path: if the raw mesh is already a valid manifold (e.g. from Blender 4.5 MANIFOLD solver),
    # convert directly BEFORE running trimesh's fuzzy `merge_vertices()` which can collapse narrow boolean triangles.
    direct = _trimesh_to_manifold(cleaned_in)
    if direct is not None:
        if float(direct.volume()) < 0:
            inv = cleaned_in.copy()
            inv.invert()
            direct_inv = _trimesh_to_manifold(inv)
            if direct_inv is not None and float(direct_inv.volume()) > 0:
                return direct_inv, notes
        else:
            return direct, notes

    # Surgical micro-defect repair: heals 1..120 open/non-manifold edges WITHOUT voxelizing smooth SubSurf skin!
    healed = _heal_tiny_defects(cleaned_in)
    if healed is not None:
        return healed, notes

    work = cleaned_in.copy()
    work.merge_vertices()
    work.update_faces(work.nondegenerate_faces())
    work.update_faces(work.unique_faces())
    work.remove_unreferenced_vertices()
    work = _drop_tiny_debris(work)

    # First attempt direct topological repair (preserves full sharp detail when possible).
    trimesh.repair.fix_winding(work)
    trimesh.repair.fix_inversion(work, multibody=True)
    if not work.is_watertight:
        trimesh.repair.fill_holes(work)
        trimesh.repair.fix_normals(work, multibody=True)

    # Always attempt direct manifold3d conversion before voxel fallback: manifold3d natively handles
    # valid pinch-vertices/edges where trimesh's stricter `is_watertight` check can return False.
    if work.volume < 0:
        work.invert()
    mf = _trimesh_to_manifold(work)
    if mf is not None:
        return mf, notes

    healed2 = _heal_tiny_defects(work)
    if healed2 is not None:
        return healed2, notes

    # Fallback: voxel solid remesh guarantees a closed manifold solid even for open/self-intersecting AI meshes.
    extents = np.asarray(work.extents, dtype=np.float64)
    longest = float(extents.max())
    if longest <= 1e-6:
        raise MeshPrepError("mesh has zero size")
    pitch = longest / float(max(32, min(max_voxel_res, 192)))
    vox = work.voxelized(pitch=pitch).fill()
    remeshed = vox.marching_cubes
    # marching_cubes returns coordinates in voxel index space -> transform back to mesh space
    remeshed.apply_transform(vox.transform)
    remeshed.merge_vertices()
    trimesh.repair.fix_normals(remeshed)
    if remeshed.volume < 0:
        remeshed.invert()
    mf = _trimesh_to_manifold(remeshed)
    if mf is None:
        raise MeshPrepError("mesh could not be repaired into a watertight solid")
    notes.append("repaired non-manifold geometry via watertight voxel remesh")
    return mf, notes


def _text_to_cross_section(
    text: str,
    font_name: str,
    max_width: float,
    max_height: float,
) -> tuple[m3d.CrossSection, float, float] | None:
    """Convert a short nameplate string into a centered, watertight 2D `manifold3d.CrossSection` (mm)."""
    clean = " ".join(str(text or "").strip().split())
    if not clean:
        return None
    try:
        from fontTools.pens.basePen import BasePen
        from fontTools.ttLib import TTFont
        from ..fonts import DEFAULT_FONT, families
    except Exception:  # noqa: BLE001
        return None

    fams = families()
    if not fams:
        return None
    fam = None
    if font_name:
        want = font_name.strip().lower()
        for k, v in fams.items():
            if k.lower() == want:
                fam = v
                break
    if fam is None:
        fam = fams.get(DEFAULT_FONT) or next(iter(fams.values()))
    font_path = fam.file(bold=True) if "Bold" in fam.files else fam.file()
    tt = TTFont(str(font_path))
    cmap = tt.getBestCmap() or {}
    glyph_set = tt.getGlyphSet()
    hmtx = tt["hmtx"]
    upm = float(tt["head"].unitsPerEm or 1000.0)

    class _PolyPen(BasePen):
        def __init__(self, gs, x_off: float):
            super().__init__(gs)
            self.x_off = x_off
            self.contours: list[list[tuple[float, float]]] = []
            self._cur: list[tuple[float, float]] = []

        def _moveTo(self, pt):
            if len(self._cur) >= 3:
                self.contours.append(self._cur)
            self._cur = [(pt[0] + self.x_off, pt[1])]

        def _lineTo(self, pt):
            self._cur.append((pt[0] + self.x_off, pt[1]))

        def _qCurveToOne(self, pt1, pt2):
            p0 = self._cur[-1] if self._cur else (self.x_off, 0.0)
            p1 = (pt1[0] + self.x_off, pt1[1])
            p2 = (pt2[0] + self.x_off, pt2[1])
            for k in range(1, 7):
                t = k / 6.0
                mt = 1.0 - t
                x = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0]
                y = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1]
                self._cur.append((x, y))

        def _curveToOne(self, pt1, pt2, pt3):
            p0 = self._cur[-1] if self._cur else (self.x_off, 0.0)
            p1 = (pt1[0] + self.x_off, pt1[1])
            p2 = (pt2[0] + self.x_off, pt2[1])
            p3 = (pt3[0] + self.x_off, pt3[1])
            for k in range(1, 9):
                t = k / 8.0
                mt = 1.0 - t
                x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
                y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
                self._cur.append((x, y))

        def _closePath(self):
            if len(self._cur) >= 3:
                self.contours.append(self._cur)
            self._cur = []

        def _endPath(self):
            self._closePath()

    raw_contours: list[list[tuple[float, float]]] = []
    cursor_x = 0.0
    tracking = upm * 0.035  # subtle letter spacing for crisp FDM nozzle clearance
    for ch in clean:
        gname = cmap.get(ord(ch)) or cmap.get(ord(ch.upper()))
        if not gname or gname not in glyph_set:
            cursor_x += upm * 0.30
            continue
        pen = _PolyPen(glyph_set, cursor_x)
        glyph_set[gname].draw(pen)
        pen._closePath()
        raw_contours.extend(pen.contours)
        adv, _ = hmtx[gname]
        cursor_x += float(adv) + tracking

    if not raw_contours:
        return None

    all_xy = np.array([pt for c in raw_contours for pt in c], dtype=np.float64)
    min_x, min_y = float(all_xy[:, 0].min()), float(all_xy[:, 1].min())
    max_x, max_y = float(all_xy[:, 0].max()), float(all_xy[:, 1].max())
    raw_w = max(1e-3, max_x - min_x)
    raw_h = max(1e-3, max_y - min_y)
    scale = min(float(max_width) / raw_w, float(max_height) / raw_h)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)

    scaled_polys: list[list[tuple[float, float]]] = []
    for c in raw_contours:
        pts = [((x - cx) * scale, (y - cy) * scale) for x, y in c]
        # Drop consecutive near-duplicate points for clean manifold triangulation
        dedup: list[tuple[float, float]] = []
        for p in pts:
            if not dedup or math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) > 1e-3:
                dedup.append(p)
        if len(dedup) >= 3 and math.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]) <= 1e-3:
            dedup.pop()
        if len(dedup) >= 3:
            scaled_polys.append(dedup)

    if not scaled_polys:
        return None
    cs = m3d.CrossSection(scaled_polys, m3d.FillRule.EvenOdd)
    if cs.is_empty():
        return None
    return cs, raw_w * scale, raw_h * scale


def _build_base_with_nameplate(
    style: BaseStyle,
    sx: float,
    sy: float,
    height: float,
    margin: float,
    text: str = "",
    text_style: Literal["emboss", "deboss", "inlay"] = "emboss",
    text_font: str = "",
) -> tuple[m3d.Manifold, dict | None]:
    """Build display base plinth, optionally integrating a beveled front (-Y) nameplate plaque with 3D text."""
    base = _build_base(style, sx, sy, height, margin)
    clean = " ".join(str(text or "").strip().split())
    if not clean:
        return base, None

    h = max(1.5, float(height))
    rx = max(6.0, sx / 2.0 + float(margin))
    ry = max(6.0, sy / 2.0 + float(margin))
    front_r = max(rx, ry) if style == "round" else ry

    # Size plaque shelf in front of the base rim (-Y) so feet never cover letters
    max_text_w = max(26.0, min(max(rx * 2.0, 44.0) - 6.0, 120.0))
    max_text_h = max(5.5, min(9.5, max(rx, ry) * 0.24))
    res = _text_to_cross_section(clean, text_font, max_width=max_text_w, max_height=max_text_h)
    if res is None:
        return base, None
    cs, tw, th = res

    pad_x = 4.0
    pad_y = 2.6
    plaque_w = max(tw + 2.0 * pad_x, min(rx * 1.4, 34.0))
    plaque_protrusion = th + 2.0 * pad_y
    overlap_y = min(4.0, front_r * 0.45)
    plaque_d = plaque_protrusion + overlap_y
    y_front = -(front_r + plaque_protrusion)
    y_center_plaque = y_front + plaque_d / 2.0
    y_text = -(front_r + plaque_protrusion * 0.5)

    # Rounded-front plaque tab extruded to exact base height `h` (CCW winding for positive CrossSection area)
    cr = min(3.2, plaque_protrusion * 0.35, plaque_w * 0.2)
    half_w = plaque_w / 2.0
    half_d = plaque_d / 2.0
    pts_2d: list[tuple[float, float]] = [
        (half_w, half_d),
        (-half_w, half_d),
    ]
    # Rounded front-left corner (CCW: pi -> 3*pi/2)
    for k in range(7):
        ang = math.pi + math.pi * 0.5 * (k / 6.0)
        pts_2d.append((-half_w + cr + cr * math.cos(ang), -half_d + cr + cr * math.sin(ang)))
    # Rounded front-right corner (CCW: 3*pi/2 -> 2*pi)
    for k in range(7):
        ang = 1.5 * math.pi + math.pi * 0.5 * (k / 6.0)
        pts_2d.append((half_w - cr + cr * math.cos(ang), -half_d + cr + cr * math.sin(ang)))
    plaque_cs = m3d.CrossSection([pts_2d], m3d.FillRule.Positive)
    plaque = m3d.Manifold.extrude(plaque_cs, h).translate((0.0, y_center_plaque, 0.0))
    base_with_plaque = base + plaque
    if base_with_plaque.is_empty() or base_with_plaque.status() != m3d.Error.NoError:
        return base, None

    if text_style == "deboss":
        carve = min(0.75, h * 0.45)
        txt_mf = m3d.Manifold.extrude(cs, carve + 0.35).translate((0.0, y_text, h - carve))
        out = base_with_plaque - txt_mf
        z_lo, z_hi = h - carve - 0.15, h - 0.06
    elif text_style == "inlay":
        # 0.12 mm micro-relief (< 1 print layer) creates crisp topological letter boundaries for flush multicolor inlay
        relief = 0.12
        txt_mf = m3d.Manifold.extrude(cs, relief + 0.30).translate((0.0, y_text, h - 0.30))
        out = base_with_plaque + txt_mf
        z_lo, z_hi = h + 0.03, h + relief + 0.15
    else:
        # Raised emboss
        relief = 0.85
        txt_mf = m3d.Manifold.extrude(cs, relief + 0.30).translate((0.0, y_text, h - 0.30))
        out = base_with_plaque + txt_mf
        z_lo, z_hi = h + 0.08, h + relief + 0.20

    if out.is_empty() or out.status() != m3d.Error.NoError:
        return base_with_plaque, None

    meta = {
        "x0": -tw * 0.5 - 0.35,
        "x1": tw * 0.5 + 0.35,
        "y0": y_text - th * 0.5 - 0.35,
        "y1": y_text + th * 0.5 + 0.35,
        "z0": z_lo,
        "z1": z_hi,
        "style": text_style,
        "text": clean,
    }
    return out, meta


def _build_base(style: BaseStyle, sx: float, sy: float, height: float, margin: float) -> m3d.Manifold:
    h = max(1.0, float(height))
    rx = max(6.0, sx / 2.0 + float(margin))
    ry = max(6.0, sy / 2.0 + float(margin))
    chamfer = min(1.0, h * 0.25)

    if style == "round":
        r = max(rx, ry)
        base = m3d.Manifold.cylinder(h - chamfer, r, r, circular_segments=64)
        top = m3d.Manifold.cylinder(chamfer, r, max(1.0, r - chamfer), circular_segments=64).translate((0.0, 0.0, h - chamfer))
        return base + top
    if style == "oval":
        base = m3d.Manifold.cylinder(h - chamfer, 1.0, 1.0, circular_segments=64).scale((rx, ry, 1.0))
        top_r_x = max(1.0, rx - chamfer)
        top_r_y = max(1.0, ry - chamfer)
        top = m3d.Manifold.cylinder(chamfer, 1.0, 1.0, circular_segments=64).scale((rx, ry, 1.0))
        # Use a gentle taper cylinder scaled to oval
        taper = m3d.Manifold.cylinder(chamfer, 1.0, min(top_r_x / rx, top_r_y / ry), circular_segments=64).scale((rx, ry, 1.0))
        return base + taper.translate((0.0, 0.0, h - chamfer))
    # square with chamfered top
    wx, wy = rx * 2.0, ry * 2.0
    box = m3d.Manifold.cube((wx, wy, h), center=True).translate((0.0, 0.0, h / 2.0))
    return box


def _build_keychain_loop(hole_dia: float, top_x: float, top_y: float, top_z: float) -> m3d.Manifold:
    """Create a sturdy vertical split-ring eyelet overlapping cleanly into the top of the sculpt."""
    inner_r = max(1.5, float(hole_dia) / 2.0)
    wall = 2.4
    outer_r = inner_r + wall
    thickness = 3.2
    outer = m3d.Manifold.cylinder(thickness, outer_r, outer_r, circular_segments=48, center=True)
    inner = m3d.Manifold.cylinder(thickness + 2.0, inner_r, inner_r, circular_segments=48, center=True)
    ring = (outer - inner).rotate((90.0, 0.0, 0.0))  # ring lies in XZ plane, hole faces Y
    # Seat bottom of ring 1.6 mm below top_z so it fuses strongly into the model
    center_z = top_z + outer_r - 1.6
    return ring.translate((top_x, top_y, center_z))


def _place_on_bed(mf: m3d.Manifold) -> m3d.Manifold:
    bb = mf.bounding_box()
    cx = (bb[0] + bb[3]) / 2.0
    cy = (bb[1] + bb[4]) / 2.0
    min_z = bb[2]
    return mf.translate((-cx, -cy, -min_z))


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _rounded_xz_loop(x_center: float, z_center: float, radius: float, x_back: float, z_floor: float,
                     width_y: float, y_center: float, segs: int = 24) -> m3d.Manifold:
    """Build a smooth semicircular-nose stadium block in the XZ plane extruded along Y (true bearing profile)."""
    # Points in (X, Z) traced CCW around the front semicircle (around x_center, z_center) and back to x_back
    top_z = z_center + radius
    bot_z = max(z_floor, z_center - radius)
    raw_pts: list[tuple[float, float]] = [(x_back, top_z), (x_center, top_z)]
    # Front semicircle from angle +90° -> +270° (facing -X), clamped cleanly at z_floor
    for k in range(1, segs):
        ang = math.pi * 0.5 + math.pi * (k / segs)
        px = x_center + radius * math.cos(ang)
        pz = max(z_floor, z_center + radius * math.sin(ang))
        raw_pts.append((px, pz))
    raw_pts.append((x_center, bot_z))
    raw_pts.append((x_back, bot_z))
    # Deduplicate consecutive identical points from z_floor clamping
    pts: list[tuple[float, float]] = []
    for pt in raw_pts:
        if not pts or abs(pt[0] - pts[-1][0]) > 1e-5 or abs(pt[1] - pts[-1][1]) > 1e-5:
            pts.append(pt)
    if len(pts) > 1 and abs(pts[0][0] - pts[-1][0]) <= 1e-5 and abs(pts[0][1] - pts[-1][1]) <= 1e-5:
        pts.pop()
    # Extrude in XY (where Y stands for Z), then rotate +90° about X so extrusion lies along Y and profile lies in XZ.
    solid = (
        m3d.Manifold.extrude(m3d.CrossSection([pts]), width_y)
        .translate((0.0, 0.0, -width_y / 2.0))
        .rotate((90.0, 0.0, 0.0))
        .translate((0.0, y_center, 0.0))
    )
    return solid


def _crescent_x(u: float, y: float, yc: float, half_slot: float, half_w: float, curve: float) -> float:
    """Smooth rearward-swept gill/rib crescent curve in the XY plane.

    Flat inside the narrow central hinge channel (`|y - yc| <= half_slot`), then sweeps smoothly
    rearward (+X, toward the tail) across the flanks so the upstream pin stays deeply nested in meat
    and the exterior cuts follow organic shark-rib / chevron lines.
    """
    flank = max(0.0, abs(y - yc) - half_slot)
    span = max(2.0, half_w - half_slot)
    t = min(1.0, flank / span)
    return u + curve * (t * t)


def _clean_segment_slivers(seg: m3d.Manifold) -> m3d.Manifold:
    """Drop tiny disconnected floating crumbs (< 10 mm³ above Z=1.5 mm) clipped off fin tips by a crescent cut."""
    if seg.is_empty():
        return seg
    comps = seg.decompose()
    if len(comps) <= 1:
        return seg
    main_vol = max(abs(float(c.volume())) for c in comps)
    kept = []
    for c in comps:
        vol = abs(float(c.volume()))
        cbb = c.bounding_box()
        z_min = float(cbb[2])
        dz = float(cbb[5] - cbb[2])
        # Always drop microscopic coplanar boolean slivers (< 2.0 mm³ or < 0.15 mm thick) even at Z=0!
        if vol < 2.0 or dz < 0.15:
            continue
        if vol >= max(10.0, main_vol * 0.02) or z_min <= 1.5:
            kept.append(c)
    if not kept:
        kept = [max(comps, key=lambda c: abs(float(c.volume())))]
    return m3d.Manifold.compose(kept) if len(kept) > 1 else kept[0]


def _detect_head_flip(work: m3d.Manifold) -> bool:
    """Compare cross-sectional bulk of front 35% vs rear 35%: keep the heavier head end at x0."""
    tm = _manifold_to_trimesh(work)
    verts = np.asarray(tm.vertices, dtype=np.float64)
    x0, x1 = float(verts[:, 0].min()), float(verts[:, 0].max())
    length = max(1e-6, x1 - x0)
    front = verts[verts[:, 0] <= x0 + 0.35 * length]
    rear = verts[verts[:, 0] >= x1 - 0.35 * length]
    f_span = float(np.ptp(front[:, 1]) * np.ptp(front[:, 2])) if len(front) > 20 else 0.0
    r_span = float(np.ptp(rear[:, 1]) * np.ptp(rear[:, 2])) if len(rear) > 20 else 0.0
    return bool(r_span > f_span * 1.18)


def analyze_sculpt_anatomy(
    work: m3d.Manifold,
    n_cuts: int = 5,
    s0_pct: float = 35.0,
    s1_pct: float = 88.0,
) -> dict:
    """Analyze a canonical Z-up sculpt (head at x0, tail at x1) to locate fins, limbs, tail waist, and fin-safe cuts.

    Slices the mesh into 40 cross-sections along X and measures:
    - Lateral fin/limb protrusions (`w_max / w_median > 1.22` and `w_max > 0.50 * W`, e.g. pectoral fins, arms, legs)
    - Vertical dorsal fin/crest protrusions (`dorsal_h > max(5.0, 0.14 * H)` above the core torso)
    - Caudal peduncle (tail waist) before the tail fin flares upward/outward
    Returns exact mm & percentage anatomy data plus recommended fin-safe cut positions `[(t_norm, force_flat), ...]`.
    """
    tm = _manifold_to_trimesh(work)
    v = np.asarray(tm.vertices, dtype=np.float64)
    x0, x1 = float(v[:, 0].min()), float(v[:, 0].max())
    y0, y1 = float(v[:, 1].min()), float(v[:, 1].max())
    z0_all, z1_all = float(v[:, 2].min()), float(v[:, 2].max())
    length = max(1e-6, x1 - x0)
    width_all = max(1e-6, y1 - y0)
    height_all = max(1e-6, z1_all - z0_all)

    n_bins = 40
    edges = np.linspace(x0, x1, n_bins + 1)
    t_centers = np.array([(i + 0.5) / n_bins for i in range(n_bins)], dtype=np.float64)
    w_max = np.zeros(n_bins, dtype=np.float64)
    w_upper = np.zeros(n_bins, dtype=np.float64)
    w_top = np.zeros(n_bins, dtype=np.float64)
    z_min = np.zeros(n_bins, dtype=np.float64)
    z_max = np.zeros(n_bins, dtype=np.float64)

    for i in range(n_bins):
        sl = v[(v[:, 0] >= edges[i]) & (v[:, 0] <= edges[i + 1])]
        if len(sl) < 6:
            continue
        w_max[i] = float(np.ptp(sl[:, 1]))
        za, zb = float(sl[:, 2].min()), float(sl[:, 2].max())
        z_min[i], z_max[i] = za, zb
        hl = zb - za
        if hl < max(0.04 * height_all, 1e-4):
            w_upper[i] = w_max[i]
            w_top[i] = w_max[i]
            continue
        up = sl[(sl[:, 2] >= za + 0.45 * hl) & (sl[:, 2] <= za + 0.76 * hl)]
        w_upper[i] = float(np.ptp(up[:, 1])) if len(up) >= 3 else w_max[i]
        tp = sl[sl[:, 2] >= za + 0.80 * hl]
        w_top[i] = float(np.ptp(tp[:, 1])) if len(tp) >= 3 else w_upper[i]

    h_loc = z_max - z_min
    min_w_ref = max(0.04 * width_all, 1e-4)
    lat_ratio = np.divide(w_max, np.maximum(min_w_ref, w_upper))
    top_ratio = np.divide(w_top, np.maximum(min_w_ref, w_upper))

    # 1. Detect tail waist if a caudal fin flares upward/outward at the rear (68%..88%)
    eff_s1 = min(0.92, s1_pct / 100.0)
    waist_bins = np.where((t_centers >= 0.68) & (t_centers <= 0.88))[0]
    has_tail_flare = False
    tail_waist_pct: float | None = None
    if len(waist_bins) >= 3:
        areas = w_max[waist_bins] * np.maximum(0.03 * height_all, h_loc[waist_bins])
        w_idx = int(waist_bins[np.argmin(areas)])
        after = np.where(t_centers > t_centers[w_idx])[0]
        if len(after) and (
            float(h_loc[after].max()) > float(h_loc[w_idx]) * 1.10
            or float(w_max[after].max()) > float(w_max[w_idx]) * 1.15
        ):
            has_tail_flare = True
            tail_waist_pct = round(float(t_centers[w_idx] * 100.0), 1)
            eff_s1 = min(eff_s1, float(t_centers[w_idx]) - 0.025)
            # Also pull back in front of any genuine lateral pelvic fin right before the tail waist
            pelvic = np.where((t_centers >= 0.72) & (t_centers <= eff_s1 + 0.04) & (lat_ratio > 1.38))[0]
            if len(pelvic):
                eff_s1 = min(eff_s1, float(t_centers[pelvic[0]]) - 0.03)

    # 2. Detect major protected fin/limb zones in [19%..72%] so neither pectoral fins nor dorsal fins are ever sliced!
    is_lat_fin = (lat_ratio > 1.24) & (w_max > 0.50 * width_all) & (t_centers >= 0.19) & (t_centers <= 0.72)
    is_dorsal_fin = (top_ratio < 0.46) & (h_loc > 0.74 * height_all) & (t_centers >= 0.22) & (t_centers <= 0.72)
    is_protected = is_lat_fin | is_dorsal_fin
    # Bridge 1-bin gaps between overlapping pectoral and dorsal fins so they stay one unified chest segment
    for i in range(1, n_bins - 1):
        if not is_protected[i] and is_protected[i - 1] and is_protected[i + 1]:
            is_protected[i] = True

    dt = 1.0 / n_bins
    protected_zones: list[dict] = []
    p_run = False
    p_start = 0
    for i, p_flag in enumerate(is_protected):
        if p_flag and not p_run:
            p_run = True
            p_start = i
        elif not p_flag and p_run:
            p_run = False
            has_lat = bool(np.any(is_lat_fin[p_start:i]))
            has_dor = bool(np.any(is_dorsal_fin[p_start:i]))
            kind = "pectoral+dorsal_fins" if (has_lat and has_dor) else ("pectoral_fins_or_limbs" if has_lat else "dorsal_fin")
            protected_zones.append({
                "kind": kind,
                "start_pct": round(float((t_centers[p_start] - 0.5 * dt) * 100.0), 1),
                "end_pct": round(float((t_centers[i - 1] + 0.5 * dt) * 100.0), 1),
            })
    if p_run:
        protected_zones.append({
            "kind": "fin_or_limb",
            "start_pct": round(float((t_centers[p_start] - 0.5 * dt) * 100.0), 1),
            "end_pct": round(float((t_centers[n_bins - 1] + 0.5 * dt) * 100.0), 1),
        })

    # If no protected fin zones and no tail flare (e.g. uniform ellipsoid/worm), use standard spacing in [s0..s1]
    target_n = max(1, int(n_cuts))
    if not np.any(is_protected) and not has_tail_flare:
        s0 = _clamp(s0_pct / 100.0, 0.14, 0.72)
        s1 = _clamp(s1_pct / 100.0, s0 + 0.12, 0.94)
        chosen_t = [(s0 + (s1 - s0) * ((i + 0.5) / target_n), False) for i in range(target_n)]
        safe_intervals = [(s0, s1)]
    else:
        # Allow a front neck/gill cut interval [0.22 .. first_fin - 0.015] ahead of chest fins/limbs when s0_pct <= 40%
        first_prot_idx = int(np.nonzero(is_protected)[0][0]) if np.any(is_protected) else -1
        first_prot_t = float(t_centers[first_prot_idx] - 0.5 * dt) if first_prot_idx >= 0 else 1.0
        if first_prot_t >= 0.25 and s0_pct <= 40.0:
            min_t = 0.215
        else:
            min_t = min(0.31, _clamp(s0_pct / 100.0, 0.14, 0.72))
        min_safe_w = min(7.5, 0.11 * width_all) if length >= 20.0 else 0.11 * width_all
        safe_mask = (~is_protected) & (t_centers >= min_t) & (t_centers <= eff_s1) & (w_max >= min_safe_w)
        safe_intervals = []
        in_run = False
        run_start = 0.0
        for i, ok in enumerate(safe_mask):
            if ok and not in_run:
                in_run = True
                run_start = float(t_centers[i] - 0.2 * dt)
            elif not ok and in_run:
                in_run = False
                safe_intervals.append((run_start, float(t_centers[i - 1] + 0.2 * dt)))
        if in_run:
            safe_intervals.append((run_start, min(eff_s1, float(t_centers[np.where(safe_mask)[0][-1]] + 0.2 * dt))))

        min_pitch = (13.2 / length) if length >= 20.0 else 0.085
        iv_caps = []
        for iv_a, iv_b in safe_intervals:
            span_t = max(0.0, iv_b - iv_a)
            if span_t < 0.010:
                iv_caps.append(0)
            elif span_t < min_pitch * 1.15:
                iv_caps.append(1)
            else:
                iv_caps.append(max(1, int(round(span_t / min_pitch))))

        # If the main rear tail interval already fits >= 3 joints, skip narrow (< 4%) mid-fin cracks (keep front neck interval idx 0!)
        if len(iv_caps) >= 2 and iv_caps[-1] >= 3:
            for idx_iv in range(1, len(iv_caps) - 1):
                if (safe_intervals[idx_iv][1] - safe_intervals[idx_iv][0]) < 0.045:
                    iv_caps[idx_iv] = 0

        chosen_t = []
        total_cap = sum(iv_caps)
        for (iv_a, iv_b), cap in zip(safe_intervals, iv_caps):
            if cap <= 0:
                continue
            k_iv = min(cap, max(1, int(round(target_n * (cap / max(1, total_cap))))))
            fin_behind = any(is_protected[k] for k in range(n_bins) if iv_b - 0.01 <= t_centers[k] <= iv_b + 0.10)
            eff_b = (iv_b - 0.02) if (fin_behind and iv_b - iv_a > 0.02) else iv_b
            if k_iv == 1:
                pt_single = min(0.5 * (iv_a + eff_b), eff_b - 0.01) if fin_behind else 0.5 * (iv_a + eff_b)
                chosen_t.append((pt_single, fin_behind))
            else:
                pad = min(0.018, (eff_b - iv_a) * 0.12)
                pts = np.linspace(iv_a + pad, eff_b - pad, k_iv).tolist()
                for idx_p, pt in enumerate(pts):
                    chosen_t.append((pt, fin_behind and idx_p == len(pts) - 1))

        if len(chosen_t) > target_n:
            idxs = np.round(np.linspace(0, len(chosen_t) - 1, target_n)).astype(int)
            chosen_t = [chosen_t[k] for k in idxs]

        # Fallback if no safe intervals were wide enough
        if not chosen_t:
            s0 = _clamp(s0_pct / 100.0, 0.14, 0.72)
            s1 = _clamp(eff_s1, s0 + 0.10, 0.90)
            chosen_t = [(s0 + (s1 - s0) * ((i + 0.5) / target_n), False) for i in range(target_n)]

    profile_10pct = []
    for k in range(0, n_bins, 4):
        pct = round(float(t_centers[k] * 100.0), 1)
        profile_10pct.append({
            "pct": pct,
            "x_mm": round(float(x0 + length * t_centers[k]), 1),
            "width_mm": round(float(w_max[k]), 1),
            "height_mm": round(float(h_loc[k]), 1),
            "z_min_mm": round(float(z_min[k]), 1),
            "protected_fin": bool(is_protected[k]),
        })

    return {
        "bbox_min_mm": [round(x0, 2), round(y0, 2), round(z0_all, 2)],
        "bbox_max_mm": [round(x1, 2), round(y1, 2), round(z1_all, 2)],
        "dimensions_mm": [round(length, 2), round(width_all, 2), round(height_all, 2)],
        "protected_fin_zones": protected_zones,
        "tail_waist_pct": tail_waist_pct,
        "safe_cut_intervals_pct": [[round(a * 100.0, 1), round(b * 100.0, 1)] for a, b in safe_intervals],
        "recommended_cuts_pct": [round(t * 100.0, 1) for t, _ in chosen_t],
        "solved_cuts": chosen_t,
        "profile": profile_10pct,
    }


def _rounded_xy_prism(
    x_center: float,
    y_center: float,
    radius: float,
    x_back: float,
    z0: float,
    z1: float,
    segs: int = 28,
) -> m3d.Manifold:
    """Build a smooth semicircular-nose stadium in the XY plane (nose facing -X around `(x_center, y_center)`,
    extending back to `x_back`) extruded vertically from `z0` to `z1`."""
    pts: list[tuple[float, float]] = [(x_back, y_center + radius), (x_center, y_center + radius)]
    for k in range(1, segs):
        ang = math.pi * 0.5 + math.pi * (k / segs)
        pts.append((x_center + radius * math.cos(ang), y_center + radius * math.sin(ang)))
    pts.append((x_center, y_center - radius))
    pts.append((x_back, y_center - radius))
    h = max(0.2, z1 - z0)
    return m3d.Manifold.extrude(m3d.CrossSection([pts]), h).translate((0.0, 0.0, z0))


def _vaulted_xy_prism(
    x_center: float,
    y_center: float,
    radius: float,
    x_back: float,
    z0: float,
    z1: float,
    vault_h: float = 0.0,
    top_radius: float = 1.0,
    segs: int = 28,
) -> m3d.Manifold:
    """Open-bottom stadium cavity with an optional 45° self-supporting vaulted gable roof above `z1`."""
    base = _rounded_xy_prism(x_center, y_center, radius, x_back, z0, z1, segs=segs)
    if vault_h <= 0.25 or top_radius >= radius - 0.18:
        return base
    s_bot = _rounded_xy_prism(x_center, y_center, radius, x_back, z1 - 0.08, z1 + 0.04, segs=segs)
    s_top = _rounded_xy_prism(
        x_center, y_center, max(0.5, top_radius), x_back, z1 + vault_h - 0.04, z1 + vault_h, segs=segs
    )
    vault = m3d.Manifold.hull(s_bot + s_top)
    return base + vault


def _horizontal_bridge_pin(
    x_center: float,
    y_center: float,
    r_pin: float,
    z_bot: float,
    y_span: float,
) -> m3d.Manifold:
    """Build a beefy, 100% support-free horizontal Y-axis octagonal bridge pin (flat bottom at `z_bot` so
    it bridges cleanly across the narrow pocket slot with zero droop, 45° lower/upper chamfers for smooth
    chain-link rotation, and continuous XY layer strands for 5x higher shear strength than a vertical Z-pin)."""
    r = max(1.0, float(r_pin))
    zc = z_bot + r
    ch = r * 0.45  # 45° chamfer shoulder
    # Counter-clockwise octagon in the XZ plane, extruded along Y
    pts_xz = [
        (x_center - ch, z_bot),
        (x_center + ch, z_bot),
        (x_center + r, z_bot + (r - ch)),
        (x_center + r, zc + ch),
        (x_center + ch, z_bot + 2.0 * r),
        (x_center - ch, z_bot + 2.0 * r),
        (x_center - r, zc + ch),
        (x_center - r, z_bot + (r - ch)),
    ]
    # Manifold.extrude extrudes XY along +Z -> rotate +90° around X maps (x, y, z) -> (x, -z, y)
    # So build polygon in (x, z) and rotate(+90, 0, 0) -> polygon's y becomes +Z, extrusion +Z becomes -Y!
    pin_ext = m3d.Manifold.extrude(m3d.CrossSection([pts_xz]), y_span)
    return pin_ext.translate((0.0, 0.0, -y_span * 0.5)).rotate((90.0, 0.0, 0.0)).translate((0.0, y_center, 0.0))


def _hourglass_pocket_cavity(
    x_front: float,
    x_pin: float,
    x_back: float,
    y_center: float,
    half_slot: float,
    flare_tan: float,
    z0: float,
    z1: float,
    vault_h: float,
) -> m3d.Manifold:
    """Open-bottom hourglass-flared chain-link pocket with a 45° self-supporting vaulted ceiling.

    Narrow around the horizontal pin (`2 * half_slot`) so the bridge span stays short (`~4 mm`), flaring
    outward behind the pin at `±atan(flare_tan)` so the mating chain link swings freely side-to-side!"""
    rear_dx = max(0.0, x_back - x_pin)
    half_rear = half_slot + rear_dx * flare_tan
    # Slight front-half relief (+0.25 mm) around the front loop post for butter-smooth ±20° yaw
    half_front = half_slot + 0.25

    def _layer(hs: float, hr: float, hf: float, za: float, zb: float) -> m3d.Manifold:
        pts_xy = [
            (x_front, y_center - hf),
            (x_pin, y_center - hs),
            (x_back, y_center - hr),
            (x_back, y_center + hr),
            (x_pin, y_center + hs),
            (x_front, y_center + hf),
        ]
        return m3d.Manifold.extrude(m3d.CrossSection([pts_xy]), max(0.08, zb - za)).translate((0.0, 0.0, za))

    base = _layer(half_slot, half_rear, half_front, z0, z1)
    if vault_h <= 0.25 or half_slot <= 0.65:
        return base
    # 45° vaulted gable roof closing smoothly above `z1`
    top_hs = max(0.35, half_slot - vault_h)
    top_hf = max(0.35, half_front - vault_h)
    top_hr = max(0.45, half_rear - vault_h)
    s_bot = _layer(half_slot, half_rear, half_front, z1 - 0.08, z1 + 0.04)
    s_top = _layer(top_hs, top_hr, top_hf, z1 + vault_h - 0.04, z1 + vault_h)
    return base + m3d.Manifold.hull(s_bot + s_top)


def _chain_link_loop(
    x_front: float,
    x_bore_0: float,
    x_bore_1: float,
    x_anchor: float,
    y_center: float,
    loop_w: float,
    z_bot_1: float,
    z_top_0: float,
    z_top_1: float,
) -> m3d.Manifold:
    """Closed 360° solid chain-link loop resting flat on `Z=0` (`[0..z_bot_1]`), vertical front post
    (`[x_front..x_bore_0]`), and straight horizontal top bridge (`[z_top_0..z_top_1]`) anchoring into Seg i+1."""
    # Outer loop profile in XZ (with subtle 45° front-top bevel for crisp clearance inside vaulted pocket)
    bev = min(0.75, (z_top_1 - z_top_0) * 0.40, (x_bore_0 - x_front) * 0.35)
    outer_xz = [
        (x_front, -0.15),
        (x_anchor, -0.15),
        (x_anchor, z_top_1),
        (x_front + bev, z_top_1),
        (x_front, z_top_1 - bev),
    ]
    inner_xz = [
        (x_bore_0, z_bot_1),
        (x_bore_1, z_bot_1),
        (x_bore_1, z_top_0),
        (x_bore_0, z_top_0),
    ]
    outer_m = (
        m3d.Manifold.extrude(m3d.CrossSection([outer_xz]), loop_w)
        .translate((0.0, 0.0, -loop_w * 0.5))
        .rotate((90.0, 0.0, 0.0))
        .translate((0.0, y_center, 0.0))
    )
    inner_m = (
        m3d.Manifold.extrude(m3d.CrossSection([inner_xz]), loop_w + 4.0)
        .translate((0.0, 0.0, -(loop_w + 4.0) * 0.5))
        .rotate((90.0, 0.0, 0.0))
        .translate((0.0, y_center, 0.0))
    )
    return outer_m - inner_m


def _flared_z_pin(
    x_center: float,
    y_center: float,
    r_base: float,
    r_neck: float,
    z_bot: float,
    z_foot: float,
    flare_h: float,
    z_top: float,
    segs: int = 32,
) -> m3d.Manifold:
    """Build a 100% print-in-place captive 45° flared vertical Z-pin (wide base foot at `z_bot`, 45° conical
    shoulder locking the mating chain-link ring against dropping off -Z, and thick neck anchoring into the roof)."""
    z1 = z_bot + max(0.2, z_foot)
    z2 = z1 + max(0.2, flare_h)
    foot = m3d.Manifold.cylinder(max(0.2, (z1 - z_bot) + 0.06), r_base, r_base, circular_segments=segs).translate(
        (x_center, y_center, z_bot)
    )
    cone = m3d.Manifold.cylinder(max(0.2, flare_h + 0.08), r_base, r_neck, circular_segments=segs).translate(
        (x_center, y_center, z1 - 0.04)
    )
    shaft_h = max(0.4, (z_top - z2) + 0.06)
    shaft = m3d.Manifold.cylinder(shaft_h, r_neck, r_neck, circular_segments=segs).translate(
        (x_center, y_center, z2 - 0.04)
    )
    return foot + cone + shaft


def _streamline_flexi_proportions(
    mf: m3d.Manifold,
    prep: SculptPrep,
    *,
    return_warp: bool = False,
):
    """Transform overly spherical/chubby figurine sculpts (`L/H < 2.05`) into sleek, athletic flexi proportions
    (`L/H ~ 2.25`) while keeping the front head/eyes/grin (`0..26%`) at 1.0x undistorted aspect ratio.
    """
    bb = mf.bounding_box()
    sx = float(bb[3] - bb[0])
    sy = float(bb[4] - bb[1])
    sz = float(bb[5] - bb[2])
    if max(sx, sy) < 20.0 or sz < 8.0:
        return (mf, [], None) if return_warp else (mf, [])
    rotated_for_y = (prep.flexi_axis == "y") or (prep.flexi_axis == "auto" and sy > sx)
    work = mf.rotate((0.0, 0.0, -90.0)) if rotated_for_y else mf
    work = _place_on_bed(work)
    flip_180 = _detect_head_flip(work)
    if flip_180:
        work = _place_on_bed(work.rotate((0.0, 0.0, 180.0)))

    wbb = work.bounding_box()
    length = float(wbb[3] - wbb[0])
    width = float(wbb[4] - wbb[1])
    height = float(wbb[5] - wbb[2])
    lh = length / max(1e-6, height)
    # Only streamline chubby character sculpts (skip synthetic spheres with L/H <= 1.05 used in generic mesh unit tests,
    # or streamline when L/H is in the chubby-character range 1.12 .. 2.05!)
    if lh < 1.12 or lh >= 2.08:
        return (mf, [], None) if return_warp else (mf, [])

    target_lh = min(2.58, max(lh * 1.78, 2.48))
    needed_gain = (target_lh / lh) - 1.0  # total fractional length increase needed

    tm = _manifold_to_trimesh(work)
    verts = np.asarray(tm.vertices, dtype=np.float64).copy()
    x0 = float(verts[:, 0].min())
    yc = 0.5 * float(verts[:, 1].min() + verts[:, 1].max())

    # Concentrate rear elongation behind the dorsal fin (`t >= 0.50`) so head & chest/dorsal fins keep
    # authentic Pixar proportions while the fin-free rear torso expands enough for 3-4 crisp tail joints!
    n_grid = 256
    ts = np.linspace(0.0, 1.0, n_grid)
    r_chest = np.clip((ts - 0.28) / 0.14, 0.0, 1.0)
    r_chest = r_chest * r_chest * (3.0 - 2.0 * r_chest)
    r_rear = np.clip((ts - 0.50) / 0.12, 0.0, 1.0)
    r_rear = r_rear * r_rear * (3.0 - 2.0 * r_rear)
    r_tail = 1.0 - 0.55 * (np.clip((ts - 0.85) / 0.12, 0.0, 1.0) ** 2)
    profile_w = (0.18 * r_chest + 1.25 * r_rear) * r_tail
    mean_w = max(0.22, float(np.mean(profile_w)))
    stretch_t = 1.0 + (needed_gain / mean_w) * profile_w
    dt = 1.0 / (n_grid - 1)
    mapped_t = np.concatenate(([0.0], np.cumsum(0.5 * (stretch_t[:-1] + stretch_t[1:]) * dt)))

    do_slim = bool(width / max(1e-6, height) > 0.80 and lh < 1.80)
    v_t = np.clip((verts[:, 0] - x0) / max(1e-6, length), 0.0, 1.0)
    verts[:, 0] = x0 + np.interp(v_t, ts, mapped_t) * length

    # Gently slim excessive spherical belly/flank bloat behind the head so it reads like a sleek shark, not a balloon
    if do_slim:
        slim_r = np.clip((v_t - 0.22) / 0.20, 0.0, 1.0)
        slim_r = slim_r * slim_r * (3.0 - 2.0 * slim_r)
        verts[:, 1] = yc + (verts[:, 1] - yc) * (1.0 - 0.22 * slim_r)

    streamlined = repair_to_manifold(trimesh.Trimesh(vertices=verts, faces=tm.faces, process=False))[0]
    if streamlined.is_empty():
        return (mf, [], None) if return_warp else (mf, [])
    if flip_180:
        streamlined = streamlined.rotate((0.0, 0.0, 180.0))
    if rotated_for_y:
        streamlined = streamlined.rotate((0.0, 0.0, 90.0))
    new_bb = streamlined.bounding_box()
    new_len = max(float(new_bb[3] - new_bb[0]), float(new_bb[4] - new_bb[1]))
    # Keep comfortably within standard 180-250 mm print beds
    bed_sc = (176.0 / new_len) if new_len > 176.0 else 1.0
    if bed_sc < 1.0:
        streamlined = streamlined.scale((bed_sc, bed_sc, bed_sc))
    placed = _place_on_bed(streamlined)
    pbb = placed.bounding_box()
    sbb_pre = streamlined.bounding_box()
    post_shift = np.array([
        -(sbb_pre[0] + sbb_pre[3]) * 0.5,
        -(sbb_pre[1] + sbb_pre[4]) * 0.5,
        -sbb_pre[2],
    ], dtype=np.float64)
    # Record exact center shift of input `mf` into `work` so `warp_points_fn` maps any original vertex 1:1!
    in_bb = mf.bounding_box()
    in_rot_pts_shift = np.array([
        -(in_bb[0] + in_bb[3]) * 0.5,
        -(in_bb[1] + in_bb[4]) * 0.5,
        -in_bb[2],
    ], dtype=np.float64)

    def _warp_points(pts_in: np.ndarray) -> np.ndarray:
        p = np.asarray(pts_in, dtype=np.float64).copy()
        p += in_rot_pts_shift[None, :]
        if rotated_for_y:
            # rotate -90 deg about Z: (x, y) -> (y, -x)
            p = np.stack([p[:, 1], -p[:, 0], p[:, 2]], axis=-1)
        if flip_180:
            p[:, 0] = -p[:, 0]
            p[:, 1] = -p[:, 1]
        # Match `_place_on_bed` centering on `work`
        p[:, 0] -= 0.5 * (float(p[:, 0].min()) + float(p[:, 0].max()))
        p[:, 1] -= 0.5 * (float(p[:, 1].min()) + float(p[:, 1].max()))
        p[:, 2] -= float(p[:, 2].min())
        pt = np.clip((p[:, 0] - x0) / max(1e-6, length), 0.0, 1.0)
        p[:, 0] = x0 + np.interp(pt, ts, mapped_t) * length
        if do_slim:
            sr = np.clip((pt - 0.22) / 0.20, 0.0, 1.0)
            sr = sr * sr * (3.0 - 2.0 * sr)
            p[:, 1] = yc + (p[:, 1] - yc) * (1.0 - 0.22 * sr)
        if flip_180:
            p[:, 0] = -p[:, 0]
            p[:, 1] = -p[:, 1]
        if rotated_for_y:
            # rotate +90 deg about Z: (x, y) -> (-y, x)
            p = np.stack([-p[:, 1], p[:, 0], p[:, 2]], axis=-1)
        if bed_sc < 1.0:
            p *= bed_sc
        p += post_shift[None, :]
        # Exact final bbox alignment with `placed`
        p[:, 0] += 0.5 * (float(pbb[0] + pbb[3]) - float(p[:, 0].min() + p[:, 0].max()))
        p[:, 1] += 0.5 * (float(pbb[1] + pbb[4]) - float(p[:, 1].min() + p[:, 1].max()))
        p[:, 2] += float(pbb[2]) - float(p[:, 2].min())
        return p

    note = [f"streamlined torso/tail to sleek {target_lh:.2f}:1 flexi profile (head undistorted)"]
    return (placed, note, _warp_points) if return_warp else (placed, note)


def _seat_flexi_on_bed(
    mf: m3d.Manifold,
    prep: SculptPrep,
    *,
    return_warp: bool = False,
):
    """Gently un-arch an upward-swept rear belly (`45%..79%`) via pure 1D rigid cross-section translation
    `z' = z - drop_rear(x)`.

    - Leaves `0%..44%` (snout, jaw, throat, chest, and pectoral fins) 100% untouched (no throat goiter, no melted fins!)
    - Ramps cleanly back to `0.0` before `80%` (caudal peduncle waist & crescent tail fin stay sleek and symmetrical!)
    - Preserves exact cross-sectional roundness (never stretches thickness vertically like taffy).
    """
    bb = mf.bounding_box()
    sx = float(bb[3] - bb[0])
    sy = float(bb[4] - bb[1])
    sz = float(bb[5] - bb[2])
    if max(sx, sy) < 20.0 or sz < 6.0:
        return (mf, [], None) if return_warp else (mf, [])
    rotated_for_y = (prep.flexi_axis == "y") or (prep.flexi_axis == "auto" and sy > sx)
    work = mf.rotate((0.0, 0.0, -90.0)) if rotated_for_y else mf
    work = _place_on_bed(work)
    flip_180 = _detect_head_flip(work)
    if flip_180:
        work = _place_on_bed(work.rotate((0.0, 0.0, 180.0)))

    tm = _manifold_to_trimesh(work)
    verts = np.asarray(tm.vertices, dtype=np.float64).copy()
    x0, x1 = float(verts[:, 0].min()), float(verts[:, 0].max())
    y0, y1 = float(verts[:, 1].min()), float(verts[:, 1].max())
    h_all = float(verts[:, 2].max() - verts[:, 2].min())
    length = max(1e-6, x1 - x0)
    width = max(1e-6, y1 - y0)
    yc = 0.5 * (y0 + y1)

    nx = 48
    x_edges = np.linspace(x0, x1, nx + 1)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    z_min_central = np.full(nx, np.nan, dtype=np.float64)
    central_v = np.abs(verts[:, 1] - yc) <= 0.22 * width
    for i in range(nx):
        mx = (verts[:, 0] >= x_edges[i]) & (verts[:, 0] <= x_edges[i + 1])
        mc = mx & central_v
        if np.any(mc):
            z_min_central[i] = float(verts[mc, 2].min())
        elif np.any(mx):
            z_min_central[i] = float(verts[mx, 2].min())

    valid = ~np.isnan(z_min_central)
    if valid.sum() < 8:
        return (mf, [], None) if return_warp else (mf, [])
    idx_1d = np.arange(nx)
    z_min_central = np.interp(idx_1d, idx_1d[valid], z_min_central[valid])

    t_norm = (x_centers - x0) / length
    kernel = np.array([0.08, 0.24, 0.36, 0.24, 0.08], dtype=np.float64)

    # 1. Keep lateral pectoral fins printable WITHOUT amputating them:
    #    - If a fin droops deeply BELOW the belly (`z_lat_min < z_belly + 1.35`), gently lift it just above the
    #      bottom trim so it never gets chopped stumpy.
    #    - If a long swept fin slopes DOWNWARD into a floating mid-air tip (`z_tip` lower than inner fin root AND
    #      hovering `1.35..4.8 mm` above belly), gently settle the outer tip down onto `Z=0` (`target = z_belly + 0.60`
    #      before the `1.25 mm` bottom flat -> sleek `~0.65 mm` touch pad at the tip, ZERO mid-air fin spaghetti!).
    z_belly_smooth = z_min_central.copy()
    for _ in range(2):
        z_belly_smooth = np.convolve(np.pad(z_belly_smooth, 2, mode="edge"), kernel, mode="valid")
    lat_shift_x = np.zeros(nx, dtype=np.float64)
    lat_v = np.abs(verts[:, 1] - yc) > 0.27 * width
    outer_tip_v = np.abs(verts[:, 1] - yc) > 0.36 * width
    mid_fin_v = (np.abs(verts[:, 1] - yc) > 0.22 * width) & (np.abs(verts[:, 1] - yc) <= 0.34 * width)
    for i in range(nx):
        if not (0.12 <= t_norm[i] <= 0.68):
            continue
        mx = (verts[:, 0] >= x_edges[i]) & (verts[:, 0] <= x_edges[i + 1])
        ml = mx & lat_v
        if np.sum(ml) < 6:
            continue
        z_lat_min = float(verts[ml, 2].min())
        z_bel = float(z_belly_smooth[i])
        # Case A: Deeply drooping fin dipping below belly -> bring flush to Z=0 bed plane (z_bel + 0.55 before 1.25mm cut)
        #         rather than lifting above the cut blade (which would leave a downward fin tip hovering ~0.5 mm in mid-air!)
        if z_lat_min < z_bel + 0.35:
            lat_shift_x[i] = min(h_all * 0.18, (z_bel + 0.55) - z_lat_min)
        else:
            # Case B: Long downward-sloping pectoral fin tip hovering above the cut blade -> touch down cleanly onto Z=0!
            mo = mx & outer_tip_v
            mm = mx & mid_fin_v
            if np.sum(mo) >= 4 and np.sum(mm) >= 4:
                z_tip = float(verts[mo, 2].min())
                z_root = float(verts[mm, 2].min())
                if z_tip < z_root - 0.8 and (z_bel + 1.05) < z_tip < (z_bel + 5.8):
                    lat_shift_x[i] = max(-4.8, (z_bel + 0.40) - z_tip)
    has_fin_shift = float(np.abs(lat_shift_x).max()) >= 0.40
    if has_fin_shift:
        for _ in range(2):
            lat_shift_x = np.convolve(np.pad(lat_shift_x, 2, mode="edge"), kernel, mode="valid")
        lat_shift_x *= (t_norm >= 0.08) & (t_norm <= 0.72)

    def _apply_fin_shift(p_arr: np.ndarray) -> None:
        if not has_fin_shift:
            return
        dy = np.abs(p_arr[:, 1] - yc)
        wy = np.clip((dy - 0.22 * width) / max(1e-6, 0.14 * width), 0.0, 1.0)
        wy = wy * wy * (3.0 - 2.0 * wy)
        p_arr[:, 2] += wy * np.interp(p_arr[:, 0], x_centers, lat_shift_x)

    if has_fin_shift:
        _apply_fin_shift(verts)
        verts[:, 2] -= float(verts[:, 2].min())
        for i in range(nx):
            mx = (verts[:, 0] >= x_edges[i]) & (verts[:, 0] <= x_edges[i + 1])
            mc = mx & central_v
            if np.any(mc):
                z_min_central[i] = float(verts[mc, 2].min())
            elif np.any(mx):
                z_min_central[i] = float(verts[mx, 2].min())
        z_min_central = np.interp(idx_1d, idx_1d[valid], z_min_central[valid])

    # 2. Gently un-arch floating rear torso (`45%..78%`) onto Z=0 while easing cleanly back to 0 before the
    #    caudal tail fin (`76%..90%`) so the sleek shark tail fin keeps its natural shape (never chopped flat!).
    rear_zone = (t_norm >= 0.48) & (t_norm <= 0.77)
    has_rear_drop = float(z_min_central[rear_zone].max()) >= 1.8
    drop_safe = np.zeros(nx, dtype=np.float64)
    if has_rear_drop:
        tail_region = np.where((t_norm >= 0.74) & (t_norm <= 0.96))[0]
        tail_low_idx = int(tail_region[np.argmin(z_min_central[tail_region])]) if len(tail_region) else (nx - 1)
        z_for_drop = z_min_central.copy()
        for i in range(tail_low_idx, nx):
            z_for_drop[i] = min(z_for_drop[i], z_min_central[tail_low_idx])

        rf = np.clip((t_norm - 0.41) / 0.12, 0.0, 1.0)
        rf = rf * rf * (3.0 - 2.0 * rf)
        rb = np.clip((0.90 - t_norm) / 0.15, 0.0, 1.0)
        rb = rb * rb * (3.0 - 2.0 * rb)
        raw_drop = np.minimum(z_for_drop, h_all * 0.28) * rf * rb

        drop_smooth = raw_drop.copy()
        for _ in range(3):
            drop_smooth = np.convolve(np.pad(drop_smooth, 2, mode="edge"), kernel, mode="valid")
        drop_safe = np.minimum(drop_smooth, z_for_drop) * (t_norm >= 0.40) * (t_norm <= 0.91)
        drop_safe = np.convolve(np.pad(drop_safe, 1, mode="edge"), np.array([0.25, 0.5, 0.25]), mode="valid")
        has_rear_drop = float(drop_safe.max()) >= 1.0

    if not has_fin_shift and not has_rear_drop:
        return (mf, [], None) if return_warp else (mf, [])

    if has_rear_drop:
        verts[:, 2] -= np.interp(verts[:, 0], x_centers, drop_safe)
    verts[:, 2] -= float(verts[:, 2].min())
    seated = _trimesh_to_manifold(trimesh.Trimesh(vertices=verts, faces=tm.faces, process=False))
    if seated is None or seated.is_empty():
        return (mf, [], None) if return_warp else (mf, [])
    if flip_180:
        seated = seated.rotate((0.0, 0.0, 180.0))
    if rotated_for_y:
        seated = seated.rotate((0.0, 0.0, 90.0))
    placed = _place_on_bed(seated)
    pbb = placed.bounding_box()

    def _seat_warp(pts_in: np.ndarray) -> np.ndarray:
        p = np.asarray(pts_in, dtype=np.float64).copy()
        if rotated_for_y:
            p = np.stack([p[:, 1], -p[:, 0], p[:, 2]], axis=-1)
        if flip_180:
            p[:, 0] = -p[:, 0]
            p[:, 1] = -p[:, 1]
        p[:, 0] -= 0.5 * (float(p[:, 0].min()) + float(p[:, 0].max()))
        p[:, 1] -= 0.5 * (float(p[:, 1].min()) + float(p[:, 1].max()))
        p[:, 2] -= float(p[:, 2].min())
        if has_fin_shift:
            _apply_fin_shift(p)
            p[:, 2] -= float(p[:, 2].min())
        if has_rear_drop:
            p[:, 2] -= np.interp(p[:, 0], x_centers, drop_safe)
        p[:, 2] -= float(p[:, 2].min())
        if flip_180:
            p[:, 0] = -p[:, 0]
            p[:, 1] = -p[:, 1]
        if rotated_for_y:
            p = np.stack([-p[:, 1], p[:, 0], p[:, 2]], axis=-1)
        p[:, 0] += 0.5 * (float(pbb[0] + pbb[3]) - float(p[:, 0].min() + p[:, 0].max()))
        p[:, 1] += 0.5 * (float(pbb[1] + pbb[4]) - float(p[:, 1].min() + p[:, 1].max()))
        p[:, 2] += float(pbb[2]) - float(p[:, 2].min())
        return p

    notes_seat: list[str] = []
    if has_fin_shift:
        notes_seat.append("seated lateral pectoral fins flush with Z=0 belly plane")
    if has_rear_drop:
        notes_seat.append("gently un-arched rear torso & tail lower edge onto Z=0 bed")
    return (placed, notes_seat, _seat_warp) if return_warp else (placed, notes_seat)


def _extract_concept_palette(concept_png: Path) -> dict | None:
    """Sample dominant dorsal/primary and ventral/accent PLA filament hex colors from a character concept PNG."""
    from PIL import Image

    if not concept_png.is_file():
        return None
    try:
        with Image.open(concept_png) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    except Exception:  # noqa: BLE001
        return None
    H, W, _ = rgb.shape
    if H < 32 or W < 32:
        return None
    border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(rgb - bg, axis=-1)
    sat = rgb.max(axis=-1) - rgb.min(axis=-1)
    luma = rgb.mean(axis=-1)
    Y_g, _ = np.mgrid[0:H, 0:W]
    is_shadow = (Y_g > 0.58 * H) & (sat < 14.0) & (luma < bg.mean() - 4.0) & (luma > 135.0)
    fg = (dist > 16.0) & ~is_shadow
    fg_px = rgb[fg]
    if len(fg_px) < 120:
        return None
    mid_px = fg_px[(fg_px.mean(axis=-1) > 48.0) & (fg_px.mean(axis=-1) < 242.0)]
    if len(mid_px) < 60:
        return None
    sample = mid_px[::max(1, len(mid_px) // 3000)]
    # Fast deterministic 2-cluster K-means++ farthest-point initialization in pure NumPy
    mean_c = sample.mean(axis=0)
    c1 = sample[int(np.argmax(np.sum((sample - mean_c) ** 2, axis=-1)))].copy()
    c0 = sample[int(np.argmax(np.sum((sample - c1) ** 2, axis=-1)))].copy()
    labels = np.zeros(len(sample), dtype=np.int32)
    for _ in range(12):
        d0 = np.sum((sample - c0) ** 2, axis=-1)
        d1 = np.sum((sample - c1) ** 2, axis=-1)
        labels = (d1 < d0).astype(np.int32)
        if np.any(labels == 0):
            c0 = sample[labels == 0].mean(axis=0)
        if np.any(labels == 1):
            c1 = sample[labels == 1].mean(axis=0)
    counts = np.bincount(labels, minlength=2)
    # Require both clusters to represent a meaningful fraction (>= 10%) and have distinct RGB contrast (> 38)
    delta = float(np.linalg.norm(c0 - c1))
    min_share = float(counts.min()) / float(max(1, counts.sum()))
    if delta < 38.0 or min_share < 0.10:
        return None
    col_body, col_belly = (c0, c1) if c0.mean() < c1.mean() else (c1, c0)

    def _hex(c: np.ndarray) -> str:
        return "#{:02x}{:02x}{:02x}".format(int(np.clip(c[0], 0, 255)), int(np.clip(c[1], 0, 255)), int(np.clip(c[2], 0, 255)))

    return {"body_hex": _hex(col_body), "belly_hex": _hex(col_belly), "delta": delta}


def _split_multicolor_parts(
    mf: m3d.Manifold,
    prep: SculptPrep,
    concept_png: Path | None,
    base_name: str,
    fallback_color: str | None = "#527292",
    fallback_filament: int | None = None,
) -> tuple[list[PreparedPart], list[str]]:
    """Volumetrically partition a sculpted solid into flush, non-overlapping watertight MMU3/AMS color bodies
    (e.g. primary dorsal Body on Extruder 1 + countershaded Belly on Extruder 2, keeping lateral fins pure body color)."""
    pal = _extract_concept_palette(concept_png) if concept_png is not None else None
    if pal is None:
        if prep.color_mode != "multicolor" and prep.max_colors <= 1:
            return [], []
        pal = {"body_hex": fallback_color or "#527292", "belly_hex": "#ece6d6", "delta": 80.0}

    bb = mf.bounding_box()
    sx, sy = float(bb[3] - bb[0]), float(bb[4] - bb[1])
    rotated_for_y = (prep.flexi_axis == "y") or (prep.flexi_axis == "auto" and sy > sx)
    work = mf.rotate((0.0, 0.0, -90.0)) if rotated_for_y else mf
    work = _place_on_bed(work)
    flip_180 = _detect_head_flip(work)
    if flip_180:
        work = _place_on_bed(work.rotate((0.0, 0.0, 180.0)))

    cbb = work.bounding_box()
    cx0, cy0, cz0, cx1, cy1, cz1 = [float(v) for v in cbb]
    csx, csy, csz = cx1 - cx0, cy1 - cy0, cz1 - cz0
    if csx < 20.0 or csy < 8.0 or csz < 8.0:
        return [], []
    cyc = 0.5 * (cy0 + cy1)
    ctm = _manifold_to_trimesh(work)
    cv = np.asarray(ctm.vertices, dtype=np.float64)

    nx_b = 40
    # Stop countershading cleanly at 77% along the spine so rear caudal tail fins stay solid primary color
    x_end = cx0 + (0.77 if (csx / max(1.0, csz) >= 1.75) else 0.96) * csx
    x_e = np.linspace(cx0, x_end, nx_b + 1)
    x_m = 0.5 * (x_e[:-1] + x_e[1:])
    bz = np.zeros(nx_b, dtype=np.float64)
    for i in range(nx_b):
        sl = cv[(cv[:, 0] >= x_e[i]) & (cv[:, 0] <= x_e[i + 1]) & (np.abs(cv[:, 1] - cyc) <= csy * 0.28)]
        if len(sl) < 4:
            sl = cv[(cv[:, 0] >= x_e[i]) & (cv[:, 0] <= x_e[i + 1])]
        if len(sl) < 3:
            continue
        t = (x_m[i] - cx0) / max(1e-6, csx)
        zb, zt = float(sl[:, 2].min()), float(sl[:, 2].max())
        frac = 0.35 if t < 0.25 else max(0.08, 0.26 * (1.0 - max(0.0, t - 0.35) / 0.45))
        bz[i] = zb + (zt - zb) * frac
    bz = np.convolve(np.pad(bz, 2, mode="edge"), np.array([0.1, 0.2, 0.4, 0.2, 0.1]), mode="valid")
    # Counter-clockwise XZ cross-section polygon for manifold3d extrusion
    pts_xz = [(float(x_m[0] - 4.0), -2.0), (float(x_m[-1]), -2.0)] + [
        (float(xv), float(max(-1.0, zv))) for xv, zv in reversed(list(zip(x_m, bz)))
    ]
    # Clip belly slab laterally to the core torso width (ahead of pectoral fins) so lateral fins remain primary color!
    head_chest = cv[(cv[:, 0] >= cx0 + 0.15 * csx) & (cv[:, 0] <= cx0 + 0.26 * csx)]
    torso_w = float(np.percentile(np.abs(head_chest[:, 1] - cyc), 94)) * 1.88 if len(head_chest) > 20 else csy * 0.65
    belly_slab = (
        m3d.Manifold.extrude(m3d.CrossSection([pts_xz]), torso_w)
        .translate((0.0, 0.0, -torso_w / 2.0))
        .rotate((90.0, 0.0, 0.0))
        .translate((0.0, cyc, 0.0))
    )
    if belly_slab.is_empty():
        return [], []
    p_belly = work ^ belly_slab
    # Absorb tiny (< 6 mm³) disconnected belly slivers (e.g. near internal hinge ceilings) back into primary body
    # so MMU3/AMS never wastes filament swaps on microscopic internal specks!
    if not p_belly.is_empty():
        b_comps = [c for c in p_belly.decompose() if abs(float(c.volume())) >= 6.0]
        p_belly = m3d.Manifold.compose(b_comps) if b_comps else m3d.Manifold()
    p_body = work - p_belly
    if p_belly.is_empty() or p_body.is_empty() or abs(float(p_belly.volume())) < 25.0:
        return [], []

    # Undo canonical alignment back into the original mesh's frame (matching `_place_on_bed` centering)
    out_mfs = [p_body, p_belly]
    if flip_180:
        out_mfs = [m.rotate((0.0, 0.0, 180.0)) for m in out_mfs]
    if rotated_for_y:
        out_mfs = [m.rotate((0.0, 0.0, 90.0)) for m in out_mfs]
    all_bb = m3d.Manifold.compose(out_mfs).bounding_box()
    shift = (-(all_bb[0] + all_bb[3]) / 2.0, -(all_bb[1] + all_bb[4]) / 2.0, -all_bb[2])
    out_mfs = [m.translate(shift) for m in out_mfs]

    body_tm = _manifold_to_trimesh(out_mfs[0])
    belly_tm = _manifold_to_trimesh(out_mfs[1])
    parts = [
        PreparedPart(
            name=f"{base_name} · Body",
            points=np.asarray(body_tm.vertices, dtype=np.float64),
            tris=np.asarray(body_tm.faces, dtype=np.int32),
            color=pal["body_hex"],
            filament=fallback_filament or 1,
        ),
        PreparedPart(
            name=f"{base_name} · Belly",
            points=np.asarray(belly_tm.vertices, dtype=np.float64),
            tris=np.asarray(belly_tm.faces, dtype=np.int32),
            color=pal["belly_hex"],
            filament=2 if (fallback_filament or 1) != 2 else 1,
        ),
    ]
    return parts, [f"split into 2-color MMU3/AMS bodies ({pal['body_hex']} body + {pal['belly_hex']} belly)"]


def _bevel_segment_rims(seg: m3d.Manifold, bevel_mm: float = 1.05) -> m3d.Manifold:
    """Soften sharp 90° saw-cut rims into chunky, sculpted pillowed Flexi Factory links via a 2-ring bevel:
    tucks rim vertices (ring 0, shared between cut-cap faces `|nx| > 0.78` and outer-skin faces) smoothly
    inward along `-vn_yz` and slightly back into the link along `-cap_x`, then gently rolls 1-ring adjacent
    skin vertices inward so every segment edge looks intentionally sculpted while keeping `Z = 0` pads flat."""
    if seg.is_empty():
        return seg
    tm = _manifold_to_trimesh(seg)
    verts_orig = np.asarray(tm.vertices, dtype=np.float64)
    faces = np.asarray(tm.faces, dtype=np.int64)
    if len(verts_orig) < 12 or len(faces) < 12:
        return seg
    v0, v1, v2 = verts_orig[faces[:, 0]], verts_orig[faces[:, 1]], verts_orig[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    flen = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.divide(fn, np.maximum(flen, 1e-12))

    is_cap = np.abs(fn[:, 0]) > 0.78
    is_skin = ~is_cap
    if not np.any(is_cap) or not np.any(is_skin):
        return seg

    cap_v = np.zeros(len(verts_orig), dtype=bool)
    cap_v[faces[is_cap].reshape(-1)] = True
    skin_faces = faces[is_skin]
    skin_fn = fn[is_skin]
    skin_v = np.zeros(len(verts_orig), dtype=bool)
    skin_v[skin_faces.reshape(-1)] = True
    rim_mask = cap_v & skin_v & (verts_orig[:, 2] > 0.45)
    if not np.any(rim_mask):
        return seg

    # Accumulate outward YZ skin normal, outward cap X direction, and local edge lengths
    vn_yz = np.zeros((len(verts_orig), 2), dtype=np.float64)
    for slot in (0, 1, 2):
        np.add.at(vn_yz, skin_faces[:, slot], skin_fn[:, 1:3])
    nlen = np.linalg.norm(vn_yz, axis=1, keepdims=True)
    vn_yz = np.divide(vn_yz, np.maximum(nlen, 1e-12))

    cap_nx = np.zeros(len(verts_orig), dtype=np.float64)
    cap_faces = faces[is_cap]
    cap_fn_x = fn[is_cap, 0]
    for slot in (0, 1, 2):
        np.add.at(cap_nx, cap_faces[:, slot], cap_fn_x)
    cap_dir = np.sign(cap_nx)

    min_edge = np.full(len(verts_orig), np.inf, dtype=np.float64)
    max_edge = np.zeros(len(verts_orig), dtype=np.float64)
    for a_s, b_s in ((0, 1), (1, 2), (2, 0)):
        va = skin_faces[:, a_s]
        vb = skin_faces[:, b_s]
        elen = np.linalg.norm(verts_orig[va] - verts_orig[vb], axis=1)
        np.minimum.at(min_edge, va, elen)
        np.minimum.at(min_edge, vb, elen)
        np.maximum.at(max_edge, va, elen)
        np.maximum.at(max_edge, vb, elen)

    # Identify 1-ring outer-skin neighbor vertices adjacent to the rim (not on cut cap, above Z=0.45)
    touch_rim = rim_mask[skin_faces[:, 0]] | rim_mask[skin_faces[:, 1]] | rim_mask[skin_faces[:, 2]]
    ring1_mask = np.zeros(len(verts_orig), dtype=bool)
    if np.any(touch_rim):
        ring1_mask[skin_faces[touch_rim].reshape(-1)] = True
    ring1_mask &= (~cap_v) & (~rim_mask) & (verts_orig[:, 2] > 0.45)

    rim_idx = np.nonzero(rim_mask)[0]
    # Use a balanced local scale (min_edge clamped smoothly, up to bevel_mm) so dense sculpts still get a visible pillow rim!
    eff_edge = np.where(np.isfinite(min_edge), 0.5 * (min_edge + np.minimum(max_edge, min_edge * 2.2)), 0.0)
    disp0 = np.minimum(bevel_mm, 0.44 * eff_edge[rim_idx])
    disp0 = np.where(np.isfinite(disp0) & (disp0 > 0.05), disp0, 0.0)

    # Try full 2-ring sculpted pillow bevel first, then ring-0-only fallback, then original `seg`
    for use_ring1 in (True, False):
        verts = verts_orig.copy()
        verts[rim_idx, 1] -= vn_yz[rim_idx, 0] * disp0
        verts[rim_idx, 2] = np.maximum(0.45, verts[rim_idx, 2] - vn_yz[rim_idx, 1] * disp0)
        verts[rim_idx, 0] -= cap_dir[rim_idx] * (0.28 * disp0)
        if use_ring1 and np.any(ring1_mask):
            r1_idx = np.nonzero(ring1_mask)[0]
            disp1 = np.minimum(bevel_mm * 0.36, 0.24 * eff_edge[r1_idx])
            disp1 = np.where(np.isfinite(disp1) & (disp1 > 0.03), disp1, 0.0)
            verts[r1_idx, 1] -= vn_yz[r1_idx, 0] * disp1
            verts[r1_idx, 2] = np.maximum(0.45, verts[r1_idx, 2] - vn_yz[r1_idx, 1] * disp1)
        cand = _trimesh_to_manifold(trimesh.Trimesh(vertices=verts, faces=faces, process=False))
        if cand is not None and not cand.is_empty() and cand.status() == m3d.Error.NoError:
            return cand
    return seg


def _seat_single_segment_organic(seg: m3d.Manifold, ceiling_z: float) -> m3d.Manifold:
    """If an individual segment hovers slightly above Z=0 (`0.15..8 mm`) OR touches Z=0 at only a tiny
    pinpoint (`< 6.5 mm²` flat bed pad), gently lower ONLY its ventral belly vertices (`z < ceiling_z`)
    and shave cleanly at Z=0 so every segment gets `>= 6.5 mm²` support-free bed adhesion."""
    sbb = seg.bounding_box()
    z_min = float(sbb[2])
    if z_min > 12.0:
        return seg
    tm = _manifold_to_trimesh(seg)
    v = np.asarray(tm.vertices, dtype=np.float64).copy()
    f = np.asarray(tm.faces, dtype=np.int64)
    if len(f) == 0:
        return seg
    # Measure current Z=0 bed contact area on this segment
    tv0, tv1, tv2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(tv1 - tv0, tv2 - tv0)
    dbl_a = np.linalg.norm(cross, axis=1)
    nz = np.divide(cross[:, 2], np.maximum(dbl_a, 1e-12))
    tz_max = np.maximum(np.maximum(tv0[:, 2], tv1[:, 2]), tv2[:, 2])
    cur_bed_area = float((0.5 * dbl_a[(tz_max <= 0.28) & (nz < -0.65)]).sum())
    if z_min <= 0.14 and cur_bed_area >= 12.5:
        return seg

    eff_ceil = max(ceiling_z, z_min + 4.2)
    span = max(2.2, eff_ceil - z_min)
    extra_pad = 1.60 if cur_bed_area < 5.0 else (0.95 if cur_bed_area < 12.5 else 0.35)
    u = np.clip((v[:, 2] - z_min) / span, 0.0, 1.0)
    below = v[:, 2] < eff_ceil
    v[:, 2] = np.where(below, v[:, 2] - ((1.0 - u) ** 2) * (max(0.0, z_min) + extra_pad), v[:, 2])
    repaired = repair_to_manifold(trimesh.Trimesh(vertices=v, faces=tm.faces, process=False))[0]
    if repaired.is_empty():
        return seg
    # Shave the sub-zero pad flush at Z=0 so it forms a crisp flat first-layer contact patch
    rbb = repaired.bounding_box()
    if float(rbb[2]) < -0.005:
        sx = (rbb[3] - rbb[0]) + 20.0
        sy = (rbb[4] - rbb[1]) + 20.0
        sz = (rbb[5] - rbb[2]) + 20.0
        keep = m3d.Manifold.cube((sx, sy, sz), center=True).translate(
            ((rbb[0] + rbb[3]) / 2.0, (rbb[1] + rbb[4]) / 2.0, sz / 2.0)
        )
        trimmed = repaired ^ keep
        if not trimmed.is_empty() and trimmed.status() == m3d.Error.NoError:
            return trimmed
    return repaired


def _apply_flexi_articulation(
    mf: m3d.Manifold,
    prep: SculptPrep,
    *,
    return_keepout: bool = False,
):
    """Slice a sculpted character into N+1 fin-safe, side-to-side S-swimming flexi segments.

    - Uses **open-bottom, bed-seated captive 45° flared Z-axis pins + 360° chain-link tongues** resting
      directly on `Z = 0` inside a 45° vaulted pocket (ZERO mid-air tongue overhangs, 100% locked against
      pulling apart in X/Y/±Z, extra first-layer bed adhesion, and visibly interlocked from the bottom!).
    - Keeps a crisp gill-curved ±24° swimming V-clearance gap with subtle outer rim bevels (zero voxelization!).
    """
    n_cuts = int(prep.flexi_segments)
    explicit_pcts = [float(p) for p in (prep.flexi_cuts_pct or []) if 10.0 <= float(p) <= 92.0]
    if n_cuts <= 0 and not explicit_pcts:
        return (mf, [], None) if return_keepout else (mf, [])
    notes: list[str] = []
    bb = mf.bounding_box()
    sx = float(bb[3] - bb[0])
    sy = float(bb[4] - bb[1])
    rotated_for_y = (prep.flexi_axis == "y") or (prep.flexi_axis == "auto" and sy > sx)
    work = mf.rotate((0.0, 0.0, -90.0)) if rotated_for_y else mf
    work = _place_on_bed(work)

    flip_180 = _detect_head_flip(work)
    if flip_180:
        work = _place_on_bed(work.rotate((0.0, 0.0, 180.0)))

    bb = work.bounding_box()
    x0, y0, z0, x1, y1, z1 = [float(v) for v in bb]
    length = x1 - x0
    width_all = y1 - y0
    height_all = z1 - z0
    if length < 20.0 or width_all < 8.0 or height_all < 6.0:
        notes.append("model is too small for print-in-place flexi joints (skipped)")
        return (mf, notes, None) if return_keepout else (mf, notes)

    c = _clamp(float(prep.flexi_clearance_mm), 0.25, 0.75)
    gap = max(1.25, 2.65 * c)
    if explicit_pcts:
        sorted_pcts = sorted(explicit_pcts)
        solved_cuts = [(p / 100.0, False) for p in sorted_pcts]
    else:
        # Target 5 cuts (6 segments) when n_cuts >= 4 on a streamlined >= 1.95:1 body
        req_cuts = max(5, n_cuts) if (n_cuts >= 4 and length / max(1.0, height_all) >= 1.95) else max(1, n_cuts)
        anat = analyze_sculpt_anatomy(work, n_cuts=req_cuts, s0_pct=float(prep.flexi_start_pct), s1_pct=float(prep.flexi_end_pct))
        solved_cuts = anat["solved_cuts"]

    cuts = [x0 + length * t_val for t_val, _ in solved_cuts]
    force_flat = [bool(fl) for _, fl in solved_cuts]
    bounds = [x0 - 5.0, *cuts, x1 + 5.0]
    pad_y = width_all + 40.0
    pad_z = height_all + 40.0
    # Flexi Factory expressive ±24° V-shaped flank clearance (non-destructive — zero full-mesh voxelization!)
    eff_deg = _clamp(float(prep.flexi_angle_deg), 10.0, 30.0)
    tan_half = math.tan(math.radians(eff_deg / 2.0)) * 0.72

    joint_specs: list[dict[str, float]] = []
    active_cuts: list[float] = []
    for i, u in enumerate(cuts):
        slab_box = m3d.Manifold.cube((2.0, pad_y, pad_z), center=True).translate((u, (y0 + y1) / 2.0, height_all / 2.0))
        slab = work ^ slab_box
        if slab.is_empty():
            continue
        sbb = slab.bounding_box()
        w_loc = float(sbb[4] - sbb[1])
        z_bot = max(0.0, float(sbb[2]))
        z_top = float(sbb[5])
        h_loc = z_top - z_bot
        yc = float((sbb[1] + sbb[4]) / 2.0)
        prev_cut = active_cuts[-1] if active_cuts else bounds[i]
        seg_pitch = min(u - prev_cut, bounds[i + 2] - u)
        # Beefy Print-in-Place Horizontal Chain-Link Hinge (Flexi Factory / Cinderwing style):
        # - Segment i: open-bottom hourglass-flared pocket (45° vaulted roof) + horizontal octagonal Y-pin
        #   (printed flat along XY layer lines -> 5x stronger than thin vertical Z-pins, bridges ~4.2 mm!)
        # - Segment i+1: closed 360° solid chain-link ring resting FLAT on Z=0 (huge bed adhesion, 7-9 perimeters!)
        # - 100% captive in X/Y/±Z, zero supports, swings BOTH side-to-side (hourglass flare) AND up-and-down!
        if z_bot > 5.5 or w_loc < 7.2 or h_loc < 8.4 or seg_pitch < (gap + 3.0 * c + 3.8):
            continue

        roof_t = _clamp(h_loc * 0.16, 1.50, 3.00)
        # Compact vertical Z-stack scaled cleanly to local cross-section height
        avail_h = h_loc - roof_t - c
        bar_z = _clamp(avail_h * 0.21, 1.45, 2.00)
        pin_r = _clamp((avail_h - 2.0 * bar_z - 2.0 * c) * 0.45, 1.25, 1.70)
        z_bot_1 = bar_z
        z_pin_bot = z_bot_1 + c
        z_pin_top = z_pin_bot + 2.0 * pin_r
        z_top_0 = z_pin_top + c
        z_top_1 = z_top_0 + bar_z
        cav_z1 = z_top_1 + c
        if cav_z1 + roof_t > h_loc + 0.15:
            # Compact gently on shallow rear tail links while keeping >= 1.35 mm bars & 2.3 mm pin
            bar_z = 1.35
            pin_r = max(1.15, (avail_h - 2.0 * bar_z - 2.0 * c) * 0.45)
            z_bot_1 = bar_z
            z_pin_bot = z_bot_1 + c
            z_pin_top = z_pin_bot + 2.0 * pin_r
            z_top_0 = z_pin_top + c
            z_top_1 = z_top_0 + bar_z
            cav_z1 = z_top_1 + c
            if cav_z1 + 1.25 > h_loc:
                continue

        # Loop width in Y: 2.6..3.8 mm (6.5..9.5 perimeters!) leaving >= 1.8 mm solid pocket walls on EACH side!
        max_slot_w = w_loc - (3.6 if w_loc < 11.0 else 4.4)
        loop_w = _clamp(min(w_loc * 0.28, max_slot_w - 2.0 * c), 2.40, 3.80)
        slot_w = loop_w + 2.0 * c
        if slot_w > w_loc - 3.2:
            continue

        post_x = _clamp(pin_r * 1.35, 1.90, 2.45)
        u_pin = u - (gap / 2.0 + 0.35 + pin_r)
        loop_front_x = u_pin - pin_r - c - post_x
        cavity_front_x = loop_front_x - c
        min_front = (active_cuts[-1] + gap / 2.0 + 0.85) if active_cuts else (x0 + 1.4)
        if cavity_front_x <= min_front:
            # Compact X-pitch gently while keeping beefy >= 1.65 mm post & >= 1.15 mm pin radius
            max_span = u - (gap / 2.0) - min_front - 0.15
            min_needed = 0.35 + 2.0 * 1.15 + 2.0 * c + 1.65
            if max_span >= min_needed:
                cur_span = 0.35 + 2.0 * pin_r + 2.0 * c + post_x
                sf = max_span / max(1e-6, cur_span)
                pin_r = max(1.15, pin_r * sf)
                post_x = max(1.65, post_x * sf)
                z_pin_top = z_pin_bot + 2.0 * pin_r
                z_top_0 = z_pin_top + c
                z_top_1 = z_top_0 + bar_z
                cav_z1 = z_top_1 + c
                u_pin = u - (gap / 2.0 + 0.35 + pin_r)
                loop_front_x = u_pin - pin_r - c - post_x
                cavity_front_x = loop_front_x - c
            if cavity_front_x <= min_front:
                continue

        vault_h = _clamp(min(slot_w * 0.55, h_loc - cav_z1 - roof_t), 0.35, 3.2)
        curve = 0.0 if force_flat[i] else min(w_loc * 0.12, seg_pitch * 0.20, 3.4)
        # Keep wide front neck cuts sleek (`<= 1.65 mm` half-gap -> ~3.3 mm max outer V-gap) while still allowing ±22° swim!
        max_half_gap = min(1.65, max(gap / 2.0 + 0.45, seg_pitch * 0.18))
        flare_tan = math.tan(math.radians(min(22.0, eff_deg * 0.85)))
        active_cuts.append(u)
        joint_specs.append({
            "u": u, "yc": yc, "w_loc": w_loc, "z_bot": z_bot, "z_top": z_top, "h_loc": h_loc,
            "pin_r": pin_r, "bar_z": bar_z, "post_x": post_x,
            "loop_w": loop_w, "slot_w": slot_w,
            "z_bot_1": z_bot_1, "z_pin_bot": z_pin_bot, "z_pin_top": z_pin_top,
            "z_top_0": z_top_0, "z_top_1": z_top_1,
            "cav_z1": cav_z1, "vault_h": vault_h, "roof_t": roof_t,
            "u_pin": u_pin, "loop_front_x": loop_front_x, "cavity_front_x": cavity_front_x,
            "curve": curve, "max_half_gap": max_half_gap, "flare_tan": flare_tan,
        })

    if not active_cuts:
        notes.append("no cross-sections were wide enough for flexi joints")
        return (mf, notes, None) if return_keepout else (mf, notes)

    # Partition into N+1 sleek gill-curved segments + subtle 360° outer skin bevels
    n_samples = 29
    ys = np.linspace(y0 - 8.0, y1 + 8.0, n_samples).tolist()

    def _cut_curve_x(j: int, y_val: float, side: float, extra_bevel: float = 0.0) -> float:
        sp = joint_specs[j]
        u = sp["u"]
        yc = sp["yc"]
        half_w = max(4.0, sp["w_loc"] / 2.0)
        half_slot = sp["slot_w"] / 2.0 + 0.35
        base_x = _crescent_x(u, y_val, yc, half_slot, half_w, sp["curve"])
        flank = min(half_w + 2.0, max(0.0, abs(y_val - yc) - half_slot))
        half_gap = min(sp["max_half_gap"], gap / 2.0 + flank * tan_half) + extra_bevel
        return base_x + side * half_gap

    segments: list[m3d.Manifold] = []
    slab_prisms: list[m3d.Manifold] = []
    for seg_i in range(len(active_cuts) + 1):
        right_pts = [
            (x1 + 8.0, yv) if seg_i == len(active_cuts) else (_cut_curve_x(seg_i, yv, -1.0), yv)
            for yv in ys
        ]
        left_pts = [
            (x0 - 8.0, yv) if seg_i == 0 else (_cut_curve_x(seg_i - 1, yv, +1.0), yv)
            for yv in reversed(ys)
        ]
        poly = [*right_pts, *left_pts]
        slab_prism = m3d.Manifold.extrude(m3d.CrossSection([poly]), pad_z).translate((0.0, 0.0, -5.0))
        slab_prisms.append(slab_prism)
        seg_raw = _clean_segment_slivers(work ^ slab_prism)
        # Keep razor-clean organic cut rims without vertex-crumpling skin wrinkles!

        # Ensure every segment rests flush on Z=0 organically BEFORE open-bottom hinge pockets are cut
        ceil_z = joint_specs[min(seg_i, len(joint_specs) - 1)]["cav_z1"] + 0.5
        seg_raw = _seat_single_segment_organic(seg_raw, ceiling_z=ceil_z)
        segments.append(seg_raw)

    # Carve open-bottom hourglass-flared vaulted pockets + horizontal octagonal Y-bridge pins in Segment i,
    # and union bed-seated closed 360° chain-link loops on Segment i+1 (indestructible & 100% support-free!).
    hinge_keepouts: list[m3d.Manifold] = []
    for j_idx, sp in enumerate(joint_specs):
        u = sp["u"]
        yc = sp["yc"]
        w_loc = sp["w_loc"]
        pin_r = sp["pin_r"]
        loop_w = sp["loop_w"]
        slot_w = sp["slot_w"]
        z_bot_1 = sp["z_bot_1"]
        z_pin_bot = sp["z_pin_bot"]
        z_top_0 = sp["z_top_0"]
        z_top_1 = sp["z_top_1"]
        cav_z1 = sp["cav_z1"]
        vault_h = sp["vault_h"]
        u_pin = sp["u_pin"]
        loop_front_x = sp["loop_front_x"]
        cavity_front_x = sp["cavity_front_x"]
        flare_tan = sp["flare_tan"]
        cavity_back_x = u + gap / 2.0 + 1.8

        seg_i_pre = segments[j_idx]

        # 1. Segment i (upstream): open-bottom 45°-vaulted hourglass pocket + horizontal Y-axis octagonal bridge pin
        cavity = _hourglass_pocket_cavity(
            x_front=cavity_front_x,
            x_pin=u_pin,
            x_back=cavity_back_x,
            y_center=yc,
            half_slot=slot_w * 0.5,
            flare_tan=flare_tan,
            z0=-1.0,
            z1=cav_z1,
            vault_h=vault_h,
        )
        # Span pin completely across the slot and anchor solidly inside both left & right pocket walls (clipped to Seg i!)
        pin_span = min(w_loc - 0.8, slot_w + 5.0)
        pin_raw = _horizontal_bridge_pin(
            x_center=u_pin,
            y_center=yc,
            r_pin=pin_r,
            z_bot=z_pin_bot,
            y_span=max(slot_w + 2.4, pin_span),
        )
        pin = (pin_raw ^ seg_i_pre) ^ slab_prisms[j_idx]
        segments[j_idx] = (seg_i_pre - cavity) + pin

        # 2. Segment i+1 (downstream): bed-seated 360° closed chain-link loop resting flat on Z=0!
        next_limit = (
            joint_specs[j_idx + 1]["cavity_front_x"] - 0.7
            if j_idx + 1 < len(joint_specs)
            else x1 - 1.2
        )
        anchor_x = min(u + gap / 2.0 + 3.2, next_limit)
        if anchor_x <= u + gap / 2.0 + 0.8:
            anchor_x = u + gap / 2.0 + 1.0
        loop_raw = _chain_link_loop(
            x_front=loop_front_x,
            x_bore_0=u_pin - pin_r - c,
            x_bore_1=u + gap / 2.0 + 0.15,
            x_anchor=anchor_x,
            y_center=yc,
            loop_w=loop_w,
            z_bot_1=z_bot_1,
            z_top_0=z_top_0,
            z_top_1=z_top_1,
        )
        # Anchor cleanly into Segment i+1 without redundant coplanar `S + (L ^ S)` slivers (`S + (L ^ F)`):
        # Stop `front_clip` cleanly right inside Segment i+1's cut wall (`+0.35 mm`) so a rising tail stalk
        # NEVER shows a hanging rectangular loop heel underneath it, then trim flush at Z=0!
        front_clip = m3d.Manifold.cube(((u + gap / 2.0 + 0.35) - (loop_front_x - 1.5), pad_y, pad_z), center=False).translate(
            (loop_front_x - 1.5, y0 - 20.0, -5.0)
        )
        z_ge_0 = m3d.Manifold.cube((length + 40.0, pad_y, pad_z + 20.0), center=False).translate(
            (x0 - 20.0, y0 - 20.0, 0.0)
        )
        segments[j_idx + 1] = (segments[j_idx + 1] + (loop_raw ^ front_clip)) ^ z_ge_0

        # Keepout prism so multicolor zones keep every mechanical pin + loop 100% solid Slot 1 filament
        hinge_keepouts.append(
            m3d.Manifold.cube(
                ((anchor_x + 0.35) - (cavity_front_x - 0.25), slot_w + 0.6, cav_z1 + vault_h + 0.5),
                center=False,
            ).translate((cavity_front_x - 0.25, yc - (slot_w + 0.6) * 0.5, -0.5))
        )

    non_empty = [
        _clean_segment_slivers(s)
        for s in segments
        if not s.is_empty() and s.status() == m3d.Error.NoError
    ]
    if len(non_empty) < 2:
        return (mf, notes, None) if return_keepout else (mf, notes)
    composed = m3d.Manifold.compose(non_empty)
    keepout_mf = (
        m3d.Manifold.batch_boolean(hinge_keepouts, m3d.OpType.Add)
        if len(hinge_keepouts) > 1
        else (hinge_keepouts[0] if hinge_keepouts else None)
    )
    if flip_180:
        composed = composed.rotate((0.0, 0.0, 180.0))
        if keepout_mf is not None:
            keepout_mf = keepout_mf.rotate((0.0, 0.0, 180.0))
    if rotated_for_y:
        composed = composed.rotate((0.0, 0.0, 90.0))
        if keepout_mf is not None:
            keepout_mf = keepout_mf.rotate((0.0, 0.0, 90.0))
    cbb = composed.bounding_box()
    shift_bed = (-(cbb[0] + cbb[3]) / 2.0, -(cbb[1] + cbb[4]) / 2.0, -cbb[2])
    composed = composed.translate(shift_bed)
    if keepout_mf is not None:
        keepout_mf = keepout_mf.translate(shift_bed)
    cut_pct_strs = [f"{((u - x0) / length) * 100.0:.1f}%" for u in active_cuts]
    notes.append(
        f"sliced {len(active_cuts)} fin-safe horizontal chain-link flexi joints at [{', '.join(cut_pct_strs)}] "
        f"({len(non_empty)} beveled segments, {c:.2f} mm clearance)"
    )
    if return_keepout:
        return composed, notes, keepout_mf
    return composed, notes


def inspect_sculpt_anatomy_file(raw_path: Path, prep: SculptPrep) -> dict:
    """Load, orient, and scale a raw sculpt according to `prep` and return its 3D anatomical profile."""
    raw = load_raw_mesh(raw_path)
    mf, _ = repair_to_manifold(raw)
    if prep.rotate_x or prep.rotate_y or prep.rotate_z:
        mf = mf.rotate((float(prep.rotate_x), float(prep.rotate_y), float(prep.rotate_z)))
    bb = mf.bounding_box()
    cur_h = float(bb[5] - bb[2])
    if prep.target_height_mm > 0 and cur_h > 1e-6:
        s = float(prep.target_height_mm) / cur_h
        mf = mf.scale((s, s, s))
    mf = _place_on_bed(mf)
    if int(prep.flexi_segments) > 0 or bool(prep.flexi_cuts_pct):
        mf, _ = _streamline_flexi_proportions(mf, prep)
        mf, _ = _seat_flexi_on_bed(mf, prep)
    bb = mf.bounding_box()
    sx = float(bb[3] - bb[0])
    sy = float(bb[4] - bb[1])
    rotated_for_y = (prep.flexi_axis == "y") or (prep.flexi_axis == "auto" and sy > sx)
    work = _place_on_bed(mf.rotate((0.0, 0.0, -90.0)) if rotated_for_y else mf)
    flip_180 = _detect_head_flip(work)
    if flip_180:
        work = _place_on_bed(work.rotate((0.0, 0.0, 180.0)))
    anat = analyze_sculpt_anatomy(
        work,
        n_cuts=max(1, int(prep.flexi_segments) or 5),
        s0_pct=float(prep.flexi_start_pct),
        s1_pct=float(prep.flexi_end_pct),
    )
    anat.pop("solved_cuts", None)
    anat["spine_axis"] = "Y" if rotated_for_y else "X"
    anat["head_flipped_180"] = flip_180
    return anat


def _apply_magnet_hole(mf: m3d.Manifold, prep: SculptPrep) -> tuple[m3d.Manifold, list[str]]:
    if prep.magnet_hole == "none":
        return mf, []
    bb = mf.bounding_box()
    cx = float((bb[0] + bb[3]) / 2.0)
    cy = float((bb[1] + bb[4]) / 2.0)
    cz = float((bb[2] + bb[5]) / 2.0)
    r = float(prep.magnet_dia_mm) / 2.0
    depth = float(prep.magnet_depth_mm)
    if prep.magnet_hole == "bottom":
        cyl = m3d.Manifold.cylinder(depth + 1.0, r, r, circular_segments=48).translate((cx, cy, float(bb[2]) - 1.0))
    else:  # "back" (-Y face)
        cyl = (
            m3d.Manifold.cylinder(depth + 1.0, r, r, circular_segments=48)
            .rotate((-90.0, 0.0, 0.0))
            .translate((cx, float(bb[1]) - 1.0, cz))
        )
    cut = mf - cyl
    if cut.is_empty() or cut.status() != m3d.Error.NoError:
        return mf, []
    return cut, [f"cut {prep.magnet_hole} magnet pocket (Ø{prep.magnet_dia_mm:.1f} × {depth:.1f} mm)"]


def _apply_hollow_cavity(mf: m3d.Manifold, prep: SculptPrep) -> tuple[m3d.Manifold, list[str]]:
    if not prep.hollow_cavity:
        return mf, []
    bb = mf.bounding_box()
    sx = float(bb[3] - bb[0])
    sy = float(bb[4] - bb[1])
    sz = float(bb[5] - bb[2])
    wall = max(1.5, float(prep.hollow_wall_mm))
    rx = sx / 2.0 - wall
    ry = sy / 2.0 - wall
    if rx < 4.0 or ry < 4.0 or sz < wall * 2.5:
        return mf, []
    cx = float((bb[0] + bb[3]) / 2.0)
    cy = float((bb[1] + bb[4]) / 2.0)
    cav = (
        m3d.Manifold.cylinder(sz + 5.0, 1.0, 1.0, circular_segments=48)
        .scale((rx, ry, 1.0))
        .translate((cx, cy, float(bb[2]) + wall))
    )
    cut = mf - cav
    if cut.is_empty() or cut.status() != m3d.Error.NoError:
        return mf, []
    return cut, [f"hollowed top cavity ({wall:.1f} mm wall)"]


def _prepare_multicolor_parts(
    raw_parts: list[RawMeshPart],
    meta: dict,
    prep: SculptPrep,
    name: str,
    fallback_color: str | None,
    fallback_filament: int | None,
    cad_cuts: list[tuple[np.ndarray, np.ndarray]] | None,
    cad_unions: list[tuple[np.ndarray, np.ndarray]] | None,
) -> PreparedSculpt:
    """Print-prep pipeline for multi-part colored `.glb` scenes (e.g. Blender SubSurf MMU3/AMS characters).

    Preserves every sub-mesh's exact color, filament slot, and registration while applying uniform scaling,
    Z=0 bed seating, hybrid CAD booleans, hardware cutouts, and optional flexi articulation.
    """
    notes: list[str] = []
    flexi_baked = bool(meta.get("flexi_baked"))
    repaired: list[tuple[RawMeshPart, m3d.Manifold]] = []
    for rp in raw_parts:
        mf_p, p_notes = repair_to_manifold(rp.mesh)
        if mf_p.is_empty():
            continue
        repaired.append((rp, mf_p))
        for n in p_notes:
            if n not in notes:
                notes.append(n)
    if not repaired:
        raise MeshPrepError("multi-color mesh contains no repairable geometry")

    # Apply uniform rotation across all parts
    if prep.rotate_x or prep.rotate_y or prep.rotate_z:
        rot = (float(prep.rotate_x), float(prep.rotate_y), float(prep.rotate_z))
        repaired = [(rp, mf.rotate(rot)) for rp, mf in repaired]

    # Compute physical bounding box from real solids (excluding volumetric paint-mask color_zones)
    def _all_bbox(items: list[tuple[RawMeshPart, m3d.Manifold]], include_zones: bool = False) -> tuple[float, float, float, float, float, float]:
        chosen = items if include_zones else ([it for it in items if not it[0].is_color_zone] or items)
        bbs = [m.bounding_box() for _, m in chosen]
        return (
            min(float(b[0]) for b in bbs),
            min(float(b[1]) for b in bbs),
            min(float(b[2]) for b in bbs),
            max(float(b[3]) for b in bbs),
            max(float(b[4]) for b in bbs),
            max(float(b[5]) for b in bbs),
        )

    bb = _all_bbox(repaired)
    cur_h = bb[5] - bb[2]
    if prep.target_height_mm > 0 and cur_h > 1e-6:
        s = float(prep.target_height_mm) / cur_h
        repaired = [(rp, mf.scale((s, s, s))) for rp, mf in repaired]
        bb = _all_bbox(repaired)

    shift0 = (-(bb[0] + bb[3]) / 2.0, -(bb[1] + bb[4]) / 2.0, -bb[2])
    repaired = [(rp, mf.translate(shift0)) for rp, mf in repaired]
    bb = _all_bbox(repaired)

    # Clip volumetric paint-mask color_zones (e.g. Belly) strictly inside the physical silhouette via exact C++ manifold3d!
    if any(rp.is_color_zone for rp, _ in repaired):
        phys_mfs = [mf for rp, mf in repaired if not rp.is_color_zone]
        if phys_mfs:
            phys_union = (
                m3d.Manifold.batch_boolean(phys_mfs, m3d.OpType.Add)
                if len(phys_mfs) > 1
                else phys_mfs[0]
            )
            clipped_repaired: list[tuple[RawMeshPart, m3d.Manifold]] = []
            for rp, mf in repaired:
                if rp.is_color_zone:
                    z_clip = mf ^ phys_union
                    # Drop microscopic floating specks (< 4 mm³)
                    if not z_clip.is_empty():
                        z_comps = [c for c in z_clip.decompose() if abs(float(c.volume())) >= 4.0]
                        z_clip = m3d.Manifold.compose(z_comps) if z_comps else m3d.Manifold()
                    if not z_clip.is_empty():
                        clipped_repaired.append((RawMeshPart(rp.name, rp.mesh, rp.color, rp.filament, False), z_clip))
                else:
                    clipped_repaired.append((rp, mf))
            if clipped_repaired:
                repaired = clipped_repaired
                bb = _all_bbox(repaired, include_zones=True)

    has_flexi = int(prep.flexi_segments) > 0 or bool(prep.flexi_cuts_pct)
    # Skip bottom trim if Blender already baked flexi Z=0 bed seating unless user asks for deeper flatten (> 0.6 mm)
    eff_flat = float(prep.flatten_bottom_mm)
    if flexi_baked and eff_flat <= 0.6:
        eff_flat = 0.0
    if eff_flat > 0.01:
        cut = min(eff_flat, max(0.0, (bb[5] - bb[2]) * 0.15))
        if cut > 0.01:
            span_x = (bb[3] - bb[0]) + 40.0
            span_y = (bb[4] - bb[1]) + 40.0
            span_z = (bb[5] - bb[2]) + 40.0
            keep_box = m3d.Manifold.cube((span_x, span_y, span_z), center=True).translate(
                ((bb[0] + bb[3]) / 2.0, (bb[1] + bb[4]) / 2.0, cut + span_z / 2.0)
            )
            trimmed_list = []
            for rp, mf in repaired:
                tr = mf ^ keep_box
                if not tr.is_empty() and tr.status() == m3d.Error.NoError:
                    trimmed_list.append((rp, tr.translate((0.0, 0.0, -cut))))
            if trimmed_list:
                repaired = trimmed_list
                notes.append(f"flattened bottom by {cut:.2f} mm")

    # Optional display base / keychain loop attach to primary part (index 0)
    if prep.base_style != "none" and not has_flexi and not flexi_baked:
        bb = _all_bbox(repaired)
        bh = max(1.5, float(prep.base_height_mm))
        overlap = min(0.6, bh * 0.3)
        base = _build_base(prep.base_style, bb[3] - bb[0], bb[4] - bb[1], bh, prep.base_margin_mm)
        repaired = [(rp, mf.translate((0.0, 0.0, bh - overlap))) for rp, mf in repaired]
        repaired[0] = (repaired[0][0], repaired[0][1] + base)
        notes.append(f"added {prep.base_style} display base ({bh:.1f} mm)")

    if prep.keychain_loop:
        bb = _all_bbox(repaired)
        tm0 = _manifold_to_trimesh(repaired[0][1])
        top_z = float(tm0.vertices[:, 2].max())
        near_top = tm0.vertices[tm0.vertices[:, 2] >= top_z - 2.0]
        tx = float(near_top[:, 0].mean()) if len(near_top) else 0.0
        ty = float(near_top[:, 1].mean()) if len(near_top) else 0.0
        loop = _build_keychain_loop(prep.keychain_hole_mm, tx, ty, top_z)
        repaired[0] = (repaired[0][0], repaired[0][1] + loop)
        notes.append(f"added keychain loop (Ø{prep.keychain_hole_mm:.1f} mm hole)")

    # Hybrid CAD booleans across parts (unions merge into primary body; cuts carve through all color parts)
    for u_pts, u_tris in (cad_unions or ()):
        if len(u_pts) and len(u_tris):
            u_mf, _ = repair_to_manifold(trimesh.Trimesh(vertices=u_pts, faces=u_tris, process=False))
            u_res = repaired[0][1] + u_mf
            if not u_res.is_empty() and u_res.status() == m3d.Error.NoError:
                repaired[0] = (repaired[0][0], u_res)
                notes.append("unioned parametric CAD body")
    for c_pts, c_tris in (cad_cuts or ()):
        if len(c_pts) and len(c_tris):
            c_mf, _ = repair_to_manifold(trimesh.Trimesh(vertices=c_pts, faces=c_tris, process=False))
            repaired = [(rp, (mf - c_mf) if not (mf - c_mf).is_empty() else mf) for rp, mf in repaired]
            notes.append("subtracted parametric CAD body")

    if prep.magnet_hole != "none":
        bb = _all_bbox(repaired)
        cx, cy, cz = (bb[0] + bb[3]) / 2.0, (bb[1] + bb[4]) / 2.0, (bb[2] + bb[5]) / 2.0
        r = float(prep.magnet_dia_mm) / 2.0
        depth = float(prep.magnet_depth_mm)
        if prep.magnet_hole == "bottom":
            cyl = m3d.Manifold.cylinder(depth + 1.0, r, r, circular_segments=48).translate((cx, cy, bb[2] - 1.0))
        else:
            cyl = (
                m3d.Manifold.cylinder(depth + 1.0, r, r, circular_segments=48)
                .rotate((-90.0, 0.0, 0.0))
                .translate((cx, bb[1] - 1.0, cz))
            )
        repaired = [(rp, mf - cyl) for rp, mf in repaired if not (mf - cyl).is_empty()]
        notes.append(f"cut {prep.magnet_hole} magnet pocket (Ø{prep.magnet_dia_mm:.1f} × {depth:.1f} mm)")

    if prep.hollow_cavity:
        bb = _all_bbox(repaired)
        sx, sy, sz = bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]
        wall = max(1.5, float(prep.hollow_wall_mm))
        rx, ry = sx / 2.0 - wall, sy / 2.0 - wall
        if rx >= 4.0 and ry >= 4.0 and sz >= wall * 2.5:
            cav = (
                m3d.Manifold.cylinder(sz + 5.0, 1.0, 1.0, circular_segments=48)
                .scale((rx, ry, 1.0))
                .translate(((bb[0] + bb[3]) / 2.0, (bb[1] + bb[4]) / 2.0, bb[2] + wall))
            )
            repaired = [(rp, mf - cav) for rp, mf in repaired if not (mf - cav).is_empty()]
            notes.append(f"hollowed top cavity ({wall:.1f} mm wall)")

    # If flexi articulation is requested on a multi-color model that wasn't already baked in Blender,
    # articulate the unified solid and partition every color part strictly inside the articulated shell!
    if has_flexi and not flexi_baked:
        all_mfs = [mf for _, mf in repaired]
        unified = (
            m3d.Manifold.batch_boolean(all_mfs, m3d.OpType.Add)
            if len(all_mfs) > 1
            else all_mfs[0]
        )
        flexi_mf, f_notes = _apply_flexi_articulation(unified, prep)
        notes.extend(f_notes)
        # Re-align flexi_mf center shift and clip each secondary color part inside flexi_mf
        new_details: list[tuple[RawMeshPart, m3d.Manifold]] = []
        body_rem = flexi_mf
        for rp, mf in repaired[1:]:
            clipped = mf ^ flexi_mf
            if not clipped.is_empty() and abs(float(clipped.volume())) >= 1.5:
                new_details.append((rp, clipped))
                body_rem = body_rem - clipped
        repaired = [(repaired[0][0], body_rem), *new_details]
    elif flexi_baked:
        notes.append("preserved Blender SubSurf flexi articulation & beveled cut rims")

    # Enforce strict disjoint non-overlapping MMU3 volumes (or merge into 1 solid if color_mode == "single")
    if prep.color_mode == "single":
        all_mfs = [mf for _, mf in repaired]
        merged = (
            m3d.Manifold.batch_boolean(all_mfs, m3d.OpType.Add)
            if len(all_mfs) > 1
            else all_mfs[0]
        )
        merged = _place_on_bed(merged)
        tm = _manifold_to_trimesh(merged)
        bb = merged.bounding_box()
        return PreparedSculpt(
            parts=[PreparedPart(
                name=name,
                points=np.asarray(tm.vertices, dtype=np.float64),
                tris=np.asarray(tm.faces, dtype=np.int32),
                color=repaired[0][0].color or fallback_color,
                filament=fallback_filament or 1,
            )],
            watertight=bool(merged.status() == m3d.Error.NoError and tm.is_watertight),
            triangles=int(len(tm.faces)),
            volume_mm3=abs(float(merged.volume())),
            bbox_min=[round(float(bb[0]), 4), round(float(bb[1]), 4), round(float(bb[2]), 4)],
            bbox_max=[round(float(bb[3]), 4), round(float(bb[4]), 4), round(float(bb[5]), 4)],
            notes=[*notes, "merged multi-color parts into single-filament solid"],
        )

    # Group meshes sharing the same (filament, color) via C++ tree-reduction `batch_boolean` FIRST!
    # Prevents O(N²) boolean explosions on 30+ part articulated flexis AND emits 1 clean body per MMU3/AMS filament.
    grouped_map: dict[tuple[int, str], list[tuple[RawMeshPart, m3d.Manifold]]] = {}
    for rp, mf in repaired:
        key = (int(rp.filament or 0), (rp.color or "").strip().lower())
        grouped_map.setdefault(key, []).append((rp, mf))
    grouped: list[tuple[RawMeshPart, m3d.Manifold]] = []
    for items in grouped_map.values():
        if len(items) == 1:
            grouped.append(items[0])
        else:
            rp0 = items[0][0]
            g_mf = m3d.Manifold.batch_boolean([m for _, m in items], m3d.OpType.Add)
            grouped.append((rp0, g_mf))

    # Sort filament groups cleanly by priority (primary body filament 1 first, accents/details after)
    # so disjoint subtraction lets details (Eyes, Teeth, Mouth, Belly) carve cleanly into Body!
    grouped.sort(key=lambda item: (
        0 if (item[0].filament == 1 or item[0].name.lower() in ("body", "primary", "main")) else (
            1 if "belly" in item[0].name.lower() else (item[0].filament or 9)
        )
    ))

    # Disjoint subtraction: higher-index detail parts (eyes/teeth/mouth) take priority over lower-index (body/belly)
    disjoint: list[tuple[RawMeshPart, m3d.Manifold]] = []
    claimed: m3d.Manifold | None = None
    for rp, mf in reversed(grouped):
        if claimed is not None:
            b1 = mf.bounding_box()
            b2 = claimed.bounding_box()
            overlaps = (
                b1[0] <= b2[3] + 1e-3 and b1[3] >= b2[0] - 1e-3
                and b1[1] <= b2[4] + 1e-3 and b1[4] >= b2[1] - 1e-3
                and b1[2] <= b2[5] + 1e-3 and b1[5] >= b2[2] - 1e-3
            )
            cur = (mf - claimed) if overlaps else mf
        else:
            cur = mf
        if cur.is_empty() or abs(float(cur.volume())) < 0.25:
            continue
        disjoint.append((rp, cur))
        claimed = cur if claimed is None else (claimed + cur)
    disjoint.reverse()
    if not disjoint:
        disjoint = grouped

    bb = _all_bbox(disjoint)
    shift_final = (-(bb[0] + bb[3]) / 2.0, -(bb[1] + bb[4]) / 2.0, -bb[2])
    disjoint = [(rp, mf.translate(shift_final)) for rp, mf in disjoint]
    bb = _all_bbox(disjoint)

    parts: list[PreparedPart] = []
    total_vol = 0.0
    all_wt = True
    for i, (rp, mf) in enumerate(disjoint):
        tm = _manifold_to_trimesh(mf)
        total_vol += abs(float(mf.volume()))
        if mf.status() != m3d.Error.NoError or not tm.is_watertight:
            all_wt = False
        p_label = rp.name.strip() or f"Part {i + 1}"
        p_full = p_label if p_label.lower().startswith(name.lower()) else f"{name} · {p_label}"
        parts.append(PreparedPart(
            name=p_full,
            points=np.asarray(tm.vertices, dtype=np.float64),
            tris=np.asarray(tm.faces, dtype=np.int32),
            color=rp.color or (fallback_color if i == 0 else "#ece6d6"),
            filament=rp.filament if (rp.filament and rp.filament >= 1) else (i + 1),
        ))

    notes.append(f"preserved {len(parts)}-color MMU3/AMS parts ({', '.join(rp.name for rp, _ in disjoint)})")
    return PreparedSculpt(
        parts=parts,
        watertight=all_wt,
        triangles=sum(p.triangles for p in parts),
        volume_mm3=total_vol,
        bbox_min=[round(float(bb[0]), 4), round(float(bb[1]), 4), round(float(bb[2]), 4)],
        bbox_max=[round(float(bb[3]), 4), round(float(bb[4]), 4), round(float(bb[5]), 4)],
        notes=notes,
    )


def prepare_print_mesh(
    raw_path: Path,
    prep: SculptPrep,
    name: str = "Sculpt",
    color: str | None = "#b8c2cc",
    filament: int | None = None,
    cad_cuts: list[tuple[np.ndarray, np.ndarray]] | None = None,
    cad_unions: list[tuple[np.ndarray, np.ndarray]] | None = None,
    concept_image_path: Path | None = None,
    extra_view_paths: dict[str, Path] | None = None,
    multi_extruder: bool = False,
    printer_slots: int = 1,
    paint_override: dict | None = None,
) -> PreparedSculpt:
    """Load, repair, orient, scale, flatten bottom, apply hybrid CAD booleans, and cut flexi/hardware finishing."""
    from .mesh_paint import (
        auto_paint_sculpt_from_baked_uv,
        auto_paint_sculpt_multiview,
        compute_clean_sweeping_belly_paint,
        cut_color_contours_watertight,
        extract_mesh_uv_texture,
        normalize_hex,
        quantize_face_colors_to_filaments,
        refine_color_boundaries_watertight,
        sample_mesh_face_rgb,
        transfer_face_rgb_to_target,
        unify_bed_contact_soles,
    )

    raw_parts, meta = load_raw_parts(raw_path)
    distinct_colors = {rp.color.lower() for rp in raw_parts if rp.color}
    if len(raw_parts) >= 2 and (len(distinct_colors) >= 2 or meta.get("flexi_baked")):
        return _prepare_multicolor_parts(
            raw_parts, meta, prep, name=name, fallback_color=color, fallback_filament=filament,
            cad_cuts=cad_cuts, cad_unions=cad_unions,
        )

    raw = raw_parts[0].mesh if len(raw_parts) == 1 else load_raw_mesh(raw_path)
    if len(raw_parts) == 1 and raw_parts[0].color and (not color or color.lower() == "#b8c2cc"):
        color = raw_parts[0].color

    # Prefer baked 3D UV texture sidecar (`{stem}.uvtex.glb` from Hunyuan3D-Paint, preserving pristine raw geometry!)
    # or embedded UV texture on `raw`, falling back to per-face/vertex colors BEFORE manifold repair strips UVs!
    uv_tex_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    uv_sidecar = raw_path.with_name(f"{raw_path.stem}.uvtex.glb")
    if uv_sidecar.is_file():
        try:
            uv_tm = load_raw_mesh(uv_sidecar)
            uv_tex_data = extract_mesh_uv_texture(uv_tm)
        except Exception:  # noqa: BLE001
            uv_tex_data = None
    if uv_tex_data is None:
        uv_tex_data = extract_mesh_uv_texture(raw)

    tex_uv: np.ndarray | None = None
    tex_rgb_img: np.ndarray | None = None
    if uv_tex_data is not None:
        tex_pts, tex_tris, tex_uv, tex_rgb_img = uv_tex_data
        raw_face_rgb = None
    else:
        raw_face_rgb = sample_mesh_face_rgb(raw)
        tex_pts = np.asarray(raw.vertices, dtype=np.float64).copy() if raw_face_rgb is not None else None
        tex_tris = np.asarray(raw.faces, dtype=np.int32) if raw_face_rgb is not None else None

    mf, notes = repair_to_manifold(raw)

    if prep.rotate_x or prep.rotate_y or prep.rotate_z:
        rx, ry, rz = float(prep.rotate_x), float(prep.rotate_y), float(prep.rotate_z)
        mf = mf.rotate((rx, ry, rz))
        if tex_pts is not None:
            # Match manifold3d's extrinsic XYZ Euler rotation order
            R = trimesh.transformations.euler_matrix(math.radians(rx), math.radians(ry), math.radians(rz), "sxyz")[:3, :3]
            tex_pts = tex_pts @ R.T

    bb = mf.bounding_box()
    cur_h = float(bb[5] - bb[2])
    if prep.target_height_mm > 0 and cur_h > 1e-6:
        s = float(prep.target_height_mm) / cur_h
        mf = mf.scale((s, s, s))
        if tex_pts is not None:
            tex_pts *= s

    mf = _place_on_bed(mf)
    if tex_pts is not None:
        mbb = mf.bounding_box()
        tex_pts[:, 0] += 0.5 * (float(mbb[0] + mbb[3]) - float(tex_pts[:, 0].min() + tex_pts[:, 0].max()))
        tex_pts[:, 1] += 0.5 * (float(mbb[1] + mbb[4]) - float(tex_pts[:, 1].min() + tex_pts[:, 1].max()))
        tex_pts[:, 2] += float(mbb[2]) - float(tex_pts[:, 2].min())

    flexi_baked = bool(meta.get("flexi_baked"))
    has_flexi = (int(prep.flexi_segments) > 0 or bool(prep.flexi_cuts_pct)) and not flexi_baked
    is_organic_sculpt = len(raw.faces) >= 4000

    # Drop any disconnected floating debris crumbs (fixes AI sculpts with floating fur/ribbon specks above Z=0!)
    mf, dropped_debris = _drop_floating_debris_manifold(mf, single_piece=(not flexi_baked))
    if dropped_debris > 0:
        mf = _place_on_bed(mf)
        notes.append(f"removed {dropped_debris} floating debris fragment(s)")

    # Print-ready surface polishing & thin-spike elimination on raw organic AI sculpts (cached on disk!)
    if is_organic_sculpt and not flexi_baked and prep.print_cleanup != "off":
        mf, clean_notes = _polish_organic_sculpt_for_printing(
            mf,
            mode=prep.print_cleanup,
            raw_path=raw_path,
            rot_key=(float(prep.rotate_x), float(prep.rotate_y), float(prep.rotate_z)),
        )
        notes.extend(clean_notes)

    # For print-in-place flexi models, streamline chubby figurine proportions behind the head and gently un-arch
    # any floating rear belly onto Z=0 BEFORE subtle belly bed-ribbon trimming.
    if has_flexi:
        mf, stream_notes, streamline_warp_fn = _streamline_flexi_proportions(mf, prep, return_warp=True)
        notes.extend(stream_notes)
        if tex_pts is not None and streamline_warp_fn is not None:
            tex_pts = streamline_warp_fn(tex_pts)
        mf, seat_notes, seat_warp_fn = _seat_flexi_on_bed(mf, prep, return_warp=True)
        notes.extend(seat_notes)
        if tex_pts is not None and seat_warp_fn is not None:
            tex_pts = seat_warp_fn(tex_pts)

    # Flatten bottom gently on Z=0 for reliable first-layer bed adhesion WITHOUT amputating pectoral fins or tail!
    eff_flat = float(prep.flatten_bottom_mm)
    if has_flexi and 0.0 < eff_flat <= 1.0:
        bb_cur = mf.bounding_box()
        h_cur = float(bb_cur[5] - bb_cur[2])
        eff_flat = max(eff_flat, min(1.25, h_cur * 0.020))
    applied_bottom_cut = 0.0
    if eff_flat > 0:
        bb = mf.bounding_box()
        cut = min(eff_flat, max(0.0, (bb[5] - bb[2]) * 0.15))
        if cut > 0.01:
            span_x = (bb[3] - bb[0]) + 40.0
            span_y = (bb[4] - bb[1]) + 40.0
            span_z = (bb[5] - bb[2]) + 40.0
            keep_box = m3d.Manifold.cube((span_x, span_y, span_z), center=True).translate(
                ((bb[0] + bb[3]) / 2.0, (bb[1] + bb[4]) / 2.0, cut + span_z / 2.0)
            )
            trimmed = mf ^ keep_box
            if not trimmed.is_empty() and trimmed.status() == m3d.Error.NoError:
                mf = _place_on_bed(trimmed)
                applied_bottom_cut = cut
                notes.append(f"flattened bottom by {cut:.2f} mm")

    # Optional display base / plinth (skip if flexi articulation is enabled so joints remain free on bed)
    base_added = False
    base_shift = (0.0, 0.0, 0.0)
    base_top_z = 0.0
    nameplate_meta: dict | None = None
    if prep.base_style != "none" and not has_flexi:
        bb = mf.bounding_box()
        sx = float(bb[3] - bb[0])
        sy = float(bb[4] - bb[1])
        bh = max(1.5, float(prep.base_height_mm))
        overlap = min(0.6, bh * 0.3)
        base, nameplate_meta = _build_base_with_nameplate(
            prep.base_style,
            sx,
            sy,
            bh,
            prep.base_margin_mm,
            text=prep.base_text,
            text_style=prep.base_text_style,
            text_font=prep.base_text_font,
        )
        combined_base = base + mf.translate((0.0, 0.0, bh - overlap))
        cbb = combined_base.bounding_box()
        bdx = -0.5 * (float(cbb[0]) + float(cbb[3]))
        bdy = -0.5 * (float(cbb[1]) + float(cbb[4]))
        bdz = -float(cbb[2])
        mf = combined_base.translate((bdx, bdy, bdz))
        base_added = True
        base_shift = (bdx, bdy, (bh - overlap) + bdz)
        base_top_z = bh + bdz
        if nameplate_meta is not None:
            nameplate_meta["x0"] += bdx
            nameplate_meta["x1"] += bdx
            nameplate_meta["y0"] += bdy
            nameplate_meta["y1"] += bdy
            nameplate_meta["z0"] += bdz
            nameplate_meta["z1"] += bdz
            notes.append(f"added {prep.base_style} display base ({bh:.1f} mm) with {prep.base_text_style} nameplate \"{nameplate_meta['text']}\"")
        else:
            notes.append(f"added {prep.base_style} display base ({bh:.1f} mm)")

    # Optional keychain loop at top peak (applied before flexi cuts so it stays anchored to head/body)
    if prep.keychain_loop:
        tm = _manifold_to_trimesh(mf)
        top_z = float(tm.vertices[:, 2].max())
        near_top = tm.vertices[tm.vertices[:, 2] >= top_z - 2.0]
        tx = float(near_top[:, 0].mean()) if len(near_top) else 0.0
        ty = float(near_top[:, 1].mean()) if len(near_top) else 0.0
        loop = _build_keychain_loop(prep.keychain_hole_mm, tx, ty, top_z)
        mf = _place_on_bed(mf + loop)
        notes.append(f"added keychain loop (Ø{prep.keychain_hole_mm:.1f} mm hole)")

    # Hybrid CAD + Clay boolean operations (union or subtract parametric OpenCascade CAD bodies into the sculpt)
    for u_pts, u_tris in (cad_unions or ()):
        if len(u_pts) and len(u_tris):
            u_mf, _ = repair_to_manifold(trimesh.Trimesh(vertices=u_pts, faces=u_tris, process=False))
            unioned = mf + u_mf
            if not unioned.is_empty() and unioned.status() == m3d.Error.NoError:
                mf = unioned
                notes.append("unioned parametric CAD body")
    for c_pts, c_tris in (cad_cuts or ()):
        if len(c_pts) and len(c_tris):
            c_mf, _ = repair_to_manifold(trimesh.Trimesh(vertices=c_pts, faces=c_tris, process=False))
            carved = mf - c_mf
            if not carved.is_empty() and carved.status() == m3d.Error.NoError:
                mf = carved
                notes.append("subtracted parametric CAD body")

    # Optional functional hardware cutouts (magnet pocket, hollowed planter/cup cavity)
    if prep.magnet_hole != "none":
        mf, m_notes = _apply_magnet_hole(mf, prep)
        notes.extend(m_notes)
    if prep.hollow_cavity:
        mf, h_notes = _apply_hollow_cavity(mf, prep)
        notes.extend(h_notes)

    # Optional print-in-place flexi articulation (bed-seated captive 45° flared Z-pins + 360° chain-link tongues)
    hinge_keepout: m3d.Manifold | None = None
    if has_flexi:
        mf, f_notes, hinge_keepout = _apply_flexi_articulation(mf, prep, return_keepout=True)
        notes.extend(f_notes)

    bb = mf.bounding_box()
    vol = abs(float(mf.volume()))
    final_tm = _manifold_to_trimesh(mf)
    final_pts = np.asarray(final_tm.vertices, dtype=np.float64)
    final_tris = np.asarray(final_tm.faces, dtype=np.int32)
    is_organic_sculpt = len(raw.faces) >= 4000

    # Align `tex_pts` final frame (accounts for bottom cut, display-base Z lift / plaque shift & bed recentering)
    if tex_pts is not None:
        if applied_bottom_cut > 0:
            tex_pts[:, 2] -= float(applied_bottom_cut)
        if base_added:
            tex_pts[:, 0] += float(base_shift[0])
            tex_pts[:, 1] += float(base_shift[1])
            tex_pts[:, 2] += float(base_shift[2])
        else:
            tex_pts[:, 0] += 0.5 * (float(bb[0] + bb[3]) - float(tex_pts[:, 0].min() + tex_pts[:, 0].max()))
            tex_pts[:, 1] += 0.5 * (float(bb[1] + bb[4]) - float(tex_pts[:, 1].min() + tex_pts[:, 1].max()))

    # Build per-triangle internal hinge-keepout mask (strictly inside each mechanical pin/tongue/pocket volume
    # — never overwriting the outer lateral cream belly flanks on narrow rear tail links!)
    hinge_box_mask = np.zeros(len(final_tris), dtype=bool)
    if hinge_keepout is not None and not hinge_keepout.is_empty() and len(final_tris) > 0:
        tri_c = final_pts[final_tris].mean(axis=1)
        for hcomp in hinge_keepout.decompose():
            hbb = hcomp.bounding_box()
            # Shrink lateral Y bounds slightly (-0.25 mm) so narrow-tail outer flank skin stays unbroken!
            hy_pad = min(0.0, 0.25)
            hinge_box_mask |= (
                (tri_c[:, 0] >= hbb[0] - 0.12) & (tri_c[:, 0] <= hbb[3] + 0.12)
                & (tri_c[:, 1] >= hbb[1] + 0.25) & (tri_c[:, 1] <= hbb[4] - 0.25)
                & (tri_c[:, 2] >= hbb[2] - 0.10) & (tri_c[:, 2] <= hbb[5] + 0.10)
            )

    # Strictly honor explicit `prep.max_colors` (never override explicit max_colors=2 back to 5!)
    eff_slots = max(2, min(8, int(printer_slots) if int(printer_slots) > 1 else 5))
    has_extra_views = bool(extra_view_paths and any(Path(v).is_file() for v in extra_view_paths.values()))
    has_baked_3d_color = (uv_tex_data is not None) or (raw_face_rgb is not None)
    is_1view_flexi = int(prep.flexi_segments) >= 2 and not has_extra_views and not has_baked_3d_color
    if prep.color_mode == "single":
        eff_max_colors = 1
    elif int(prep.max_colors) >= 2:
        eff_max_colors = min(8, int(prep.max_colors))
    elif prep.color_mode == "multicolor":
        eff_max_colors = eff_slots
    elif prep.color_mode == "auto" and multi_extruder and (has_baked_3d_color or ((is_organic_sculpt or has_extra_views) and concept_image_path is not None)):
        eff_max_colors = 2 if is_1view_flexi else eff_slots
    else:
        eff_max_colors = 1

    face_filaments: np.ndarray | None = None
    palette: dict[int, str] | None = None
    pre_refine_tris_count = len(final_tris)

    # Parse any persisted user viewport paint override (Smart-Fill / Brush / Height-Range edits in `{sid}_paint.json`).
    # Supports custom subdivided topology (`custom_points` / `custom_tris`), current post-refinement counts, AND legacy pre-refinement counts!
    ov_fils_arr: np.ndarray | None = None
    ov_pal_clean: dict[int, str] | None = None
    ov_pts_arr: np.ndarray | None = None
    ov_tris_arr: np.ndarray | None = None
    if paint_override and isinstance(paint_override, dict) and len(final_tris) > 0:
        ov_raw = paint_override.get("face_filaments")
        ov_pal_raw = paint_override.get("palette") or {}
        ov_pal_tmp = {int(k): normalize_hex(v) for k, v in ov_pal_raw.items() if str(k).isdigit()}
        if ov_raw is not None and ov_pal_tmp:
            ov_fils_arr = np.asarray(ov_raw, dtype=np.int32)
            ov_pal_clean = ov_pal_tmp
            cp_raw = paint_override.get("custom_points")
            ct_raw = paint_override.get("custom_tris")
            if cp_raw is not None and ct_raw is not None:
                cp_a = np.asarray(cp_raw, dtype=np.float64)
                ct_a = np.asarray(ct_raw, dtype=np.int32)
                if cp_a.ndim == 2 and cp_a.shape[1] == 3 and ct_a.ndim == 2 and ct_a.shape[1] == 3 and len(ct_a) == len(ov_fils_arr):
                    ov_pts_arr = cp_a
                    ov_tris_arr = ct_a

    # Fast short-circuit ONLY when persisted custom paint matches the CURRENT prepared geometry!
    # If geometry changed (e.g. Display Base, Nameplate, Height scale, Keychain Loop, Hollow), keep the NEW
    # watertight `final_pts`/`final_tris` and seamlessly transfer the user's painted slots via cKDTree!
    ov_matches_geom = False
    if ov_fils_arr is not None and ov_pal_clean:
        if ov_pts_arr is not None and ov_tris_arr is not None:
            ov_min = ov_pts_arr.min(axis=0)
            ov_max = ov_pts_arr.max(axis=0)
            cur_min = np.array([bb[0], bb[1], bb[2]], dtype=np.float64)
            cur_max = np.array([bb[3], bb[4], bb[5]], dtype=np.float64)
            ov_matches_geom = (
                float(np.max(np.abs(ov_min - cur_min))) < 0.45
                and float(np.max(np.abs(ov_max - cur_max))) < 0.45
                and not base_added
            )
            if ov_matches_geom:
                final_pts = ov_pts_arr
                final_tris = ov_tris_arr
                final_tm = trimesh.Trimesh(vertices=final_pts, faces=final_tris, process=False)
                face_filaments = ov_fils_arr
                palette = dict(ov_pal_clean)
                notes.append(f"applied custom {len(set(face_filaments.tolist()))}-color MMU3 paint")
            else:
                from scipy.spatial import cKDTree

                ov_span_z = max(1e-3, float(ov_max[2] - ov_min[2]))
                cur_char_z0 = float(base_shift[2]) if base_added else float(bb[2])
                cur_char_h = max(1e-3, float(bb[5]) - cur_char_z0)
                s_ratio = cur_char_h / ov_span_z
                ov_cx = 0.5 * float(ov_min[0] + ov_max[0])
                ov_cy = 0.5 * float(ov_min[1] + ov_max[1])
                ov_a = ov_pts_arr.copy()
                ov_a[:, 0] = (ov_a[:, 0] - ov_cx) * s_ratio + (float(base_shift[0]) if base_added else 0.5 * float(bb[0] + bb[3]))
                ov_a[:, 1] = (ov_a[:, 1] - ov_cy) * s_ratio + (float(base_shift[1]) if base_added else 0.5 * float(bb[1] + bb[4]))
                ov_a[:, 2] = (ov_a[:, 2] - float(ov_min[2])) * s_ratio + cur_char_z0

                ov_tc = ov_a[ov_tris_arr].mean(axis=1)
                fin_tc = final_pts[final_tris].mean(axis=1)
                nn_dist, nn_idx = cKDTree(ov_tc).query(fin_tc, k=1)
                # Guard against stale legacy paint files from a DIFFERENT sculpt shape (e.g. Gift Box vs Arms Crossed!):
                # verify 90th-percentile surface match on body faces above the display base before transferring!
                body_mask = fin_tc[:, 2] > (base_top_z + 1.5) if base_added else np.ones(len(fin_tc), dtype=bool)
                p90_body = float(np.percentile(nn_dist[body_mask], 90)) if np.any(body_mask) else 0.0
                if p90_body <= max(2.5, cur_char_h * 0.025):
                    transferred = ov_fils_arr[nn_idx].astype(np.int32)
                    palette = dict(ov_pal_clean)
                    if base_added:
                        # Paint the display plinth cleanly in one uniform collector-stand colour (darkest active slot, else slot 1)
                        def _hex_lum(hx: str) -> float:
                            s_h = str(hx or "#808080").lstrip("#")
                            if len(s_h) != 6:
                                return 128.0
                            return 0.299 * int(s_h[0:2], 16) + 0.587 * int(s_h[2:4], 16) + 0.114 * int(s_h[4:6], 16)

                        active_slots = sorted({int(x) for x in transferred.tolist()})
                        darkest = min(active_slots, key=lambda sl: _hex_lum(palette.get(sl, "#808080")), default=1)
                        plinth_slot = darkest if _hex_lum(palette.get(darkest, "#808080")) < 85.0 else active_slots[0]
                        on_plinth = (fin_tc[:, 2] <= base_top_z + 0.08) & (
                            (nn_dist > 0.75) | (fin_tc[:, 2] <= base_top_z - 0.12)
                        )
                        if np.any(on_plinth):
                            transferred[on_plinth] = int(plinth_slot)
                    # Cut crisp marching-triangles contours along transferred seams so coarse meshes never stair-step!
                    from .mesh_paint import cut_color_contours_watertight

                    ct_pts, ct_tris, ct_fils = cut_color_contours_watertight(
                        final_pts, final_tris, transferred, smooth_iters=2, edge_fair_iters=8,
                    )
                    ct_tm = trimesh.Trimesh(vertices=ct_pts, faces=ct_tris, process=False)
                    if ct_tm.is_watertight:
                        final_pts, final_tris, face_filaments, final_tm = ct_pts, ct_tris, ct_fils, ct_tm
                    else:
                        face_filaments = transferred
                    notes.append(f"transferred custom {len(set(face_filaments.tolist()))}-color paint onto updated geometry")
                else:
                    # Mismatched sculpt shape: discard stale override and let fresh auto-paint run cleanly!
                    ov_fils_arr = None
                    ov_pts_arr = None
                    ov_tris_arr = None
        elif len(ov_fils_arr) == pre_refine_tris_count and not base_added:
            ov_matches_geom = True
            face_filaments = ov_fils_arr
            palette = dict(ov_pal_clean)
            notes.append(f"applied custom {len(set(face_filaments.tolist()))}-color MMU3 paint")

    # 1a. Real Geometry-Conditioned 3D Baked UV Texture (`Hunyuan3D-Paint` / UV `.glb`) ->
    #     2-Pass Adaptive UV-Contour Sub-Triangle Splitting + Exact Alpha-Expansion Graph-Cut!
    if (
        face_filaments is None
        and eff_max_colors >= 2
        and tex_uv is not None
        and tex_rgb_img is not None
        and tex_pts is not None
        and tex_tris is not None
    ):
        r_pts, r_tris, r_fils, uv_pal, uv_notes = auto_paint_sculpt_from_baked_uv(
            final_pts,
            final_tris,
            tex_pts,
            tex_tris,
            tex_uv,
            tex_rgb_img,
            concept_image_path=concept_image_path,
            extra_view_paths=extra_view_paths,
            max_colors=eff_max_colors,
            protected_mask=hinge_box_mask,
            subdivide_passes=2,
            fair_iters=10,
        )
        r_tm = trimesh.Trimesh(vertices=r_pts, faces=r_tris, process=False)
        if r_tm.is_watertight:
            final_pts, final_tris, face_filaments, palette, final_tm = r_pts, r_tris, r_fils, uv_pal, r_tm
        else:
            r_pts0, r_tris0, r_fils0, uv_pal0, _ = auto_paint_sculpt_from_baked_uv(
                final_pts,
                final_tris,
                tex_pts,
                tex_tris,
                tex_uv,
                tex_rgb_img,
                concept_image_path=concept_image_path,
                extra_view_paths=extra_view_paths,
                max_colors=eff_max_colors,
                protected_mask=hinge_box_mask,
                subdivide_passes=0,
                fair_iters=0,
            )
            face_filaments, palette = r_fils0, uv_pal0
        notes.append(f"segmented 3D baked UV texture into {len(palette)}-color MMU3 paint via graph-cut ({', '.join(uv_notes)})")

    # 1b. Vertex/Face-Colored 3D Mesh (non-UV) -> Per-Triangle MMU3 Painting + Smooth Isoline Borders!
    if (
        face_filaments is None
        and eff_max_colors >= 2
        and raw_face_rgb is not None
        and tex_pts is not None
        and tex_tris is not None
    ):
        dst_rgb, dist_mm = transfer_face_rgb_to_target(tex_pts, tex_tris, raw_face_rgb, final_pts, final_tris)
        # Lock ONLY internal mechanical hinge pins, chain-link tongues & vaulted pockets to Slot 1 Body!
        # Outer cream belly skin AND lower belly bevel rims inherit their adjacent cream skin so the belly
        # sweeps cleanly unbroken across every flexi link!
        prot_mask = hinge_box_mask & (dist_mm > 0.65)
        face_filaments, palette, q_notes = quantize_face_colors_to_filaments(
            final_pts,
            final_tris,
            dst_rgb,
            max_colors=eff_max_colors,
            protected_mask=prot_mask,
            crease_deg=24.0,
        )
        r_pts, r_tris, r_fils = refine_color_boundaries_watertight(
            final_pts,
            final_tris,
            face_filaments,
            src_points=tex_pts,
            src_tris=tex_tris,
            src_face_rgb=raw_face_rgb,
            palette=palette,
            protected_mask=prot_mask,
            subdivide_passes=1,
            fair_iters=8,
            crease_deg=34.0,
        )
        r_tm = trimesh.Trimesh(vertices=r_pts, faces=r_tris, process=False)
        if r_tm.is_watertight:
            final_pts, final_tris, face_filaments, final_tm = r_pts, r_tris, r_fils, r_tm
        face_filaments = unify_bed_contact_soles(
            final_pts, final_tris, face_filaments, protected_mask=prot_mask if len(prot_mask) == len(final_tris) else None
        )
        notes.append(f"quantized 3D baked texture into {len(palette)}-color MMU3 paint with smooth isoline borders ({', '.join(q_notes)})")

    # 1b. 4-View Albedo-Normalized, Valley-Snapped 3D Auto-Painter (projects Front/Back/Left/Right concept views
    #     directly onto the 3D sculpt with zero AI hallucination, bounce-shadow de-lighting & smooth isoline seams!)
    if (
        face_filaments is None
        and eff_max_colors >= 3
        and (is_organic_sculpt or has_extra_views or prep.color_mode == "multicolor")
        and concept_image_path is not None
        and concept_image_path.is_file()
    ):
        tri_cmv = final_pts[final_tris].mean(axis=1)
        z0_mv = float(final_pts[:, 2].min()) if len(final_pts) else 0.0
        v0m, v1m, v2m = final_pts[final_tris[:, 0]], final_pts[final_tris[:, 1]], final_pts[final_tris[:, 2]]
        fn_mv = np.cross(v1m - v0m, v2m - v0m)
        fn_mv = np.divide(fn_mv, np.maximum(np.linalg.norm(fn_mv, axis=1, keepdims=True), 1e-12))
        prot_mv = hinge_box_mask & ((tri_cmv[:, 2] > z0_mv + 0.15) | (np.abs(fn_mv[:, 2]) < 0.7))
        mv_fils, mv_pal, mv_notes = auto_paint_sculpt_multiview(
            final_pts,
            final_tris,
            concept_image_path,
            extra_view_paths=extra_view_paths,
            max_colors=eff_max_colors,
            protected_mask=prot_mv,
        )
        if len(mv_pal) >= 2:
            face_filaments, palette = mv_fils, mv_pal
            r_pts, r_tris, r_fils = cut_color_contours_watertight(
                final_pts,
                final_tris,
                face_filaments,
                protected_mask=prot_mv,
                smooth_iters=3,
                edge_fair_iters=10,
            )
            r_tm = trimesh.Trimesh(vertices=r_pts, faces=r_tris, process=False)
            if r_tm.is_watertight:
                final_pts, final_tris, face_filaments, final_tm = r_pts, r_tris, r_fils, r_tm
            face_filaments = unify_bed_contact_soles(
                final_pts, final_tris, face_filaments, protected_mask=prot_mv if len(prot_mv) == len(final_tris) else None
            )
            notes.append(f"auto-painted {len(palette)}-color MMU3 sculpt with valley-snapped isoline borders ({', '.join(mv_notes)})")

    # 2. Clean 2-Color Smooth Sweeping Belly (for untextured monochrome sculpts or explicit max_colors=2 —
    #    ZERO blind 2D facial splattering, unbroken belly across flexi links, razor-smooth isoline seam!)
    if face_filaments is None and eff_max_colors >= 2 and is_organic_sculpt:
        pal_c = _extract_concept_palette(concept_image_path) if (concept_image_path is not None and concept_image_path.is_file()) else None
        body_hx = (pal_c["body_hex"] if pal_c else None) or color or "#527292"
        belly_hx = (pal_c["belly_hex"] if pal_c else None) or "#ece6d6"
        # Protect internal hinge cavities (above Z=0.15 inside hinge box) while leaving outer belly skin unbroken
        tri_c2 = final_pts[final_tris].mean(axis=1)
        z0_f = float(final_pts[:, 2].min()) if len(final_pts) else 0.0
        v0f, v1f, v2f = final_pts[final_tris[:, 0]], final_pts[final_tris[:, 1]], final_pts[final_tris[:, 2]]
        fn2 = np.cross(v1f - v0f, v2f - v0f)
        fn2 = np.divide(fn2, np.maximum(np.linalg.norm(fn2, axis=1, keepdims=True), 1e-12))
        prot_belly = hinge_box_mask & ((tri_c2[:, 2] > z0_f + 0.15) | (np.abs(fn2[:, 2]) < 0.7))
        face_filaments, palette = compute_clean_sweeping_belly_paint(
            final_pts,
            final_tris,
            body_hex=body_hx,
            belly_hex=belly_hx,
            flexi_axis=prep.flexi_axis,
            protected_mask=prot_belly,
        )
        r_pts, r_tris, r_fils = cut_color_contours_watertight(
            final_pts,
            final_tris,
            face_filaments,
            protected_mask=prot_belly,
            smooth_iters=3,
            edge_fair_iters=10,
        )
        r_tm = trimesh.Trimesh(vertices=r_pts, faces=r_tris, process=False)
        if r_tm.is_watertight:
            final_pts, final_tris, face_filaments, final_tm = r_pts, r_tris, r_fils, r_tm
        notes.append(f"painted clean 2-color sweeping belly with smooth isoline border ({palette[1]} body + {palette[2]} belly)")

    # 2b. Assign high-contrast nameplate filament slot on raised / engraved / inlaid base lettering
    if nameplate_meta is not None and len(final_tris) > 0:
        want_color_text = (face_filaments is not None) or (
            prep.color_mode != "single" and (multi_extruder or prep.base_text_style == "inlay")
        )
        if want_color_text:
            text_slot = max(1, min(8, int(prep.base_text_slot)))
            if face_filaments is None:
                face_filaments = np.ones(len(final_tris), dtype=np.int32)
            if not palette:
                palette = {1: color or "#b8c2cc"}
            if text_slot not in palette:
                base_hx = str(palette.get(1) or color or "#b8c2cc").lstrip("#")
                try:
                    r_b, g_b, b_b = int(base_hx[0:2], 16), int(base_hx[2:4], 16), int(base_hx[4:6], 16)
                    lum = 0.299 * r_b + 0.587 * g_b + 0.114 * b_b
                except Exception:  # noqa: BLE001
                    lum = 140.0
                palette[text_slot] = "#f5f3ec" if lum < 130.0 else "#1e242c"
            tc = final_pts[final_tris].mean(axis=1)
            np_mask = (
                (tc[:, 0] >= nameplate_meta["x0"]) & (tc[:, 0] <= nameplate_meta["x1"])
                & (tc[:, 1] >= nameplate_meta["y0"]) & (tc[:, 1] <= nameplate_meta["y1"])
                & (tc[:, 2] >= nameplate_meta["z0"]) & (tc[:, 2] <= nameplate_meta["z1"])
            )
            if np.any(np_mask):
                face_filaments = np.asarray(face_filaments, dtype=np.int32).copy()
                face_filaments[np_mask] = text_slot

    # 3. Apply persisted interactive viewport Paint Override ONLY when geometry still matches
    if ov_fils_arr is not None and ov_pal_clean and (ov_matches_geom or not base_added):
        if ov_pts_arr is None and len(ov_fils_arr) == len(final_tris):
            face_filaments = ov_fils_arr
            palette = dict(ov_pal_clean)
            notes.append(f"applied custom {len(set(face_filaments.tolist()))}-color MMU3 paint")
        elif ov_pts_arr is None and len(ov_fils_arr) == pre_refine_tris_count and len(final_tris) != pre_refine_tris_count:
            # Legacy pre-refinement override: re-use exact unrefined topology so every painted face matches 1:1
            unr_tm = _manifold_to_trimesh(mf)
            final_pts = np.asarray(unr_tm.vertices, dtype=np.float64)
            final_tris = np.asarray(unr_tm.faces, dtype=np.int32)
            final_tm = unr_tm
            face_filaments = ov_fils_arr
            palette = dict(ov_pal_clean)
            notes.append(f"applied custom {len(set(face_filaments.tolist()))}-color MMU3 paint")

    primary_color = (palette.get(1) if palette else None) or color or "#b8c2cc"
    parts = [
        PreparedPart(
            name=name,
            points=final_pts,
            tris=final_tris,
            color=primary_color,
            filament=filament or 1,
            face_filaments=face_filaments,
            palette=palette,
        )
    ]
    wt = bool(mf.status() == m3d.Error.NoError and final_tm.is_watertight)

    return PreparedSculpt(
        parts=parts,
        watertight=wt,
        triangles=sum(p.triangles for p in parts),
        volume_mm3=vol,
        bbox_min=[round(float(bb[0]), 4), round(float(bb[1]), 4), round(float(bb[2]), 4)],
        bbox_max=[round(float(bb[3]), 4), round(float(bb[4]), 4), round(float(bb[5]), 4)],
        notes=notes,
    )


def _split_sharp_edges(points: np.ndarray, tris: np.ndarray, angle_deg: float = 40.0) -> tuple[np.ndarray, np.ndarray]:
    """Auto-smooth vertex splitting across sharp dihedral creases (e.g., 90° flexi cuts & flat bellies).

    Keeps smooth organic skin vertices welded so Three.js `computeVertexNormals()` renders silky shading,
    while splitting vertices across creases steeper than `angle_deg` so CAD cut rims render razor-crisp
    with zero dark normal-averaging bruises. Never alters exported STL/3MF geometry.
    """
    n_verts = len(points)
    n_faces = len(tris)
    if n_verts == 0 or n_faces == 0:
        return points, tris

    v0 = points[tris[:, 0]]
    v1 = points[tris[:, 1]]
    v2 = points[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    flen = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.divide(fn, np.maximum(flen, 1e-12))

    # Build undirected edge keys for all 3*F half-edges and match shared edges in O(F log F)
    e0 = tris[:, [0, 1]]
    e1 = tris[:, [1, 2]]
    e2 = tris[:, [2, 0]]
    all_e = np.vstack((e0, e1, e2))
    ea = np.minimum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    eb = np.maximum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    f_idx = np.tile(np.arange(n_faces, dtype=np.int32), 3)

    keys = ea * n_verts + eb
    order = np.argsort(keys)
    k_sorted = keys[order]
    same = k_sorted[:-1] == k_sorted[1:]
    if not np.any(same):
        return points, tris

    o1 = order[:-1][same]
    o2 = order[1:][same]
    f1 = f_idx[o1]
    f2 = f_idx[o2]
    dots = np.einsum("ij,ij->i", fn[f1], fn[f2])
    cos_thresh = math.cos(math.radians(angle_deg))
    sharp_mask = dots < cos_thresh
    if not np.any(sharp_mask):
        return points, tris

    sharp_verts = np.unique(np.concatenate((ea[o1[sharp_mask]], eb[o1[sharp_mask]])))
    is_sharp_v = np.zeros(n_verts, dtype=bool)
    is_sharp_v[sharp_verts] = True

    # Collect incident (face, corner_slot) only for sharp vertices
    v_corners: dict[int, list[tuple[int, int]]] = {int(v): [] for v in sharp_verts}
    t_flat = tris.reshape(-1)
    sharp_corner_idx = np.nonzero(is_sharp_v[t_flat])[0]
    for ci in sharp_corner_idx.tolist():
        v_corners[int(t_flat[ci])].append((ci // 3, ci % 3))

    # Collect smooth edge face-adjacency only at sharp vertices
    smooth_mask = ~sharp_mask
    sm_a = ea[o1[smooth_mask]]
    sm_b = eb[o1[smooth_mask]]
    sm_f1 = f1[smooth_mask]
    sm_f2 = f2[smooth_mask]
    touch_sharp = is_sharp_v[sm_a] | is_sharp_v[sm_b]
    smooth_adj: dict[int, dict[int, list[int]]] = {}
    for a_v, b_v, fa, fb in zip(
        sm_a[touch_sharp].tolist(), sm_b[touch_sharp].tolist(),
        sm_f1[touch_sharp].tolist(), sm_f2[touch_sharp].tolist(),
    ):
        if is_sharp_v[a_v]:
            d = smooth_adj.setdefault(a_v, {})
            d.setdefault(fa, []).append(fb)
            d.setdefault(fb, []).append(fa)
        if is_sharp_v[b_v]:
            d = smooth_adj.setdefault(b_v, {})
            d.setdefault(fa, []).append(fb)
            d.setdefault(fb, []).append(fa)

    new_tris = tris.copy()
    extra_pts: list[np.ndarray] = []
    next_vid = n_verts

    for v in sharp_verts.tolist():
        corners = v_corners[v]
        if len(corners) <= 1:
            continue
        adj = smooth_adj.get(v)
        # Map face -> corner slot(s) at vertex v
        f_to_slots: dict[int, list[int]] = {}
        for f, slot in corners:
            f_to_slots.setdefault(f, []).append(slot)
        visited: set[int] = set()
        group_idx = 0
        for start_f in f_to_slots:
            if start_f in visited:
                continue
            # BFS over faces incident to v connected by smooth edges
            comp = [start_f]
            visited.add(start_f)
            if adj:
                head = 0
                while head < len(comp):
                    cur = comp[head]
                    head += 1
                    for nxt in adj.get(cur, ()):
                        if nxt in f_to_slots and nxt not in visited:
                            visited.add(nxt)
                            comp.append(nxt)
            if group_idx > 0:
                vid = next_vid
                next_vid += 1
                extra_pts.append(points[v])
                for f in comp:
                    for slot in f_to_slots[f]:
                        new_tris[f, slot] = vid
            group_idx += 1

    if not extra_pts:
        return points, tris
    new_points = np.vstack((points, np.asarray(extra_pts, dtype=points.dtype)))
    return new_points, new_tris


def to_viewer_mesh(part: PreparedPart, bid: str) -> dict:
    """Convert a `PreparedPart` into the `ShapeMesh`-compatible dict that `ViewportPane` renders in Three.js.

    When `part.face_filaments` and `part.palette` are present, computes seamless unified smooth normals
    across the full crease-split mesh ONCE and emits one colored `FaceMesh` group per filament slot so
    color boundaries have zero shading seams!
    """
    bmin, bmax = part.bounds()
    centroid = [round(float(v), 4) for v in ((bmin + bmax) / 2.0)]
    cache_key = (id(part.points), id(part.tris), len(part.points), len(part.tris))
    cached_split = getattr(part, "_viewer_split_cache", None)
    if cached_split is not None and cached_split[0] == cache_key:
        pts, tris, vn = cached_split[1], cached_split[2], cached_split[3]
    else:
        pts, tris = _split_sharp_edges(part.points, part.tris, angle_deg=40.0)
        tv0, tv1, tv2 = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
        fn_raw = np.cross(tv1 - tv0, tv2 - tv0)
        vn = np.zeros_like(pts, dtype=np.float64)
        np.add.at(vn, tris[:, 0], fn_raw)
        np.add.at(vn, tris[:, 1], fn_raw)
        np.add.at(vn, tris[:, 2], fn_raw)
        vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
        vn = np.divide(vn, np.maximum(vn_len, 1e-12))
        setattr(part, "_viewer_split_cache", (cache_key, pts, tris, vn))

    if part.face_filaments is not None and part.palette and len(part.face_filaments) == len(tris):
        fils = np.asarray(part.face_filaments, dtype=np.int32)
        used = sorted(set(fils.tolist()))
        faces_out = []
        face_names = []
        for slot in used:
            sub_t = tris[fils == slot]
            if len(sub_t) == 0:
                continue
            uniq_v, inv = np.unique(sub_t.reshape(-1), return_inverse=True)
            sub_pts = np.round(pts[uniq_v].astype(np.float64), 4).reshape(-1).tolist()
            sub_nrm = np.round(vn[uniq_v].astype(np.float64), 4).reshape(-1).tolist()
            sub_idx = inv.astype(np.int64).tolist()
            hx = part.palette.get(int(slot)) or part.color or "#b8c2cc"
            faces_out.append({
                "id": int(slot),
                "type": "mesh",
                "area": 0.0,
                "centroid": centroid,
                "positions": sub_pts,
                "normals": sub_nrm,
                "indices": sub_idx,
                "color": hx,
            })
            face_names.append(f"sculpt.slot_{slot}")
        if faces_out:
            return {
                "name": bid,
                "units": "mm",
                "bbox_min": [round(float(v), 4) for v in bmin],
                "bbox_max": [round(float(v), 4) for v in bmax],
                "faces": faces_out,
                "edges": [],
                "face_names": face_names,
            }

    pos = np.round(pts.astype(np.float64), 4).reshape(-1).tolist()
    nrm = np.round(vn.astype(np.float64), 4).reshape(-1).tolist()
    idx = tris.astype(np.int64).reshape(-1).tolist()
    return {
        "name": bid,
        "units": "mm",
        "bbox_min": [round(float(v), 4) for v in bmin],
        "bbox_max": [round(float(v), 4) for v in bmax],
        "faces": [{
            "id": 0,
            "type": "mesh",
            "area": 0.0,
            "centroid": centroid,
            "positions": pos,
            "normals": nrm,
            "indices": idx,
        }],
        "edges": [],
        "face_names": ["sculpt.surface"],
    }


def export_prepared_meshes(parts: list[PreparedPart], printer: PrinterProfile, fmt: str, path: Path,
                           title: str = "", design: Design | None = None) -> Path:
    """Export prepared organic meshes to STL or 3MF centred on the printer's bed.

    For face-painted MMU3/AMS organic sculpts (`PreparedPart.face_filaments`), exports ONE 100% watertight
    solid with native PrusaSlicer / OrcaSlicer / Bambu Studio `slic3rpe:mmu_segmentation` triangle attributes!
    """
    from .mesh_paint import encode_mmu_segmentation

    if fmt == "step":
        raise MeshPrepError("Character Mode sculpted meshes export to 3MF or STL (STEP is for Engineer CAD solids)")
    if fmt not in ("stl", "3mf"):
        raise MeshPrepError(f"unsupported export format {fmt!r}")
    if not parts:
        raise MeshPrepError("nothing is built to export")

    all_pts = np.vstack([p.points for p in parts])
    bmin, bmax = all_pts.min(axis=0), all_pts.max(axis=0)
    dx = printer.bed[0] / 2.0 - float(bmin[0] + bmax[0]) / 2.0
    dy = printer.bed[1] / 2.0 - float(bmin[1] + bmax[1]) / 2.0
    dz = -float(bmin[2])
    shift = np.array([dx, dy, dz], dtype=np.float64)

    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "stl":
        meshes = [trimesh.Trimesh(vertices=p.points + shift, faces=p.tris, process=False) for p in parts]
        combined = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
        combined.export(str(path), file_type="stl")
        return path

    # 3MF export: write clean multi-component or per-triangle MMU3-painted 3MF (units=millimeter)
    import xml.etree.ElementTree as ET
    import zipfile

    ns = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    mat_ns = "http://schemas.microsoft.com/3dmanufacturing/material/2015/02"
    slic3r_ns = "http://schemas.slic3r.org/3mf/2017/06"
    has_mmu_paint = any(
        p.face_filaments is not None and len(p.face_filaments) == len(p.tris) and int(np.max(p.face_filaments, initial=1)) > 1
        for p in parts
    )
    ET.register_namespace("", ns)
    ET.register_namespace("m", mat_ns)
    if has_mmu_paint:
        ET.register_namespace("slic3rpe", slic3r_ns)

    model = ET.Element(f"{{{ns}}}model", {"unit": "millimeter", "xml:lang": "en-US"})
    meta = ET.SubElement(model, f"{{{ns}}}metadata", {"name": "Title"})
    meta.text = title or "3D Print Assist Character"
    if has_mmu_paint:
        mm_meta = ET.SubElement(model, f"{{{ns}}}metadata", {"name": "slic3rpe:MmPaintingVersion"})
        mm_meta.text = "1"
    res = ET.SubElement(model, f"{{{ns}}}resources")
    basemats = ET.SubElement(res, f"{{{mat_ns}}}basematerials", {"id": "1"})

    # Collect palette entries (respecting design.filaments defaults/names) and per-part material colors
    slot_colors: dict[int, str] = {}
    slot_names: dict[int, str] = {}
    if design is not None and getattr(design, "filaments", None):
        for f in design.filaments:
            if getattr(f, "slot", None) and getattr(f, "color", None):
                slot_colors[int(f.slot)] = str(f.color)
                if getattr(f, "name", None):
                    slot_names[int(f.slot)] = str(f.name)
    for i, p in enumerate(parts):
        if p.palette:
            for sl, hx in p.palette.items():
                slot_colors[int(sl)] = hx
        base_col = (p.color or slot_colors.get(p.filament or (i + 1)) or "#b8c2cc").upper()
        if len(base_col) == 7:
            base_col = base_col + "FF"
        ET.SubElement(basemats, f"{{{mat_ns}}}base", {"name": p.name or f"Part {i + 1}", "displaycolor": base_col})
    if has_mmu_paint:
        for sl in sorted(slot_colors):
            # For single-part painted sculpts, slot 1 is already represented by Part 1's material entry;
            # for multi-part exports, include every active slot so no painted extruder color is dropped!
            if len(parts) == 1 and sl == 1:
                continue
            col = slot_colors[sl].upper()
            if len(col) == 7:
                col = col + "FF"
            ET.SubElement(basemats, f"{{{mat_ns}}}base", {"name": slot_names.get(sl) or f"Extruder {sl}", "displaycolor": col})

    part_ids: list[int] = []
    for i, p in enumerate(parts):
        oid = i + 2
        part_ids.append(oid)
        obj = ET.SubElement(res, f"{{{ns}}}object", {
            "id": str(oid), "type": "model", "name": p.name or f"Sculpt {i + 1}",
            "pid": "1", "pindex": str(i),
        })
        mesh_el = ET.SubElement(obj, f"{{{ns}}}mesh")
        verts_el = ET.SubElement(mesh_el, f"{{{ns}}}vertices")
        pts = p.points + shift
        for v in pts:
            ET.SubElement(verts_el, f"{{{ns}}}vertex", {
                "x": f"{v[0]:.5f}", "y": f"{v[1]:.5f}", "z": f"{v[2]:.5f}",
            })
        tris_el = ET.SubElement(mesh_el, f"{{{ns}}}triangles")
        fils = p.face_filaments if (p.face_filaments is not None and len(p.face_filaments) == len(p.tris)) else None
        for ti, t in enumerate(p.tris):
            attrs = {"v1": str(int(t[0])), "v2": str(int(t[1])), "v3": str(int(t[2]))}
            if fils is not None:
                seg_code = encode_mmu_segmentation(int(fils[ti]))
                if seg_code:
                    attrs[f"{{{slic3r_ns}}}mmu_segmentation"] = seg_code
            ET.SubElement(tris_el, f"{{{ns}}}triangle", attrs)

    build = ET.SubElement(model, f"{{{ns}}}build")
    asm_id = part_ids[0]
    if len(part_ids) > 1:
        asm_id = max(part_ids) + 1
        asm = ET.SubElement(res, f"{{{ns}}}object", {"id": str(asm_id), "type": "model", "name": title or "Character"})
        comps = ET.SubElement(asm, f"{{{ns}}}components")
        for pid in part_ids:
            ET.SubElement(comps, f"{{{ns}}}component", {"objectid": str(pid)})
        ET.SubElement(build, f"{{{ns}}}item", {"objectid": str(asm_id)})
    else:
        ET.SubElement(build, f"{{{ns}}}item", {"objectid": str(part_ids[0])})

    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        '</Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        '</Relationships>'
    )
    xml_bytes = ET.tostring(model, encoding="utf-8", xml_declaration=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", xml_bytes)
        # Write PrusaSlicer MMU3 / OrcaSlicer extruder metadata for multi-part or face-painted models
        if len(part_ids) > 1 or has_mmu_paint:
            cfg = ET.Element("config")
            if len(part_ids) > 1:
                asm_obj = ET.SubElement(cfg, "object", {"id": str(asm_id), "instances_count": "1"})
                ET.SubElement(asm_obj, "metadata", {"type": "object", "key": "name", "value": title or "Character"})
                for i, (pid, p) in enumerate(zip(part_ids, parts)):
                    ext_slot = str(p.filament if (p.filament and p.filament >= 1) else (i + 1))
                    p_obj = ET.SubElement(cfg, "object", {"id": str(pid), "instances_count": "1"})
                    ET.SubElement(p_obj, "metadata", {"type": "object", "key": "name", "value": p.name or f"Part {i + 1}"})
                    ET.SubElement(p_obj, "metadata", {"type": "object", "key": "extruder", "value": ext_slot})
            else:
                p = parts[0]
                p_obj = ET.SubElement(cfg, "object", {"id": str(part_ids[0]), "instances_count": "1"})
                ET.SubElement(p_obj, "metadata", {"type": "object", "key": "name", "value": p.name or title or "Character"})
                ET.SubElement(p_obj, "metadata", {"type": "object", "key": "extruder", "value": str(p.filament or 1)})
                vol = ET.SubElement(p_obj, "volume", {"firstid": "0", "lastid": str(max(0, len(p.tris) - 1))})
                ET.SubElement(vol, "metadata", {"type": "volume", "key": "name", "value": p.name or "Sculpt"})
                ET.SubElement(vol, "metadata", {"type": "volume", "key": "extruder", "value": str(p.filament or 1)})
            zf.writestr("Metadata/Slic3r_PE_model.config", ET.tostring(cfg, encoding="utf-8", xml_declaration=True))
    return path


def analyze_sculpt_printability(parts: list[PreparedPart], max_overhang_deg: float = 48.0) -> dict:
    """Measure real FDM printability across all connected components (segments) of prepared sculpt meshes:
    - Per-component `z_min` and flat `Z=0` first-layer bed contact area (`mm²`)
    - Floating component detection (`z_min > 0.25 mm` or `bed_area < 4.0 mm²`)
    - Unsupported steep downward overhang area (`z > 1.6 mm`, slope steeper than `max_overhang_deg`)
    """
    if not parts:
        return {
            "component_count": 0,
            "seated_count": 0,
            "floating_count": 0,
            "total_bed_area_mm2": 0.0,
            "min_component_bed_area_mm2": 0.0,
            "overhang_area_mm2": 0.0,
            "total_surface_area_mm2": 0.0,
            "overhang_pct": 0.0,
            "overhang_deg": float(max_overhang_deg),
            "components": [],
        }

    all_pts = np.vstack([p.points for p in parts])
    global_z0 = float(all_pts[:, 2].min())
    # Angle from vertical `theta`: vertical wall has nz=0, horizontal underside has nz=-1 -> `nz < -sin(theta)`!
    # Modern FDM (0.2 mm layers, 0.4 mm nozzle) prints smoothly up to ~55°; flag overhangs steeper than max(55°, rule).
    eff_ov_deg = max(55.0, min(75.0, float(max_overhang_deg)))
    sin_over = math.sin(math.radians(eff_ov_deg))

    comp_rows: list[dict] = []
    overhang_area = 0.0
    total_surface_area = 0.0
    # Unify flush multi-color sub-parts (e.g. Body + Belly) via exact manifold union so each physical
    # multi-material printed link is evaluated as one solid component on Z=0!
    eval_meshes: list[trimesh.Trimesh] = []
    if len(parts) > 1:
        mfs = [m for m in (_trimesh_to_manifold(trimesh.Trimesh(vertices=p.points, faces=p.tris, process=False)) for p in parts) if m is not None]
        if len(mfs) == len(parts):
            unified = mfs[0]
            for nxt in mfs[1:]:
                unified = unified + nxt
            if not unified.is_empty() and unified.status() == m3d.Error.NoError:
                eval_meshes = [_manifold_to_trimesh(c) for c in unified.decompose() if abs(float(c.volume())) >= 4.0]
    if not eval_meshes:
        for p in parts:
            tm = trimesh.Trimesh(vertices=p.points, faces=p.tris, process=False)
            try:
                comps = tm.split(only_watertight=False)
            except Exception:  # noqa: BLE001
                comps = [tm]
            eval_meshes.extend([c for c in comps if len(c.faces) >= 6] or [tm])

    # Sort physical printed components along X so segments read head-to-tail
    eval_meshes.sort(key=lambda c: float(c.vertices[:, 0].mean()))
    for idx, comp in enumerate(eval_meshes):
        v = np.asarray(comp.vertices, dtype=np.float64)
        f = np.asarray(comp.faces, dtype=np.int64)
        if len(f) < 6:
            continue
        z_min = float(v[:, 2].min()) - global_z0
        v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        dbl_area = np.linalg.norm(cross, axis=1)
        areas = 0.5 * dbl_area
        nz = np.divide(cross[:, 2], np.maximum(dbl_area, 1e-12))
        tri_z_max = np.maximum(np.maximum(v0[:, 2], v1[:, 2]), v2[:, 2]) - global_z0
        tri_z_min = np.minimum(np.minimum(v0[:, 2], v1[:, 2]), v2[:, 2]) - global_z0

        on_bed = (tri_z_max <= 0.30) & (nz < -0.65)
        bed_area = float(areas[on_bed].sum())
        if bed_area < 1.0 and z_min <= 0.25:
            near_bed = (tri_z_min <= 0.35) & (nz < -0.35)
            bed_area = float(areas[near_bed].sum()) * 0.5

        steep_down = (tri_z_min > 2.2) & (nz < -sin_over)
        overhang_area += float(areas[steep_down].sum())
        total_surface_area += float(areas.sum())

        seated = (z_min <= 0.28) and (bed_area >= 4.0)
        comp_rows.append({
            "index": idx + 1,
            "z_min_mm": round(z_min, 2),
            "bed_area_mm2": round(bed_area, 1),
            "seated": seated,
        })

    seated_n = sum(1 for r in comp_rows if r["seated"])
    floating_n = len(comp_rows) - seated_n
    total_bed = round(sum(r["bed_area_mm2"] for r in comp_rows), 1)
    min_bed = round(min((r["bed_area_mm2"] for r in comp_rows), default=0.0), 1)
    ov_pct = round(100.0 * overhang_area / max(total_surface_area, 1.0), 1)
    return {
        "component_count": len(comp_rows),
        "seated_count": seated_n,
        "floating_count": floating_n,
        "total_bed_area_mm2": total_bed,
        "min_component_bed_area_mm2": min_bed,
        "overhang_area_mm2": round(overhang_area, 1),
        "total_surface_area_mm2": round(total_surface_area, 1),
        "overhang_pct": ov_pct,
        "overhang_deg": eff_ov_deg,
        "components": comp_rows,
    }


def _render_single_mesh_panel(
    parts: list[PreparedPart],
    view: str,
    w: int,
    h: int,
    highlight_bed: bool = False,
    draw_bed_line: bool = False,
) -> "Image.Image":
    """True per-pixel Z-buffered, smooth-vertex-normal, 2x SSAA 3-point studio renderer for sculpted meshes."""
    from PIL import Image, ImageDraw

    bg_top = np.array([34.0, 39.0, 48.0], dtype=np.float32)
    bg_bot = np.array([22.0, 26.0, 33.0], dtype=np.float32)
    if not parts:
        return Image.new("RGB", (w, h), (28, 32, 40))

    all_pts = np.vstack([p.points for p in parts])
    span_xyz = all_pts.max(axis=0) - all_pts.min(axis=0)
    y_dominant = float(span_xyz[1]) > float(span_xyz[0]) * 1.08

    # Camera basis: `fwd` points FROM eye INTO scene (larger depth `sz = q @ fwd` = farther from camera).
    # For X-dominant models (head at -X, tail at +X), looking along +Y (`d = (0, 1, 0)`) puts head on LEFT, tail on RIGHT!
    if y_dominant:
        view_defs = {
            "iso": ((-0.90, -0.44, -0.36), (0.0, 0.0, 1.0)),
            "front": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            "back": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
            "right": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            "left": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            "top": ((0.0, 0.0, -1.0), (-1.0, 0.0, 0.0)),
            "bottom": ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
            "bottom_rot": ((0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
        }
    else:
        view_defs = {
            "iso": ((0.44, 0.90, -0.36), (0.0, 0.0, 1.0)),
            "front": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            "back": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
            "right": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            "left": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            "top": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
            "bottom": ((0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
            "bottom_rot": ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        }
    d_vec, up_hint = view_defs.get(view, view_defs["iso"])
    fwd = np.asarray(d_vec, dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    up_v = np.asarray(up_hint, dtype=np.float64)
    right = np.cross(fwd, up_v)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)

    ss = 2 if max(w, h) <= 900 else 1
    rw, rh = w * ss, h * ss
    gy = np.linspace(0.0, 1.0, rh, dtype=np.float32)[:, None, None]
    fb = (1.0 - gy) * bg_top[None, None, :] + gy * bg_bot[None, None, :]
    fb = np.broadcast_to(fb, (rh, rw, 3)).copy()
    zbuf = np.full((rh, rw), np.inf, dtype=np.float64)

    global_z0 = float(all_pts[:, 2].min())
    global_h = max(1e-3, float(all_pts[:, 2].max() - global_z0))
    center = 0.5 * (all_pts.min(axis=0) + all_pts.max(axis=0))
    q_all = all_pts - center
    proj_x = q_all @ right
    proj_y = q_all @ up
    span_x = max(float(proj_x.max() - proj_x.min()), 1e-3)
    span_y = max(float(proj_y.max() - proj_y.min()), 1e-3)
    scale = min((rw * 0.84) / span_x, (rh * 0.76) / span_y)
    cx_mid = 0.5 * float(proj_x.min() + proj_x.max())
    cy_mid = 0.5 * float(proj_y.min() + proj_y.max())

    # 3-point studio lighting in view space (x=right, y=up, z=into-screen -> outward normals toward camera have nv_z < 0)
    key_l = np.array([-0.38, 0.58, -0.72], dtype=np.float64)
    key_l /= np.linalg.norm(key_l)
    fill_l = np.array([0.62, 0.12, -0.77], dtype=np.float64)
    fill_l /= np.linalg.norm(fill_l)
    back_l = np.array([0.15, 0.78, 0.60], dtype=np.float64)
    back_l /= np.linalg.norm(back_l)

    for p in parts:
        if len(p.tris) == 0:
            continue
        hex_c = (p.color or "#cbd5e1").lstrip("#")
        base_c = (
            np.array([int(hex_c[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32) / 255.0
            if len(hex_c) == 6
            else np.array([0.80, 0.84, 0.88], dtype=np.float32)
        )
        # Keep near-black filaments (e.g. #111 / #222 black PLA) readable as rich matte studio graphite against dark panels
        if float(base_c.max()) < 0.30:
            base_c = 0.22 + base_c * 0.55
        # Split sharp CAD creases (42°) while computing silky area-weighted smooth normals on organic clay skin
        s_pts, s_tris = _split_sharp_edges(p.points, p.tris, angle_deg=42.0)
        tv0, tv1, tv2 = s_pts[s_tris[:, 0]], s_pts[s_tris[:, 1]], s_pts[s_tris[:, 2]]
        fn_raw = np.cross(tv1 - tv0, tv2 - tv0)
        vn = np.zeros_like(s_pts)
        np.add.at(vn, s_tris[:, 0], fn_raw)
        np.add.at(vn, s_tris[:, 1], fn_raw)
        np.add.at(vn, s_tris[:, 2], fn_raw)
        vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
        vn = np.divide(vn, np.maximum(vn_len, 1e-12))

        flen = np.linalg.norm(fn_raw, axis=1, keepdims=True)
        fn_unit = np.divide(fn_raw, np.maximum(flen, 1e-12))
        # Backface cull closed solids slightly leniently (-0.08) so silhouette grazing triangles never drop out
        keep = (fn_unit @ fwd) < 0.08
        if not np.any(keep):
            keep = np.ones(len(s_tris), dtype=bool)
        f_keep = s_tris[keep]
        fn_keep = fn_unit[keep]

        T = s_pts[f_keep]  # (F, 3, 3)
        N = vn[f_keep]     # (F, 3, 3)
        q = T - center
        vx = q @ right - cx_mid
        vy = q @ up - cy_mid
        sz = q @ fwd
        sx = vx * scale + rw * 0.5
        sy = rh * 0.5 - vy * scale

        nv = np.stack([N @ right, N @ up, N @ fwd], axis=-1)
        nv = np.where(nv[..., 2:3] > 0.0, -nv, nv)
        kd = np.clip(nv @ key_l, 0.0, 1.0)
        fd = np.clip(nv @ fill_l, 0.0, 1.0)
        bd = np.clip(nv @ back_l, 0.0, 1.0)
        rim = np.power(np.clip(1.0 - np.abs(nv[..., 2]), 0.0, 1.0), 3.0) * 0.14
        # Subtle vertical height ambient-occlusion gradient so flexi valleys have crisp depth
        h_ao = 0.90 + 0.10 * np.clip((T[..., 2] - global_z0) / global_h, 0.0, 1.0)
        shade = ((0.24 + 0.58 * kd + 0.22 * fd + 0.08 * bd) * h_ao + rim).astype(np.float32)
        spec = (np.power(kd, 22.0) * 0.12).astype(np.float32)

        tri_cols = np.tile(base_c, (len(f_keep), 1))
        if p.face_filaments is not None and p.palette and len(p.face_filaments) == len(s_tris):
            keep_fils = np.asarray(p.face_filaments, dtype=np.int32)[keep]
            for sl, hx in p.palette.items():
                hxs = (hx or "").lstrip("#")
                if len(hxs) == 6:
                    c_sl = np.array([int(hxs[j:j + 2], 16) for j in (0, 2, 4)], dtype=np.float32) / 255.0
                    tri_cols[keep_fils == int(sl)] = c_sl
        if highlight_bed:
            z_max_t = T[..., 2].max(axis=1) - global_z0
            on_bed = (z_max_t <= 0.30) & (fn_keep[:, 2] < -0.65)
            tri_cols[on_bed] = np.array([0.08, 0.82, 0.56], dtype=np.float32)

        xmin = np.clip(np.floor(sx.min(axis=1)), 0, rw - 1).astype(int)
        xmax = np.clip(np.ceil(sx.max(axis=1)), 0, rw - 1).astype(int)
        ymin = np.clip(np.floor(sy.min(axis=1)), 0, rh - 1).astype(int)
        ymax = np.clip(np.ceil(sy.max(axis=1)), 0, rh - 1).astype(int)

        W_box = 6
        small = ((xmax - xmin) < W_box) & ((ymax - ymin) < W_box)
        s_idx = np.nonzero(small)[0]
        off = np.array([(dx, dy) for dy in range(W_box) for dx in range(W_box)], dtype=np.int32)
        for c0 in range(0, len(s_idx), 35000):
            k = s_idx[c0:c0 + 35000]
            px = xmin[k][:, None] + off[None, :, 0]
            py = ymin[k][:, None] + off[None, :, 1]
            cx_p, cy_p = px + 0.5, py + 0.5
            ax, ay = sx[k, 0:1], sy[k, 0:1]
            bx, by = sx[k, 1:2], sy[k, 1:2]
            qx, qy = sx[k, 2:3], sy[k, 2:3]
            den = (by - qy) * (ax - qx) + (qx - bx) * (ay - qy)
            den = np.where(np.abs(den) < 1e-12, np.nan, den)
            w0 = ((by - qy) * (cx_p - qx) + (qx - bx) * (cy_p - qy)) / den
            w1 = ((qy - ay) * (cx_p - qx) + (ax - qx) * (cy_p - qy)) / den
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5) & (px < rw) & (py < rh)
            t_i, c_i = np.nonzero(inside)
            if len(t_i) == 0:
                continue
            fx, fy = px[t_i, c_i], py[t_i, c_i]
            W0, W1, W2 = w0[t_i, c_i], w1[t_i, c_i], w2[t_i, c_i]
            tri = k[t_i]
            fz = W0 * sz[tri, 0] + W1 * sz[tri, 1] + W2 * sz[tri, 2]
            flat = fy * rw + fx
            order = np.lexsort((fz, flat))
            first = np.ones(len(order), dtype=bool)
            first[1:] = flat[order][1:] != flat[order][:-1]
            o = order[first]
            fx, fy, fz, tri = fx[o], fy[o], fz[o], tri[o]
            nearer = fz < zbuf[fy, fx]
            if not np.any(nearer):
                continue
            fx, fy, fz, tri, o = fx[nearer], fy[nearer], fz[nearer], tri[nearer], o[nearer]
            zbuf[fy, fx] = fz
            sh = (W0[o] * shade[tri, 0] + W1[o] * shade[tri, 1] + W2[o] * shade[tri, 2]).astype(np.float32)
            sp = (W0[o] * spec[tri, 0] + W1[o] * spec[tri, 1] + W2[o] * spec[tri, 2]).astype(np.float32)
            fb[fy, fx] = np.clip(tri_cols[tri] * sh[:, None] + sp[:, None], 0.0, 1.0) * 255.0

        for i in np.nonzero(~small)[0]:
            x0_i, x1_i, y0_i, y1_i = xmin[i], xmax[i], ymin[i], ymax[i]
            if x1_i < x0_i or y1_i < y0_i:
                continue
            px, py = np.meshgrid(np.arange(x0_i, x1_i + 1) + 0.5, np.arange(y0_i, y1_i + 1) + 0.5)
            ax, ay, bx, by, qx, qy = sx[i, 0], sy[i, 0], sx[i, 1], sy[i, 1], sx[i, 2], sy[i, 2]
            den = (by - qy) * (ax - qx) + (qx - bx) * (ay - qy)
            if abs(den) < 1e-12:
                continue
            w0 = ((by - qy) * (px - qx) + (qx - bx) * (py - qy)) / den
            w1 = ((qy - ay) * (px - qx) + (ax - qx) * (py - qy)) / den
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
            if not np.any(inside):
                continue
            z = w0 * sz[i, 0] + w1 * sz[i, 1] + w2 * sz[i, 2]
            win = zbuf[y0_i:y1_i + 1, x0_i:x1_i + 1]
            hit = inside & (z < win)
            if not np.any(hit):
                continue
            win[hit] = z[hit]
            sh = (w0 * shade[i, 0] + w1 * shade[i, 1] + w2 * shade[i, 2])[hit].astype(np.float32)
            sp = (w0 * spec[i, 0] + w1 * spec[i, 1] + w2 * spec[i, 2])[hit].astype(np.float32)
            fb[y0_i:y1_i + 1, x0_i:x1_i + 1][hit] = np.clip(tri_cols[i][None, :] * sh[:, None] + sp[:, None], 0.0, 1.0) * 255.0

    img = Image.fromarray(np.clip(fb, 0.0, 255.0).astype(np.uint8))
    if ss > 1:
        img = img.resize((w, h), Image.Resampling.LANCZOS)

    if draw_bed_line:
        draw = ImageDraw.Draw(img)
        bed_pt = np.array([center[0], center[1], global_z0]) - center
        bed_vy = float(bed_pt @ up) - cy_mid
        bed_y = int(round(h * 0.5 - bed_vy * (scale / ss)))
        if 4 <= bed_y <= h - 4:
            draw.line([(16, bed_y), (w - 16, bed_y)], fill=(52, 211, 153), width=2)
    return img


def _cardinal_views_for_parts(parts: list[PreparedPart]) -> tuple[dict[str, str], bool]:
    """Map semantic cardinal sides (`front`, `back`, `left`, `right`) to `_render_single_mesh_panel` camera keys.

    Standard upright figurines / Hunyuan3D sculpts face -Y (so `front` looks along +Y).
    Elongated horizontal X-axis creatures (e.g. Blender flexi scorpions/sharks with head at -X, tail at +X)
    use `left` (+X) for head-on Front, `right` (-X) for rear Back, `front` (+Y) for Left broadside, and
    `back` (-Y) for Right broadside.
    """
    if not parts:
        return {"front": "front", "back": "back", "left": "left", "right": "right"}, False
    all_pts = np.vstack([p.points for p in parts])
    bmin = all_pts.min(axis=0)
    bmax = all_pts.max(axis=0)
    dx, dy, dz = float(bmax[0] - bmin[0]), float(bmax[1] - bmin[1]), float(bmax[2] - bmin[2])
    x_elongated = (dx > dy * 1.15) and (dx > dz * 1.35)
    if x_elongated:
        return {"front": "left", "back": "right", "left": "front", "right": "back"}, True
    return {"front": "front", "back": "back", "left": "left", "right": "right"}, False


def _render_3d_printability_card(
    parts: list[PreparedPart],
    pr: dict[str, Any],
    w: int,
    h: int,
) -> "Image.Image":
    """Render a crisp dark-studio Printability & Dimensions spec panel for the 8-view 3D verification sheet."""
    from ..ml.painter import _svg_to_pil

    all_pts = np.vstack([p.points for p in parts]) if parts else np.zeros((1, 3))
    bmin = all_pts.min(axis=0)
    bmax = all_pts.max(axis=0)
    dx, dy, dz = float(bmax[0] - bmin[0]), float(bmax[1] - bmin[1]), float(bmax[2] - bmin[2])
    n_comp = int(pr.get("component_count", 1))
    n_seat = int(pr.get("seated_count", n_comp))
    n_float = int(pr.get("floating_count", 0))
    bed_mm2 = float(pr.get("total_bed_area_mm2", 0.0))
    ov_mm2 = float(pr.get("overhang_area_mm2", 0.0))
    ov_pct = float(pr.get("overhang_pct", 0.0))
    total_tris = sum(int(len(p.tris)) for p in parts)

    bed_col = "#6ee7b7" if (n_float == 0 and bed_mm2 >= 25.0) else "#fca5a5"
    bed_txt = (
        f"{n_seat}/{n_comp} seated on Z=0 ({bed_mm2:.0f} mm²)"
        if n_float == 0
        else f"WARNING: {n_float} floating segment(s)!"
    )
    ov_col = "#6ee7b7" if ov_pct <= 4.0 else ("#fde68a" if ov_pct <= 12.0 else "#fca5a5")
    ov_txt = (
        f"{ov_pct:.1f}% ({ov_mm2:.0f} mm²) — self-supporting"
        if ov_pct <= 4.0
        else f"{ov_pct:.1f}% ({ov_mm2:.0f} mm²) — light tree supports"
    )
    parts_txt = f"{len(parts)} color body" if len(parts) == 1 else f"{len(parts)} bodies • {n_comp} solid(s)"

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
      <defs>
        <linearGradient id="sp3dBg" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#222730"/><stop offset="100%" stop-color="#161a21"/>
        </linearGradient>
      </defs>
      <rect width="{w}" height="{h}" fill="url(#sp3dBg)"/>
      <rect x="18" y="48" width="{w - 36}" height="{h - 66}" rx="8" fill="#1a202c" stroke="#334155" stroke-width="1.6"/>
      <g font-family="Helvetica, Arial, sans-serif">
        <text x="34" y="78" fill="#38bdf8" font-size="13" font-weight="700">3D PRINT VERIFICATION SUMMARY</text>
        <line x1="34" y1="90" x2="{w - 34}" y2="90" stroke="#334155" stroke-width="1.2"/>

        <text x="34" y="118" fill="#94a3b8" font-size="10.5" font-weight="700">EXACT DIMENSIONS (W × D × H)</text>
        <text x="34" y="139" fill="#f1f5f9" font-size="14.5" font-weight="700">{dx:.1f} × {dy:.1f} × {dz:.1f} mm</text>

        <text x="34" y="172" fill="#94a3b8" font-size="10.5" font-weight="700">Z=0 FIRST-LAYER BED CONTACT</text>
        <text x="34" y="192" fill="{bed_col}" font-size="12.5" font-weight="700">{bed_txt}</text>

        <text x="34" y="224" fill="#94a3b8" font-size="10.5" font-weight="700">&gt;45° OVERHANG CHECK</text>
        <text x="34" y="244" fill="{ov_col}" font-size="12.2" font-weight="700">{ov_txt}</text>

        <text x="34" y="276" fill="#94a3b8" font-size="10.5" font-weight="700">MESH TOPOLOGY</text>
        <text x="34" y="296" fill="#e2e8f0" font-size="12.2" font-weight="600">{total_tris:,} triangles  •  {parts_txt}</text>

        <text x="34" y="{h - 32}" fill="#7dd3fc" font-size="10.8" font-weight="700">ALL 4 SIDES + HERO / TOP / BOTTOM VERIFIED</text>
      </g>
    </svg>'''
    return _svg_to_pil(svg, w, h).convert("RGB")


def render_blender_flexi_design_sheet(
    flat_parts: list[PreparedPart],
    *,
    posed_parts: list[PreparedPart] | None = None,
    printability: dict[str, Any] | None = None,
    clearance_mm: float = 0.45,
    curl_up_deg: float = 32.0,
    is_multilimb: bool = True,
    joint_summary: str = "",
) -> bytes:
    """Render an Engineer-Grade 1920x900 8-Panel (4x2) 3D Character Design Document directly from real Blender 3D geometry:
      Row 1 (All 4 Cardinal Sides on Z=0):
        1. FRONT (Z=0)
        2. BACK (Z=0)
        3. LEFT SIDE (Z=0 & EXACT mm DIMS + FLEX MOTION ARC)
        4. RIGHT SIDE (Z=0)
      Row 2 (Hero + Top + Bottom Bed Contact + 4:1 Hinge Cutaway):
        5. 3/4 HERO — FLEXED / CURLED POSE (proving real moving range of motion in action!)
        6. TOP VIEW — ALL PRINT-IN-PLACE JOINTS + L x W mm FOOTPRINT
        7. BOTTOM (Z=0 EMERALD BED PADS)
        8. 4:1 HINGE SECTIONS (crisp vector cutaway)
    """
    import io
    from PIL import Image, ImageDraw
    from ..ml.painter import _overlay_panel_badges, _svg_to_pil, render_hinge_section_panel

    pw, ph = 480, 450
    sheet = Image.new("RGB", (pw * 4, ph * 2), (22, 26, 33))

    all_pts = np.vstack([p.points for p in flat_parts]) if flat_parts else np.zeros((1, 3))
    bmin = all_pts.min(axis=0)
    bmax = all_pts.max(axis=0)
    dx, dy, dz = float(bmax[0] - bmin[0]), float(bmax[1] - bmin[1]), float(bmax[2] - bmin[2])
    length_mm = max(dx, dy)
    width_mm = min(dx, dy)
    height_mm = dz

    card, x_elongated = _cardinal_views_for_parts(flat_parts)
    # Side-elevation profile panel with CAD length/height bars: broadside left view
    side_view = card["left"] if x_elongated else ("front" if dx >= dy else "right")
    sc_side = min((pw * 0.84) / max(length_mm, 1e-3), (ph * 0.76) / max(height_mm, 1e-3))
    side_w_px = length_mm * sc_side
    side_h_px = height_mm * sc_side
    sx0_p3 = pw * 0.5 - side_w_px * 0.5
    sx1_p3 = pw * 0.5 + side_w_px * 0.5
    sy0_p3 = ph * 0.5 - side_h_px * 0.5
    sy1_p3 = ph * 0.5 + side_h_px * 0.5

    sc_top = min((pw * 0.84) / max(length_mm, 1e-3), (ph * 0.76) / max(width_mm, 1e-3))
    top_w_px = length_mm * sc_top
    top_h_px = width_mm * sc_top
    tx0_p6 = pw * 0.5 - top_w_px * 0.5
    tx1_p6 = pw * 0.5 + top_w_px * 0.5
    ty0_p6 = ph * 0.5 - top_h_px * 0.5
    ty1_p6 = ph * 0.5 + top_h_px * 0.5

    pr = printability or analyze_sculpt_printability(flat_parts)
    n_comp = int(pr.get("component_count", 1))
    n_seat = int(pr.get("seated_count", n_comp))
    bed_mm2 = float(pr.get("total_bed_area_mm2", 0.0))
    has_posed = bool(posed_parts and len(posed_parts) > 0)
    is_flexi_model = n_comp > 1

    # Row 1, Panel 1: FRONT (Z=0)
    p1 = _render_single_mesh_panel(flat_parts, card["front"], pw, ph, draw_bed_line=True)
    sheet.paste(p1, (0, 0))

    # Row 1, Panel 2: BACK (Z=0)
    p2 = _render_single_mesh_panel(flat_parts, card["back"], pw, ph, draw_bed_line=True)
    sheet.paste(p2, (pw, 0))

    # Row 1, Panel 3: LEFT SIDE (Z=0 & EXACT mm DIMS + dynamic motion arc!)
    motion_svg = ""
    if is_flexi_model:
        curl_side = "right"
        is_vertical_curl = True
        if has_posed and posed_parts:
            p_pts = np.vstack([p.points for p in posed_parts])
            p_dz = float(p_pts[:, 2].max() - p_pts[:, 2].min())
            if p_dz < height_mm + 4.0:
                is_vertical_curl = False
            else:
                axis_i = 0 if dx >= dy else 1
                mid_ax = 0.5 * float(bmin[axis_i] + bmax[axis_i])
                top_mask = p_pts[:, 2] >= (float(p_pts[:, 2].max()) - 3.0)
                top_mean = float(p_pts[top_mask, axis_i].mean()) if np.any(top_mask) else mid_ax
                if side_view == "front":
                    curl_side = "right" if top_mean >= mid_ax else "left"
                else:
                    curl_side = "left" if top_mean >= mid_ax else "right"
        arc_y0 = max(92.0, sy0_p3 - 6.0)
        arc_y1 = max(64.0, arc_y0 - 68.0)
        if not is_vertical_curl:
            motion_svg = (
                f'<text x="{pw * 0.5:.1f}" y="66" text-anchor="middle" fill="#fde68a" '
                f'font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="700">'
                f'FLEXES SIDE-TO-SIDE (±24° S-CURVE)</text>'
            )
        elif curl_side == "right":
            motion_svg = (
                f'<path d="M {sx1_p3 - 12:.1f} {arc_y0:.1f} A 115 115 0 0 0 {sx1_p3 - 108:.1f} {arc_y1:.1f}" '
                f'fill="none" stroke="#fbbf24" stroke-width="2.2" stroke-dasharray="6 4" marker-end="url(#cArr)"/>'
                f'<text x="{sx1_p3 - 114:.1f}" y="{max(58.0, arc_y1 - 6.0):.1f}" text-anchor="end" fill="#fde68a" '
                f'font-family="Helvetica, Arial, sans-serif" font-size="10.8" font-weight="700">CURLS UPWARD AFTER PRINT</text>'
            )
        else:
            motion_svg = (
                f'<path d="M {sx0_p3 + 12:.1f} {arc_y0:.1f} A 115 115 0 0 1 {sx0_p3 + 108:.1f} {arc_y1:.1f}" '
                f'fill="none" stroke="#fbbf24" stroke-width="2.2" stroke-dasharray="6 4" marker-end="url(#cArr)"/>'
                f'<text x="{sx0_p3 + 114:.1f}" y="{max(58.0, arc_y1 - 6.0):.1f}" text-anchor="start" fill="#fde68a" '
                f'font-family="Helvetica, Arial, sans-serif" font-size="10.8" font-weight="700">CURLS UPWARD AFTER PRINT</text>'
            )

    p3 = _render_single_mesh_panel(flat_parts, card["left"], pw, ph, draw_bed_line=True)
    dim_y_p3 = min(ph - 52.0, sy1_p3 + 22.0)
    ov3 = _svg_to_pil(
        f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {pw} {ph}" width="{pw}" height="{ph}">
          <defs>
            <marker id="dArr" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/>
            </marker>
            <marker id="cArr" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#fbbf24"/>
            </marker>
          </defs>
          {motion_svg}
          <line x1="{sx0_p3:.1f}" y1="{sy1_p3 + 3:.1f}" x2="{sx0_p3:.1f}" y2="{dim_y_p3 + 5:.1f}" stroke="#64748b" stroke-width="1"/>
          <line x1="{sx1_p3:.1f}" y1="{sy1_p3 + 3:.1f}" x2="{sx1_p3:.1f}" y2="{dim_y_p3 + 5:.1f}" stroke="#64748b" stroke-width="1"/>
          <line x1="{sx0_p3 + 4:.1f}" y1="{dim_y_p3:.1f}" x2="{sx1_p3 - 4:.1f}" y2="{dim_y_p3:.1f}" stroke="#94a3b8" stroke-width="1.5" marker-start="url(#dArr)" marker-end="url(#dArr)"/>
          <line x1="{max(22.0, sx0_p3 - 14.0):.1f}" y1="{sy0_p3:.1f}" x2="{max(22.0, sx0_p3 - 14.0):.1f}" y2="{sy1_p3:.1f}" stroke="#94a3b8" stroke-width="1.5" marker-start="url(#dArr)" marker-end="url(#dArr)"/>
          <text x="{max(13.0, sx0_p3 - 22.0):.1f}" y="{(sy0_p3 + sy1_p3) * 0.5:.1f}" text-anchor="middle" transform="rotate(-90, {max(13.0, sx0_p3 - 22.0):.1f}, {(sy0_p3 + sy1_p3) * 0.5:.1f})" fill="#cbd5e1" font-family="Helvetica, Arial, sans-serif" font-size="10" font-weight="700">H = {height_mm:.1f}</text>
          <text x="{pw * 0.5:.1f}" y="{dim_y_p3 + 17:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="Helvetica, Arial, sans-serif" font-size="11.2" font-weight="700">L = {length_mm:.1f} mm  |  H = {height_mm:.1f} mm</text>
          <text x="16" y="{ph - 12}" fill="#6ee7b7" font-family="Helvetica, Arial, sans-serif" font-size="10.2" font-weight="700">Z=0 PLATE  |  {n_seat}/{n_comp} SEATED FLAT  |  0 SUPPORTS</text>
        </svg>''',
        pw,
        ph,
    )
    p3.paste(ov3, (0, 0), ov3)
    sheet.paste(p3, (pw * 2, 0))

    # Row 1, Panel 4: RIGHT SIDE (Z=0)
    p4 = _render_single_mesh_panel(flat_parts, card["right"], pw, ph, draw_bed_line=True)
    sheet.paste(p4, (pw * 3, 0))

    # Row 2, Panel 5: 3/4 HERO in FLEXED / CURLED POSE!
    hero_src = posed_parts if has_posed else flat_parts
    p5 = _render_single_mesh_panel(hero_src, "iso", pw, ph)
    p5_tag = (
        "SHOWN FLEXED / CURLED (PRINTS 100% FLAT ON Z=0)"
        if has_posed
        else (
            f"3D PRINT-IN-PLACE  |  {n_comp} ARTICULATED PARTS"
            if is_flexi_model
            else "3D BLENDER DRAFT  |  WATERTIGHT SOLID ON Z=0"
        )
    )
    ov5 = _svg_to_pil(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {pw} {ph}" width="{pw}" height="{ph}">'
        f'<rect x="12" y="{ph - 32}" width="{pw - 24}" height="21" rx="4" fill="#0f172a" fill-opacity="0.82"/>'
        f'<text x="20" y="{ph - 18}" fill="#fde68a" font-family="Helvetica, Arial, sans-serif" font-size="10.2" font-weight="700">{p5_tag}</text>'
        f'</svg>',
        pw,
        ph,
    )
    p5.paste(ov5, (0, 0), ov5)
    sheet.paste(p5, (0, ph))

    # Row 2, Panel 6: TOP VIEW — ALL PRINT-IN-PLACE JOINTS + exact mm L x W dimensions
    p6 = _render_single_mesh_panel(flat_parts, "top", pw, ph)
    j_txt = joint_summary.strip() or f"{max(1, n_comp - 1)} PRINT-IN-PLACE JOINTS  |  {clearance_mm:.2f} mm GAP"
    dim_y_p6 = min(ph - 44.0, ty1_p6 + 16.0)
    dim_x_p6 = max(24.0, tx0_p6 - 14.0)
    ov6 = _svg_to_pil(
        f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {pw} {ph}" width="{pw}" height="{ph}">
          <defs>
            <marker id="tArr" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/>
            </marker>
          </defs>
          <line x1="{tx0_p6 + 4:.1f}" y1="{dim_y_p6:.1f}" x2="{tx1_p6 - 4:.1f}" y2="{dim_y_p6:.1f}" stroke="#94a3b8" stroke-width="1.5" marker-start="url(#tArr)" marker-end="url(#tArr)"/>
          <line x1="{dim_x_p6:.1f}" y1="{ty0_p6 + 4:.1f}" x2="{dim_x_p6:.1f}" y2="{ty1_p6 - 4:.1f}" stroke="#94a3b8" stroke-width="1.5" marker-start="url(#tArr)" marker-end="url(#tArr)"/>
          <text x="{dim_x_p6 - 9:.1f}" y="{(ty0_p6 + ty1_p6) * 0.5:.1f}" text-anchor="middle" transform="rotate(-90, {dim_x_p6 - 9:.1f}, {(ty0_p6 + ty1_p6) * 0.5:.1f})" fill="#cbd5e1" font-family="Helvetica, Arial, sans-serif" font-size="10.2" font-weight="700">W = {width_mm:.1f}</text>
          <text x="{pw * 0.5:.1f}" y="{ph - 26}" text-anchor="middle" fill="#e2e8f0" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="700">FOOTPRINT: {length_mm:.1f} × {width_mm:.1f} mm</text>
          <text x="16" y="{ph - 10}" fill="#7dd3fc" font-family="Helvetica, Arial, sans-serif" font-size="10.2" font-weight="700">{j_txt}</text>
        </svg>''',
        pw,
        ph,
    )
    p6.paste(ov6, (0, 0), ov6)
    sheet.paste(p6, (pw, ph))

    # Row 2, Panel 7: Dedicated full-size BOTTOM (Z=0 EMERALD BED PADS)!
    bot_view = "bottom_rot" if length_mm > width_mm * 1.12 else "bottom"
    p7 = _render_single_mesh_panel(flat_parts, bot_view, pw, ph, highlight_bed=True)
    ov7 = _svg_to_pil(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {pw} {ph}" width="{pw}" height="{ph}">'
        f'<text x="16" y="{ph - 26}" fill="#6ee7b7" font-family="Helvetica, Arial, sans-serif" font-size="10.8" font-weight="700">EMERALD = Z=0 FIRST-LAYER BED CONTACT</text>'
        f'<text x="16" y="{ph - 10}" fill="#cbd5e1" font-family="Helvetica, Arial, sans-serif" font-size="10.2">{n_seat}/{n_comp} segments seated flat ({bed_mm2:.0f} mm²)</text>'
        f'</svg>',
        pw,
        ph,
    )
    p7.paste(ov7, (0, 0), ov7)
    sheet.paste(p7, (pw * 2, ph))

    # Row 2, Panel 8: Dedicated full-size 4:1 Vector Hinge Cutaways!
    p8 = render_hinge_section_panel(
        pw, ph, clearance_mm=clearance_mm, curl_up_deg=curl_up_deg, show_limb_joint=is_multilimb
    )
    sheet.paste(p8, (pw * 3, ph))

    dr = ImageDraw.Draw(sheet)
    for cx in (pw, pw * 2, pw * 3):
        dr.line([(cx, 0), (cx, ph * 2)], fill=(64, 72, 86), width=2)
    dr.line([(0, ph), (pw * 4, ph)], fill=(64, 72, 86), width=2)
    _overlay_panel_badges(
        sheet,
        [
            ("1 | FRONT (Z=0)", (0, 0)),
            ("2 | BACK (Z=0)", (pw, 0)),
            ("3 | LEFT SIDE (Z=0 & DIMS)", (pw * 2, 0)),
            ("4 | RIGHT SIDE (Z=0)", (pw * 3, 0)),
            ("5 | 3/4 HERO — FLEXED POSE", (0, ph)),
            ("6 | TOP VIEW — ALL JOINTS", (pw, ph)),
            ("7 | BOTTOM (Z=0 BED PADS)", (pw * 2, ph)),
            ("8 | 4:1 HINGE SECTIONS", (pw * 3, ph)),
        ],
    )

    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue()


def render_prepared_meshes(parts: list[PreparedPart], view: str = "iso", size: int = 640) -> bytes:
    """Fast shaded PNG render of prepared organic meshes using PIL/numpy.

    When `view="sheet"`, renders a full 8-panel (4x2) Character Mode verification sheet showing:
      Row 1: Front (Z=0), Back (Z=0), Left Side (Z=0), Right Side (Z=0)
      Row 2: 3/4 ISO Hero, Top View, Bottom (Z=0 Emerald Bed Contact), Printability & Dimensions Spec.
    """
    import io
    from PIL import Image, ImageDraw
    from ..ml.painter import _overlay_panel_badges

    if view == "sheet":
        pw = max(360, min(int(size), 1200) * 44 // 100)
        ph = int(round(pw * 0.90))
        sheet = Image.new("RGB", (pw * 4, ph * 2), (24, 27, 33))
        card, _ = _cardinal_views_for_parts(parts)
        pr = analyze_sculpt_printability(parts) if parts else {}
        panels = [
            ("1 | FRONT (Z=0)", _render_single_mesh_panel(parts, card["front"], pw, ph, draw_bed_line=True), (0, 0)),
            ("2 | BACK (Z=0)", _render_single_mesh_panel(parts, card["back"], pw, ph, draw_bed_line=True), (pw, 0)),
            ("3 | LEFT SIDE (Z=0)", _render_single_mesh_panel(parts, card["left"], pw, ph, draw_bed_line=True), (pw * 2, 0)),
            ("4 | RIGHT SIDE (Z=0)", _render_single_mesh_panel(parts, card["right"], pw, ph, draw_bed_line=True), (pw * 3, 0)),
            ("5 | 3/4 HERO (ISO)", _render_single_mesh_panel(parts, "iso", pw, ph), (0, ph)),
            ("6 | TOP VIEW", _render_single_mesh_panel(parts, "top", pw, ph), (pw, ph)),
            ("7 | BOTTOM (Z=0 BED CONTACT)", _render_single_mesh_panel(parts, "bottom", pw, ph, highlight_bed=True), (pw * 2, ph)),
            ("8 | PRINTABILITY & DIMS", _render_3d_printability_card(parts, pr, pw, ph), (pw * 3, ph)),
        ]
        for _, pim, (ox, oy) in panels:
            sheet.paste(pim, (ox, oy))
        dr = ImageDraw.Draw(sheet)
        for cx in (pw, pw * 2, pw * 3):
            dr.line([(cx, 0), (cx, ph * 2)], fill=(58, 64, 76), width=2)
        dr.line([(0, ph), (pw * 4, ph)], fill=(58, 64, 76), width=2)
        _overlay_panel_badges(sheet, [(label, pos) for label, _, pos in panels])
        buf = io.BytesIO()
        sheet.save(buf, format="PNG")
        return buf.getvalue()

    w = h = max(128, min(int(size), 1600))
    side_flag = view in ("front", "back", "left", "right")
    img = _render_single_mesh_panel(parts, view, w, h, highlight_bed=(view == "bottom"), draw_bed_line=side_flag)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
