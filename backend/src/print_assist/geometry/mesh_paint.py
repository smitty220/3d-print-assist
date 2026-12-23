"""Per-triangle MMU3 / AMS painting, UV-to-filament quantization, smooth countershading,
and interactive 3D crease-guided Smart-Fill & Brush painting for Character Mode sculpts.

Unlike destructive boolean color prisms that slice delicate 1–2 mm sculpted teeth and bleed through
thin lips, per-triangle MMU3 segmentation preserves ONE 100% watertight articulated solid and exports
native PrusaSlicer / OrcaSlicer / Bambu Studio `slic3rpe:mmu_segmentation` attributes in `.3mf`.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from typing import Iterable

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def encode_mmu_segmentation(slot: int) -> str:
    """Encode a 1-based extruder/filament slot for an unsplit triangle in PrusaSlicer / Bambu Studio 3MF.

    Verified directly against `TriangleSelector::serialize()` and `FacetsAnnotation::get_triangle_as_string()`:
      - Slot 1 (default object extruder): "" (omit attribute)
      - Slot 2: "8"
      - Slot 3..17: f"{slot - 3:X}C"  (3 -> "0C", 4 -> "1C", 5 -> "2C", 6 -> "3C", ...)
    """
    s = int(slot)
    if s <= 1:
        return ""
    if s == 2:
        return "8"
    n = s - 3
    nibbles = ["C"]
    while n >= 15:
        nibbles.append("F")
        n -= 15
    nibbles.append(f"{n:X}")
    return "".join(reversed(nibbles))


def normalize_hex(col: str | None, fallback: str = "#527292") -> str:
    if not col:
        return fallback
    s = col.strip()
    if not s.startswith("#"):
        s = "#" + s
    if len(s) == 7:
        try:
            int(s[1:], 16)
            return s.lower()
        except ValueError:
            pass
    return fallback


def hex_to_rgb(hx: str) -> np.ndarray:
    s = normalize_hex(hx).lstrip("#")
    return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float32)


def rgb_to_hex(rgb: Iterable[float]) -> str:
    r, g, b = [int(np.clip(round(float(v)), 0, 255)) for v in rgb][:3]
    return f"#{r:02x}{g:02x}{b:02x}"


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB `(..., 3)` in `[0, 255]` to CIE Lab (D65) in pure NumPy."""
    c = np.clip(np.asarray(rgb, dtype=np.float32) / 255.0, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))
    X = (lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375) / 0.95047
    Y = (lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750) / 1.00000
    Z = (lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041) / 1.08883
    eps = 0.008856
    kappa = 903.3
    fx = np.where(X > eps, np.cbrt(np.maximum(X, 0.0)), (kappa * X + 16.0) / 116.0)
    fy = np.where(Y > eps, np.cbrt(np.maximum(Y, 0.0)), (kappa * Y + 16.0) / 116.0)
    fz = np.where(Z > eps, np.cbrt(np.maximum(Z, 0.0)), (kappa * Z + 16.0) / 116.0)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def sample_mesh_face_rgb(mesh: trimesh.Trimesh) -> np.ndarray | None:
    """Extract per-triangle sRGB `(F, 3) float32` in `[0, 255]` from a UV-textured or vertex-colored mesh.

    Returns `None` if the mesh has no texture/color variation (e.g. untextured monochrome sculpt).
    """
    vis = getattr(mesh, "visual", None)
    if vis is None or len(mesh.faces) == 0:
        return None

    # 1. UV texture map (e.g. baked by Hunyuan3D-Paint)
    uv = getattr(vis, "uv", None)
    mat = getattr(vis, "material", None)
    tex_img = None
    if mat is not None:
        tex_img = getattr(mat, "image", None)
        if tex_img is None:
            tex_img = getattr(mat, "baseColorTexture", None)
    if uv is not None and len(uv) == len(mesh.vertices) and tex_img is not None:
        arr = np.asarray(tex_img.convert("RGB"), dtype=np.float32)
        H, W, _ = arr.shape
        if H >= 8 and W >= 8:
            uv_arr = np.asarray(uv, dtype=np.float32)
            tri_uv = uv_arr[mesh.faces]  # (F, 3, 2)
            # Sample centroid + 3 vertices (4 samples per triangle) to avoid edge aliasing while staying crisp
            c_uv = tri_uv.mean(axis=1, keepdims=True)
            pts_uv = np.concatenate([c_uv, 0.65 * tri_uv + 0.35 * c_uv], axis=1)  # (F, 4, 2)
            u = np.mod(pts_uv[..., 0], 1.0)
            v = np.mod(pts_uv[..., 1], 1.0)
            px = np.clip(np.rint(u * (W - 1)).astype(np.int32), 0, W - 1)
            py = np.clip(np.rint((1.0 - v) * (H - 1)).astype(np.int32), 0, H - 1)
            samples = arr[py, px]  # (F, 4, 3)
            # Weight centroid higher for clean crisp features
            face_rgb = (0.46 * samples[:, 0] + 0.18 * (samples[:, 1] + samples[:, 2] + samples[:, 3])).astype(np.float32)
            if float(face_rgb.std()) > 6.5:
                return face_rgb

    # 2. Per-face or per-vertex colors
    fcols = getattr(vis, "face_colors", None)
    if fcols is not None and len(fcols) == len(mesh.faces):
        fc = np.asarray(fcols, dtype=np.float32)[:, :3]
        if float(fc.std()) > 6.5:
            return fc
    vcols = getattr(vis, "vertex_colors", None)
    if vcols is not None and len(vcols) == len(mesh.vertices):
        vc = np.asarray(vcols, dtype=np.float32)[:, :3]
        if float(vc.std()) > 6.5:
            return vc[mesh.faces].mean(axis=1)
    return None


def build_face_adjacency(points: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute shared-edge face adjacency `(f1, f2, edge_cos, face_normals)` in `O(F log F)` vectorized NumPy."""
    n_verts = len(points)
    n_faces = len(tris)
    v0 = points[tris[:, 0]]
    v1 = points[tris[:, 1]]
    v2 = points[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    flen = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.divide(fn, np.maximum(flen, 1e-12))

    if n_faces < 2:
        empty_i = np.zeros(0, dtype=np.int32)
        empty_f = np.zeros(0, dtype=np.float32)
        return empty_i, empty_i, empty_f, fn.astype(np.float32)

    all_e = np.vstack((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    ea = np.minimum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    eb = np.maximum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    f_idx = np.tile(np.arange(n_faces, dtype=np.int32), 3)
    keys = ea * max(1, n_verts) + eb
    order = np.argsort(keys)
    ks = keys[order]
    same = ks[:-1] == ks[1:]
    if not np.any(same):
        empty_i = np.zeros(0, dtype=np.int32)
        empty_f = np.zeros(0, dtype=np.float32)
        return empty_i, empty_i, empty_f, fn.astype(np.float32)

    o1 = order[:-1][same]
    o2 = order[1:][same]
    f1 = f_idx[o1]
    f2 = f_idx[o2]
    dots = np.clip(np.einsum("ij,ij->i", fn[f1], fn[f2]), -1.0, 1.0).astype(np.float32)
    return f1, f2, dots, fn.astype(np.float32)


def transfer_face_rgb_to_target(
    src_points: np.ndarray,
    src_tris: np.ndarray,
    src_face_rgb: np.ndarray,
    dst_points: np.ndarray,
    dst_tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transfer per-triangle RGB from pre-flexi textured mesh to post-flexi target mesh via nearest surface centroid.

    Returns `(dst_rgb (F_dst, 3), dist_mm (F_dst,))`. Triangles far from the original outer skin
    (e.g. newly cut internal flexi walls & hinge channels) have larger `dist_mm` so they can be forced to Slot 1.
    """
    src_c = src_points[src_tris].mean(axis=1)
    dst_c = dst_points[dst_tris].mean(axis=1)
    tree = cKDTree(src_c)
    dists, idxs = tree.query(dst_c, k=1)
    return src_face_rgb[idxs].astype(np.float32), dists.astype(np.float32)


def _shading_invariant_feat(lab: np.ndarray) -> np.ndarray:
    """Map CIE Lab `(..., 3)` into a shading-invariant filament feature space.

    Ambient-occlusion shading on 3D painted textures shifts luminance `L` smoothly across a single
    filament (e.g. lit slate blue L=50 vs shadowed flank slate blue L=30, or lit cream L=90 vs
    shadowed belly tan L=60) WITHOUT changing hue `(a, b)`. Compressing mid-tone `L` while
    stretching true Jet Black (`L < 24`) and Pure White (`L > 86, low chroma`) ensures:
      - Lit + shadowed regions of the same plastic stay ONE clean uniform filament slot (zero stripes!)
      - Small crisp Jet-Black pupils & Pure-White teeth/sclera ALWAYS get dedicated filament slots!
    """
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]
    chroma = np.hypot(a, b)
    # Gently compress mid-tone L (0.34x) so lit & shadowed plastic of the same hue stay ONE uniform filament,
    # while lifting ONLY neutral Pure White (L > 85, chroma < 6.0 -> teeth & eye sclera) and dropping true
    # Jet Black (L < 20 -> pupils) cleanly away from warm lit cream highlights (`b* >= 6`)!
    L_feat = 50.0 + (L - 50.0) * 0.34
    dark_boost = np.clip((20.0 - L) / 11.0, 0.0, 1.8) * 28.0
    white_boost = np.clip((L - 85.0) / 9.0, 0.0, 1.4) * np.clip((6.2 - chroma) / 4.2, 0.0, 1.0) * 26.0
    L_feat = L_feat - dark_boost + white_boost
    return np.stack([L_feat, a * 1.40, b * 1.40], axis=-1).astype(np.float32)


def quantize_face_colors_to_filaments(
    points: np.ndarray,
    tris: np.ndarray,
    face_rgb: np.ndarray,
    *,
    max_colors: int = 5,
    protected_mask: np.ndarray | None = None,
    crease_deg: float = 24.0,
    min_delta_e: float = 22.0,
    min_cluster_frac: float = 0.0008,
) -> tuple[np.ndarray, dict[int, str], list[str]]:
    """Quantize continuous 3D surface RGB into up to `max_colors` crisp PLA filament slots with
    shading-invariant chromaticity clustering + 3D crease-respecting Potts smoothing (color boundaries
    snap cleanly to real 3D eye/tooth/lip creases with ZERO shading stripes!).

    Returns `(face_filaments [F] int32 1..K, palette {slot: '#rrggbb'}, summary_notes)`.
    """
    n_faces = len(tris)
    k_max = max(1, min(8, int(max_colors)))
    if n_faces == 0:
        return np.ones(0, dtype=np.int32), {1: "#527292"}, []

    v0, v1, v2 = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    areas = (0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)).astype(np.float32)
    areas = np.maximum(areas, 1e-6)

    prot = np.zeros(n_faces, dtype=bool) if protected_mask is None else np.asarray(protected_mask, dtype=bool)
    outer_idx = np.nonzero(~prot)[0]
    if len(outer_idx) < 20:
        outer_idx = np.arange(n_faces, dtype=np.int32)

    lab_all = rgb_to_lab(face_rgb)
    feat_all = _shading_invariant_feat(lab_all)
    rgb_out = face_rgb[outer_idx]
    lab_out = lab_all[outer_idx]
    feat_out = feat_all[outer_idx]
    area_out = areas[outer_idx]
    tot_area = float(area_out.sum())

    if k_max == 1:
        mean_rgb = np.average(rgb_out, axis=0, weights=area_out)
        hx = rgb_to_hex(mean_rgb)
        return np.ones(n_faces, dtype=np.int32), {1: hx}, [f"single-color ({hx})"]

    # Deterministic subsample for fast clustering
    rng = np.random.default_rng(42)
    n_sub = min(16000, len(outer_idx))
    sub_sel = rng.choice(len(outer_idx), size=n_sub, replace=False) if len(outer_idx) > n_sub else np.arange(len(outer_idx))
    sub_feat = feat_out[sub_sel]
    sub_lab = lab_out[sub_sel]
    sub_w = area_out[sub_sel]
    sub_tot_w = float(sub_w.sum())

    # 1. Seed 0: Dominant body filament (largest shading-invariant mode in chromaticity space)
    bins = np.rint(sub_feat / 11.0).astype(np.int32)
    uniq_b, inv_b = np.unique(bins, axis=0, return_inverse=True)
    bin_w = np.bincount(inv_b, weights=sub_w)
    dom_b = int(np.argmax(bin_w))
    c0 = np.average(sub_feat[inv_b == dom_b], axis=0, weights=sub_w[inv_b == dom_b]).astype(np.float32)
    centers: list[np.ndarray] = [c0]

    # 2. Dedicated high-contrast feature detectors (never let huge lit/shadow body regions crowd out tiny
    #    Jet-Black eyes/pupils, Pure-White teeth/sclera, or vivid Red/Coral tongues!)
    if k_max >= 3:
        # Jet Black (pupils / dark accents): L < 17, low chroma (excludes soft ambient-occlusion shadows!)
        is_black = (sub_lab[:, 0] < 17.5) & (np.hypot(sub_lab[:, 1], sub_lab[:, 2]) < 14.0)
        if float(sub_w[is_black].sum()) >= sub_tot_w * 0.0012:
            cb = np.average(sub_feat[is_black], axis=0, weights=sub_w[is_black]).astype(np.float32)
            if float(np.linalg.norm(cb - c0)) >= 20.0:
                centers.append(cb)
        # Pure Neutral White (teeth / eye sclera): L > 87, neutral low chroma (< 5.2 — excludes warm lit cream lips!)
        is_white = (sub_lab[:, 0] > 87.0) & (np.hypot(sub_lab[:, 1], sub_lab[:, 2]) < 5.2)
        if len(centers) < k_max and float(sub_w[is_white].sum()) >= sub_tot_w * 0.0008:
            cw = np.average(sub_feat[is_white], axis=0, weights=sub_w[is_white]).astype(np.float32)
            if all(float(np.linalg.norm(cw - c)) >= 16.0 for c in centers):
                centers.append(cw)
        # Vivid Chromatic Accent (e.g. red/pink mouth/tongue, gold badge, bright green trim):
        # Include slightly shaded interior mouth reds/corals (`a* > 11.5` & `chroma > 14.0`) as well as bright accents!
        chroma_sub = np.hypot(sub_lab[:, 1], sub_lab[:, 2])
        is_vivid = (chroma_sub > 24.0) | ((sub_lab[:, 1] > 11.5) & (chroma_sub > 14.0))
        if len(centers) < k_max and float(sub_w[is_vivid].sum()) >= sub_tot_w * 0.0006:
            cv = np.average(sub_feat[is_vivid], axis=0, weights=sub_w[is_vivid]).astype(np.float32)
            if all(float(np.linalg.norm(cv - c)) >= 20.0 for c in centers):
                centers.append(cv)

    # 3. Fill remaining slots (e.g. Warm Cream Belly, secondary color zones) with farthest distinct hue modes
    #    Require strong shading-invariant separation (`>= min_delta_e`) so light/dark shading of the same plastic
    #    NEVER splits into two redundant slots!
    min_seed_w = sub_tot_w * max(0.015, min_cluster_frac * 4.0)
    while len(centers) < k_max:
        c_arr = np.stack(centers, axis=0)
        d2 = np.sum((sub_feat[:, None, :] - c_arr[None, :, :]) ** 2, axis=-1)
        min_d = np.sqrt(d2.min(axis=1))
        best_score = 0.0
        best_center = None
        for bi in range(len(uniq_b)):
            if bin_w[bi] < min_seed_w:
                continue
            m_bi = inv_b == bi
            mean_d = float(np.average(min_d[m_bi], weights=sub_w[m_bi]))
            if mean_d < min_delta_e:
                continue
            cand = np.average(sub_feat[m_bi], axis=0, weights=sub_w[m_bi]).astype(np.float32)
            # Reject pure luminance-only shadows of an existing center (nearly identical chromaticity a*, b*!)
            same_hue_shadow = any(
                math.hypot(float(cand[1] - ex[1]), float(cand[2] - ex[2])) < 11.0
                and abs(float(cand[0] - ex[0])) < 24.0
                for ex in centers
            )
            if same_hue_shadow:
                continue
            score = mean_d * (float(bin_w[bi]) ** 0.50)
            if score > best_score:
                best_score = score
                best_center = cand
        if best_center is None:
            break
        centers.append(best_center)

    # Gentle K-means refinement (only 3 steps; keep locked extreme anchors like Pure White & Jet Black pinned
    # tightly so warm cream lips can't pull Pure White yellow!)
    c_arr = np.stack(centers, axis=0)
    for _ in range(3):
        d2 = np.sum((sub_feat[:, None, :] - c_arr[None, :, :]) ** 2, axis=-1)
        lbl = np.argmin(d2, axis=1)
        for ci in range(len(c_arr)):
            m = lbl == ci
            if np.any(m):
                nc = np.average(sub_feat[m], axis=0, weights=sub_w[m]).astype(np.float32)
                # Keep small extreme anchors (black pupils, pure white teeth/sclera, red tongue) tightly pinned
                frac_m = float(sub_w[m].sum()) / max(1e-6, sub_tot_w)
                alpha = 0.25 if frac_m < 0.06 else 0.80
                c_arr[ci] = (1.0 - alpha) * c_arr[ci] + alpha * nc

    # Drop vanished or nearly-duplicate clusters
    d2_all = np.sum((feat_out[:, None, :] - c_arr[None, :, :]) ** 2, axis=-1)
    lbl_out = np.argmin(d2_all, axis=1)
    keep_c: list[int] = []
    for ci in range(len(c_arr)):
        m = lbl_out == ci
        frac = float(area_out[m].sum()) / max(1e-6, tot_area)
        if frac < min_cluster_frac and ci > 0:
            continue
        if any(float(np.linalg.norm(c_arr[ci] - c_arr[kj])) < 16.0 for kj in keep_c):
            continue
        keep_c.append(ci)
    if not keep_c:
        keep_c = [0]
    c_arr = c_arr[keep_c]

    # Sort slots by descending outer surface area: Slot 1 = Body, Slot 2 = Belly, Slots 3..K = Teeth/Eyes/Mouth!
    d2_full = np.sum((feat_all[:, None, :] - c_arr[None, :, :]) ** 2, axis=-1)
    lbl_full = np.argmin(d2_full, axis=1)
    slot_areas = [float(areas[(lbl_full == ci) & ~prot].sum()) for ci in range(len(c_arr))]
    order = np.argsort(slot_areas)[::-1]
    c_arr = c_arr[order]
    K = len(c_arr)

    # 3D Crease-Respecting Potts Graph Smoothing:
    # Smooth skin edges (< crease_deg) eliminate single-triangle noise; sharp 3D creases (>= crease_deg)
    # act as crisp paint-stop barriers so eyes, teeth, and mouth align cleanly to the 3D sculpt!
    f1, f2, dots, _ = build_face_adjacency(points, tris)
    cos_crease = math.cos(math.radians(crease_deg))
    e_weight = np.where(dots >= cos_crease, 1.0, 0.04).astype(np.float32)

    data_dist = np.sqrt(np.sum((feat_all[:, None, :] - c_arr[None, :, :]) ** 2, axis=-1)).astype(np.float32)
    labels = np.argmin(data_dist, axis=1).astype(np.int32)
    labels[prot] = 0

    if len(f1) > 0 and K > 1:
        smooth_lambda = 12.0
        for _ in range(5):
            votes = np.zeros((n_faces, K), dtype=np.float32)
            valid_e = (~prot[f1]) & (~prot[f2])
            if not np.any(valid_e):
                break
            ef1, ef2, ew = f1[valid_e], f2[valid_e], e_weight[valid_e]
            np.add.at(votes, (ef1, labels[ef2]), ew)
            np.add.at(votes, (ef2, labels[ef1]), ew)
            v_sum = np.maximum(votes.sum(axis=1, keepdims=True), 1e-6)
            nbr_frac = votes / v_sum
            energy = data_dist - smooth_lambda * nbr_frac
            new_labels = np.argmin(energy, axis=1).astype(np.int32)
            new_labels[prot] = 0
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels

        # Absorb tiny isolated (< 8 triangles) disconnected specks into their dominant surrounding color
        adj_lists: list[list[int]] = [[] for _ in range(n_faces)]
        for a, b in zip(f1.tolist(), f2.tolist()):
            if not prot[a] and not prot[b]:
                adj_lists[a].append(b)
                adj_lists[b].append(a)
        visited = prot.copy()
        for start in range(n_faces):
            if visited[start]:
                continue
            lbl_s = int(labels[start])
            comp = [start]
            visited[start] = True
            q = deque([start])
            border_counts: dict[int, int] = {}
            while q:
                cur = q.popleft()
                for nb in adj_lists[cur]:
                    if int(labels[nb]) == lbl_s:
                        if not visited[nb]:
                            visited[nb] = True
                            comp.append(nb)
                            q.append(nb)
                    else:
                        nl = int(labels[nb])
                        border_counts[nl] = border_counts.get(nl, 0) + 1
            if len(comp) < 8 and border_counts:
                best_nb = max(border_counts.items(), key=lambda kv: kv[1])[0]
                for fi in comp:
                    labels[fi] = best_nb

    # Compute crisp representative sRGB hex for each surviving slot (using lit albedo percentile so
    # shadow pixels never muddy clean filament colors; dark slots stay true dark!)
    used_slots = sorted(set(labels.tolist()))
    remap = {old: new_idx + 1 for new_idx, old in enumerate(used_slots)}
    face_filaments = np.array([remap[int(l)] for l in labels], dtype=np.int32)
    face_filaments[prot] = 1

    palette: dict[int, str] = {}
    for old, slot in remap.items():
        m = (face_filaments == slot) & (~prot)
        if not np.any(m):
            m = face_filaments == slot
        px = face_rgb[m]
        luma = px.mean(axis=1)
        med_luma = float(np.median(luma))
        if len(px) >= 16:
            px_lab = rgb_to_lab(px)
            px_chroma = np.hypot(px_lab[:, 1], px_lab[:, 2])
            if med_luma < 52.0 and float(np.median(px_chroma)) < 12.0:
                # True black/dark neutral filament -> crisp dark core (10..45th percentile)
                lo, hi = np.percentile(luma, [10, 45])
                clean_px = px[(luma >= lo) & (luma <= hi)]
            elif float(np.percentile(px_chroma, 75)) > 16.0:
                # Vivid chromatic filament (e.g. recessed red mouth/tongue) -> pick most lit & saturated core!
                c_hi = float(np.percentile(px_chroma, 65))
                l_hi = float(np.percentile(luma, 55))
                clean_px = px[(px_chroma >= c_hi) & (luma >= l_hi)]
                if len(clean_px) < 4:
                    clean_px = px[px_chroma >= c_hi]
            else:
                # Lit matte body/belly/white filament -> well-lit albedo core (62..92th percentile, excluding AO!)
                lo, hi = np.percentile(luma, [62, 92])
                clean_px = px[(luma >= lo) & (luma <= hi)]
            if len(clean_px) >= 4:
                px = clean_px
        med_rgb = np.median(px, axis=0)
        palette[slot] = rgb_to_hex(med_rgb)

    summary = [f"Slot {s} {palette[s]}" for s in sorted(palette)]
    return face_filaments, palette, summary


def _conformal_subdivide_edges(
    points: np.ndarray,
    tris: np.ndarray,
    face_filaments: np.ndarray,
    split_edge_mask_fn,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """100% watertight conformal Red-Green (1/2/3-edge) subdivision along marked mesh edges.

    Every shared edge marked for splitting receives ONE midpoint vertex shared identically by both
    incident triangles -> mathematically zero T-junctions and guaranteed manifold watertightness.
    Returns `(new_points, new_tris, new_face_filaments, parent_face_idx)`.
    """
    n_verts = len(points)
    n_faces = len(tris)
    if n_faces == 0:
        return points, tris, face_filaments, np.zeros(0, dtype=np.int32)

    # Undirected edge keys per face corner-pair: e0=(0,1), e1=(1,2), e2=(2,0)
    e_pairs = np.stack([
        np.stack([np.minimum(tris[:, 0], tris[:, 1]), np.maximum(tris[:, 0], tris[:, 1])], axis=1),
        np.stack([np.minimum(tris[:, 1], tris[:, 2]), np.maximum(tris[:, 1], tris[:, 2])], axis=1),
        np.stack([np.minimum(tris[:, 2], tris[:, 0]), np.maximum(tris[:, 2], tris[:, 0])], axis=1),
    ], axis=1)  # (F, 3, 2)
    e_keys = e_pairs[..., 0].astype(np.int64) * max(1, n_verts) + e_pairs[..., 1].astype(np.int64)  # (F, 3)

    mark_keys: set[int] = split_edge_mask_fn(e_keys)
    if not mark_keys:
        return points, tris, face_filaments, np.arange(n_faces, dtype=np.int32)

    # Create one midpoint vertex per unique marked edge
    sorted_keys = sorted(mark_keys)
    key_to_mid: dict[int, int] = {}
    mid_pts = np.empty((len(sorted_keys), 3), dtype=np.float64)
    nv = max(1, n_verts)
    for idx, k in enumerate(sorted_keys):
        va = k // nv
        vb = k % nv
        mid_pts[idx] = 0.5 * (points[va] + points[vb])
        key_to_mid[k] = n_verts + idx

    new_points = np.vstack([points, mid_pts])
    out_tris: list[tuple[int, int, int]] = []
    out_fils: list[int] = []
    out_parents: list[int] = []

    t_list = tris.tolist()
    k_list = e_keys.tolist()
    f_list = face_filaments.tolist()
    for fi in range(n_faces):
        a, b, c = t_list[fi]
        k0, k1, k2 = k_list[fi]
        m0 = key_to_mid.get(k0, -1)
        m1 = key_to_mid.get(k1, -1)
        m2 = key_to_mid.get(k2, -1)
        fil = f_list[fi]
        n_split = (m0 >= 0) + (m1 >= 0) + (m2 >= 0)
        if n_split == 0:
            out_tris.append((a, b, c))
            out_fils.append(fil)
            out_parents.append(fi)
        elif n_split == 3:
            out_tris.extend([(a, m0, m2), (m0, b, m1), (m2, m1, c), (m0, m1, m2)])
            out_fils.extend((fil, fil, fil, fil))
            out_parents.extend((fi, fi, fi, fi))
        elif n_split == 1:
            if m0 >= 0:
                out_tris.extend([(a, m0, c), (m0, b, c)])
            elif m1 >= 0:
                out_tris.extend([(a, b, m1), (a, m1, c)])
            else:
                out_tris.extend([(a, b, m2), (m2, b, c)])
            out_fils.extend((fil, fil))
            out_parents.extend((fi, fi))
        else:  # n_split == 2: rotate so unsplit edge is (c, a), split edges are (a,b)->mA and (b,c)->mB
            if m2 < 0:
                va, vb, vc, ma, mb = a, b, c, m0, m1
            elif m0 < 0:
                va, vb, vc, ma, mb = b, c, a, m1, m2
            else:
                va, vb, vc, ma, mb = c, a, b, m2, m0
            # Pick shorter diagonal between (va, mb) and (vc, ma) for well-shaped triangles
            d1 = float(np.sum((new_points[va] - new_points[mb]) ** 2))
            d2 = float(np.sum((new_points[vc] - new_points[ma]) ** 2))
            if d1 <= d2:
                out_tris.extend([(ma, vb, mb), (va, ma, mb), (va, mb, vc)])
            else:
                out_tris.extend([(ma, vb, mb), (va, ma, vc), (ma, mb, vc)])
            out_fils.extend((fil, fil, fil))
            out_parents.extend((fi, fi, fi))

    return (
        new_points,
        np.asarray(out_tris, dtype=np.int32),
        np.asarray(out_fils, dtype=np.int32),
        np.asarray(out_parents, dtype=np.int32),
    )


def cut_color_contours_watertight(
    points: np.ndarray,
    tris: np.ndarray,
    face_filaments: np.ndarray,
    *,
    soft_face_probs: np.ndarray | None = None,
    slot_order: list[int] | None = None,
    protected_mask: np.ndarray | None = None,
    smooth_iters: int = 3,
    edge_fair_iters: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Marching-Triangles isocontour cutting + host-edge scalar `t`-fairing.

    Eliminates triangle-edge staircase sawtooths along EVERY multicolor filament seam while keeping:
      - 100% conformal watertight manifold topology (shared edges split at the exact same vertex),
      - 0.000 mm geometric surface drift (new seam vertices lie strictly on existing mesh edges, so even
        sharp 90° sculpted creases and the Z=0 build plate get razor-smooth vector-like contours!),
      - 0 inverted/degenerate triangles (clamped `t in [0.08, 0.92]` along each host edge).
    """
    pts = np.asarray(points, dtype=np.float64)
    tr = np.asarray(tris, dtype=np.int32)
    fils = np.asarray(face_filaments, dtype=np.int32)
    n_verts = len(pts)
    n_faces = len(tr)
    if n_faces < 12 or n_verts < 4:
        return pts.copy(), tr.copy(), fils.copy()

    slots = list(slot_order) if slot_order else sorted(set(int(x) for x in fils.tolist()))
    K = len(slots)
    if K <= 1:
        return pts.copy(), tr.copy(), fils.copy()
    slot_to_idx = {int(s): i for i, s in enumerate(slots)}
    f_idx = np.array([slot_to_idx.get(int(s), 0) for s in fils.tolist()], dtype=np.int32)
    prot = np.zeros(n_faces, dtype=bool) if protected_mask is None else np.asarray(protected_mask, dtype=bool)

    v0, v1, v2 = pts[tr[:, 0]], pts[tr[:, 1]], pts[tr[:, 2]]
    fn_raw = np.cross(v1 - v0, v2 - v0)
    dbl = np.linalg.norm(fn_raw, axis=1)
    areas = np.maximum(0.5 * dbl, 1e-8)
    fn = np.divide(fn_raw, np.maximum(dbl[:, None], 1e-12))

    # Build shared-edge face adjacency & groove weights for anisotropic vertex-field diffusion
    all_e = np.vstack((tr[:, [0, 1]], tr[:, [1, 2]], tr[:, [2, 0]]))
    ea_all = np.minimum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    eb_all = np.maximum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    f_of_e = np.tile(np.arange(n_faces, dtype=np.int32), 3)
    ekeys = ea_all * max(1, n_verts) + eb_all
    ord_e = np.argsort(ekeys)
    ks = ekeys[ord_e]
    same = ks[:-1] == ks[1:]
    if not np.any(same):
        return pts.copy(), tr.copy(), fils.copy()
    o1 = ord_e[:-1][same]
    o2 = ord_e[1:][same]
    f1 = f_of_e[o1]
    f2 = f_of_e[o2]
    e_u = ea_all[o1].astype(np.int32)
    e_v = eb_all[o1].astype(np.int32)

    # Identify small intentional components (< 220 mm^2, e.g. eyes, pupils, nose, buttons) so diffusion never shrinks them
    adj_f: list[list[int]] = [[] for _ in range(n_faces)]
    for a_i, b_i in zip(f1.tolist(), f2.tolist()):
        adj_f[a_i].append(b_i)
        adj_f[b_i].append(a_i)
    small_comp_face = np.zeros(n_faces, dtype=bool)
    tot_area = float(areas.sum()) or 1.0
    small_thresh = min(280.0, tot_area * 0.008)
    vis_c = np.zeros(n_faces, dtype=bool)
    for fi in range(n_faces):
        if vis_c[fi]:
            continue
        lbl = int(f_idx[fi])
        comp = [fi]
        vis_c[fi] = True
        dq = deque([fi])
        while dq:
            u = dq.popleft()
            for nb in adj_f[u]:
                if not vis_c[nb] and int(f_idx[nb]) == lbl:
                    vis_c[nb] = True
                    comp.append(nb)
                    dq.append(nb)
        if float(areas[comp].sum()) < small_thresh:
            small_comp_face[comp] = True

    # 1. Area-weighted vertex class field `v_score[V, K]`
    v_score = np.zeros((n_verts, K), dtype=np.float64)
    for col_v in (0, 1, 2):
        np.add.at(v_score, (tr[:, col_v], f_idx), areas)
    # Pin protected vertices strongly to their protected slot
    if np.any(prot):
        p_faces = np.nonzero(prot)[0]
        for col_v in (0, 1, 2):
            np.add.at(v_score, (tr[p_faces, col_v], f_idx[p_faces]), areas[p_faces] * 500.0)

    v_tot = np.maximum(v_score.sum(axis=1, keepdims=True), 1e-12)
    v_score /= v_tot
    v_allowed = v_score > 1e-6  # never allow a label not already touching this vertex's 1-ring!

    # Optionally blend continuous sub-triangle UV probabilities ONLY on mixed seam vertices & allowed labels
    if soft_face_probs is not None and soft_face_probs.shape == (n_faces, K):
        v_uv = np.zeros((n_verts, K), dtype=np.float64)
        wf = areas[:, None] * np.asarray(soft_face_probs, dtype=np.float64)
        for col_v in (0, 1, 2):
            np.add.at(v_uv, tr[:, col_v], wf)
        v_uv = np.where(v_allowed, v_uv, 0.0)
        uv_sum = v_uv.sum(axis=1, keepdims=True)
        seam_init = (v_score.max(axis=1) < 0.995) & (uv_sum[:, 0] > 1e-9)
        if np.any(seam_init):
            v_uv_norm = np.divide(v_uv, np.maximum(uv_sum, 1e-12))
            v_score[seam_init] = 0.68 * v_score[seam_init] + 0.32 * v_uv_norm[seam_init]

    # Track core interior vertices of small/thin features so smoothing never erodes thin brows/lips/eyes
    v_orig_lbl = np.argmax(v_score, axis=1).astype(np.int32)
    v_orig_max = v_score[np.arange(n_verts), v_orig_lbl]
    v_small = np.zeros(n_verts, dtype=bool)
    if np.any(small_comp_face):
        v_small[tr[small_comp_face].reshape(-1)] = True
    v_prot = np.zeros(n_verts, dtype=bool)
    if np.any(prot):
        v_prot[tr[prot].reshape(-1)] = True

    # 2. Groove-aware anisotropic edge diffusion strictly in a 2-ring band around color seams
    if smooth_iters > 0:
        tri_c = pts[tr].mean(axis=1)
        ev = tri_c[f2] - tri_c[f1]
        ed = np.maximum(np.linalg.norm(ev, axis=1), 1e-9)
        conc = np.einsum("ij,ij->i", fn[f1] - fn[f2], ev / ed[:, None])
        ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", fn[f1], fn[f2]), -1.0, 1.0)))
        # Reduce smoothing across sharp concave grooves so contours snap crisply inside carved seams!
        w_e = np.where(((conc > 0.035) & (ang >= 7.0)) | (ang >= 36.0), 0.10, 1.0).astype(np.float64)

        seam_v = v_orig_max < 0.999
        band_v = seam_v.copy()
        for _ in range(2):
            nxt = band_v.copy()
            nxt[e_u] |= band_v[e_v]
            nxt[e_v] |= band_v[e_u]
            band_v = nxt
        band_v &= (~v_prot)

        for _ in range(int(smooth_iters)):
            acc = np.zeros_like(v_score)
            wsum = np.zeros(n_verts, dtype=np.float64)
            np.add.at(acc, e_u, w_e[:, None] * v_score[e_v])
            np.add.at(acc, e_v, w_e[:, None] * v_score[e_u])
            np.add.at(wsum, e_u, w_e)
            np.add.at(wsum, e_v, w_e)
            avg = np.divide(acc, np.maximum(wsum[:, None], 1e-12))
            alpha = np.where(v_small, 0.24, 0.50)
            upd = (1.0 - alpha[:, None]) * v_score + alpha[:, None] * avg
            # Keep strongly-committed core vertices (>= 0.78 initial consensus) on their own class
            # while still smoothing their continuous score values for clean edge zero-crossings!
            v_score = np.where(band_v[:, None], upd, v_score)
            # Protect spine of small/thin features from ever flipping away
            pin = v_small & (v_orig_max >= 0.65)
            if np.any(pin):
                pin_idx = np.nonzero(pin)[0]
                cur_max = v_score[pin_idx].max(axis=1)
                v_score[pin_idx, v_orig_lbl[pin_idx]] = np.maximum(v_score[pin_idx, v_orig_lbl[pin_idx]], cur_max + 0.05)

    v_lbl = np.argmax(v_score, axis=1).astype(np.int32)

    # 3. Create ONE exact interpolated split vertex on every mesh edge `(u, v)` with `v_lbl[u] != v_lbl[v]`
    diff_e = v_lbl[e_u] != v_lbl[e_v]
    if not np.any(diff_e):
        return pts.copy(), tr.copy(), fils.copy()

    pts_list: list[np.ndarray] = [p for p in pts]
    edge_mid: dict[tuple[int, int], int] = {}
    mid_host: dict[int, tuple[int, int]] = {}
    mid_t: dict[int, float] = {}

    du_idx = e_u[diff_e].tolist()
    dv_idx = e_v[diff_e].tolist()
    for u, v in zip(du_idx, dv_idx):
        key = (u, v) if u < v else (v, u)
        if key in edge_mid:
            continue
        a, b = key
        la, lb = int(v_lbl[a]), int(v_lbl[b])
        sa = max(0.0, float(v_score[a, la] - v_score[a, lb]))
        sb = max(0.0, float(v_score[b, lb] - v_score[b, la]))
        t = float(np.clip(sa / max(sa + sb, 1e-8), 0.10, 0.90))
        mid_id = len(pts_list)
        pts_list.append((1.0 - t) * pts[a] + t * pts[b])
        edge_mid[key] = mid_id
        mid_host[mid_id] = (a, b)
        mid_t[mid_id] = t

    # 4. Conformal Marching-Triangles split (1 -> 1, 3, or 6 watertight triangles with exact CCW winding)
    out_tris: list[tuple[int, int, int]] = []
    out_lbls: list[int] = []
    seam_adj: dict[int, set[int]] = {}

    def _mid(x: int, y: int) -> int:
        return edge_mid[(x, y) if x < y else (y, x)]

    for a, b, c in tr.tolist():
        la, lb, lc = int(v_lbl[a]), int(v_lbl[b]), int(v_lbl[c])
        if la == lb == lc:
            out_tris.append((a, b, c))
            out_lbls.append(la)
            continue

        if la == lb or lb == lc or lc == la:
            # Rotate cyclically so `p0` is the lone vertex (`l0`) and `(p1, p2)` share `l1`
            if lb == lc:
                p0, p1, p2, l0, l1 = a, b, c, la, lb
            elif lc == la:
                p0, p1, p2, l0, l1 = b, c, a, lb, lc
            else:
                p0, p1, p2, l0, l1 = c, a, b, lc, la
            m01 = _mid(p0, p1)
            m20 = _mid(p2, p0)
            seam_adj.setdefault(m01, set()).add(m20)
            seam_adj.setdefault(m20, set()).add(m01)

            # Tip triangle `(p0, m01, m20)` belongs to `l0`
            out_tris.append((p0, m01, m20))
            out_lbls.append(l0)

            # Quad `(m01, p1, p2, m20)` belongs to `l1`; pick shorter diagonal for well-shaped triangles
            d1 = float(np.sum((pts_list[m01] - pts_list[p2]) ** 2))
            d2 = float(np.sum((pts_list[m20] - pts_list[p1]) ** 2))
            if d1 <= d2:
                out_tris.append((m01, p1, p2))
                out_lbls.append(l1)
                out_tris.append((m01, p2, m20))
                out_lbls.append(l1)
            else:
                out_tris.append((m01, p1, m20))
                out_lbls.append(l1)
                out_tris.append((m20, p1, p2))
                out_lbls.append(l1)
        else:
            # 3-way triple-junction triangle: 1 interior center vertex + 6 clean watertight triangles
            m01 = _mid(a, b)
            m12 = _mid(b, c)
            m20 = _mid(c, a)
            mc = len(pts_list)
            pts_list.append((pts_list[m01] + pts_list[m12] + pts_list[m20]) / 3.0)
            out_tris.extend((
                (a, m01, mc), (a, mc, m20),
                (b, m12, mc), (b, mc, m01),
                (c, m20, mc), (c, mc, m12),
            ))
            out_lbls.extend((la, la, lb, lb, lc, lc))

    new_pts = np.asarray(pts_list, dtype=np.float64)
    new_tris = np.asarray(out_tris, dtype=np.int32)
    new_fils = np.array([slots[i] for i in out_lbls], dtype=np.int32)

    # 5. Exact host-edge scalar `t`-fairing: glides every 2-valence contour vertex along its OWN original mesh
    #    edge `(u, v)` (`t in [0.08, 0.92]`) to produce silky vector-like curves with ZERO triangle inversions
    #    and 0.000 mm geometry drift — even inside 90° sharp creases!
    if edge_fair_iters > 0 and seam_adj:
        fair_nodes = [(m, tuple(nbs)) for m, nbs in seam_adj.items() if len(nbs) == 2 and m in mid_host]
        if fair_nodes:
            for _ in range(int(edge_fair_iters)):
                updates: list[tuple[int, float]] = []
                for m, (n1, n2) in fair_nodes:
                    u, v = mid_host[m]
                    pu, pv = new_pts[u], new_pts[v]
                    d = pv - pu
                    dd = float(np.dot(d, d))
                    if dd < 1e-12:
                        continue
                    mid_nb = 0.5 * (new_pts[n1] + new_pts[n2])
                    t_proj = float(np.dot(mid_nb - pu, d) / dd)
                    t_new = float(np.clip(0.55 * mid_t[m] + 0.45 * t_proj, 0.08, 0.92))
                    updates.append((m, t_new))
                for m, t_new in updates:
                    mid_t[m] = t_new
                    u, v = mid_host[m]
                    new_pts[m] = (1.0 - t_new) * new_pts[u] + t_new * new_pts[v]

    return new_pts, new_tris, new_fils


def refine_color_boundaries_watertight(
    points: np.ndarray,
    tris: np.ndarray,
    face_filaments: np.ndarray,
    *,
    src_points: np.ndarray | None = None,
    src_tris: np.ndarray | None = None,
    src_face_rgb: np.ndarray | None = None,
    palette: dict[int, str] | None = None,
    protected_mask: np.ndarray | None = None,
    subdivide_passes: int = 1,
    fair_iters: int = 6,
    crease_deg: float = 34.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eliminate sawtooth zig-zag color borders along filament seams while keeping the mesh 100% watertight!

    1. Conformal Red-Green subdivision ONLY on triangles touching a color boundary (`subdivide_passes` passes)
       — optionally re-evaluating sub-triangle labels from the high-res 3D UV texture when provided!
    2. Tangential boundary-polyline Laplacian fairing (`fair_iters` passes): slides vertices on smooth-skin
       color seams strictly along the local tangent plane toward their 2 seam neighbors (clamped to never
       flip triangles, never disturbing sharp geometric creases > `crease_deg` or the `Z=0` flat bed!).
    """
    pts = np.asarray(points, dtype=np.float64).copy()
    tr = np.asarray(tris, dtype=np.int32).copy()
    fils = np.asarray(face_filaments, dtype=np.int32).copy()
    prot = np.zeros(len(tr), dtype=bool) if protected_mask is None else np.asarray(protected_mask, dtype=bool).copy()
    if len(tr) < 12 or len(set(fils.tolist())) <= 1:
        return pts, tr, fils

    src_tree = None
    pal_slots: list[int] = []
    pal_feat = None
    if src_points is not None and src_tris is not None and src_face_rgb is not None and palette:
        src_c = src_points[src_tris].mean(axis=1)
        src_tree = cKDTree(src_c)
        pal_slots = sorted(int(k) for k in palette)
        pal_rgb = np.stack([hex_to_rgb(palette[s]) for s in pal_slots], axis=0)
        pal_feat = _shading_invariant_feat(rgb_to_lab(pal_rgb))

    # 1. Conformal boundary subdivision (doubles resolution right on paint seams without bloating body mesh!)
    for _ in range(max(0, int(subdivide_passes))):
        f1, f2, dots, _ = build_face_adjacency(pts, tr)
        if len(f1) == 0:
            break
        diff_e = (fils[f1] != fils[f2]) & (~prot[f1]) & (~prot[f2])
        if not np.any(diff_e):
            break
        border_faces = np.zeros(len(tr), dtype=bool)
        border_faces[f1[diff_e]] = True
        border_faces[f2[diff_e]] = True

        def _pick_edges(e_keys: np.ndarray) -> set[int]:
            # Mark all 3 edges of every triangle straddling a color boundary for clean isotropic refinement
            return set(e_keys[border_faces].reshape(-1).tolist())

        new_pts, new_tr, new_fils, parents = _conformal_subdivide_edges(pts, tr, fils, _pick_edges)
        new_prot = prot[parents]
        # Re-evaluate newly subdivided seam sub-triangles against the continuous 3D UV texture when available
        # (using inverse-distance weighted k=3 interpolation for smooth sub-triangle isoline transitions!)
        if src_tree is not None and pal_feat is not None and src_face_rgb is not None:
            refined_mask = border_faces[parents] & (~new_prot)
            if np.any(refined_mask):
                rc = new_pts[new_tr[refined_mask]].mean(axis=1)
                k_q = min(3, len(src_tris))
                dists, idxs = src_tree.query(rc, k=k_q)
                if k_q == 1:
                    sub_rgb = src_face_rgb[idxs].astype(np.float32)
                    min_d = dists
                else:
                    w_idw = 1.0 / np.maximum(dists, 1e-4)
                    w_idw /= w_idw.sum(axis=1, keepdims=True)
                    sub_rgb = np.sum(src_face_rgb[idxs].astype(np.float32) * w_idw[..., None], axis=1)
                    min_d = dists[:, 0]
                sub_feat = _shading_invariant_feat(rgb_to_lab(sub_rgb))
                d2 = np.sum((sub_feat[:, None, :] - pal_feat[None, :, :]) ** 2, axis=-1)
                best_idx = np.argmin(d2, axis=1)
                cand_slots = np.array([pal_slots[int(i)] for i in best_idx], dtype=np.int32)
                # Keep only refined triangles close to outer skin (avoid coloring internal walls)
                near_skin = min_d <= 0.90
                rf_indices = np.nonzero(refined_mask)[0]
                new_fils[rf_indices[near_skin]] = cand_slots[near_skin]
        pts, tr, fils, prot = new_pts, new_tr, new_fils, new_prot

    # Quick majority smoothing on newly refined seam triangles to kill any 1-tri jagged teeth before curve fairing
    f1, f2, dots, _ = build_face_adjacency(pts, tr)
    if len(f1) > 0:
        cos_c = math.cos(math.radians(24.0))
        valid_e = (~prot[f1]) & (~prot[f2]) & (dots >= cos_c)
        ef1, ef2 = f1[valid_e], f2[valid_e]
        max_slot = int(fils.max(initial=1))
        for _ in range(2):
            votes = np.zeros((len(tr), max_slot + 1), dtype=np.int32)
            np.add.at(votes, (ef1, fils[ef2]), 1)
            np.add.at(votes, (ef2, fils[ef1]), 1)
            best_s = np.argmax(votes, axis=1).astype(np.int32)
            best_cnt = votes[np.arange(len(tr)), best_s]
            # Flip a triangle only if >= 2 of its 3 smooth neighbors agree on another color (eliminates saw teeth!)
            flip = (~prot) & (best_s >= 1) & (best_s != fils) & (best_cnt >= 2)
            if not np.any(flip):
                break
            fils[flip] = best_s[flip]

    # 2. Tangential Boundary-Loop Laplacian Fairing: glides sawtooth color-seam edges into smooth splines
    #    strictly inside the 3D surface tangent plane, leaving Z=0 bed & sharp geometric creases 100% locked!
    if fair_iters <= 0:
        return pts, tr, fils

    n_verts = len(pts)
    n_faces = len(tr)
    z0_bed = float(pts[:, 2].min())

    # Build shared-edge adjacency + edge vertex pairs from the EXACT same sort order (zero index drift!)
    tv0, tv1, tv2 = pts[tr[:, 0]], pts[tr[:, 1]], pts[tr[:, 2]]
    fn_area = np.cross(tv1 - tv0, tv2 - tv0)
    fn = np.divide(fn_area, np.maximum(np.linalg.norm(fn_area, axis=1, keepdims=True), 1e-12))

    all_e = np.vstack((tr[:, [0, 1]], tr[:, [1, 2]], tr[:, [2, 0]]))
    ea = np.minimum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    eb = np.maximum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    f_idx_e = np.tile(np.arange(n_faces, dtype=np.int32), 3)
    keys = ea * max(1, n_verts) + eb
    order = np.argsort(keys)
    ks = keys[order]
    same = ks[:-1] == ks[1:]
    if not np.any(same):
        return pts, tr, fils
    o1 = order[:-1][same]
    o2 = order[1:][same]
    f1 = f_idx_e[o1]
    f2 = f_idx_e[o2]
    dots = np.einsum("ij,ij->i", fn[f1], fn[f2])
    e_va = ea[o1].astype(np.int32)
    e_vb = eb[o1].astype(np.int32)

    # Identify sharp geometric crease vertices (> crease_deg) so fairing never rounds off eyes, teeth, or flexi rims!
    cos_sharp = math.cos(math.radians(crease_deg))
    sharp_e = dots < cos_sharp

    locked_v = pts[:, 2] <= (z0_bed + 0.35)
    if np.any(sharp_e):
        locked_v[e_va[sharp_e]] = True
        locked_v[e_vb[sharp_e]] = True
    if np.any(prot):
        locked_v[tr[prot].reshape(-1)] = True

    # Collect undirected seam polyline edges where adjacent faces have different filaments
    seam_e = (fils[f1] != fils[f2]) & (~prot[f1]) & (~prot[f2])
    if not np.any(seam_e):
        return pts, tr, fils

    seam_adj: dict[int, set[int]] = {}
    for a, b in zip(e_va[seam_e].tolist(), e_vb[seam_e].tolist()):
        seam_adj.setdefault(a, set()).add(b)
        seam_adj.setdefault(b, set()).add(a)

    # Only fair clean 2-valence seam chain vertices (keep 3-color triple-junctions pinned!)
    fair_verts = [v for v, nbs in seam_adj.items() if len(nbs) == 2 and not locked_v[v]]
    if not fair_verts:
        return pts, tr, fils

    # Build vertex smooth normals for tangent-plane projection
    vn = np.zeros_like(pts)
    np.add.at(vn, tr[:, 0], fn_area)
    np.add.at(vn, tr[:, 1], fn_area)
    np.add.at(vn, tr[:, 2], fn_area)
    vn = np.divide(vn, np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12))

    # Map each fairable vertex to its incident faces so we can verify zero triangle inversions
    fair_set = set(fair_verts)
    v_faces: dict[int, list[int]] = {v: [] for v in fair_verts}
    for fi, (a, b, c) in enumerate(tr.tolist()):
        if a in fair_set:
            v_faces[a].append(fi)
        if b in fair_set:
            v_faces[b].append(fi)
        if c in fair_set:
            v_faces[c].append(fi)

    fair_pairs = [(v, tuple(seam_adj[v])) for v in fair_verts]
    lam = 0.45
    for _ in range(int(fair_iters)):
        new_pos_map: list[tuple[int, np.ndarray]] = []
        for v, (n1, n2) in fair_pairs:
            p = pts[v]
            mid = 0.5 * (pts[n1] + pts[n2])
            delta = (mid - p) * lam
            # Project strictly into the surface tangent plane so 3D silhouette & skin curvature stay exact!
            nv = vn[v]
            delta = delta - float(np.dot(delta, nv)) * nv
            # Clamp move to <= 0.35 of shortest seam edge to guarantee smooth well-shaped triangles
            max_step = 0.35 * min(
                float(np.linalg.norm(pts[n1] - p)),
                float(np.linalg.norm(pts[n2] - p)),
            )
            dlen = float(np.linalg.norm(delta))
            if dlen < 1e-5:
                continue
            if dlen > max_step:
                delta *= max_step / dlen
            cand = p + delta
            # Verify ZERO triangle inversions among incident faces before accepting move
            ok = True
            for fi in v_faces[v]:
                ia, ib, ic = int(tr[fi, 0]), int(tr[fi, 1]), int(tr[fi, 2])
                pa = cand if ia == v else pts[ia]
                pb = cand if ib == v else pts[ib]
                pc = cand if ic == v else pts[ic]
                n_new = np.cross(pb - pa, pc - pa)
                if float(np.dot(n_new, fn[fi])) <= 1e-5:
                    ok = False
                    break
            if ok:
                new_pos_map.append((v, cand))
        for v, cand in new_pos_map:
            pts[v] = cand

    return pts, tr, fils


def compute_clean_sweeping_belly_paint(
    points: np.ndarray,
    tris: np.ndarray,
    *,
    body_hex: str = "#527292",
    belly_hex: str = "#ece6d6",
    flexi_axis: str = "auto",
    protected_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[int, str]]:
    """Compute a clean, organic 2-color countershaded Belly on per-triangle `face_filaments`.

    - Smooth sweeping contour under the chin and lower flanks
    - Smoothly tapers ALL THE WAY down to `Z = 0` over the rear torso (`60%..78%`) — ZERO vertical cliff wall!
    - Keeps lateral pectoral fins and all internal flexi joints / hinges 100% Slot 1 (Primary Body).
    """
    n_faces = len(tris)
    palette = {1: normalize_hex(body_hex, "#527292"), 2: normalize_hex(belly_hex, "#ece6d6")}
    if n_faces == 0:
        return np.ones(0, dtype=np.int32), palette

    pts = np.asarray(points, dtype=np.float64)
    span = pts.max(axis=0) - pts.min(axis=0)
    rot_y = (flexi_axis == "y") or (flexi_axis == "auto" and float(span[1]) > float(span[0]))
    if rot_y:
        # Rotate -90 deg about Z so spine is along X
        work = np.stack([pts[:, 1], -pts[:, 0], pts[:, 2]], axis=-1)
    else:
        work = pts.copy()

    # Detect head vs tail orientation along X (head half has larger mid-cross-section volume than tail half)
    x0, x1 = float(work[:, 0].min()), float(work[:, 0].max())
    length = max(1e-6, x1 - x0)
    front_v = work[(work[:, 0] >= x0 + 0.08 * length) & (work[:, 0] <= x0 + 0.35 * length)]
    back_v = work[(work[:, 0] >= x0 + 0.65 * length) & (work[:, 0] <= x0 + 0.92 * length)]
    f_span = (float(np.ptp(front_v[:, 1])) * float(np.ptp(front_v[:, 2]))) if len(front_v) > 8 else 0.0
    b_span = (float(np.ptp(back_v[:, 1])) * float(np.ptp(back_v[:, 2]))) if len(back_v) > 8 else 0.0
    if b_span > f_span * 1.12:
        work[:, 0] = -work[:, 0]
        work[:, 1] = -work[:, 1]
        x0, x1 = float(work[:, 0].min()), float(work[:, 0].max())

    y0, y1 = float(work[:, 1].min()), float(work[:, 1].max())
    z0_all, z1_all = float(work[:, 2].min()), float(work[:, 2].max())
    width_all = max(1e-6, y1 - y0)
    height_all = max(1e-6, z1_all - z0_all)
    yc = 0.5 * (y0 + y1)

    # Sample local torso height & core width along X spine
    nx = 48
    x_e = np.linspace(x0, x1, nx + 1)
    x_m = 0.5 * (x_e[:-1] + x_e[1:])
    t_m = (x_m - x0) / length
    z_bot_bin = np.full(nx, z0_all, dtype=np.float64)
    z_top_bin = np.full(nx, z1_all, dtype=np.float64)
    torso_hw_bin = np.full(nx, width_all * 0.35, dtype=np.float64)
    for i in range(nx):
        sl = work[(work[:, 0] >= x_e[i]) & (work[:, 0] <= x_e[i + 1])]
        if len(sl) < 4:
            continue
        sl_core = sl[np.abs(sl[:, 1] - yc) <= width_all * 0.28]
        use = sl_core if len(sl_core) >= 4 else sl
        z_bot_bin[i] = float(use[:, 2].min())
        z_top_bin[i] = float(use[:, 2].max())
        # Measure upper torso half-width (above pectoral fins: upper 45..80% of local height)
        h_loc = max(1e-3, z_top_bin[i] - z_bot_bin[i])
        upper = sl[sl[:, 2] >= z_bot_bin[i] + 0.45 * h_loc]
        if len(upper) >= 6:
            torso_hw_bin[i] = float(np.percentile(np.abs(upper[:, 1] - yc), 88)) * 0.90
        else:
            torso_hw_bin[i] = float(np.percentile(np.abs(sl[:, 1] - yc), 80)) * 0.90

    # Smooth profile curves so boundary never jitters
    kern = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
    for _ in range(2):
        z_bot_bin = np.convolve(np.pad(z_bot_bin, 2, mode="edge"), kern, mode="valid")
        z_top_bin = np.convolve(np.pad(z_top_bin, 2, mode="edge"), kern, mode="valid")
        torso_hw_bin = np.convolve(np.pad(torso_hw_bin, 2, mode="edge"), kern, mode="valid")

    # Organic countershading belly contour:
    # - Gently sweeps up to ~32% under jaw/chin (0..22%), eases to ~25% along chest/midbody (22..56%),
    # - Smooth C2 cubic ease-out ALL THE WAY to 0.0 over 56%..78% so it merges cleanly into Z=0 with ZERO vertical cliff!
    elongated = (length / height_all) >= 1.65
    t_taper_start = 0.52 if elongated else 0.72
    t_taper_end = 0.78 if elongated else 0.96
    frac_bin = np.zeros(nx, dtype=np.float64)
    for i, t in enumerate(t_m):
        if t <= 0.22:
            # Smooth chin rise
            u = t / 0.22
            frac_bin[i] = 0.20 + 0.13 * (u * u * (3.0 - 2.0 * u))
        elif t <= t_taper_start:
            u = (t - 0.22) / max(1e-6, t_taper_start - 0.22)
            frac_bin[i] = 0.33 - 0.08 * (u * u * (3.0 - 2.0 * u))
        elif t <= t_taper_end:
            u = (t - t_taper_start) / max(1e-6, t_taper_end - t_taper_start)
            # Smooth ease-out to 0.0 — zero vertical cliff!
            frac_bin[i] = 0.25 * (1.0 - (u * u * (3.0 - 2.0 * u)))
        else:
            frac_bin[i] = 0.0
    z_cut_bin = z_bot_bin + (z_top_bin - z_bot_bin) * frac_bin
    z_cut_bin = np.where(frac_bin <= 0.005, z_bot_bin - 1.0, z_cut_bin)

    tri_c = work[tris].mean(axis=1)  # (F, 3)
    cx, cy, cz = tri_c[:, 0], tri_c[:, 1], tri_c[:, 2]
    z_cut = np.interp(cx, x_m, z_cut_bin)
    hw_cut = np.interp(cx, x_m, torso_hw_bin)
    t_tri = (cx - x0) / length

    # Keep internal flexi cut caps (flat planar walls in the mid/rear spine `0.18 < t < 0.90`)
    # and hinge_keepout pure Slot 1 Body — NEVER mask the front chin/snout (`t <= 0.18`)!
    v0, v1, v2 = work[tris[:, 0]], work[tris[:, 1]], work[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn = np.divide(fn, np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12))
    is_cap = (np.abs(fn[:, 0]) > 0.90) & (t_tri > 0.18) & (t_tri < 0.90)

    prot = np.zeros(n_faces, dtype=bool) if protected_mask is None else np.asarray(protected_mask, dtype=bool)
    prot = prot | is_cap

    is_belly = (cz <= z_cut) & (np.abs(cy - yc) <= hw_cut) & (t_tri <= t_taper_end) & (~prot)
    filaments = np.where(is_belly, 2, 1).astype(np.int32)

    # 2 passes of smooth-edge majority cleanup so the border line is razor-smooth
    f1, f2, dots, _ = build_face_adjacency(points, tris)
    if len(f1) > 0:
        valid_e = (~prot[f1]) & (~prot[f2]) & (dots >= 0.85)
        ef1, ef2 = f1[valid_e], f2[valid_e]
        for _ in range(2):
            v1_c = np.zeros(n_faces, dtype=np.int32)
            v2_c = np.zeros(n_faces, dtype=np.int32)
            np.add.at(v1_c, ef1, (filaments[ef2] == 1).astype(np.int32))
            np.add.at(v1_c, ef2, (filaments[ef1] == 1).astype(np.int32))
            np.add.at(v2_c, ef1, (filaments[ef2] == 2).astype(np.int32))
            np.add.at(v2_c, ef2, (filaments[ef1] == 2).astype(np.int32))
            flip_to_2 = (~prot) & (filaments == 1) & (v2_c >= 2) & (v2_c > v1_c)
            flip_to_1 = (~prot) & (filaments == 2) & (v1_c >= 2) & (v1_c > v2_c)
            filaments[flip_to_2] = 2
            filaments[flip_to_1] = 1

    filaments[prot] = 1
    return filaments, palette


def find_nearest_triangle(points: np.ndarray, tris: np.ndarray, hit_point: Iterable[float]) -> int:
    """Locate the triangle closest to a 3D viewport raycast hit point `[x, y, z]` (mm)."""
    if len(tris) == 0:
        return -1
    hp = np.asarray(list(hit_point), dtype=np.float64).reshape(1, 3)
    centroids = points[tris].mean(axis=1)
    d2 = np.sum((centroids - hp) ** 2, axis=1)
    return int(np.argmin(d2))


def smart_fill_triangles(
    points: np.ndarray,
    tris: np.ndarray,
    face_filaments: np.ndarray,
    hit_point: Iterable[float],
    target_filament: int,
    *,
    crease_deg: float = 26.0,
    max_tris: int = 0,
) -> tuple[np.ndarray, int]:
    """1-click 3D Valley & Crease-Guided Smart-Fill starting from `hit_point`.

    Stops cleanly at:
      1. Steep dihedral creases (`>= crease_deg`),
      2. Concave sculpted 3D grooves/valleys (`(n1 - n2) · (c2 - c1) > 0.048` and `angle >= 0.30 * crease_deg`),
      3. Existing painted filament boundaries (when already multi-color), so clicking an eyeball, tooth,
         fur puff, belt, or finger fills ONLY that exact sculpted feature without leaking across soft bevels.
    """
    out = np.asarray(face_filaments, dtype=np.int32).copy()
    n_faces = len(tris)
    if n_faces == 0:
        return out, 0
    seed = find_nearest_triangle(points, tris, hit_point)
    if seed < 0:
        return out, 0

    src_slot = int(out[seed])
    f1, f2, dots, fn = build_face_adjacency(points, tris)
    if len(f1) == 0:
        slot = max(1, min(8, int(target_filament)))
        out[seed] = slot
        return out, 1

    eff_crease = max(4.0, min(85.0, float(crease_deg)))
    ang_deg = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
    tri_c = points[tris].mean(axis=1)
    e_vec = tri_c[f2] - tri_c[f1]
    e_dir = e_vec / np.maximum(np.linalg.norm(e_vec, axis=1, keepdims=True), 1e-9)
    concavity = np.einsum("ij,ij->i", fn[f1] - fn[f2], e_dir)
    valley_deg = max(4.5, eff_crease * 0.30)
    is_valley = (concavity > 0.048) & (ang_deg >= valley_deg)
    same_color = (out[f1] == src_slot) & (out[f2] == src_slot)
    smooth = (ang_deg <= eff_crease) & (~is_valley) & same_color

    adj: list[list[int]] = [[] for _ in range(n_faces)]
    for a, b in zip(f1[smooth].tolist(), f2[smooth].tolist()):
        adj[a].append(b)
        adj[b].append(a)

    visited = np.zeros(n_faces, dtype=bool)
    visited[seed] = True
    q = deque([seed])
    filled = []
    limit = int(max_tris) if max_tris > 0 else n_faces
    while q and len(filled) < limit:
        cur = q.popleft()
        filled.append(cur)
        for nb in adj[cur]:
            if not visited[nb]:
                visited[nb] = True
                q.append(nb)

    slot = max(1, min(8, int(target_filament)))
    out[filled] = slot
    return out, len(filled)


def brush_paint_triangles(
    points: np.ndarray,
    tris: np.ndarray,
    face_filaments: np.ndarray,
    hit_point: Iterable[float],
    target_filament: int,
    *,
    hit_points: list[list[float]] | None = None,
    radius_mm: float = 4.0,
    crease_deg: float = 55.0,
    same_color_only: bool = False,
    adaptive_subdivide: bool = False,
    return_geometry: bool = False,
):
    """Geodesic/sphere-bounded 3D surface brush supporting single dabs, 60 fps drag strokes,
    optional `same_color_only` edge lock, and optional `TriangleSelector`-style conformal sub-triangle
    subdivision along the brush boundary so freehand strokes on coarse regions stay crisp and smooth.
    """
    pts = np.asarray(points, dtype=np.float64)
    tr = np.asarray(tris, dtype=np.int32)
    out = np.asarray(face_filaments, dtype=np.int32).copy()
    n_faces = len(tr)
    if n_faces == 0:
        return (pts, tr, out, 0) if return_geometry else (out, 0)

    pts_list = [list(p) for p in (hit_points or []) if len(p) == 3]
    if not pts_list:
        hp0 = list(hit_point)
        if len(hp0) != 3:
            return (pts, tr, out, 0) if return_geometry else (out, 0)
        pts_list = [hp0]

    stroke_pts = np.asarray(pts_list, dtype=np.float64).reshape(-1, 3)
    tree = cKDTree(stroke_pts)
    r = max(0.5, float(radius_mm))

    # Adaptive local conformal Red-Green subdivision strictly on coarse triangles straddling the brush rim!
    if adaptive_subdivide and r <= 12.0 and len(tr) < 260_000:
        max_tri_area = max(0.32, min(0.85, (r * 0.30) ** 2))
        for _ in range(2 if r <= 3.5 else 1):
            centroids_s = pts[tr].mean(axis=1)
            d_s, _ = tree.query(centroids_s, k=1)
            v0s, v1s, v2s = pts[tr[:, 0]], pts[tr[:, 1]], pts[tr[:, 2]]
            areas_s = 0.5 * np.linalg.norm(np.cross(v1s - v0s, v2s - v0s), axis=1)
            edge_span = np.maximum(
                np.linalg.norm(v1s - v0s, axis=1),
                np.maximum(np.linalg.norm(v2s - v1s, axis=1), np.linalg.norm(v0s - v2s, axis=1)),
            )
            rim_mask = (np.abs(d_s - r) <= 0.75 * edge_span) & (areas_s > max_tri_area)
            if not np.any(rim_mask):
                break

            def _pick_rim(e_keys: np.ndarray, m=rim_mask) -> set[int]:
                return set(e_keys[m].reshape(-1).tolist())

            pts, tr, out, _ = _conformal_subdivide_edges(pts, tr, out, _pick_rim)
            if len(tr) >= 260_000:
                break

    n_faces = len(tr)
    centroids = pts[tr].mean(axis=1)
    dists, _ = tree.query(centroids, k=1)
    in_tube = dists <= r

    c_tree = cKDTree(centroids)
    _, seeds = c_tree.query(stroke_pts, k=1)
    seed_arr = np.unique(np.asarray(seeds, dtype=np.int32))
    in_tube[seed_arr] = True
    seed_slots = set(int(out[s]) for s in seed_arr.tolist() if 0 <= s < n_faces)

    f1, f2, dots, _ = build_face_adjacency(pts, tr)
    cos_thresh = math.cos(math.radians(max(10.0, min(179.0, float(crease_deg)))))
    ok_edge = (dots >= cos_thresh) & in_tube[f1] & in_tube[f2]
    if same_color_only and seed_slots:
        ok_edge = ok_edge & np.isin(out[f1], list(seed_slots)) & np.isin(out[f2], list(seed_slots))
    adj: list[list[int]] = [[] for _ in range(n_faces)]
    for a, b in zip(f1[ok_edge].tolist(), f2[ok_edge].tolist()):
        adj[a].append(b)
        adj[b].append(a)

    visited = np.zeros(n_faces, dtype=bool)
    q: deque[int] = deque()
    for s in seed_arr.tolist():
        if 0 <= s < n_faces and not visited[s]:
            if same_color_only and seed_slots and int(out[s]) not in seed_slots:
                continue
            visited[s] = True
            q.append(s)
    filled = []
    while q:
        cur = q.popleft()
        filled.append(cur)
        for nb in adj[cur]:
            if not visited[nb]:
                visited[nb] = True
                q.append(nb)

    slot = max(1, min(8, int(target_filament)))
    changed = int(np.sum(out[filled] != slot)) if filled else 0
    out[filled] = slot
    n_res = max(changed, len(filled))
    return (pts, tr, out, n_res) if return_geometry else (out, n_res)


def height_range_paint_triangles(
    points: np.ndarray,
    tris: np.ndarray,
    face_filaments: np.ndarray,
    hit_point: Iterable[float],
    target_filament: int,
    *,
    hit_points: list[list[float]] | None = None,
    band_mm: float = 5.0,
    same_color_only: bool = False,
    adaptive_subdivide: bool = False,
    return_geometry: bool = False,
):
    """Bambu-Studio-style horizontal Z-band (`Height Range`) tool.

    Paints all triangles across `[z_lo, z_hi]` around the clicked/dragged Z height(s), optionally
    restricted to the clicked filament slot (`same_color_only`) and conformally subdividing coarse
    triangles straddling `z_lo` or `z_hi` so horizontal belts, stripes, and bases stay razor-straight!
    """
    pts = np.asarray(points, dtype=np.float64)
    tr = np.asarray(tris, dtype=np.int32)
    out = np.asarray(face_filaments, dtype=np.int32).copy()
    if len(tr) == 0:
        return (pts, tr, out, 0) if return_geometry else (out, 0)

    pts_list = [list(p) for p in (hit_points or []) if len(p) == 3]
    if not pts_list:
        hp0 = list(hit_point)
        if len(hp0) != 3:
            return (pts, tr, out, 0) if return_geometry else (out, 0)
        pts_list = [hp0]

    zs = [float(p[2]) for p in pts_list]
    half_b = 0.5 * max(0.4, float(band_mm))
    z_lo = min(zs) - half_b
    z_hi = max(zs) + half_b

    seed = find_nearest_triangle(pts, tr, pts_list[0])
    src_slot = int(out[seed]) if 0 <= seed < len(tr) else -1

    if adaptive_subdivide and len(tr) < 260_000:
        for _ in range(2):
            tz = pts[tr, 2]  # (F, 3)
            tz_min, tz_max = tz.min(axis=1), tz.max(axis=1)
            straddles_plane = ((tz_min < z_lo) & (tz_max > z_lo)) | ((tz_min < z_hi) & (tz_max > z_hi))
            if same_color_only and src_slot >= 1:
                straddles_plane = straddles_plane & (out == src_slot)
            v0s, v1s, v2s = pts[tr[:, 0]], pts[tr[:, 1]], pts[tr[:, 2]]
            areas_s = 0.5 * np.linalg.norm(np.cross(v1s - v0s, v2s - v0s), axis=1)
            split_m = straddles_plane & (areas_s > 0.35)
            if not np.any(split_m):
                break

            def _pick_z(e_keys: np.ndarray, m=split_m) -> set[int]:
                return set(e_keys[m].reshape(-1).tolist())

            pts, tr, out, _ = _conformal_subdivide_edges(pts, tr, out, _pick_z)
            if len(tr) >= 260_000:
                break

    cz = pts[tr, 2].mean(axis=1)
    in_band = (cz >= z_lo) & (cz <= z_hi)
    if same_color_only and src_slot >= 1:
        in_band = in_band & (out == src_slot)

    slot = max(1, min(8, int(target_filament)))
    changed = int(np.sum(in_band & (out != slot)))
    out[in_band] = slot
    n_res = max(changed, int(in_band.sum())) if changed > 0 else 0
    return (pts, tr, out, n_res) if return_geometry else (out, n_res)


def gap_fill_triangles(
    points: np.ndarray,
    tris: np.ndarray,
    face_filaments: np.ndarray,
    *,
    max_area_mm2: float = 4.5,
    max_tris: int = 18,
) -> tuple[np.ndarray, int]:
    """Bambu-Studio-style 1-click Gap/Speckle Fill: absorbs tiny isolated slivers & single-triangle specks
    into their dominant surrounding filament slot, eliminating wasteful MMU/AMS purge toolchanges.
    """
    out = np.asarray(face_filaments, dtype=np.int32).copy()
    n_faces = len(tris)
    if n_faces < 4:
        return out, 0

    f1, f2, _, _ = build_face_adjacency(points, tris)
    if len(f1) == 0:
        return out, 0

    v0, v1, v2 = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    tot_area = float(areas.sum())
    # Scale cap safely so tiny synthetic unit-test meshes don't absorb intentional regions while 180 mm sculpts clean <= 4.5 mm^2 specks
    eff_area_cap = min(float(max_area_mm2), max(0.05, tot_area * 0.00045))
    eff_tri_cap = max(2, int(max_tris))

    adj: list[list[int]] = [[] for _ in range(n_faces)]
    for a, b in zip(f1.tolist(), f2.tolist()):
        adj[a].append(b)
        adj[b].append(a)

    visited = np.zeros(n_faces, dtype=bool)
    absorbed = 0
    for start in range(n_faces):
        if visited[start]:
            continue
        ls = int(out[start])
        comp = [start]
        visited[start] = True
        q = deque([start])
        border_counts: dict[int, int] = {}
        while q:
            cur = q.popleft()
            for nb in adj[cur]:
                if int(out[nb]) == ls:
                    if not visited[nb]:
                        visited[nb] = True
                        comp.append(nb)
                        q.append(nb)
                else:
                    nl = int(out[nb])
                    border_counts[nl] = border_counts.get(nl, 0) + 1
        if not border_counts:
            continue
        comp_area = float(areas[comp].sum())
        if len(comp) <= eff_tri_cap and comp_area <= eff_area_cap:
            best_nb = max(border_counts.items(), key=lambda kv: kv[1])[0]
            out[comp] = best_nb
            absorbed += len(comp)

    return out, absorbed


def pick_triangle_filament(
    points: np.ndarray,
    tris: np.ndarray,
    face_filaments: np.ndarray,
    hit_point: Iterable[float],
) -> int:
    """Eyedropper lookup returning the 1-based filament slot (`1..8`) of the triangle nearest `hit_point`."""
    idx = find_nearest_triangle(points, tris, hit_point)
    if idx < 0 or idx >= len(face_filaments):
        return 1
    return max(1, min(8, int(face_filaments[idx])))


def bucket_fill_triangles(
    points: np.ndarray,
    tris: np.ndarray,
    face_filaments: np.ndarray,
    hit_point: Iterable[float],
    target_filament: int,
) -> tuple[np.ndarray, int]:
    """Flood-fill the connected region currently sharing the clicked triangle's filament slot."""
    out = np.asarray(face_filaments, dtype=np.int32).copy()
    n_faces = len(tris)
    if n_faces == 0:
        return out, 0
    seed = find_nearest_triangle(points, tris, hit_point)
    if seed < 0:
        return out, 0
    src_slot = int(out[seed])
    slot = max(1, min(8, int(target_filament)))
    if src_slot == slot:
        return out, 0

    f1, f2, _, _ = build_face_adjacency(points, tris)
    same = (out[f1] == src_slot) & (out[f2] == src_slot)
    adj: list[list[int]] = [[] for _ in range(n_faces)]
    for a, b in zip(f1[same].tolist(), f2[same].tolist()):
        adj[a].append(b)
        adj[b].append(a)

    visited = np.zeros(n_faces, dtype=bool)
    visited[seed] = True
    q = deque([seed])
    filled = []
    while q:
        cur = q.popleft()
        filled.append(cur)
        for nb in adj[cur]:
            if not visited[nb]:
                visited[nb] = True
                q.append(nb)

    out[filled] = slot
    return out, len(filled)


# ---------------------------------------------------------------------------
# 4-View Albedo-Normalized, Valley-Snapped 3D Auto-Painter (MMU3 / AMS)
# ---------------------------------------------------------------------------


def _rasterize_faces_and_depth(
    u: np.ndarray,
    v: np.ndarray,
    depth: np.ndarray,
    tris: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized Z-buffer returning `(face_id [H, W] int32, zbuf [H, W] float32)`."""
    fbuf = np.full((height, width), -1, dtype=np.int32)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    sx, sy, sz = u[tris].astype(np.float32), v[tris].astype(np.float32), depth[tris].astype(np.float32)
    ax, ay = sx[:, 0], sy[:, 0]
    bx, by = sx[:, 1], sy[:, 1]
    cx, cy = sx[:, 2], sy[:, 2]
    den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    xmin = np.clip(np.floor(sx.min(axis=1)).astype(np.int32), 0, width - 1)
    xmax = np.clip(np.ceil(sx.max(axis=1)).astype(np.int32), 0, width - 1)
    ymin = np.clip(np.floor(sy.min(axis=1)).astype(np.int32), 0, height - 1)
    ymax = np.clip(np.ceil(sy.max(axis=1)).astype(np.int32), 0, height - 1)
    valid = (np.abs(den) > 1e-6) & (xmax >= xmin) & (ymax >= ymin)

    W_box = 10
    small = valid & ((xmax - xmin) < W_box) & ((ymax - ymin) < W_box)
    s_idx = np.nonzero(small)[0]
    if len(s_idx) > 0:
        off = np.array([(dx, dy) for dy in range(W_box) for dx in range(W_box)], dtype=np.int32)
        for c0 in range(0, len(s_idx), 25000):
            k = s_idx[c0:c0 + 25000]
            px = xmin[k][:, None] + off[None, :, 0]
            py = ymin[k][:, None] + off[None, :, 1]
            pcx, pcy = px.astype(np.float32) + 0.5, py.astype(np.float32) + 0.5
            d_k = den[k][:, None]
            w0 = ((by[k][:, None] - cy[k][:, None]) * (pcx - cx[k][:, None]) + (cx[k][:, None] - bx[k][:, None]) * (pcy - cy[k][:, None])) / d_k
            w1 = ((cy[k][:, None] - ay[k][:, None]) * (pcx - cx[k][:, None]) + (ax[k][:, None] - cx[k][:, None]) * (pcy - cy[k][:, None])) / d_k
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4) & (px < width) & (py < height)
            ti, ci = np.nonzero(inside)
            if len(ti) == 0:
                continue
            fx, fy, tri = px[ti, ci], py[ti, ci], k[ti]
            fz = w0[ti, ci] * sz[tri, 0] + w1[ti, ci] * sz[tri, 1] + w2[ti, ci] * sz[tri, 2]
            flat = fy.astype(np.int64) * width + fx.astype(np.int64)
            order = np.lexsort((fz, flat))
            first = np.ones(len(order), dtype=bool)
            first[1:] = flat[order][1:] != flat[order][:-1]
            o = order[first]
            fx, fy, fz, tri = fx[o], fy[o], fz[o], tri[o]
            near = fz < zbuf[fy, fx]
            if np.any(near):
                fx, fy, fz, tri = fx[near], fy[near], fz[near], tri[near]
                zbuf[fy, fx] = fz
                fbuf[fy, fx] = tri

    for ti in np.nonzero(valid & ~small)[0]:
        x0, x1, y0, y1 = int(xmin[ti]), int(xmax[ti]), int(ymin[ti]), int(ymax[ti])
        gx, gy = np.meshgrid(
            np.arange(x0, x1 + 1, dtype=np.float32) + 0.5,
            np.arange(y0, y1 + 1, dtype=np.float32) + 0.5,
        )
        d_t = float(den[ti])
        w0 = ((by[ti] - cy[ti]) * (gx - cx[ti]) + (cx[ti] - bx[ti]) * (gy - cy[ti])) / d_t
        w1 = ((cy[ti] - ay[ti]) * (gx - cx[ti]) + (ax[ti] - cx[ti]) * (gy - cy[ti])) / d_t
        w2 = 1.0 - w0 - w1
        ins = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(ins):
            continue
        ly, lx = np.nonzero(ins)
        fz = w0[ly, lx] * sz[ti, 0] + w1[ly, lx] * sz[ti, 1] + w2[ly, lx] * sz[ti, 2]
        py, px = y0 + ly, x0 + lx
        near = fz < zbuf[py, px]
        if np.any(near):
            py, px, fz = py[near], px[near], fz[near]
            zbuf[py, px] = fz
            fbuf[py, px] = ti
    return fbuf, zbuf


def _rasterize_ortho_faces(
    u: np.ndarray,
    v: np.ndarray,
    depth: np.ndarray,
    tris: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Compatibility wrapper returning `face_id [height, width] int32` (-1 = background)."""
    fbuf, _ = _rasterize_faces_and_depth(u, v, depth, tris, width, height)
    return fbuf


def _extract_autopaint_view_fg(img_path) -> tuple[np.ndarray, np.ndarray]:
    """Extract shadow-free foreground mask + rim-inpainted RGB from a concept view in ~1s pure NumPy.

    Models each row's studio backdrop gradient from outer left/right margins plus upper-wall white reference,
    and strips cast floor shadows (`Y_norm > 0.80`) + enclosed leg-gap floor cutouts without eating fur coat hems.
    """
    from PIL import Image
    from scipy import ndimage
    from ..ml.painter import _fill_enclosed_alpha_holes

    with Image.open(img_path) as im_raw:
        rgba = np.asarray(im_raw.convert("RGBA"), dtype=np.float32)
    rgb = rgba[..., :3]
    alpha = rgba[..., 3]
    H, W, _ = rgb.shape
    used_studio_seg = False

    if float((alpha < 200).mean()) > 0.08:
        fg = _fill_enclosed_alpha_holes(alpha) > 128.0
    else:
        border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
        bg_flat = np.median(border, axis=0)
        border_std = float(np.std(border, axis=0).max())
        if border_std < 2.2:
            dist = np.linalg.norm(rgb - bg_flat, axis=-1)
            fg = _fill_enclosed_alpha_holes((dist > 8.0).astype(np.float32) * 255.0) > 128.0
        else:
            used_studio_seg = True
            m = max(3, min(14, W // 32))
            left_m = np.median(rgb[:, :m, :], axis=1)
            right_m = np.median(rgb[:, -m:, :], axis=1)
            t_x = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :, None]
            bg_2d = left_m[:, None, :] * (1.0 - t_x) + right_m[:, None, :] * t_x

            top_bg = np.median(
                np.concatenate([rgb[:max(4, H // 8), :m, :], rgb[:max(4, H // 8), -m:, :]], axis=1),
                axis=(0, 1),
            )
            dist = np.minimum(
                np.linalg.norm(rgb - bg_2d, axis=-1),
                np.linalg.norm(rgb - top_bg[None, None, :], axis=-1),
            )
            bg_chroma = (bg_2d[..., 0] + bg_2d[..., 1]) * 0.5 - bg_2d[..., 2]
            px_chroma = (rgb[..., 0] + rgb[..., 1]) * 0.5 - rgb[..., 2]
            warm_shift = np.abs(px_chroma - bg_chroma)

            sat = rgb.max(axis=-1) - rgb.min(axis=-1)
            lum = rgb.mean(axis=-1)
            bg_lum = np.maximum(bg_2d.mean(axis=-1), float(top_bg.mean()) - 6.0)
            Y_norm = (np.arange(H, dtype=np.float32) / max(1.0, H - 1))[:, None]

            gy, gx = np.gradient(ndimage.gaussian_filter(lum, sigma=0.8))
            grad = np.hypot(gx, gy)

            cool_or_neutral = ((rgb[..., 2] >= rgb[..., 0] - 6.0) & (sat < 62.0)) | (sat < 22.0)
            is_floor_shadow = (
                ((Y_norm > 0.80) & cool_or_neutral & (lum > 52.0) & (lum <= bg_lum + 10.0) & (grad < 30.0))
                | ((Y_norm > 0.89) & (sat < 30.0) & (lum > 115.0) & (grad < 26.0))
            )
            is_wall_halo = (sat < 14.0) & (warm_shift < 7.5) & (np.abs(lum - bg_lum) < 28.0) & (dist < 38.0) & (grad < 16.0)
            is_bg_cand = (dist < 14.0) | is_wall_halo | is_floor_shadow

            lbl, n_lbl = ndimage.label(is_bg_cand)
            b_lbls = set(np.unique(np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]])).tolist()) - {0}
            min_gap_area = max(100, int(0.002 * H * W))
            for li in range(1, n_lbl + 1):
                if li in b_lbls:
                    continue
                ys_l, xs_l = np.nonzero(lbl == li)
                if len(ys_l) >= min_gap_area and int(ys_l.max()) >= int(0.86 * H):
                    m_rgb = rgb[ys_l, xs_l].mean(axis=0)
                    if (float(m_rgb[2]) >= float(m_rgb[0]) - 3.0) and float(m_rgb.mean()) < 247.0:
                        b_lbls.add(li)
            ext_bg = np.isin(lbl, list(b_lbls))
            raw_fg = ~ext_bg
            healed_fg = _fill_enclosed_alpha_holes(raw_fg.astype(np.float32) * 255.0) > 128.0
            leg_zone = (Y_norm >= 0.78) & (~raw_fg)
            fg = healed_fg & (~leg_zone)

    if used_studio_seg:
        fg_o = ndimage.binary_opening(fg, iterations=1)
        if int(fg_o.sum()) > 100:
            fg = fg_o
    fl, nf = ndimage.label(fg)
    if nf > 1:
        sizes = ndimage.sum(fg, fl, range(1, nf + 1))
        fg = fl == (int(np.argmax(sizes)) + 1)

    fg_core = ndimage.binary_erosion(fg, iterations=3)
    if int(fg_core.sum()) < 48:
        fg_core = fg
    if not np.any(fg_core):
        fg_core = np.ones((H, W), dtype=bool)
        fg = fg_core
    _, idx = ndimage.distance_transform_edt(~fg_core, return_indices=True)
    return fg, rgb[idx[0], idx[1]].astype(np.float32)


def _discover_multiview_filament_palette(
    views_data: dict[str, tuple[np.ndarray, np.ndarray]],
    max_colors: int = 5,
) -> tuple[np.ndarray, list[str]]:
    """Discover up to `max_colors` perceptually distinct (`DeltaE >= 24`) PLA filament colors."""
    from scipy import ndimage

    pools = []
    for k, (fg, rgb) in views_data.items():
        core = ndimage.binary_erosion(fg, iterations=3)
        if int(core.sum()) < 80:
            core = fg
        px = rgb[core]
        if len(px) > 0:
            pools.extend([px, px] if k == "front" else [px])
    if not pools:
        return np.array([[130.0, 145.0, 165.0]], dtype=np.float32), ["primary"]

    all_px = np.concatenate(pools, axis=0)
    if len(all_px) > 120000:
        rng = np.random.default_rng(42)
        all_px = all_px[rng.choice(len(all_px), size=120000, replace=False)]

    lab = rgb_to_lab(all_px)
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    C = np.hypot(a, b)
    n_tot = max(1, len(all_px))

    has_white, white_rgb = False, None
    white_m = (L > 74.0) & (C < 24.0)
    if float(white_m.sum()) / float(n_tot) >= 0.0010:
        w_px, w_L, w_C = all_px[white_m], L[white_m], C[white_m]
        score_w = w_L - 1.1 * w_C
        lo, hi = np.percentile(score_w, [70, 96])
        sel = (score_w >= lo) & (score_w <= hi)
        white_rgb = np.median(w_px[sel] if np.any(sel) else w_px, axis=0).astype(np.float32)
        has_white = True

    has_black, black_rgb = False, None
    dark_m = (L < 30.0) & (C < 18.0)
    if float(dark_m.sum()) / float(n_tot) >= 0.0012:
        d_px, d_L = all_px[dark_m], L[dark_m]
        lo, hi = np.percentile(d_L, [10, 45])
        sel = (d_L >= lo) & (d_L <= hi)
        black_rgb = np.clip(np.median(d_px[sel] if np.any(sel) else d_px, axis=0), 18.0, 34.0).astype(np.float32)
        has_black = True

    chrom_cands: list[tuple[float, np.ndarray, str]] = []
    chrom_m = (C >= 28.0) & (L >= 20.0)
    if int(chrom_m.sum()) < max(40, int(0.002 * n_tot)):
        # Muted pastel characters (e.g. slate-blue + cream shark/penguin) -> lower chroma floor to 14
        chrom_m = (C >= 14.0) & (L >= 20.0)
    if int(chrom_m.sum()) >= max(40, int(0.002 * n_tot)):
        c_px, c_L, c_a, c_b, c_C = all_px[chrom_m], L[chrom_m], a[chrom_m], b[chrom_m], C[chrom_m]
        hue_deg = (np.degrees(np.arctan2(c_b, c_a)) + 360.0) % 360.0
        bins = np.floor(hue_deg / 10.0).astype(np.int32) % 36
        hist = np.bincount(bins, weights=(c_C ** 0.75).astype(np.float64), minlength=36).astype(np.float64)
        sm = 0.2 * np.roll(hist, 1) + 0.6 * hist + 0.2 * np.roll(hist, -1)

        picked_degs: list[float] = []
        for bi in np.argsort(sm)[::-1]:
            peak_deg = float(bi * 10.0 + 5.0)
            # Avoid picking yellow-green fur highlight shoulders (94°..118°) when vivid green (118°..165°) is already picked,
            # and avoid picking dark maroon red-hat shadows (335°..360° / 0°..25°) as a separate slot when vivid red is picked!
            has_vivid_green = any(118.0 <= pd <= 165.0 for pd in picked_degs)
            has_vivid_red = any(pd <= 42.0 or pd >= 338.0 for pd in picked_degs)
            if has_vivid_green and 94.0 < peak_deg <= 118.0:
                continue
            min_sep = 44.0 if (has_vivid_red and (peak_deg <= 42.0 or peak_deg >= 330.0)) else 28.0
            if any(min(abs(peak_deg - pd), 360.0 - abs(peak_deg - pd)) < min_sep for pd in picked_degs):
                continue
            ang_diff = np.minimum(np.abs(hue_deg - peak_deg), 360.0 - np.abs(hue_deg - peak_deg))
            in_sector = ang_diff <= 16.0
            is_warm_gold_bin = 65.0 <= peak_deg <= 94.0
            if has_vivid_green and is_warm_gold_bin:
                in_sector = in_sector & (hue_deg <= 93.0)
            frac = float(in_sector.sum()) / float(n_tot)
            min_frac = 0.00025 if is_warm_gold_bin else 0.0015
            if frac < min_frac:
                continue
            sec_px, sec_L, sec_C = c_px[in_sector], c_L[in_sector], c_C[in_sector]
            vivid_score = 0.50 * sec_L + 0.80 * sec_C
            lo, hi = np.percentile(vivid_score, [58, 92])
            core_sel = (vivid_score >= lo) & (vivid_score <= hi)
            rep_rgb = np.median(sec_px[core_sel] if np.any(core_sel) else sec_px, axis=0).astype(np.float32)
            picked_degs.append(peak_deg)
            chrom_cands.append((frac * float(np.median(sec_C)), rep_rgb, f"hue_{int(round(peak_deg))}"))

    chrom_cands.sort(key=lambda x: x[0], reverse=True)
    ordered_pool: list[tuple[np.ndarray, str]] = []
    if chrom_cands:
        ordered_pool.append((chrom_cands[0][1], chrom_cands[0][2]))
    if len(chrom_cands) >= 2:
        ordered_pool.append((chrom_cands[1][1], chrom_cands[1][2]))
    if has_white and white_rgb is not None:
        ordered_pool.append((white_rgb, "white"))
    if has_black and black_rgb is not None:
        ordered_pool.append((black_rgb, "black"))
    for _, crgb, crole in chrom_cands[2:]:
        ordered_pool.append((crgb, crole))

    chosen_rgb: list[np.ndarray] = []
    chosen_roles: list[str] = []
    chosen_lab: list[np.ndarray] = []
    for cand_rgb, cand_role in ordered_pool:
        if len(chosen_rgb) >= max_colors:
            break
        clab = rgb_to_lab(cand_rgb[None, :])[0]
        if any(float(np.linalg.norm(clab - ex_lab)) < 24.0 for ex_lab in chosen_lab):
            continue
        chosen_rgb.append(cand_rgb)
        chosen_roles.append(cand_role)
        chosen_lab.append(clab)

    if not chosen_rgb:
        return np.median(all_px, axis=0).astype(np.float32)[None, :], ["primary"]
    return np.stack(chosen_rgb, axis=0).astype(np.float32), chosen_roles


def _compute_autopaint_pixel_costs(
    rgb_img: np.ndarray,
    fg_2d: np.ndarray,
    pal_rgb: np.ndarray,
    roles: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute shading-invariant per-pixel assignment cost `[H, W, K]`, interior confidence `[H, W]`, and Lab `[H, W, 3]`."""
    from scipy import ndimage

    H, W, _ = rgb_img.shape
    K = len(pal_rgb)
    lab_hw = rgb_to_lab(rgb_img)
    L_hw, a_hw, b_hw = lab_hw[..., 0], lab_hw[..., 1], lab_hw[..., 2]
    C_hw = np.hypot(a_hw, b_hw)

    gy_l, gx_l = np.gradient(ndimage.gaussian_filter(L_hw, sigma=0.7))
    grad_l = np.hypot(gx_l, gy_l)
    pure_white_seed = fg_2d & (L_hw > 82.0) & (C_hw < 19.0)
    # Exclude cool/neutral dark charcoal strictly in the upper head region (`y < y0 + 0.44 * H_fg`, e.g. studio-lit eyebrows
    # touching a white hat brim) so body collars & sleeve cuffs keep 100% unbroken white-fur shadow propagation!
    fg_rows = np.nonzero(fg_2d.any(axis=1))[0]
    head_y_cut = int(fg_rows[0] + 0.44 * max(1, fg_rows[-1] - fg_rows[0])) if len(fg_rows) >= 4 else H
    in_head_rows = (np.arange(H)[:, None] <= head_y_cut)
    is_neutral_charcoal_band = in_head_rows & (L_hw < 65.0) & (C_hw < 13.5) & (b_hw < 8.0)
    white_fur_medium = fg_2d & (~is_neutral_charcoal_band) & (L_hw > 53.0) & (C_hw < 38.5) & ((L_hw > 70.0) | (grad_l < 11.5))
    if np.any(pure_white_seed):
        connected_white_fur = ndimage.binary_propagation(pure_white_seed, mask=white_fur_medium)
        connected_white_fur = (
            ndimage.binary_closing(connected_white_fur, iterations=2)
            & fg_2d
            & (~is_neutral_charcoal_band)
            & (L_hw > 48.0)
            & (C_hw < 40.0)
        )
    else:
        connected_white_fur = np.zeros((H, W), dtype=bool)

    jet_black_seed = fg_2d & (L_hw < 24.0) & (C_hw < 14.5)
    near_black = ndimage.distance_transform_edt(~jet_black_seed) <= 7.0 if np.any(jet_black_seed) else np.zeros((H, W), dtype=bool)
    glossy_black_spec = near_black & (~connected_white_fur) & (C_hw < 20.0) & (L_hw < 78.0)
    charcoal_dark = fg_2d & (~connected_white_fur) & (L_hw < 62.0) & (C_hw < 16.5)

    L, a, b, C = L_hw.reshape(-1), a_hw.reshape(-1), b_hw.reshape(-1), C_hw.reshape(-1)
    conn_w_flat = connected_white_fur.reshape(-1)
    spec_b_flat = glossy_black_spec.reshape(-1)
    charc_flat = charcoal_dark.reshape(-1)

    pal_lab = rgb_to_lab(pal_rgb)
    costs = np.zeros((len(L), K), dtype=np.float32)
    gold_slots: list[int] = []

    for k in range(K):
        Lk, ak, bk = float(pal_lab[k, 0]), float(pal_lab[k, 1]), float(pal_lab[k, 2])
        Ck = math.hypot(ak, bk)
        role = roles[k]

        if role == "black":
            c_cost = L * 1.05 + np.maximum(0.0, C - 11.0) * 3.1
            c_cost = np.where((L > 62.0) & (~spec_b_flat), c_cost + 95.0, c_cost)
            c_cost = np.where(C > 20.0, c_cost + 95.0, c_cost)
            c_cost = np.where(conn_w_flat, c_cost + 85.0, c_cost)
            c_cost = np.where(spec_b_flat | charc_flat, c_cost * 0.38, c_cost)
            costs[:, k] = c_cost.astype(np.float32)
        elif role == "white":
            c_cost = np.abs(94.0 - L) * 0.44 + np.maximum(0.0, C - 10.0) * 1.60
            c_cost = np.where((L < 53.0) | (C > 38.5) | spec_b_flat | charc_flat, c_cost + 95.0, c_cost)
            c_cost = np.where(conn_w_flat, c_cost * 0.32, c_cost)
            costs[:, k] = c_cost.astype(np.float32)
        else:
            is_gold_slot = (bk > 20.0) and (abs(ak) < 22.0) and (Ck >= 26.0)
            if is_gold_slot:
                gold_slots.append(k)
            ux_k, uy_k = ak / max(Ck, 1e-4), bk / max(Ck, 1e-4)
            ux, uy = a / np.maximum(C, 6.0), b / np.maximum(C, 6.0)
            hue_cos = ux * ux_k + uy * uy_k
            hue_pen = (1.0 - hue_cos) * 64.0
            scale_c = np.clip(C / max(Ck, 14.0), 0.32, 1.15)
            ab_dist = np.hypot(a - ak * scale_c, b - bk * scale_c) * 0.48
            l_diff = L - Lk
            l_dist = np.where(l_diff < 0.0, (-l_diff) * 0.09, l_diff * 0.22)
            min_c_req = 20.0 if is_gold_slot else min(16.5, Ck * 0.45)
            low_c_pen = np.maximum(0.0, min_c_req - C) * 3.8
            c_cost = hue_pen + ab_dist + l_dist + low_c_pen
            c_cost = np.where(charc_flat | spec_b_flat, c_cost + 65.0, c_cost)
            if is_gold_slot:
                c_cost = np.where(conn_w_flat, c_cost + 75.0, c_cost)
            costs[:, k] = c_cost.astype(np.float32)

    costs_hw = costs.reshape(H, W, K)

    # Strip 1-3px false-Gold CIE-Lab color-mixing boundary halos (e.g. 0.5*Green + 0.5*Red -> yellow-gold) while keeping true gold objects
    if gold_slots and H >= 96 and W >= 96:
        lbl0 = np.argmin(costs_hw, axis=-1)
        fg_er = ndimage.binary_erosion(fg_2d, iterations=4)
        if int(fg_er.sum()) < 32:
            fg_er = fg_2d
        for gs in gold_slots:
            raw_g = (lbl0 == gs) & fg_2d
            core_g = ndimage.binary_opening(raw_g & fg_er, iterations=2)
            cl, nc = ndimage.label(core_g)
            if nc > 0:
                sz = ndimage.sum(core_g, cl, range(1, nc + 1))
                keep_lbls = [i + 1 for i, s in enumerate(sz) if s >= 22]
                true_gold_obj = ndimage.binary_dilation(np.isin(cl, keep_lbls), iterations=4) & raw_g
            else:
                true_gold_obj = np.zeros((H, W), dtype=bool)
            fake_gold = raw_g & (~true_gold_obj)
            costs_hw[fake_gold, gs] += 65.0
    lbl_2d = np.argmin(costs_hw, axis=-1)
    edge_2d = np.zeros((H, W), dtype=bool)
    edge_2d[:, 1:] |= lbl_2d[:, 1:] != lbl_2d[:, :-1]
    edge_2d[:, :-1] |= lbl_2d[:, 1:] != lbl_2d[:, :-1]
    edge_2d[1:, :] |= lbl_2d[1:, :] != lbl_2d[:-1, :]
    edge_2d[:-1, :] |= lbl_2d[1:, :] != lbl_2d[:-1, :]
    fg_core = ndimage.binary_erosion(fg_2d, iterations=2)
    if int(fg_core.sum()) < 32:
        fg_core = fg_2d
    edge_2d |= ~fg_core
    dist_edge = ndimage.distance_transform_edt(~edge_2d).astype(np.float32)
    pix_conf = np.clip(0.06 + 0.94 * (dist_edge / 3.5), 0.06, 1.0)
    # Zero confidence outside eroded 2D silhouette so 3D rim overshoot never samples studio floor/background!
    pix_conf[~fg_core] = 0.0
    return costs_hw, pix_conf, lab_hw


def _compute_3d_surface_relief(
    points: np.ndarray,
    tris: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    fn: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute multi-scale 3D surface protrusion `(h_fine, h_med)` in mm, `edge_conc`, `face_conc`, and `valley_score`."""
    n_verts = len(points)
    n_faces = len(tris)
    if n_verts == 0 or n_faces == 0:
        z_f = np.zeros(n_faces, dtype=np.float32)
        return z_f, z_f, np.zeros(len(f1), dtype=np.float32), z_f, z_f

    v_adj_sum = np.zeros((n_verts, 3), dtype=np.float64)
    v_adj_cnt = np.zeros(n_verts, dtype=np.float64)
    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    cur = points.copy()
    cur_fine = cur
    for it in range(20):
        v_adj_sum.fill(0.0)
        v_adj_cnt.fill(0.0)
        np.add.at(v_adj_sum, edges[:, 0], cur[edges[:, 1]])
        np.add.at(v_adj_sum, edges[:, 1], cur[edges[:, 0]])
        np.add.at(v_adj_cnt, edges[:, 0], 1.0)
        np.add.at(v_adj_cnt, edges[:, 1], 1.0)
        cur = 0.30 * cur + 0.70 * (v_adj_sum / np.maximum(v_adj_cnt[:, None], 1.0))
        if it == 4:
            cur_fine = cur.copy()
    cur_med = cur

    vn = np.zeros((n_verts, 3), dtype=np.float64)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)

    h_fine = np.einsum("ij,ij->i", points - cur_fine, vn)[tris].mean(axis=1).astype(np.float32)
    h_med = np.einsum("ij,ij->i", points - cur_med, vn)[tris].mean(axis=1).astype(np.float32)

    if len(f1) == 0:
        z_f = np.zeros(n_faces, dtype=np.float32)
        return h_fine, h_med, np.zeros(0, dtype=np.float32), z_f, np.maximum(0.0, -h_fine)
    tri_c = points[tris].mean(axis=1)
    e_vec = tri_c[f2] - tri_c[f1]
    e_dir = e_vec / np.maximum(np.linalg.norm(e_vec, axis=1, keepdims=True), 1e-9)
    conc = np.einsum("ij,ij->i", fn[f1] - fn[f2], e_dir).astype(np.float32)
    face_conc = np.zeros(n_faces, dtype=np.float32)
    np.maximum.at(face_conc, f1, np.maximum(0.0, conc))
    np.maximum.at(face_conc, f2, np.maximum(0.0, conc))
    valley_score = (
        np.maximum(0.0, -h_fine) * 1.35
        + np.maximum(0.0, -h_med) * 0.85
        + face_conc * 1.60
    ).astype(np.float32)
    return h_fine, h_med, conc, face_conc, valley_score


def _project_points_persp(
    pts: np.ndarray,
    yaw_d: float,
    pitch_d: float,
    persp_k: float,
    center_3d: np.ndarray,
    radius_3d: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D points with perspective foreshortening `persp_k` (`0.0` = orthographic, `0.30` ≈ studio perspective)."""
    yr, pr = math.radians(yaw_d), math.radians(pitch_d)
    fwd = np.array([math.sin(yr) * math.cos(pr), math.cos(yr) * math.cos(pr), math.sin(pr)], dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)

    rel = pts - center_3d[None, :]
    x_c = rel @ right
    y_c = -(rel @ up)
    z_c = rel @ fwd
    if persp_k > 1e-4:
        denom = np.maximum(0.25, 1.0 + persp_k * (z_c / max(1e-6, radius_3d)))
        u = x_c / denom
        v = y_c / denom
    else:
        u, v = x_c, y_c
    return u, v, z_c, fwd


def _vertical_silhouette_groove_dtw(
    sil_3d: np.ndarray,
    edge_3d: np.ndarray,
    fg_2d: np.ndarray,
    edge_2d: np.ndarray,
) -> np.ndarray:
    """1D Monotonic Vertical Dynamic Time Warping (`dv_1d[y]` in pixels) matching 3D vs 2D horizontal band profiles."""
    from scipy import ndimage

    H, W = sil_3d.shape
    ys3 = np.nonzero(sil_3d.any(axis=1))[0]
    ys2 = np.nonzero(fg_2d.any(axis=1))[0]
    if len(ys3) < 20 or len(ys2) < 20:
        return np.zeros(H, dtype=np.float32)

    y3_0, y3_1 = int(ys3[0]), int(ys3[-1])
    y2_0, y2_1 = int(ys2[0]), int(ys2[-1])
    N = 128

    def _build_profile(mask: np.ndarray, edg: np.ndarray, r0: int, r1: int) -> np.ndarray:
        rows = np.linspace(r0, r1, N)
        prof = np.zeros((N, 4), dtype=np.float32)
        for i, rf in enumerate(rows):
            ri = int(np.clip(round(rf), 0, H - 1))
            xs = np.nonzero(mask[ri])[0]
            if len(xs) > 0:
                x0_n = float(xs[0]) / W
                x1_n = float(xs[-1]) / W
                w_n = float(len(xs)) / W
            else:
                x0_n, x1_n, w_n = 0.5, 0.5, 0.0
            e_n = float(edg[max(0, ri - 1):min(H, ri + 2), :].mean()) * 4.0
            prof[i] = [x0_n, x1_n, w_n, e_n]
        for c in range(4):
            prof[:, c] = ndimage.gaussian_filter1d(prof[:, c], sigma=1.2)
            sd = float(prof[:, c].std())
            if sd > 1e-4:
                prof[:, c] = (prof[:, c] - float(prof[:, c].mean())) / sd
        return prof

    p3 = _build_profile(sil_3d, edge_3d, y3_0, y3_1)
    p2 = _build_profile(fg_2d, edge_2d, y2_0, y2_1)
    if float(np.abs(p3).max()) < 1e-3 or float(np.abs(p2).max()) < 1e-3:
        return np.zeros(H, dtype=np.float32)

    weights = np.array([1.0, 1.0, 1.35, 1.15], dtype=np.float32)
    diff = (p3[:, None, :] - p2[None, :, :]) * weights[None, None, :]
    cost_mat = np.sum(diff * diff, axis=-1)
    idx_n = np.arange(N, dtype=np.float32)
    cost_mat += 0.0022 * ((idx_n[:, None] - idx_n[None, :]) ** 2)

    INF = 1e12
    dp = np.full((N, N), INF, dtype=np.float64)
    back = np.zeros((N, N, 2), dtype=np.int32)
    dp[0, 0] = float(cost_mat[0, 0])
    transitions = [(1, 1, 0.0), (1, 2, 0.35), (2, 1, 0.35), (2, 3, 0.45), (3, 2, 0.45)]

    for i in range(N):
        j_lo = max(0, i - 28)
        j_hi = min(N, i + 29)
        for j in range(j_lo, j_hi):
            cur_v = dp[i, j]
            if cur_v >= INF * 0.5:
                continue
            for di, dj, step_pen in transitions:
                ni, nj = i + di, j + dj
                if ni < N and nj < N and abs(ni - nj) <= 28:
                    nv = cur_v + float(cost_mat[ni, nj]) * 0.5 * (di + dj) + step_pen
                    if nv < dp[ni, nj]:
                        dp[ni, nj] = nv
                        back[ni, nj] = [i, j]

    if dp[N - 1, N - 1] >= INF * 0.5:
        return np.zeros(H, dtype=np.float32)

    pts_i, pts_j = [N - 1], [N - 1]
    ci, cj = N - 1, N - 1
    while ci > 0 or cj > 0:
        pi, pj = int(back[ci, cj, 0]), int(back[ci, cj, 1])
        pts_i.append(pi)
        pts_j.append(pj)
        if pi == ci and pj == cj:
            break
        ci, cj = pi, pj
    pts_i.reverse()
    pts_j.reverse()

    rows_3d = y3_0 + (np.asarray(pts_i, dtype=np.float32) / (N - 1)) * (y3_1 - y3_0)
    rows_2d = y2_0 + (np.asarray(pts_j, dtype=np.float32) / (N - 1)) * (y2_1 - y2_0)
    all_y = np.arange(H, dtype=np.float32)
    mapped_y = np.interp(all_y, rows_3d, rows_2d).astype(np.float32)
    return ndimage.gaussian_filter1d(mapped_y - all_y, sigma=4.5).astype(np.float32)


def _warp_2d_edges_to_3d_grooves(
    edge_3d: np.ndarray,
    sil_3d: np.ndarray,
    edge_2d: np.ndarray,
    fg_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine 1D vertical DTW proportion alignment + 2-level coarse-to-fine diffeomorphic local feature warp."""
    from PIL import Image
    from scipy import ndimage

    H, W = edge_3d.shape
    dv_1d = _vertical_silhouette_groove_dtw(sil_3d, edge_3d, fg_2d, edge_2d)

    yy_f, xx_f = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    yy_pre = np.clip(yy_f + dv_1d[:, None], 0.0, H - 1.0)
    fg_pre = ndimage.map_coordinates(fg_2d.astype(np.float32), [yy_pre, xx_f], order=0, mode="nearest") > 0.5

    du_1d = np.zeros(H, dtype=np.float32)
    for y in range(H):
        x3 = np.nonzero(sil_3d[y])[0]
        x2 = np.nonzero(fg_pre[y])[0]
        if len(x3) >= 12 and len(x2) >= 12:
            c3 = 0.5 * float(x3[0] + x3[-1])
            c2 = 0.5 * float(x2[0] + x2[-1])
            du_1d[y] = np.clip(c2 - c3, -0.07 * W, 0.07 * W)
    du_1d = ndimage.gaussian_filter1d(du_1d, sigma=6.0)

    xx_pre = np.clip(xx_f + du_1d[:, None], 0.0, W - 1.0)
    e2_pre2 = ndimage.map_coordinates(edge_2d, [yy_pre, xx_pre], order=1, mode="nearest")
    fg_pre2 = ndimage.map_coordinates(fg_2d.astype(np.float32), [yy_pre, xx_pre], order=0, mode="nearest") > 0.5

    S = 224
    e3 = np.asarray(Image.fromarray((np.clip(edge_3d, 0, 1) * 255).astype(np.uint8)).resize((S, S), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    e2 = np.asarray(Image.fromarray((np.clip(e2_pre2, 0, 1) * 255).astype(np.uint8)).resize((S, S), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    s3 = np.asarray(Image.fromarray((sil_3d * 255).astype(np.uint8)).resize((S, S), Image.Resampling.NEAREST)) > 127
    s2 = np.asarray(Image.fromarray((fg_pre2 * 255).astype(np.uint8)).resize((S, S), Image.Resampling.NEAREST)) > 127

    b3 = (s3 ^ ndimage.binary_erosion(s3, iterations=1)).astype(np.float32)
    b2 = (s2 ^ ndimage.binary_erosion(s2, iterations=1)).astype(np.float32)
    feat_3d = ndimage.gaussian_filter(e3 + 0.85 * b3, sigma=0.9)
    feat_2d = ndimage.gaussian_filter(e2 + 0.85 * b2, sigma=0.9)

    du_s = np.zeros((S, S), dtype=np.float32)
    dv_s = np.zeros((S, S), dtype=np.float32)
    yy_s, xx_s = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32), indexing="ij")

    for G, patch_r, max_r, reg_w, sig in [(12, 12, 6, 0.012, 1.15), (22, 7, 5, 0.018, 1.05)]:
        cur_f2 = ndimage.map_coordinates(feat_2d, [yy_s + dv_s, xx_s + du_s], order=1, mode="nearest")
        du_g = np.zeros((G, G), dtype=np.float32)
        dv_g = np.zeros((G, G), dtype=np.float32)
        margin = patch_r + max_r
        gy_c = np.linspace(margin, S - 1 - margin, G)
        gx_c = np.linspace(margin, S - 1 - margin, G)
        for iy, cy_f in enumerate(gy_c):
            cy = int(round(cy_f))
            for ix, cx_f in enumerate(gx_c):
                cx = int(round(cx_f))
                p3 = feat_3d[cy - patch_r:cy + patch_r + 1, cx - patch_r:cx + patch_r + 1]
                if float(p3.std()) < 0.025:
                    continue
                p3_z = p3 - float(p3.mean())
                n3 = float(np.linalg.norm(p3_z)) + 1e-6
                best_sc = -1e9
                best_d = (0.0, 0.0)
                for dy in range(-max_r, max_r + 1):
                    for dx in range(-max_r, max_r + 1):
                        p2 = cur_f2[cy + dy - patch_r:cy + dy + patch_r + 1, cx + dx - patch_r:cx + dx + patch_r + 1]
                        p2_z = p2 - float(p2.mean())
                        ncc = float(np.sum(p3_z * p2_z)) / (n3 * (float(np.linalg.norm(p2_z)) + 1e-6))
                        sc = ncc - reg_w * (dx * dx + dy * dy)
                        if sc > best_sc:
                            best_sc = sc
                            best_d = (float(dx), float(dy))
                if best_sc > 0.22:
                    du_g[iy, ix], dv_g[iy, ix] = best_d
        du_g = ndimage.gaussian_filter(du_g, sigma=sig)
        dv_g = ndimage.gaussian_filter(dv_g, sigma=sig)
        du_s += np.asarray(Image.fromarray(du_g).resize((S, S), Image.Resampling.BICUBIC), dtype=np.float32)
        dv_s += np.asarray(Image.fromarray(dv_g).resize((S, S), Image.Resampling.BICUBIC), dtype=np.float32)

    du_2d = np.asarray(Image.fromarray(du_s).resize((W, H), Image.Resampling.BICUBIC), dtype=np.float32) * (W / float(S))
    dv_2d = np.asarray(Image.fromarray(dv_s).resize((W, H), Image.Resampling.BICUBIC), dtype=np.float32) * (H / float(S))
    return du_1d[:, None] + du_2d, dv_1d[:, None] + dv_2d


def _align_and_project_ortho_view(
    points: np.ndarray,
    tris: np.ndarray,
    face_normals: np.ndarray,
    face_valley: np.ndarray,
    is_valley_tri: np.ndarray,
    base_yaw_deg: float,
    view_key: str,
    fg_2d: np.ndarray,
    cost_2d: np.ndarray,
    pix_conf: np.ndarray,
    lab_hw: np.ndarray,
    *,
    has_multiview: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """7-DOF perspective + groove-aligned camera registration, DTW+2D feature warp, and depth-occlusion-safe projection."""
    from PIL import Image
    from scipy import ndimage

    H, W, K = cost_2d.shape
    n_faces = len(tris)
    ys_f, xs_f = np.nonzero(fg_2d)
    if len(xs_f) < 8 or len(ys_f) < 8 or n_faces == 0:
        return np.zeros((n_faces, K), dtype=np.float32), np.zeros(n_faces, dtype=np.float32), 0.0

    tri_c = points[tris].mean(axis=1)
    center_3d = 0.5 * (points.min(axis=0) + points.max(axis=0))
    span_3d = points.max(axis=0) - points.min(axis=0)
    diag_mm = max(1e-3, float(np.linalg.norm(span_3d)))
    radius_3d = 0.5 * diag_mm
    z_min_3d, z_max_3d = float(points[:, 2].min()), float(points[:, 2].max())
    H_mm = max(1e-3, z_max_3d - z_min_3d)

    gy_l, gx_l = np.gradient(lab_hw[..., 0])
    gy_a, gx_a = np.gradient(lab_hw[..., 1])
    gy_b, gx_b = np.gradient(lab_hw[..., 2])
    e2_full = np.sqrt(gx_l**2 + gy_l**2 + 1.4 * (gx_a**2 + gy_a**2 + gx_b**2 + gy_b**2))
    fg_in_full = ndimage.binary_erosion(fg_2d, iterations=3)
    if int(fg_in_full.sum()) < 24:
        fg_in_full = fg_2d
    e2_full = np.where(fg_in_full, e2_full, 0.0)
    p95 = float(np.percentile(e2_full[fg_in_full], 95)) if np.any(fg_in_full) else 1.0
    e2_full = np.clip(e2_full / max(1e-4, p95), 0.0, 1.0)

    S = 160
    fg_s = np.asarray(Image.fromarray((fg_2d * 255).astype(np.uint8)).resize((S, S), Image.Resampling.NEAREST)) > 127
    e2_s = ndimage.gaussian_filter(
        np.asarray(Image.fromarray((e2_full * 255).astype(np.uint8)).resize((S, S), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0,
        sigma=1.0,
    )
    ys_s, xs_s = np.nonzero(fg_s)
    if len(xs_s) < 4 or len(ys_s) < 4:
        return np.zeros((n_faces, K), dtype=np.float32), np.zeros(n_faces, dtype=np.float32), 0.0
    su0, su1 = float(np.percentile(xs_s, 0.5)), float(np.percentile(xs_s, 99.5))
    sv0, sv1 = float(np.percentile(ys_s, 0.5)), float(np.percentile(ys_s, 99.5))

    if n_faces > 14000:
        rng = np.random.default_rng(0)
        sub_idx = rng.choice(n_faces, size=14000, replace=False)
        sub_c, sub_n, sub_val = tri_c[sub_idx], face_normals[sub_idx], is_valley_tri[sub_idx]
    else:
        sub_c, sub_n, sub_val = tri_c, face_normals, is_valley_tri
    sub_head = ((sub_c[:, 2] - z_min_3d) / H_mm) >= 0.54

    def _eval_pose(yaw_d: float, pitch_d: float, pk: float, sx_mul: float = 1.0, sy_mul: float = 1.0, dx_px: float = 0.0, dy_px: float = 0.0):
        u, v, _, fwd = _project_points_persp(sub_c, yaw_d, pitch_d, pk, center_3d, radius_3d)
        vis_m = (sub_n @ fwd) < 0.15
        if int(vis_m.sum()) < 8:
            vis_m = np.ones(len(sub_c), dtype=bool)
        u_v, v_v, val_v, head_v = u[vis_m], v[vis_m], sub_val[vis_m], sub_head[vis_m]
        u0, u1 = float(np.percentile(u_v, 0.5)), float(np.percentile(u_v, 99.5))
        v0, v1 = float(np.percentile(v_v, 0.5)), float(np.percentile(v_v, 99.5))
        sc_u = ((su1 - su0) / max(1e-6, u1 - u0)) * sx_mul
        sc_v = ((sv1 - sv0) / max(1e-6, v1 - v0)) * sy_mul
        px = np.rint(0.5 * (su0 + su1) + dx_px + (u_v - 0.5 * (u0 + u1)) * sc_u).astype(np.int32)
        py = np.rint(0.5 * (sv0 + sv1) + dy_px + (v_v - 0.5 * (v0 + v1)) * sc_v).astype(np.int32)
        ok = (px >= 0) & (px < S) & (py >= 0) & (py < S)
        sil = np.zeros((S, S), dtype=bool)
        sil[py[ok], px[ok]] = True
        sil = ndimage.binary_closing(ndimage.binary_dilation(sil, iterations=1), iterations=1)
        iou = int((sil & fg_s).sum()) / float(max(1, int((sil | fg_s).sum())))
        ok_val = ok & val_v
        eh = float(e2_s[py[ok_val], px[ok_val]].mean()) if np.any(ok_val) else 0.0
        ok_head_val = ok_val & head_v
        eh_head = float(e2_s[py[ok_head_val], px[ok_head_val]].mean()) if np.any(ok_head_val) else eh
        groove_bonus = (0.16 * eh + 0.22 * eh_head) if view_key == "front" else (0.24 * eh)
        return iou + groove_bonus, iou

    best = (-1.0, base_yaw_deg, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0)
    # When a 4-view orthographic turnaround is present, `front` is canonical 0° front (clamp yaw to ±1.5° so
    # asymmetric hand props / hat pom-poms never twist the symmetric 3D eye sockets & eyebrows sideways!).
    if n_faces < 4000:
        yaw_range: Iterable[int] = (-8, -4, 0, 4, 8)
        pitch_range: Iterable[int] = (-4, 0, 4)
        pk_range: Iterable[float] = (0.0,)
        max_yaw_dev = 8.0
        max_pitch_dev = 6.0
    elif view_key == "front" and has_multiview:
        yaw_range = (-1, 0, 1)
        pitch_range = (-12, -8, -4, 0, 4, 8)
        pk_range = (0.0, 0.18, 0.32)
        max_yaw_dev = 1.5
        max_pitch_dev = 12.5
    elif has_multiview:
        yaw_range = range(-20, 21, 4)
        pitch_range = (-4, -2, 0, 2, 4)
        pk_range = (0.0, 0.18, 0.32)
        max_yaw_dev = 22.0
        max_pitch_dev = 4.5
    else:
        yaw_range = range(-28, 29, 4)
        pitch_range = (-12, -8, -4, 0, 4, 8)
        pk_range = (0.0, 0.18, 0.32)
        max_yaw_dev = 32.0
        max_pitch_dev = 14.0

    for dyaw in yaw_range:
        for dpitch in pitch_range:
            for pk in pk_range:
                sc, iou = _eval_pose(base_yaw_deg + dyaw, dpitch, pk)
                if sc > best[0]:
                    best = (sc, base_yaw_deg + dyaw, float(dpitch), pk, 1.0, 1.0, 0.0, 0.0, iou)

    _, yb, pb, pkb, sxm, sym, dxp, dyp, best_iou = best
    if n_faces >= 4000:
        for step_ang, step_s, step_d in [(2.0, 0.025, 2.0), (1.0, 0.012, 1.0)]:
            improved = True
            while improved:
                improved = False
                for dy, dp, dpk, dsx, dsy, ddx, ddy in [
                    (step_ang, 0, 0, 0, 0, 0, 0), (-step_ang, 0, 0, 0, 0, 0, 0),
                    (0, step_ang, 0, 0, 0, 0, 0), (0, -step_ang, 0, 0, 0, 0, 0),
                    (0, 0, 0.07, 0, 0, 0, 0), (0, 0, -0.07, 0, 0, 0, 0),
                    (0, 0, 0, step_s, 0, 0, 0), (0, 0, 0, -step_s, 0, 0, 0),
                    (0, 0, 0, 0, step_s, 0, 0), (0, 0, 0, 0, -step_s, 0, 0),
                    (0, 0, 0, 0, 0, step_d, 0), (0, 0, 0, 0, 0, -step_d, 0),
                    (0, 0, 0, 0, 0, 0, step_d), (0, 0, 0, 0, 0, 0, -step_d),
                ]:
                    nyaw = yb + dy
                    npitch = pb + dp
                    if abs(nyaw - base_yaw_deg) > max_yaw_dev or abs(npitch) > max_pitch_dev:
                        continue
                    npk = max(0.0, min(0.50, pkb + dpk))
                    nsx = max(0.88, min(1.14, sxm + dsx))
                    nsy = max(0.88, min(1.14, sym + dsy))
                    ndx = max(-10.0, min(10.0, dxp + ddx))
                    ndy = max(-10.0, min(10.0, dyp + ddy))
                    sc, iou = _eval_pose(nyaw, npitch, npk, nsx, nsy, ndx, ndy)
                    if sc > best[0] + 1e-4:
                        best = (sc, nyaw, npitch, npk, nsx, nsy, ndx, ndy, iou)
                        _, yb, pb, pkb, sxm, sym, dxp, dyp, best_iou = best
                        improved = True

    fu0, fu1 = float(np.percentile(xs_f, 0.5)), float(np.percentile(xs_f, 99.5))
    fv0, fv1 = float(np.percentile(ys_f, 0.5)), float(np.percentile(ys_f, 99.5))
    u_all, v_all, z_all, fwd = _project_points_persp(points, yb, pb, pkb, center_3d, radius_3d)
    vis_tri = (face_normals @ fwd) < 0.15
    vis_v = np.unique(tris[vis_tri]) if np.any(vis_tri) else np.arange(len(points))
    u0, u1 = float(np.percentile(u_all[vis_v], 0.5)), float(np.percentile(u_all[vis_v], 99.5))
    v0, v1 = float(np.percentile(v_all[vis_v], 0.5)), float(np.percentile(v_all[vis_v], 99.5))
    sc_u = ((fu1 - fu0) / max(1e-6, u1 - u0)) * sxm
    sc_v = ((fv1 - fv0) / max(1e-6, v1 - v0)) * sym
    u_px = 0.5 * (fu0 + fu1) + (dxp / S) * W + (u_all - 0.5 * (u0 + u1)) * sc_u
    v_px = 0.5 * (fv0 + fv1) + (dyp / S) * H + (v_all - 0.5 * (v0 + v1)) * sc_v

    fbuf, zbuf = _rasterize_faces_and_depth(u_px, v_px, z_all, tris, W, H)
    hit_mask = fbuf >= 0
    if not np.any(hit_mask):
        return np.zeros((n_faces, K), dtype=np.float32), np.zeros(n_faces, dtype=np.float32), best_iou

    # MVS Z-buffer depth-discontinuity occlusion guard:
    # - On `front`, use tight radius (`0.026`) + height-split threshold (`0.095` head eye sockets vs `0.048` torso).
    # - On `back`/`left`/`right`, use tight radius (`0.022`) + `0.064 * diag_mm` strictly on the mid-body (`0.22 <= z_norm < 0.54`)
    #   so protruding bottom fur hems (~12 mm step) never blackout visible coat skirts, while head (`>= 0.54`) & boots (`< 0.22`)
    #   keep the wide `0.044` cross-limb/nose occlusion guard!
    occ_rad_tight = max(5, int(round((0.026 if view_key == "front" else 0.022) * max(H, W))))
    occ_rad_wide = max(5, int(round(0.044 * max(H, W))))
    occ_shadow = np.zeros((H, W), dtype=bool)
    if n_faces >= 4000:
        hit_z_norm = (tri_c[fbuf[hit_mask], 2] - z_min_3d) / H_mm
        if view_key == "front":
            z_near_f = ndimage.minimum_filter(zbuf, size=2 * occ_rad_tight + 1)
            occ_thr = np.where(hit_z_norm >= 0.54, 0.095 * diag_mm, 0.048 * diag_mm)
            occ_shadow[hit_mask] = (zbuf[hit_mask] - z_near_f[hit_mask]) > occ_thr
        else:
            z_near_t = ndimage.minimum_filter(zbuf, size=2 * occ_rad_tight + 1)
            z_near_w = ndimage.minimum_filter(zbuf, size=2 * occ_rad_wide + 1)
            in_torso = (hit_z_norm >= 0.22) & (hit_z_norm < 0.54)
            dz_s = np.where(in_torso, zbuf[hit_mask] - z_near_t[hit_mask], zbuf[hit_mask] - z_near_w[hit_mask])
            occ_thr_s = np.where(in_torso, 0.064 * diag_mm, 0.044 * diag_mm)
            occ_shadow[hit_mask] = dz_s > occ_thr_s

    if n_faces >= 4000:
        e3_full = np.zeros((H, W), dtype=np.float32)
        n_img = np.zeros((H, W, 3), dtype=np.float32)
        n_img[hit_mask] = face_normals[fbuf[hit_mask]]
        gn_y, gn_x = np.gradient(n_img[..., 0])[0], np.gradient(n_img[..., 0])[1]
        gn_y2, gn_x2 = np.gradient(n_img[..., 1])[0], np.gradient(n_img[..., 1])[1]
        gn_y3, gn_x3 = np.gradient(n_img[..., 2])[0], np.gradient(n_img[..., 2])[1]
        norm_grad = np.sqrt(gn_x**2 + gn_y**2 + gn_x2**2 + gn_y2**2 + gn_x3**2 + gn_y3**2)
        e3_full[hit_mask] = np.clip(face_valley[fbuf[hit_mask]] * 3.5 + norm_grad[hit_mask] * 0.85, 0.0, 1.0)
        e3_full[~ndimage.binary_erosion(hit_mask, iterations=2)] = 0.0
        du_w, dv_w = _warp_2d_edges_to_3d_grooves(e3_full, hit_mask, e2_full, fg_2d)
        if view_key == "front":
            hy_all, hx_all = np.nonzero(hit_mask)
            f_hit_all = fbuf[hy_all, hx_all]
            hz_all = (tri_c[f_hit_all, 2] - z_min_3d) / H_mm
            hx_mm = np.abs(tri_c[f_hit_all, 0] - center_3d[0])
            face_core_pix = (hz_all >= 0.58) & (hz_all <= 0.78) & (hx_mm <= 0.22 * float(span_3d[0]))
            if np.any(face_core_pix):
                band_2d = np.zeros((H, W), dtype=np.float32)
                band_2d[hy_all[face_core_pix], hx_all[face_core_pix]] = 1.0
                band_2d = ndimage.gaussian_filter(band_2d, sigma=7.0)
                band_2d = np.clip(band_2d / max(1e-4, float(band_2d.max())), 0.0, 1.0)
                du_w = du_w * (1.0 - 0.68 * band_2d)
    else:
        du_w = np.zeros((H, W), dtype=np.float32)
        dv_w = np.zeros((H, W), dtype=np.float32)

    valid_hit = hit_mask & (~occ_shadow)
    hy, hx = np.nonzero(valid_hit)
    if len(hy) == 0:
        hy, hx = np.nonzero(hit_mask)
    wx = np.clip(np.rint(hx + du_w[hy, hx]).astype(np.int32), 0, W - 1)
    wy = np.clip(np.rint(hy + dv_w[hy, hx]).astype(np.int32), 0, H - 1)

    hit_f = fbuf[hy, hx]
    hit_costs = cost_2d[wy, wx]
    hit_conf = pix_conf[wy, wx].astype(np.float64)

    face_costs = np.zeros((n_faces, K), dtype=np.float64)
    w_sum = np.bincount(hit_f, weights=hit_conf, minlength=n_faces).astype(np.float64)
    pix_counts = np.bincount(hit_f, weights=(hit_conf > 0).astype(np.float64), minlength=n_faces).astype(np.float64)
    for k in range(K):
        face_costs[:, k] = np.bincount(hit_f, weights=hit_costs[:, k] * hit_conf, minlength=n_faces)

    vis = w_sum > 1e-6
    face_costs[vis] /= w_sum[vis, None]
    avg_conf = np.where(pix_counts > 0, w_sum / np.maximum(pix_counts, 1.0), 0.0)

    facing = np.maximum(0.0, -(face_normals @ fwd))
    nz = face_normals[:, 2]
    underside_atten = np.clip(1.0 + 1.35 * np.minimum(0.0, nz + 0.18), 0.12, 1.0)
    if n_faces < 4000:
        hemi_atten = np.ones(n_faces, dtype=np.float64)
        min_facing, base_facing = 0.36, 0.28
    elif view_key == "front":
        hemi_atten = np.ones(n_faces, dtype=np.float64)
        min_facing, base_facing = 0.45, 0.34
    else:
        half_span_fwd = 0.5 * max(1e-3, float(z_all.max() - z_all.min()))
        tri_zc = (tri_c - center_3d[None, :]) @ fwd
        hemi_atten = np.clip(1.0 - (tri_zc + 0.04 * half_span_fwd) / (0.10 * half_span_fwd), 0.0, 1.0)
        min_facing, base_facing = 0.44, 0.33
    if n_faces >= 4000 and view_key != "front":
        # Upward-flaring conical coat skirts / shoulders (`nz > 0.38`) facing dead-on azimuthally toward `back`/`left`/`right`
        # have small 3D dot product with horizontal `fwd` only because of their +Z tilt (not horizontal side-grazing!).
        fwd_xy = fwd[:2] / max(1e-6, float(np.linalg.norm(fwd[:2])))
        fn_xy_norm = np.maximum(0.25, np.linalg.norm(face_normals[:, :2], axis=1))
        az_facing = np.maximum(0.0, -(face_normals[:, :2] @ fwd_xy) / fn_xy_norm)
        facing_eff = np.where(
            nz > 0.38,
            np.maximum(facing, 0.84 * az_facing * np.clip(facing / 0.14, 0.0, 1.0)),
            facing,
        )
    else:
        facing_eff = facing
    eff_facing = np.maximum(0.0, facing_eff - base_facing)
    weights = np.where(
        vis & (facing_eff >= min_facing) & (hemi_atten > 1e-3),
        (eff_facing ** 2.2) * avg_conf * underside_atten * hemi_atten * np.minimum(1.0, np.sqrt(pix_counts / 3.0)),
        0.0,
    )
    return face_costs.astype(np.float32), weights.astype(np.float32), best_iou


def auto_paint_sculpt_multiview(
    points: np.ndarray,
    tris: np.ndarray,
    concept_image_path,
    *,
    extra_view_paths: dict | None = None,
    max_colors: int = 5,
    protected_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[int, str], list[str]]:
    """4-View 3D-Geometry-First Multi-View Auto-Painter for MMU3 / AMS sculpts.

    Combines 7-DOF perspective & groove-aligned camera registration, 1D vertical DTW + 2-level diffeomorphic
    feature warping, MVS depth-discontinuity occlusion guarding, observation-anchored harmonic fill across
    convex corners, and concave-valley-locked Potts & lobe snapping.
    """
    from pathlib import Path

    n_faces = len(tris)
    k_max = max(1, min(8, int(max_colors)))
    if n_faces == 0:
        return np.ones(0, dtype=np.int32), {1: "#527292"}, []

    front_p = Path(concept_image_path)
    view_paths: dict[str, Path] = {"front": front_p}
    for k in ("back", "left", "right"):
        p = (extra_view_paths or {}).get(k)
        if p is not None and Path(p).is_file():
            view_paths[k] = Path(p)

    views_data = {k: _extract_autopaint_view_fg(vp) for k, vp in view_paths.items()}
    pal_rgb, roles = _discover_multiview_filament_palette(views_data, max_colors=k_max)
    K = len(pal_rgb)
    if K <= 1:
        hx = rgb_to_hex(pal_rgb[0])
        return np.ones(n_faces, dtype=np.int32), {1: hx}, [f"single-color ({hx})"]

    prot = np.zeros(n_faces, dtype=bool) if protected_mask is None else np.asarray(protected_mask, dtype=bool)
    f1, f2, dots, fn = build_face_adjacency(points, tris)
    h_fine, h_med, edge_conc, face_conc, valley_score = _compute_3d_surface_relief(points, tris, f1, f2, fn)
    is_valley_tri = (valley_score > 0.32) | (h_med < -0.20)

    span = points.max(axis=0) - points.min(axis=0)
    x_elongated = (float(span[0]) > float(span[1]) * 1.15) and (float(span[0]) > float(span[2]) * 1.35)
    if x_elongated:
        yaw_map = {"front": 90.0, "left": 0.0, "back": 270.0, "right": 180.0}
    else:
        yaw_map = {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}
    has_multiview = len(views_data) >= 3
    boost_map = (
        {"front": 1.45, "back": 1.15, "left": 1.05, "right": 1.05}
        if n_faces >= 4000
        else {"front": 1.65, "back": 1.15, "left": 1.30, "right": 1.10}
    )

    tot_cost = np.zeros((n_faces, K), dtype=np.float64)
    tot_w = np.zeros(n_faces, dtype=np.float64)
    best_w = np.zeros(n_faces, dtype=np.float32)
    wta_cost = np.zeros((n_faces, K), dtype=np.float32)
    front_w = np.zeros(n_faces, dtype=np.float32)
    front_cost = np.zeros((n_faces, K), dtype=np.float32)
    ious: list[str] = []

    for vk, (fg_v, rgb_v) in views_data.items():
        c2d, conf2d, lab_hw = _compute_autopaint_pixel_costs(rgb_v, fg_v, pal_rgb, roles)
        fc, fw, iou = _align_and_project_ortho_view(
            points, tris, fn, face_conc, is_valley_tri, yaw_map[vk], vk, fg_v, c2d, conf2d, lab_hw,
            has_multiview=has_multiview,
        )
        w_v = fw.astype(np.float64) * boost_map.get(vk, 1.0)
        tot_cost += fc.astype(np.float64) * w_v[:, None]
        tot_w += w_v
        w_vf = w_v.astype(np.float32)
        if vk == "front":
            front_w = w_vf.copy()
            front_cost = fc.copy()
        take = w_vf > best_w
        best_w[take] = w_vf[take]
        wta_cost[take] = fc[take]
        ious.append(f"{vk}={iou:.2f}")

    tri_c = points[tris].mean(axis=1)
    center_3d = 0.5 * (points.min(axis=0) + points.max(axis=0))
    z_min, z_max = float(points[:, 2].min()), float(points[:, 2].max())
    H_mm = max(1e-3, z_max - z_min)
    z_norm = (tri_c[:, 2] - z_min) / H_mm

    if len(f1) > 0:
        ang_deg = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
        edge_h_fine = 0.5 * (h_fine[f1] + h_fine[f2])
        edge_h_med = 0.5 * (h_med[f1] + h_med[f2])
        edge_val = 0.5 * (valley_score[f1] + valley_score[f2])
        genuinely_concave = (edge_conc > 0.008) | (edge_h_med < -0.10)
        is_concave_groove = genuinely_concave & (
            ((edge_conc > 0.026) & (ang_deg >= 4.0))
            | ((edge_val > 0.34) & (edge_h_med < -0.02))
            | (edge_h_med < -0.16)
            | ((edge_h_fine < -0.09) & (edge_conc > 0.012))
        )
        is_convex_corner = (~is_concave_groove) & (
            ((edge_conc < -0.020) & (ang_deg >= 11.0))
            | ((edge_h_med > 0.14) & (edge_conc < -0.008) & (ang_deg >= 9.0))
        )
        is_horiz_wall_corner = is_convex_corner & (np.abs(fn[f1, 2]) < 0.42) & (np.abs(fn[f2, 2]) < 0.42)
        is_top_to_wall = (~is_concave_groove) & (n_faces >= 4000) & (
            ((fn[f1, 2] > 0.46) & (np.abs(fn[f2, 2]) < 0.40))
            | ((fn[f2, 2] > 0.46) & (np.abs(fn[f1, 2]) < 0.40))
        )
        is_convex_smooth = (~is_concave_groove) & (~is_convex_corner) & (~is_top_to_wall) & (edge_val < 0.20) & (ang_deg < 14.0)
        edge_aff = np.where(
            is_concave_groove,
            0.00015,
            np.where(
                is_horiz_wall_corner,
                3.20,
                np.where(
                    is_top_to_wall,
                    0.06,
                    np.where(
                        is_convex_smooth,
                        1.65,
                        np.where(is_convex_corner, 0.20, np.exp(-((ang_deg / 15.0) ** 2))),
                    ),
                ),
            ),
        ).astype(np.float32)
        valid_e = (~prot[f1]) & (~prot[f2])
        ef1, ef2, eaff = f1[valid_e], f2[valid_e], edge_aff[valid_e]
    else:
        ef1 = ef2 = np.zeros(0, dtype=np.int32)
        eaff = np.zeros(0, dtype=np.float32)
        edge_h_med = np.zeros(0, dtype=np.float32)
        is_concave_groove = np.zeros(0, dtype=bool)
        valid_e = np.zeros(0, dtype=bool)

    # Winner-Take-All Best-View MVS on sculpted meshes eliminates multi-view double-ribbon ghosting & cross-view halo fighting
    if n_faces >= 4000:
        obs_w = best_w.copy()
        obs_w[prot] = 0.0
        obs_cost = wta_cost.copy()
        has_obs = obs_w > 1e-6
    else:
        obs_w = tot_w.astype(np.float32)
        obs_w[prot] = 0.0
        obs_cost = np.zeros((n_faces, K), dtype=np.float32)
        has_obs = obs_w > 1e-6
        obs_cost[has_obs] = (tot_cost[has_obs] / tot_w[has_obs, None]).astype(np.float32)

    pal_lab = rgb_to_lab(pal_rgb)
    red_slots = [i for i in range(K) if float(pal_lab[i, 1]) > 35.0 and roles[i] not in ("white", "black")]
    green_slots = [i for i in range(K) if float(pal_lab[i, 1]) < -20.0 and roles[i] not in ("white", "black")]
    gold_slots = [
        i
        for i in range(K)
        if roles[i] not in ("white", "black")
        and float(pal_lab[i, 2]) > 22.0
        and abs(float(pal_lab[i, 1])) < 22.0
        and math.hypot(float(pal_lab[i, 1]), float(pal_lab[i, 2])) >= 26.0
    ]
    black_idx = next((i for i, r in enumerate(roles) if r == "black"), -1)
    white_idx = next((i for i, r in enumerate(roles) if r == "white"), -1)

    if n_faces >= 4000:
        # 1. Ambient-occlusion crevice de-shadowing: must add >= +175 to overcome the ~130-pt `charcoal_dark` gap on pitch-black
        #    2D cast-shadow cracks (mouth corners, hair-over-collar shadows, under-brim creases) while protecting convex eyeballs!
        if black_idx >= 0:
            is_eye_socket = (
                (not x_elongated)
                & (z_norm >= 0.615)
                & (z_norm <= 0.745)
                & (tri_c[:, 1] < center_3d[1] - 8.0)
                & (
                    ((np.abs(tri_c[:, 0] - center_3d[0]) <= 0.11 * float(span[0])) & (h_fine > -0.065))
                    | (h_fine > -0.032)
                )
            )
            ao_crevice = (
                has_obs
                & (~is_eye_socket)
                & (z_norm > 0.24)
                & ((h_fine < -0.065) | ((h_med < -0.18) & (h_fine < -0.015)))
            )
            obs_cost[ao_crevice, black_idx] += 175.0
            if not x_elongated:
                smile_corner_ao = (
                    has_obs
                    & (z_norm >= 0.51)
                    & (z_norm <= 0.638)
                    & (tri_c[:, 1] < center_3d[1])
                    & (np.abs(tri_c[:, 0] - center_3d[0]) > 0.10 * float(span[0]))
                )
                obs_cost[smile_corner_ao, black_idx] += 175.0
                back_upper_zone = has_obs & (z_norm > 0.43) & (tri_c[:, 1] > center_3d[1] + 3.0)
                if np.any(back_upper_zone):
                    raw_back_blk_frac = float((np.argmin(obs_cost[back_upper_zone], axis=1) == black_idx).mean())
                    if raw_back_blk_frac < 0.12:
                        obs_cost[back_upper_zone, black_idx] += 185.0

        # 2. Recessed mouth pocket vs convex protruding lips prior + eye-socket temple rim guard
        head_m = (z_norm >= 0.55) & (z_norm <= 0.78) & has_obs
        if np.any(head_m) and not x_elongated:
            head_dom = int(np.bincount(np.argmin(obs_cost[head_m], axis=1), minlength=K).argmax())
            if red_slots and head_dom not in red_slots:
                lip_convex = (z_norm >= 0.50) & (z_norm <= 0.66) & (fn[:, 1] < -0.25) & ((h_fine > 0.10) | (h_med > 0.18))
                for rs in red_slots:
                    obs_cost[lip_convex, rs] += 34.0
            if gold_slots and head_dom not in gold_slots:
                head_zone = (z_norm >= 0.52) & (z_norm <= 0.80) & has_obs
                for gs in gold_slots:
                    raw_head_gold = float((np.argmin(obs_cost[head_zone], axis=1) == gs).mean()) if np.any(head_zone) else 0.0
                    if raw_head_gold < 0.05:
                        obs_cost[(z_norm >= 0.515) & (z_norm <= 0.82), gs] += 110.0
            if white_idx >= 0 and head_dom != white_idx:
                temple_ridge = (
                    (z_norm >= 0.60)
                    & (z_norm <= 0.76)
                    & (np.abs(tri_c[:, 0] - center_3d[0]) > 0.14 * float(span[0]))
                    & (h_fine > 0.05)
                    & (h_med > 0.10)
                )
                obs_cost[temple_ridge, white_idx] += 36.0

        # 3. Un-anchor 2D bottom-fur-hem vertical overshoot onto upward-flaring smooth conical coat skirts (`fn_z > 0.50`)
        #    and prevent white boot-cuff / hem bleed onto smooth chromatic leg cylinders (`0.145 <= z_norm <= 0.192`).
        torso_m = (z_norm >= 0.26) & (z_norm <= 0.48) & has_obs
        if white_idx >= 0 and (not x_elongated) and np.any(torso_m):
            raw_best = np.argmin(obs_cost, axis=1)
            torso_dom = int(np.bincount(raw_best[torso_m], minlength=K).argmax())
            if torso_dom != white_idx:
                overshot_conical_skirt = (
                    has_obs
                    & (raw_best == white_idx)
                    & (z_norm >= 0.268)
                    & (z_norm <= 0.318)
                    & (fn[:, 2] > 0.50)
                    & (h_med < 0.28)
                    & (h_fine < 0.095)
                    & (tri_c[:, 1] > center_3d[1] - 14.0)
                )
                obs_w[overshot_conical_skirt] = 0.0
            leg_m = (z_norm >= 0.145) & (z_norm <= 0.192) & has_obs
            if np.any(leg_m):
                leg_cnts = np.bincount(raw_best[leg_m], minlength=K)
                leg_dom = int(leg_cnts.argmax())
                if leg_dom not in (white_idx, black_idx) and (float(leg_cnts[leg_dom]) / max(1, int(leg_m.sum()))) >= 0.65:
                    smooth_leg_wall = (z_norm >= 0.145) & (z_norm <= 0.192) & (h_med < 0.30)
                    obs_cost[smooth_leg_wall, white_idx] += 55.0

    cur_c = obs_cost.copy()
    cur_conf = np.minimum(1.0, obs_w / 0.22).astype(np.float32)
    if len(ef1) > 0:
        anchor_w = obs_w * 20.0
        for _ in range(95):
            acc_c = obs_cost * anchor_w[:, None]
            acc_w = anchor_w.copy()
            w12 = eaff * (0.12 + 0.88 * cur_conf[ef2]) * 1.8
            w21 = eaff * (0.12 + 0.88 * cur_conf[ef1]) * 1.8
            np.add.at(acc_c, ef1, cur_c[ef2] * w12[:, None])
            np.add.at(acc_c, ef2, cur_c[ef1] * w21[:, None])
            np.add.at(acc_w, ef1, w12)
            np.add.at(acc_w, ef2, w21)
            ok = (~prot) & (acc_w > 1e-6)
            cur_c[ok] = acc_c[ok] / acc_w[ok, None]
            cur_conf = np.clip(cur_conf + 0.22 * (acc_w > 1e-4).astype(np.float32), 0.0, 1.0)

    labels = np.argmin(cur_c, axis=1).astype(np.int32)
    labels[prot] = 0
    v0, v1, v2 = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    tot_area = max(1e-8, float(areas.sum()))

    if len(ef1) > 0:
        lam_per_face = np.where(obs_w >= 0.12, 16.0, 38.0).astype(np.float32)[:, None]
        for _ in range(16):
            votes = np.zeros((n_faces, K), dtype=np.float32)
            np.add.at(votes, (ef1, labels[ef2]), eaff)
            np.add.at(votes, (ef2, labels[ef1]), eaff)
            v_sum = np.maximum(votes.sum(axis=1, keepdims=True), 1e-6)
            energy = cur_c - lam_per_face * (votes / v_sum)
            nxt = np.argmin(energy, axis=1).astype(np.int32)
            nxt[prot] = 0
            if np.array_equal(nxt, labels):
                break
            labels = nxt

        # Vincent-Soille Multi-Scale 3D Cavity Watershed Superfacet Purification & Groove-Center Snapping
        if n_faces >= 4000:
            front_lbl = np.argmin(front_cost, axis=1)
            central_nose_x = np.abs(tri_c[:, 0] - center_3d[0]) <= 0.11 * float(span[0])
            valid_face_z = np.where(
                front_lbl == black_idx,
                (z_norm >= 0.645) | (central_nose_x & (z_norm >= 0.595)),
                z_norm >= 0.635,
            )
            face_hfine_ok = np.where(central_nose_x, h_fine >= -0.060, h_fine >= -0.032)
            is_front_face_feature = (
                (~prot)
                & valid_face_z
                & (z_norm <= 0.785)
                & face_hfine_ok
                & (x_elongated or (tri_c[:, 1] < center_3d[1] - 6.0))
                & (front_w >= 0.12)
                & np.isin(front_lbl, [i for i in (black_idx, white_idx) if i >= 0])
            )

            is_valley_moat = prot | (valley_score >= 0.28) | (h_med <= -0.15) | (h_fine <= -0.078)
            basin_edge = valid_e & (~is_valley_moat[f1]) & (~is_valley_moat[f2]) & (~is_concave_groove)
            full_adj: list[list[int]] = [[] for _ in range(n_faces)]
            for a_i, b_i in zip(ef1.tolist(), ef2.tolist()):
                full_adj[a_i].append(b_i)
                full_adj[b_i].append(a_i)
            basin_adj: list[list[int]] = [[] for _ in range(n_faces)]
            for a_i, b_i in zip(f1[basin_edge].tolist(), f2[basin_edge].tolist()):
                basin_adj[a_i].append(b_i)
                basin_adj[b_i].append(a_i)

            basin_idx = np.full(n_faces, -1, dtype=np.int32)
            basins: list[np.ndarray] = []
            seeded = prot.copy()

            for s in range(n_faces):
                if is_valley_moat[s] or basin_idx[s] >= 0:
                    continue
                b_id = len(basins)
                comp = [s]
                basin_idx[s] = b_id
                q = deque([s])
                while q:
                    c = q.popleft()
                    for nb in basin_adj[c]:
                        if not is_valley_moat[nb] and basin_idx[nb] < 0:
                            basin_idx[nb] = b_id
                            comp.append(nb)
                            q.append(nb)
                c_arr = np.asarray(comp, dtype=np.int32)
                basins.append(c_arr)
                seeded[c_arr] = True

            n_b = len(basins)
            if n_b > 0:
                b_areas = np.array([float(areas[c].sum()) for c in basins], dtype=np.float64)
                b_hmed = np.array([float(h_med[c].mean()) for c in basins], dtype=np.float64)
                b_z = np.array([float(z_norm[c].mean()) for c in basins], dtype=np.float64)
                b_cent = np.array([tri_c[c].mean(axis=0) for c in basins], dtype=np.float64)
                b_votes = np.zeros((n_b, K), dtype=np.float64)

                for bi, c_arr in enumerate(basins):
                    wv = areas[c_arr] * (0.15 + obs_w[c_arr])
                    b_votes[bi] = np.bincount(labels[c_arr], weights=wv, minlength=K)

                # Connect adjacent protruding trim puffs (`h_med > +0.06`) across shallow internal puff dimples (`h_med > -0.045`)
                shallow_owner = basin_idx.copy()
                sq = deque(np.nonzero(shallow_owner >= 0)[0].tolist())
                dist_sh = np.where(shallow_owner >= 0, 0, 99)
                while sq:
                    cf = sq.popleft()
                    if dist_sh[cf] >= 6:
                        continue
                    for nb in full_adj[cf]:
                        if not prot[nb] and h_med[nb] > -0.085 and shallow_owner[nb] < 0:
                            shallow_owner[nb] = shallow_owner[cf]
                            dist_sh[nb] = dist_sh[cf] + 1
                            sq.append(nb)

                same_band_adj: list[set[int]] = [set() for _ in range(n_b)]
                sh_diff = (
                    valid_e
                    & (shallow_owner[f1] >= 0)
                    & (shallow_owner[f2] >= 0)
                    & (shallow_owner[f1] != shallow_owner[f2])
                    & (edge_h_med > -0.08)
                    & (edge_conc < 0.095)
                )
                max_puff_dist = 0.14 * H_mm
                for b1, b2 in zip(shallow_owner[f1[sh_diff]].tolist(), shallow_owner[f2[sh_diff]].tolist()):
                    if (
                        b_hmed[b1] > 0.06 and b_hmed[b2] > 0.06
                        and b_areas[b1] < 0.035 * tot_area and b_areas[b2] < 0.035 * tot_area
                        and float(np.linalg.norm(b_cent[b1] - b_cent[b2])) < max_puff_dist
                    ):
                        same_band_adj[b1].add(b2)
                        same_band_adj[b2].add(b1)

                b_dom_raw = np.argmax(b_votes, axis=1)
                b_votes_band = b_votes.copy()
                for bi in range(n_b):
                    self_tot = float(b_votes[bi].sum())
                    if self_tot <= 1e-8 or not same_band_adj[bi]:
                        continue
                    if white_idx >= 0 and (b_votes[bi, white_idx] / self_tot) >= 0.36:
                        continue
                    nbs = list(same_band_adj[bi])
                    nb_doms = [int(b_dom_raw[nj]) for nj in nbs]
                    nb_dom_counts = np.bincount(nb_doms, minlength=K)
                    top_nb_c = int(nb_dom_counts.argmax())
                    self_top_frac = float(b_votes[bi, top_nb_c]) / self_tot
                    # Never overwrite a distinct >= 0.20%-area body/belt/thigh basin that has < 15% raw votes for `top_nb_c`!
                    if b_areas[bi] >= 0.0020 * tot_area and self_top_frac < 0.15:
                        continue
                    top_nb_area = sum(float(b_areas[nj]) for nj in nbs if int(b_dom_raw[nj]) == top_nb_c)
                    unanimous_larger_white = (
                        top_nb_c == white_idx
                        and nb_dom_counts[top_nb_c] == len(nbs)
                        and top_nb_area >= 1.25 * float(b_areas[bi])
                    )
                    if nb_dom_counts[top_nb_c] >= 2 or unanimous_larger_white:
                        nb_sum = sum((b_votes[nj] for nj in nbs if int(b_dom_raw[nj]) == top_nb_c), np.zeros(K, dtype=np.float64))
                        nb_tot = float(nb_sum.sum())
                        if nb_tot > 1e-8:
                            blend_k = 0.90 if unanimous_larger_white else 0.65
                            b_votes_band[bi] = b_votes[bi] + blend_k * self_tot * (nb_sum / nb_tot)

                cur_min_c = cur_c.min(axis=1)
                puff_ring_mask = (~prot) & (h_med > 0.25)
                chest_button_bi = -1
                if gold_slots and (not x_elongated):
                    gs0 = gold_slots[0]
                    torso_obs_m = (z_norm >= 0.28) & (z_norm <= 0.48) & has_obs
                    coat_dom = int(np.bincount(labels[torso_obs_m], minlength=K).argmax()) if np.any(torso_obs_m) else -1
                    front_chest_gold = (
                        (front_w >= 0.08)
                        & (front_lbl == gs0)
                        & (z_norm >= 0.26)
                        & (z_norm <= 0.50)
                        & (tri_c[:, 1] < center_3d[1] - 8.0)
                    )
                    # Only snap a single small sculpted chest button boss if no large gold prop (>= 2.5% area, e.g. gift box) already exists on torso!
                    existing_gold_frac = float(areas[(~prot) & (labels == gs0)].sum()) / tot_area
                    if int(front_chest_gold.sum()) >= 12 and existing_gold_frac < 0.025 and coat_dom not in (-1, white_idx, black_idx):
                        y_front_most = float(tri_c[~prot, 1].min()) if np.any(~prot) else float(tri_c[:, 1].min())
                        best_btn_dx = 1e9
                        for cand_bi, cand_arr in enumerate(basins):
                            if not (16 <= len(cand_arr) <= 215 and 0.405 <= b_z[cand_bi] <= 0.460 and b_hmed[cand_bi] > 0.48):
                                continue
                            cx_b, cy_b = float(b_cent[cand_bi, 0]), float(b_cent[cand_bi, 1])
                            # Exclude forward crossed-arm sleeve cuffs (`cy_b < y_front_most + 9 mm`) and require non-white coat boss!
                            if cy_b >= center_3d[1] - 11.0 or cy_b < y_front_most + 9.0:
                                continue
                            dx_b = abs(cx_b - float(center_3d[0]))
                            if dx_b > 0.105 * float(span[0]):
                                continue
                            cand_tot = max(1e-8, float(b_votes[cand_bi].sum()))
                            w_frac_b = (float(b_votes[cand_bi, white_idx]) / cand_tot) if white_idx >= 0 else 0.0
                            blk_frac_b = (float(b_votes[cand_bi, black_idx]) / cand_tot) if black_idx >= 0 else 0.0
                            if w_frac_b < 0.30 and (1.0 - w_frac_b - blk_frac_b) >= 0.65 and dx_b < best_btn_dx:
                                best_btn_dx = dx_b
                                chest_button_bi = cand_bi

                for bi, c_arr in enumerate(basins):
                    b_area = b_areas[bi]
                    if len(c_arr) < 3 or b_area > 0.048 * tot_area:
                        continue
                    n_coherence = float(np.linalg.norm(fn[c_arr].mean(axis=0)))
                    if n_coherence > 0.940 and b_area > 0.0010 * tot_area:
                        continue

                    z_m = b_z[bi]
                    l_cnts = b_votes_band[bi]
                    w_tot = max(1e-8, float(l_cnts.sum()))

                    has_eye_pair = (
                        0.59 <= z_m <= 0.78
                        and white_idx >= 0
                        and black_idx >= 0
                        and float(areas[c_arr][labels[c_arr] == white_idx].sum()) > 0.07 * b_area
                        and float(areas[c_arr][labels[c_arr] == black_idx].sum()) > 0.03 * b_area
                    )
                    if has_eye_pair:
                        continue

                    has_white_here = (white_idx >= 0) and (float(areas[c_arr][labels[c_arr] == white_idx].sum()) >= 0.18 * b_area)
                    if (
                        not x_elongated
                        and not has_white_here
                        and 0.58 <= z_m <= 0.67
                        and black_idx >= 0
                        and float(tri_c[c_arr, 1].mean()) < center_3d[1] - 12.0
                        and abs(float(tri_c[c_arr, 0].mean()) - center_3d[0]) < 13.0
                        and b_hmed[bi] > 0.15
                        and float(areas[c_arr][labels[c_arr] == black_idx].sum()) >= 0.16 * b_area
                    ):
                        labels[c_arr] = black_idx
                        continue

                    # Single verified sculpted 3D front chest button boss (never white collar/cuff puffs!)
                    if bi == chest_button_bi and gold_slots:
                        btn_center = tri_c[c_arr].mean(axis=0)
                        btn_disc = (
                            (~prot)
                            & (np.linalg.norm(tri_c - btn_center[None, :], axis=1) <= 3.4)
                            & (h_med > 0.20)
                            & (labels != white_idx)
                        )
                        labels[c_arr] = gold_slots[0]
                        labels[btn_disc] = gold_slots[0]
                        seeded[btn_disc] = True
                        continue

                    # 360° Protruding White Fur-Ring Azimuthal Consensus: if >= 58% of all protruding puff area (`h_med > 0.25`)
                    # around this exact Z slice (`|z_norm - z_m| <= 0.026`) is already White, purify any small (`< 0.85%` area)
                    # misaligned puff lobe (`b_hmed > 0.30`) connected to a same-ring white puff neighbor!
                    is_ring_white_puff = False
                    if (
                        white_idx >= 0
                        and (not x_elongated)
                        and b_hmed[bi] > 0.30
                        and b_area < 0.0085 * tot_area
                        and any(int(b_dom_raw[nj]) == white_idx and abs(b_z[nj] - z_m) < 0.038 for nj in same_band_adj[bi])
                    ):
                        ring_slice = puff_ring_mask & (np.abs(z_norm - z_m) <= 0.026)
                        ring_area = float(areas[ring_slice].sum())
                        if ring_area > 0.008 * tot_area:
                            ring_w_frac = float(areas[ring_slice & (labels == white_idx)].sum()) / ring_area
                            is_ring_white_puff = ring_w_frac >= 0.58

                    if white_idx >= 0 and (
                        is_ring_white_puff
                        or (b_hmed[bi] > 0.055 and (l_cnts[white_idx] / w_tot) >= 0.36)
                    ):
                        # Do not overwrite adjacent lower-garment/skirt cloth (`z_norm < 0.52`) or smooth leg cylinders
                        # that merged across a soft fillet into a fur puff when MVS + harmonic cost confirms non-white cloth!
                        cur_best_b = np.argmin(cur_c[c_arr], axis=1)
                        not_gold_shadow_b = ~np.isin(cur_best_b, gold_slots) if gold_slots else np.ones(len(c_arr), dtype=bool)
                        strong_garment_obs = (
                            (not is_ring_white_puff)
                            & not_gold_shadow_b
                            & ((h_med[c_arr] < 0.36) | ((fn[c_arr, 2] > 0.48) & (tri_c[c_arr, 1] > center_3d[1] - 10.0)))
                            & (
                                ((z_norm[c_arr] >= 0.25) & (z_norm[c_arr] <= 0.52))
                                | ((z_norm[c_arr] >= 0.14) & (z_norm[c_arr] < 0.25) & (cur_best_b != black_idx))
                            )
                            & (obs_w[c_arr] >= 0.09)
                            & ((cur_c[c_arr, white_idx] - cur_min_c[c_arr]) > 36.0)
                        )
                        editable = c_arr[(~is_front_face_feature[c_arr]) & (~strong_garment_obs)]
                        labels[editable] = white_idx
                        continue

                    if red_slots and green_slots and b_hmed[bi] > 0.18 and b_area < 0.012 * tot_area:
                        best_rs = max(red_slots, key=lambda r_i: float(l_cnts[r_i]))
                        if (l_cnts[best_rs] / w_tot) >= 0.26 and int(l_cnts.argmax()) in green_slots:
                            editable = c_arr[~is_front_face_feature[c_arr]]
                            labels[editable] = best_rs
                            continue

                    dom_l = int(l_cnts.argmax())
                    if (float(l_cnts[dom_l]) / w_tot) >= 0.48:
                        editable = c_arr[~is_front_face_feature[c_arr]]
                        labels[editable] = dom_l

            pq: list[tuple[float, int]] = []
            in_ws = seeded.copy()
            in_ws[is_front_face_feature] = True
            if white_idx >= 0:
                # Preserve narrow smooth garment bands (e.g. lower Red coat skirt sandwiched between a belt and wide fur hem)
                # that fell inside 20-ring `is_valley_moat` despite smooth local curvature (`h_fine > -0.045`) and strong MVS color!
                cur_best_all = np.argmin(cur_c, axis=1)
                not_gold_shadow_all = ~np.isin(cur_best_all, gold_slots) if gold_slots else np.ones(n_faces, dtype=bool)
                confident_moat_garment = (
                    (~prot)
                    & (~in_ws)
                    & not_gold_shadow_all
                    & ((h_med < 0.36) | ((fn[:, 2] > 0.48) & (tri_c[:, 1] > center_3d[1] - 10.0)))
                    & (
                        ((z_norm >= 0.25) & (z_norm <= 0.52))
                        | ((z_norm >= 0.14) & (z_norm < 0.25) & (cur_best_all != black_idx))
                    )
                    & (h_fine > -0.055)
                    & (obs_w >= 0.09)
                    & ((cur_c[:, white_idx] - cur_c.min(axis=1)) > 36.0)
                )
                if np.any(confident_moat_garment):
                    labels[confident_moat_garment] = np.argmin(cur_c[confident_moat_garment], axis=1).astype(np.int32)
                    in_ws[confident_moat_garment] = True
            for fi in np.nonzero(in_ws)[0].tolist():
                for nb in full_adj[fi]:
                    if not in_ws[nb]:
                        heapq.heappush(pq, (float(valley_score[nb]), nb))

            while pq:
                _, cur_f = heapq.heappop(pq)
                if in_ws[cur_f]:
                    continue
                nb_votes = np.zeros(K, dtype=np.float64)
                for nb in full_adj[cur_f]:
                    if in_ws[nb] and not prot[nb]:
                        d_cos = max(0.05, float(np.dot(fn[cur_f], fn[nb])) + 0.5)
                        nb_votes[labels[nb]] += d_cos
                if nb_votes.max() > 0:
                    labels[cur_f] = int(nb_votes.argmax())
                in_ws[cur_f] = True
                for nb in full_adj[cur_f]:
                    if not in_ws[nb]:
                        heapq.heappush(pq, (float(valley_score[nb]), nb))

        # Connected-component despeckle preserving crisp eye pupils, sclera, eyebrows, and nose on front head
        slot_area_frac = np.array([float(areas[(labels == k) & (~prot)].sum()) / tot_area for k in range(K)], dtype=np.float64)
        z_face_lo = z_min + (0.61 if n_faces >= 4000 else 0.54) * H_mm
        adj_lists: list[list[int]] = [[] for _ in range(n_faces)]
        for a_i, b_i in zip(ef1.tolist(), ef2.tolist()):
            adj_lists[a_i].append(b_i)
            adj_lists[b_i].append(a_i)
        visited = prot.copy()
        base_min = max(3, min(75, int(round(n_faces * 0.00095))))
        major_bleed_min = max(base_min, int(round(n_faces * 0.0042))) if n_faces >= 4000 else base_min
        eye_min = max(2, min(8, int(round(n_faces * 0.00011))))
        for s in range(n_faces):
            if visited[s]:
                continue
            ls = int(labels[s])
            comp = [s]
            visited[s] = True
            q = deque([s])
            b_cnt: dict[int, int] = {}
            while q:
                c = q.popleft()
                for nb in adj_lists[c]:
                    if int(labels[nb]) == ls:
                        if not visited[nb]:
                            visited[nb] = True
                            comp.append(nb)
                            q.append(nb)
                    else:
                        nl = int(labels[nb])
                        b_cnt[nl] = b_cnt.get(nl, 0) + 1
            is_face_detail = (
                (ls in (black_idx, white_idx))
                and (float(tri_c[comp, 2].mean()) >= z_face_lo)
                and (x_elongated or float(tri_c[comp, 1].mean()) < center_3d[1] - (5.0 if n_faces >= 4000 else 0.0))
            )
            comp_area = float(areas[comp].sum())
            white_border_frac = b_cnt.get(white_idx, 0) / max(1, sum(b_cnt.values())) if white_idx >= 0 else 0.0
            is_hat_trim_skin_bleed = (
                n_faces >= 4000
                and (not is_face_detail)
                and white_idx >= 0
                and ls != white_idx
                and ls not in (black_idx,)
                and slot_area_frac[ls] >= 0.14
                and (
                    (comp_area < 0.022 * tot_area and float(z_norm[comp].mean()) >= 0.60 and white_border_frac >= 0.65)
                    or (comp_area < 0.012 * tot_area and float(h_med[comp].mean()) > 0.15 and white_border_frac >= 0.66)
                )
            )
            is_centered_chest_button = (
                n_faces >= 4000
                and (ls in gold_slots)
                and slot_area_frac[ls] < 0.04
                and float(h_med[comp].mean()) > 0.40
                and 0.38 <= float(z_norm[comp].mean()) <= 0.49
                and float(tri_c[comp, 1].mean()) < center_3d[1] - 14.0
                and abs(float(tri_c[comp, 0].mean()) - center_3d[0]) <= 0.11 * float(span[0])
                and len(comp) >= max(16, int(round(n_faces * 0.00025)))
            )
            min_tris = (
                eye_min
                if (is_face_detail or is_centered_chest_button)
                else (major_bleed_min if slot_area_frac[ls] >= 0.14 else base_min)
            )
            if (len(comp) < min_tris or is_hat_trim_skin_bleed) and b_cnt:
                best_nb = max(b_cnt.items(), key=lambda kv: kv[1])[0]
                for fi in comp:
                    labels[fi] = best_nb

        # Prune degenerate micro-slots (< 15 triangles on a high-poly sculpt) so an MMU slot is never wasted on stray tris
        if n_faces >= 4000:
            min_slot_tris = max(12, int(round(n_faces * 0.00030)))
            for k_s in range(K):
                m_ks = (~prot) & (labels == k_s)
                cnt_ks = int(m_ks.sum())
                if 0 < cnt_ks < min_slot_tris:
                    alt = cur_c[m_ks].copy()
                    alt[:, k_s] = 1e9
                    labels[m_ks] = np.argmin(alt, axis=1).astype(np.int32)

    used_old = sorted(set(labels[~prot].tolist())) if np.any(~prot) else sorted(set(labels.tolist()))
    if not used_old:
        used_old = [0]
    used_sorted = sorted(used_old, key=lambda oi: float(areas[(labels == oi) & (~prot)].sum()), reverse=True)
    remap = {old_i: new_slot for new_slot, old_i in enumerate(used_sorted, start=1)}

    face_filaments = np.array([remap.get(int(l), 1) for l in labels], dtype=np.int32)
    face_filaments[prot] = 1
    palette = {new_slot: rgb_to_hex(pal_rgb[old_i]) for old_i, new_slot in remap.items()}
    summary = [f"{len(view_paths)}-view auto-paint ({', '.join(ious)})"] + [f"Slot {s} {palette[s]}" for s in sorted(palette)]
    return face_filaments, palette, summary


# ---------------------------------------------------------------------------
# Geometry-Conditioned 3D UV Texture -> Sub-Triangle Contour Split + Exact Graph-Cut (MMU3 / AMS)
# ---------------------------------------------------------------------------


def extract_mesh_uv_texture(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Extract `(src_points [V,3], src_tris [F,3], src_uv [V,2], tex_rgb [H,W,3])` from a UV-textured mesh."""
    vis = getattr(mesh, "visual", None)
    if vis is None or len(mesh.faces) == 0:
        return None
    uv = getattr(vis, "uv", None)
    mat = getattr(vis, "material", None)
    tex_img = None
    if mat is not None:
        tex_img = getattr(mat, "image", None)
        if tex_img is None:
            tex_img = getattr(mat, "baseColorTexture", None)
    if uv is None or len(uv) != len(mesh.vertices) or tex_img is None:
        return None
    arr = np.asarray(tex_img.convert("RGB"), dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] < 8 or arr.shape[1] < 8 or float(arr.std()) <= 5.0:
        return None
    return (
        np.asarray(mesh.vertices, dtype=np.float64).copy(),
        np.asarray(mesh.faces, dtype=np.int32).copy(),
        np.asarray(uv, dtype=np.float64).copy(),
        arr,
    )


class UVSurfaceSampler:
    """Exact closest-triangle barycentric UV bilinear texture sampler from a 3D UV-textured source mesh."""

    def __init__(
        self,
        src_points: np.ndarray,
        src_tris: np.ndarray,
        src_uv: np.ndarray,
        tex_rgb: np.ndarray,
    ) -> None:
        self.src_points = np.asarray(src_points, dtype=np.float64)
        self.src_tris = np.asarray(src_tris, dtype=np.int32)
        self.src_uv = np.asarray(src_uv, dtype=np.float64)
        self.tex_rgb = np.asarray(tex_rgb, dtype=np.float32)

        self.v0 = self.src_points[self.src_tris[:, 0]]
        v1 = self.src_points[self.src_tris[:, 1]]
        v2 = self.src_points[self.src_tris[:, 2]]
        self.e0 = v1 - self.v0
        self.e1 = v2 - self.v0
        self.d00 = np.einsum("ij,ij->i", self.e0, self.e0)
        self.d01 = np.einsum("ij,ij->i", self.e0, self.e1)
        self.d11 = np.einsum("ij,ij->i", self.e1, self.e1)
        denom = self.d00 * self.d11 - self.d01 * self.d01
        safe = np.abs(denom) > 1e-12
        self.inv_denom = np.where(safe, 1.0 / np.where(safe, denom, 1.0), 0.0)

        self.uv0 = self.src_uv[self.src_tris[:, 0]]
        self.uv1 = self.src_uv[self.src_tris[:, 1]]
        self.uv2 = self.src_uv[self.src_tris[:, 2]]
        self.tree = cKDTree((self.v0 + v1 + v2) / 3.0)

    def sample_points(self, query_pts: np.ndarray, k_cand: int = 6) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(query_pts, dtype=np.float64)
        M = len(q)
        if M == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros(0, dtype=np.float32)

        k_eff = min(k_cand, len(self.src_tris))
        _, cand_idx = self.tree.query(q, k=k_eff)
        if k_eff == 1:
            cand_idx = cand_idx[:, None]

        best_d2 = np.full(M, np.inf, dtype=np.float64)
        best_f = np.zeros(M, dtype=np.int32)
        best_w1 = np.zeros(M, dtype=np.float64)
        best_w2 = np.zeros(M, dtype=np.float64)

        for j in range(k_eff):
            fi = cand_idx[:, j]
            diff = q - self.v0[fi]
            d20 = np.einsum("ij,ij->i", diff, self.e0[fi])
            d21 = np.einsum("ij,ij->i", diff, self.e1[fi])
            inv_d = self.inv_denom[fi]
            w1 = np.clip((self.d11[fi] * d20 - self.d01[fi] * d21) * inv_d, 0.0, 1.0)
            w2 = np.clip((self.d00[fi] * d21 - self.d01[fi] * d20) * inv_d, 0.0, 1.0)
            over = (w1 + w2) > 1.0
            if np.any(over):
                s = w1[over] + w2[over]
                w1[over] /= s
                w2[over] /= s
            proj = self.v0[fi] + w1[:, None] * self.e0[fi] + w2[:, None] * self.e1[fi]
            d2 = np.einsum("ij,ij->i", q - proj, q - proj)
            better = d2 < best_d2
            if np.any(better):
                best_d2[better] = d2[better]
                best_f[better] = fi[better]
                best_w1[better] = w1[better]
                best_w2[better] = w2[better]

        best_w0 = 1.0 - best_w1 - best_w2
        uv = (
            best_w0[:, None] * self.uv0[best_f]
            + best_w1[:, None] * self.uv1[best_f]
            + best_w2[:, None] * self.uv2[best_f]
        )
        H, W, _ = self.tex_rgb.shape
        fx = np.clip(np.mod(uv[:, 0], 1.0) * (W - 1), 0.0, W - 1.001)
        fy = np.clip((1.0 - np.mod(uv[:, 1], 1.0)) * (H - 1), 0.0, H - 1.001)
        x0 = np.floor(fx).astype(np.int32)
        y0 = np.floor(fy).astype(np.int32)
        x1 = np.minimum(x0 + 1, W - 1)
        y1 = np.minimum(y0 + 1, H - 1)
        tx = (fx - x0)[:, None].astype(np.float32)
        ty = (fy - y0)[:, None].astype(np.float32)

        c00 = self.tex_rgb[y0, x0]
        c10 = self.tex_rgb[y0, x1]
        c01 = self.tex_rgb[y1, x0]
        c11 = self.tex_rgb[y1, x1]
        rgb = (1.0 - ty) * ((1.0 - tx) * c00 + tx * c10) + ty * ((1.0 - tx) * c01 + tx * c11)
        return rgb.astype(np.float32), np.sqrt(np.maximum(best_d2, 0.0)).astype(np.float32)

    def sample_triangles_7pt(self, points: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v0 = points[tris[:, 0]]
        v1 = points[tris[:, 1]]
        v2 = points[tris[:, 2]]
        bary = np.array(
            [
                [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                [0.72, 0.14, 0.14],
                [0.14, 0.72, 0.14],
                [0.14, 0.14, 0.72],
                [0.46, 0.46, 0.08],
                [0.08, 0.46, 0.46],
                [0.46, 0.08, 0.46],
            ],
            dtype=np.float64,
        )
        q = (
            bary[None, :, 0:1] * v0[:, None, :]
            + bary[None, :, 1:2] * v1[:, None, :]
            + bary[None, :, 2:3] * v2[:, None, :]
        ).reshape(-1, 3)
        rgb_flat, dist_flat = self.sample_points(q, k_cand=6)
        F = len(tris)
        return rgb_flat.reshape(F, 7, 3), dist_flat.reshape(F, 7)[:, 0]


def sample_lowfreq_2d_material_priors(
    points: np.ndarray,
    tris: np.ndarray,
    fn: np.ndarray,
    views_data: dict[str, tuple[np.ndarray, np.ndarray]] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample Z-buffered, low-frequency 2D orthographic priors `(gold_prior, white_prior, dark_brow_prior)` in `[0, 1]`."""
    from scipy import ndimage

    F = len(tris)
    gold_p = np.zeros(F, dtype=np.float32)
    white_p = np.zeros(F, dtype=np.float32)
    dark_p = np.zeros(F, dtype=np.float32)
    if not views_data or F == 0:
        return gold_p, white_p, dark_p

    tri_c = points[tris].mean(axis=1)
    w_sum = np.zeros(F, dtype=np.float32)
    g_acc = np.zeros(F, dtype=np.float32)
    w_acc = np.zeros(F, dtype=np.float32)
    d_acc = np.zeros(F, dtype=np.float32)
    d_w_sum = np.zeros(F, dtype=np.float32)

    candidates_by_key = {
        "front": [(0.0, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))],
        "back": [(180.0, np.array([-1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]))],
        "left": [
            (90.0, np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
            (-90.0, np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])),
        ],
        "right": [
            (-90.0, np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])),
            (90.0, np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
        ],
    }

    for vk, (fg, rgb) in views_data.items():
        if vk not in candidates_by_key or int(fg.sum()) < 64:
            continue
        H, W = fg.shape
        ys, xs = np.nonzero(fg)
        x0, x1 = float(np.percentile(xs, 0.5)), float(np.percentile(xs, 99.5))
        y0, y1 = float(np.percentile(ys, 0.5)), float(np.percentile(ys, 99.5))

        lab = rgb_to_lab(rgb)
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        C = np.hypot(a, b)
        gy_l, gx_l = np.gradient(ndimage.gaussian_filter(L, sigma=0.7))
        grad_l = np.hypot(gx_l, gy_l)
        pure_w_2d = fg & (L > 75.0) & (C < 19.0) & (b < 16.5)
        w_med_2d = fg & (L > 48.0) & (C < 37.0) & (np.abs(a) < 13.0) & ((L > 68.0) | (grad_l < 11.5))
        conn_w_2d = ndimage.binary_propagation(pure_w_2d, mask=w_med_2d) if np.any(pure_w_2d) else np.zeros((H, W), dtype=bool)
        conn_w_2d = ndimage.binary_dilation(conn_w_2d, iterations=3) & fg

        is_red_2d = ndimage.binary_dilation(fg & (a > 22.0), iterations=2)
        is_grn_2d = ndimage.binary_dilation(fg & (a < -22.0), iterations=2)
        raw_gold_2d = fg & (~conn_w_2d) & (b > 20.5) & (np.abs(a) < 17.0) & (L > 44.0) & (L < 90.0) & (~(is_red_2d & is_grn_2d))
        raw_gold_2d = ndimage.binary_opening(raw_gold_2d, iterations=3)
        min_gold_px = max(90, int(round(0.0032 * int(fg.sum()))))
        gl_lbl, n_gl = ndimage.label(raw_gold_2d)
        if n_gl > 0:
            sz_gl = ndimage.sum(raw_gold_2d, gl_lbl, range(1, n_gl + 1))
            keep_gl = [i + 1 for i, s_v in enumerate(sz_gl) if s_v >= min_gold_px]
            raw_gold_2d = np.isin(gl_lbl, keep_gl)
        raw_white_2d = conn_w_2d | (fg & (L > 76.0) & (C < 17.0))
        raw_dark_2d = fg & (~conn_w_2d) & (((L < 36.0) & (C < 19.0)) | ((L < 50.0) & (C < 14.5)))

        sig = max(4.5, 0.009 * max(H, W))
        fg_blur = np.maximum(ndimage.gaussian_filter(fg.astype(np.float32), sigma=sig), 1e-4)
        gold_field = ndimage.gaussian_filter(raw_gold_2d.astype(np.float32), sigma=sig) / fg_blur
        white_field = ndimage.gaussian_filter(raw_white_2d.astype(np.float32), sigma=sig) / fg_blur
        sig_brow = max(2.2, 0.005 * max(H, W))
        dark_field = ndimage.gaussian_filter(raw_dark_2d.astype(np.float32), sigma=sig_brow)

        best_cam = None
        best_score = -1.0
        for _, u_ax, fwd_ax in candidates_by_key[vk]:
            vis = (fn @ fwd_ax) < -0.15
            if not np.any(vis):
                continue
            u_c = tri_c @ u_ax
            v_c = -tri_c[:, 2]
            u0, u1 = float(np.percentile(u_c[vis], 0.5)), float(np.percentile(u_c[vis], 99.5))
            v0, v1 = float(np.percentile(v_c[vis], 0.5)), float(np.percentile(v_c[vis], 99.5))
            px = np.clip(np.rint(0.5 * (x0 + x1) + (u_c - 0.5 * (u0 + u1)) * ((x1 - x0) / max(1e-5, u1 - u0))).astype(np.int32), 0, W - 1)
            py = np.clip(np.rint(0.5 * (y0 + y1) + (v_c - 0.5 * (v0 + v1)) * ((y1 - y0) / max(1e-5, v1 - v0))).astype(np.int32), 0, H - 1)
            sc = float(fg[py[vis], px[vis]].mean())
            if sc > best_score:
                best_score = sc
                best_cam = (u_ax, fwd_ax, px, py, u0, u1, v0, v1)

        if best_cam is None:
            continue
        u_ax, fwd_ax, px, py, u0, u1, v0, v1 = best_cam
        S_z = 256
        sc_uz = ((x1 - x0) / max(1e-5, u1 - u0)) * (S_z / float(W))
        sc_vz = ((y1 - y0) / max(1e-5, v1 - v0)) * (S_z / float(H))
        u_vtx = (0.5 * (x0 + x1)) * (S_z / float(W)) + ((points @ u_ax) - 0.5 * (u0 + u1)) * sc_uz
        v_vtx = (0.5 * (y0 + y1)) * (S_z / float(H)) + (-points[:, 2] - 0.5 * (v0 + v1)) * sc_vz
        d_vtx = points @ fwd_ax
        _, zbuf = _rasterize_faces_and_depth(u_vtx, v_vtx, d_vtx, tris, S_z, S_z)
        px_z = np.clip((px * S_z) // W, 0, S_z - 1)
        py_z = np.clip((py * S_z) // H, 0, S_z - 1)
        depth_c = tri_c @ fwd_ax
        unoccluded = depth_c <= (zbuf[py_z, px_z] + 4.5)

        facing = np.maximum(0.0, -(fn @ fwd_ax)).astype(np.float32)
        wt = np.where(unoccluded & (facing > 0.20), facing ** 2, 0.0)
        if vk == "front":
            wt *= 1.35
        if vk in ("front", "left", "right"):
            d_wt = np.where(unoccluded & (facing > 0.25), facing ** 2 * (1.35 if vk == "front" else 1.0), 0.0).astype(np.float32)
            d_acc += d_wt * dark_field[py, px]
            d_w_sum += d_wt
        g_acc += wt * gold_field[py, px]
        w_acc += wt * white_field[py, px]
        w_sum += wt

    has_w = w_sum > 1e-5
    gold_p[has_w] = g_acc[has_w] / w_sum[has_w]
    white_p[has_w] = w_acc[has_w] / w_sum[has_w]
    has_dw = d_w_sum > 1e-5
    dark_p[has_dw] = d_acc[has_dw] / d_w_sum[has_dw]
    # Diffuse 2D white/gold priors across unseen downward-facing overhangs (e.g. hat brim/collar undersides)
    # above the boot zone along non-concave edges so convex fur rolls keep their material prior without
    # leaking boot-cuff white onto curled black boot toes or across valleys.
    if np.any(~has_w) and np.any(has_w):
        f1_p, f2_p, dots_p, _ = build_face_adjacency(points, tris)
        if len(f1_p) > 0:
            z0_p, z1_p = float(points[:, 2].min()), float(points[:, 2].max())
            zn_p = (tri_c[:, 2] - z0_p) / max(1e-3, z1_p - z0_p)
            above_boots = zn_p >= 0.25
            e_vec_p = tri_c[f2_p] - tri_c[f1_p]
            e_dir_p = e_vec_p / np.maximum(np.linalg.norm(e_vec_p, axis=1, keepdims=True), 1e-9)
            conc_p = np.einsum("ij,ij->i", fn[f1_p] - fn[f2_p], e_dir_p)
            ang_p = np.degrees(np.arccos(np.clip(dots_p, -1.0, 1.0)))
            ok_p = ~(((conc_p > 0.036) & (ang_p >= 5.5)) | (ang_p >= 58.0))
            if np.any(ok_p):
                ef1 = np.concatenate([f1_p[ok_p], f2_p[ok_p]])
                ef2 = np.concatenate([f2_p[ok_p], f1_p[ok_p]])
                known = has_w.copy()
                for _ in range(24):
                    need = (~known[ef1]) & known[ef2] & above_boots[ef1]
                    if not np.any(need):
                        break
                    u, v = ef1[need], ef2[need]
                    cnt = np.zeros(F, dtype=np.float32)
                    w_s = np.zeros(F, dtype=np.float32)
                    g_s = np.zeros(F, dtype=np.float32)
                    np.add.at(cnt, u, 1.0)
                    np.add.at(w_s, u, white_p[v])
                    np.add.at(g_s, u, gold_p[v])
                    upd = cnt > 0.0
                    white_p[upd] = w_s[upd] / cnt[upd]
                    gold_p[upd] = g_s[upd] / cnt[upd]
                    known[upd] = True
    return gold_p, white_p, dark_p


def compute_3d_visibility_trust(
    points: np.ndarray,
    tris: np.ndarray,
    fn: np.ndarray,
) -> np.ndarray:
    """Compute per-triangle 3D baking visibility confidence in `[0.04, 1.0]` across the 5 non-bottom
    Hunyuan3D-Paint cameras (`front`, `left`, `back`, `right`, `top`) plus the flat `Z=0` sole plane.
    """
    F = len(tris)
    if F == 0:
        return np.zeros(0, dtype=np.float32)

    pts = np.asarray(points, dtype=np.float64)
    tr = np.asarray(tris, dtype=np.int32)
    tri_c = pts[tr].mean(axis=1)
    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    span = np.maximum(bmax - bmin, 1e-4)
    diag_mm = float(np.linalg.norm(span))
    z_tol = 0.025 * diag_mm
    zn = (tri_c[:, 2] - float(bmin[2])) / float(span[2])

    # Match the 5 non-bottom Hunyuan3D-Paint camera axes in Z-up space (`front` faces -Y -> fwd = +Y)
    cams = [
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])),   # front
        (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([-1.0, 0.0, 0.0])),  # left
        (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([0.0, -1.0, 0.0])), # back
        (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])),  # right
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0])),   # top
    ]
    S_z = 256
    pad = 8.0
    max_cos = np.zeros(F, dtype=np.float32)

    for u_ax, v_ax, fwd_ax in cams:
        u_v = pts @ u_ax
        v_v = pts @ v_ax
        d_v = pts @ fwd_ax
        u0, u1 = float(u_v.min()), float(u_v.max())
        v0, v1 = float(v_v.min()), float(v_v.max())
        sc = (S_z - 2.0 * pad) / max(1e-5, max(u1 - u0, v1 - v0))
        u_mid, v_mid = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        u_px = S_z * 0.5 + (u_v - u_mid) * sc
        v_px = S_z * 0.5 + (v_v - v_mid) * sc
        _, zbuf = _rasterize_faces_and_depth(u_px, v_px, d_v, tr, S_z, S_z)

        px = np.clip(np.rint(S_z * 0.5 + (tri_c @ u_ax - u_mid) * sc).astype(np.int32), 0, S_z - 1)
        py = np.clip(np.rint(S_z * 0.5 + (tri_c @ v_ax - v_mid) * sc).astype(np.int32), 0, S_z - 1)
        depth_c = tri_c @ fwd_ax
        unoccluded = depth_c <= (zbuf[py, px] + z_tol)
        facing = np.maximum(0.0, -(fn @ fwd_ax)).astype(np.float32)
        vis_cos = np.where(unoccluded, facing, 0.0)
        max_cos = np.maximum(max_cos, vis_cos)

    vis_trust = (np.clip((max_cos - 0.36) / 0.32, 0.04, 1.0) ** 1.8).astype(np.float32)
    flat_sole = (zn <= 0.02) & (fn[:, 2] < -0.8)
    vis_trust[flat_sole] = 1.0
    return vis_trust


def unify_bed_contact_soles(
    points: np.ndarray,
    tris: np.ndarray,
    face_filaments: np.ndarray,
    *,
    protected_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Force each connected flat `Z=0` bed-contact pad (`z_max <= z_min + 0.18 mm, fn_z <= -0.85`)
    to inherit the area-weighted majority filament of its attached lower perimeter wall
    (`0.15 mm < z <= 4.5 mm`, within 3 adjacency hops). Eliminates flat-bottom slice zebra stripes.
    """
    out = np.asarray(face_filaments, dtype=np.int32).copy()
    F = len(tris)
    if F == 0:
        return out
    pts = np.asarray(points, dtype=np.float64)
    tr = np.asarray(tris, dtype=np.int32)
    prot = np.zeros(F, dtype=bool) if protected_mask is None else np.asarray(protected_mask, dtype=bool)

    v0, v1, v2 = pts[tr[:, 0]], pts[tr[:, 1]], pts[tr[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * dbl_area
    fn_z = np.divide(cross[:, 2], np.maximum(dbl_area, 1e-12))

    z_min = float(pts[:, 2].min())
    tri_z_max = pts[tr, 2].max(axis=1)
    tri_cz = pts[tr, 2].mean(axis=1)
    is_flat_sole = (tri_z_max <= z_min + 0.25) & (fn_z <= -0.75) & (~prot)
    if not np.any(is_flat_sole):
        return out
    is_sole_bevel = (tri_z_max <= z_min + 2.2) & (fn_z <= -0.15) & (~prot)

    f1, f2, _, _ = build_face_adjacency(pts, tr)
    if len(f1) == 0:
        return out
    adj: list[list[int]] = [[] for _ in range(F)]
    for a_i, b_i in zip(f1.tolist(), f2.tolist()):
        adj[a_i].append(b_i)
        adj[b_i].append(a_i)

    visited = np.zeros(F, dtype=bool)
    for start in np.nonzero(is_flat_sole)[0].tolist():
        if visited[start]:
            continue
        pad = [start]
        visited[start] = True
        dq = deque([start])
        # Flood-grow from flat Z=0 pad across attached downward-facing lower-sole bevel rim
        while dq:
            u = dq.popleft()
            for nb in adj[u]:
                if not visited[nb] and (is_flat_sole[nb] or is_sole_bevel[nb]):
                    visited[nb] = True
                    pad.append(nb)
                    dq.append(nb)

        # BFS up to 4 adjacency hops from the pad border to gather its vertical boot/base wall above the bevel
        in_pad = set(pad)
        seen_hop = set(pad)
        frontier = list(pad)
        wall_area: dict[int, float] = {}
        for _ in range(4):
            nxt_frontier: list[int] = []
            for u in frontier:
                for nb in adj[u]:
                    if nb in seen_hop:
                        continue
                    seen_hop.add(nb)
                    if (nb not in in_pad) and (not prot[nb]) and (z_min + 1.8 < tri_cz[nb] <= z_min + 9.0) and (fn_z[nb] > -0.20):
                        sl = int(out[nb])
                        wall_area[sl] = wall_area.get(sl, 0.0) + float(areas[nb])
                    if not prot[nb]:
                        nxt_frontier.append(nb)
            frontier = nxt_frontier
            if not frontier:
                break
        if wall_area:
            dom_slot = max(wall_area.items(), key=lambda kv: kv[1])[0]
            out[pad] = dom_slot
    return out


def compute_3d_uv_slot_costs(
    points: np.ndarray,
    tris: np.ndarray,
    fn: np.ndarray,
    samples_7pt: np.ndarray,
    pal_rgb: np.ndarray,
    roles: list[str],
    f1: np.ndarray,
    f2: np.ndarray,
    gold_prior: np.ndarray,
    white_prior: np.ndarray,
    dark_brow_prior: np.ndarray,
    has_2d_priors: bool = True,
    h_fine: np.ndarray | None = None,
    h_med: np.ndarray | None = None,
    vis_trust: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-triangle `[F, K]` costs, `[F, 7]` sample argmins, and calibrated face Lab `[F, 3]`."""
    F = len(tris)
    K = len(pal_rgb)
    w7 = np.array([0.28, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12], dtype=np.float32)

    s_rgb_flat = samples_7pt.reshape(-1, 3)
    s_lab = rgb_to_lab(s_rgb_flat).copy()
    gold_p_s = np.repeat(gold_prior, 7)
    white_p_s = np.repeat(white_prior, 7)
    dark_p_s = np.repeat(dark_brow_prior, 7)

    is_2d_gold_zone = has_2d_priors & (gold_p_s > 0.16) & (gold_p_s > white_p_s * 0.75)
    Ls_raw, as_raw, bs_raw = s_lab[:, 0], s_lab[:, 1], s_lab[:, 2]
    if has_2d_priors:
        w_wb = np.clip((Ls_raw - 42.0) / 36.0, 0.0, 1.0) * np.clip(1.0 - np.abs(as_raw) / 17.0, 0.0, 1.0)
        w_wb = np.where(is_2d_gold_zone, 0.0, w_wb)
        s_lab[:, 1] = as_raw + 1.8 * w_wb
        s_lab[:, 2] = bs_raw - 14.5 * w_wb

    s_lab_7 = s_lab.reshape(F, 7, 3)
    face_lab = np.sum(s_lab_7 * w7[None, :, None], axis=1)
    Lf, af, bf = face_lab[:, 0], face_lab[:, 1], face_lab[:, 2]
    Cf = np.hypot(af, bf)

    adj: list[list[int]] = [[] for _ in range(F)]
    for a_i, b_i in zip(f1.tolist(), f2.tolist()):
        adj[a_i].append(b_i)
        adj[b_i].append(a_i)

    tri_c_f = points[tris].mean(axis=1)
    e_vec_f = tri_c_f[f2] - tri_c_f[f1]
    e_dir_f = e_vec_f / np.maximum(np.linalg.norm(e_vec_f, axis=1, keepdims=True), 1e-9)
    conc_e = np.einsum("ij,ij->i", fn[f1] - fn[f2], e_dir_f) if len(f1) else np.zeros(0, dtype=np.float32)
    dots_e = np.clip(np.einsum("ij,ij->i", fn[f1], fn[f2]), -1.0, 1.0) if len(f1) else np.zeros(0, dtype=np.float32)
    ang_e = np.degrees(np.arccos(dots_e))
    is_groove_e = ((conc_e > 0.036) & (ang_e >= 5.5)) | ((conc_e > -0.005) & (ang_e >= 28.0)) | (ang_e >= 58.0)

    smooth_adj: list[list[int]] = [[] for _ in range(F)]
    for idx_e, (a_i, b_i) in enumerate(zip(f1.tolist(), f2.tolist())):
        if not is_groove_e[idx_e]:
            smooth_adj[a_i].append(b_i)
            smooth_adj[b_i].append(a_i)

    f_lab_raw = np.sum(rgb_to_lab(s_rgb_flat).reshape(F, 7, 3) * w7[None, :, None], axis=1)
    Lf_raw, af_raw, bf_raw = f_lab_raw[:, 0], f_lab_raw[:, 1], f_lab_raw[:, 2]
    Cf_raw = np.hypot(af_raw, bf_raw)

    not_gold_zone_f = (not has_2d_priors) | (gold_prior <= 0.08) | (white_prior >= gold_prior * 1.45)
    pure_white_seed = not_gold_zone_f & (Lf > 75.0) & (Cf < 14.5) & (np.abs(af) < 7.5)
    if has_2d_priors:
        pure_white_seed = pure_white_seed & (white_prior >= 0.15)
    white_medium = not_gold_zone_f & (Lf_raw > 45.0) & (Cf_raw < 35.0) & (np.abs(af_raw) < 11.5)
    conn_white = np.zeros(F, dtype=bool)
    if np.any(pure_white_seed):
        seeds = np.nonzero(pure_white_seed)[0]
        conn_white[seeds] = True
        q = deque(seeds.tolist())
        while q:
            cur = q.popleft()
            for nb in smooth_adj[cur]:
                if not conn_white[nb] and white_medium[nb]:
                    conn_white[nb] = True
                    q.append(nb)

    Ls, as_, bs = s_lab[:, 0], s_lab[:, 1], s_lab[:, 2]
    Cs = np.hypot(as_, bs)
    conn_w_s = np.repeat(conn_white, 7)

    Rs, Gs, Bs = s_rgb_flat[:, 0], s_rgb_flat[:, 1], s_rgb_flat[:, 2]
    gb_max = np.maximum(Gs, Bs)
    is_dark_burgundy = (Rs >= 18.0) & ((Rs - gb_max) >= 13.0) & (Rs >= 1.95 * np.maximum(gb_max, 1.0))
    rb_max = np.maximum(Rs, Bs)
    is_dark_forest_green = (Gs >= 14.0) & ((Gs - rb_max) >= 7.5) & (Gs >= 1.92 * np.maximum(rb_max, 1.0))

    z0, z1 = float(points[:, 2].min()), float(points[:, 2].max())
    zn_s = np.repeat((tri_c_f[:, 2] - z0) / max(1e-3, z1 - z0), 7)
    fn_y_s = np.repeat(fn[:, 1], 7)
    fn_z_s = np.repeat(fn[:, 2], 7)
    hf_s = np.repeat(h_fine, 7) if h_fine is not None else np.zeros_like(zn_s)
    hm_rep = np.repeat(h_med, 7) if h_med is not None else np.zeros_like(zn_s)
    g_rb_ratio = Gs / np.maximum(rb_max, 1.0)
    vis_s = np.repeat(vis_trust, 7) if vis_trust is not None else np.ones_like(zn_s)

    is_brow_arch_s = (
        has_2d_priors
        & ((zn_s >= 0.688) | ((zn_s >= 0.666) & (hf_s > 0.025)))
        & (zn_s <= 0.77)
        & (fn_y_s < -0.14)
        & (fn_z_s > -0.42)
        & (dark_p_s >= 0.20)
        & (Ls < 49.0)
        & (~conn_w_s)
        & (~is_dark_burgundy)
        & ((~is_dark_forest_green) | ((dark_p_s >= 0.42) & (Cs < 42.0)))
    )
    is_protruding_charcoal_face_s = (
        (zn_s >= 0.60)
        & (zn_s <= 0.76)
        & (fn_y_s < -0.12)
        & (fn_z_s > -0.55)
        & ((hf_s > 0.045) | (hm_rep > 0.18))
        & (Ls < 48.0)
        & (Cs < 26.5)
        & (g_rb_ratio < 1.62)
        & (~conn_w_s)
        & (~is_dark_burgundy)
    )
    is_facial_dark_s = is_brow_arch_s | is_protruding_charcoal_face_s

    in_waist_belt_s = (zn_s >= 0.26) & (zn_s <= 0.37) & (Cs < 12.0) & (np.abs(fn_z_s) < 0.45)
    is_overhang_unseen = (zn_s > 0.14) & ((vis_s < 0.30) | (fn_z_s < -0.32)) & (~in_waist_belt_s) & (~is_facial_dark_s)

    # Concave ambient-occlusion shadow creases (recessed grooves tucked between two lit colors) should NOT turn black
    is_concave_ao_crease_s = (
        (hf_s < -0.025)
        & (hm_rep < -0.04)
        & (vis_s < 0.78)
        & (~is_facial_dark_s)
        & (~in_waist_belt_s)
    )
    jet_black_s = (Ls < 18.0) & (Cs < 20.0) & (~is_dark_burgundy) & (~is_dark_forest_green) & (~is_concave_ao_crease_s)
    charcoal_s = (
        ((~conn_w_s) & (~is_dark_burgundy) & (~is_dark_forest_green) & (~is_overhang_unseen) & (~is_concave_ao_crease_s) & (Ls < 23.5) & (as_ < 13.0) & (as_ > -26.0))
        | is_facial_dark_s
    )
    black_boost_s = (jet_black_s | charcoal_s) & (~is_overhang_unseen)

    pal_lab = rgb_to_lab(pal_rgb)
    s_costs = np.zeros((len(Ls), K), dtype=np.float32)
    gold_slots: list[int] = []

    for k in range(K):
        Lk, ak, bk = float(pal_lab[k, 0]), float(pal_lab[k, 1]), float(pal_lab[k, 2])
        Ck = math.hypot(ak, bk)
        role = roles[k]
        if role == "black":
            c = Ls * 1.15 + np.maximum(0.0, Cs - 14.0) * 2.3
            c = np.where((Ls > 42.0) & (~is_facial_dark_s), c + 95.0, c)
            c = np.where(is_dark_burgundy | (as_ >= 14.0), c + 95.0, c)
            c = np.where(is_dark_forest_green & (~is_facial_dark_s), c + 90.0, c)
            c = np.where((Cs > 31.0) & (~is_facial_dark_s), c + 90.0, c)
            c = np.where(conn_w_s, c + 95.0, c)
            c = np.where(is_overhang_unseen, c + 52.0 * (1.0 - vis_s), c)
            c = np.where(is_concave_ao_crease_s, c + 36.0, c)
            if has_2d_priors:
                c = np.where(gold_p_s > 0.10, c + 78.0, c)
                c = np.where(black_boost_s & (gold_p_s <= 0.10), np.minimum(c * 0.25, 6.0), c)
            else:
                c = np.where(black_boost_s, np.minimum(c * 0.25, 6.0), c)
            s_costs[:, k] = c.astype(np.float32)
        elif role == "white":
            c = np.abs(90.0 - Ls) * 0.48 + np.maximum(0.0, Cs - 8.0) * 2.25 + np.maximum(0.0, np.abs(as_) - 6.5) * 2.5
            c = np.where((Ls < 48.0) | (Cs > 20.0) | (np.abs(as_) > 12.0) | black_boost_s | is_dark_burgundy, c + 95.0, c)
            c = np.where(is_dark_forest_green, c + 90.0, c)
            if has_2d_priors:
                c = np.where((~conn_w_s) & (gold_p_s > 0.06), c + 68.0, c)
                c = np.where((~conn_w_s) & (white_p_s < 0.10), c + 72.0, c)
                is_white_trim_underside = (
                    (zn_s > 0.35)
                    & (fn_z_s < -0.45)
                    & (white_p_s > 0.55)
                    & (Ls > 38.0)
                    & (~black_boost_s)
                    & (~is_dark_burgundy)
                )
                c = np.where(is_white_trim_underside, np.minimum(c, 16.0), c)
            c = np.where(conn_w_s, np.minimum(c * 0.24, 7.5), c)
            s_costs[:, k] = c.astype(np.float32)
        else:
            is_gold = (bk > 18.0) and (abs(ak) < 22.0) and (Ck >= 22.0)
            is_red_slot = (ak > 28.0) and (not is_gold)
            is_green_slot = (ak < -18.0) and (not is_gold)
            if is_gold:
                gold_slots.append(k)
            ux_k, uy_k = ak / max(Ck, 1e-4), bk / max(Ck, 1e-4)
            ux, uy = as_ / np.maximum(Cs, 5.0), bs / np.maximum(Cs, 5.0)
            hue_cos = ux * ux_k + uy * uy_k
            hue_pen = (1.0 - hue_cos) * 64.0
            scale_c = np.clip(Cs / max(Ck, 14.0), 0.25, 1.15)
            ab_dist = np.hypot(as_ - ak * scale_c, bs - bk * scale_c) * 0.48
            l_diff = Ls - Lk
            if is_red_slot:
                dark_floor_pen = np.zeros_like(Ls)
            elif is_green_slot:
                dark_floor_pen = np.where(is_dark_forest_green, 0.0, np.maximum(0.0, 21.0 - Ls) * 2.2)
            else:
                dark_floor_pen = np.maximum(0.0, 21.0 - Ls) * 2.2
            l_dist = np.where(l_diff < 0.0, (-l_diff) * 0.08, l_diff * 0.22) + dark_floor_pen
            min_c_req = 13.0 if is_gold else (min(26.5, Ck * 0.34) if Ck >= 55.0 else min(13.5, Ck * 0.32))
            low_c_pen = np.maximum(0.0, min_c_req - Cs) * (2.6 if is_gold else 3.8)
            if is_red_slot:
                low_c_pen = np.where(is_dark_burgundy, 0.0, low_c_pen)
            if is_green_slot:
                low_c_pen = np.where(is_dark_forest_green, 0.0, low_c_pen)
            c = hue_pen + ab_dist + l_dist + low_c_pen
            if is_red_slot:
                c = np.where(is_dark_burgundy, np.minimum(c, 12.0), c)
            if is_green_slot:
                c = np.where(is_dark_forest_green, np.minimum(c, 12.0), c)
            c = np.where(black_boost_s, c + 78.0, c)
            if is_gold:
                c = np.where(conn_w_s | is_dark_burgundy | is_dark_forest_green, c + 95.0, c)
                if has_2d_priors:
                    c = np.where(gold_p_s < 0.10, c + 95.0, c)
                    c = np.where(is_2d_gold_zone & (np.abs(as_raw) < 11.5) & (bs_raw > 12.0) & (Ls_raw > 42.0), c * 0.38, c)
            s_costs[:, k] = c.astype(np.float32)

    s_costs_7 = s_costs.reshape(F, 7, K)
    face_costs = np.sum(s_costs_7 * w7[None, :, None], axis=1)

    if gold_slots and has_2d_priors:
        lbl0 = np.argmin(face_costs, axis=1)
        for gs in gold_slots:
            raw_g = (lbl0 == gs) & (gold_prior >= 0.12)
            vis_g = np.zeros(F, dtype=bool)
            true_gold_seeds: list[int] = []
            for start in np.nonzero(raw_g)[0].tolist():
                if vis_g[start]:
                    continue
                comp = [start]
                vis_g[start] = True
                dq = deque([start])
                while dq:
                    u = dq.popleft()
                    for nb in adj[u]:
                        if not vis_g[nb] and raw_g[nb]:
                            vis_g[nb] = True
                            comp.append(nb)
                            dq.append(nb)
                if len(comp) >= 30:
                    true_gold_seeds.extend(comp)
            if not true_gold_seeds:
                face_costs[:, gs] += 120.0
                s_costs_7[:, :, gs] += 120.0
            else:
                allow_g = np.zeros(F, dtype=bool)
                allow_g[true_gold_seeds] = True
                for _ in range(3):
                    nxt = allow_g.copy()
                    nxt[f1] |= allow_g[f2]
                    nxt[f2] |= allow_g[f1]
                    allow_g = nxt & (lbl0 == gs)
                face_costs[~allow_g, gs] += 95.0
                s_costs_7[~allow_g, :, gs] += 95.0

    sample_lbls = np.argmin(s_costs_7, axis=-1).astype(np.int32)
    return face_costs.astype(np.float32), sample_lbls, face_lab.astype(np.float32)


def alpha_expansion_graph_cut(
    data_cost: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    edge_weight: np.ndarray,
    *,
    init_labels: np.ndarray | None = None,
    protected_mask: np.ndarray | None = None,
    max_sweeps: int = 3,
) -> np.ndarray:
    """Exact Boykov-Veksler-Zabih multi-label alpha-expansion Graph-Cut via `scipy.sparse.csgraph.maximum_flow`."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow

    F, K = data_cost.shape
    if F == 0 or K <= 1:
        return np.zeros(F, dtype=np.int32)
    prot = np.zeros(F, dtype=bool) if protected_mask is None else np.asarray(protected_mask, dtype=bool)
    labels = (
        np.argmin(data_cost, axis=1).astype(np.int32)
        if init_labels is None
        else np.asarray(init_labels, dtype=np.int32).copy()
    )
    labels[prot] = 0
    if len(f1) == 0:
        return labels

    scale = 24.0
    D_int = np.clip(np.rint(np.maximum(0.0, data_cost) * scale), 0, 500_000).astype(np.int32)
    W_int = np.clip(np.rint(np.maximum(0.0, edge_weight) * scale), 0, 500_000).astype(np.int32)
    valid_e = (~prot[f1]) & (~prot[f2]) & (W_int > 0)
    if not np.any(valid_e):
        return labels
    ef1 = f1[valid_e].astype(np.int32)
    ef2 = f2[valid_e].astype(np.int32)
    ew = W_int[valid_e]
    INF_CAP = np.int32(15_000_000)

    def _energy(lbl: np.ndarray) -> int:
        u_cost = int(D_int[np.arange(F)[~prot], lbl[~prot]].sum(dtype=np.int64))
        p_cost = int(ew[lbl[ef1] != lbl[ef2]].sum(dtype=np.int64))
        return u_cost + p_cost

    cur_e = _energy(labels)
    for _ in range(max_sweeps):
        changed_any = False
        for alpha in range(K):
            is_alpha = labels == alpha
            lock_S = (is_alpha & (~prot)) | (prot & (alpha == 0))
            lock_T = prot & (alpha != 0)
            var_m = (~lock_S) & (~lock_T)
            if not np.any(var_m):
                continue

            lp, lq = labels[ef1], labels[ef2]
            case_c = (lp != lq) & (lp != alpha) & (lq != alpha)
            case_ab = ~case_c
            n_aux = int(case_c.sum())
            src = F + n_aux
            sink = src + 1
            n_nodes = sink + 1

            s_nodes = np.nonzero(lock_S)[0].astype(np.int32)
            t_nodes = np.nonzero(lock_T)[0].astype(np.int32)
            v_nodes = np.nonzero(var_m)[0].astype(np.int32)
            ab_p, ab_q, ab_w = ef1[case_ab], ef2[case_ab], ew[case_ab]
            c_p, c_q, c_w = ef1[case_c], ef2[case_c], ew[case_c]
            aux_ids = np.arange(F, F + n_aux, dtype=np.int32)

            rows = np.concatenate([
                np.full(len(s_nodes), src, dtype=np.int32),
                t_nodes,
                np.full(len(v_nodes), src, dtype=np.int32),
                v_nodes,
                ab_p, ab_q,
                np.full(n_aux, src, dtype=np.int32),
                aux_ids, aux_ids,
            ])
            cols = np.concatenate([
                s_nodes,
                np.full(len(t_nodes), sink, dtype=np.int32),
                v_nodes,
                np.full(len(v_nodes), sink, dtype=np.int32),
                ab_q, ab_p,
                aux_ids,
                c_p, c_q,
            ])
            caps = np.concatenate([
                np.full(len(s_nodes), INF_CAP, dtype=np.int32),
                np.full(len(t_nodes), INF_CAP, dtype=np.int32),
                D_int[v_nodes, labels[v_nodes]],
                D_int[v_nodes, alpha],
                ab_w, ab_w,
                c_w, c_w, c_w,
            ])
            nz = caps > 0
            graph = csr_matrix((caps[nz], (rows[nz], cols[nz])), shape=(n_nodes, n_nodes), dtype=np.int32)
            flow_res = maximum_flow(graph, src, sink)
            reach = breadth_first_order(graph - flow_res.flow, src, directed=True, return_predecessors=False)
            in_S = np.zeros(n_nodes, dtype=bool)
            in_S[reach] = True

            cand = labels.copy()
            cand[in_S[:F] & (~prot)] = alpha
            cand[prot] = 0
            new_e = _energy(cand)
            if new_e < cur_e:
                labels = cand
                cur_e = new_e
                changed_any = True
        if not changed_any:
            break
    return labels


def auto_paint_sculpt_from_baked_uv(
    points: np.ndarray,
    tris: np.ndarray,
    src_points: np.ndarray,
    src_tris: np.ndarray,
    src_uv: np.ndarray,
    tex_rgb: np.ndarray,
    *,
    concept_image_path=None,
    extra_view_paths: dict | None = None,
    max_colors: int = 5,
    protected_mask: np.ndarray | None = None,
    subdivide_passes: int = 2,
    fair_iters: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, str], list[str]]:
    """Segment a geometry-conditioned 3D baked UV texture (`Hunyuan3D-Paint` / external UV `.glb`) into
    razor-sharp, watertight MMU3/AMS filament regions via:
      1. Concept-anchored palette discovery + Z-buffered low-frequency 2D material disambiguation,
      2. Adaptive 2-pass sub-triangle conformal splitting along UV color contours,
      3. Exact global alpha-expansion Graph-Cut (`scipy.sparse.csgraph.maximum_flow`),
      4. Morphological gap/specular-glint absorption + tangential boundary-loop Laplacian curve fairing.
    """
    from pathlib import Path

    pts = np.asarray(points, dtype=np.float64).copy()
    tr = np.asarray(tris, dtype=np.int32).copy()
    k_max = max(2, min(8, int(max_colors)))
    prot = np.zeros(len(tr), dtype=bool) if protected_mask is None else np.asarray(protected_mask, dtype=bool).copy()

    views_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if concept_image_path is not None and Path(concept_image_path).is_file():
        views_data["front"] = _extract_autopaint_view_fg(Path(concept_image_path))
        for vk in ("back", "left", "right"):
            vp = (extra_view_paths or {}).get(vk)
            if vp is not None and Path(vp).is_file():
                views_data[vk] = _extract_autopaint_view_fg(Path(vp))

    sampler = UVSurfaceSampler(src_points, src_tris, src_uv, tex_rgb)
    has_2d = len(views_data) > 0
    if has_2d:
        pal_rgb, roles = _discover_multiview_filament_palette(views_data, max_colors=k_max)
    else:
        s7_init, _ = sampler.sample_triangles_7pt(pts, tr)
        _, pal_dict, _ = quantize_face_colors_to_filaments(
            pts, tr, s7_init[:, 0, :], max_colors=k_max, protected_mask=prot
        )
        slots_sorted = sorted(pal_dict)
        pal_rgb = np.stack([hex_to_rgb(pal_dict[s]) for s in slots_sorted], axis=0)
        pal_lab_tmp = rgb_to_lab(pal_rgb)
        roles = []
        for lk, ak, bk in pal_lab_tmp:
            ck = math.hypot(float(ak), float(bk))
            if lk < 24.0 and ck < 16.0:
                roles.append("black")
            elif lk > 80.0 and ck < 16.0:
                roles.append("white")
            else:
                roles.append("chroma")

    if len(pal_rgb) <= 1:
        hx = rgb_to_hex(pal_rgb[0]) if len(pal_rgb) == 1 else "#527292"
        return pts, tr, np.ones(len(tr), dtype=np.int32), {1: hx}, [f"Slot 1 {hx}"]

    white_role_idx = next((i for i, r in enumerate(roles) if r == "white"), -1)
    black_role_idx = next((i for i, r in enumerate(roles) if r == "black"), -1)

    # Light adaptive UV-contour refinement ONLY on coarse straddling triangles (leaves exact Marching-Triangles
    # isocontour cutting to produce razor-sharp vector borders without bloated 4x micro-triangles!)
    eff_passes = min(1, max(0, int(subdivide_passes))) if len(tr) < 140_000 else 0
    for sub_pass in range(eff_passes):
        f1_s, f2_s, _, fn_s = build_face_adjacency(pts, tr)
        gp_s, wp_s, dp_s = sample_lowfreq_2d_material_priors(pts, tr, fn_s, views_data) if has_2d else (
            np.zeros(len(tr), dtype=np.float32),
            np.zeros(len(tr), dtype=np.float32),
            np.zeros(len(tr), dtype=np.float32),
        )
        s7, dist_mm_s = sampler.sample_triangles_7pt(pts, tr)
        hf_s, hm_s, _, _, _ = _compute_3d_surface_relief(pts, tr, f1_s, f2_s, fn_s)
        vt_s = compute_3d_visibility_trust(pts, tr, fn_s)
        fc_s, s_lbls, _ = compute_3d_uv_slot_costs(
            pts, tr, fn_s, s7, pal_rgb, roles, f1_s, f2_s, gp_s, wp_s, dp_s, has_2d_priors=has_2d, h_fine=hf_s, h_med=hm_s, vis_trust=vt_s
        )
        f_lbl = np.argmin(fc_s, axis=1)
        near_skin_s = (~prot) & (dist_mm_s <= 1.2)
        v0s, v1s, v2s = pts[tr[:, 0]], pts[tr[:, 1]], pts[tr[:, 2]]
        ar_s = 0.5 * np.linalg.norm(np.cross(v1s - v0s, v2s - v0s), axis=1)
        med_ar_s = max(1e-4, float(np.median(ar_s)))
        internal_straddle = near_skin_s & np.any(s_lbls != s_lbls[:, 0:1], axis=1) & (ar_s >= 0.45 * med_ar_s)
        if not np.any(internal_straddle) or len(tr) > 180_000:
            break

        def _pick_uv(e_keys: np.ndarray, mask=internal_straddle) -> set[int]:
            return set(e_keys[mask].reshape(-1).tolist())

        pts, tr, _, parents = _conformal_subdivide_edges(pts, tr, f_lbl, _pick_uv)
        prot = prot[parents]

    # Final exact alpha-expansion Graph-Cut on the UV-contour-refined mesh
    f1, f2, dots, fn = build_face_adjacency(pts, tr)
    gp, wp, dp = sample_lowfreq_2d_material_priors(pts, tr, fn, views_data) if has_2d else (
        np.zeros(len(tr), dtype=np.float32),
        np.zeros(len(tr), dtype=np.float32),
        np.zeros(len(tr), dtype=np.float32),
    )
    s7_final, dist_mm_final = sampler.sample_triangles_7pt(pts, tr)
    prot_eff = prot & (dist_mm_final > 0.65)
    h_fine_final, h_med_final, _, _, _ = _compute_3d_surface_relief(pts, tr, f1, f2, fn)
    vis_trust = compute_3d_visibility_trust(pts, tr, fn)
    face_costs, _, face_lab_cal = compute_3d_uv_slot_costs(
        pts, tr, fn, s7_final, pal_rgb, roles, f1, f2, gp, wp, dp, has_2d_priors=has_2d, h_fine=h_fine_final, h_med=h_med_final, vis_trust=vis_trust
    )

    v0, v1, v2 = pts[tr[:, 0]], pts[tr[:, 1]], pts[tr[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    med_area = max(1e-5, float(np.median(areas)))
    area_factor = np.clip(areas / med_area, 0.15, 4.0).astype(np.float32)
    weighted_data = face_costs * area_factor[:, None] * vis_trust[:, None]

    if len(f1) > 0:
        tri_c = pts[tr].mean(axis=1)
        e_vec = tri_c[f2] - tri_c[f1]
        e_dist = np.maximum(np.linalg.norm(e_vec, axis=1), 1e-6)
        e_dir = e_vec / e_dist[:, None]
        concavity = np.einsum("ij,ij->i", fn[f1] - fn[f2], e_dir)
        ang_deg = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
        d_lab = np.linalg.norm(face_lab_cal[f1] - face_lab_cal[f2], axis=1)
        contrast_factor = np.clip(0.14 + 0.86 * np.exp(-((d_lab / 32.0) ** 2)), 0.14, 1.0)
        low_vis_edge = np.minimum(vis_trust[f1], vis_trust[f2]) < 0.35
        contrast_factor = np.where(low_vis_edge, 1.0, contrast_factor)
        groove_factor = np.where(
            (concavity > 0.036) & (ang_deg >= 5.0),
            0.07,
            np.where(((concavity > -0.005) & (ang_deg >= 25.0)) | (ang_deg >= 58.0), 0.16, 1.0),
        )
        med_elen = max(1e-4, float(np.median(e_dist)))
        len_factor = np.clip(e_dist / med_elen, 0.25, 2.8)
        edge_w = (18.0 * len_factor * groove_factor * contrast_factor).astype(np.float32)
    else:
        edge_w = np.zeros(0, dtype=np.float32)

    labels = alpha_expansion_graph_cut(weighted_data, f1, f2, edge_w, protected_mask=prot_eff, max_sweeps=3)

    # Morphological gap/speckle cleanup + specular highlight glint absorption + low-visibility stray island removal
    if len(f1) > 0:
        adj_full: list[list[int]] = [[] for _ in range(len(tr))]
        for a_i, b_i in zip(f1.tolist(), f2.tolist()):
            if not prot_eff[a_i] and not prot_eff[b_i]:
                adj_full[a_i].append(b_i)
                adj_full[b_i].append(a_i)
        visited = prot_eff.copy()
        tri_c_all = pts[tr].mean(axis=1)
        z0_all, z1_all = float(pts[:, 2].min()), float(pts[:, 2].max())
        zn_all = (tri_c_all[:, 2] - z0_all) / max(1e-3, z1_all - z0_all)
        tot_area = max(1e-5, float(areas[~prot_eff].sum()))
        min_speck_area = max(9.5, min(28.0, tot_area * 0.00050))
        max_glint_area = max(24.0, min(65.0, tot_area * 0.0012))
        max_shadow_crease_area = max(32.0, min(55.0, tot_area * 0.0010))
        max_seam_sliver_area = max(22.0, min(42.0, tot_area * 0.00075))
        max_lowvis_island = max(28.0, min(60.0, tot_area * 0.0020))
        for s in range(len(tr)):
            if visited[s]:
                continue
            ls = int(labels[s])
            comp = [s]
            visited[s] = True
            dq = deque([s])
            b_cnt: dict[int, int] = {}
            while dq:
                u = dq.popleft()
                for nb in adj_full[u]:
                    if int(labels[nb]) == ls:
                        if not visited[nb]:
                            visited[nb] = True
                            comp.append(nb)
                            dq.append(nb)
                    else:
                        nl = int(labels[nb])
                        b_cnt[nl] = b_cnt.get(nl, 0) + 1
            if not b_cnt:
                continue
            comp_area = float(areas[comp].sum())
            # 1. Small white/light specular glints or silhouette background-rim bleed surrounded by 1 color (never eyes!)
            is_white_glint = (
                (ls == white_role_idx)
                and (comp_area < max_glint_area)
                and ((len(b_cnt) == 1) or (black_role_idx in b_cnt and comp_area < 18.0))
            )
            is_spec_white_stray = (
                has_2d
                and (ls == white_role_idx)
                and (comp_area < min(320.0, tot_area * 0.0085))
                and (float(wp[comp].mean()) < 0.14)
            )
            is_boot_white_glint = (
                (ls == white_role_idx)
                and (black_role_idx >= 0)
                and (black_role_idx in b_cnt)
                and (float(zn_all[comp].mean()) < 0.24)
                and (comp_area < min(240.0, tot_area * 0.0070))
                and (b_cnt[black_role_idx] >= 0.35 * sum(b_cnt.values()))
            )
            # 2. Small dark ambient-occlusion shadow slivers wedged in concave creases between 2+ non-black materials
            #    (never affects convex protruding noses/buttons or large eyebrows/belts/boots!)
            is_black_ao_crease = (
                (ls == black_role_idx)
                and (comp_area < max_shadow_crease_area)
                and (len(b_cnt) >= 2)
                and ((float(h_med_final[comp].mean()) <= 0.08) or (float(vis_trust[comp].mean()) < 0.72))
            )
            # 3. Tiny chromatic boundary-mix slivers wedged between 2+ other colors (anti-aliased UV edge bleed)
            is_seam_mix_sliver = (
                (comp_area < max_seam_sliver_area)
                and (len(b_cnt) >= 2)
                and (ls != black_role_idx)
            )
            is_lowvis_stray = (comp_area < max_lowvis_island) and (float(vis_trust[comp].mean()) < 0.45)
            if (
                comp_area < min_speck_area
                or is_white_glint
                or is_spec_white_stray
                or is_boot_white_glint
                or is_black_ao_crease
                or is_seam_mix_sliver
                or is_lowvis_stray
            ):
                if (is_white_glint or is_spec_white_stray or is_boot_white_glint) and (black_role_idx in b_cnt):
                    best_nb = black_role_idx
                else:
                    best_nb = max(b_cnt.items(), key=lambda kv: kv[1])[0]
                labels[comp] = best_nb

    used_old = sorted(set(labels[~prot_eff].tolist())) if np.any(~prot_eff) else sorted(set(labels.tolist()))
    if not used_old:
        used_old = [0]
    used_sorted = sorted(used_old, key=lambda oi: float(areas[(labels == oi) & (~prot_eff)].sum()), reverse=True)
    remap = {old_i: new_slot for new_slot, old_i in enumerate(used_sorted, start=1)}
    face_fils = np.array([remap.get(int(l), 1) for l in labels], dtype=np.int32)
    face_fils[prot_eff] = 1
    palette = {new_slot: rgb_to_hex(pal_rgb[old_i]) for old_i, new_slot in remap.items()}

    # Convert continuous UV `face_costs` into soft probabilities ordered by active slots for sub-triangle contour accuracy
    if fair_iters > 0 and len(used_sorted) > 1:
        sub_costs = face_costs[:, used_sorted].astype(np.float64)
        c_min = sub_costs.min(axis=1, keepdims=True)
        soft_p = np.exp(-np.clip((sub_costs - c_min) / 14.0, 0.0, 30.0))
        soft_p /= np.maximum(soft_p.sum(axis=1, keepdims=True), 1e-12)
        c_pts, c_tris, c_fils = cut_color_contours_watertight(
            pts,
            tr,
            face_fils,
            soft_face_probs=soft_p,
            slot_order=list(range(1, len(used_sorted) + 1)),
            protected_mask=prot_eff,
            smooth_iters=3,
            edge_fair_iters=max(8, int(fair_iters)),
        )
        if trimesh.Trimesh(vertices=c_pts, faces=c_tris, process=False).is_watertight:
            pts, tr, face_fils = c_pts, c_tris, c_fils
    elif fair_iters > 0:
        r_pts, r_tris, r_fils = refine_color_boundaries_watertight(
            pts, tr, face_fils, protected_mask=prot_eff, subdivide_passes=0, fair_iters=fair_iters, crease_deg=34.0
        )
        if trimesh.Trimesh(vertices=r_pts, faces=r_tris, process=False).is_watertight:
            pts, tr, face_fils = r_pts, r_tris, r_fils

    # Final post-contour speckle sweep removes tiny shrunken slivers
    if not np.any(prot_eff):
        face_fils, _ = gap_fill_triangles(pts, tr, face_fils, max_area_mm2=14.0, max_tris=90)

    # Always unify connected Z=0 bed-contact sole caps so flat-bottom slicing never leaves zebra stripes
    face_fils = unify_bed_contact_soles(pts, tr, face_fils, protected_mask=prot_eff if len(prot_eff) == len(tr) else None)

    notes = ["3D geometry-locked UV graph-cut"] + [f"Slot {s} {palette[s]}" for s in sorted(palette)]
    return pts, tr, face_fils, palette, notes
