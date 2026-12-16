"""Per-triangle MMU3 / AMS painting, UV-to-filament quantization, smooth countershading,
and interactive 3D crease-guided Smart-Fill & Brush painting for Character Mode sculpts.

Unlike destructive boolean color prisms that slice delicate 1–2 mm sculpted teeth and bleed through
thin lips, per-triangle MMU3 segmentation preserves ONE 100% watertight articulated solid and exports
native PrusaSlicer / OrcaSlicer / Bambu Studio `slic3rpe:mmu_segmentation` attributes in `.3mf`.
"""

from __future__ import annotations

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
) -> tuple[np.ndarray, int]:
    """Geodesic/sphere-bounded 3D surface brush supporting both single dabs and continuous 60 fps drag strokes."""
    out = np.asarray(face_filaments, dtype=np.int32).copy()
    n_faces = len(tris)
    if n_faces == 0:
        return out, 0

    pts_list = [list(p) for p in (hit_points or []) if len(p) == 3]
    if not pts_list:
        hp0 = list(hit_point)
        if len(hp0) != 3:
            return out, 0
        pts_list = [hp0]

    stroke_pts = np.asarray(pts_list, dtype=np.float64).reshape(-1, 3)
    centroids = points[tris].mean(axis=1)
    tree = cKDTree(stroke_pts)
    dists, _ = tree.query(centroids, k=1)
    r = max(0.5, float(radius_mm))
    in_tube = dists <= r

    # Nearest seed triangle for each sampled stroke point
    c_tree = cKDTree(centroids)
    _, seeds = c_tree.query(stroke_pts, k=1)
    seed_arr = np.unique(np.asarray(seeds, dtype=np.int32))
    in_tube[seed_arr] = True

    f1, f2, dots, _ = build_face_adjacency(points, tris)
    cos_thresh = math.cos(math.radians(max(10.0, min(179.0, float(crease_deg)))))
    ok_edge = (dots >= cos_thresh) & in_tube[f1] & in_tube[f2]
    adj: list[list[int]] = [[] for _ in range(n_faces)]
    for a, b in zip(f1[ok_edge].tolist(), f2[ok_edge].tolist()):
        adj[a].append(b)
        adj[b].append(a)

    visited = np.zeros(n_faces, dtype=bool)
    q: deque[int] = deque()
    for s in seed_arr.tolist():
        if 0 <= s < n_faces and not visited[s]:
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
    return out, max(changed, len(filled))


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


def _rasterize_ortho_faces(
    u: np.ndarray,
    v: np.ndarray,
    depth: np.ndarray,
    tris: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Fast vectorized orthographic Z-buffer returning `face_id [height, width] int32` (-1 = background)."""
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
    return fbuf


def _extract_autopaint_view_fg(img_path) -> tuple[np.ndarray, np.ndarray]:
    """Extract shadow-free foreground mask + rim-inpainted RGB from an orthographic concept view in ~1s pure NumPy.

    Models each row's studio backdrop gradient from outer left/right margins and excludes soft cool/neutral
    cast floor shadows (`grad < 19`, `lum > 108`) while preserving crisp white fur, cream trim, and sharp object rims.
    """
    from PIL import Image
    from scipy import ndimage
    from ..ml.painter import _fill_enclosed_alpha_holes

    with Image.open(img_path) as im_raw:
        rgba = np.asarray(im_raw.convert("RGBA"), dtype=np.float32)
    rgb = rgba[..., :3]
    alpha = rgba[..., 3]
    H, W, _ = rgb.shape

    if float((alpha < 200).mean()) > 0.08:
        fg = _fill_enclosed_alpha_holes(alpha) > 128.0
    else:
        border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
        bg_flat = np.median(border, axis=0)
        border_std = float(np.std(border, axis=0).max())
        if border_std < 2.5:
            dist = np.linalg.norm(rgb - bg_flat, axis=-1)
            fg = _fill_enclosed_alpha_holes((dist > 8.0).astype(np.float32) * 255.0) > 128.0
        else:
            m = max(3, min(14, W // 32))
            left_m = np.median(rgb[:, :m, :], axis=1)
            right_m = np.median(rgb[:, -m:, :], axis=1)
            t_x = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :, None]
            bg_2d = left_m[:, None, :] * (1.0 - t_x) + right_m[:, None, :] * t_x

            dist = np.linalg.norm(rgb - bg_2d, axis=-1)
            bg_chroma = (bg_2d[..., 0] + bg_2d[..., 1]) * 0.5 - bg_2d[..., 2]
            px_chroma = (rgb[..., 0] + rgb[..., 1]) * 0.5 - rgb[..., 2]
            warm_shift = np.abs(px_chroma - bg_chroma)

            sat = rgb.max(axis=-1) - rgb.min(axis=-1)
            lum = rgb.mean(axis=-1)
            bg_lum = bg_2d.mean(axis=-1)
            Y_norm = (np.arange(H, dtype=np.float32) / max(1.0, H - 1))[:, None]

            gy, gx = np.gradient(ndimage.gaussian_filter(lum, sigma=0.8))
            grad = np.hypot(gx, gy)

            cool_or_neutral = (rgb[..., 2] >= rgb[..., 0] - 6.0) & (rgb[..., 1] <= rgb[..., 2] + 8.0) & (sat < 58.0)
            cool_blue_shadow = (rgb[..., 2] >= rgb[..., 0] + 5.0) & (rgb[..., 2] >= rgb[..., 1] + 2.0) & (sat < 62.0)
            is_floor_shadow = (
                ((Y_norm > 0.70) & cool_or_neutral & (lum > 78.0) & (lum <= bg_lum + 10.0) & (grad < 28.0))
                | ((Y_norm > 0.82) & cool_blue_shadow & (lum > 48.0) & (lum <= bg_lum + 10.0))
            )
            is_wall_halo = (sat < 14.0) & (warm_shift < 7.5) & (np.abs(lum - bg_lum) < 28.0) & (dist < 38.0) & (grad < 16.0)
            is_bg_cand = (dist < 14.0) | is_wall_halo | is_floor_shadow

            lbl, n_lbl = ndimage.label(is_bg_cand)
            b_lbls = set(np.unique(np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]])).tolist()) - {0}
            # Also exclude any enclosed cool-tinted studio floor pocket between legs/boots near bottom (`y_max >= 0.88*H`)
            min_gap_area = max(120, int(0.0025 * H * W))
            for li in range(1, n_lbl + 1):
                if li in b_lbls:
                    continue
                ys_l, xs_l = np.nonzero(lbl == li)
                if len(ys_l) >= min_gap_area and int(ys_l.max()) >= int(0.88 * H):
                    m_rgb = rgb[ys_l, xs_l].mean(axis=0)
                    if float(m_rgb[2]) >= float(m_rgb[0]) + 3.0 and float(m_rgb.mean()) < 246.0:
                        b_lbls.add(li)
            ext_bg = np.isin(lbl, list(b_lbls))
            raw_fg = ~ext_bg
            healed_fg = _fill_enclosed_alpha_holes(raw_fg.astype(np.float32) * 255.0) > 128.0
            # Keep healed holes ONLY above the stance/leg gap zone (`y < 0.74 * H`, e.g. white eyes/teeth/buttons)
            leg_zone = (Y_norm >= 0.74) & (~raw_fg)
            fg = healed_fg & (~leg_zone)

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
            if any(min(abs(peak_deg - pd), 360.0 - abs(peak_deg - pd)) < 28.0 for pd in picked_degs):
                continue
            ang_diff = np.minimum(np.abs(hue_deg - peak_deg), 360.0 - np.abs(hue_deg - peak_deg))
            in_sector = ang_diff <= 16.0
            frac = float(in_sector.sum()) / float(n_tot)
            if frac < 0.0015:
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
) -> tuple[np.ndarray, np.ndarray]:
    """Compute shading-invariant per-pixel assignment cost `[H, W, K]` + interior edge confidence `[H, W]`."""
    from scipy import ndimage

    H, W, _ = rgb_img.shape
    K = len(pal_rgb)
    lab_hw = rgb_to_lab(rgb_img)
    L_hw, a_hw, b_hw = lab_hw[..., 0], lab_hw[..., 1], lab_hw[..., 2]
    C_hw = np.hypot(a_hw, b_hw)

    pure_white_2d = fg_2d & (L_hw > 83.0) & (C_hw < 17.5)
    rich_gold_2d = fg_2d & (C_hw > 37.5) & (b_hw > 25.0) & (np.abs(a_hw) < 22.0)
    near_white = ndimage.distance_transform_edt(~pure_white_2d) <= 18.0 if np.any(pure_white_2d) else np.zeros((H, W), dtype=bool)
    near_gold = ndimage.distance_transform_edt(~rich_gold_2d) <= 8.0 if np.any(rich_gold_2d) else np.zeros((H, W), dtype=bool)
    warm_fur_shadow = (near_white & (~near_gold) & (L_hw > 48.0) & (C_hw < 36.0)).reshape(-1)

    L, a, b, C = L_hw.reshape(-1), a_hw.reshape(-1), b_hw.reshape(-1), C_hw.reshape(-1)
    pal_lab = rgb_to_lab(pal_rgb)
    costs = np.zeros((len(L), K), dtype=np.float32)

    for k in range(K):
        Lk, ak, bk = float(pal_lab[k, 0]), float(pal_lab[k, 1]), float(pal_lab[k, 2])
        Ck = math.hypot(ak, bk)
        role = roles[k]

        if role == "black":
            c_cost = L * 1.18 + np.maximum(0.0, C - 10.0) * 2.8
            c_cost = np.where((L > 42.0) | (C > 22.0), c_cost + 90.0, c_cost)
            costs[:, k] = c_cost.astype(np.float32)
        elif role == "white":
            c_cost = np.abs(94.0 - L) * 0.42 + np.maximum(0.0, C - 10.0) * 1.55
            c_cost = np.where((L < 43.0) | (C > 35.5), c_cost + 80.0, c_cost)
            c_cost = np.where(warm_fur_shadow, c_cost * 0.45, c_cost)
            costs[:, k] = c_cost.astype(np.float32)
        else:
            ux_k, uy_k = ak / max(Ck, 1e-4), bk / max(Ck, 1e-4)
            ux, uy = a / np.maximum(C, 8.0), b / np.maximum(C, 8.0)
            hue_cos = ux * ux_k + uy * uy_k
            hue_pen = (1.0 - hue_cos) * 44.0
            scale_c = np.clip(C / max(Ck, 14.0), 0.40, 1.15)
            ab_dist = np.hypot(a - ak * scale_c, b - bk * scale_c) * 0.62
            l_dist = np.abs(L - Lk) * 0.24
            is_gold_slot = (bk > 20.0) and (abs(ak) < 20.0) and (Ck >= 28.0)
            min_c_req = 33.5 if is_gold_slot else min(16.5, Ck * 0.55)
            low_c_pen = np.maximum(0.0, min_c_req - C) * 3.6
            c_cost = hue_pen + ab_dist + l_dist + low_c_pen
            if is_gold_slot:
                c_cost = np.where(warm_fur_shadow, c_cost + 55.0, c_cost)
            costs[:, k] = c_cost.astype(np.float32)

    costs_hw = costs.reshape(H, W, K)
    lbl_2d = np.argmin(costs_hw, axis=-1)
    edge_2d = np.zeros((H, W), dtype=bool)
    edge_2d[:, 1:] |= lbl_2d[:, 1:] != lbl_2d[:, :-1]
    edge_2d[:, :-1] |= lbl_2d[:, 1:] != lbl_2d[:, :-1]
    edge_2d[1:, :] |= lbl_2d[1:, :] != lbl_2d[:-1, :]
    edge_2d[:-1, :] |= lbl_2d[1:, :] != lbl_2d[:-1, :]
    edge_2d |= ~fg_2d
    dist_edge = ndimage.distance_transform_edt(~edge_2d).astype(np.float32)
    pix_conf = np.clip(0.08 + 0.92 * (dist_edge / 3.2), 0.08, 1.0)
    pix_conf[~fg_2d] = 0.04
    return costs_hw, pix_conf


def _align_and_project_ortho_view(
    points: np.ndarray,
    tris: np.ndarray,
    face_normals: np.ndarray,
    base_yaw_deg: float,
    fg_2d: np.ndarray,
    cost_2d: np.ndarray,
    pix_conf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Align orthographic view to maximize 2D silhouette IoU and Z-buffer project slot costs onto 3D faces."""
    from PIL import Image
    from scipy import ndimage

    H, W, K = cost_2d.shape
    ys_fg, xs_fg = np.nonzero(fg_2d)
    if len(xs_fg) < 8 or len(ys_fg) < 8:
        return np.zeros((len(tris), K), dtype=np.float32), np.zeros(len(tris), dtype=np.float32), 0.0
    u0_2d, u1_2d = float(xs_fg.min()), float(xs_fg.max())
    v0_2d, v1_2d = float(ys_fg.min()), float(ys_fg.max())
    w_2d, h_2d = max(1.0, u1_2d - u0_2d), max(1.0, v1_2d - v0_2d)

    S = 160
    fg_s = np.asarray(Image.fromarray((fg_2d * 255).astype(np.uint8)).resize((S, S), Image.Resampling.NEAREST)) > 127
    ys_s, xs_s = np.nonzero(fg_s)
    su0, su1 = float(xs_s.min()), float(xs_s.max())
    sv0, sv1 = float(ys_s.min()), float(ys_s.max())
    tri_c = points[tris].mean(axis=1)

    def _cam_axes(yaw_d: float, pitch_d: float):
        yr, pr = math.radians(yaw_d), math.radians(pitch_d)
        fwd = np.array([math.sin(yr) * math.cos(pr), math.cos(yr) * math.cos(pr), math.sin(pr)], dtype=np.float64)
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        up /= np.linalg.norm(up)
        return right, up, fwd

    best_iou = -1.0
    best_pose = (base_yaw_deg, 0.0, 1.0, 0.0)
    for dyaw in (-8.0, -4.0, 0.0, 4.0, 8.0):
        for dpitch in (-4.0, 0.0, 4.0):
            right, up, _ = _cam_axes(base_yaw_deg + dyaw, dpitch)
            cu, cv = tri_c @ right, -(tri_c @ up)
            cu0, cu1, cv0, cv1 = float(cu.min()), float(cu.max()), float(cv.min()), float(cv.max())
            su = (su1 - su0) / max(1e-6, cu1 - cu0)
            sv = (sv1 - sv0) / max(1e-6, cv1 - cv0)
            for sx_mul in (0.97, 1.0, 1.03):
                for dx_px in (-2.0, 0.0, 2.0):
                    px = np.rint(su0 + (cu - cu0) * su * sx_mul + dx_px).astype(np.int32)
                    py = np.rint(sv0 + (cv - cv0) * sv).astype(np.int32)
                    ok = (px >= 0) & (px < S) & (py >= 0) & (py < S)
                    sil = np.zeros((S, S), dtype=bool)
                    sil[py[ok], px[ok]] = True
                    sil = ndimage.binary_dilation(sil, iterations=1)
                    iou = int((sil & fg_s).sum()) / float(max(1, int((sil | fg_s).sum())))
                    if iou > best_iou:
                        best_iou = iou
                        best_pose = (base_yaw_deg + dyaw, dpitch, sx_mul, dx_px / S)

    yaw_b, pitch_b, sx_m, dx_f = best_pose
    right, up, fwd = _cam_axes(yaw_b, pitch_b)
    pu_raw, pv_raw, pd_raw = points @ right, -(points @ up), points @ fwd
    pu0, pu1, pv0, pv1 = float(pu_raw.min()), float(pu_raw.max()), float(pv_raw.min()), float(pv_raw.max())
    scale_u = (w_2d / max(1e-6, pu1 - pu0)) * sx_m
    scale_v = h_2d / max(1e-6, pv1 - pv0)
    u_px = (0.5 * (u0_2d + u1_2d) + dx_f * W) + (pu_raw - 0.5 * (pu0 + pu1)) * scale_u
    v_px = v0_2d + (pv_raw - pv0) * scale_v

    fbuf = _rasterize_ortho_faces(u_px, v_px, pd_raw, tris, W, H)
    hit_mask = fbuf >= 0
    hit_f = fbuf[hit_mask]
    hit_costs = cost_2d[hit_mask]
    hit_conf = pix_conf[hit_mask].astype(np.float64)

    n_faces = len(tris)
    face_costs = np.zeros((n_faces, K), dtype=np.float64)
    w_sum = np.bincount(hit_f, weights=hit_conf, minlength=n_faces).astype(np.float64)
    pix_counts = np.bincount(hit_f, minlength=n_faces).astype(np.float64)
    for k in range(K):
        face_costs[:, k] = np.bincount(hit_f, weights=hit_costs[:, k] * hit_conf, minlength=n_faces)

    vis = w_sum > 1e-6
    face_costs[vis] /= w_sum[vis, None]
    avg_conf = np.where(pix_counts > 0, w_sum / np.maximum(pix_counts, 1.0), 0.0)

    facing = np.maximum(0.0, -(face_normals @ fwd))
    nz = face_normals[:, 2]
    underside_atten = np.clip(1.0 + 1.35 * np.minimum(0.0, nz + 0.18), 0.12, 1.0)
    eff_facing = np.maximum(0.0, facing - 0.28)
    weights = np.where(
        vis & (facing >= 0.37),
        (eff_facing ** 2.3) * avg_conf * underside_atten * np.minimum(1.0, np.sqrt(pix_counts / 3.0)),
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
    """4-View Albedo-Normalized, Valley-Snapped 3D Auto-Painter for MMU3 / AMS sculpts.

    Projects Front (`concept_image_path`) + optional Back, Left Side, and Right Side 2D concept renders
    directly onto the 3D mesh with silhouette IoU registration, bounce-shadow de-lighting, grazing-angle
    protection, harmonic crevice/underside fill, and concave-valley-snapped Potts graph smoothing.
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

    # Detect elongated X-axis creatures (e.g. horizontal flexi shark/scorpion where head faces -X)
    span = points.max(axis=0) - points.min(axis=0)
    x_elongated = (float(span[0]) > float(span[1]) * 1.15) and (float(span[0]) > float(span[2]) * 1.35)
    if x_elongated:
        yaw_map = {"front": 90.0, "left": 0.0, "back": 270.0, "right": 180.0}
    else:
        yaw_map = {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}
    boost_map = {"front": 1.60, "back": 1.15, "left": 1.0, "right": 1.0}

    tot_cost = np.zeros((n_faces, K), dtype=np.float64)
    tot_w = np.zeros(n_faces, dtype=np.float64)
    ious: list[str] = []

    for vk, (fg_v, rgb_v) in views_data.items():
        c2d, conf2d = _compute_autopaint_pixel_costs(rgb_v, fg_v, pal_rgb, roles)
        fc, fw, iou = _align_and_project_ortho_view(points, tris, fn, yaw_map[vk], fg_v, c2d, conf2d)
        w_v = fw.astype(np.float64) * boost_map.get(vk, 1.0)
        tot_cost += fc.astype(np.float64) * w_v[:, None]
        tot_w += w_v
        ious.append(f"{vk}={iou:.2f}")

    tri_c = points[tris].mean(axis=1)
    if len(f1) > 0:
        e_vec = tri_c[f2] - tri_c[f1]
        e_dir = e_vec / np.maximum(np.linalg.norm(e_vec, axis=1, keepdims=True), 1e-9)
        concavity = np.einsum("ij,ij->i", fn[f1] - fn[f2], e_dir)
        ang_deg = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
        is_valley = (concavity > 0.045) & (ang_deg >= 6.5)
        is_sharp = ang_deg >= 23.0
        edge_aff = np.where(is_valley | is_sharp, 0.003, np.exp(-((ang_deg / 15.5) ** 2))).astype(np.float32)
        valid_e = (~prot[f1]) & (~prot[f2])
        ef1, ef2, eaff = f1[valid_e], f2[valid_e], edge_aff[valid_e]
    else:
        ef1 = ef2 = np.zeros(0, dtype=np.int32)
        eaff = np.zeros(0, dtype=np.float32)

    obs_w = tot_w.astype(np.float32)
    obs_w[prot] = 0.0
    obs_cost = np.zeros((n_faces, K), dtype=np.float32)
    has_obs = obs_w > 1e-6
    obs_cost[has_obs] = (tot_cost[has_obs] / tot_w[has_obs, None]).astype(np.float32)

    cur_c = obs_cost.copy()
    cur_conf = np.minimum(1.0, obs_w / 0.32).astype(np.float32)
    if len(ef1) > 0:
        diff_lambda = 2.0
        for _ in range(65):
            acc_c = obs_cost * (obs_w[:, None] * 2.6)
            acc_w = obs_w * 2.6
            w12 = eaff * (0.15 + 0.85 * cur_conf[ef2]) * diff_lambda
            w21 = eaff * (0.15 + 0.85 * cur_conf[ef1]) * diff_lambda
            np.add.at(acc_c, ef1, cur_c[ef2] * w12[:, None])
            np.add.at(acc_c, ef2, cur_c[ef1] * w21[:, None])
            np.add.at(acc_w, ef1, w12)
            np.add.at(acc_w, ef2, w21)
            ok = (~prot) & (acc_w > 1e-6)
            cur_c[ok] = acc_c[ok] / acc_w[ok, None]
            cur_conf = np.clip(cur_conf + 0.25 * (acc_w > 1e-4).astype(np.float32), 0.0, 1.0)

    labels = np.argmin(cur_c, axis=1).astype(np.int32)
    labels[prot] = 0
    if len(ef1) > 0:
        smooth_lambda = 20.0
        for _ in range(11):
            votes = np.zeros((n_faces, K), dtype=np.float32)
            np.add.at(votes, (ef1, labels[ef2]), eaff)
            np.add.at(votes, (ef2, labels[ef1]), eaff)
            v_sum = np.maximum(votes.sum(axis=1, keepdims=True), 1e-6)
            energy = cur_c - smooth_lambda * (votes / v_sum)
            nxt = np.argmin(energy, axis=1).astype(np.int32)
            nxt[prot] = 0
            if np.array_equal(nxt, labels):
                break
            labels = nxt

        # Despeckle tiny disconnected islands while preserving crisp eye pupils & sclera on upper head
        z_min, z_max = float(points[:, 2].min()), float(points[:, 2].max())
        z_face_lo = z_min + 0.52 * (z_max - z_min)
        black_idx = next((i for i, r in enumerate(roles) if r == "black"), -1)
        white_idx = next((i for i, r in enumerate(roles) if r == "white"), -1)

        adj_lists: list[list[int]] = [[] for _ in range(n_faces)]
        for a_i, b_i in zip(ef1.tolist(), ef2.tolist()):
            adj_lists[a_i].append(b_i)
            adj_lists[b_i].append(a_i)
        visited = prot.copy()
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
            is_eye_detail = (ls in (black_idx, white_idx)) and (float(tri_c[comp, 2].mean()) >= z_face_lo)
            base_min = max(3, min(30, int(round(n_faces * 0.00042))))
            eye_min = max(2, min(7, int(round(n_faces * 0.00010))))
            min_tris = eye_min if is_eye_detail else base_min
            if len(comp) < min_tris and b_cnt:
                best_nb = max(b_cnt.items(), key=lambda kv: kv[1])[0]
                for fi in comp:
                    labels[fi] = best_nb

    # Sort surviving slots by outer surface area so Slot 1 is always primary body (protects flexi internal hinges!)
    v0, v1, v2 = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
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
