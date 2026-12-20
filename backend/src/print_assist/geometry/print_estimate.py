"""Multicolor print estimate for prepared Character-mode sculpts.

Answers the hobbyist's questions *before* slicing: how many grams of each filament, how many colour swaps, how much
filament the purge/wipe tower throws away, roughly how long it takes and what it costs. It is an estimate from the
mesh (shell + skins + sparse infill) and the painted per-triangle filament slots, not a slicer: supports, brims and
wipe-tower sparse layers are not counted.

Model:
- Solid shell = surface area x (walls x line width); top/bottom skins = shallow-surface projected area x skin depth;
  both capped by the part volume. Infill = infill% of what is left.
- Per-colour grams: the shell and skins of a colour follow its painted surface area; the interior infill is shared in
  the same proportion (slicers segment painted regions through the interior).
- Colour swaps: for each layer, the set of colours whose triangles span that layer; with slicer ordering (start each
  layer with the last colour of the previous one) a layer with n colours costs n - 1 swaps.
- Purge per swap follows the changer: a Bambu AMS flushes far more than a Prusa MMU3, a tool changer barely purges.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

# Average volumetric throughput a modern printer sustains over a whole figurine print (walls are slower, infill
# faster), mm³/s, and per-swap time in seconds. Rough, honest numbers: the UI labels them as estimates.
_CHANGERS: dict[str, dict[str, float]] = {
    "ams": {"purge_base": 140.0, "purge_light": 480.0, "swap_s": 55.0, "flow": 12.0},
    "mmu": {"purge_base": 70.0, "purge_light": 140.0, "swap_s": 32.0, "flow": 9.0},
    "toolchanger": {"purge_base": 15.0, "purge_light": 10.0, "swap_s": 12.0, "flow": 10.0},
    "single": {"purge_base": 0.0, "purge_light": 0.0, "swap_s": 0.0, "flow": 9.0},
}


def changer_kind(printer_id: str, slots: int) -> str:
    """Which kind of colour changer a printer profile has: 'ams', 'mmu', 'toolchanger' or 'single'."""
    pid = (printer_id or "").lower()
    if slots <= 1:
        return "single"
    if "indx" in pid or "h2d" in pid:
        return "toolchanger"
    if "mmu" in pid:
        return "mmu"
    return "ams"


def _luminance(hex_color: str) -> float:
    h = (hex_color or "#808080").lstrip("#")
    if len(h) != 6:
        return 0.5
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def purge_mm3(src: str, dst: str, kind: str) -> float:
    """mm³ purged changing from colour `src` to `dst`: little going darker, much more going lighter."""
    if (src or "").lower() == (dst or "").lower():
        return 0.0
    c = _CHANGERS.get(kind, _CHANGERS["ams"])
    return c["purge_base"] + c["purge_light"] * max(0.0, _luminance(dst) - _luminance(src))


@dataclass
class _PartGeom:
    face_area: np.ndarray  # (M,)
    face_nz: np.ndarray  # (M,)
    face_zmin: np.ndarray
    face_zmax: np.ndarray
    face_slot: np.ndarray  # (M,) int
    volume: float


def _part_geom(part: Any) -> _PartGeom | None:
    pts = np.asarray(part.points, dtype=np.float64)
    tris = np.asarray(part.tris, dtype=np.int64)
    if len(tris) == 0 or len(pts) == 0:
        return None
    v0, v1, v2 = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl = np.linalg.norm(cross, axis=1)
    area = 0.5 * dbl
    nz = np.divide(cross[:, 2], np.maximum(dbl, 1e-12))
    vol = abs(float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum()) / 6.0)
    zs = np.stack([v0[:, 2], v1[:, 2], v2[:, 2]], axis=1)
    ff = getattr(part, "face_filaments", None)
    if ff is not None and len(ff) == len(tris):
        slot = np.asarray(ff, dtype=np.int64)
    else:
        slot = np.full(len(tris), int(getattr(part, "filament", None) or 1), dtype=np.int64)
    return _PartGeom(area, nz, zs.min(axis=1), zs.max(axis=1), slot, vol)


def estimate_print(
    parts: Iterable[Any],
    *,
    palette: dict[int, str] | None = None,
    printer_id: str = "",
    printer_slots: int = 1,
    layer_mm: float = 0.2,
    nozzle_mm: float = 0.4,
    density_kg_m3: float = 1240.0,
    infill_pct: float = 15.0,
    walls: int = 2,
    top_bottom_layers: int = 4,
    price_per_kg: float = 25.0,
) -> dict:
    """Estimate grams per filament slot, colour swaps, purge waste, print time and cost for prepared sculpt parts."""
    parts = list(parts)
    geoms = [g for g in (_part_geom(p) for p in parts) if g is not None]
    kind = changer_kind(printer_id, printer_slots)
    pal = {int(k): v for k, v in (palette or {}).items()}
    for p in parts:
        for k, v in (getattr(p, "palette", None) or {}).items():
            pal.setdefault(int(k), v)
    if not geoms:
        return {"slots": [], "total_g": 0.0, "model_g": 0.0, "solid_g": 0.0, "purge_g": 0.0, "swaps": 0, "layers": 0,
                "multicolor_layers": 0, "time_s": 0, "cost": 0.0, "changer": kind,
                "assumptions": {"price_per_kg": float(price_per_kg), "infill_pct": float(infill_pct)}, "tips": []}

    layer = max(0.05, float(layer_mm))
    line_w = 1.125 * max(0.1, float(nozzle_mm))
    shell_t = max(1, int(walls)) * line_w
    skin_t = max(0, int(top_bottom_layers)) * layer
    infill = max(0.0, min(100.0, float(infill_pct))) / 100.0
    g_per_mm3 = float(density_kg_m3) * 1e-6  # kg/m³ -> g/mm³

    slot_ids = sorted({int(s) for g in geoms for s in np.unique(g.face_slot)})
    slot_vol = {s: 0.0 for s in slot_ids}
    slot_area = {s: 0.0 for s in slot_ids}
    z_top = max(float(g.face_zmax.max()) for g in geoms)
    z_bot = min(float(g.face_zmin.min()) for g in geoms)
    n_layers = max(1, int(math.ceil((z_top - z_bot) / layer)))
    coverage = {s: np.zeros(n_layers + 1, dtype=np.int32) for s in slot_ids}

    model_mm3 = 0.0
    for g in geoms:
        area_tot = float(g.face_area.sum())
        shallow = np.abs(g.face_nz) > 0.35
        skin_area = float((g.face_area * np.abs(g.face_nz))[shallow].sum())
        solid = min(g.volume, area_tot * shell_t + skin_area * skin_t)
        part_mm3 = solid + infill * max(0.0, g.volume - solid)
        model_mm3 += part_mm3
        for s in np.unique(g.face_slot):
            m = g.face_slot == s
            a = float(g.face_area[m].sum())
            slot_area[int(s)] += a
            slot_vol[int(s)] += part_mm3 * (a / max(area_tot, 1e-9))
            # Layers this colour's triangles span (difference array over layer indices)
            lo = np.clip(np.floor((g.face_zmin[m] - z_bot) / layer).astype(np.int64), 0, n_layers - 1)
            hi = np.clip(np.floor((g.face_zmax[m] - z_bot) / layer).astype(np.int64), 0, n_layers - 1)
            diff = np.zeros(n_layers + 1, dtype=np.int64)
            np.add.at(diff, lo, 1)
            np.add.at(diff, hi + 1, -1)
            coverage[int(s)] += (np.cumsum(diff) > 0).astype(np.int32)

    present = np.stack([coverage[s][:n_layers] > 0 for s in slot_ids], axis=0)  # (S, L)
    n_per_layer = present.sum(axis=0)

    def _swaps(mask: np.ndarray) -> int:
        n = mask.sum(axis=0)
        return int(np.maximum(n - 1, 0).sum())

    swaps = _swaps(present) if kind != "single" else 0
    multi_layers = int((n_per_layer >= 2).sum())

    # Purge: average flush over the colour pairs that actually meet in a layer, weighted by how often they meet
    purge_total = 0.0
    if swaps > 0:
        pair_w = 0.0
        pair_mm3 = 0.0
        for i, a in enumerate(slot_ids):
            for j, b in enumerate(slot_ids):
                if i == j:
                    continue
                meet = float((present[i] & present[j]).sum())
                if meet <= 0:
                    continue
                pair_w += meet
                pair_mm3 += meet * purge_mm3(pal.get(a, "#808080"), pal.get(b, "#808080"), kind)
        avg_purge = pair_mm3 / pair_w if pair_w > 0 else purge_mm3("#000000", "#ffffff", kind)
        purge_total = swaps * avg_purge

    model_g = model_mm3 * g_per_mm3
    purge_g = purge_total * g_per_mm3
    ch = _CHANGERS.get(kind, _CHANGERS["ams"])
    time_s = (model_mm3 / ch["flow"]) + n_layers * 2.5 + swaps * ch["swap_s"] + purge_total / max(ch["flow"], 1.0)
    total_g = model_g + purge_g
    cost = total_g / 1000.0 * float(price_per_kg)

    # Purge is shared across slots by how often each colour is swapped in (its layers with company)
    purge_share = {s: float((present[i] & (n_per_layer >= 2)).sum()) for i, s in enumerate(slot_ids)}
    share_tot = sum(purge_share.values()) or 1.0
    slots_out = []
    surf_tot = sum(slot_area.values()) or 1.0
    for i, s in enumerate(slot_ids):
        others = np.delete(present, i, axis=0) if len(slot_ids) > 1 else np.zeros((0, n_layers), dtype=bool)
        swaps_without = _swaps(others) if (kind != "single" and len(others)) else 0
        saved = max(0, swaps - swaps_without)
        g_model = slot_vol[s] * g_per_mm3
        g_purge = purge_g * purge_share[s] / share_tot
        slots_out.append({
            "slot": int(s),
            "color": pal.get(int(s), "#808080"),
            "surface_pct": round(100.0 * slot_area[s] / surf_tot, 1),
            "grams": round(g_model, 1),
            "purge_grams": round(g_purge, 1),
            "layers": int(present[i].sum()),
            "swaps_saved_if_removed": int(saved),
            "purge_g_saved_if_removed": round(purge_g * saved / swaps, 1) if swaps else 0.0,
        })

    tips: list[str] = []
    if kind != "single" and len(slot_ids) > printer_slots:
        tips.append(
            f"This model uses {len(slot_ids)} colours but the printer has {printer_slots} slots — merge "
            f"{len(slot_ids) - printer_slots} colour(s) before printing."
        )
    if model_g > 0 and purge_g > 0.6 * model_g:
        tips.append(
            f"Purge waste ({purge_g:.0f} g) is {purge_g / model_g * 100:.0f}% of the model — consider merging a "
            "small colour, printing several copies on one plate (purge is shared), or using purge-to-infill."
        )
    if slots_out and swaps > 0:
        best = max(slots_out, key=lambda r: r["purge_g_saved_if_removed"] / max(r["surface_pct"], 0.5))
        if best["surface_pct"] < 5.0 and best["swaps_saved_if_removed"] > 0.15 * swaps:
            tips.append(
                f"Slot {best['slot']} covers only {best['surface_pct']:.1f}% of the surface but causes "
                f"{best['swaps_saved_if_removed']} swaps (~{best['purge_g_saved_if_removed']:.0f} g purge) — "
                "merging it into a neighbour colour saves the most filament."
            )

    return {
        "changer": kind,
        "slots": slots_out,
        "model_g": round(model_g, 1),
        "purge_g": round(purge_g, 1),
        "total_g": round(total_g, 1),
        "solid_g": round(sum(g.volume for g in geoms) * g_per_mm3, 1),
        "swaps": int(swaps),
        "layers": int(n_layers),
        "multicolor_layers": multi_layers,
        "time_s": int(round(time_s)),
        "cost": round(cost, 2),
        "assumptions": {
            "layer_mm": layer,
            "nozzle_mm": float(nozzle_mm),
            "infill_pct": round(infill * 100.0, 1),
            "walls": int(walls),
            "top_bottom_layers": int(top_bottom_layers),
            "density_kg_m3": float(density_kg_m3),
            "price_per_kg": float(price_per_kg),
        },
        "tips": tips,
    }


def analyze_thin_features(
    parts: Iterable[Any],
    *,
    nozzle_mm: float = 0.4,
    min_wall_mm: float | None = None,
    max_samples: int = 8000,
) -> dict:
    """Fast pure-SciPy `cKDTree` local wall-thickness check for organic Character-mode sculpts.

    Samples faces above the build plate (`z > z_min + 1.5 mm`), probes inward along `-normal`, and flags
    opposing walls thinner than `max(min_wall_mm, 2 * nozzle_mm)` (excluding < 0.14 mm acute micro-creases).
    """
    from scipy.spatial import cKDTree

    parts_list = list(parts)
    nozzle = max(0.1, float(nozzle_mm))
    min_wall = max(float(min_wall_mm or 0.0), 2.0 * nozzle)
    if not parts_list:
        return {
            "min_wall_mm": round(min_wall, 2),
            "nozzle_mm": round(nozzle, 2),
            "thin_pct": 0.0,
            "thin_area_mm2": 0.0,
            "min_thickness_mm": None,
            "sample_count": 0,
        }

    all_tc, all_fn, all_area = [], [], []
    z_min = float("inf")
    for p in parts_list:
        pts = np.asarray(p.points, dtype=np.float64)
        tris = np.asarray(p.tris, dtype=np.int64)
        if len(pts) == 0 or len(tris) == 0:
            continue
        z_min = min(z_min, float(pts[:, 2].min()))
        v0, v1, v2 = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        dbl = np.linalg.norm(cross, axis=1)
        all_area.append(0.5 * dbl)
        all_fn.append(np.divide(cross, np.maximum(dbl[:, None], 1e-12)))
        all_tc.append((v0 + v1 + v2) / 3.0)

    if not all_tc:
        return {
            "min_wall_mm": round(min_wall, 2),
            "nozzle_mm": round(nozzle, 2),
            "thin_pct": 0.0,
            "thin_area_mm2": 0.0,
            "min_thickness_mm": None,
            "sample_count": 0,
        }

    tc = np.vstack(all_tc)
    fn = np.vstack(all_fn)
    areas = np.concatenate(all_area)
    tot_area = float(areas.sum()) or 1.0

    above = tc[:, 2] > (z_min + 1.5)
    cand_idx = np.nonzero(above)[0]
    if len(cand_idx) == 0:
        return {
            "min_wall_mm": round(min_wall, 2),
            "nozzle_mm": round(nozzle, 2),
            "thin_pct": 0.0,
            "thin_area_mm2": 0.0,
            "min_thickness_mm": None,
            "sample_count": 0,
        }
    if len(cand_idx) > max_samples:
        rng = np.random.default_rng(42)
        cand_idx = rng.choice(cand_idx, size=max_samples, replace=False)

    tree = cKDTree(tc)
    probe = tc[cand_idx] - (0.55 * min_wall) * fn[cand_idx]
    _, nbs = tree.query(probe, k=min(12, len(tc)), distance_upper_bound=1.35 * min_wall)
    if nbs.ndim == 1:
        nbs = nbs[:, None]
    valid_nb = nbs < len(tc)
    nbs_safe = np.where(valid_nb, nbs, 0)
    delta = tc[cand_idx][:, None, :] - tc[nbs_safe]
    fn_i = fn[cand_idx][:, None, :]
    fn_j = fn[nbs_safe]
    opp = np.einsum("ijk,ijk->ij", fn_i, fn_j) < -0.55
    d_in = np.einsum("ijk,ijk->ij", delta, fn_i)
    d_lat = np.linalg.norm(delta - d_in[..., None] * fn_i, axis=-1)
    # Require d_in >= 0.20 mm so acute carved fur/cloth micro-creases don't false-trigger as paper-thin walls
    hit = valid_nb & opp & (d_in >= 0.20) & (d_in < min_wall) & (d_lat <= np.maximum(0.60 * min_wall, 0.80 * d_in))
    thick = np.where(hit, d_in, np.inf).min(axis=1)
    thin_mask = np.isfinite(thick)

    sampled_area = float(areas[cand_idx].sum()) or 1.0
    thin_sampled_area = float(areas[cand_idx[thin_mask]].sum()) if np.any(thin_mask) else 0.0
    thin_pct = 100.0 * thin_sampled_area / sampled_area
    thin_area_est = tot_area * (thin_sampled_area / sampled_area)
    min_thick = round(float(thick[thin_mask].min()), 2) if np.any(thin_mask) else None
    return {
        "min_wall_mm": round(min_wall, 2),
        "nozzle_mm": round(nozzle, 2),
        "thin_pct": round(thin_pct, 2),
        "thin_area_mm2": round(thin_area_est, 1),
        "min_thickness_mm": min_thick,
        "sample_count": int(len(cand_idx)),
    }
