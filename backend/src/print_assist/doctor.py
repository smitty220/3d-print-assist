"""Print Doctor + Smart Tool Advisor + 1-Click Deterministic Fixes.

Inspects the active workspace (both Character Mode sculpted meshes and Engineer Mode OpenCascade CAD parts),
computes a deterministic printability health score, diagnoses concrete defects with exact measurements,
recommends context-aware built-in tools ("like an MCP, built natively into the app"), and executes safe
1-click deterministic repairs with full undo-checkpoint integration and zero LLM round-trip latency.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

Severity = Literal["ok", "warn", "fail"]
ActionKind = Literal["instant", "ai", "view"]


@dataclass
class DoctorAction:
    id: str
    label: str
    summary: str
    kind: ActionKind = "instant"
    tool: str = "update_mesh_prep"
    target_id: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    safe_auto: bool = False
    ai_prompt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DoctorIssue:
    id: str
    code: str
    severity: Literal["warn", "fail"]
    title: str
    detail: str
    target_id: str = ""
    slicer_tip: str = ""
    actions: list[DoctorAction] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "code": self.code,
            "severity": self.severity,
            "title": self.title,
            "detail": self.detail,
            "target_id": self.target_id,
            "slicer_tip": self.slicer_tip,
            "actions": [a.to_dict() for a in self.actions],
        }


@dataclass
class ToolRecommendation:
    id: str
    title: str
    reason: str
    category: Literal["repair", "finish", "inspect", "workflow"]
    action: DoctorAction

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "reason": self.reason,
            "category": self.category,
            "action": self.action.to_dict(),
        }


def _measure_mesh_roughness(parts: list[Any]) -> dict[str, float | int]:
    """Fast vectorized normal-coherence spike & sawtooth detector (<50 ms)."""
    total_v = 0
    jagged_v = 0
    needle_v = 0
    for p in parts:
        pts = np.asarray(p.points, dtype=np.float64)
        tris = np.asarray(p.tris, dtype=np.int64)
        if len(pts) < 24 or len(tris) < 24:
            continue
        v0, v1, v2 = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        flen = np.linalg.norm(fn, axis=1, keepdims=True)
        fn_u = np.divide(fn, np.maximum(flen, 1e-12))
        vn = np.zeros_like(pts)
        fdeg = np.zeros(len(pts), dtype=np.float64)
        for slot in (0, 1, 2):
            np.add.at(vn, tris[:, slot], fn_u)
            np.add.at(fdeg, tris[:, slot], 1.0)
        coh = np.linalg.norm(vn, axis=1) / np.maximum(fdeg, 1.0)
        z0 = float(pts[:, 2].min())
        above_bed = pts[:, 2] > (z0 + 0.5)
        total_v += int(above_bed.sum())
        jagged_v += int(((coh < 0.56) & above_bed).sum())
        needle_v += int(((coh < 0.42) & above_bed).sum())
    pct = round(100.0 * jagged_v / max(1, total_v), 2)
    return {
        "total_vertices": total_v,
        "jagged_vertices": jagged_v,
        "needle_vertices": needle_v,
        "jagged_pct": pct,
    }


def _rotation_matrix_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def _find_best_orientation(
    parts: list[Any],
    current_rot: tuple[float, float, float],
    max_overhang_deg: float = 45.0,
) -> dict[str, Any] | None:
    """Evaluate 90°/180° orthogonal re-orientations in <40 ms and suggest one ONLY if it reduces
    >45° overhangs by >= 25% while keeping strong Z=0 bed contact."""
    if not parts:
        return None
    all_pts = []
    all_tris = []
    offset = 0
    for p in parts:
        pts = np.asarray(p.points, dtype=np.float64)
        tris = np.asarray(p.tris, dtype=np.int64)
        if len(tris) == 0:
            continue
        all_pts.append(pts)
        all_tris.append(tris + offset)
        offset += len(pts)
    if not all_pts:
        return None

    pts0 = np.vstack(all_pts)
    tris0 = np.vstack(all_tris)
    v0, v1, v2 = pts0[tris0[:, 0]], pts0[tris0[:, 1]], pts0[tris0[:, 2]]
    fn0 = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(fn0, axis=1)
    fn_u0 = np.divide(fn0, np.maximum(2.0 * areas[:, None], 1e-12))
    tri_c0 = (v0 + v1 + v2) / 3.0
    ov_thresh = -math.sin(math.radians(max_overhang_deg))

    def _eval(rot_delta: tuple[float, float, float]) -> tuple[float, float]:
        R = _rotation_matrix_xyz(*rot_delta)
        nz = fn_u0 @ R[2, :]
        cz = tri_c0 @ R[2, :]
        zmin = float((pts0 @ R[2, :]).min())
        bed_mask = (cz <= zmin + 0.55) & (nz < -0.82)
        bed_area = float(areas[bed_mask].sum())
        ov_mask = (nz < ov_thresh) & (cz > zmin + 0.75)
        ov_area = float(areas[ov_mask].sum())
        return ov_area, bed_area

    base_ov, base_bed = _eval((0.0, 0.0, 0.0))
    if base_ov < 180.0:
        return None

    candidates = [
        ("Lay on back (+90° X)", (90.0, 0.0, 0.0)),
        ("Lay on front (-90° X)", (-90.0, 0.0, 0.0)),
        ("Lay on right side (+90° Y)", (0.0, 90.0, 0.0)),
        ("Lay on left side (-90° Y)", (0.0, -90.0, 0.0)),
        ("Flip upside down (180° X)", (180.0, 0.0, 0.0)),
    ]
    best: dict[str, Any] | None = None
    best_ov = base_ov
    for label, delta in candidates:
        ov, bed = _eval(delta)
        reduction_pct = 100.0 * (base_ov - ov) / max(base_ov, 1.0)
        if reduction_pct >= 25.0 and bed >= max(30.0, min(120.0, base_bed * 0.65)) and ov < best_ov:
            best_ov = ov
            best = {
                "label": label,
                "rotate_x": round((current_rot[0] + delta[0]) % 360.0, 1),
                "rotate_y": round((current_rot[1] + delta[1]) % 360.0, 1),
                "rotate_z": round((current_rot[2] + delta[2]) % 360.0, 1),
                "overhang_before_mm2": round(base_ov, 1),
                "overhang_after_mm2": round(ov, 1),
                "reduction_pct": round(reduction_pct, 0),
                "bed_area_mm2": round(bed, 1),
            }
    return best


def diagnose_workspace(w: Any) -> dict[str, Any]:
    """Run the built-in Print Doctor + Smart Tool Advisor over the live Workspace."""
    from .geometry.mesh_prep import analyze_sculpt_printability

    with w.lock:
        d = w.design
        mode = w.project.data.settings.creation_mode
        printer = w.project.printer
        rules = w.project.data.rules
        bed = tuple(float(v) for v in printer.bed)
        pending = w.pending()
        sculpts_prepared = w._prepared_sculpts()
        has_cad = bool(w.last_good and w.last_good.parts)
        concepts_count = len(w.concepts.items)
        source_cid = ""
        for sm, _ in sculpts_prepared:
            if sm.concept_id:
                source_cid = sm.concept_id
                break
        if not source_cid and w.concepts.items:
            latest_char = next((c for c in reversed(w.concepts.items) if c.mode == "character"), None)
            if latest_char is not None:
                source_cid = latest_char.id
        source_c = w.concepts.get(source_cid) if source_cid else None
        source_is_3d_draft = bool(source_c is not None and w.concepts.draft_glb_path(source_c.id))
        source_has_4view_2d = bool(
            source_c is not None and not source_is_3d_draft and w.concepts.has_multiview(source_c.id)
        )

    checks_rep = w.checks()
    part_findings: list[dict[str, Any]] = list(checks_rep.get("part") or [])

    issues: list[DoctorIssue] = []
    advisor: list[ToolRecommendation] = []
    metrics: dict[str, Any] = {
        "printer_name": printer.name,
        "printer_bed_mm": [round(bed[0], 1), round(bed[1], 1), round(bed[2], 1)],
        "printer_slots": int(printer.slots),
        "sculpt_count": len(sculpts_prepared),
        "cad_body_count": len(d.bodies) if has_cad else 0,
        "source_concept_id": source_cid,
        "source_concept_title": source_c.title if source_c is not None else "",
        "source_concept_has_4view_2d": source_has_4view_2d,
        "source_concept_is_3d_draft": source_is_3d_draft,
    }

    has_geometry = bool(sculpts_prepared or has_cad)

    # ---------- Character Mode Sculpt Diagnostics ----------
    if sculpts_prepared:
        all_parts = [p for _, ps in sculpts_prepared for p in ps.parts]
        max_ov = float(rules.max_overhang)
        nozzle_dia = float(printer.nozzles[0].dia) if printer.nozzles else float(rules.nozzle)
        pr = analyze_sculpt_printability(all_parts, max_overhang_deg=max_ov)
        rough = _measure_mesh_roughness(all_parts)
        try:
            from .geometry.print_estimate import analyze_thin_features, estimate_print
            thin_all = analyze_thin_features(all_parts, nozzle_mm=nozzle_dia)
        except Exception:  # noqa: BLE001
            analyze_thin_features = None  # type: ignore[assignment]
            estimate_print = None  # type: ignore[assignment]
            thin_all = None

        bmin = [min(ps.bbox_min[i] for _, ps in sculpts_prepared) for i in range(3)]
        bmax = [max(ps.bbox_max[i] for _, ps in sculpts_prepared) for i in range(3)]
        dims = [round(bmax[i] - bmin[i], 1) for i in range(3)]
        metrics.update({
            "dimensions_mm": dims,
            "component_count": int(pr["component_count"]),
            "seated_count": int(pr["seated_count"]),
            "floating_count": int(pr["floating_count"]),
            "bed_area_mm2": round(float(pr["total_bed_area_mm2"]), 1),
            "overhang_area_mm2": round(float(pr["overhang_area_mm2"]), 1),
            "overhang_pct": float(pr.get("overhang_pct") or 0.0),
            "jagged_pct": float(rough["jagged_pct"]),
            "needle_vertices": int(rough["needle_vertices"]),
            **(
                {
                    "thin_pct": float(thin_all["thin_pct"]),
                    "thin_area_mm2": float(thin_all["thin_area_mm2"]),
                    "nozzle_mm": round(nozzle_dia, 2),
                }
                if thin_all is not None else {"nozzle_mm": round(nozzle_dia, 2)}
            ),
        })

        # If this sculpt came from a single-view 2D concept (pre-4-view upgrade), recommend upgrading to a 4-view 2D
        # Design Document (Front/Back/Left/Right 2D renders) so Hunyuan3D-2mv sculpts true to every side!
        if source_c is not None and not source_is_3d_draft and not source_has_4view_2d:
            first_sid = sculpts_prepared[0][0].id
            short_desc = (source_c.summary or source_c.title).replace('"', "'")[:240]
            advisor.append(
                ToolRecommendation(
                    id=f"adv_upgrade_4view_2d:{source_c.id}",
                    title="Upgrade to 4-View 2D Design Document",
                    reason=(
                        f"{source_c.id} only has a single Front 2D render. Generate Back, Left & Right 2D renders first "
                        "so multi-view 3D sculpting (Hunyuan3D-2mv) matches every side of your design."
                    ),
                    category="workflow",
                    action=DoctorAction(
                        id="upgrade_4view_2d",
                        label="Upgrade 2D Design",
                        summary=f"Synthesize Back, Left & Right 2D renders from {source_c.id} into an 8-view 2D Design Document.",
                        kind="ai",
                        tool="propose_character_design",
                        target_id=source_c.id,
                        params={"from_concept_id": source_c.id, "repaint": False, "turnaround": True},
                        ai_prompt=(
                            f'Upgrade concept {source_c.id} ("{source_c.title}") into a full 8-view 2D Design Document '
                            f'(Front, Back, Left Side, Right Side 2D renders + Z=0 engineering views) by calling '
                            f'propose_character_design(title="{source_c.title} (4-View 2D)", prompt="{short_desc}", '
                            f'from_concept_id="{source_c.id}", repaint=False, turnaround=True). Wait via wait_for_character_job '
                            f'until done, visually inspect all 4 2D sides with look_at_concept, and wait for my approval '
                            f'before rebuilding {first_sid} with all 4 2D views!'
                        ),
                    ),
                )
            )

        # Always recommend inspecting the 3D Model 8-View Check (and comparing against the 2D Design Document!)
        advisor.append(
            ToolRecommendation(
                id="adv_8view_sheet",
                title="Inspect 3D Model 8-View Check",
                reason="Compare Front, Back, Left, Right, 3/4 Hero, Top, Bottom Z=0 Bed Contact, and Printability Specs of the 3D sculpt against your 2D Design Document.",
                category="inspect",
                action=DoctorAction(
                    id="open_8view_sheet",
                    label="Open 3D Check",
                    summary="Open the 3D Model 8-View Check (with 1-click toggle to compare against the 2D Design Document).",
                    kind="view",
                    tool="render_preview",
                    params={"view": "sheet", "size": 1200},
                ),
            )
        )

        for sm, ps in sculpts_prepared:
            sid = sm.id
            prep = sm.prep
            s_pr = analyze_sculpt_printability(ps.parts, max_overhang_deg=max_ov)
            s_rough = _measure_mesh_roughness(ps.parts)
            sdx = float(ps.bbox_max[0] - ps.bbox_min[0])
            sdy = float(ps.bbox_max[1] - ps.bbox_min[1])
            sdz = float(ps.bbox_max[2] - ps.bbox_min[2])
            is_flexi = int(prep.flexi_segments) > 0 or int(s_pr["component_count"]) > 1

            # 1. Non-manifold mesh
            if not ps.watertight:
                issues.append(
                    DoctorIssue(
                        id=f"manifold:{sid}",
                        code="manifold",
                        severity="fail",
                        title=f"{sm.name}: Non-manifold mesh",
                        detail="Open or non-manifold edges detected; slicers may drop walls or mis-slice infill.",
                        target_id=sid,
                        actions=[
                            DoctorAction(
                                id="repair_manifold",
                                label="Auto-Repair Manifold",
                                summary="Run deterministic manifold healing and drop loose non-manifold scraps.",
                                kind="instant",
                                tool="update_mesh_prep",
                                target_id=sid,
                                params={"print_cleanup": "auto", "flatten_bottom_mm": max(float(prep.flatten_bottom_mm), 0.4)},
                                safe_auto=True,
                            ),
                        ],
                    )
                )

            # 2. Floating parts / low bed adhesion
            n_float = int(s_pr["floating_count"])
            n_comp = int(s_pr["component_count"])
            bed_area = float(s_pr["total_bed_area_mm2"])
            min_pad = float(s_pr["min_component_bed_area_mm2"])
            if n_float > 0 or bed_area < 25.0:
                next_flat = round(min(2.4, max(float(prep.flatten_bottom_mm) + 0.6, 1.0)), 2)
                acts = [
                    DoctorAction(
                        id="seat_flat_on_bed",
                        label=f"Flatten Z=0 ({next_flat:g} mm)",
                        summary=f"Trim {next_flat:g} mm off the underside to seat {sm.name} squarely on the build plate.",
                        kind="instant",
                        tool="update_mesh_prep",
                        target_id=sid,
                        params={"flatten_bottom_mm": next_flat},
                        safe_auto=True,
                    ),
                ]
                if not is_flexi and prep.base_style == "none":
                    acts.append(
                        DoctorAction(
                            id="add_display_base",
                            label="Add Round Base",
                            summary="Add a flush 2.5 mm round display plinth on Z=0 for guaranteed bed adhesion.",
                            kind="instant",
                            tool="update_mesh_prep",
                            target_id=sid,
                            params={"base_style": "round", "base_height_mm": 2.5, "base_margin_mm": 4.0},
                            safe_auto=False,
                        )
                    )
                issues.append(
                    DoctorIssue(
                        id=f"bed_contact:{sid}",
                        code="bed_contact",
                        severity="fail",
                        title="Floating parts or tiny bed contact",
                        detail=f"{n_float}/{n_comp} part(s) float above Z=0 (contact {bed_area:.0f} mm²). First layer will fail to stick.",
                        target_id=sid,
                        slicer_tip="Alternatively add a 5 mm outer brim in your slicer.",
                        actions=acts,
                    )
                )
            elif min_pad < 12.0 or (not is_flexi and prep.base_style == "none" and sdz >= 45.0 and bed_area < 140.0):
                next_flat = round(min(2.0, max(float(prep.flatten_bottom_mm) + 0.5, 0.9)), 2)
                acts = [
                    DoctorAction(
                        id="seat_flat_on_bed",
                        label=f"Widen Bed Pad ({next_flat:g} mm)",
                        summary=f"Increase flat bottom trim to {next_flat:g} mm to enlarge first-layer contact.",
                        kind="instant",
                        tool="update_mesh_prep",
                        target_id=sid,
                        params={"flatten_bottom_mm": next_flat},
                        safe_auto=True,
                    ),
                ]
                if not is_flexi and prep.base_style == "none":
                    acts.append(
                        DoctorAction(
                            id="add_display_base",
                            label="Add Round Base",
                            summary="Add a sleek 2.5 mm round display plinth under the feet for tip-free stability.",
                            kind="instant",
                            tool="update_mesh_prep",
                            target_id=sid,
                            params={"base_style": "round", "base_height_mm": 2.5, "base_margin_mm": 4.0},
                            safe_auto=False,
                        )
                    )
                issues.append(
                    DoctorIssue(
                        id=f"bed_contact:{sid}",
                        code="bed_contact",
                        severity="warn",
                        title="Narrow Z=0 bed footprint",
                        detail=f"First-layer contact is {bed_area:.0f} mm² (smallest pad {min_pad:.1f} mm²); tall prints may tip mid-print.",
                        target_id=sid,
                        slicer_tip="A 4–5 mm brim in Bambu/PrusaSlicer also prevents tipping.",
                        actions=acts,
                    )
                )

            # 3. Surface spikes / unprintable jagged SDF noise (ONLY if actually rough!)
            jagged_pct = float(s_rough["jagged_pct"])
            needles = int(s_rough["needle_vertices"])
            if prep.print_cleanup == "off" and (jagged_pct >= 1.2 or needles >= 40):
                issues.append(
                    DoctorIssue(
                        id=f"surface_spikes:{sid}",
                        code="surface_spikes",
                        severity="warn",
                        title="Jagged spikes / rough fuzz detected",
                        detail=f"{jagged_pct:.1f}% jagged surface zone ({needles} needle tips). Surgical cleanup removes spikes while keeping carved texture crisp.",
                        target_id=sid,
                        actions=[
                            DoctorAction(
                                id="surgical_spike_cleanup",
                                label="Run Surgical Cleanup",
                                summary="Apply texture-preserving surgical spike & sawtooth cleanup (keeps buckles, bows, eyes & fur sharp).",
                                kind="instant",
                                tool="update_mesh_prep",
                                target_id=sid,
                                params={"print_cleanup": "auto"},
                                safe_auto=True,
                            ),
                        ],
                    )
                )
            elif prep.print_cleanup != "strong" and jagged_pct >= 6.0 and needles >= 180:
                issues.append(
                    DoctorIssue(
                        id=f"surface_spikes:{sid}",
                        code="surface_spikes",
                        severity="warn",
                        title="Heavy surface noise remaining",
                        detail=f"{jagged_pct:.1f}% high-chaos mesh noise ({needles} sharp tips) still present.",
                        target_id=sid,
                        actions=[
                            DoctorAction(
                                id="strong_surface_cleanup",
                                label="Deep OpenVDB Remesh",
                                summary="Run finer 0.28 mm OpenVDB close+open cleanup (may soften very fine details; undoable).",
                                kind="instant",
                                tool="update_mesh_prep",
                                target_id=sid,
                                params={"print_cleanup": "strong"},
                                safe_auto=False,
                            ),
                        ],
                    )
                )

            # 4. Steep overhangs (report the exact effective angle evaluated by mesh_prep)
            ov_area = float(s_pr["overhang_area_mm2"])
            ov_pct = float(s_pr.get("overhang_pct") or 0.0)
            ov_deg = float(s_pr.get("overhang_deg") or max_ov)
            if (ov_area > 180.0 and ov_pct >= 2.0) or ov_area > 400.0:
                ov_acts: list[DoctorAction] = []
                best_ori = (
                    None
                    if is_flexi
                    else _find_best_orientation(
                        ps.parts,
                        (float(prep.rotate_x), float(prep.rotate_y), float(prep.rotate_z)),
                        max_overhang_deg=max_ov,
                    )
                )
                if best_ori is not None:
                    ov_acts.append(
                        DoctorAction(
                            id="optimize_orientation",
                            label=f"{best_ori['label']} (-{best_ori['reduction_pct']:.0f}%)",
                            summary=(
                                f"Re-orient {sm.name} to cut >{ov_deg:.0f}° overhangs from "
                                f"{best_ori['overhang_before_mm2']:.0f} to {best_ori['overhang_after_mm2']:.0f} mm²."
                            ),
                            kind="instant",
                            tool="update_mesh_prep",
                            target_id=sid,
                            params={
                                "rotate_x": best_ori["rotate_x"],
                                "rotate_y": best_ori["rotate_y"],
                                "rotate_z": best_ori["rotate_z"],
                            },
                            safe_auto=False,
                        )
                    )
                if not is_flexi and prep.base_style == "none" and bed_area < 280.0:
                    ov_acts.append(
                        DoctorAction(
                            id="add_display_base",
                            label="Add Round Base",
                            summary="Add a flush round base to stabilize the print if using tree supports.",
                            kind="instant",
                            tool="update_mesh_prep",
                            target_id=sid,
                            params={"base_style": "round", "base_height_mm": 2.5, "base_margin_mm": 4.0},
                            safe_auto=False,
                        )
                    )
                ov_acts.append(
                    DoctorAction(
                        id="ai_fix_overhangs",
                        label="Ask AI to Tuck Pose",
                        summary="Ask the AI to inspect all 8 views and tighten overhanging arms/props while keeping sculpted texture.",
                        kind="ai",
                        tool="chat",
                        target_id=sid,
                        ai_prompt=(
                            f'Inspect all 8 views of {sid} ("{sm.name}") with render_preview(view="sheet") and '
                            f"reduce its {ov_area:.0f} mm² ({ov_pct:.1f}%) steep >{ov_deg:.0f}° overhangs while "
                            "preserving all crisp sculpted texture (keep print_cleanup='auto')."
                        ),
                    )
                )
                issues.append(
                    DoctorIssue(
                        id=f"overhang:{sid}",
                        code="overhang",
                        severity="warn",
                        title=f"Steep overhangs (>{ov_deg:.0f}°)",
                        detail=f"{ov_area:.0f} mm² ({ov_pct:.1f}% of surface) steeper than {ov_deg:.0f}°.",
                        target_id=sid,
                        slicer_tip="Enable Organic / Tree supports (auto, on build plate only) in your slicer for clean removal.",
                        actions=ov_acts,
                    )
                )

            # 4b. Mesh-native thin walls / fragile tips (< 2× nozzle diameter)
            if analyze_thin_features is not None:
                s_thin = analyze_thin_features(ps.parts, nozzle_mm=nozzle_dia)
                if float(s_thin["thin_pct"]) >= 1.5 or (float(s_thin["thin_pct"]) >= 0.8 and float(s_thin["thin_area_mm2"]) >= 60.0):
                    scaled_h = round(min(float(bed[2]) * 0.92, max(sdz * 1.25, sdz + 15.0)), 1)
                    thin_acts: list[DoctorAction] = []
                    if scaled_h > sdz + 1.0:
                        thin_acts.append(
                            DoctorAction(
                                id="scale_up_thin_features",
                                label=f"Scale Up to {scaled_h:g} mm",
                                summary=f"Uniformly scale {sm.name} by +25% so thin tips clear {s_thin['min_wall_mm']:.1f} mm.",
                                kind="instant",
                                tool="update_mesh_prep",
                                target_id=sid,
                                params={"target_height_mm": scaled_h},
                                safe_auto=False,
                            )
                        )
                    issues.append(
                        DoctorIssue(
                            id=f"thin_walls:{sid}",
                            code="thin_walls",
                            severity="warn",
                            title=f"Thin walls (<{s_thin['min_wall_mm']:.1f} mm)",
                            detail=(
                                f"{s_thin['thin_pct']:.1f}% of surface ({s_thin['thin_area_mm2']:.0f} mm²) is thinner than "
                                f"2× your {nozzle_dia:.2g} mm nozzle (min ~{s_thin['min_thickness_mm']:.2f} mm)."
                            ),
                            target_id=sid,
                            slicer_tip="Enable Arachne perimeter generator / 'Detect thin walls' in your slicer, or scale up.",
                            actions=thin_acts,
                        )
                    )

            # 4c. Multicolor printer-slot overflow & purge waste advisory
            n_painted_slots = 1
            if estimate_print is not None:
                try:
                    s_est = estimate_print(
                        ps.parts,
                        printer_id=printer.id,
                        printer_slots=int(printer.slots),
                        layer_mm=float(rules.layer),
                        nozzle_mm=nozzle_dia,
                        density_kg_m3=float(rules.density),
                    )
                    n_used = len(s_est.get("slots") or [])
                    n_painted_slots = max(1, n_used)
                    if n_used > int(printer.slots):
                        issues.append(
                            DoctorIssue(
                                id=f"filament_slots:{sid}",
                                code="filament_slots",
                                severity="warn",
                                title=f"Uses {n_used} colours ({printer.slots}-slot printer)",
                                detail=(
                                    f"{sm.name} is painted with {n_used} filament slots, exceeding {printer.name}'s "
                                    f"{printer.slots}-slot capacity. Merge an accent colour in Color & Export."
                                ),
                                target_id=sid,
                                slicer_tip="Open Color & Export → Sculpt Palette to merge a minor accent slot in 1 click.",
                                actions=[],
                            )
                        )
                    elif float(s_est["purge_g"]) > 0.6 * max(1.0, float(s_est["model_g"])) and n_used >= 3:
                        # Recommend merging the minor slot with highest swap savings if one exists
                        best_merge = max(
                            (sl for sl in s_est["slots"] if sl["slot"] != 1),
                            key=lambda sl: sl["swaps_saved_if_removed"],
                            default=None,
                        )
                        if best_merge and best_merge["swaps_saved_if_removed"] > 0:
                            advisor.append(
                                ToolRecommendation(
                                    id=f"adv_purge_tip:{sid}",
                                    title=f"Cut ~{best_merge['purge_g_saved_if_removed']:.0f} g Purge Waste",
                                    reason=(
                                        f"Multicolor purging adds ~{s_est['purge_g']:.0f} g ({s_est['swaps']:,} swaps). "
                                        f"Merging Slot {best_merge['slot']} in Color & Export saves ~{best_merge['swaps_saved_if_removed']:,} swaps."
                                    ),
                                    category="finish",
                                    action=DoctorAction(
                                        id="ai_optimize_palette",
                                        label="Ask AI to Simplify",
                                        summary="Ask AI to inspect the palette or merge minor accent colours cleanly.",
                                        kind="ai",
                                        tool="chat",
                                        target_id=sid,
                                        ai_prompt=(
                                            f"Review the multicolor palette of {sid} ({n_used} slots, ~{s_est['purge_g']:.0f} g purge waste) "
                                            "and suggest which accent colour could be merged without hurting the look."
                                        ),
                                    ),
                                )
                            )
                except Exception:  # noqa: BLE001
                    pass

            # 5. Exceeds printer bed
            if sdx > bed[0] + 0.1 or sdy > bed[1] + 0.1 or sdz > bed[2] + 0.1:
                ratio = min(bed[0] / max(sdx, 1e-3), bed[1] / max(sdy, 1e-3), bed[2] / max(sdz, 1e-3))
                safe_h = round(max(15.0, sdz * ratio * 0.92), 1)
                issues.append(
                    DoctorIssue(
                        id=f"bed:{sid}",
                        code="bed",
                        severity="fail",
                        title=f"Exceeds {printer.name} bed",
                        detail=f"Model is {sdx:.1f} × {sdy:.1f} × {sdz:.1f} mm; bed is {bed[0]:.0f} × {bed[1]:.0f} × {bed[2]:.0f} mm.",
                        target_id=sid,
                        actions=[
                            DoctorAction(
                                id="fit_to_printer_bed",
                                label=f"Scale to Fit ({safe_h:g} mm H)",
                                summary=f"Uniformly scale {sm.name} to {safe_h:g} mm tall (92% of bed envelope).",
                                kind="instant",
                                tool="update_mesh_prep",
                                target_id=sid,
                                params={"target_height_mm": safe_h},
                                safe_auto=True,
                            ),
                        ],
                    )
                )
            elif not is_flexi and sdz < 22.0 and prep.target_height_mm > 0:
                issues.append(
                    DoctorIssue(
                        id=f"scale_tiny:{sid}",
                        code="scale",
                        severity="warn",
                        title="Very small print height",
                        detail=f"{sm.name} is only {sdz:.1f} mm tall — fine sculpted features may be smaller than a {nozzle_dia:.2g} mm nozzle.",
                        target_id=sid,
                        actions=[
                            DoctorAction(
                                id="scale_recommended_height",
                                label="Scale to 65 mm",
                                summary=f"Scale uniformly to 65 mm tall so carved features resolve cleanly on a {nozzle_dia:.2g} mm nozzle.",
                                kind="instant",
                                tool="update_mesh_prep",
                                target_id=sid,
                                params={"target_height_mm": 65.0},
                                safe_auto=False,
                            ),
                        ],
                    )
                )

            # ---------- Smart Tool Advisor (Character Mode) ----------
            if prep.base_style == "none" and not is_flexi:
                advisor.append(
                    ToolRecommendation(
                        id=f"adv_base:{sid}",
                        title="Add Round Display Plinth",
                        reason=f"Seats {sm.name} on a flush 2.5 mm collectible stand for rock-solid bed adhesion and display balance.",
                        category="finish",
                        action=DoctorAction(
                            id="add_display_base",
                            label="Add Round Base",
                            summary="Add a 2.5 mm tall round base with 4 mm margin.",
                            kind="instant",
                            tool="update_mesh_prep",
                            target_id=sid,
                            params={"base_style": "round", "base_height_mm": 2.5, "base_margin_mm": 4.0},
                        ),
                    )
                )
            elif prep.base_style != "none":
                advisor.append(
                    ToolRecommendation(
                        id=f"adv_rm_base:{sid}",
                        title="Remove Display Base",
                        reason=f"Return {sm.name} to direct flat-on-bed printing without a plinth.",
                        category="finish",
                        action=DoctorAction(
                            id="remove_display_base",
                            label="Remove Base",
                            summary="Set base_style='none' and seat feet directly on Z=0.",
                            kind="instant",
                            tool="update_mesh_prep",
                            target_id=sid,
                            params={"base_style": "none"},
                        ),
                    )
                )

            if prep.print_cleanup != "auto":
                advisor.append(
                    ToolRecommendation(
                        id=f"adv_surgical:{sid}",
                        title="Texture-Preserving Surgical Cleanup",
                        reason="Removes floating shards and sharp spikes while leaving carved buckles, bows, eyes & fur untouched.",
                        category="repair",
                        action=DoctorAction(
                            id="surgical_spike_cleanup",
                            label="Use Surgical Cleanup",
                            summary="Switch print_cleanup to texture-preserving 'auto' mode.",
                            kind="instant",
                            tool="update_mesh_prep",
                            target_id=sid,
                            params={"print_cleanup": "auto"},
                        ),
                    )
                )
            else:
                advisor.append(
                    ToolRecommendation(
                        id=f"adv_raw_mesh:{sid}",
                        title="Compare Raw Unsmoothed Mesh",
                        reason="Keep 100% raw sculpted vertices with only disconnected floating crumbs removed.",
                        category="repair",
                        action=DoctorAction(
                            id="disable_cleanup",
                            label="Switch to Raw Mesh",
                            summary="Set print_cleanup='off' (undoable in 1 click).",
                            kind="instant",
                            tool="update_mesh_prep",
                            target_id=sid,
                            params={"print_cleanup": "off"},
                        ),
                    )
                )

            if printer.slots > 1 and prep.color_mode == "single" and n_painted_slots <= 1:
                advisor.append(
                    ToolRecommendation(
                        id=f"adv_multicolor:{sid}",
                        title=f"Enable Multi-Color ({printer.slots}-Slot)",
                        reason=f"Your {printer.name} has {printer.slots} filament slots — enable MMU3/AMS multi-color mapping.",
                        category="finish",
                        action=DoctorAction(
                            id="enable_multicolor",
                            label="Enable Multi-Color",
                            summary=f"Switch {sm.name} to multicolor mode across up to {min(5, printer.slots)} slots.",
                            kind="instant",
                            tool="update_mesh_prep",
                            target_id=sid,
                            params={"color_mode": "multicolor", "max_colors": min(5, int(printer.slots))},
                        ),
                    )
                )

            if not is_flexi and max(sdx, sdy) / max(sdz, 1.0) >= 1.55:
                advisor.append(
                    ToolRecommendation(
                        id=f"adv_flexi:{sid}",
                        title="Convert to Print-in-Place Flexi",
                        reason="Elongated horizontal silhouette detected — add 5 fin-safe ±24° articulated chain-link joints.",
                        category="finish",
                        action=DoctorAction(
                            id="convert_to_flexi",
                            label="Add 5 Flexi Links",
                            summary="Cut 5 fin-safe horizontal print-in-place flexi hinges (0.45 mm gap).",
                            kind="instant",
                            tool="update_mesh_prep",
                            target_id=sid,
                            params={"flexi_segments": 5, "flexi_clearance_mm": 0.45, "flatten_bottom_mm": max(float(prep.flatten_bottom_mm), 0.5)},
                        ),
                    )
                )

            if not is_flexi and not prep.keychain_loop and sdz <= 65.0:
                advisor.append(
                    ToolRecommendation(
                        id=f"adv_keychain:{sid}",
                        title="Add Keychain / Ornament Loop",
                        reason=f"Compact {sdz:.0f} mm height — add a reinforced Ø4.5 mm top hanging eyelet.",
                        category="finish",
                        action=DoctorAction(
                            id="add_keychain_loop",
                            label="Add Keychain Loop",
                            summary="Union a reinforced Ø4.5 mm eyelet onto the top of the model.",
                            kind="instant",
                            tool="update_mesh_prep",
                            target_id=sid,
                            params={"keychain_loop": True, "keychain_hole_mm": 4.5},
                        ),
                    )
                )

    # ---------- Engineer Mode CAD Diagnostics ----------
    if pending:
        issues.append(
            DoctorIssue(
                id="cad:stale_build",
                code="stale",
                severity="warn",
                title=f"{len(pending)} unbuilt CAD change(s)",
                detail="Parameters, sketches, or features changed since the last OpenCascade rebuild.",
                actions=[
                    DoctorAction(
                        id="rebuild_model",
                        label="Rebuild Model Now",
                        summary="Run OpenCascade rebuild and refresh all print checks.",
                        kind="instant",
                        tool="update",
                        safe_auto=True,
                    ),
                ],
            )
        )

    if has_cad:
        used_slots = {f.slot for f in d.filaments}
        unassigned = [b.id for b in d.bodies if b.filament is None or b.filament not in used_slots]
        if unassigned and len(d.bodies) > 0 and (len(d.filaments) > 0 or len(d.bodies) > 1):
            issues.append(
                DoctorIssue(
                    id="cad:filaments",
                    code="filament",
                    severity="warn",
                    title="Unassigned body filament(s)",
                    detail=f"Bodies {', '.join(unassigned)} are not assigned to an active filament slot.",
                    actions=[
                        DoctorAction(
                            id="assign_default_filaments",
                            label="Auto-Assign Filaments",
                            summary="Ensure Slot 1 exists and assign unassigned bodies cleanly.",
                            kind="instant",
                            tool="apply_changes",
                            params={"bodies": unassigned},
                            safe_auto=True,
                        ),
                    ],
                )
            )

        for f in part_findings:
            code = str(f.get("code") or "")
            status = str(f.get("status") or "ok")
            if status == "ok" or code in ("manifold", "bed_contact", "overhang", "mass", "rules"):
                continue
            if sculpts_prepared and code == "bed":
                continue
            refs = list(f.get("refs") or [])
            ref_txt = f" ({', '.join(refs)})" if refs else ""
            issues.append(
                DoctorIssue(
                    id=f"cad:{code}:{f.get('title')}",
                    code=code,
                    severity="fail" if status == "fail" else "warn",
                    title=str(f.get("title") or code),
                    detail=str(f.get("detail") or ""),
                    target_id=refs[0] if refs else "",
                    actions=[
                        DoctorAction(
                            id=f"ai_fix_{code}",
                            label="Ask AI to Fix",
                            summary=f"Prompt AI to repair {f.get('title')}{ref_txt} using parametric CAD ops.",
                            kind="ai",
                            tool="chat",
                            target_id=refs[0] if refs else "",
                            ai_prompt=(
                                f'Fix print check "{f.get("title")}" ({status}): {f.get("detail")}.'
                                f'{(" Affected: " + ", ".join(refs) + ".") if refs else ""} '
                                'Inspect with get_model, render_preview(view="sheet"), and run_checks, fix cleanly with apply_changes, and verify with run_checks.'
                            ),
                        )
                    ],
                )
            )

        if len(d.bodies) > 1 and len(d.layout) == 0:
            advisor.append(
                ToolRecommendation(
                    id="adv_plan_plates",
                    title="Auto-Plan Multi-Body Print Plates",
                    reason=f"You have {len(d.bodies)} bodies — arrange them cleanly onto color-grouped plates for 3MF export.",
                    category="workflow",
                    action=DoctorAction(
                        id="ai_plan_plates",
                        label="Plan Plates with AI",
                        summary="Ask the AI to lay out every solid onto color-grouped print plates.",
                        kind="ai",
                        tool="chat",
                        ai_prompt="Lay out all bodies onto optimal color-grouped print plates using set_print_item / set_plate and verify with print_layout.",
                    ),
                )
            )

    if not has_geometry:
        if mode == "character":
            advisor.append(
                ToolRecommendation(
                    id="adv_start_char",
                    title="Start an 8-View Character Design",
                    reason=(
                        "Describe a figurine, bust, keychain, or flexi creature — Character Mode automatically "
                        "renders Front, Back, Left, Right + Z=0 engineering views before sculpting."
                    ),
                    category="workflow",
                    action=DoctorAction(
                        id="ai_start_character",
                        label="Propose 8-View Design",
                        summary="Open AI chat ready to propose an 8-view Character Mode design.",
                        kind="ai",
                        tool="propose_character_design",
                        ai_prompt=(
                            "Let's create a new Character Mode design. Ask me what character or flexi creature I want, "
                            "and when I tell you, propose an 8-view Design Document (Front, Back, Left, Right + engineering views)."
                        ),
                    ),
                )
            )
        else:
            advisor.append(
                ToolRecommendation(
                    id="adv_start_cad",
                    title="Create a Parametric CAD Part",
                    reason="Use sketches, extrusions, or ask the AI for a 4-view engineered blueprint first.",
                    category="workflow",
                    action=DoctorAction(
                        id="ai_start_cad",
                        label="Start with AI Blueprint",
                        summary="Ask the AI to design a parametric part for your printer.",
                        kind="ai",
                        tool="propose_concept",
                        ai_prompt="Let's design a parametric 3D-printable part in Engineer Mode. Ask me what I want to build and its key dimensions.",
                    ),
                )
            )

    # ---------- Compute Overall Printability Health Score ----------
    score = 100
    n_fail = 0
    n_warn = 0
    for iss in issues:
        if iss.severity == "fail":
            n_fail += 1
            score -= 32
        else:
            n_warn += 1
            score -= 12
    score = max(0, min(100, score)) if has_geometry else 100

    safe_auto_actions = [
        a
        for iss in issues
        for a in iss.actions
        if a.kind == "instant" and a.safe_auto
    ]
    # Deduplicate safe auto fixes by (action.id, target_id)
    seen_auto: set[tuple[str, str]] = set()
    unique_auto: list[DoctorAction] = []
    for a in safe_auto_actions:
        k = (a.id, a.target_id)
        if k not in seen_auto:
            seen_auto.add(k)
            unique_auto.append(a)

    if not has_geometry:
        grade: Literal["ready", "attention", "blocked"] = "ready"
        summary = (
            f"No 3D model built yet ({concepts_count} concept{'s' if concepts_count != 1 else ''} ready)"
            if concepts_count
            else "Empty workspace — ready to design"
        )
    elif n_fail > 0:
        grade = "blocked"
        summary = (
            f"{n_fail} critical print issue{'s' if n_fail != 1 else ''}"
            + (f" ({len(unique_auto)} auto-fixable in 1 click)" if unique_auto else "")
        )
    elif n_warn > 0:
        grade = "attention"
        summary = (
            f"{n_warn} print warning{'s' if n_warn != 1 else ''}"
            + (f" ({len(unique_auto)} auto-fixable in 1 click)" if unique_auto else " — review tips below")
        )
    else:
        grade = "ready"
        summary = "All print checks pass — ready to export & slice"

    return {
        "score": score,
        "grade": grade,
        "summary": summary,
        "mode": mode,
        "has_geometry": has_geometry,
        "can_auto_fix_count": len(unique_auto),
        "issues": [iss.to_dict() for iss in issues],
        "advisor": [rec.to_dict() for rec in advisor[:6]],
        "metrics": metrics,
    }


def apply_doctor_fix(
    w: Any,
    actor: str,
    *,
    action_id: str = "",
    target_id: str = "",
    params: dict[str, Any] | None = None,
    fix_all_safe: bool = False,
) -> dict[str, Any]:
    """Execute one or all safe deterministic Print Doctor fixes with full undo checkpoint support."""
    report_before = diagnose_workspace(w)
    to_run: list[dict[str, Any]] = []

    if fix_all_safe:
        seen: set[tuple[str, str]] = set()
        for iss in report_before["issues"]:
            for act in iss.get("actions", []):
                if act.get("kind") == "instant" and act.get("safe_auto"):
                    k = (str(act["id"]), str(act.get("target_id") or ""))
                    if k not in seen:
                        seen.add(k)
                        to_run.append(act)
    else:
        aid = action_id.strip()
        tid = target_id.strip()
        # Look up matching action in current issues or advisor (authoritative server-side parameters!)
        all_acts = [
            *(a for iss in report_before["issues"] for a in iss.get("actions", [])),
            *(r["action"] for r in report_before["advisor"]),
        ]
        found = next(
            (
                a
                for a in all_acts
                if a.get("kind") == "instant"
                and a.get("id") == aid
                and (not tid or str(a.get("target_id") or "") == tid)
            ),
            None,
        )
        if found is None:
            # Allow direct explicit deterministic tool invocations from MCP/UI when valid
            if aid in {
                "repair_manifold",
                "seat_flat_on_bed",
                "add_display_base",
                "remove_display_base",
                "surgical_spike_cleanup",
                "strong_surface_cleanup",
                "disable_cleanup",
                "optimize_orientation",
                "fit_to_printer_bed",
                "scale_recommended_height",
                "enable_multicolor",
                "convert_to_flexi",
                "add_keychain_loop",
                "rebuild_model",
                "assign_default_filaments",
            }:
                tool = "update" if aid == "rebuild_model" else ("apply_changes" if aid == "assign_default_filaments" else "update_mesh_prep")
                found = {
                    "id": aid,
                    "label": aid.replace("_", " ").title(),
                    "kind": "instant",
                    "tool": tool,
                    "target_id": tid or (w.design.sculpts[0].id if w.design.sculpts else ""),
                    "params": dict(params or {}),
                }
            else:
                raise ValueError(f"Unknown or non-instant Print Doctor action: {action_id!r}")
        if params:
            merged = dict(found.get("params") or {})
            merged.update(params)
            found = {**found, "params": merged}
        to_run.append(found)

    if not to_run:
        return {
            "applied": [],
            "message": "No safe automatic fixes needed — your model is already in good shape.",
            "tree": w.tree(),
            "checks": w.checks(),
            "doctor": report_before,
        }

    # Coalesce multiple `update_mesh_prep` patches targeting the same sculpt into ONE atomic undoable step!
    sculpt_patches: dict[str, tuple[dict[str, Any], list[str]]] = {}
    other_actions: list[dict[str, Any]] = []
    for act in to_run:
        if act.get("tool") == "update_mesh_prep":
            sid = str(act.get("target_id") or (w.design.sculpts[0].id if w.design.sculpts else ""))
            if not sid:
                continue
            cur_patch, cur_labels = sculpt_patches.setdefault(sid, ({}, []))
            cur_patch.update(dict(act.get("params") or {}))
            cur_labels.append(str(act.get("label") or act.get("id")))
        else:
            other_actions.append(act)

    applied: list[str] = []

    for sid, (patch, labels) in sculpt_patches.items():
        if not patch:
            continue
        w.update_sculpt_prep(actor, sid, patch)
        applied.extend(labels)

    for act in other_actions:
        aid = str(act.get("id") or "")
        if aid == "rebuild_model":
            w.update()
            applied.append("Rebuilt CAD model")
        elif aid == "assign_default_filaments":
            ops: list[dict[str, Any]] = []
            if not w.design.filaments:
                ops.append({"op": "set_filament", "slot": 1, "name": "PLA", "color": "#4f86c6", "material": "PLA", "nozzle": 0})
                default_slot = 1
            else:
                default_slot = w.design.filaments[0].slot
            used = {f.slot for f in w.design.filaments} | {default_slot}
            for b in w.design.bodies:
                if b.filament is None or b.filament not in used:
                    ops.append({"op": "edit_body", "id": b.id, "filament": default_slot})
            if ops:
                w.change(ops, actor=actor, message="Print Doctor: assign default filaments")
                applied.append("Assigned default filaments")

    report_after = diagnose_workspace(w)
    tree_after = w.tree()
    checks_after = w.checks()
    msg = (
        f"Applied {len(applied)} fix{'es' if len(applied) != 1 else ''}: {', '.join(applied)} "
        f"(Health {report_before['score']} → {report_after['score']}/100)"
        if applied
        else "No changes applied."
    )
    return {
        "applied": applied,
        "message": msg,
        "score_before": report_before["score"],
        "score_after": report_after["score"],
        "can_undo": bool(tree_after.get("undo")),
        "undo_label": tree_after.get("undo"),
        "tree": tree_after,
        "checks": checks_after,
        "doctor": report_after,
    }
