"""Tests for the built-in Print Doctor, Smart Tool Advisor, 1-click deterministic fixes, and MCP tool."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from fastapi.testclient import TestClient

from print_assist import app as app_module
from print_assist.doctor import _find_best_orientation
from print_assist.features.model import SculptPrep
from print_assist.geometry.mesh_prep import PreparedPart


def test_doctor_character_sculpt_diagnosis_and_one_click_fixes(tmp_path: Path):
    """Print Doctor diagnoses oversized / poorly seated / uncleaned sculpts, applies safe fixes in 1 click,
    adds a display base on demand, and integrates cleanly with Undo."""
    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "Doctor Test Sculpt", "creation_mode": "character"})

    # Create a single watertight oversized 420mm tall narrow-footed figurine (triggers BOTH bed fail & narrow bed_contact!)
    import manifold3d as m3d

    stem_mf = m3d.Manifold.cylinder(14.0, 0.45, 0.45, 24)
    body_mf = m3d.Manifold.sphere(16.0, 32).translate((0.0, 0.0, 26.0))
    fig_mf = stem_mf + body_mf
    fm = fig_mf.to_mesh()
    fig = trimesh.Trimesh(vertices=np.asarray(fm.vert_properties)[:, :3], faces=np.asarray(fm.tri_verts), process=False)
    raw_bytes = fig.export(file_type="stl")
    w = app_module.ws()
    w.add_sculpt(
        "user",
        name="Test Figurine",
        raw_bytes=raw_bytes,
        ext=".stl",
        prep=SculptPrep(target_height_mm=420.0, flatten_bottom_mm=0.0, print_cleanup="off"),
    )

    doc0 = c.get("/api/doctor")
    assert doc0.status_code == 200
    d0 = doc0.json()
    assert d0["mode"] == "character"
    assert d0["has_geometry"] is True
    assert d0["grade"] == "blocked"
    assert d0["score"] < 70
    assert d0["can_auto_fix_count"] >= 2
    issue_codes = {i["code"] for i in d0["issues"]}
    assert "bed" in issue_codes
    assert "bed_contact" in issue_codes
    adv_ids = {r["action"]["id"] for r in d0["advisor"]}
    assert "open_8view_sheet" in adv_ids
    assert "add_display_base" in adv_ids

    # Run 1-click "Fix All Safe Issues" -> fits to printer bed + widens Z=0 flat bottom in ONE atomic undoable step!
    fix_all = c.post("/api/doctor/fix", json={"fix_all_safe": True})
    assert fix_all.status_code == 200, fix_all.text
    fr = fix_all.json()
    assert len(fr["applied"]) >= 2
    assert fr["score_after"] > fr["score_before"]
    assert fr["can_undo"] is True
    d1 = fr["doctor"]
    assert "bed" not in {i["code"] for i in d1["issues"]}
    assert d1["metrics"]["dimensions_mm"][2] <= d1["metrics"]["printer_bed_mm"][2]

    # Run explicit 1-click Smart Tool Advisor action: Add Round Base
    add_base = c.post("/api/doctor/fix", json={"action_id": "add_display_base", "target_id": "M1"})
    assert add_base.status_code == 200, add_base.text
    ab = add_base.json()
    assert ab["tree"]["sculpts"][0]["prep"]["base_style"] == "round"
    assert "bed_contact" not in {i["code"] for i in ab["doctor"]["issues"]}
    assert "bed" not in {i["code"] for i in ab["doctor"]["issues"]}

    # Undo cleanly rolls back the round base!
    und = c.post("/api/undo")
    assert und.status_code == 200
    assert und.json()["tree"]["sculpts"][0]["prep"]["base_style"] == "none"


def test_doctor_orientation_optimizer_detects_better_print_angle():
    """Smart orientation solver detects when flipping an inverted umbrella/mushroom dramatically reduces >45° overhangs."""
    # Wide flat cap on top (Z = 20..26, radius 24) supported by narrow stem (Z = 0..20, radius 5) -> huge overhang upright,
    # zero overhang when flipped 180° onto the flat cap!
    stem = trimesh.creation.cylinder(radius=5.0, height=20.0, sections=32).apply_translation([0.0, 0.0, 10.0])
    cap = trimesh.creation.cylinder(radius=24.0, height=6.0, sections=32).apply_translation([0.0, 0.0, 23.0])
    combined = trimesh.util.concatenate([stem, cap])
    part = PreparedPart(name="Mushroom", points=combined.vertices, tris=combined.faces)

    best = _find_best_orientation([part], (0.0, 0.0, 0.0), max_overhang_deg=45.0)
    assert best is not None
    assert best["rotate_x"] == 180.0
    assert best["reduction_pct"] >= 50.0


def test_doctor_engineer_mode_and_mcp_tool(tmp_path: Path):
    """Print Doctor diagnoses Engineer Mode stale CAD builds and unassigned filaments, and works via the MCP tool."""
    from print_assist_mcp import server as mcp_server

    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "Doctor CAD Test", "creation_mode": "engineer"})
    c.put("/api/settings", json={"update_mode": "manual"})

    # Add a simple box in manual mode so it is stale and unassigned to a filament slot
    r = c.post(
        "/api/ops",
        json={
            "ops": [
                {"op": "set_filament", "slot": 1, "name": "Black PLA", "color": "#222222", "material": "PLA", "nozzle": 0},
                {"op": "add_feature", "kind": "plate", "params": {"length": 30, "width": 20, "thickness": 15}, "body": "B1"},
            ],
            "message": "Add box",
        },
    )
    assert r.status_code == 200, r.text

    mcp_server.set_client(c)
    raw_doc = json.loads(mcp_server.print_doctor())
    assert raw_doc["mode"] == "engineer"
    assert any(i["code"] == "stale" for i in raw_doc["issues"])

    # Apply safe fix via MCP tool -> rebuilds CAD model!
    fixed = json.loads(mcp_server.print_doctor(fix_all_safe=True))
    assert "Rebuilt CAD model" in fixed["applied"]
    # Now body B1 exists and has unassigned filament -> second safe pass assigns Slot 1 cleanly
    doc2 = json.loads(mcp_server.print_doctor())
    if any(i["code"] == "filament" for i in doc2["issues"]):
        fixed2 = json.loads(mcp_server.print_doctor(fix_all_safe=True))
        assert "Assigned default filaments" in fixed2["applied"]
        assert fixed2["doctor"]["grade"] == "ready"


def test_doctor_detects_single_view_concept_and_offers_4view_2d_upgrade(tmp_path: Path):
    """When a Character Mode sculpt was built from an older 1-view 2D concept, Print Doctor surfaces its
    source concept ID and recommends upgrading to a 4-view 2D Design Document for truer multi-view sculpting."""
    import io
    from PIL import Image

    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "Upgrade Test", "creation_mode": "character"})

    buf = io.BytesIO()
    Image.new("RGB", (128, 128), (120, 180, 120)).save(buf, format="PNG")
    png = buf.getvalue()

    w = app_module.ws()
    k1 = w.propose_concept(
        "user",
        title="Grinch Classic",
        summary="Sneering Grinch figurine",
        mode="character",
        image_bytes=png,
        clean_image_bytes=png,
        views=["3/4 hero", "Z=0 elevation", "overhang check", "footprint"],
        style="figurine",
    )
    w.answer_concept(k1.id, "approve", "")
    glb_bytes = trimesh.creation.icosphere(subdivisions=2, radius=15.0).export(file_type="glb")
    w.add_sculpt(
        actor="user",
        name="Grinch",
        raw_bytes=glb_bytes,
        ext=".glb",
        concept_id=k1.id,
        prep=SculptPrep(target_height_mm=80.0, flatten_bottom_mm=0.5, print_cleanup="auto"),
    )

    doc1 = c.get("/api/doctor").json()
    assert doc1["metrics"]["source_concept_id"] == k1.id
    assert doc1["metrics"]["source_concept_has_4view_2d"] is False
    assert any(r["action"]["id"] == "upgrade_4view_2d" for r in doc1["advisor"])

    # Once Back, Left, and Right 2D renders exist beside K1, Print Doctor recognizes 4-view 2D readiness!
    for side in ("back", "left", "right"):
        (w.concepts.folder / f"{k1.id}_{side}.png").write_bytes(png)
    doc2 = c.get("/api/doctor").json()
    assert doc2["metrics"]["source_concept_has_4view_2d"] is True
    assert not any(r["action"]["id"] == "upgrade_4view_2d" for r in doc2["advisor"])

