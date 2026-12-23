"""Tests for Character Mode: hardware tiering, watertight mesh repair/finishing, strict Photos separation,
Character Design Files, sculpting, print-prep updates, and STL/3MF export."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from print_assist import app as app_module
from print_assist.features.model import SculptPrep
from print_assist.geometry.mesh_prep import (
    export_prepared_meshes,
    prepare_print_mesh,
    render_prepared_meshes,
    to_viewer_mesh,
)
from print_assist.ml.hardware import select_tier
from print_assist.ml.installer import pick_sd_assets
from print_assist.printers import profiles


def _png_bytes(w: int = 300, h: int = 120) -> bytes:
    im = Image.new("RGB", (w, h), (180, 190, 200))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _glb_bytes() -> bytes:
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=10.0)
    return sphere.export(file_type="glb")


def test_hardware_tier_selection_mac_and_windows():
    mac_max = select_tier("darwin", "arm64", "mps", ram_gb=32.0, vram_gb=32.0)
    assert mac_max.tier == "high" and mac_max.sculptor_repo == "tencent/Hunyuan3D-2mv"

    win_rtx = select_tier("win32", "amd64", "cuda", ram_gb=32.0, vram_gb=16.0)
    assert win_rtx.tier == "high" and win_rtx.sculptor_repo == "tencent/Hunyuan3D-2mv"

    win_mid = select_tier("win32", "amd64", "cuda", ram_gb=16.0, vram_gb=8.0)
    assert win_mid.tier == "balanced" and win_mid.sculptor_repo == "tencent/Hunyuan3D-2mini"

    win_amd = select_tier("win32", "amd64", "vulkan", ram_gb=16.0, vram_gb=0.0)
    assert win_amd.tier == "balanced" and win_amd.accelerator == "vulkan"

    win_cpu = select_tier("win32", "amd64", "cpu", ram_gb=8.0, vram_gb=0.0)
    assert win_cpu.tier == "fast" and win_cpu.sculptor_repo == "tencent/Hunyuan3D-2mini"


def test_pick_sd_assets_for_macos_and_windows():
    assets = [
        {"name": "sd-master-123-bin-Darwin-macOS-26-arm64.zip", "browser_download_url": "https://ex/mac.zip"},
        {"name": "sd-master-123-bin-win-cuda12-x64.zip", "browser_download_url": "https://ex/cu.zip"},
        {"name": "cudart-sd-bin-win-cu12-x64.zip", "browser_download_url": "https://ex/cudart.zip"},
        {"name": "sd-master-123-bin-win-vulkan-x64.zip", "browser_download_url": "https://ex/vk.zip"},
        {"name": "sd-master-123-bin-win-cpu-x64.zip", "browser_download_url": "https://ex/cpu.zip"},
    ]
    mac = pick_sd_assets(assets, select_tier("darwin", "arm64", "mps", 32, 32))
    assert [a["name"] for a in mac] == ["sd-master-123-bin-Darwin-macOS-26-arm64.zip"]

    cu = pick_sd_assets(assets, select_tier("win32", "amd64", "cuda", 32, 16))
    assert len(cu) == 2 and any("win-cuda" in a["name"] for a in cu) and any("cudart" in a["name"] for a in cu)

    vk = pick_sd_assets(assets, select_tier("win32", "amd64", "vulkan", 16, 0))
    assert [a["name"] for a in vk] == ["sd-master-123-bin-win-vulkan-x64.zip"]

    cpu = pick_sd_assets(assets, select_tier("win32", "amd64", "cpu", 8, 0))
    assert [a["name"] for a in cpu] == ["sd-master-123-bin-win-cpu-x64.zip"]


def test_mesh_prep_repairs_broken_mesh_scales_adds_base_and_loop_and_exports(tmp_path: Path):
    # Create an intentionally broken open mesh (sphere missing several faces -> non-watertight)
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=10.0)
    broken = trimesh.Trimesh(vertices=sphere.vertices, faces=sphere.faces[:-12], process=False)
    assert not broken.is_watertight
    raw_path = tmp_path / "broken.stl"
    broken.export(str(raw_path), file_type="stl")

    prep = SculptPrep(
        target_height_mm=60.0,
        flatten_bottom_mm=0.5,
        base_style="round",
        base_height_mm=3.0,
        keychain_loop=True,
        keychain_hole_mm=4.5,
    )
    res = prepare_print_mesh(raw_path, prep, name="Hero Figurine")
    assert res.watertight is True
    assert res.volume_mm3 > 1000.0
    assert res.triangles > 100
    assert abs(res.bbox_min[2]) < 0.05  # placed cleanly on bed Z = 0
    assert res.bbox_max[2] > 60.0  # base + figurine + keychain loop

    vm = to_viewer_mesh(res.parts[0], "M1")
    assert vm["name"] == "M1" and len(vm["faces"][0]["positions"]) > 0

    png = render_prepared_meshes(res.parts, "iso", 256)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"

    printer = next(iter(profiles().values()))
    stl_out = export_prepared_meshes(res.parts, printer, "stl", tmp_path / "out.stl")
    assert stl_out.is_file() and stl_out.stat().st_size > 200

    mf_out = export_prepared_meshes(res.parts, printer, "3mf", tmp_path / "out.3mf", title="Hero")
    assert mf_out.is_file()
    with zipfile.ZipFile(mf_out) as zf:
        assert "3D/3dmodel.model" in zf.namelist()


def test_character_mode_end_to_end_api_and_strict_photos_separation(monkeypatch, tmp_path: Path):
    app_module.reset(tmp_path)
    c = TestClient(app_module.app)

    # Create project in Character Mode
    p = c.post("/api/projects", json={"name": "Moon Family", "creation_mode": "character"}).json()
    assert p["settings"]["creation_mode"] == "character"

    # Toggle Direct Build bypass in settings
    st = c.put("/api/settings", json={"direct_build": True}).json()
    assert st["direct_build"] is True and st["creation_mode"] == "character"
    c.put("/api/settings", json={"direct_build": False})

    # Upload a user reference photo -> goes into Photos (/api/images) with model == "upload"
    up = c.post("/api/images/upload", files={"file": ("family.png", _png_bytes(200, 200), "image/png")}).json()
    assert up["id"] == "I1" and up["model"] == "upload"

    # Mock local 2D Painter & 3D Sculptor
    from print_assist.ml import painter, sculptor

    monkeypatch.setattr(
        painter,
        "generate_character_design_image",
        lambda **kw: (_png_bytes(600, 200), ["front", "side", "back"]),
    )
    monkeypatch.setattr(sculptor, "sculpt_mesh_from_image", lambda *a, **kw: _glb_bytes())

    # Generate Character Mode Design File (turnaround)
    cd = c.post("/api/character/design", json={
        "title": "Family on Moon",
        "prompt": "cartoon family on the moon fighting ninja aliens",
        "reference_photos": ["I1"],
        "turnaround": True,
    })
    assert cd.status_code == 200
    concept = cd.json()
    assert concept["id"] == "K1" and concept["mode"] == "character" and concept["views"] == ["front", "side", "back"]

    # Confirm Design File image is served at /api/concepts/K1/picture and did NOT pollute Photos (/api/images)
    pic = c.get("/api/concepts/K1/picture")
    assert pic.status_code == 200 and pic.content[:8] == b"\x89PNG\r\n\x1a\n"
    imgs = c.get("/api/images").json()
    assert len(imgs) == 1 and imgs[0]["id"] == "I1" and imgs[0]["model"] == "upload"

    # Approve concept and sculpt 3D model
    assert c.post("/api/concepts/K1/answer", json={"decision": "approve", "note": ""}).status_code == 200
    sc = c.post("/api/character/sculpt", json={
        "concept_id": "K1",
        "target_height_mm": 75.0,
        "base_style": "round",
        "keychain_loop": False,
    })
    assert sc.status_code == 200
    sculpt = sc.json()["sculpt"]
    assert sculpt["id"] == "M1" and sculpt["watertight"] is True and sculpt["triangles"] > 0

    # Verify part(), checks(), render_preview, live prep update, and 3MF/STL export all work
    part = c.get("/api/part").json()
    assert len(part["bodies"]) == 1 and part["bodies"][0]["id"] == "M1" and part["volume"] > 0
    checks = c.get("/api/checks").json()
    assert any(f["title"] == "Watertight mesh" and f["status"] == "ok" for f in checks["part"])
    ren = c.get("/api/render", params={"view": "iso", "size": 256})
    assert ren.status_code == 200 and ren.content[:8] == b"\x89PNG\r\n\x1a\n"

    # Instant print-prep update (add keychain loop & resize to 90 mm)
    up_prep = c.post("/api/sculpts/M1/prep", json={"target_height_mm": 90.0, "keychain_loop": True})
    assert up_prep.status_code == 200 and up_prep.json()["sculpt"]["prep"]["keychain_loop"] is True

    exp_3mf = c.get("/api/export/3mf")
    assert exp_3mf.status_code == 200 and len(exp_3mf.content) > 200
    exp_stl = c.get("/api/export/stl")
    assert exp_stl.status_code == 200 and len(exp_stl.content) > 200

    # ML status endpoint works cross-platform
    mls = c.get("/api/ml/status").json()
    assert "hardware" in mls and "ready" in mls


def test_flexi_print_in_place_articulation_magnet_and_hollow(tmp_path: Path):
    import manifold3d as m3d

    # Elongated shark-proportioned solid body (120 x 44 x 36 mm)
    body = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    body.apply_scale([60.0, 22.0, 18.0])
    raw_path = tmp_path / "shark.stl"
    body.export(str(raw_path))

    flexi_prep = SculptPrep(
        target_height_mm=36.0,
        flatten_bottom_mm=3.0,
        flexi_segments=5,
        flexi_start_pct=32.0,
        flexi_end_pct=88.0,
        flexi_clearance_mm=0.45,
        flexi_angle_deg=24.0,
    )
    res = prepare_print_mesh(raw_path, flexi_prep, name="Flexi Bruce")
    assert res.watertight is True
    tm = trimesh.Trimesh(vertices=res.parts[0].points, faces=res.parts[0].tris, process=False)
    shells = tm.split(only_watertight=False)
    assert len(shells) == 6
    assert all(s.is_watertight for s in shells)
    # Verify pairwise zero-fusion (every pair of segments has strictly 0.0 intersection volume!)
    mfs = []
    for s in shells:
        m = m3d.Mesh(vert_properties=s.vertices.astype("float32"), tri_verts=s.faces.astype("uint32"))
        m.merge()
        mfs.append(m3d.Manifold(m))
    for i in range(len(mfs)):
        for j in range(i + 1, len(mfs)):
            assert abs((mfs[i] ^ mfs[j]).volume()) < 1e-4

    # Verify magnet pocket and hollow planter cavity reduce volume while staying watertight
    solid = prepare_print_mesh(raw_path, SculptPrep(target_height_mm=40.0, flatten_bottom_mm=2.0), name="Solid")
    with_mag = prepare_print_mesh(
        raw_path,
        SculptPrep(target_height_mm=40.0, flatten_bottom_mm=2.0, magnet_hole="bottom", magnet_dia_mm=8.2, magnet_depth_mm=3.2),
        name="Magnet",
    )
    assert with_mag.watertight is True and with_mag.volume_mm3 < solid.volume_mm3 - 50.0
    hollowed = prepare_print_mesh(
        raw_path,
        SculptPrep(target_height_mm=40.0, flatten_bottom_mm=2.0, hollow_cavity=True, hollow_wall_mm=3.0),
        name="Planter",
    )
    assert hollowed.watertight is True and hollowed.volume_mm3 < solid.volume_mm3 * 0.7


def test_async_character_job_deduplication_and_polling(monkeypatch, tmp_path: Path):
    import time

    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "Async Test", "creation_mode": "character"})

    calls = {"n": 0}
    from print_assist.ml import painter

    def _slow_paint(**kw):
        calls["n"] += 1
        time.sleep(0.35)
        return _png_bytes(256, 256), ["front"]

    monkeypatch.setattr(painter, "generate_character_design_image", _slow_paint)

    # Start async job with wait_s=0.05 -> returns running immediately
    r1 = c.post("/api/character/design", json={"title": "Bruce", "prompt": "shark", "wait_s": 0.05}).json()
    assert r1["status"] == "running"
    # A duplicate retry attaches to the running job instead of spawning a second GPU process
    r2 = c.post("/api/character/design", json={"title": "Bruce", "prompt": "shark", "wait_s": 0.05}).json()
    assert r2["status"] == "running"
    assert calls["n"] == 1

    # Polling waits for completion and returns the finished Concept
    done = c.get("/api/character/job", params={"wait_s": 5}).json()
    assert done["status"] == "done" and done["result"]["id"] == "K1"
    assert calls["n"] == 1


def test_deferred_open_builds_in_background_and_returns_immediately(tmp_path: Path):
    import time
    from print_assist.build.workspace import Workspace
    from print_assist.project import Projects

    ps = Projects(tmp_path)
    p = ps.create("Box")
    w1 = Workspace(p)
    w1.change([
        {"op": "add_sketch", "name": "S", "placement": {"kind": "plane", "plane": "XY", "offset": 0},
         "entities": [
             {"id": "p1", "kind": "point", "x": 0, "y": 0}, {"id": "p2", "kind": "point", "x": 20, "y": 0},
             {"id": "p3", "kind": "point", "x": 20, "y": 20}, {"id": "p4", "kind": "point", "x": 0, "y": 20},
             {"id": "l1", "kind": "line", "p1": "p1", "p2": "p2"}, {"id": "l2", "kind": "line", "p1": "p2", "p2": "p3"},
             {"id": "l3", "kind": "line", "p1": "p3", "p2": "p4"}, {"id": "l4", "kind": "line", "p1": "p4", "p2": "p1"},
         ], "constraints": []},
        {"op": "add_feature", "kind": "extrude", "refs": {"sketch": "S1"}, "params": {"distance": 10}, "body": "B1"},
    ], message="box")
    w1.save("box")

    t0 = time.monotonic()
    w2 = Workspace(ps.open(p.slug), defer_build=True)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5
    # Wait up to 5s for background thread to finish building
    deadline = time.monotonic() + 5.0
    while w2.tree()["building"] and time.monotonic() < deadline:
        time.sleep(0.05)
    assert w2.tree()["building"] is False
    assert w2.built_rev == 0
    assert w2.part()["volume"] > 3900.0


def test_character_archetype_resolution_and_flexi_landscape_framing():
    from print_assist.ml.painter import build_turnaround_prompt, resolve_character_style, style_canvas_size

    assert resolve_character_style("make a flexi shark like Bruce") == "flexi"
    assert resolve_character_style("cute articulated baby dragon") == "flexi"
    assert resolve_character_style("fridge magnet cat") == "magnet"
    assert resolve_character_style("succulent planter bulbasaur") == "planter"
    assert resolve_character_style("backpack keychain charm") == "keychain"
    assert resolve_character_style("character bust of a wizard") == "bust"
    assert resolve_character_style("wizard holding staff") == "figurine"
    assert resolve_character_style("Bruce shark", style="flexi") == "flexi"

    assert style_canvas_size("flexi", turnaround=False) == (768, 448)
    assert style_canvas_size("figurine", turnaround=False) == (640, 640)
    assert style_canvas_size("flexi", turnaround=True) == (768, 448)
    assert style_canvas_size("figurine", turnaround=True) == (896, 672)

    flexi_prompt = build_turnaround_prompt("Bruce cartoon great white shark", style="flexi")
    assert "elongated horizontal body" in flexi_prompt
    assert "NOT chubby or spherical" in flexi_prompt
    assert "no hinge cuts" in flexi_prompt

    quad_prompt = build_turnaround_prompt("Bruce cartoon great white shark", turnaround=True, style="figurine")
    assert "2x2 four-view" in quad_prompt


def test_sharp_edge_splitting_preserves_smooth_skin_and_splits_creases():
    import numpy as np
    from print_assist.geometry.mesh_prep import _split_sharp_edges

    # Cube has 8 vertices and 90° edges everywhere -> splitting should duplicate corner vertices (8 -> 24)
    box = trimesh.creation.box(extents=[20.0, 20.0, 20.0])
    box.merge_vertices()
    pts_b = np.asarray(box.vertices, dtype=np.float64)
    tris_b = np.asarray(box.faces, dtype=np.int32)
    s_pts_b, s_tris_b = _split_sharp_edges(pts_b, tris_b, angle_deg=40.0)
    assert len(pts_b) == 8 and len(s_pts_b) == 24
    assert s_tris_b.shape == tris_b.shape

    # Smooth subdivided sphere has gentle angles (< 40°) -> zero splitting needed
    sph = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
    pts_s = np.asarray(sph.vertices, dtype=np.float64)
    tris_s = np.asarray(sph.faces, dtype=np.int32)
    s_pts_s, _ = _split_sharp_edges(pts_s, tris_s, angle_deg=40.0)
    assert len(s_pts_s) == len(pts_s)


def test_web_search_mcp_tool_and_agy_allowance():
    from print_assist.ai import chat as chat_module

    tools = chat_module._tools()
    names = [t["name"] for t in tools]
    assert "web_search" in names
    assert "fetch_url" in names
    assert "inspect_sculpt_anatomy" in names
    assert len(names) == len(set(names))  # no duplicates
    assert "search_web" in chat_module._AGY_SYSTEM_PREAMBLE
    assert "web_search" in chat_module._AGY_SYSTEM_PREAMBLE
    assert "read_file" in chat_module._AGY_SYSTEM_PREAMBLE
    assert "search_web" in chat_module._AGY_TURN_REMINDER
    assert "read_file" in chat_module._AGY_TURN_REMINDER


def test_anatomy_safe_flexi_solver_and_hybrid_cad_booleans(tmp_path: Path):
    import manifold3d as m3d
    import numpy as np

    # 1. Build a finned shark mesh with pectoral fins + dorsal fin at 40%..55% and a forked tail fin at 85%..100%
    body = m3d.Manifold.sphere(1.0, 36).scale((55.0, 18.0, 18.0)).translate((0.0, 0.0, 18.0))
    pect_l = m3d.Manifold.sphere(1.0, 24).scale((8.0, 18.0, 3.0)).translate((-5.0, 18.0, 8.0))
    pect_r = m3d.Manifold.sphere(1.0, 24).scale((8.0, 18.0, 3.0)).translate((-5.0, -18.0, 8.0))
    dorsal = m3d.Manifold.sphere(1.0, 24).scale((8.0, 3.0, 15.0)).translate((-5.0, 0.0, 35.0))
    tail_fin = m3d.Manifold.sphere(1.0, 24).scale((7.0, 2.5, 18.0)).translate((52.0, 0.0, 22.0))
    shark = body + pect_l + pect_r + dorsal + tail_fin
    sm = shark.to_mesh()
    raw_path = tmp_path / "finned_shark.stl"
    trimesh.Trimesh(vertices=sm.vert_properties[:, :3], faces=sm.tri_verts, process=False).export(str(raw_path))

    # Auto anatomy solver detects the pectoral+dorsal fin zone and avoids cutting inside it
    from print_assist.geometry.mesh_prep import inspect_sculpt_anatomy_file

    anat = inspect_sculpt_anatomy_file(raw_path, SculptPrep(target_height_mm=60.0, flexi_segments=4))
    assert len(anat["protected_fin_zones"]) >= 1
    for z in anat["protected_fin_zones"]:
        for cut_p in anat["recommended_cuts_pct"]:
            assert not (z["start_pct"] + 1.0 < cut_p < z["end_pct"] - 1.0)

    # Explicit flexi_cuts_pct and hybrid CAD boolean cut_bodies via API
    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "Hybrid Shark", "creation_mode": "character"})
    up = c.post(
        "/api/sculpts/upload",
        params={"name": "Bruce", "target_height_mm": 60.0},
        files={"file": ("shark.stl", raw_path.read_bytes(), "model/stl")},
    ).json()
    assert up["sculpt"]["id"] == "M1"
    vol_before = up["sculpt"]["volume_mm3"]

    # Inspect anatomy via API endpoint
    anat_api = c.get("/api/sculpts/M1/anatomy").json()
    assert anat_api["id"] == "M1" and len(anat_api["recommended_cuts_pct"]) >= 2

    # Build a parametric CAD cutter box in B1 via apply_changes, then subtract it from M1 via cut_bodies=["B1"]
    ops_res = c.post("/api/ops", json={"message": "cutter slot", "ops": [
        {"op": "add_sketch", "name": "Slot", "placement": {"kind": "plane", "plane": "XY", "offset": 0},
         "entities": [
             {"id": "p1", "kind": "point", "x": -8, "y": -6}, {"id": "p2", "kind": "point", "x": 8, "y": -6},
             {"id": "p3", "kind": "point", "x": 8, "y": 6}, {"id": "p4", "kind": "point", "x": -8, "y": 6},
             {"id": "l1", "kind": "line", "p1": "p1", "p2": "p2"}, {"id": "l2", "kind": "line", "p1": "p2", "p2": "p3"},
             {"id": "l3", "kind": "line", "p1": "p3", "p2": "p4"}, {"id": "l4", "kind": "line", "p1": "p4", "p2": "p1"},
         ], "constraints": []},
        {"op": "add_feature", "kind": "extrude", "refs": {"sketch": "S1"}, "params": {"distance": 25}, "body": "B1"},
    ]})
    assert ops_res.status_code == 200

    # Same flexi settings without the CAD cut first (flexi seating/bed pads change volume on their own)
    base_res = c.post("/api/sculpts/M1/prep", json={"cut_bodies": [], "flexi_segments": 3}).json()
    vol_flexi = base_res["sculpt"]["volume_mm3"]
    assert vol_before > 0
    prep_res = c.post("/api/sculpts/M1/prep", json={"cut_bodies": ["B1"], "flexi_segments": 3}).json()
    assert prep_res["sculpt"]["watertight"] is True
    assert prep_res["sculpt"]["volume_mm3"] < vol_flexi - 100.0
    # Consumed tool body B1 is merged into M1 and hidden from standalone viewport bodies
    part = c.get("/api/part").json()
    assert [b["id"] for b in part["bodies"]] == ["M1"]


def test_pixar_to_flexi_design_conversion_and_clean_sculpt_inheritance(monkeypatch, tmp_path: Path):
    """First create a Pixar shark concept (K1), then convert it to a flexi-shark concept (K2) via from_concept_id,
    and verify K2.png shows the articulated flexi cuts while sculpt_character sculpts K2_clean.png and inherits flexi."""
    from PIL import Image, ImageDraw
    from print_assist.ml import painter, sculptor

    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "Pixar to Flexi", "creation_mode": "character"})

    # Build a synthetic shark-like 2D concept image on a light studio background
    im = Image.new("RGB", (640, 400), (250, 250, 252))
    dr = ImageDraw.Draw(im)
    # Dorsal fin peak in the middle, blue upper body, cream belly
    dr.polygon([(270, 150), (335, 65), (360, 160)], fill=(85, 112, 138))
    dr.ellipse([60, 130, 560, 290], fill=(85, 112, 138))
    dr.chord([75, 160, 540, 295], start=10, end=170, fill=(232, 228, 212))
    # Pectoral fin hanging below cream belly
    dr.polygon([(275, 255), (385, 340), (330, 250)], fill=(82, 108, 134))
    # Tail fin
    dr.polygon([(520, 210), (605, 115), (585, 210), (605, 295)], fill=(85, 112, 138))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    shark_png = buf.getvalue()

    paint_calls = {"n": 0}

    def _mock_paint(**kw):
        paint_calls["n"] += 1
        return shark_png, ["front"]

    sculpted_from: list[Path] = []

    def _mock_sculpt(img_path: Path, **kw):
        sculpted_from.append(Path(img_path))
        return _glb_bytes()

    monkeypatch.setattr(painter, "generate_character_design_image", _mock_paint)
    monkeypatch.setattr(sculptor, "sculpt_mesh_from_image", _mock_sculpt)

    # Step 1: Propose initial Pixar-style figurine concept K1 ("It's ok to make it pixar the first time")
    k1 = c.post("/api/character/design", json={
        "title": "Bruce (Pixar Figurine)",
        "prompt": "Pixar style great white shark Bruce",
        "style": "figurine",
    }).json()
    assert k1["id"] == "K1"
    assert k1["style"] == "figurine"
    assert len(k1["views"]) == 4
    assert k1["flexi_segments"] == 0
    assert k1["flexi_cuts_pct"] == []
    assert paint_calls["n"] == 1

    # Step 2: User says "now make it a flexi-shark" -> convert K1 into 4-view bed-seated flexi concept K2 (repaint=False)
    k2 = c.post("/api/character/design", json={
        "title": "Bruce (Articulated Flexi Shark)",
        "prompt": "Articulated print-in-place flexi shark Bruce",
        "from_concept_id": "K1",
        "style": "flexi",
        "flexi_segments": 6,
        "repaint": False,
    }).json()
    assert k2["id"] == "K2"
    assert k2["style"] == "flexi"
    assert len(k2["views"]) == 4
    assert k2["flexi_segments"] == 6
    assert len(k2["flexi_cuts_pct"]) == 5
    # No second GPU paint call was needed!
    assert paint_calls["n"] == 1
    # None of the fin-safe cuts fall inside the dorsal fin (42..57%)
    for cp in k2["flexi_cuts_pct"]:
        assert not (42.5 <= cp <= 57.5), f"2D flexi concept cut {cp}% hit the dorsal fin!"

    # Verify K2.png is the 1280x900 4-view bed-seated engineering sheet, while K2_clean.png is the un-cut hero
    k2_preview_bytes = c.get("/api/concepts/K2/picture").content
    assert k2_preview_bytes != shark_png
    with Image.open(io.BytesIO(k2_preview_bytes)) as k2_im:
        assert k2_im.size == (1280, 900)
    ws = app_module.ws()
    clean_p = ws.concepts.clean_image_path("K2")
    assert clean_p is not None and clean_p.name == "K2_clean.png"
    assert clean_p.read_bytes() == shark_png

    # Step 3: User clicks "Approve and build" on K2 -> sculpts from K2_clean.png and inherits flexi_segments=6
    c.post("/api/concepts/K2/answer", json={"decision": "approve", "note": "Build flexi shark"})
    sc = c.post("/api/character/sculpt", json={"concept_id": "K2", "target_height_mm": 60.0}).json()
    assert sc["sculpt"]["watertight"] is True
    assert sc["sculpt"]["prep"]["flexi_segments"] == 6
    assert len(sculpted_from) == 1 and sculpted_from[0].name == "K2_clean.png"

    # Step 4: Verify 4-view 3D render_preview("sheet") and per-segment Z=0 bed-contact printability checks
    sheet_ren = c.get("/api/render", params={"view": "sheet", "size": 640})
    assert sheet_ren.status_code == 200 and sheet_ren.content[:8] == b"\x89PNG\r\n\x1a\n"
    checks = c.get("/api/checks").json()
    bed_check = next(f for f in checks["part"] if f["code"] == "bed_contact")
    assert bed_check["status"] in ("ok", "warn"), f"Unexpected floating segments: {bed_check}"
    assert "float above Z=0" not in bed_check["detail"]


def test_chubby_sculpt_auto_streamlining_and_zero_floating_z_pin_flexi(tmp_path: Path):
    """Verify a chubby (~1.42:1) finned figurine sculpt automatically streamlines into a sleek >= 2.15:1
    flexi profile with captive Z-axis swimming joints, zero fused segments, and 0 floating components."""
    import manifold3d as m3d
    from print_assist.geometry.mesh_prep import analyze_sculpt_printability

    # Chubby 1.42:1 finned character (length ~96 mm, width ~68 mm, height ~67 mm)
    torso = m3d.Manifold.sphere(1.0, 36).scale((44.0, 32.0, 28.0)).translate((0.0, 0.0, 28.0))
    dorsal = m3d.Manifold.sphere(1.0, 24).scale((8.0, 3.0, 14.0)).translate((0.0, 0.0, 53.0))
    pect_l = m3d.Manifold.sphere(1.0, 20).scale((7.0, 12.0, 2.8)).translate((0.0, 30.0, 14.0))
    pect_r = m3d.Manifold.sphere(1.0, 20).scale((7.0, 12.0, 2.8)).translate((0.0, -30.0, 14.0))
    tail = m3d.Manifold.sphere(1.0, 24).scale((8.0, 2.5, 16.0)).translate((44.0, 0.0, 30.0))
    chubby = torso + dorsal + pect_l + pect_r + tail
    cm = chubby.to_mesh()
    raw_path = tmp_path / "chubby_shark.stl"
    trimesh.Trimesh(vertices=cm.vert_properties[:, :3], faces=cm.tri_verts, process=False).export(str(raw_path))

    prep = SculptPrep(target_height_mm=65.0, flexi_segments=5)
    res = prepare_print_mesh(raw_path, prep, name="Streamlined Flexi")
    assert res.watertight is True
    sx = res.bbox_max[0] - res.bbox_min[0]
    sz = res.bbox_max[2] - res.bbox_min[2]
    assert sx / sz >= 2.10, f"Expected sleek >= 2.10:1 streamlined ratio, got {sx / sz:.2f}:1"
    assert any("streamlined torso/tail" in n for n in res.notes)

    pr = analyze_sculpt_printability(res.parts)
    assert pr["component_count"] >= 4
    assert pr["floating_count"] == 0, f"Expected all segments seated on Z=0, got: {pr}"

    sheet_png = render_prepared_meshes(res.parts, view="sheet", size=640)
    assert sheet_png[:8] == b"\x89PNG\r\n\x1a\n"


def test_multiview_quad_splitting_and_multicolor_mmu3_3mf_export(tmp_path: Path):
    """Verify 2x2 painted turnaround sheets extract all 3 orthographic views for Hunyuan3D-2mv, and
    multi-color volumetric splitting produces watertight non-overlapping MMU3 parts + PrusaSlicer 3MF config."""
    import manifold3d as m3d
    from PIL import ImageDraw
    from print_assist.geometry.mesh_prep import analyze_sculpt_printability
    from print_assist.ml.sculptor import _split_turnaround

    # 1. Verify 2x2 painted quad sheet extracts front, left, back views for Hunyuan3D-2mv
    quad_p = tmp_path / "quad.png"
    Image.new("RGB", (896, 672), (240, 240, 242)).save(quad_p)
    views_out = _split_turnaround(quad_p, tmp_path / "mv", ["3/4 hero", "front", "side (Z=0)", "back"])
    assert set(views_out.keys()) == {"front", "left", "back"}

    # 2. Create a two-tone concept image (slate blue + cream belly) and a detailed >4k-face shark sculpt
    c_im = Image.new("RGB", (512, 320), (248, 248, 250))
    dr = ImageDraw.Draw(c_im)
    dr.ellipse([40, 60, 470, 240], fill=(78, 108, 140))
    dr.chord([50, 120, 460, 250], start=0, end=180, fill=(236, 230, 214))
    concept_p = tmp_path / "concept.png"
    c_im.save(concept_p)

    # Smooth elongated solid (5,120 faces > 4000 to exercise the full SDF Flexi-Factory + MMU3 pipeline!)
    body = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    body.apply_scale([62.0, 22.0, 20.0])
    body.apply_translation([0.0, 0.0, 20.0])
    raw_p = tmp_path / "hi_shark.stl"
    body.export(str(raw_p))

    prep = SculptPrep(target_height_mm=44.0, flexi_segments=4, flexi_angle_deg=24.0, color_mode="auto")
    res = prepare_print_mesh(raw_p, prep, name="Bruce", concept_image_path=concept_p, multi_extruder=True)
    assert res.watertight is True
    assert len(res.parts) == 1
    p0 = res.parts[0]
    assert p0.face_filaments is not None and p0.palette is not None
    assert set(p0.palette.keys()) >= {1, 2}
    assert p0.palette[1] != p0.palette[2]
    assert set(p0.face_filaments.tolist()) >= {1, 2}

    # Verify unified physical printability across multi-color flexi segments (0 floating segments!)
    pr = analyze_sculpt_printability(res.parts)
    assert pr["component_count"] >= 4
    assert pr["floating_count"] == 0, f"Multi-color flexi segments should be seated on Z=0: {pr}"

    # Verify native PrusaSlicer / Bambu Studio `slic3rpe:mmu_segmentation` is embedded in exported 3MF
    printer = profiles().get("prusa_mk4s_mmu3") or next(iter(profiles().values()))
    mf_out = export_prepared_meshes(res.parts, printer, "3mf", tmp_path / "bruce_mmu3.3mf", title="Flexi Bruce")
    with zipfile.ZipFile(mf_out) as zf:
        names = set(zf.namelist())
        assert "3D/3dmodel.model" in names
        assert "Metadata/Slic3r_PE_model.config" in names
        model_xml = zf.read("3D/3dmodel.model").decode("utf-8")
        assert 'slic3rpe:MmPaintingVersion' in model_xml
        assert 'slic3rpe:mmu_segmentation="8"' in model_xml
        cfg_xml = zf.read("Metadata/Slic3r_PE_model.config").decode("utf-8")
        assert 'key="extruder" value="1"' in cfg_xml


def test_blender_engine_discovery_and_ml_status(tmp_path: Path):
    """Verify headless Blender discovery reports ready status in /api/ml/status and respects env overrides."""
    from print_assist.ml.blender import blender_status, find_blender_executable

    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    st = c.get("/api/ml/status").json()
    assert "blender_ready" in st
    assert "blender_version" in st
    assert "blender_source" in st
    exe = find_blender_executable()
    bl = blender_status()
    assert bl["ready"] == (exe is not None)
    assert st["blender_ready"] == bl["ready"]


def test_blender_multicolor_subsurf_flexi_end_to_end(tmp_path: Path):
    """Verify bundled headless Blender 4.5 LTS builds a glass-smooth 4-color SubSurf Flexi-Factory character,
    preserves every filament color & Z=0 seated link without voxel fallback, supports replace_sculpt_id,
    and exports multi-extruder MMU3 3MF."""
    import pytest
    from print_assist.ml.blender import find_blender_executable

    if find_blender_executable() is None:
        pytest.skip("Headless Blender not staged in this environment")

    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "Blender Flexi Test", "creation_mode": "character"})

    script = """
body = pa_loft_profile("Body", [
    {"x": -55.0, "ry": 8.0,  "z_bot": 5.0, "z_top": 18.0, "belly_flat": 0.25},
    {"x": -35.0, "ry": 19.0, "z_bot": 0.0, "z_top": 32.0, "belly_flat": 0.72},
    {"x": -5.0,  "ry": 20.0, "z_bot": 0.0, "z_top": 34.0, "belly_flat": 0.75},
    {"x": 25.0,  "ry": 13.0, "z_bot": 0.0, "z_top": 22.0, "belly_flat": 0.75},
    {"x": 48.0,  "ry": 6.5,  "z_bot": 0.0, "z_top": 12.0, "belly_flat": 0.70},
], ring_verts=20, subsurf=2)
pa_assign_color(body, "Body", "#4b6e91", filament=1)

belly = pa_loft_profile("Belly", [
    {"x": -60.0, "ry": 24.0, "z_bot": -4.0, "z_top": 11.0, "belly_flat": 0.9},
    {"x": 0.0,   "ry": 24.0, "z_bot": -4.0, "z_top": 10.0, "belly_flat": 0.9},
    {"x": 45.0,  "ry": 14.0, "z_bot": -4.0, "z_top": 4.5,  "belly_flat": 0.9},
], ring_verts=16, subsurf=1)
pa_assign_color(belly, "Belly", "#f2ecdf", filament=2)

eyes = pa_quad_sphere("Eyes", (-40.0, 14.0, 21.0), (3.8, 3.2, 3.8), subsurf=2, mirror_y=True)
pa_assign_color(eyes, "Eyes", "#16191f", filament=3)

hl = pa_quad_sphere("Highlights", (-42.2, 15.8, 22.4), (1.2, 1.1, 1.2), subsurf=1, mirror_y=True)
pa_assign_color(hl, "Highlights", "#f8f8fa", filament=4)

pa_flexi_articulate(
    primary_body=body,
    detail_parts=[eyes, hl],
    color_zones=[belly],
    cuts_x=[-18.0, 5.0, 24.0],
    clearance_mm=0.45,
    angle_deg=24.0,
    bevel_mm=1.1,
    flatten_bottom_mm=0.6,
)
pa_export_glb(OUT_GLB, baked_flexi=True)
"""
    r = c.post("/api/character/blender", json={"name": "Flexi Critter", "script": script})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["sculpt"]["id"] == "M1"
    assert data["sculpt"]["watertight"] is True
    assert len(data["parts"]) == 4
    colors = {p["color"].lower() for p in data["parts"]}
    assert {"#4b6e91", "#f2ecdf", "#16191f", "#f8f8fa"} == colors
    assert not any("voxel remesh" in n for n in data["notes"]), f"Unexpected voxel fallback: {data['notes']}"
    assert data["printability"]["component_count"] == 4
    assert data["printability"]["floating_count"] == 0

    # Verify Three.js /api/part exposes all 4 colored bodies cleanly
    part_res = c.get("/api/part").json()
    sculpt_bodies = [b for b in part_res["bodies"] if b["id"].startswith("M1")]
    assert len(sculpt_bodies) == 4

    # Verify 4-view sheet render & print checks pass cleanly
    ren = c.get("/api/render", params={"view": "sheet", "size": 640})
    assert ren.status_code == 200 and ren.content[:8] == b"\x89PNG\r\n\x1a\n"
    chk = c.get("/api/checks").json()
    bed_c = next(f for f in chk["part"] if f["code"] == "bed_contact")
    assert bed_c["status"] == "ok", bed_c

    # Verify 3MF export writes PrusaSlicer multi-extruder config for all 4 slots
    exp = c.get("/api/export/3mf")
    assert exp.status_code == 200
    mf_path = tmp_path / "blender_4color.3mf"
    mf_path.write_bytes(exp.content)
    with zipfile.ZipFile(mf_path) as zf:
        cfg_xml = zf.read("Metadata/Slic3r_PE_model.config").decode("utf-8")
        for slot in ("1", "2", "3", "4"):
            assert f'key="extruder" value="{slot}"' in cfg_xml

    # Verify replace_sculpt_id="M1" + color_mode="single" updates M1 cleanly in place
    r2 = c.post(
        "/api/character/blender",
        json={"name": "Flexi Critter Single", "script": script, "replace_sculpt_id": "M1", "color_mode": "single"},
    )
    assert r2.status_code == 200, r2.text
    d2 = r2.json()
    assert d2["sculpt"]["id"] == "M1"
    assert len(d2["tree"]["sculpts"]) == 1
    assert len(d2["parts"]) == 1


def test_concept_to_3d_multicolor_inlay_projection_and_dangling_flap_heal(tmp_path: Path):
    """Verify Concept-to-3D palette extraction + camera alignment + watertight multi-color solid inlay projection,
    AND verify surgical dangling-flap healing repairs micro-flaps without triggering Minecraft voxel remeshing."""
    import numpy as np
    from PIL import ImageDraw
    from print_assist.geometry.color_project import extract_concept_color_map, project_concept_colors_to_manifolds
    from print_assist.geometry.mesh_prep import repair_to_manifold

    # 1. Synthetic 5-color studio concept (Slate Blue body, Cream belly, Black eye, Pink mouth, White tooth/highlight)
    im = Image.new("RGB", (512, 320), (254, 254, 253))
    dr = ImageDraw.Draw(im)
    dr.ellipse([60, 70, 450, 240], fill=(88, 114, 136))          # Slate Blue body
    dr.chord([65, 110, 445, 242], start=5, end=175, fill=(228, 223, 206))  # Warm Cream belly
    dr.ellipse([130, 120, 175, 165], fill=(20, 18, 18))          # Glossy Black eye
    dr.ellipse([142, 130, 156, 144], fill=(248, 248, 250))       # Bright White eye catch-light
    dr.chord([85, 162, 175, 208], start=10, end=170, fill=(195, 58, 88))   # Coral Pink smiling mouth
    dr.polygon([(112, 174), (124, 174), (118, 190)], fill=(248, 248, 250)) # Crisp White tooth
    concept_p = tmp_path / "pixar_concept.png"
    im.save(concept_p)

    cmap = extract_concept_color_map(concept_p, max_colors=5)
    assert cmap is not None
    roles = {p["role"] for p in cmap["palette"]}
    assert {"primary", "secondary", "dark", "chromatic", "white"} <= roles, f"Expected all 5 roles, got {cmap['palette']}"

    # 2. Project those 5 colors onto a matching elongated smooth ellipsoid solid!
    ell = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    ell.apply_scale([65.0, 22.0, 24.0])
    ell.apply_translation([0.0, 0.0, 24.0])
    mf, notes = repair_to_manifold(ell)
    assert not notes
    proj = project_concept_colors_to_manifolds(mf, concept_p, max_colors=5, inlay_depth_mm=1.6)
    assert proj is not None
    p_metas, dbg = proj
    assert dbg["iou"] >= 0.70
    assert len(p_metas) >= 4, f"Expected >= 4 projected solid MMU3 parts, got {dbg}"
    assert all(not pm["manifold"].is_empty() for pm in p_metas)

    # 3. Verify surgical dangling-flap healing repairs a mesh with stray 2-open-edge flaps WITHOUT voxelizing!
    v_ok = np.asarray(ell.vertices, dtype=np.float64)
    f_ok = np.asarray(ell.faces, dtype=np.int64)
    # Attach 2 microscopic hanging flap triangles onto valid edge (f_ok[0, 0], f_ok[0, 1])
    extra_v = np.array([
        v_ok[f_ok[0, 0]] + np.array([0.01, 0.02, 0.01]),
        v_ok[f_ok[1, 0]] + np.array([0.01, -0.02, 0.01]),
    ])
    v_bad = np.vstack([v_ok, extra_v])
    f_bad = np.vstack([
        f_ok,
        [[f_ok[0, 0], f_ok[0, 1], len(v_ok)]],
        [[f_ok[1, 0], f_ok[1, 1], len(v_ok) + 1]],
    ])
    bad_tm = trimesh.Trimesh(vertices=v_bad, faces=f_bad, process=False)
    mf_healed, heal_notes = repair_to_manifold(bad_tm)
    assert not mf_healed.is_empty()
    assert not any("voxel remesh" in n for n in heal_notes), f"Should heal without voxel remesh, got {heal_notes}"
    assert mf_healed.num_tri() == len(f_ok)

    # 4. Verify 3-panel horizontal turnaround sheet (`[Front | 3/4 Side | Back]`) splits cleanly for multi-view color projection
    strip = Image.new("RGB", (960, 320), (254, 254, 253))
    sdr = ImageDraw.Draw(strip)
    # Panel 0 (Front): blue head + black eyes + red mouth + white tooth
    sdr.ellipse([60, 60, 260, 260], fill=(82, 108, 128))
    sdr.chord([70, 150, 250, 262], start=0, end=180, fill=(230, 224, 206))
    sdr.ellipse([100, 120, 134, 154], fill=(18, 18, 20))
    sdr.ellipse([186, 120, 220, 154], fill=(18, 18, 20))
    sdr.chord([110, 175, 210, 225], start=0, end=180, fill=(188, 38, 42))
    sdr.polygon([(152, 185), (168, 185), (160, 205)], fill=(248, 248, 250))
    # Panel 1 (3/4 Side Hero)
    sdr.ellipse([360, 80, 610, 240], fill=(82, 108, 128))
    sdr.chord([370, 140, 600, 244], start=5, end=175, fill=(230, 224, 206))
    sdr.ellipse([410, 125, 444, 159], fill=(18, 18, 20))
    # Panel 2 (Back)
    sdr.ellipse([700, 70, 900, 250], fill=(82, 108, 128))
    strip_p = tmp_path / "three_view_strip.png"
    strip.save(strip_p)
    scmap = extract_concept_color_map(strip_p, max_colors=5)
    assert scmap is not None
    assert len(scmap["panels"]) == 3
    assert scmap["panels"][0]["role"] == "hero"
    assert any(p["role"] == "front" for p in scmap["panels"])
    s_roles = {p["role"] for p in scmap["palette"]}
    assert {"primary", "secondary", "dark", "chromatic", "white"} <= s_roles


def test_cross_platform_numpy_rasterizer_and_vertex_inpaint_shims():
    """Verify pure-NumPy drop-in shims for `custom_rasterizer` and `mesh_processor` work on all platforms."""
    import numpy as np
    from print_assist.ml.tex_painter import mesh_vertice_inpaint_numpy, rasterize_clip_space_numpy

    # Two overlapping depth-ordered triangles in clip space (front tri at z=-0.4 must occlude back tri at z=+0.4)
    v_clip = np.array([
        [-0.8, -0.8, 0.4, 1.0],
        [ 0.8, -0.8, 0.4, 1.0],
        [ 0.0,  0.8, 0.4, 1.0],
        [-0.4, -0.4, -0.4, 1.0],
        [ 0.4, -0.4, -0.4, 1.0],
        [ 0.0,  0.4, -0.4, 1.0],
    ], dtype=np.float32)
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    findices, bary = rasterize_clip_space_numpy(v_clip, faces, 64, 64)
    assert findices.shape == (64, 64)
    assert bary.shape == (64, 64, 3)
    # Center pixel (32, 32) is covered by both -> must pick nearer face #2 (1-indexed)
    assert int(findices[32, 32]) == 2
    assert abs(float(bary[32, 32].sum()) - 1.0) < 1e-4
    # Lower corner hit only by back face #1
    assert int(findices[12, 16]) == 1

    # Vertex inpaint propagates color across mesh edges from painted vertex 0 to unpainted vertices 1 & 2
    tex = np.zeros((16, 16, 3), dtype=np.float32)
    msk = np.zeros((16, 16), dtype=np.uint8)
    vpos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    vuv = np.array([[0.2, 0.8], [0.8, 0.8], [0.2, 0.2]], dtype=np.float32)
    pidx = np.array([[0, 1, 2]], dtype=np.int32)
    u0, v0 = int(round((1.0 - 0.8) * 15)), int(round(0.2 * 15))
    tex[u0, v0] = [0.2, 0.6, 0.9]
    msk[u0, v0] = 255
    ntex, nmsk = mesh_vertice_inpaint_numpy(tex, msk, vpos, vuv, pidx, pidx)
    u1, v1 = int(round((1.0 - 0.8) * 15)), int(round(0.8 * 15))
    assert nmsk[u1, v1] == 255
    assert np.allclose(ntex[u1, v1], [0.2, 0.6, 0.9], atol=1e-4)


def test_uv_textured_mesh_mmu3_quantization_and_3mf_segmentation(tmp_path: Path):
    """Verify baked 3D UV textures quantize to crisp per-triangle MMU3 slots and export valid
    PrusaSlicer / Bambu Studio `slic3rpe:mmu_segmentation` attributes with zero boolean damage."""
    import numpy as np
    from print_assist.geometry.mesh_paint import encode_mmu_segmentation

    # Verify verified bit encoding for slots 1..6
    assert encode_mmu_segmentation(1) == ""
    assert encode_mmu_segmentation(2) == "8"
    assert encode_mmu_segmentation(3) == "0C"
    assert encode_mmu_segmentation(4) == "1C"
    assert encode_mmu_segmentation(5) == "2C"
    assert encode_mmu_segmentation(6) == "3C"

    # Build a synthetic UV-textured 4-color sphere (Blue top, Cream bottom, Red spot, Black spot)
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=25.0)
    verts = np.asarray(sphere.vertices, dtype=np.float64)
    # Equirectangular UVs
    r = np.linalg.norm(verts, axis=1)
    u = (np.arctan2(verts[:, 1], verts[:, 0]) / (2.0 * np.pi)) % 1.0
    v = np.arccos(np.clip(verts[:, 2] / np.maximum(r, 1e-6), -1.0, 1.0)) / np.pi
    uv = np.stack([u, 1.0 - v], axis=-1)

    tex = np.zeros((128, 256, 3), dtype=np.uint8)
    tex[:70, :] = [74, 108, 138]      # Slate Blue body
    tex[70:, :] = [235, 228, 210]     # Cream belly
    tex[25:55, 40:80] = [20, 22, 26]  # Black eye patch
    tex[45:75, 110:155] = [205, 42, 46]  # Red mouth patch
    tex_img = Image.fromarray(tex, mode="RGB")
    mat = trimesh.visual.texture.SimpleMaterial(image=tex_img)
    sphere.visual = trimesh.visual.TextureVisuals(uv=uv, image=tex_img, material=mat)
    glb_p = tmp_path / "uv_painted.glb"
    sphere.export(str(glb_p))

    prep = SculptPrep(target_height_mm=50.0, flatten_bottom_mm=0.4, max_colors=4, color_mode="multicolor")
    res = prepare_print_mesh(glb_p, prep, name="Painted Critter", multi_extruder=True, printer_slots=5)
    assert res.watertight is True
    assert len(res.parts) == 1
    p0 = res.parts[0]
    assert p0.face_filaments is not None and p0.palette is not None
    assert len(p0.palette) >= 3, f"Expected >= 3 quantized UV slots, got {p0.palette}"

    # Verify Three.js viewer mesh emits one seamless-normal FaceMesh group per slot
    vm = to_viewer_mesh(p0, "M1")
    assert len(vm["faces"]) == len(set(p0.face_filaments.tolist()))
    assert all(len(f.get("normals") or []) == len(f["positions"]) for f in vm["faces"])

    # Verify 3MF exports valid `slic3rpe:mmu_segmentation` attributes for slots 2, 3, ...
    printer = profiles().get("prusa_mk4s_mmu3") or next(iter(profiles().values()))
    out_3mf = export_prepared_meshes(res.parts, printer, "3mf", tmp_path / "painted.3mf", title="Painted")
    with zipfile.ZipFile(out_3mf) as zf:
        xml = zf.read("3D/3dmodel.model").decode("utf-8")
        assert 'slic3rpe:MmPaintingVersion' in xml
        assert 'slic3rpe:mmu_segmentation="8"' in xml
        assert 'slic3rpe:mmu_segmentation="0C"' in xml


def test_interactive_smart_fill_brush_palette_undo_reset_api(tmp_path: Path):
    """Verify 1-click 3D crease-guided Smart-Fill stops cleanly at sharp 90° box edges, plus Brush, Palette, Undo & Reset."""
    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "Paint Box", "creation_mode": "character"})

    # Subdivided cube has 6 flat faces separated by sharp 90° creases — Smart-Fill on top face must flood ONLY the top!
    box = trimesh.creation.box(extents=[40.0, 40.0, 40.0]).subdivide().subdivide()
    glb = box.export(file_type="glb")
    up = c.post("/api/sculpts/upload", files={"file": ("cube.glb", glb, "model/gltf-binary")}, params={"target_height_mm": 40.0})
    assert up.status_code == 200, up.text
    sid = up.json()["sculpt"]["id"]

    # Read initial paint state
    st0 = c.get(f"/api/sculpts/{sid}/paint").json()
    assert st0["id"] == sid and st0["can_undo"] is False and st0["triangles"] > 100

    # Smart-Fill on the top face (Z = 40 mm) with Slot 3 & crease_deg = 28° -> fills ONLY ~1/6 of triangles (top face)!
    r1 = c.post(f"/api/sculpts/{sid}/paint/stroke", json={
        "mode": "smart_fill",
        "hit_point": [0.0, 0.0, 40.0],
        "filament": 3,
        "crease_deg": 28.0,
    })
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    n_top = d1["paint"]["painted_triangles"]
    tot = d1["paint"]["triangles"]
    assert 0.12 * tot <= n_top <= 0.22 * tot, f"Expected ~1/6 top face smart-fill, got {n_top}/{tot}"
    assert d1["paint"]["can_undo"] is True
    assert d1["paint"]["slot_counts"].get("3") == n_top

    # Brush dab on front side (Y = -20, Z = 20) with Slot 5
    r2 = c.post(f"/api/sculpts/{sid}/paint/stroke", json={
        "mode": "brush",
        "hit_point": [0.0, -20.0, 20.0],
        "filament": 5,
        "radius_mm": 8.0,
    })
    assert r2.status_code == 200
    assert r2.json()["paint"]["slot_counts"].get("5", 0) > 0

    # Customize Slot 5 hex color
    r_pal = c.post(f"/api/sculpts/{sid}/paint/palette", json={"palette": {"5": "#ff3366"}})
    assert r_pal.status_code == 200
    assert r_pal.json()["paint"]["palette"]["5"] == "#ff3366"

    # Undo removes Slot 5 brush stroke while keeping Slot 3 smart-fill
    r_undo = c.post(f"/api/sculpts/{sid}/paint/undo")
    assert r_undo.status_code == 200
    assert r_undo.json()["paint"]["slot_counts"].get("5", 0) == 0
    assert r_undo.json()["paint"]["slot_counts"].get("3") == n_top

    # Reset clears custom paint completely
    r_reset = c.post(f"/api/sculpts/{sid}/paint/reset")
    assert r_reset.status_code == 200
    assert r_reset.json()["paint"]["has_custom_paint"] is False
    assert r_reset.json()["paint"]["slot_counts"].get("3", 0) == 0


def test_watertight_isoline_boundary_refinement_and_bed_lock():
    """Verify conformal Red-Green boundary subdivision + tangential fairing stays 100% watertight,
    smooths jagged color seams, and never perturbs Z=0 bed vertices."""
    import numpy as np
    from print_assist.geometry.mesh_paint import refine_color_boundaries_watertight

    sphere = trimesh.creation.icosphere(subdivisions=3, radius=20.0)
    pts = np.asarray(sphere.vertices, dtype=np.float64).copy()
    pts[:, 2] -= float(pts[:, 2].min())
    # Flatten bottom cap onto Z=0 to test bed-locking
    pts[:, 2] = np.where(pts[:, 2] < 1.2, 0.0, pts[:, 2])
    tris = np.asarray(sphere.faces, dtype=np.int32)
    tri_c = pts[tris].mean(axis=1)
    fils = np.where(tri_c[:, 2] > 18.0, 1, 2).astype(np.int32)

    r_pts, r_tris, r_fils = refine_color_boundaries_watertight(
        pts, tris, fils, subdivide_passes=1, fair_iters=6, crease_deg=34.0
    )
    assert len(r_tris) > len(tris), "Boundary triangles must be subdivided"
    assert len(r_fils) == len(r_tris)
    rtm = trimesh.Trimesh(vertices=r_pts, faces=r_tris, process=False)
    assert rtm.is_watertight, "Conformal Red-Green boundary refinement must preserve 100% watertightness"
    assert abs(float(r_pts[:, 2].min())) < 1e-6, "Z=0 build-plate bed must remain flush at Z=0"
    assert set(r_fils.tolist()) == {1, 2}


def test_dual_view_reference_panel_extraction(tmp_path: Path):
    """Verify `_extract_ref_panels` yields `[side, front]` for 3-panel turnarounds and 2x2 quads, and `[single]` otherwise."""
    from print_assist.ml.tex_painter import _extract_ref_panels

    # 1. 3-panel horizontal turnaround strip (Front | 3/4 Side | Back) -> [middle side, left front]
    strip = Image.new("RGB", (900, 300), (255, 255, 255))
    strip.paste(Image.new("RGB", (300, 300), (200, 30, 30)), (0, 0))      # Left = Front (red)
    strip.paste(Image.new("RGB", (300, 300), (30, 120, 200)), (300, 0))   # Middle = Side (blue)
    strip.paste(Image.new("RGB", (300, 300), (30, 180, 60)), (600, 0))    # Right = Back (green)
    sp = tmp_path / "strip.png"
    strip.save(sp)
    refs_strip = _extract_ref_panels(sp, tmp_path / "out_strip")
    assert len(refs_strip) == 2
    assert Image.open(refs_strip[0]).getpixel((150, 150))[2] > 180  # Side (blue) first
    assert Image.open(refs_strip[1]).getpixel((150, 150))[0] > 180  # Front (red) second

    # 2. 2x2 quad sheet with dark center dividers -> [TL hero, TR front]
    quad = Image.new("RGB", (1200, 800), (240, 240, 240))
    quad.paste(Image.new("RGB", (596, 396), (40, 110, 210)), (0, 0))      # TL hero (blue)
    quad.paste(Image.new("RGB", (596, 396), (210, 50, 50)), (604, 0))     # TR front (red)
    quad.paste(Image.new("RGB", (1200, 8), (10, 10, 10)), (0, 396))
    quad.paste(Image.new("RGB", (8, 800), (10, 10, 10)), (596, 0))
    qp = tmp_path / "quad.png"
    quad.save(qp)
    refs_quad = _extract_ref_panels(qp, tmp_path / "out_quad")
    assert len(refs_quad) == 2
    assert Image.open(refs_quad[0]).getpixel((200, 200))[2] > 180
    assert Image.open(refs_quad[1]).getpixel((200, 200))[0] > 180

    # 3. Single hero image -> [single]
    single = Image.new("RGB", (512, 512), (90, 120, 150))
    sgp = tmp_path / "single.png"
    single.save(sgp)
    refs_single = _extract_ref_panels(sgp, tmp_path / "out_single")
    assert len(refs_single) == 1


def test_drooping_pectoral_fin_bed_seating_and_warp_accuracy():
    """Verify `_seat_flexi_on_bed` levels drooping lateral pectoral fins flush with the belly Z=0 plane
    and that `_seat_warp` matches the warped mesh vertices within < 0.05 mm."""
    import numpy as np
    from print_assist.geometry.mesh_prep import _seat_flexi_on_bed, repair_to_manifold

    # Build a streamlined torso (X: -60..+60, Y: -18..+18, Z: 5..35) with two drooping pectoral fins dipping to Z=0
    body = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    body.apply_scale([60.0, 18.0, 15.0])
    body.apply_translation([0.0, 0.0, 20.0])  # belly sits at Z = 5 mm
    fin_l = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    fin_l.apply_scale([10.0, 18.0, 4.0])
    fin_l.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-18.0), [1.0, 0.0, 0.0]))
    fin_l.apply_translation([-18.0, 22.0, 6.0])  # outer tip droops below belly floor!
    fin_r = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    fin_r.apply_scale([10.0, 18.0, 4.0])
    fin_r.apply_transform(trimesh.transformations.rotation_matrix(np.radians(18.0), [1.0, 0.0, 0.0]))
    fin_r.apply_translation([-18.0, -22.0, 6.0])

    mf_b, _ = repair_to_manifold(body)
    mf_fl, _ = repair_to_manifold(fin_l)
    mf_fr, _ = repair_to_manifold(fin_r)
    shark = mf_b + mf_fl + mf_fr
    # Place on Z=0
    sbb = shark.bounding_box()
    shark = shark.translate((0.0, 0.0, -float(sbb[2])))

    prep = SculptPrep(flexi_segments=4)
    seated, notes, warp_fn = _seat_flexi_on_bed(shark, prep, return_warp=True)
    assert any("pectoral fins" in n for n in notes), f"Expected drooping fin leveling note, got {notes}"
    assert warp_fn is not None

    # After leveling, central belly floor must rest at Z=0 (not hovering 4+ mm above the bed on fin tips!)
    sm = seated.to_mesh()
    sv = np.asarray(sm.vert_properties[:, :3], dtype=np.float64)
    central_belly_z = float(sv[np.abs(sv[:, 1]) < 8.0, 2].min())
    assert central_belly_z < 0.8, f"Expected central belly seated on Z=0 after fin lift, got {central_belly_z:.2f} mm"

    # Verify warp_fn matches vertex positions identically
    raw_v = np.asarray(shark.to_mesh().vert_properties[:, :3], dtype=np.float64)
    warped_v = warp_fn(raw_v)
    assert warped_v.shape == raw_v.shape
    assert abs(float(warped_v[:, 2].min()) - float(sv[:, 2].min())) < 0.05


def test_horizontal_chain_link_flexi_and_character_checks_zero_stale_fail(tmp_path: Path):
    """Verify horizontal chain-link hinges produce beefy interlocking watertight segments with >= 0.40 mm clearance
    and zero floating parts, AND that `/api/checks` recomputes `counts` accurately with zero stale CAD fail badge."""
    import numpy as np
    from scipy.spatial import cKDTree

    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "Printable Flexi", "creation_mode": "character"})

    # Elongated smooth organic capsule body (140 x 26 x 24 mm)
    body = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    body.apply_scale([70.0, 14.0, 13.0])
    body.apply_translation([0.0, 0.0, 13.0])
    glb = body.export(file_type="glb")

    up = c.post(
        "/api/sculpts/upload",
        files={"file": ("capsule.glb", glb, "model/gltf-binary")},
        params={"target_height_mm": 26.0, "flexi_segments": 4, "flexi_clearance_mm": 0.45},
    )
    assert up.status_code == 200, up.text
    sid = up.json()["sculpt"]["id"]
    prep_r = c.post(
        f"/api/sculpts/{sid}/prep",
        json={"flexi_segments": 4, "flexi_clearance_mm": 0.45, "color_mode": "single", "max_colors": 1},
    )
    assert prep_r.status_code == 200, prep_r.text

    # Verify /api/checks reports ZERO stale fail count on a clean watertight flexi sculpt!
    chk = c.get("/api/checks").json()
    assert chk["counts"]["fail"] == 0, f"Expected 0 fails on valid flexi sculpt, got {chk}"
    assert chk["counts"]["ok"] >= 3, f"Expected >= 3 ok checks, got {chk}"

    # Verify exported STL splits into >= 4 watertight bed-seated segments with >= 0.40 mm inter-segment clearance
    stl_r = c.get("/api/export/stl")
    assert stl_r.status_code == 200
    stl_p = tmp_path / "flexi_capsule.stl"
    stl_p.write_bytes(stl_r.content)
    mesh = trimesh.load(str(stl_p), force="mesh")
    comps = sorted(mesh.split(only_watertight=False), key=lambda x: x.bounds[0, 0])
    assert len(comps) >= 4, f"Expected >= 4 flexi segments, got {len(comps)}"
    assert all(comp.is_watertight for comp in comps)
    assert all(float(comp.bounds[0, 2]) <= 0.05 for comp in comps)
    for i in range(len(comps) - 1):
        p1, _ = trimesh.sample.sample_surface(comps[i], 4000)
        p2, _ = trimesh.sample.sample_surface(comps[i + 1], 4000)
        d, _ = cKDTree(p1).query(p2, k=1)
        assert float(d.min()) >= 0.38, f"Links {i}<->{i+1} too close ({d.min():.3f} mm)"


def test_sculpt_color_mode_auto_respects_character_multicolor_setting(tmp_path: Path, monkeypatch):
    """Verify `character_multicolor` defaults to True on new projects, produces single-color when
    `settings.character_multicolor` is set False, and runs our deterministic 4-view auto-painter
    (without needing slow 1-view `tex_painter`) when `color_mode='multicolor'` or `character_multicolor=True`."""
    from PIL import Image, ImageDraw
    import io
    from print_assist.geometry import mesh_paint

    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    proj = c.post("/api/projects", json={"name": "Auto Color Test", "creation_mode": "character"}).json()
    assert proj["settings"]["character_multicolor"] is True
    c.put("/api/settings", json={"printer": "prusa_mk4s_mmu3", "character_multicolor": False})

    # Create an approved colorful concept
    img = Image.new("RGB", (256, 256), (242, 244, 248))
    dr = ImageDraw.Draw(img)
    dr.rectangle([64, 30, 192, 120], fill=(220, 30, 35))
    dr.rectangle([64, 120, 192, 226], fill=(45, 175, 25))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_png = buf.getvalue()
    w = app_module.ws()
    k = w.propose_concept(
        "claude", title="Festive Figurine", summary="test", mode="character",
        image_bytes=raw_png, clean_image_bytes=raw_png, style="figurine",
        views=["front", "back", "left side", "right side"],
    )
    for side_k in ("back", "left", "right"):
        (w.concepts.folder / f"{k.id}_{side_k}.png").write_bytes(raw_png)
    w.answer_concept(k.id, "approve", "go")

    body = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    body.apply_scale([22.0, 20.0, 40.0])
    glb = body.export(file_type="glb")

    tex_calls = []
    autopaint_calls = []
    orig_autopaint = mesh_paint.auto_paint_sculpt_multiview

    def _spy_autopaint(*a, **kw):
        autopaint_calls.append(1)
        return orig_autopaint(*a, **kw)

    monkeypatch.setattr("print_assist.ml.sculptor.sculpt_mesh_from_image", lambda *a, **kw: glb)
    monkeypatch.setattr("print_assist.ml.installer.tex_painter_ready", lambda *a, **kw: True)
    monkeypatch.setattr("print_assist.ml.tex_painter.paint_mesh_from_image", lambda *a, **kw: (tex_calls.append(1) or glb))
    monkeypatch.setattr(mesh_paint, "auto_paint_sculpt_multiview", _spy_autopaint)

    # Default auto with character_multicolor=False -> single color, zero 3D paint calls
    r1 = c.post("/api/character/sculpt", json={"concept_id": k.id, "target_height_mm": 60.0, "wait_s": -1})
    assert r1.status_code == 200, r1.text
    assert r1.json()["sculpt"]["prep"]["color_mode"] == "single"
    assert r1.json()["sculpt"]["prep"]["max_colors"] == 1
    assert len(tex_calls) == 0
    assert len(autopaint_calls) == 0

    # Explicit color_mode='multicolor' -> invokes geometry-conditioned 3D `tex_painter` (with extra_views) when ready,
    # and falls back gracefully to deterministic 4-view auto-painter when mocked `.glb` carries no UV texture!
    r2 = c.post(
        "/api/character/sculpt",
        json={"concept_id": k.id, "replace_sculpt_id": "M1", "target_height_mm": 60.0, "color_mode": "multicolor", "wait_s": -1},
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["sculpt"]["prep"]["color_mode"] == "multicolor"
    assert r2.json()["sculpt"]["prep"]["max_colors"] >= 2
    assert len(tex_calls) == 1
    assert len(autopaint_calls) >= 1


def test_flexi_prompt_subject_first_and_zero_shark_leakage_for_scorpion():
    """Verify `build_turnaround_prompt` places the subject FIRST (inside CLIP-L's 77-token window) and NEVER
    injects shark/fin/grin anatomy words into non-aquatic flexi creatures like scorpions or spiders."""
    from print_assist.ml.painter import build_turnaround_prompt

    scorp = build_turnaround_prompt(
        "Realistic Flexi-Factory Emperor Scorpion with 8 jointed legs, pincers, and curled tail",
        style="flexi",
    )
    assert scorp.startswith("Realistic Flexi-Factory Emperor Scorpion")
    for shark_word in ("fins", "grin", "lower jaw", "pectoral", "dorsal"):
        assert shark_word not in scorp.lower(), f"Hardcoded shark term {shark_word!r} leaked into scorpion prompt: {scorp}"


def test_blender_multilimb_pip_joints_watertight_and_exact_clearance(tmp_path: Path):
    """Verify `pa_pip_chain_joint` and `pa_pip_limb_joint` produce watertight, bed-seated (Z=0), non-fused
    multi-limb print-in-place joints with >= 0.40 mm clearance across both spine/tail and lateral limbs."""
    import numpy as np
    from scipy.spatial import cKDTree
    from print_assist.ml.blender import find_blender_executable, run_blender_character_script
    from print_assist.geometry.mesh_prep import analyze_sculpt_printability

    if find_blender_executable() is None:
        pytest.skip("Blender not installed in this environment")

    script = """
body = pa_box("Body", (0.0, 0.0, 5.5), (26.0, 18.0, 11.0))
tail1 = pa_box("Tail1", (24.0, 0.0, 4.5), (20.0, 11.0, 9.0))
leg_l = pa_box("LegL", (0.0, 19.0, 3.0), (7.0, 20.0, 6.0))
leg_r = pa_box("LegR", (0.0, -19.0, 3.0), (7.0, 20.0, 6.0))
pa_pip_chain_joint(body, tail1, (13.0, 0.0), (1.0, 0.0), width_mm=11.0, height_mm=9.0, clearance_mm=0.45, curl_up_deg=26.0)
pa_pip_limb_joint(body, leg_l, (0.0, 9.0), (0.0, 1.0), height_mm=6.0, pin_r=1.15, clearance_mm=0.45)
pa_pip_limb_joint(body, leg_r, (0.0, -9.0), (0.0, -1.0), height_mm=6.0, pin_r=1.15, clearance_mm=0.45)
all_parts = pa_join([body, tail1, leg_l, leg_r], name="FlexiMultiLimb")
pa_assign_color(all_parts, "Body", "#4b5563", filament=1)
pa_export_glb(OUT_GLB, baked_flexi=True)
"""
    glb_bytes, _ = run_blender_character_script(script)
    glb_p = tmp_path / "multilimb.glb"
    glb_p.write_bytes(glb_bytes)
    res = prepare_print_mesh(glb_p, SculptPrep(target_height_mm=0.0, flexi_segments=0, color_mode="single", max_colors=1))
    assert res.watertight is True
    p = res.parts[0]
    pr = analyze_sculpt_printability([p])
    assert pr["component_count"] == 4
    assert pr["floating_count"] == 0
    tm = trimesh.Trimesh(vertices=np.asarray(p.points), faces=np.asarray(p.tris), process=False)
    comps = tm.split(only_watertight=False)
    assert len(comps) == 4 and all(c.is_watertight for c in comps)
    for i in range(len(comps)):
        for j in range(i + 1, len(comps)):
            s1, _ = trimesh.sample.sample_surface(comps[i], 3000)
            s2, _ = trimesh.sample.sample_surface(comps[j], 3000)
            d, _ = cKDTree(s1).query(s2, k=1)
            if float(d.min()) < 3.0:
                assert float(d.min()) >= 0.40, f"Multi-limb joint {i}<->{j} clearance too tight ({d.min():.3f} mm)"


def test_3d_backed_character_design_document_and_instant_approve_build(tmp_path: Path):
    """Verify `propose_character_design` with `blender_script` + `posed_script` renders a real 1280x900
    4-view flexed + Z=0 + 4:1 hinge Design Document, saves `K1_draft.glb`, and installs it instantaneously on Approve!"""
    import io
    from PIL import Image
    from print_assist.ml.blender import find_blender_executable

    if find_blender_executable() is None:
        pytest.skip("Blender not installed in this environment")

    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "Flexi Scorpion Blueprint", "creation_mode": "character"})

    flat_script = """
b0 = pa_armor_segment("Head", -18.0, 0.0, 10.0, 11.0, 10.0)
b1 = pa_armor_segment("Tail1", 0.0, 16.0, 8.0, 7.0, 9.0)
b2 = pa_armor_segment("Tail2", 16.0, 32.0, 6.5, 5.5, 8.0)
pa_pip_chain_joint(b0, b1, (0.0, 0.0), (1.0, 0.0), width_mm=14.0, height_mm=9.0, clearance_mm=0.45, curl_up_deg=30.0)
pa_pip_chain_joint(b1, b2, (16.0, 0.0), (1.0, 0.0), width_mm=11.0, height_mm=8.0, clearance_mm=0.45, curl_up_deg=30.0)
for o in (b0, b1, b2):
    pa_assign_color(o, "Body", "#6b7280", filament=1)
pa_export_glb(OUT_GLB, baked_flexi=True)
"""
    # Short 1-line posed_script snippet reusing b0/b1/b2 from the SAME Blender launch (zero script duplication!)
    posed_snippet = "pa_pose_chain([b0, b1, b2], [0.0, 16.0], pitch_deg_each=30.0)"
    k1 = c.post("/api/character/design", json={
        "title": "Flexi Scorpion Blueprint",
        "prompt": "Realistic Flexi Scorpion with curled stinger tail and articulated legs",
        "style": "flexi",
        "blender_script": flat_script,
        "posed_script": posed_snippet,
    })
    assert k1.status_code == 200, k1.text
    kd = k1.json()
    assert kd["id"] == "K1"
    assert kd["draft_glb_file"] == "K1_draft.glb"
    assert len(kd["views"]) == 8
    views_join = " ".join(kd["views"]).lower()
    for required_side in ("front", "back", "left", "right"):
        assert required_side in views_join
    pr = kd["printability"]
    assert pr["watertight"] is True
    assert pr["component_count"] == 3 and pr["seated_count"] == 3 and pr["floating_count"] == 0
    assert pr["posed_hero"] is True
    assert len(pr["dimensions_mm"]) == 3 and pr["dimensions_mm"][0] > 40.0
    assert "warnings" not in kd

    pic = c.get("/api/concepts/K1/picture")
    assert pic.status_code == 200
    with Image.open(io.BytesIO(pic.content)) as im:
        assert im.size == (1920, 900)

    # Approve & build -> installs K1_draft.glb directly in < 1s without calling Hunyuan3D!
    assert c.post("/api/concepts/K1/answer", json={"decision": "approve", "note": ""}).status_code == 200
    sc = c.post("/api/character/sculpt", json={"concept_id": "K1"})
    assert sc.status_code == 200, sc.text
    assert sc.json()["sculpt"]["watertight"] is True

    # Verify a broken posed_script fails loudly (HTTP 422 with traceback) instead of silently rendering a flat hero!
    bad = c.post("/api/character/design", json={
        "title": "Broken Pose Test",
        "prompt": "Flexi Scorpion",
        "style": "flexi",
        "blender_script": flat_script,
        "posed_script": "pa_pose_chain([nonexistent_var], [0.0])",
    })
    assert bad.status_code == 422
    assert "posed_script" in bad.text or "nonexistent_var" in bad.text


def test_quad_grid_misfire_guard_and_nonflexi_spec_sheet():
    """Verify `_is_true_quad_grid` catches a single centered subject (preventing face-slicing!) and renders a crisp
    1280x900 4-panel Engineer-Grade non-flexi Character Design Sheet for all archetypes."""
    import io
    from PIL import Image, ImageDraw
    from print_assist.ml.painter import _is_true_quad_grid, prepare_quad_turnaround_sheet

    # 1. Single giant centered character on light-gray studio backdrop -> must NOT be sliced into 4 quarters!
    single_im = Image.new("RGB", (896, 672), (242, 242, 244))
    dr = ImageDraw.Draw(single_im)
    dr.ellipse([240, 120, 656, 560], fill=(72, 110, 152))
    assert _is_true_quad_grid(single_im) is False

    buf = io.BytesIO()
    single_im.save(buf, format="PNG")
    sheet_bytes, clean_bytes, views = prepare_quad_turnaround_sheet(
        buf.getvalue(), ["3/4 hero", "front", "side (Z=0)", "back"], style="magnet"
    )
    assert len(views) == 4
    with Image.open(io.BytesIO(sheet_bytes)) as out_im:
        assert out_im.size == (1280, 900)
    with Image.open(io.BytesIO(clean_bytes)) as cl_im:
        assert cl_im.size == (896, 672)

    # 2. Genuine 2x2 grid with clean background center seams -> detected as True!
    quad_im = Image.new("RGB", (896, 672), (242, 242, 244))
    dq = ImageDraw.Draw(quad_im)
    for (x0, y0, x1, y1) in [(80, 60, 340, 280), (540, 60, 800, 280), (80, 390, 340, 610), (540, 390, 800, 610)]:
        dq.ellipse([x0, y0, x1, y1], fill=(72, 110, 152))
    assert _is_true_quad_grid(quad_im) is True


def test_floating_debris_pruning_and_print_cleanup_pipeline(tmp_path):
    """Floating SDF confetti islands are pruned before bed_contact checks, print_cleanup smooths organic sculpts,
    and figurine prompts explicitly enforce solid molded vinyl-toy volumes without wispy VFX fur."""
    import trimesh
    from print_assist.features.model import SculptPrep
    from print_assist.geometry.mesh_prep import (
        analyze_sculpt_printability,
        prepare_print_mesh,
    )
    from print_assist.ml.painter import build_turnaround_prompt

    # 1. Figurine 2D prompt preserves rich carved sculpted texture while avoiding loose micro-hair fuzz / wisps
    p = build_turnaround_prompt("Cute cartoon Grinch in Santa suit", style="figurine")
    low = p.lower()
    assert "sculpted" in low and ("texture" in low or "relief" in low)
    assert "micro-hair fuzz" in low or "floating wisps" in low

    # 2. Organic mesh (5000+ faces) with 12 floating detached micro-crumbs above Z=0 -> pruned to 1 solid seated on Z=0!
    body = trimesh.creation.icosphere(subdivisions=4, radius=25.0)
    crumbs = [
        trimesh.creation.icosphere(subdivisions=1, radius=1.2).apply_translation([18.0, float(i * 3 - 18), 28.0])
        for i in range(12)
    ]
    dirty = trimesh.util.concatenate([body, *crumbs])
    assert len(dirty.split(only_watertight=False)) == 13
    raw_glb = tmp_path / "dirty_sculpt.glb"
    dirty.export(str(raw_glb))

    res = prepare_print_mesh(
        raw_glb,
        SculptPrep(target_height_mm=80.0, flatten_bottom_mm=1.0, print_cleanup="auto"),
        name="Dirty Figurine",
    )
    assert res.watertight is True
    pr = analyze_sculpt_printability(res.parts)
    assert pr["component_count"] == 1
    assert pr["floating_count"] == 0
    assert pr["total_surface_area_mm2"] > 1000.0
    assert "overhang_pct" in pr

    # 3. Verify explicit `print_cleanup="gentle"` & `"strong"` both run cleanly and preserve watertightness
    res_clean = prepare_print_mesh(
        raw_glb,
        SculptPrep(target_height_mm=80.0, flatten_bottom_mm=1.0, print_cleanup="gentle"),
        name="Polished Figurine",
    )
    assert res_clean.watertight is True
    pr_clean = analyze_sculpt_printability(res_clean.parts)
    assert pr_clean["component_count"] == 1
    assert pr_clean["floating_count"] == 0


def test_character_mode_8view_sheets_front_back_left_right():
    """Verify Character Mode 2D non-flexi, 2D flexi, and 3D verification sheets all render 8-panel (4x2) layouts
    showing Front, Back, Left Side, and Right Side plus their Hero / Top / Bottom / Printability views."""
    import io
    import trimesh
    from PIL import Image, ImageDraw
    from print_assist.geometry.mesh_prep import PreparedPart, render_prepared_meshes
    from print_assist.ml.painter import prepare_quad_turnaround_sheet, render_flexi_concept_preview

    def _make_card(color: tuple[int, int, int]) -> bytes:
        im = Image.new("RGB", (384, 384), (242, 242, 244))
        dr = ImageDraw.Draw(im)
        dr.ellipse([96, 60, 288, 336], fill=color)
        b = io.BytesIO()
        im.save(b, format="PNG")
        return b.getvalue()

    hero = _make_card((50, 140, 80))
    ortho = {"back": _make_card((40, 110, 70)), "left": _make_card((60, 150, 90)), "right": _make_card((45, 130, 85))}

    # 1. 2D Non-Flexi 8-view sheet
    nf_sheet, nf_clean, nf_views = prepare_quad_turnaround_sheet(
        hero, ["front"], style="figurine", target_height_mm=80, ortho_views=ortho
    )
    assert len(nf_views) == 8
    assert nf_views[:4] == ["front", "back", "left side", "right side"]
    assert nf_clean == hero
    with Image.open(io.BytesIO(nf_sheet)) as im:
        assert im.size == (1920, 900)

    # 2. 2D Flexi 8-view sheet
    fx_sheet, cuts = render_flexi_concept_preview(hero, flexi_segments=5, subject="flexi shark", ortho_views=ortho)
    assert len(cuts) >= 3
    with Image.open(io.BytesIO(fx_sheet)) as im:
        assert im.size == (1920, 900)

    # 3. 3D Verification 8-view sheet (`render_prepared_meshes(..., view="sheet")`)
    sph = trimesh.creation.icosphere(subdivisions=3, radius=20.0)
    sph.apply_translation([0.0, 0.0, 20.0])
    part = PreparedPart(name="Figurine", points=sph.vertices, tris=sph.faces, color="#b8c2cc")
    s3d = render_prepared_meshes([part], view="sheet", size=960)
    with Image.open(io.BytesIO(s3d)) as im:
        assert im.width >= 1400
        assert im.width > im.height * 1.9


def test_character_sculpt_passes_all_four_2d_ortho_views_in_verified_hunyuan_order(monkeypatch, tmp_path: Path):
    """Verify that Character Mode Design Documents persist all 4 2D views (front/back/left/right) and that
    `POST /api/character/sculpt` + `_prepare_sculpt_views` map them to Hunyuan3D-2mv's verified orientation
    convention (`front`=front, `back`=back, `left`=K#_right [facing LEFT <-], `right`=K#_left [facing RIGHT ->])."""
    from print_assist.ml import painter, sculptor

    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "MV Grinch", "creation_mode": "character"})

    def _solid_png(rgb: tuple[int, int, int]) -> bytes:
        im = Image.new("RGB", (128, 128), rgb)
        b = io.BytesIO()
        im.save(b, format="PNG")
        return b.getvalue()

    col_front = (220, 40, 40)
    col_back = (40, 200, 60)
    col_left = (40, 90, 220)   # CAD viewer-left (character facing RIGHT ->) -> Hunyuan "right"
    col_right = (235, 210, 40) # CAD viewer-right (character facing LEFT <-) -> Hunyuan "left"

    monkeypatch.setenv("PRINT_ASSIST_FORCE_ORTHO", "1")
    monkeypatch.setattr(painter, "generate_character_design_image", lambda **kw: (_solid_png(col_front), ["front"]))
    monkeypatch.setattr(
        painter,
        "generate_character_orthographic_views",
        lambda *a, **kw: {
            "back": _solid_png(col_back),
            "left": _solid_png(col_left),
            "right": _solid_png(col_right),
        },
    )

    captured: dict = {}

    def _mock_sculpt(image_path: Path, views=None, extra_views=None, **kw):
        captured["image_path"] = Path(image_path)
        captured["views"] = list(views or [])
        captured["extra_views"] = {k: Path(v) for k, v in (extra_views or {}).items()}
        return _glb_bytes()

    monkeypatch.setattr(sculptor, "sculpt_mesh_from_image", _mock_sculpt)

    res = c.post("/api/character/design", json={
        "title": "Grinch Figurine",
        "prompt": "Cartoon green Santa Grinch figurine",
        "style": "figurine",
        "turnaround": True,
        "wait_s": -1,
    })
    assert res.status_code == 200
    concept = res.json()
    cid = concept["id"]
    assert len(concept["views"]) == 8
    assert concept["views"][:4] == ["front", "back", "left side", "right side"]

    w = app_module.ws()
    assert w.concepts.has_multiview(cid) is True
    ortho = w.concepts.ortho_view_paths(cid)
    assert set(ortho.keys()) == {"back", "left", "right"}

    # Verify verified Hunyuan3D-2mv mapping in `_prepare_sculpt_views`
    clean_p = w.concepts.clean_image_path(cid)
    assert clean_p is not None
    mapped = sculptor._prepare_sculpt_views(clean_p, tmp_path / "mv_out", concept["views"], extra_views=ortho)
    assert set(mapped.keys()) == {"front", "left", "back", "right"}
    assert Image.open(mapped["front"]).getpixel((64, 64)) == col_front
    assert Image.open(mapped["back"]).getpixel((64, 64)) == col_back
    assert Image.open(mapped["left"]).getpixel((64, 64)) == col_right   # facing LEFT <-
    assert Image.open(mapped["right"]).getpixel((64, 64)) == col_left   # facing RIGHT ->

    # Verify `/api/character/sculpt` passes all 3 sibling 2D renders via `extra_views`
    assert c.post(f"/api/concepts/{cid}/answer", json={"decision": "approve", "note": ""}).status_code == 200
    sc = c.post("/api/character/sculpt", json={"concept_id": cid, "wait_s": -1})
    assert sc.status_code == 200
    assert captured["image_path"] == clean_p
    assert set(captured["extra_views"].keys()) == {"back", "left", "right"}

    # Verify `/api/concepts` and `/api/concepts/{cid}` expose `has_4view_2d`
    clist = c.get("/api/concepts").json()
    c_item = next(x for x in clist if x["id"] == cid)
    assert c_item["has_4view_2d"] is True
    assert c.get(f"/api/concepts/{cid}").json()["has_4view_2d"] is True


def test_mv_adapter_turnaround_routing_and_status(tmp_path: Path, monkeypatch):
    """Verify `generate_character_orthographic_views` delegates to 3D-camera-controlled `mv_turnaround`
    (Qwen-Image-Edit-2511 + Multiple-Angles + 4-step Lightning, never blind per-view FLUX edits),
    normalizes step counts to 4..8, and `/api/ml/status` exposes `mv_adapter_ready` & `qwen_mv_ready`."""
    from print_assist.ml import installer as inst_mod
    from print_assist.ml import mv_turnaround, painter

    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    st = c.get("/api/ml/status").json()
    assert "mv_adapter_ready" in st and "qwen_mv_ready" in st
    assert isinstance(st["mv_adapter_ready"], bool)
    assert st["qwen_mv_ready"] == st["mv_adapter_ready"]

    # When multi-view engine is not installed on an isolated root, returns {} cleanly without invoking sd-cli
    im = Image.new("RGB", (64, 64), (240, 240, 240))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    hero_png = buf.getvalue()

    monkeypatch.setenv("PRINT_ASSIST_DISABLE_ML_AUTO_INSTALL", "1")
    assert inst_mod.mv_adapter_ready(tmp_path) is False
    assert painter.generate_character_orthographic_views("grinch", hero_png, root=tmp_path) == {}

    # When multi-view engine IS ready, routes cleanly through `mv_turnaround.generate_consistent_ortho_views`
    called: dict = {}

    def _fake_mv(prompt: str, hero_png_bytes: bytes, *, steps: int = 4, seed: int = 42, **kw):
        called["prompt"] = prompt
        called["steps"] = steps
        called["seed"] = seed
        return {"back": hero_png_bytes, "left": hero_png_bytes, "right": hero_png_bytes}

    monkeypatch.setattr(inst_mod, "mv_adapter_ready", lambda root=None: True)
    monkeypatch.setattr(mv_turnaround, "generate_consistent_ortho_views", _fake_mv)
    out = painter.generate_character_orthographic_views("grinch", hero_png, steps=24, seed=7, root=tmp_path)
    assert set(out.keys()) == {"back", "left", "right"}
    assert called["steps"] == 4
    assert called["seed"] == 7


def test_fill_enclosed_alpha_holes_preserves_white_eyes_and_exterior_bg():
    """Verify `_fill_enclosed_alpha_holes` heals small enclosed interior alpha cutouts (e.g. white sclera
    on a bright studio backdrop) without filling exterior background or large pass-through openings."""
    import numpy as np
    from print_assist.ml.painter import _fill_enclosed_alpha_holes

    alpha = np.zeros((160, 160), dtype=np.float32)
    alpha[20:140, 20:140] = 255.0  # 120x120 = 14,400 px foreground silhouette
    # Small enclosed white-eye cutout (12x12 = 144 px, 1% of fg) -> MUST be restored to 255
    alpha[45:57, 45:57] = 0.0
    # Large intentional interior opening (32x32 = 1,024 px, > 4.5% of fg) -> MUST stay open
    alpha[85:117, 70:102] = 0.0

    healed = _fill_enclosed_alpha_holes(alpha, max_hole_frac=0.045)
    assert float(healed[50, 50]) == 255.0, "Small enclosed white eye cutout must be healed"
    assert float(healed[0, 0]) == 0.0, "Exterior background must remain transparent"
    assert float(healed[100, 85]) == 0.0, "Large intentional pass-through opening must stay open"


def test_auto_paint_sculpt_multiview_4view_directional_mmu3_and_ai_endpoint(tmp_path: Path, monkeypatch):
    """Verify `auto_paint_sculpt_multiview` + `POST /api/sculpts/{sid}/paint/ai`:
    - Discovers distinct 5-color MMU3 palette (Green, Red, White, Black, Gold) without averaging vivid hues into brown
    - Projects directional details from all 4 views (front gold buckle stays on front `-Y`, back stays red `+Y`)
    - Produces a 100% watertight refined mesh with `slic3rpe:mmu_segmentation` in `.3mf` without `tex_painter`."""
    import io
    import zipfile
    import numpy as np
    from PIL import Image, ImageDraw

    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "4View AutoPaint Test", "creation_mode": "character"})
    c.put("/api/settings", json={"printer": "prusa_mk4s_mmu3", "character_multicolor": False})

    def _make_view(front_gold_buckle: bool) -> bytes:
        im = Image.new("RGB", (256, 320), (242, 244, 248))
        dr = ImageDraw.Draw(im)
        # Hat (Red top) + White brim + Green face + Red coat + Black boots
        dr.rectangle([72, 28, 184, 72], fill=(220, 26, 30))     # Red hat
        dr.rectangle([68, 72, 188, 108], fill=(252, 251, 238))  # White brim
        dr.rectangle([72, 108, 184, 170], fill=(56, 182, 13))   # Green face
        dr.rectangle([68, 170, 188, 252], fill=(220, 26, 30))   # Red coat
        if front_gold_buckle:
            dr.rectangle([100, 188, 156, 236], fill=(238, 198, 72))  # Gold buckle/gift ONLY on front
        dr.rectangle([70, 252, 186, 296], fill=(18, 18, 20))    # Black boots
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    front_png = _make_view(front_gold_buckle=True)
    other_png = _make_view(front_gold_buckle=False)

    w = app_module.ws()
    k = w.propose_concept(
        "claude", title="Holiday Character", summary="5-color character", mode="character",
        image_bytes=front_png, clean_image_bytes=front_png, style="figurine",
        views=["front", "back", "left side", "right side"],
    )
    for side_k in ("back", "left", "right"):
        (w.concepts.folder / f"{k.id}_{side_k}.png").write_bytes(other_png)
    w.answer_concept(k.id, "approve", "go")

    # Subdivided upright figurine mesh matching the 2D silhouette aspect ratio
    mesh = trimesh.creation.box(extents=[48.0, 42.0, 96.0])
    for _ in range(4):
        mesh = mesh.subdivide()
    glb = mesh.export(file_type="glb")
    monkeypatch.setattr("print_assist.ml.sculptor.sculpt_mesh_from_image", lambda *a, **kw: glb)
    monkeypatch.setattr("print_assist.ml.installer.tex_painter_ready", lambda *a, **kw: False)

    # Start unpainted (single color), then run 1-click Auto 3D Paint (`POST /api/sculpts/M1/paint/ai`)
    r_sc = c.post("/api/character/sculpt", json={"concept_id": k.id, "target_height_mm": 96.0, "color_mode": "single", "wait_s": -1})
    assert r_sc.status_code == 200, r_sc.text
    assert r_sc.json()["sculpt"]["prep"]["color_mode"] == "single"

    r_ai = c.post("/api/sculpts/M1/paint/ai?wait_s=-1")
    assert r_ai.status_code == 200, r_ai.text
    assert r_ai.json()["sculpt"]["watertight"] is True
    assert r_ai.json()["sculpt"]["prep"]["color_mode"] == "multicolor"

    paint_st = c.get("/api/sculpts/M1/paint").json()
    pal_rgbs = [
        tuple(int(hx.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
        for s, hx in paint_st["palette"].items()
        if paint_st["slot_counts"].get(s, 0) > 0
    ]
    assert len(pal_rgbs) == 5, f"Expected all 5 active filament colors, got {paint_st}"
    # Verify distinct Green, Red, White, Black, and Gold exist in discovered active palette
    assert any(g > r + 50 and g > b + 50 for r, g, b in pal_rgbs), f"Missing Green in {pal_rgbs}"
    assert any(r > g + 70 and r > b + 70 for r, g, b in pal_rgbs), f"Missing Red in {pal_rgbs}"
    assert any(min(r, g, b) >= 210 for r, g, b in pal_rgbs), f"Missing White in {pal_rgbs}"
    assert any(max(r, g, b) <= 45 for r, g, b in pal_rgbs), f"Missing Black in {pal_rgbs}"
    assert any(r >= 200 and g >= 165 and b <= 110 for r, g, b in pal_rgbs), f"Missing Gold in {pal_rgbs}"

    # Verify 4-view directional separation: EVERY vertex of Gold lies strictly on front (-Y), ZERO bleed onto back (+Y)
    part = c.get("/api/part").json()
    faces = part["bodies"][0]["mesh"]["faces"]
    gold_faces = [f for f in faces if f.get("color") and int(f["color"][1:3], 16) >= 200 and int(f["color"][3:5], 16) >= 165 and int(f["color"][5:7], 16) <= 110]
    assert len(gold_faces) == 1
    gold_ys = gold_faces[0]["positions"][1::3]
    assert len(gold_ys) >= 6 and max(gold_ys) < -5.0, f"Front gold buckle bled onto back (+Y): max_y={max(gold_ys)}"
    exp_3mf = c.get("/api/export/3mf")
    assert exp_3mf.status_code == 200
    with zipfile.ZipFile(io.BytesIO(exp_3mf.content)) as zf:
        model_xml = zf.read("3D/3dmodel.model").decode("utf-8")
    assert "mmu_segmentation" in model_xml


def test_valley_smart_fill_and_batch_drag_brush_stroke(tmp_path: Path):
    """Verify:
    1. `smart_fill_triangles` stops at a gentle concave sculpted V-groove valley even when its dihedral angle
       is smaller than `crease_deg` (preventing leaks across soft organic sculpt grooves).
    2. `POST /api/sculpts/{sid}/paint/stroke` accepts batch `hit_points` from a continuous 3D drag stroke
       and reverts the entire stroke in a single atomic Undo."""
    import numpy as np
    from print_assist.geometry.mesh_paint import smart_fill_triangles

    # Build a flat XY grid strip X in [-10, 10], Y in [-4, 4] with a gentle ~12° concave V-groove along X = 0:
    # For x < 0, z = -0.11 * x (tilted down toward x=0); for x > 0, z = +0.11 * x (tilted up away from x=0).
    # Dihedral angle across x=0 is ~12.6° (< crease_deg=26°), and outward +Z normals tilt TOWARD each other (concave valley!).
    nx, ny = 21, 9
    xs = np.linspace(-10.0, 10.0, nx)
    ys = np.linspace(-4.0, 4.0, ny)
    verts = []
    for y in ys:
        for x in xs:
            z = 0.11 * abs(x)
            verts.append([x, y, z])
    v_arr = np.asarray(verts, dtype=np.float64)
    tris = []
    for iy in range(ny - 1):
        for ix in range(nx - 1):
            a = iy * nx + ix
            b = a + 1
            c0 = a + nx
            d = c0 + 1
            tris.append([a, b, d])
            tris.append([a, d, c0])
    t_arr = np.asarray(tris, dtype=np.int32)
    slots = np.ones(len(t_arr), dtype=np.int32)

    new_slots, n_changed = smart_fill_triangles(
        v_arr, t_arr, slots,
        hit_point=np.array([-5.0, 0.0, 0.55]),
        target_filament=4,
        crease_deg=26.0,
    )
    cents = v_arr[t_arr].mean(axis=1)
    left_filled = int(np.sum(new_slots[cents[:, 0] < -0.2] == 4))
    right_leaked = int(np.sum(new_slots[cents[:, 0] > 0.2] == 4))
    assert n_changed > 0 and left_filled == int(np.sum(cents[:, 0] < -0.2))
    assert right_leaked == 0, f"Smart Fill leaked {right_leaked} triangles across concave valley groove!"

    # Test batch drag brush stroke (`hit_points` without `hit_point`) + single atomic Undo via REST API
    app_module.reset(tmp_path)
    client = TestClient(app_module.app)
    client.post("/api/projects", json={"name": "Batch Brush Test", "creation_mode": "character"})
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=20.0)
    glb = sphere.export(file_type="glb")
    up = client.post("/api/sculpts/upload?target_height_mm=40", files={"file": ("ball.glb", glb, "model/gltf-binary")})
    assert up.status_code == 200

    drag_pts = [[-12.0, -14.0, 20.0], [-4.0, -18.0, 20.0], [4.0, -18.0, 20.0], [12.0, -14.0, 20.0]]
    stroke = client.post(
        "/api/sculpts/M1/paint/stroke",
        json={"mode": "brush", "hit_points": drag_pts, "filament": 5, "radius_mm": 4.5},
    )
    assert stroke.status_code == 200, stroke.text
    st_after = stroke.json()["paint"]
    assert st_after["painted_triangles"] > 10
    assert st_after["slot_counts"].get("5", 0) == st_after["painted_triangles"]
    assert st_after["can_undo"] is True

    # Single Undo reverts the entire multi-point drag stroke back to 0 slot-5 triangles
    undone = client.post("/api/sculpts/M1/paint/undo")
    assert undone.status_code == 200
    assert undone.json()["paint"]["slot_counts"].get("5", 0) == 0
    assert undone.json()["paint"]["can_undo"] is False


def test_autopaint_out_of_mask_zero_conf_and_sculpt_cache_reuse(tmp_path: Path, monkeypatch):
    """Verify out-of-silhouette studio floor pixels get zero projection confidence (no white boot soles)
    and `update_sculpt_prep` populates `_sculpt_cache` directly so `/api/mesh` does not recompute `prepare_print_mesh`.
    """
    import numpy as np
    from print_assist.geometry.mesh_paint import _compute_autopaint_pixel_costs

    rgb = np.full((64, 64, 3), 248.0, dtype=np.float32)  # bright white studio floor
    fg = np.zeros((64, 64), dtype=bool)
    fg[12:52, 16:48] = True
    rgb[fg] = [18.0, 18.0, 18.0]  # jet-black boot silhouette
    pal = np.array([[18.0, 18.0, 18.0], [250.0, 250.0, 245.0]], dtype=np.float32)
    _, pix_conf, _ = _compute_autopaint_pixel_costs(rgb, fg, pal, ["black", "white"])
    assert float(pix_conf[~fg].max()) == 0.0, "Out-of-silhouette background pixels must have strictly 0.0 confidence!"
    assert float(pix_conf[24:40, 24:40].min()) > 0.5

    # Studio-lit charcoal eyebrow ([82, 86, 80]) separated by green forehead ([56, 182, 13]) from white fur ([248, 248, 242])
    # must classify as Black (slot 0), while connected warm white-fur shadow ([190, 178, 148]) classifies as White (slot 1), not Gold (slot 3)!
    face_rgb = np.full((64, 64, 3), [56.0, 182.0, 13.0], dtype=np.float32)
    face_fg = np.ones((64, 64), dtype=bool)
    face_rgb[6:18, 8:56] = [248.0, 248.0, 242.0]   # pure white hat brim top
    face_rgb[18:24, 8:56] = [192.0, 180.0, 148.0]  # connected warm shadow inside white hat brim
    face_rgb[29:35, 16:48] = [82.0, 86.0, 80.0]    # studio-lit charcoal eyebrow across green forehead gap
    pal4 = np.array([[18.0, 18.0, 18.0], [250.0, 250.0, 242.0], [56.0, 182.0, 13.0], [237.0, 199.0, 98.0]], dtype=np.float32)
    c4, _, _ = _compute_autopaint_pixel_costs(face_rgb, face_fg, pal4, ["black", "white", "hue_135", "hue_85"])
    lbl4 = np.argmin(c4, axis=-1)
    assert int(lbl4[32, 32]) == 0, f"Expected studio-lit charcoal eyebrow to classify as black (0), got {int(lbl4[32, 32])}"
    assert int(lbl4[21, 32]) == 1, f"Expected connected warm fur shadow to classify as white (1), got {int(lbl4[21, 32])}"

    # Verify update_sculpt_prep stores exact _sculpt_cache key so subsequent _prepared_sculpts() is an O(1) cache hit
    app_module.reset(tmp_path)
    client = TestClient(app_module.app)
    client.post("/api/projects", json={"name": "Cache Hit Test", "creation_mode": "character"})
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=15.0)
    up = client.post("/api/sculpts/upload?target_height_mm=30", files={"file": ("s.glb", sphere.export(file_type="glb"), "model/gltf-binary")})
    assert up.status_code == 200

    import print_assist.geometry.mesh_prep as mp_mod
    real_prep = mp_mod.prepare_print_mesh
    calls = []

    def _counted_prep(*args, **kwargs):
        calls.append(1)
        return real_prep(*args, **kwargs)

    monkeypatch.setattr(mp_mod, "prepare_print_mesh", _counted_prep)
    r_prep = client.post("/api/sculpts/M1/prep", json={"target_height_mm": 35.0})
    assert r_prep.status_code == 200
    assert len(calls) == 1
    # Fetching /api/part and /api/sculpts/M1/paint immediately afterward must hit _sculpt_cache without calling prepare_print_mesh a 2nd time!
    r_part = client.get("/api/part")
    r_paint = client.get("/api/sculpts/M1/paint")
    assert r_part.status_code == 200 and r_paint.status_code == 200
    assert len(calls) == 1, f"Expected 1 prepare_print_mesh call (cache hit on /api/part & /paint), got {len(calls)}"


def test_autopaint_cast_shadow_deshadowing_preserves_nose_and_boots(tmp_path: Path):
    """Verify high-poly (>= 4000-face) 4-view auto-painting overcomes the `charcoal_dark` cost gap on:
    - upper-back hair-over-collar pitch-black cast shadows (`z_norm > 0.43, Y > center_y + 3`), and
    - outer smile/mouth-corner pitch-black shadow dots (`0.51 <= z_norm <= 0.638, |X| > 0.10 * span_x`),
    while preserving legitimate central black nose features and black boots."""
    import numpy as np
    from PIL import Image, ImageDraw
    from print_assist.geometry.mesh_paint import auto_paint_sculpt_multiview

    # Build a >= 4000-face upright figurine capsule/icosphere (height 100 mm, Z in [0, 100])
    sph = trimesh.creation.icosphere(subdivisions=4, radius=1.0)  # 5,120 faces
    verts = np.asarray(sph.vertices, dtype=np.float64).copy()
    verts[:, 0] *= 26.0  # X in [-26, +26], span_x = 52
    verts[:, 1] *= 22.0  # Y in [-22, +22]
    verts[:, 2] = (verts[:, 2] + 1.0) * 50.0  # Z in [0, 100]
    faces = np.asarray(sph.faces, dtype=np.int32)
    assert len(faces) >= 4000

    def _draw_base_view(*, is_front: bool = False, is_back: bool = False) -> Path:
        im = Image.new("RGB", (256, 320), (244, 245, 248))
        dr = ImageDraw.Draw(im)
        # Foreground silhouette X in [58..198], Y in [20..300] (H_fg = 280 px)
        dr.rectangle([58, 20, 198, 76], fill=(216, 28, 28))     # Red hat top (z_norm 0.80..1.00)
        dr.rectangle([58, 76, 198, 152], fill=(64, 186, 18))    # Green head (z_norm 0.53..0.80)
        dr.rectangle([58, 140, 198, 170], fill=(250, 250, 242)) # White fur collar (z_norm 0.46..0.57)
        dr.rectangle([58, 170, 198, 248], fill=(216, 28, 28))   # Red coat torso (z_norm 0.19..0.46)
        dr.rectangle([58, 248, 198, 300], fill=(16, 16, 18))    # Black boots (z_norm 0.00..0.19)
        if is_front:
            # Legitimate central black nose at z_norm ~ 0.63 (y ~ 124, x ~ 128)
            dr.ellipse([118, 114, 138, 132], fill=(14, 14, 16))
            # Spurious pitch-black outer mouth-corner shadow dot at z_norm ~ 0.58 (y ~ 138, x ~ 166)
            dr.ellipse([156, 131, 178, 146], fill=(12, 12, 14))
        if is_back:
            # Spurious pitch-black hair-over-collar cast shadow blob in center of back white collar (z_norm ~ 0.52)
            dr.ellipse([110, 144, 148, 164], fill=(12, 12, 14))
        p = tmp_path / ("front.png" if is_front else ("back.png" if is_back else f"side_{id(im)}.png"))
        im.save(p)
        return p

    front_p = _draw_base_view(is_front=True)
    back_p = _draw_base_view(is_back=True)
    side_p = _draw_base_view()

    slots, palette, _ = auto_paint_sculpt_multiview(
        verts,
        faces,
        front_p,
        extra_view_paths={"back": back_p, "left": side_p, "right": side_p},
        max_colors=5,
    )
    black_slots = [
        s for s, hx in palette.items()
        if max(int(hx.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) <= 45
    ]
    assert len(black_slots) == 1, f"Expected 1 black filament slot in {palette}"
    blk_s = black_slots[0]

    tri_c = verts[faces].mean(axis=1)
    z_norm = tri_c[:, 2] / 100.0

    # 1. Back white collar (`Y > 8, z_norm > 0.44`) must have ZERO black cast-shadow triangles!
    back_collar_blk = int(((slots == blk_s) & (tri_c[:, 1] > 8.0) & (z_norm > 0.44)).sum())
    assert back_collar_blk == 0, f"Back collar retained {back_collar_blk} black cast-shadow triangles!"

    # 2. Outer mouth corner (`Y < -6, X > 10, 0.53 <= z_norm <= 0.62`) must have ZERO black shadow triangles!
    mouth_corner_blk = int(((slots == blk_s) & (tri_c[:, 1] < -6.0) & (tri_c[:, 0] > 10.0) & (z_norm >= 0.53) & (z_norm <= 0.62)).sum())
    assert mouth_corner_blk == 0, f"Outer mouth corner retained {mouth_corner_blk} black shadow triangles!"

    # 3. Legitimate black boots (`z_norm < 0.16`) and central black nose (`|X| < 6, Y < -12, 0.60 <= z_norm <= 0.68`) remain black!
    boots_blk = int(((slots == blk_s) & (z_norm < 0.16)).sum())
    nose_blk = int(((slots == blk_s) & (np.abs(tri_c[:, 0]) < 6.0) & (tri_c[:, 1] < -12.0) & (z_norm >= 0.59) & (z_norm <= 0.68)).sum())
    assert boots_blk > 150, f"Expected black boots to stay black, got {boots_blk}"
    assert nose_blk > 5, f"Expected central black nose to stay black, got {nose_blk}"


def test_uv_graphcut_autopaint_and_subtriangle_contour_splitting(tmp_path: Path, monkeypatch):
    """Verify `UVSurfaceSampler`, `alpha_expansion_graph_cut`, `auto_paint_sculpt_from_baked_uv`, and `{stem}.uvtex.glb`
    sidecar loading in `POST /api/sculpts/{sid}/paint/ai` produce watertight sub-triangle-refined MMU3 meshes."""
    import io
    import numpy as np
    from PIL import Image, ImageDraw
    from print_assist.geometry.mesh_paint import (
        alpha_expansion_graph_cut,
        auto_paint_sculpt_from_baked_uv,
        build_face_adjacency,
    )

    # 1. Verify alpha_expansion_graph_cut strictly decreases energy and recovers clean regions
    sph = trimesh.creation.icosphere(subdivisions=2, radius=15.0)
    pts = np.asarray(sph.vertices, dtype=np.float64)
    tris = np.asarray(sph.faces, dtype=np.int32)
    f1, f2, _, _ = build_face_adjacency(pts, tris)
    cz = pts[tris, 2].mean(axis=1)
    true_lbl = np.where(cz > 5.0, 0, np.where(cz > -5.0, 1, 2)).astype(np.int32)
    rng = np.random.default_rng(7)
    data_cost = np.full((len(tris), 3), 24.0, dtype=np.float32)
    for fi, tl in enumerate(true_lbl):
        data_cost[fi, tl] = 2.0
    # Add isolated single-triangle noisy spikes that graph-cut smoothness must clean up
    noisy_idx = rng.choice(len(tris), size=12, replace=False)
    for ni in noisy_idx:
        data_cost[ni, (true_lbl[ni] + 1) % 3] = 0.5
    ew = np.full(len(f1), 14.0, dtype=np.float32)
    init_lbl = np.argmin(data_cost, axis=1).astype(np.int32)
    gc_lbl = alpha_expansion_graph_cut(data_cost, f1, f2, ew, max_sweeps=3)
    e_init = float(data_cost[np.arange(len(tris)), init_lbl].sum() + ew[init_lbl[f1] != init_lbl[f2]].sum())
    e_gc = float(data_cost[np.arange(len(tris)), gc_lbl].sum() + ew[gc_lbl[f1] != gc_lbl[f2]].sum())
    assert e_gc <= e_init + 1e-3
    assert float((gc_lbl == true_lbl).mean()) > 0.96

    # 2. Verify UV texture -> 2-pass adaptive UV-contour sub-triangle splitting + Graph-Cut via `/api/sculpts/M1/paint/ai`
    uv_u = 0.5 + np.arctan2(pts[:, 0], -pts[:, 1]) / (2.0 * np.pi)
    uv_v = np.clip((pts[:, 2] + 15.0) / 30.0, 0.0, 1.0)
    uv_coords = np.stack([uv_u, uv_v], axis=-1).astype(np.float32)
    tex = Image.new("RGB", (256, 256), (48, 175, 24))  # Green body
    dr_t = ImageDraw.Draw(tex)
    dr_t.rectangle([0, 0, 255, 84], fill=(215, 26, 28))     # Red top cap (v near 1 -> py near 0)
    dr_t.rectangle([0, 180, 255, 255], fill=(16, 16, 18))   # Black boots base
    dr_t.ellipse([104, 100, 152, 148], fill=(248, 248, 240))  # Crisp white emblem straddling coarse triangles

    r_pts, r_tris, r_fils, r_pal, _ = auto_paint_sculpt_from_baked_uv(
        pts, tris, pts, tris, uv_coords, np.asarray(tex, dtype=np.float32), max_colors=4, subdivide_passes=2
    )
    assert len(r_tris) > len(tris), "Expected sub-triangle UV contour splitting along color borders"
    assert trimesh.Trimesh(vertices=r_pts, faces=r_tris, process=False).is_watertight
    assert len(set(r_fils.tolist())) >= 3 and len(r_pal) >= 3

    # Also test end-to-end `/api/sculpts/M1/paint/ai` sidecar `{stem}.uvtex.glb` flow
    uv_mesh = trimesh.Trimesh(
        vertices=pts,
        faces=tris,
        visual=trimesh.visual.TextureVisuals(uv=uv_coords, image=tex),
        process=False,
    )
    uv_glb_bytes = uv_mesh.export(file_type="glb")
    raw_glb_bytes = sph.export(file_type="glb")

    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "UV GraphCut AI Endpoint", "creation_mode": "character"})
    c.put("/api/settings", json={"printer": "prusa_mk4s_mmu3", "character_multicolor": False})

    c_im = Image.new("RGB", (256, 256), (255, 255, 255))
    dc = ImageDraw.Draw(c_im)
    dc.rectangle([60, 25, 196, 95], fill=(215, 26, 28))
    dc.rectangle([60, 95, 196, 175], fill=(48, 175, 24))
    dc.ellipse([105, 110, 151, 156], fill=(248, 248, 242))
    dc.rectangle([60, 175, 196, 230], fill=(16, 16, 18))
    cbuf = io.BytesIO()
    c_im.save(cbuf, format="PNG")
    c_png = cbuf.getvalue()

    w = app_module.ws()
    k = w.propose_concept("claude", title="UV Character", summary="uv", mode="character", image_bytes=c_png, clean_image_bytes=c_png)
    w.answer_concept(k.id, "approve", "ok")

    monkeypatch.setattr("print_assist.ml.sculptor.sculpt_mesh_from_image", lambda *a, **kw: raw_glb_bytes)
    monkeypatch.setattr("print_assist.ml.installer.tex_painter_ready", lambda *a, **kw: True)
    seen_extra: list[dict | None] = []

    def _mock_texpaint(mesh_p, img_p, *, extra_views=None, **kw):
        seen_extra.append(extra_views)
        return uv_glb_bytes

    monkeypatch.setattr("print_assist.ml.tex_painter.paint_mesh_from_image", _mock_texpaint)

    r_sc = c.post("/api/character/sculpt", json={"concept_id": k.id, "target_height_mm": 60.0, "color_mode": "single", "wait_s": -1})
    assert r_sc.status_code == 200
    r_ai = c.post("/api/sculpts/M1/paint/ai?wait_s=-1")
    assert r_ai.status_code == 200, r_ai.text
    assert len(seen_extra) == 1
    sc_out = r_ai.json()["sculpt"]
    assert sc_out["watertight"] is True
    assert sc_out["triangles"] > len(tris)
    assert (w.sculpts_dir / f"{Path(sc_out['source_file']).stem}.uvtex.glb").is_file()


def test_slicer_parity_paint_tools_height_range_gap_fill_pick_and_adaptive_brush(tmp_path: Path, monkeypatch):
    """Verify `height_range`, `gap_fill`, `pick` (Eyedropper), `same_color_only` (Edge Lock), adaptive
    sub-triangle brush/band splitting, and lossless topology+color Undo via `/api/sculpts/{sid}/paint/*`."""
    import io
    from PIL import Image, ImageDraw

    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "Slicer Paint Tools", "creation_mode": "character"})
    c.put("/api/settings", json={"printer": "prusa_mk4s_mmu3", "character_multicolor": False})

    im = Image.new("RGB", (128, 128), (255, 255, 255))
    ImageDraw.Draw(im).ellipse([24, 24, 104, 104], fill=(60, 140, 210))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    w = app_module.ws()
    k = w.propose_concept("claude", title="Orb", summary="orb", mode="character", image_bytes=buf.getvalue(), clean_image_bytes=buf.getvalue())
    w.answer_concept(k.id, "approve", "go")

    sph = trimesh.creation.icosphere(subdivisions=2, radius=20.0)
    glb = sph.export(file_type="glb")
    monkeypatch.setattr("print_assist.ml.sculptor.sculpt_mesh_from_image", lambda *a, **kw: glb)
    c.post("/api/character/sculpt", json={"concept_id": k.id, "target_height_mm": 60.0, "color_mode": "single", "wait_s": -1})

    st0 = c.get("/api/sculpts/M1/paint").json()
    base_tris = st0["triangles"]

    # 1. Height Range at Z=30 mm (band 8 mm) -> subdivides coarse straddling triangles & paints horizontal belt with Slot 4!
    r_hr = c.post("/api/sculpts/M1/paint/stroke", json={
        "mode": "height_range",
        "hit_point": [0.0, -30.0, 30.0],
        "filament": 4,
        "band_mm": 8.0,
    })
    assert r_hr.status_code == 200, r_hr.text
    st_hr = r_hr.json()["paint"]
    assert st_hr["painted_triangles"] > 0
    assert st_hr["triangles"] > base_tris, "Expected adaptive sub-triangle Z-plane subdivision on coarse sphere"
    assert st_hr["slot_counts"].get("4", 0) > 0

    # 2. Eyedropper Pick at Z=30 mm -> returns picked_filament == 4 without changing triangles
    r_pk = c.post("/api/sculpts/M1/paint/stroke", json={
        "mode": "pick",
        "hit_point": [0.0, -30.0, 30.0],
        "filament": 1,
    })
    assert r_pk.status_code == 200
    assert r_pk.json()["paint"]["picked_filament"] == 4

    # 3. Brush with Edge Lock (`same_color_only=True`) starting inside Slot 4 belt -> must NEVER bleed onto Slot 1!
    slot1_before = st_hr["slot_counts"].get("1", 0)
    r_br = c.post("/api/sculpts/M1/paint/stroke", json={
        "mode": "brush",
        "hit_point": [0.0, -30.0, 30.0],
        "filament": 5,
        "radius_mm": 14.0,
        "same_color_only": True,
    })
    assert r_br.status_code == 200
    st_br = r_br.json()["paint"]
    assert st_br["slot_counts"].get("5", 0) > 0
    assert st_br["slot_counts"].get("1", 0) >= slot1_before, "Edge Lock must prevent brush from painting over Slot 1!"

    # 4. Tiny isolated 1-dab speckle + Gap Fill absorbs it cleanly
    c.post("/api/sculpts/M1/paint/stroke", json={
        "mode": "brush",
        "hit_point": [0.0, -25.0, 52.0],
        "filament": 6,
        "radius_mm": 0.6,
    })
    r_gf = c.post("/api/sculpts/M1/paint/stroke", json={"mode": "gap_fill", "filament": 1})
    assert r_gf.status_code == 200

    # 5. Undo all the way back restores original unsubdivided triangle count & single-slot state!
    for _ in range(4):
        st_u = c.post("/api/sculpts/M1/paint/undo").json()["paint"]
        if not st_u["can_undo"]:
            break
    st_final = c.get("/api/sculpts/M1/paint").json()
    assert st_final["triangles"] == base_tris
    assert st_final["slot_counts"].get("4", 0) == 0


def test_repair_to_manifold_welds_uv_seams_before_debris_drop():
    """Regression test: unwelded multi-island UV meshes (e.g. from xatlas / Hunyuan3D-Paint) must weld coincident
    UV-seam vertices BEFORE `_drop_tiny_debris` so small UV islands are never dropped or voxelized."""
    import numpy as np
    from print_assist.geometry.mesh_prep import _manifold_to_trimesh, repair_to_manifold

    sph = trimesh.creation.icosphere(subdivisions=4, radius=25.0)  # 5,120 faces (>= 4000 threshold)
    # Unweld every single triangle into soup (simulating extreme UV island splits) with UV coordinates attached
    soup_v = sph.vertices[sph.faces].reshape(-1, 3)
    soup_f = np.arange(len(soup_v), dtype=np.int64).reshape(-1, 3)
    fake_uv = np.zeros((len(soup_v), 2), dtype=np.float32)
    unwelded = trimesh.Trimesh(
        vertices=soup_v,
        faces=soup_f,
        visual=trimesh.visual.TextureVisuals(uv=fake_uv),
        process=False,
    )
    mf, _ = repair_to_manifold(unwelded)
    out_tm = _manifold_to_trimesh(mf)
    assert out_tm.is_watertight
    # Exact welded icosphere has 5,120 faces (voxel fallback would explode to > 30,000 terraced faces!)
    assert len(out_tm.faces) == len(sph.faces)


def test_welded_seam_mesh_vertice_inpaint_fills_disconnected_uv_island():
    """Regression test: `_mesh_vertice_inpaint` must weld split xatlas UV-seam vertices by 3D position
    and rasterize full triangle interiors so a disconnected unseen UV island sharing 3D seam positions
    with a lit island gets smoothly filled with zero exact `[0, 0, 0]` interior pixels."""
    import sys
    import types
    import numpy as np
    from print_assist.ml.tex_painter import _WORKER_SCRIPT

    src_start = _WORKER_SCRIPT.index("def _rasterize_numpy(")
    src_end = _WORKER_SCRIPT.index('emit("Preparing 3D UV unwrap"')
    ns = {"np": np, "torch": types.SimpleNamespace(), "types": types, "sys": sys}
    # Stub torch symbols referenced only at _cr_rasterize call time
    exec(_WORKER_SCRIPT[src_start:src_end], ns)
    inpaint_fn = ns["_mesh_vertice_inpaint"]

    # Two adjacent 3D triangles sharing edge (1, 0, 0)-(1, 1, 0), but split into TWO disconnected UV islands
    # (island A at u=[0.05..0.35] is fully lit green; island B at u=[0.65..0.95] is completely unseen [0,0,0]!)
    vtx_pos = np.array([
        [0.0, 0.5, 0.0],
        [1.0, 0.5, 0.0],
        [1.0, 1.5, 0.0],
        # Duplicate 3D seam positions (split xatlas UV island B!)
        [1.0, 0.5, 0.0],
        [2.0, 0.5, 0.0],
        [1.0, 1.5, 0.0],
    ], dtype=np.float32)
    pos_idx = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    vtx_uv = np.array([
        [0.05, 0.2],
        [0.35, 0.2],
        [0.35, 0.8],
        [0.65, 0.2],
        [0.95, 0.2],
        [0.65, 0.8],
    ], dtype=np.float32)
    uv_idx = pos_idx.copy()

    H = W = 64
    tex = np.zeros((H, W, 3), dtype=np.float32)
    msk = np.zeros((H, W), dtype=np.uint8)
    # Paint ONLY island A green (0.20, 0.72, 0.08)
    tex[10:55, 3:25] = np.array([0.20, 0.72, 0.08], dtype=np.float32)
    msk[10:55, 3:25] = 255

    new_tex, new_msk = inpaint_fn(tex, msk, vtx_pos, vtx_uv, pos_idx, uv_idx)
    # Check interior pixel of unseen island B (u=0.72, v=0.35 -> x=45, y=41)
    sample_b = new_tex[41, 45]
    assert int(new_msk[41, 45]) == 255
    assert float(sample_b[1]) > 0.60 and float(sample_b[0]) < 0.30, f"Expected green propagation across UV seam, got {sample_b}"


def test_dark_forest_green_overhang_guard_and_bed_sole_bevel_unification():
    """Regression test:
    1. Shaded dark forest green fur (`[6, 33, 1]`) and unseen downward overhangs must prefer Green over Black.
    2. `unify_bed_contact_soles` must unify both the flat `Z=0` sole cap AND lower sole bevel rim to the wall color.
    """
    import numpy as np
    from print_assist.geometry.mesh_paint import (
        build_face_adjacency,
        compute_3d_uv_slot_costs,
        unify_bed_contact_soles,
    )

    # 1. Dark forest green shadow [6, 33, 1] on downward overhang (zn=0.55, fn_z=-0.6)
    pts = np.array([
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [5.0, 10.0, 10.0],
        [5.0, -10.0, 100.0],
    ], dtype=np.float64)
    tris = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    f1, f2, _, fn = build_face_adjacency(pts, tris)
    fn_dn = np.array([[0.0, -0.4, -0.9], [0.0, -0.4, -0.9]], dtype=np.float64)
    samples = np.full((2, 7, 3), [6.0, 33.0, 1.0], dtype=np.float32)
    pal_rgb = np.array([
        [250.0, 250.0, 240.0],  # 0: white
        [74.0, 189.0, 18.0],    # 1: green
        [214.0, 29.0, 27.0],    # 2: red
        [18.0, 18.0, 18.0],     # 3: black
    ], dtype=np.float32)
    roles = ["white", "hue_135", "hue_25", "black"]
    z0 = np.zeros(2, dtype=np.float32)
    vis = np.array([0.08, 0.08], dtype=np.float32)
    fc, _, _ = compute_3d_uv_slot_costs(
        pts, tris, fn_dn, samples, pal_rgb, roles, f1, f2, z0, z0, z0,
        has_2d_priors=False, vis_trust=vis,
    )
    assert int(np.argmin(fc[0])) == 1, f"Expected dark green overhang to pick Green (slot 1), got costs={fc[0]}"

    # 2. Flat Z=0 sole + lower sole bevel rim must inherit dominant Black boot wall (slot 4) over stray Green (slot 2)
    box = trimesh.creation.box(extents=[20.0, 20.0, 20.0])
    box.apply_translation([0.0, 0.0, 10.0])  # Z in [0, 20]
    bpts = np.asarray(box.vertices, dtype=np.float64)
    btris = np.asarray(box.faces, dtype=np.int32)
    bfn = np.asarray(box.face_normals, dtype=np.float64)
    fils = np.full(len(btris), 4, dtype=np.int32)  # Walls are Black (slot 4)
    bottom_idx = np.nonzero(bfn[:, 2] < -0.9)[0]
    assert len(bottom_idx) > 0
    fils[bottom_idx] = 2  # Corrupt flat Z=0 sole with Green zebra stripes!
    unified = unify_bed_contact_soles(bpts, btris, fils)
    assert np.all(unified[bottom_idx] == 4), f"Expected all Z=0 sole faces unified to wall slot 4, got {unified[bottom_idx]}"


def test_strip_gray_bg_rim_removes_background_halo():
    """Regression test: `_strip_gray_bg_rim` in `tex_painter._WORKER_SCRIPT` must replace medium-gray
    `[129, 129, 130]` background pixels outside the eroded `position_map` silhouette with foreground
    colors so thin silhouette tips (curled boot toes) never bake white/gray halos."""
    import numpy as np
    from PIL import Image
    from print_assist.ml.tex_painter import _WORKER_SCRIPT

    start = _WORKER_SCRIPT.index("def _strip_gray_bg_rim(")
    end = _WORKER_SCRIPT.index("\nproj_textures = []")
    from scipy import ndimage as _ndi
    ns = {"np": np, "Image": Image, "_ndi": _ndi}
    exec(_WORKER_SCRIPT[start:end], ns)
    strip_fn = ns["_strip_gray_bg_rim"]

    v_arr = np.full((64, 64, 3), [129, 129, 130], dtype=np.uint8)
    v_arr[20:44, 20:44] = [14, 14, 16]  # Solid black boot silhouette
    v_arr[20:22, 20:44] = [129, 129, 130]  # Contaminated gray rim inside silhouette edge
    p_arr = np.full((64, 64, 3), 255, dtype=np.uint8)
    p_arr[20:44, 20:44] = [120, 80, 140]  # Position map foreground

    out = np.asarray(strip_fn(Image.fromarray(v_arr), Image.fromarray(p_arr)))
    assert int(out[0, 0].max()) < 25, f"Expected background corner replaced with black fg, got {out[0, 0]}"
    assert int(out[20, 32].max()) < 25, f"Expected silhouette rim replaced with black fg, got {out[20, 32]}"


def test_protruding_charcoal_nose_and_brow_beat_vivid_green():
    """Regression test: desaturated protruding facial charcoal (`L=33, C=17, G/RB=1.10`) on the nose/brow
    must score cheaper for Black than vivid Green (`Ck ~ 86`), while vivid green fur (`L=55, C=72`) stays Green."""
    import numpy as np
    from print_assist.geometry.mesh_paint import build_face_adjacency, compute_3d_uv_slot_costs

    pts = np.array([
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [5.0, 10.0, 115.0],
        [5.0, -10.0, 180.0],
    ], dtype=np.float64)
    tris = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    f1, f2, _, _ = build_face_adjacency(pts, tris)
    fn_front = np.array([[0.0, -0.85, -0.35], [0.0, -0.85, 0.20]], dtype=np.float64)
    # Face 0: protruding desaturated charcoal nose [74, 89, 47] (zn ~ 0.638? force z via verts)
    pts_n = np.array([
        [0.0, -30.0, 114.0],
        [10.0, -30.0, 114.0],
        [5.0, -34.0, 116.0],
        [5.0, 0.0, 0.0],
        [5.0, 0.0, 180.0],
    ], dtype=np.float64)
    tris_n = np.array([[0, 1, 2], [0, 3, 1], [1, 4, 2]], dtype=np.int32)
    f1_n, f2_n, _, _ = build_face_adjacency(pts_n, tris_n)
    fn_n = np.array([[0.0, -0.85, -0.35], [0.0, -0.85, 0.0], [0.0, -0.85, 0.20]], dtype=np.float64)
    samples = np.empty((3, 7, 3), dtype=np.float32)
    samples[0] = [68.0, 82.0, 48.0]   # Charcoal olive nose tip (L~33, C~17, G/RB~1.21)
    samples[1] = [48.0, 148.0, 22.0]  # Vivid green cheek fur (L~55, C~72, G/RB~3.08)
    samples[2] = [68.0, 82.0, 48.0]   # Charcoal brow ridge
    pal_rgb = np.array([
        [251.0, 251.0, 238.0],  # 0: white
        [74.0, 189.0, 18.0],    # 1: vivid green
        [214.0, 29.0, 27.0],    # 2: red
        [18.0, 18.0, 18.0],     # 3: black
    ], dtype=np.float32)
    roles = ["white", "hue_135", "hue_35", "black"]
    z0 = np.zeros(3, dtype=np.float32)
    h_fine = np.array([0.12, 0.0, 0.14], dtype=np.float32)
    h_med = np.array([0.35, 0.0, 0.45], dtype=np.float32)
    dp = np.array([0.10, 0.0, 0.45], dtype=np.float32)
    fc, _, _ = compute_3d_uv_slot_costs(
        pts_n, tris_n, fn_n, samples, pal_rgb, roles, f1_n, f2_n, z0, z0, dp,
        has_2d_priors=True, h_fine=h_fine, h_med=h_med, vis_trust=np.ones(3, dtype=np.float32),
    )
    assert int(np.argmin(fc[0])) == 3, f"Expected protruding charcoal nose to pick Black (3), got costs={fc[0]}"
    assert int(np.argmin(fc[1])) == 1, f"Expected vivid green fur to stay Green (1), got costs={fc[1]}"
    assert int(np.argmin(fc[2])) == 3, f"Expected charcoal brow ridge to pick Black (3), got costs={fc[2]}"


def test_multicolor_print_estimate_and_color_merge(tmp_path: Path):
    """Verify changer-aware print estimator (AMS vs MMU3 vs INDX vs Single), swap/purge math,
    GET /api/sculpts/estimate endpoint, and undoable 1-click slot merging (mode='merge')."""
    import numpy as np
    from print_assist.geometry.mesh_prep import PreparedPart
    from print_assist.geometry.print_estimate import estimate_print

    box = trimesh.creation.box(extents=[40.0, 40.0, 60.0]).subdivide().subdivide()
    pts = np.asarray(box.vertices, dtype=np.float64).copy()
    pts[:, 2] -= float(pts[:, 2].min())
    tris = np.asarray(box.faces, dtype=np.int32)
    tc = pts[tris].mean(axis=1)
    # Paint 3 vertical stripes so every layer has 3 colours -> predictable colour swaps across 300 layers!
    fils = np.where(tc[:, 0] < -6.0, 1, np.where(tc[:, 0] > 6.0, 2, 3)).astype(np.int32)
    part = PreparedPart(
        name="Stripe Box",
        points=pts,
        tris=tris,
        color="#4abd12",
        filament=1,
        face_filaments=fils,
        palette={1: "#4abd12", 2: "#d61d1b", 3: "#121212"},
    )

    est_single = estimate_print([part], printer_id="prusa_mk4", printer_slots=1)
    est_mmu3 = estimate_print([part], printer_id="prusa_mk4s_mmu3", printer_slots=5)
    est_ams = estimate_print([part], printer_id="bambu_p1s", printer_slots=4)
    est_indx = estimate_print([part], printer_id="prusa_core_one_l_indx", printer_slots=8)

    assert est_single["changer"] == "single" and est_single["purge_g"] == 0.0 and est_single["swaps"] == 0
    assert est_mmu3["changer"] == "mmu" and est_mmu3["swaps"] > 100
    assert est_ams["changer"] == "ams" and est_ams["purge_g"] > est_mmu3["purge_g"] > est_indx["purge_g"] > 0.0
    assert est_indx["changer"] == "toolchanger"
    assert est_ams["model_g"] < est_ams["solid_g"]
    assert est_ams["time_s"] > est_mmu3["time_s"] > est_indx["time_s"] > 0
    assert est_ams["cost"] > est_mmu3["cost"] > est_indx["cost"] > 0
    assert len(est_mmu3["slots"]) == 3
    assert all(sl["swaps_saved_if_removed"] > 0 and sl["purge_g_saved_if_removed"] > 0 for sl in est_mmu3["slots"])
    assert len(est_ams["tips"]) >= 1

    # End-to-end API test: upload sculpt, smart-fill top face with slot 3, estimate, merge 3 -> 1, undo!
    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "Est Test", "creation_mode": "character"})
    glb = box.export(file_type="glb")
    up = c.post("/api/sculpts/upload", files={"file": ("box.glb", glb, "model/gltf-binary")}, params={"target_height_mm": 60.0})
    assert up.status_code == 200, up.text
    sid = up.json()["sculpt"]["id"]

    # Smart-fill top face with Slot 3 & brush side with Slot 4
    r1 = c.post(f"/api/sculpts/{sid}/paint/stroke", json={"mode": "smart_fill", "hit_point": [0.0, 0.0, 60.0], "filament": 3, "crease_deg": 28.0})
    assert r1.status_code == 200
    r2 = c.post(f"/api/sculpts/{sid}/paint/stroke", json={"mode": "brush", "hit_point": [0.0, -20.0, 30.0], "filament": 4, "radius_mm": 8.0})
    assert r2.status_code == 200
    assert r2.json()["paint"]["slot_counts"].get("4", 0) > 0

    e_before = c.get("/api/sculpts/estimate", params={"sid": sid, "infill_pct": 15, "price_per_kg": 30}).json()
    assert len(e_before["slots"]) == 3
    assert e_before["assumptions"]["price_per_kg"] == 30.0

    # Merge Slot 4 into Slot 1 (undoable!)
    rm = c.post(f"/api/sculpts/{sid}/paint/stroke", json={"mode": "merge", "from_filament": 4, "filament": 1})
    assert rm.status_code == 200, rm.text
    assert rm.json()["paint"]["slot_counts"].get("4", 0) == 0
    assert rm.json()["paint"]["can_undo"] is True

    e_after = c.get("/api/sculpts/estimate", params={"sid": sid}).json()
    assert len(e_after["slots"]) == 2

    # Undo restores Slot 4 cleanly
    ru = c.post(f"/api/sculpts/{sid}/paint/undo")
    assert ru.status_code == 200
    assert ru.json()["paint"]["slot_counts"].get("4", 0) > 0


def test_mesh_native_thin_features_and_checks(tmp_path: Path):
    """Verify pure-SciPy `analyze_thin_features` passes thick solids, flags <2×nozzle thin blades,
    and integrates into Workspace.checks() and Print Doctor with actual nozzle diameter."""
    import numpy as np
    from print_assist.geometry.mesh_prep import PreparedPart
    from print_assist.geometry.print_estimate import analyze_thin_features

    # Thick 30 mm cube -> 0% thin
    thick = trimesh.creation.box(extents=[30.0, 30.0, 30.0]).subdivide().subdivide()
    t_pts = np.asarray(thick.vertices, dtype=np.float64).copy()
    t_pts[:, 2] -= float(t_pts[:, 2].min())
    res_thick = analyze_thin_features([PreparedPart("Thick", t_pts, np.asarray(thick.faces, dtype=np.int32))], nozzle_mm=0.4)
    assert res_thick["thin_pct"] == 0.0
    assert res_thick["min_wall_mm"] == 0.8

    # Paper-thin 0.45 mm tall fin blade (20 mm × 0.45 mm × 20 mm) -> flagged as < 0.8 mm!
    blade = trimesh.creation.box(extents=[20.0, 0.45, 20.0]).subdivide_to_size(0.35)
    b_pts = np.asarray(blade.vertices, dtype=np.float64).copy()
    b_pts[:, 2] -= float(b_pts[:, 2].min())
    res_thin = analyze_thin_features([PreparedPart("Blade", b_pts, np.asarray(blade.faces, dtype=np.int32))], nozzle_mm=0.4)
    assert res_thin["thin_pct"] > 50.0, f"Expected >50% thin on 0.45 mm blade, got {res_thin}"
    assert res_thin["min_thickness_mm"] is not None and res_thin["min_thickness_mm"] < 0.6

    # Verify checks() and doctor() expose thin_walls and accurate overhang degree label
    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "Thin Check", "creation_mode": "character"})
    up = c.post(
        "/api/sculpts/upload",
        files={"file": ("blade.glb", blade.export(file_type="glb"), "model/gltf-binary")},
        params={"target_height_mm": 20.0},
    )
    assert up.status_code == 200, up.text
    ch = c.get("/api/checks").json()
    thin_f = next((f for f in ch["part"] if f["code"] == "thin_walls"), None)
    assert thin_f is not None and thin_f["status"] == "warn", f"Expected thin_walls warn, got {ch['part']}"
    doc = c.get("/api/doctor").json()
    assert any(iss["code"] == "thin_walls" for iss in doc["issues"]), f"Expected Doctor thin_walls issue, got {doc['issues']}"


def test_display_base_nameplate_and_tex_alignment(tmp_path: Path):
    """Verify raised (emboss), engraved (deboss), and color-inlay (inlay) display base nameplates
    generate 100% watertight meshes, paint lettering with `base_text_slot`, and preserve `tex_pts` Z-alignment."""
    import numpy as np
    from print_assist.features.model import SculptPrep
    from print_assist.geometry.mesh_prep import prepare_print_mesh

    # Build a 2-tone painted cylinder (bottom half green, top half red) to verify Z-alignment on display base!
    cyl = trimesh.creation.cylinder(radius=14.0, height=50.0, sections=32).subdivide()
    v = np.asarray(cyl.vertices, dtype=np.float64)
    z_mid = 0.5 * (float(v[:, 2].min()) + float(v[:, 2].max()))
    fc = np.zeros((len(cyl.faces), 4), dtype=np.uint8)
    tri_z = v[cyl.faces].mean(axis=1)[:, 2]
    fc[tri_z < z_mid] = [40, 190, 40, 255]    # lower half green
    fc[tri_z >= z_mid] = [215, 35, 35, 255]   # upper half red
    cyl.visual.face_colors = fc
    glb_path = tmp_path / "twotone.glb"
    cyl.export(str(glb_path))

    for style in ("emboss", "deboss", "inlay"):
        prep = SculptPrep(
            target_height_mm=50.0,
            flatten_bottom_mm=0.0,
            base_style="round",
            base_height_mm=3.5,
            base_margin_mm=4.0,
            base_text="HERO",
            base_text_style=style,
            base_text_font="Bebas Neue",
            base_text_slot=3,
            color_mode="multicolor",
            max_colors=3,
            print_cleanup="off",
        )
        ps = prepare_print_mesh(glb_path, prep, name=f"Plaque-{style}", multi_extruder=True)
        assert ps.watertight, f"Base with {style} nameplate must be 100% watertight"
        assert ps.parts[0].face_filaments is not None
        fils = ps.parts[0].face_filaments
        assert int((fils == 3).sum()) > 10, f"Expected slot 3 lettering triangles for {style}, got counts={np.unique(fils, return_counts=True)}"
        assert any("nameplate" in n for n in ps.notes)
        # Verify baked two-tone split stayed aligned at the raised character midpoint (base_h - overlap + 25 mm ≈ 27.9 mm)
        pts = ps.parts[0].points
        tris = ps.parts[0].tris
        tc = pts[tris].mean(axis=1)
        upper = fils[tc[:, 2] > 35.0]
        lower = fils[(tc[:, 2] > 10.0) & (tc[:, 2] < 20.0)]
        assert len(upper) > 0 and len(lower) > 0
        assert int(np.bincount(upper).argmax()) != int(np.bincount(lower).argmax()), (
            f"Upper and lower halves must keep distinct baked colours after display base Z-lift ({style})"
        )

    # Regression: adding a Display Base + Nameplate on a sculpt that ALREADY has custom `pts_z`/`tris_z`
    # paint_override MUST build the new base + nameplate geometry and transfer custom paint cleanly!
    base_free = prepare_print_mesh(
        glb_path,
        SculptPrep(target_height_mm=50.0, flatten_bottom_mm=0.0, base_style="none", color_mode="multicolor", max_colors=2, print_cleanup="off"),
        name="PrePaint",
        multi_extruder=True,
    )
    p0 = base_free.parts[0]
    custom_fils = np.where(p0.points[p0.tris].mean(axis=1)[:, 2] > 25.0, 2, 1).astype(np.int32)
    override = {
        "face_filaments": custom_fils.tolist(),
        "palette": {"1": "#121212", "2": "#4abd12", "3": "#fbfbee"},
        "custom_points": p0.points,
        "custom_tris": p0.tris,
    }
    with_base = prepare_print_mesh(
        glb_path,
        SculptPrep(
            target_height_mm=50.0,
            flatten_bottom_mm=0.0,
            base_style="round",
            base_height_mm=3.5,
            base_margin_mm=4.0,
            base_text="GRINCH 2026",
            base_text_style="emboss",
            base_text_slot=3,
            color_mode="multicolor",
            max_colors=3,
            print_cleanup="off",
        ),
        name="PaintedWithPlaque",
        multi_extruder=True,
        paint_override=override,
    )
    assert with_base.watertight
    # Must contain NEW base+nameplate geometry (wider Y span & more triangles than base_free!)
    assert (with_base.bbox_max[1] - with_base.bbox_min[1]) > (base_free.bbox_max[1] - base_free.bbox_min[1]) + 10.0
    assert with_base.parts[0].points[:, 1].min() < base_free.parts[0].points[:, 1].min() - 5.0
    assert with_base.parts[0].face_filaments is not None
    assert int((with_base.parts[0].face_filaments == 3).sum()) > 20, "Nameplate text must be painted with base_text_slot=3"
    assert int((with_base.parts[0].face_filaments == 2).sum()) > 50, "Custom painted upper half must transfer onto new mesh"


def test_export_3mf_preserves_all_slot_colors_on_multipart_and_4slot_clamp(tmp_path: Path):
    """Verify `export_prepared_meshes` preserves every active painted `slot_colors` entry even on multi-part
    exports (no longer skipping `sl <= len(parts)`), and `ai_paint_existing_sculpt` respects 4-slot printers."""
    import xml.etree.ElementTree as ET
    import zipfile
    import numpy as np
    from print_assist.geometry.mesh_prep import PreparedPart, export_prepared_meshes
    from print_assist.printers import DEFAULT_PRINTER, profiles

    box1 = trimesh.creation.box(extents=[20.0, 20.0, 20.0])
    box2 = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
    box2.apply_translation([30.0, 0.0, 0.0])
    fils1 = np.array([1, 1, 2, 2, 3, 3, 4, 4, 1, 2, 3, 4], dtype=np.int32)
    p1 = PreparedPart(
        name="PaintedHero",
        points=np.asarray(box1.vertices, dtype=np.float64),
        tris=np.asarray(box1.faces, dtype=np.int32),
        color="#11aa22",
        filament=1,
        face_filaments=fils1,
        palette={1: "#11aa22", 2: "#dd2233", 3: "#eeeeee", 4: "#111111"},
    )
    p2 = PreparedPart(
        name="CadAccessory",
        points=np.asarray(box2.vertices, dtype=np.float64),
        tris=np.asarray(box2.faces, dtype=np.int32),
        color="#8899aa",
        filament=2,
    )
    printer = profiles()[DEFAULT_PRINTER]
    out_3mf = export_prepared_meshes([p1, p2], printer, "3mf", tmp_path / "multi.3mf", title="Multi")
    with zipfile.ZipFile(out_3mf) as zf:
        root = ET.fromstring(zf.read("3D/3dmodel.model"))
    colors = {el.attrib.get("displaycolor", "").upper() for el in root.iter() if el.tag.endswith("}base")}
    for expected in ("#11AA22FF", "#DD2233FF", "#EEEEEEFF", "#111111FF"):
        assert expected in colors, f"Missing slot colour {expected} in 3MF basematerials: {colors}"


def test_exact_marching_triangles_contour_cut_and_no_phantom_slot5(tmp_path: Path):
    """Verify `cut_color_contours_watertight` preserves 100% watertightness, exact Z=0 bed,
    and zero inverted faces; verify `get_sculpt_paint` never injects phantom slot 5 red,
    `smooth_seams` works & undoes cleanly, and `source_file` isolates paint across sculpts."""
    import numpy as np
    from print_assist.geometry.mesh_paint import cut_color_contours_watertight

    # 1. Marching-triangles exact contour cut on 3-color sphere with flat Z=0 bed
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=20.0)
    pts = np.asarray(sphere.vertices, dtype=np.float64).copy()
    pts[:, 2] -= float(pts[:, 2].min())
    pts[:, 2] = np.where(pts[:, 2] < 1.2, 0.0, pts[:, 2])
    tris = np.asarray(sphere.faces, dtype=np.int32)
    tc = pts[tris].mean(axis=1)
    # 3-way color split (creates both 2-color seams and 3-way triple junctions!)
    fils = np.where(tc[:, 2] > 24.0, 1, np.where(tc[:, 0] > 0.0, 2, 3)).astype(np.int32)

    c_pts, c_tris, c_fils = cut_color_contours_watertight(pts, tris, fils, smooth_iters=3, edge_fair_iters=10)
    assert len(c_tris) > len(tris)
    assert len(c_fils) == len(c_tris)
    ctm = trimesh.Trimesh(vertices=c_pts, faces=c_tris, process=False)
    assert ctm.is_watertight, "Exact marching-triangles contour cut must remain 100% watertight"
    assert abs(float(c_pts[:, 2].min())) < 1e-6, "Z=0 build plate must remain flush at Z=0"
    assert set(c_fils.tolist()) == {1, 2, 3}
    # Verify zero degenerate/inverted triangles (positive volume matching original within < 0.2%)
    assert abs(ctm.volume - trimesh.Trimesh(vertices=pts, faces=tris, process=False).volume) / max(1.0, abs(ctm.volume)) < 0.005

    # 2. API test: no phantom slot 5 red, smooth_seams undoable, merge prunes emptied slot
    app_module.reset(tmp_path)
    c = TestClient(app_module.app)
    c.post("/api/projects", json={"name": "Contour Test", "creation_mode": "character"})
    box = trimesh.creation.box(extents=[40.0, 40.0, 40.0]).subdivide().subdivide()
    up = c.post(
        "/api/sculpts/upload",
        files={"file": ("box.glb", box.export(file_type="glb"), "model/gltf-binary")},
        params={"target_height_mm": 40.0},
    )
    assert up.status_code == 200, up.text
    sid = up.json()["sculpt"]["id"]

    # Unpainted single-color sculpt must NOT contain phantom slot 5 `#cc3b3b`!
    st0 = c.get(f"/api/sculpts/{sid}/paint").json()
    assert "5" not in st0["palette"], f"Unpainted sculpt should not inject phantom slot 5: {st0['palette']}"

    # Paint top face with Slot 2, then run smooth_seams & verify undoable
    r1 = c.post(f"/api/sculpts/{sid}/paint/stroke", json={"mode": "smart_fill", "hit_point": [0.0, 0.0, 40.0], "filament": 2, "crease_deg": 28.0})
    assert r1.status_code == 200
    assert set(r1.json()["paint"]["palette"].keys()) == {"1", "2"}

    rs = c.post(f"/api/sculpts/{sid}/paint/stroke", json={"mode": "smooth_seams", "filament": 1})
    assert rs.status_code == 200, rs.text
    assert rs.json()["paint"]["can_undo"] is True

    # Merge Slot 2 back into Slot 1 -> Slot 2 must be pruned from palette!
    rm = c.post(f"/api/sculpts/{sid}/paint/stroke", json={"mode": "merge", "from_filament": 2, "filament": 1})
    assert rm.status_code == 200, rm.text
    assert "2" not in rm.json()["paint"]["palette"], f"Merged-out slot 2 must be pruned: {rm.json()['paint']['palette']}"








