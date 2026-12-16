"""Local 3D Clay Sculptor for Character Mode (Hunyuan3D-2mv / Hunyuan3D-2mini on Apple Silicon MPS, CUDA, or CPU).

Invokes an isolated worker script inside `ml_root()/venv` as a managed subprocess so PyTorch / GPU memory
is completely released as soon as the `.glb` mesh finishes generating.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

from PIL import Image

from . import gpu_job, ml_job_update, ml_root
from .hardware import detect_hardware
from .installer import installer, sculptor_python, sculptor_ready


class SculptorError(RuntimeError):
    pass


_WORKER_SCRIPT = r'''
import json, os, sys
from pathlib import Path
from PIL import Image

cfg = json.loads(sys.argv[1])
repo_dir = Path(cfg["repo_dir"])
sys.path.insert(0, str(repo_dir))

def emit(stage, pct=0, detail=""):
    print(json.dumps({"stage": stage, "pct": pct, "detail": detail}), flush=True)

import torch
if cfg["accelerator"] == "cuda" and torch.cuda.is_available():
    device = "cuda"
elif cfg["accelerator"] == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

emit("Starting 3D sculptor", 15, "Warming up GPU…")

from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

views_in = dict(cfg["views"])
allow_mv = bool(cfg.get("allow_multiview", False))
if not allow_mv and len(views_in) > 1:
    best_k = "front" if "front" in views_in else next(iter(views_in))
    views_in = {"front": views_in[best_k]}

from PIL import Image, ImageFilter
import numpy as np

# Prefer fast local bria-rmbg.onnx (~1s/view, preserves white fur/bellies on light backdrops!), falling back to rembg
bria_path = Path(cfg.get("bria_onnx_path") or "")
bria_sess = None
if bria_path.is_file():
    try:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = 8
        bria_sess = ort.InferenceSession(str(bria_path), sess_options=so, providers=["CPUExecutionProvider"])
    except Exception:
        bria_sess = None

rembg = None
if bria_sess is None:
    from hy3dgen.rembg import BackgroundRemover
    rembg = BackgroundRemover()

n_v = len(views_in)
emit("Preparing 2D views", 22, f"Removing backdrop from {n_v} view{'s' if n_v != 1 else ''} ({', '.join(views_in.keys())})…")

prepared = {}
for idx_v, (k, vpath) in enumerate(views_in.items(), start=1):
    im_rgb = Image.open(vpath).convert("RGB")
    if bria_sess is not None:
        rs = im_rgb.resize((1024, 1024), Image.Resampling.BILINEAR)
        x = np.transpose((np.asarray(rs, dtype=np.float32) / 255.0 - 0.5), (2, 0, 1))[None, ...]
        out_m = bria_sess.run(None, {bria_sess.get_inputs()[0].name: x})[0][0, 0]
        m = (out_m - out_m.min()) / max(1e-6, float(out_m.max() - out_m.min()))
        a_rs = Image.fromarray((np.clip(m, 0.0, 1.0) * 255.0).astype(np.uint8)).resize(im_rgb.size, Image.Resampling.LANCZOS)
        # Heal small enclosed interior alpha holes (white eyes/teeth on light studio backdrops)
        try:
            from scipy.ndimage import binary_fill_holes, label as _nd_label
            a_u8 = np.asarray(a_rs, dtype=np.uint8).copy()
            fg_m = a_u8 > 96
            holes_m = binary_fill_holes(fg_m) & ~fg_m
            if np.any(holes_m):
                lbl_m, n_m = _nd_label(holes_m)
                max_h = max(32, int(fg_m.sum() * 0.045))
                for hi in range(1, n_m + 1):
                    c_m = lbl_m == hi
                    if int(c_m.sum()) <= max_h:
                        a_u8[c_m] = 255
            alpha = Image.fromarray(a_u8)
        except Exception:
            alpha = a_rs
        im = im_rgb.convert("RGBA")
        im.putalpha(alpha)
    else:
        im = rembg(im_rgb.convert("RGBA"))
    # Strip isolated 1-2 px fuzzy hair/fur fringe halos from alpha so Marching Cubes never turns wisps into needles
    try:
        alpha = im.split()[3]
        solid = alpha.point(lambda a: 255 if a >= 150 else 0)
        opened = solid.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
        # Preserve interior details while cleaning wispy outer fringe pixels
        cleaned_a = Image.composite(alpha, opened, opened)
        im.putalpha(cleaned_a)
    except Exception:
        pass
    prepared[k] = im
del bria_sess, rembg
import gc
gc.collect()
if device == "mps" and hasattr(torch, "mps"):
    torch.mps.empty_cache()

emit(
    "Sculpting 3D model",
    42,
    f"Building 3D geometry from {len(prepared)} 2D view{'s' if len(prepared) != 1 else ''} ({'/'.join(prepared.keys())})…",
)
dtype = torch.float32 if device == "cpu" else torch.float16
pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    cfg["repo"],
    subfolder=cfg["subfolder"],
    variant="fp16",
    use_safetensors=True,
    device=device,
    dtype=dtype,
)

# Keep VAE off Metal/VRAM during multi-view DiT diffusion so Metal has max free headroom, then unload
# DiT + DINOv2 BEFORE hierarchical VAE volume decoding (+ per-chunk MPS sync to prevent async Metal pileup!)
is_mv = "mv" in cfg["subfolder"]
inp = prepared if is_mv else (prepared.get("front") or next(iter(prepared.values())))
steps = int(cfg.get("steps", 18))
oct_res = int(cfg.get("octree_resolution", 200))
chunks = int(cfg.get("num_chunks", 12000))
staged_offload = device == "mps" and is_mv and isinstance(inp, dict) and len(inp) > 1
if staged_offload:
    pipe.vae.to("cpu")
    torch.mps.empty_cache()

def _fast_hierarchical_decode(latents_dec, geo_decoder, bounds=1.01, octree_resolution=256, num_chunks=12000, mc_level=0.0):
    """PyTorch 2.9+/2.15-safe coarse-to-fine octree SDF decoder (64 -> 128 -> octree_resolution) with per-chunk
    MPS synchronization so 256^3 decoding finishes in ~25-30s with zero Metal command-buffer pileup or swap."""
    import torch.nn.functional as F

    dev, dt = latents_dec.device, latents_dec.dtype
    bmin = np.array([-bounds, -bounds, -bounds], dtype=np.float32) if isinstance(bounds, (int, float)) else np.array(bounds[:3], dtype=np.float32)
    bmax = np.array([bounds, bounds, bounds], dtype=np.float32) if isinstance(bounds, (int, float)) else np.array(bounds[3:6], dtype=np.float32)
    bsize = bmax - bmin

    def _eval_pts(pts_t):
        outs = []
        for s in range(0, pts_t.shape[0], num_chunks):
            q = pts_t[s:s + num_chunks].unsqueeze(0).to(device=dev, dtype=dt)
            lg = geo_decoder(queries=q, latents=latents_dec)
            if dev.type == "mps":
                torch.mps.synchronize()
            outs.append(lg[0, :, 0].float().cpu())
        return torch.cat(outs, dim=0)

    r0 = min(64, int(octree_resolution))
    xs = np.linspace(bmin[0], bmax[0], r0 + 1, dtype=np.float32)
    ys = np.linspace(bmin[1], bmax[1], r0 + 1, dtype=np.float32)
    zs = np.linspace(bmin[2], bmax[2], r0 + 1, dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts0 = torch.from_numpy(np.stack([gx, gy, gz], axis=-1).reshape(-1, 3))
    grid = _eval_pts(pts0).view(r0 + 1, r0 + 1, r0 + 1)

    res_list = []
    if int(octree_resolution) > r0:
        if int(octree_resolution) >= 192:
            res_list.append(128)
        res_list.append(int(octree_resolution))
    for r_next in res_list:
        g = grid
        s = g >= mc_level
        near = (g - mc_level).abs() < 0.85
        near[:-1, :, :] |= (s[:-1, :, :] != s[1:, :, :])
        near[1:, :, :] |= (s[:-1, :, :] != s[1:, :, :])
        near[:, :-1, :] |= (s[:, :-1, :] != s[:, 1:, :])
        near[:, 1:, :] |= (s[:, :-1, :] != s[:, 1:, :])
        near[:, :, :-1] |= (s[:, :, :-1] != s[:, :, 1:])
        near[:, :, 1:] |= (s[:, :, :-1] != s[:, :, 1:])
        near_f = F.max_pool3d(near.float()[None, None], 3, stride=1, padding=1)
        near_up = F.interpolate(near_f, size=(r_next + 1, r_next + 1, r_next + 1), mode="nearest")
        near_up = F.max_pool3d(near_up, 5, stride=1, padding=2)[0, 0] > 0.5
        fine = F.interpolate(g[None, None], size=(r_next + 1, r_next + 1, r_next + 1), mode="trilinear", align_corners=True)[0, 0]
        idx = torch.where(near_up)
        if idx[0].numel() > 0:
            coords = torch.stack(idx, dim=1).float() * torch.tensor(bsize / r_next) + torch.tensor(bmin)
            fine[idx] = _eval_pts(coords)
        grid = fine
    return grid.unsqueeze(0)

def _decode_latents_to_mesh(latents):
    from hy3dgen.shapegen.pipelines import export_to_trimesh
    with torch.inference_mode():
        lat_dec = pipe.vae(1.0 / pipe.vae.scale_factor * latents)
        grid_logits = _fast_hierarchical_decode(
            lat_dec,
            pipe.vae.geo_decoder,
            bounds=1.01,
            octree_resolution=oct_res,
            num_chunks=chunks,
            mc_level=0.0,
        )
        outs = pipe.vae.surface_extractor(grid_logits, mc_level=0.0, bounds=1.01, octree_resolution=oct_res)
        return export_to_trimesh(outs)[0]

def _run_sculpt(image_arg):
    if staged_offload:
        with torch.inference_mode():
            latents = pipe(
                image=image_arg,
                num_inference_steps=steps,
                output_type="latent",
            )
        torch.mps.synchronize()
        emit("Decoding 3D surface", 76, "Freeing diffusion model & reconstructing 3D mesh…")
        pipe.model.to("cpu")
        pipe.conditioner.to("cpu")
        del pipe.model, pipe.conditioner
        gc.collect()
        torch.mps.empty_cache()
        pipe.vae.to(device=device, dtype=dtype)
        return _decode_latents_to_mesh(latents)
    with torch.inference_mode():
        latents = pipe(
            image=image_arg,
            num_inference_steps=steps,
            output_type="latent",
        )
    if device == "mps":
        torch.mps.synchronize()
    emit("Decoding 3D surface", 76, "Reconstructing 3D mesh surface…")
    return _decode_latents_to_mesh(latents)

try:
    mesh = _run_sculpt(inp)
except RuntimeError:
    # Graceful single-view fallback if multi-view runs out of GPU/MPS memory on tighter hardware
    if is_mv and isinstance(inp, dict) and len(inp) > 1 and hasattr(pipe, "model"):
        emit("Sculpting 3D model", 50, "Tight GPU memory — retrying from Front 2D view…")
        gc.collect()
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()
        front_only = {"front": prepared.get("front") or next(iter(prepared.values()))}
        mesh = _run_sculpt(front_only)
    else:
        raise

out_path = Path(cfg["out_path"])
out_path.parent.mkdir(parents=True, exist_ok=True)
emit("Finishing for 3D printing", 88, "Aligning upright & smoothing mesh…")
import numpy as np
import trimesh
# Convert standard glTF Y-up output from Hunyuan3D into Z-up 3D-printing orientation (+90° about X)
mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0]))
# Drop disconnected micro-fragments (floating fur/ribbon confetti crumbs from neural SDF marching cubes)
try:
    comps = mesh.split(only_watertight=False)
    if len(comps) > 1:
        max_f = max(len(c.faces) for c in comps)
        kept = [c for c in comps if len(c.faces) >= max(80, int(max_f * 0.015))]
        if not kept:
            kept = [max(comps, key=lambda c: len(c.faces))]
        mesh = trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]
except Exception:
    pass
# Volume-preserving Taubin fairing + quadric decimation keeps crisp detail while erasing marching-cubes roughness
try:
    import pymeshlab
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(mesh.vertices, mesh.faces))
    try:
        ms.apply_filter("meshing_remove_duplicate_vertices")
        ms.apply_filter("meshing_remove_duplicate_faces")
        ms.apply_filter("meshing_remove_unreferenced_vertices")
        ms.apply_filter("apply_coord_taubin_smoothing", lambda_=0.32, mu=-0.34, stepsmoothnum=2)
    except Exception:
        pass
    max_faces = int(cfg.get("max_faces", 65000))
    if ms.current_mesh().face_number() > max_faces:
        ms.apply_filter("meshing_decimation_quadric_edge_collapse", targetfacenum=max_faces, preserveboundary=True)
    cm = ms.current_mesh()
    if cm.face_number() > 100:
        mesh = trimesh.Trimesh(vertices=cm.vertex_matrix(), faces=cm.face_matrix(), process=False)
except Exception:
    pass
emit("Finishing for 3D printing", 94, "Saving 3D mesh…")
mesh.export(str(out_path))
emit("Done", 100, str(out_path))
'''


def _kill_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=2)
            return
        except Exception:  # noqa: BLE001
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                return
            except Exception:  # noqa: BLE001
                pass
    try:
        proc.terminate()
        proc.wait(timeout=2)
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


def _split_turnaround(image_path: Path, out_dir: Path, views: list[str]) -> dict[str, str]:
    """Extract clean orthographic view(s) for Hunyuan3D-2mv:
    - 3-panel horizontal strip -> `{"front", "left", "back"}`
    - 2x2 4-view painted turnaround sheet (`3/4 hero`, `front`, `side`, `back`) -> extracts all 3 orthographic
      views (`front`, `left`, `back`) so `Hunyuan3D-2mv` actually uses multi-view conditioning!
    - Single hero image -> `{"front": ...}`
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if len(views) == 3 and w >= int(h * 1.6):
            third = w // 3
            crops = {
                "front": im.crop((0, 0, third, h)),
                "left": im.crop((third, 0, third * 2, h)),
                "back": im.crop((third * 2, 0, w, h)),
            }
            out: dict[str, str] = {}
            for k, c in crops.items():
                p = out_dir / f"{k}.png"
                c.save(p, format="PNG")
                out[k] = str(p)
            return out
        views_low = " ".join(v.lower() for v in views)
        is_painted_quad = (
            len(views) >= 4
            and "back" in views_low
            and "bottom" not in views_low
            and w >= 512
            and h >= 384
            and 0.9 <= (w / max(1, h)) <= 1.65
        )
        if is_painted_quad:
            # 2x2 quad painted turnaround: TL=3/4 hero, TR=front, BL=side (left), BR=back.
            # Crop 34 px off the top of each quadrant to remove panel badge labels cleanly.
            hw, hh = w // 2, h // 2
            pad_top = min(36, hh // 10)
            pad_edge = 4
            crops = {
                "front": im.crop((hw + pad_edge, pad_top, w - pad_edge, hh - pad_edge)),
                "left": im.crop((pad_edge, hh + pad_top, hw - pad_edge, h - pad_edge)),
                "back": im.crop((hw + pad_edge, hh + pad_top, w - pad_edge, h - pad_edge)),
            }
            out = {}
            for k, c in crops.items():
                p = out_dir / f"{k}.png"
                c.save(p, format="PNG")
                out[k] = str(p)
            return out
        p = out_dir / "front.png"
        im.save(p, format="PNG")
        return {"front": str(p)}


def _prepare_sculpt_views(
    image_path: Path,
    out_dir: Path,
    views: list[str],
    extra_views: dict[str, Path] | None = None,
) -> dict[str, str]:
    """Assemble clean per-view PNGs for `Hunyuan3D-2mv` (`MVImageProcessorV2` view order:
    `front=0`, `left=1` [character facing LEFT <-, anatomical left / viewer-right of front],
    `back=2` [180° behind], `right=3` [character facing RIGHT ->, anatomical right / viewer-left of front]).

    When sibling 2D cardinal views (`K#_back.png`, `K#_left.png`, `K#_right.png`) exist beside `K#_clean.png`,
    maps our CAD third-angle viewer convention (`K#_left` faces RIGHT ->, `K#_right` faces LEFT <-) cleanly onto
    Hunyuan3D-2mv's exact training convention so all 4 2D renders guide the 3D sculpt with accurate chirality!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if extra_views:
        valid_extra = {k: Path(p) for k, p in extra_views.items() if p and Path(p).is_file()}
        if valid_extra:
            out: dict[str, str] = {}
            with Image.open(image_path) as im:
                p_front = out_dir / "front.png"
                im.convert("RGB").save(p_front, format="PNG")
                out["front"] = str(p_front)
            # Verified mapping against Tencent's Hunyuan3D-2mv `assets/example_mv_images/`:
            #   our "right" (viewer-right side, character facing LEFT <-)  -> Hunyuan "left"  (idx 1)
            #   our "back"  (180° behind)                                  -> Hunyuan "back"  (idx 2)
            #   our "left"  (viewer-left side, character facing RIGHT ->)  -> Hunyuan "right" (idx 3)
            for src_key, hy_key in (("right", "left"), ("back", "back"), ("left", "right")):
                sp = valid_extra.get(src_key)
                if sp is not None and sp.is_file():
                    with Image.open(sp) as vim:
                        dst = out_dir / f"{hy_key}.png"
                        vim.convert("RGB").save(dst, format="PNG")
                        out[hy_key] = str(dst)
            return out
    return _split_turnaround(image_path, out_dir, views)


def sculpt_mesh_from_image(
    image_path: Path,
    views: list[str] | None = None,
    steps: int = 0,
    on_progress: Callable[[str], None] | None = None,
    root: Path | None = None,
    extra_views: dict[str, Path] | None = None,
) -> bytes:
    """Run local Hunyuan3D-2mv / 2mini on the approved 2D Character Design renders (`front` + optional `back`,
    `left`, `right` 2D orthographic renders) and return raw `.glb` bytes."""
    r = root or ml_root()
    if not sculptor_ready(r):
        try:
            installer.ensure_ready("sculptor", on_progress=on_progress, root=root)
        except Exception as exc:  # noqa: BLE001
            raise SculptorError(str(exc)) from exc
    if not image_path.is_file():
        raise SculptorError(f"concept design image not found: {image_path}")
    py = sculptor_python(r)
    hw = detect_hardware()
    repo_dir = r / "Hunyuan3D-2"

    # Enable full multi-view 2D -> 3D conditioning on Hunyuan3D-2mv for CUDA and 24GB+ Apple Silicon MPS!
    allow_multiview = ("mv" in hw.sculptor_subfolder) and (
        hw.accelerator == "cuda" or (hw.accelerator == "mps" and float(hw.ram_gb) >= 24.0)
    )
    bria_onnx = r / "models" / "rembg" / "models" / "bria-rmbg" / "bria-rmbg.onnx"

    with gpu_job("sculpting", "Sculpting 3D model", "Warming up GPU…"):
        with tempfile.TemporaryDirectory(prefix="pa_sculpt_") as td:
            td_path = Path(td)
            view_files = _prepare_sculpt_views(image_path, td_path, views or [], extra_views=extra_views)
            is_multi = allow_multiview and len(view_files) > 1
            # Hardware-adaptive quality defaults: high-tier Apple Silicon (24GB+) & CUDA run crisp 256³
            # hierarchical SDF decoding (~10s zero-swap!) with 18-step 4-view MPS / 28-step CUDA conditioning.
            if int(steps) > 0:
                eff_steps = int(steps)
            elif hw.tier == "high":
                eff_steps = 18 if (is_multi and hw.accelerator == "mps") else 28
            elif hw.tier == "balanced":
                eff_steps = 22
            else:
                eff_steps = 16
            eff_octree = 256 if hw.tier == "high" else (224 if hw.tier == "balanced" else 176)
            eff_faces = 70000 if hw.tier == "high" else (50000 if hw.tier == "balanced" else 40000)

            out_glb = td_path / "sculpt.glb"
            worker = td_path / "worker.py"
            worker.write_text(_WORKER_SCRIPT, encoding="utf-8")

            cfg = {
                "repo_dir": str(repo_dir),
                "repo": hw.sculptor_repo,
                "subfolder": hw.sculptor_subfolder,
                "accelerator": hw.accelerator,
                "allow_multiview": allow_multiview,
                "bria_onnx_path": str(bria_onnx) if bria_onnx.is_file() else "",
                "views": view_files,
                "out_path": str(out_glb),
                "steps": max(10, min(eff_steps, 50)),
                "octree_resolution": eff_octree,
                "num_chunks": 12000 if hw.accelerator == "mps" else 20000,
                "max_faces": eff_faces,
            }
            env = os.environ.copy()
            env["HY3DGEN_MODELS"] = str(r / "models" / "sculptor")
            env.setdefault("U2NET_HOME", str(r / "models" / "rembg"))
            cached_w = r / "models" / "sculptor" / hw.sculptor_repo / hw.sculptor_subfolder / "model.fp16.safetensors"
            if cached_w.is_file():
                # Avoid stalling on Hugging Face hub TLS/version checks when weights are already local!
                env.setdefault("HF_HUB_OFFLINE", "1")
            popen_kw: dict = {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "env": env,
            }
            if sys.platform == "win32":
                popen_kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            else:
                popen_kw["start_new_session"] = True

            proc = subprocess.Popen([str(py), str(worker), json.dumps(cfg)], **popen_kw)
            tail: list[str] = []
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    s = line.strip()
                    if not s:
                        continue
                    if s.startswith("{"):
                        try:
                            ev = json.loads(s)
                            if ev.get("stage"):
                                ml_job_update(str(ev["stage"]), int(ev.get("pct") or 0), str(ev.get("detail") or ""))
                                if on_progress:
                                    on_progress(f"{ev['stage']}: {ev.get('detail', '')}".strip(": "))
                            continue
                        except json.JSONDecodeError:
                            pass
                    tail.append(s)
                    del tail[:-10]
                rc = proc.wait(timeout=1200)
            except Exception:
                _kill_proc(proc)
                raise
            finally:
                _kill_proc(proc)

            if rc != 0 or not out_glb.is_file():
                raise SculptorError(f"Local 3D sculptor failed (exit {rc}): {' | '.join(tail[-3:])}")
            ml_job_update("Done", 100, "3D sculpt ready")
            return out_glb.read_bytes()
