"""3D-camera-conditioned 2D multi-view turnaround generator powered by MV-Adapter (SD2.1).

Generates strictly 3D-consistent Front (0°), Back (180°), Left Side (270°, facing RIGHT ->),
and Right Side (90°, facing LEFT <-) orthographic views in a single joint multi-view diffusion
pass conditioned on Plücker ray camera embeddings + decoupled cross-view self-attention.

Runs inside the isolated `ml_root()/venv` Python worker so Metal/CUDA memory is released 100%
back to the OS on exit (matching `sculptor.py` and `tex_painter.py`).
"""

from __future__ import annotations

import io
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
from .installer import (
    MV_ADAPTER_BASE_REPO,
    MV_ADAPTER_REPO,
    MV_ADAPTER_WEIGHT,
    installer,
    mv_adapter_cache_dir,
    mv_adapter_ready,
    mv_adapter_repo_dir,
    sculptor_python,
)

# Verified MV-Adapter azimuth_deg mapping against CAD third-angle viewer convention:
#   - azimuth_deg=[x - 90 for x in [0, 45, 90, 180, 270, 315]]
#   - index 2 (x=90°):  viewer stands on character's viewer-right -> character faces LEFT  <- ("right")
#   - index 3 (x=180°): viewer stands directly behind character  -> pure 180° back view    ("back")
#   - index 4 (x=270°): viewer stands on character's viewer-left -> character faces RIGHT -> ("left")
_WORKER_SCRIPT = r'''
import gc, importlib.machinery, json, os, sys, types
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageFilter

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
mv_repo = Path(cfg["mv_repo"])
sys.path.insert(0, str(mv_repo))

def emit(stage, pct, detail=""):
    print("PA_PROG:" + json.dumps({"stage": stage, "pct": pct, "detail": detail}), flush=True)

# Bypass mvadapter.utils.__init__ (which eagerly imports optional CUDA texture-baking libs
# like nvdiffrast, triton, matplotlib that are never used by 2D I2MV).
def _pkg_stub(name, path):
    m = types.ModuleType(name)
    m.__path__ = [str(path)]
    m.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    sys.modules[name] = m
    return m

_pkg_stub("mvadapter.utils", mv_repo / "mvadapter" / "utils")
_pkg_stub("mvadapter.utils.mesh_utils", mv_repo / "mvadapter" / "utils" / "mesh_utils")
_nv = types.ModuleType("nvdiffrast")
_nv_t = types.ModuleType("nvdiffrast.torch")
_nv.torch = _nv_t
sys.modules["nvdiffrast"] = _nv
sys.modules["nvdiffrast.torch"] = _nv_t

emit("Loading 3D multi-view engine", 8, "Initializing MV-Adapter camera geometry…")
from mvadapter.pipelines.pipeline_mvadapter_i2mv_sd import MVAdapterI2MVSDPipeline
from mvadapter.schedulers.scheduling_shift_snr import ShiftSNRScheduler
from mvadapter.utils.mesh_utils.camera import get_orthogonal_camera
from mvadapter.utils.geometry import get_plucker_embeds_from_cameras_ortho

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
dtype = torch.float16 if device != "cpu" else torch.float32

# Segment input hero cleanly using local bria-rmbg.onnx (fallback: simple corner flood-fill)
bria_path = Path(cfg["bria_onnx"]) if cfg.get("bria_onnx") else None
bria_sess = None
if bria_path and bria_path.is_file():
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = min(8, os.cpu_count() or 4)
    bria_sess = ort.InferenceSession(str(bria_path), sess_options=so, providers=["CPUExecutionProvider"])

def _fill_small_holes(alpha_u8: np.ndarray, max_hole_frac: float = 0.045) -> np.ndarray:
    """Restore small enclosed interior holes (white eyes, teeth, speculars) punched out by bria-rmbg."""
    from scipy.ndimage import binary_fill_holes, label
    fg = alpha_u8 > 96
    fg_area = int(fg.sum())
    if fg_area < 64:
        return alpha_u8
    holes = binary_fill_holes(fg) & ~fg
    if not np.any(holes):
        return alpha_u8
    lbl, n = label(holes)
    out = alpha_u8.copy()
    max_px = max(32, int(fg_area * max_hole_frac))
    for i in range(1, n + 1):
        comp = lbl == i
        if int(comp.sum()) <= max_px:
            out[comp] = 255
    return out

def _segment_rgba(im_rgb: Image.Image) -> Image.Image:
    if bria_sess is not None:
        rs = im_rgb.resize((1024, 1024), Image.Resampling.BILINEAR)
        x = np.transpose((np.asarray(rs, dtype=np.float32) / 255.0 - 0.5), (2, 0, 1))[None, ...]
        out_m = bria_sess.run(None, {bria_sess.get_inputs()[0].name: x})[0][0, 0]
        m = (out_m - out_m.min()) / max(1e-6, float(out_m.max() - out_m.min()))
        a_rs = Image.fromarray((np.clip(m, 0.0, 1.0) * 255.0).astype(np.uint8)).resize(
            im_rgb.size, Image.Resampling.LANCZOS
        )
        alpha = Image.fromarray(_fill_small_holes(np.asarray(a_rs, dtype=np.uint8)))
        rgba = im_rgb.convert("RGBA")
        rgba.putalpha(alpha)
        return rgba
    # Fallback border distance matte (for gray 0.5 or light studio backdrop)
    arr = np.asarray(im_rgb, dtype=np.float32)
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(arr - bg, axis=-1)
    a = np.clip((dist - 10.0) / 14.0, 0.0, 1.0)
    rgba = im_rgb.convert("RGBA")
    rgba.putalpha(Image.fromarray((a * 255.0).astype(np.uint8)))
    return rgba

emit("Preparing Front reference", 14, "Extracting clean silhouette for 3D camera projection…")
hero_rgb = Image.open(cfg["hero_path"]).convert("RGB")
# Sample hero's light studio backdrop color so generated Back/Left/Right views match seamlessly
hero_arr = np.asarray(hero_rgb, dtype=np.float32)
hero_border = np.concatenate([hero_arr[0, :], hero_arr[-1, :], hero_arr[:, 0], hero_arr[:, -1]], axis=0)
bg_med = np.median(hero_border, axis=0)
# Prefer clean neutral light studio backdrop (#eceef2) if border is dark/noisy
if float(bg_med.mean()) < 185.0 or float(bg_med.max() - bg_med.min()) > 24.0:
    studio_bg = np.array([236.0, 238.0, 242.0], dtype=np.float32)
else:
    studio_bg = bg_med.astype(np.float32)

ref_rgba = _segment_rgba(hero_rgb)
arr = np.array(ref_rgba)
mask = arr[..., 3] > 80
ys, xs = np.where(mask)
if len(ys) < 16 or len(xs) < 16:
    crop = arr
else:
    crop = arr[max(ys.min() - 1, 0):min(ys.max() + 1, arr.shape[0]),
               max(xs.min() - 1, 0):min(xs.max() + 1, arr.shape[1])]
ch, cw, _ = crop.shape
H = W = int(cfg.get("size", 512))
fill_frac = 0.88
if ch >= cw:
    nh = int(H * fill_frac)
    nw = max(16, int(cw * nh / max(1, ch)))
else:
    nw = int(W * fill_frac)
    nh = max(16, int(ch * nw / max(1, cw)))
crop_rs = np.array(Image.fromarray(crop).resize((nw, nh), Image.Resampling.LANCZOS))
canvas = np.zeros((H, W, 4), dtype=np.uint8)
canvas[(H - nh) // 2:(H - nh) // 2 + nh, (W - nw) // 2:(W - nw) // 2 + nw] = crop_rs
c_f = canvas.astype(np.float32) / 255.0
rgb_prep = ((c_f[..., :3] * c_f[..., 3:4] + (1.0 - c_f[..., 3:4]) * 0.5) * 255.0).clip(0, 255).astype(np.uint8)
ref_im = Image.fromarray(rgb_prep)

emit("Loading MV-Adapter weights", 22, "Loading 3D-camera multi-view diffusion weights…")
num_views = 6
local_only = bool(cfg.get("local_files_only", False))
pipe = MVAdapterI2MVSDPipeline.from_pretrained(
    cfg["base_repo"],
    torch_dtype=dtype,
    local_files_only=local_only,
)
pipe.scheduler = ShiftSNRScheduler.from_scheduler(
    pipe.scheduler, shift_mode="interpolated", shift_scale=8.0
)
pipe.init_custom_adapter(num_views=num_views)
pipe.load_custom_adapter(
    cfg["adapter_repo"],
    weight_name=cfg["adapter_weight"],
    local_files_only=local_only,
)
pipe.to(device=device, dtype=dtype)
pipe.cond_encoder.to(device=device, dtype=dtype)
pipe.enable_vae_slicing()
pipe.set_progress_bar_config(disable=True)

cameras = get_orthogonal_camera(
    elevation_deg=[0, 0, 0, 0, 0, 0],
    distance=[1.8] * num_views,
    left=-0.55,
    right=0.55,
    bottom=-0.55,
    top=0.55,
    azimuth_deg=[x - 90 for x in [0, 45, 90, 180, 270, 315]],
    device=device,
)
plucker = get_plucker_embeds_from_cameras_ortho(cameras.c2w, [1.1] * num_views, W)
ctrl = ((plucker + 1.0) / 2.0).clamp(0, 1).to(dtype=dtype)

steps = max(12, min(40, int(cfg.get("steps", 24))))
seed = int(cfg.get("seed", 42))
if seed < 0:
    seed = 42
gen = torch.Generator(device="cpu").manual_seed(seed)

def _on_step(_pipe, step_idx, _timestep, cb_kwargs):
    cur = min(step_idx + 1, steps)
    pct = 26 + int(62 * (cur / max(1, steps)))
    emit("Generating 3D-consistent views", pct, f"Multi-view diffusion step {cur}/{steps}")
    return cb_kwargs

emit("Generating 3D-consistent views", 26, f"Running joint 6-view diffusion ({steps} steps)…")
with torch.inference_mode():
    images = pipe(
        cfg["prompt"],
        height=H,
        width=W,
        num_inference_steps=steps,
        guidance_scale=float(cfg.get("guidance_scale", 3.0)),
        num_images_per_prompt=num_views,
        control_image=ctrl,
        control_conditioning_scale=1.0,
        reference_image=ref_im,
        reference_conditioning_scale=1.0,
        negative_prompt="watermark, ugly, deformed, noisy, blurry, low contrast, extra limbs, duplicate props",
        generator=gen,
        callback_on_step_end=_on_step,
    ).images

# Release diffusion pipeline before matting outputs onto clean light studio backdrop
del pipe, ctrl, plucker, cameras
gc.collect()
if device == "mps" and hasattr(torch, "mps"):
    torch.mps.empty_cache()
elif device == "cuda":
    torch.cuda.empty_cache()

emit("Finishing studio views", 90, "Matting Back, Left & Right views onto clean studio backdrop…")

def _matte_to_studio(im_raw: Image.Image) -> Image.Image:
    raw_rgb = im_raw.convert("RGB")
    rgba = _segment_rgba(raw_rgb)
    # Trim thin 1 px neutral-gray (128) fringe halo at silhouette boundary before compositing on studio_bg
    alpha = rgba.split()[3]
    alpha_arr = np.asarray(alpha, dtype=np.float32) / 255.0
    rgb_arr = np.asarray(raw_rgb, dtype=np.float32)
    # Remove any 0.5-gray bleed in semi-transparent edge pixels: C_out = (C_obs - (1-a)*128) / max(a, 0.25)
    a3 = alpha_arr[:, :, None]
    edge = (alpha_arr > 0.05) & (alpha_arr < 0.92)
    defringe = rgb_arr.copy()
    if np.any(edge):
        a_safe = np.maximum(a3, 0.25)
        unmixed = np.clip((rgb_arr - (1.0 - a3) * 128.0) / a_safe, 0.0, 255.0)
        defringe[edge] = unmixed[edge]
    # Harden alpha gently so neutral gray never ghosts around the outline
    a_clean = np.clip((alpha_arr - 0.12) / 0.76, 0.0, 1.0)[:, :, None]
    comp = (defringe * a_clean + studio_bg[None, None, :] * (1.0 - a_clean)).clip(0, 255).astype(np.uint8)
    return Image.fromarray(comp)

out_dir = Path(cfg["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)
# Exact verified CAD third-angle mapping:
#   idx 3 (az=180°) -> back
#   idx 4 (az=270°) -> left  (character facing RIGHT ->)
#   idx 2 (az=90°)  -> right (character facing LEFT  <-)
mapping = {
    "back": images[3],
    "left": images[4],
    "right": images[2],
}
for name, im_v in mapping.items():
    clean_v = _matte_to_studio(im_v)
    clean_v.save(out_dir / f"{name}.png", format="PNG")

emit("Done", 100, "All 4 3D-consistent cardinal views ready")
'''


class MVTurnaroundError(RuntimeError):
    pass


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


def generate_consistent_ortho_views(
    prompt: str,
    hero_png_bytes: bytes,
    *,
    steps: int = 24,
    seed: int = 42,
    on_progress: Callable[[str], None] | None = None,
    root: Path | None = None,
) -> dict[str, bytes]:
    """Generate strictly 3D-consistent Back, Left Side, and Right Side orthographic PNGs via MV-Adapter."""
    r = root or ml_root()
    if not mv_adapter_ready(r):
        try:
            installer.ensure_ready("mv_adapter", on_progress=on_progress, root=root)
        except Exception as exc:  # noqa: BLE001
            raise MVTurnaroundError(str(exc)) from exc

    py = sculptor_python(r)
    if not py.is_file():
        raise MVTurnaroundError("Local ML Python runtime is not installed.")
    repo_dir = mv_adapter_repo_dir(r)
    if not repo_dir.is_dir():
        raise MVTurnaroundError("MV-Adapter repository is not installed.")

    cache_dir = mv_adapter_cache_dir(r)
    bria_onnx = r / "models" / "rembg" / "models" / "bria-rmbg" / "bria-rmbg.onnx"
    subj = (prompt or "high quality 3D printable sculpted figurine").strip()
    if len(subj) > 140:
        subj = subj[:140].rsplit(" ", 1)[0]
    mv_prompt = f"high quality 3D printable sculpted {subj}, clean matte collectible sculpt"

    with gpu_job("painting", "Generating 3D-consistent views", "Starting MV-Adapter multi-view engine…"):
        with tempfile.TemporaryDirectory(prefix="pa_mv_turn_") as td:
            td_p = Path(td)
            hero_path = td_p / "hero.png"
            with Image.open(io.BytesIO(hero_png_bytes)) as im:
                im.convert("RGB").save(hero_path, format="PNG")
            out_dir = td_p / "views"
            cfg_path = td_p / "cfg.json"
            worker_path = td_p / "worker.py"
            worker_path.write_text(_WORKER_SCRIPT, encoding="utf-8")
            cfg_path.write_text(
                json.dumps(
                    {
                        "mv_repo": str(repo_dir),
                        "hero_path": str(hero_path),
                        "out_dir": str(out_dir),
                        "bria_onnx": str(bria_onnx) if bria_onnx.is_file() else "",
                        "base_repo": MV_ADAPTER_BASE_REPO,
                        "adapter_repo": MV_ADAPTER_REPO,
                        "adapter_weight": MV_ADAPTER_WEIGHT,
                        "prompt": mv_prompt,
                        "size": 512,
                        "steps": max(12, min(40, int(steps))),
                        "seed": int(seed) if int(seed) >= 0 else 42,
                        "guidance_scale": 3.0,
                        "local_files_only": mv_adapter_ready(r),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            env = os.environ.copy()
            env["HF_HOME"] = str(cache_dir)
            if mv_adapter_ready(r):
                env["HF_HUB_OFFLINE"] = "1"
            env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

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

            proc = subprocess.Popen([str(py), str(worker_path), str(cfg_path)], **popen_kw)
            tail: list[str] = []
            try:
                assert proc.stdout is not None
                for raw in proc.stdout:
                    line = raw.strip()
                    if not line:
                        continue
                    if line.startswith("PA_PROG:"):
                        try:
                            ev = json.loads(line[8:])
                            st = str(ev.get("stage", "Generating views"))
                            pct = int(ev.get("pct", 0))
                            det = str(ev.get("detail", ""))
                            ml_job_update(st, pct, det)
                            if on_progress:
                                on_progress(det or st)
                            continue
                        except ValueError:
                            pass
                    tail.append(line)
                    del tail[:-12]
                rc = proc.wait(timeout=480)
            except Exception:
                _kill_proc(proc)
                raise
            finally:
                _kill_proc(proc)

            if rc != 0:
                raise MVTurnaroundError(f"MV-Adapter turnaround failed (exit {rc}): {' | '.join(tail[-4:])}")

            out: dict[str, bytes] = {}
            for key in ("back", "left", "right"):
                p = out_dir / f"{key}.png"
                if not p.is_file():
                    raise MVTurnaroundError(f"MV-Adapter did not produce {key}.png")
                data = p.read_bytes()
                with Image.open(io.BytesIO(data)) as im_chk:
                    im_chk.load()
                out[key] = data
            return out
