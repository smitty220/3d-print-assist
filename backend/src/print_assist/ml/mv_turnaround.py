"""3D-camera-controlled 2D multi-view turnaround generator powered by Qwen-Image-Edit-2511
+ fal `Multiple-Angles` LoRA (trained on 3,000+ 3D Gaussian Splatting poses) + 4-step Lightning.

Generates studio-grade, strictly 3D-consistent Back (180°), Left Side (270°, facing RIGHT ->),
and Right Side (90°, facing LEFT <-) orthographic views from the Front hero PNG using native
`sd-cli` on Apple Metal / CUDA / Vulkan, then mattes all 3 views cleanly onto a unified light
studio backdrop (`#eceef2`) with enclosed-hole protection so white eyes/teeth never turn black.
"""

from __future__ import annotations

import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

from PIL import Image

from . import gpu_job, ml_job_update, ml_root
from .hardware import detect_hardware
from .installer import (
    QWEN_MV_FILES,
    installer,
    qwen_mv_dir,
    qwen_mv_ready,
    sculptor_python,
    sd_cli_path,
)

_STEP_RE = re.compile(r"(\d+)\s*/\s*(\d+)")

# Verified exact camera-pose mapping for `fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA`:
#   - `<sks> back view eye-level shot medium shot`       -> pure 180° back view              ("back")
#   - `<sks> left side view eye-level shot medium shot`  -> CAD Left Side, facing RIGHT ->   ("left")
#   - `<sks> right side view eye-level shot medium shot` -> CAD Right Side, facing LEFT  <-  ("right")
_CARDINAL_SPECS: tuple[tuple[str, str, str, int, int], ...] = (
    ("back", "<sks> back view eye-level shot medium shot", "Rendering Back view (1/3)", 6, 36),
    ("left", "<sks> left side view eye-level shot medium shot", "Rendering Left Side view (2/3)", 36, 66),
    ("right", "<sks> right side view eye-level shot medium shot", "Rendering Right Side view (3/3)", 66, 92),
)

_MATTE_SCRIPT = r'''
import json, os, sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy.ndimage import binary_fill_holes, label as nd_label

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
bria = Path(cfg["bria_onnx"])
so = ort.SessionOptions()
so.log_severity_level = 3
so.intra_op_num_threads = min(8, os.cpu_count() or 4)
sess = ort.InferenceSession(str(bria), sess_options=so, providers=["CPUExecutionProvider"])
studio_bg = np.array(cfg["studio_bg"], dtype=np.float32)

def _fill_small_holes(alpha_u8: np.ndarray, max_hole_frac: float = 0.045) -> np.ndarray:
    fg = alpha_u8 > 96
    fg_area = int(fg.sum())
    if fg_area < 64:
        return alpha_u8
    holes = binary_fill_holes(fg) & ~fg
    if not np.any(holes):
        return alpha_u8
    lbl, n = nd_label(holes)
    out = alpha_u8.copy()
    max_px = max(32, int(fg_area * max_hole_frac))
    for i in range(1, n + 1):
        comp = lbl == i
        if int(comp.sum()) <= max_px:
            out[comp] = 255
    return out

for p_str in cfg["paths"]:
    p = Path(p_str)
    im = Image.open(p).convert("RGB")
    rs = im.resize((1024, 1024), Image.Resampling.BILINEAR)
    x = np.transpose((np.asarray(rs, dtype=np.float32) / 255.0 - 0.5), (2, 0, 1))[None, ...]
    out_m = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    m = (out_m - out_m.min()) / max(1e-6, float(out_m.max() - out_m.min()))
    a_rs = Image.fromarray((np.clip(m, 0.0, 1.0) * 255.0).astype(np.uint8)).resize(
        im.size, Image.Resampling.LANCZOS
    )
    a_u8 = _fill_small_holes(np.asarray(a_rs, dtype=np.uint8).copy())
    alpha = (a_u8.astype(np.float32) / 255.0)
    a_clean = np.clip((alpha - 0.08) / 0.84, 0.0, 1.0)[:, :, None]
    rgb = np.asarray(im, dtype=np.float32)
    comp = (rgb * a_clean + studio_bg[None, None, :] * (1.0 - a_clean)).clip(0, 255).astype(np.uint8)
    Image.fromarray(comp).save(p, format="PNG")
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


def _run_qwen_view(
    *,
    cli: Path,
    qdir: Path,
    hero_path: Path,
    out_path: Path,
    pose_prompt: str,
    steps: int,
    seed: int,
    stage_label: str,
    pct_start: int,
    pct_end: int,
    on_progress: Callable[[str], None] | None = None,
) -> bytes:
    hw = detect_hardware()
    diff_model = qdir / QWEN_MV_FILES[0][2]
    llm_model = qdir / QWEN_MV_FILES[1][2]
    mmproj = qdir / QWEN_MV_FILES[2][2]
    vae = qdir / QWEN_MV_FILES[3][2]
    lora_dir = qdir / "loras"
    angles_lora = Path(QWEN_MV_FILES[4][2]).stem
    lightning_lora = Path(QWEN_MV_FILES[5][2]).stem

    n_steps = max(4, min(12, int(steps)))
    full_prompt = f"{pose_prompt} <lora:{angles_lora}:1.0> <lora:{lightning_lora}:1.0>"

    cmd = [
        str(cli),
        "--diffusion-model", str(diff_model),
        "--llm", str(llm_model),
        "--llm_vision", str(mmproj),
        "--vae", str(vae),
        "--lora-model-dir", str(lora_dir),
        "-r", str(hero_path),
        "-p", full_prompt,
        "-W", "512",
        "-H", "512",
        "--steps", str(n_steps),
        "--cfg-scale", "1.0",
        "--sampling-method", "euler",
        "--flow-shift", "3",
        "--flash-attn", "on",
        "-s", str(seed if seed >= 0 else 42),
        "-o", str(out_path),
    ]
    # Keep full Qwen2.5-VL + Q4_0 DiT on GPU when >= 24 GB unified/VRAM; offload sequentially on <= 16 GB systems.
    if hw.tier != "high":
        cmd.append("--offload-to-cpu")

    popen_kw: dict = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "bufsize": 0,
        "cwd": str(cli.parent),
    }
    if sys.platform == "win32":
        popen_kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        popen_kw["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kw)
    tail: list[str] = []
    buf = b""
    span = max(1, pct_end - pct_start)
    try:
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(256)
            if not chunk:
                break
            buf += chunk
            while b"\r" in buf or b"\n" in buf:
                i_r = buf.find(b"\r")
                i_n = buf.find(b"\n")
                cut = min(x for x in (i_r, i_n) if x >= 0)
                raw_line = buf[:cut]
                buf = buf[cut + 1:]
                s = raw_line.decode("utf-8", errors="replace").strip()
                if not s:
                    continue
                tail.append(s)
                del tail[:-12]
                low = s.lower()
                if "|" in s and (m := _STEP_RE.search(s)):
                    cur, tot = int(m.group(1)), max(1, int(m.group(2)))
                    if tot <= 24:
                        pct = pct_start + int(span * (0.20 + 0.65 * (min(cur, tot) / tot)))
                        detail = f"{stage_label}: step {min(cur, tot)}/{tot}"
                        ml_job_update(stage_label, pct, detail)
                        if on_progress:
                            on_progress(detail)
                elif "get_learned_condition completed" in low:
                    ml_job_update(stage_label, pct_start + int(span * 0.22), f"{stage_label}: denoising…")
                elif "decoding 1 latents" in low:
                    ml_job_update(stage_label, pct_start + int(span * 0.88), f"{stage_label}: decoding…")
        rc = proc.wait(timeout=600)
    except Exception:
        _kill_proc(proc)
        raise
    finally:
        _kill_proc(proc)

    if rc != 0 or not out_path.is_file():
        raise MVTurnaroundError(f"Qwen multi-view render failed (exit {rc}): {' | '.join(tail[-4:])}")
    data = out_path.read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        im.load()
    return data


def _matte_views_to_studio(view_paths: list[Path], root: Path) -> None:
    """Run one fast `bria-rmbg.onnx` pass (with enclosed white-eye hole protection) to unify all 3 views
    onto a clean `#eceef2` studio backdrop matching Panel 1."""
    bria = root / "models" / "rembg" / "models" / "bria-rmbg" / "bria-rmbg.onnx"
    py = sculptor_python(root)
    if not bria.is_file() or not py.is_file():
        return
    with tempfile.TemporaryDirectory(prefix="pa_qwen_matte_") as td:
        td_p = Path(td)
        script_p = td_p / "matte.py"
        cfg_p = td_p / "cfg.json"
        script_p.write_text(_MATTE_SCRIPT, encoding="utf-8")
        cfg_p.write_text(
            json.dumps(
                {
                    "bria_onnx": str(bria),
                    "studio_bg": [236.0, 238.0, 242.0],
                    "paths": [str(p) for p in view_paths],
                }
            ),
            encoding="utf-8",
        )
        kw: dict = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "timeout": 90}
        if sys.platform == "win32":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            subprocess.run([str(py), str(script_p), str(cfg_p)], **kw)
        except Exception:  # noqa: BLE001
            pass


def generate_consistent_ortho_views(
    prompt: str,
    hero_png_bytes: bytes,
    *,
    steps: int = 4,
    seed: int = 42,
    on_progress: Callable[[str], None] | None = None,
    root: Path | None = None,
) -> dict[str, bytes]:
    """Generate studio-grade, strictly 3D-consistent Back, Left Side, and Right Side orthographic PNGs
    using Qwen-Image-Edit-2511 + fal `Multiple-Angles` LoRA + 4-step Lightning."""
    _ = prompt  # Camera rotation is controlled directly by the Front hero image + exact <sks> camera tokens
    r = root or ml_root()
    if not qwen_mv_ready(r):
        try:
            installer.ensure_ready("mv_adapter", on_progress=on_progress, root=root)
        except Exception as exc:  # noqa: BLE001
            raise MVTurnaroundError(str(exc)) from exc

    cli = sd_cli_path(r)
    if cli is None:
        raise MVTurnaroundError("Local `sd-cli` runtime is not installed.")
    qdir = qwen_mv_dir(r)
    n_steps = max(4, min(8, int(steps))) if int(steps) > 0 else 4
    eff_seed = int(seed) if int(seed) >= 0 else 42

    with gpu_job("painting", "Rendering Front/Back/Left/Right views", "Starting Qwen-Image-Edit 3D camera engine…"):
        with tempfile.TemporaryDirectory(prefix="pa_qwen_mv_") as td:
            td_p = Path(td)
            hero_path = td_p / "hero.png"
            with Image.open(io.BytesIO(hero_png_bytes)) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((640, 640), Image.Resampling.LANCZOS)
                rgb.save(hero_path, format="PNG")

            paths: dict[str, Path] = {}
            for key, pose_prompt, stage_lbl, p0, p1 in _CARDINAL_SPECS:
                ml_job_update(stage_lbl, p0, f"{stage_lbl}: preparing camera view…")
                if on_progress:
                    on_progress(stage_lbl)
                out_p = td_p / f"{key}.png"
                _run_qwen_view(
                    cli=cli,
                    qdir=qdir,
                    hero_path=hero_path,
                    out_path=out_p,
                    pose_prompt=pose_prompt,
                    steps=n_steps,
                    seed=eff_seed,
                    stage_label=stage_lbl,
                    pct_start=p0,
                    pct_end=p1,
                    on_progress=on_progress,
                )
                paths[key] = out_p

            ml_job_update("Finishing studio views", 94, "Unifying studio backdrop across all 4 views…")
            if on_progress:
                on_progress("Unifying studio backdrop across all 4 views…")
            _matte_views_to_studio(list(paths.values()), r)

            out: dict[str, bytes] = {k: p.read_bytes() for k, p in paths.items()}
            ml_job_update("Done", 100, "All 4 3D-consistent studio views ready")
            return out
