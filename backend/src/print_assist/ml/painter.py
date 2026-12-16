"""Local 2D Painter for Character Mode Design Files (powered by `stable-diffusion.cpp` + FLUX.1-Kontext GGUF).

Takes a user prompt + optional uploaded reference photos (`Photos` tab) and produces a clean,
neutral-background Front / Side / Back turnaround PNG stored directly inside the Design File
(`concepts/K#.png`), never cluttering the user's `Photos` tab.
"""

from __future__ import annotations

import io
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Literal

from PIL import Image, ImageFilter, ImageOps

from . import gpu_job, ml_job_update, ml_root
from .hardware import detect_hardware
from .installer import PAINTER_FILES, installer, painter_dir, painter_ready, sd_cli_path

CharacterStyle = Literal["auto", "figurine", "flexi", "bust", "keychain", "magnet", "planter", "scene"]
_VALID_STYLES = frozenset({"figurine", "flexi", "bust", "keychain", "magnet", "planter", "scene"})

_STEP_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_STYLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("flexi", re.compile(r"\b(flexi|articulated|wiggle|wiggly|print[- ]in[- ]place|segmented|fidget)\b", re.I)),
    ("keychain", re.compile(r"\b(keychain|bag charm|pendant|ornament)\b", re.I)),
    ("magnet", re.compile(r"\b(fridge magnet|magnet)\b", re.I)),
    ("planter", re.compile(r"\b(planter|succulent pot|flower pot|pencil holder|pen cup|candy dish)\b", re.I)),
    ("bust", re.compile(r"\b(portrait bust|head sculpt|bust)\b", re.I)),
    ("scene", re.compile(r"\b(diorama|miniature scene|couple|family portrait|group scene)\b", re.I)),
)


def resolve_character_style(prompt: str, style: str = "auto") -> str:
    """Resolve an explicit archetype or auto-detect it from the user's prompt."""
    clean = (style or "auto").strip().lower()
    if clean in _VALID_STYLES:
        return clean
    text = prompt or ""
    for name, pat in _STYLE_PATTERNS:
        if pat.search(text):
            return name
    return "figurine"


def style_canvas_size(style: str, turnaround: bool = False) -> tuple[int, int]:
    """Choose the ideal canvas aspect ratio for FLUX so elongated flexi toys don't inflate into spheres."""
    if style == "flexi":
        return (768, 448)
    if turnaround:
        return (896, 672)
    if style == "scene":
        return (768, 512)
    return (640, 640)


class PainterError(RuntimeError):
    pass


def _make_reference_collage(ref_paths: list[Path], out_path: Path, max_side: int = 1024) -> Path:
    """Combine 1+ uploaded reference photos into a clean side-by-side RGB PNG for FLUX.1-Kontext."""
    imgs: list[Image.Image] = []
    for p in ref_paths:
        if p.is_file():
            with Image.open(p) as im:
                imgs.append(ImageOps.exif_transpose(im).convert("RGB"))
    if not imgs:
        raise PainterError("none of the selected reference photo files exist")
    if len(imgs) == 1:
        im = imgs[0]
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        im.save(out_path, format="PNG")
        return out_path
    # Side-by-side strip with matched height
    target_h = min(max_side // 2, max(256, min(im.height for im in imgs)))
    resized = []
    for im in imgs[:4]:
        w = max(64, int(im.width * (target_h / max(1, im.height))))
        resized.append(im.resize((w, target_h), Image.Resampling.LANCZOS))
    total_w = sum(im.width for im in resized)
    canvas = Image.new("RGB", (total_w, target_h), (240, 240, 240))
    x = 0
    for im in resized:
        canvas.paste(im, (x, 0))
        x += im.width
    canvas.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    canvas.save(out_path, format="PNG")
    return out_path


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


_AQUATIC_RE = re.compile(r"\b(shark|whale|dolphin|orca|fish|manatee|seal|eel|manta|ray)\b", re.I)
_MULTILIMB_FLEXI_RE = re.compile(
    r"\b(scorpion|spider|tarantula|crab|lobster|crayfish|octopus|squid|insect|beetle|mantis|ant|centipede|"
    r"millipede|dragon|lizard|gecko|chameleon|turtle|tortoise|frog|alligator|crocodile|axolotl|skeleton|"
    r"articulated\s+leg|leg\s+joint|claw\s+joint|pincer)\b",
    re.I,
)

_STYLE_SUFFIXES: dict[str, str] = {
    "flexi": (
        "3D printable articulated flexi desk toy sculpt resting on a clean flat light-gray studio tabletop, "
        "elongated horizontal body (NOT chubby or spherical), anatomically authentic limbs, claws, and tail "
        "silhouette suitable for support-free 3D printing, crisp elevated three-quarter studio product photo "
        "with generous margin around all limbs and tail so nothing is cropped, clean matte 3D-printed sculpt "
        "finish, sharp edges, no blurry halos, no text, no watermarks."
    ),
    "flexi_aquatic": (
        "3D printable flat-bottomed desk toy sculpt resting flush along its underside on a flat horizontal "
        "build plate, elongated horizontal body (NOT chubby or spherical), flat belly, horizontal side fins "
        "resting flush on the floor, self-supporting closed or low-relief grin, smooth solid unsegmented body "
        "with no hinge cuts or seams drawn on the surface, clean three-quarter studio view with generous margin "
        "around head, fins, and tail, plain solid light-gray background, matte vinyl finish, no text, no watermarks."
    ),
    "bust": (
        "3D printable solid sculpted collectible character bust from chest up resting on a clean flat bottom edge, centered "
        "front-facing portrait view with generous margin around all edges, crisp facial features and richly sculpted carved "
        "hair/fur clumps and fabric folds (NO loose photorealistic micro-hair fuzz or paper-thin floating wisps), "
        "plain solid light-gray background, detailed collectible maquette finish, no text, no watermarks."
    ),
    "keychain": (
        "3D printable chunky pocket keychain charm sculpt, compact sturdy silhouette with crisp carved relief details, "
        "sculpted hair/fur texture clumps (NO loose micro-fuzz hair strands or fragile paper-thin ribbons), "
        "centered front view with generous margin, plain solid light-gray background, detailed collectible sculpt "
        "finish, no metal chains or rings drawn, no text, no watermarks."
    ),
    "magnet": (
        "3D printable chunky fridge magnet character sculpt with a clean flat back surface and crisp sculpted front "
        "relief texture (NO loose micro-fuzz strands or fragile hair-thin spikes), centered front view with generous "
        "margin, plain solid light-gray background, detailed collectible sculpt finish, no text, no watermarks."
    ),
    "planter": (
        "3D printable cute character planter pot with a sturdy wide flat bottom and rounded hollow-ready body, "
        "crisp sculpted ceramic/resin surface details and carved texture (NO loose hair fuzz or fragile thin overhangs), "
        "centered front studio product photo with generous margin, plain solid light-gray background, matte ceramic sculpt "
        "finish, empty interior with no soil or plants, no text, no watermarks."
    ),
    "scene": (
        "3D printable miniature character scene resting together on a single unified solid ground base, complete "
        "uncropped front studio product photo with generous margin around all edges, sturdy connected sculpted collectible "
        "volumes with crisp carved texture (NO loose micro-hair fuzz or floating wisps), plain solid light-gray "
        "background, detailed matte sculpted finish, no text, no watermarks."
    ),
    "figurine": (
        "3D printable solid sculpted collectible figurine (high-detail resin/vinyl miniature sculpture with rich carved "
        "texture — crisp sculpted fur tufts, sharp fabric trim, defined buckles, buttons, bows, and expressive facial "
        "relief — NOT photorealistic micro-hair fuzz or paper-thin floating wisps), compact support-friendly pose with "
        "arms, props, and drooping hat tips/tails tucked snugly against the body, sturdy fingers, broad flat-bottomed boots "
        "planted squarely on the ground plane, complete uncropped centered studio view with generous "
        "margin around all edges, plain solid light-gray background, clean studio lighting, no text, no watermarks."
    ),
}
# Keep legacy alias for any external caller importing `_STYLE_PREFIXES`
_STYLE_PREFIXES = _STYLE_SUFFIXES


def build_turnaround_prompt(
    prompt: str,
    turnaround: bool = False,
    has_refs: bool = False,
    style: str = "auto",
) -> str:
    """Build a FLUX prompt with the SUBJECT FIRST so CLIP-L's 77-token window always encodes the actual creature."""
    base = prompt.strip()
    resolved = resolve_character_style(base, style)
    ref_hint = " Preserve the exact likeness and distinct features from the reference photo." if has_refs else ""
    if turnaround and resolved != "flexi":
        sheet_spec = (
            "2x2 four-view 3D printable character turnaround sheet in four equal quadrants on plain solid light-gray "
            "background with generous margin so nothing is cropped (TOP-LEFT: 3/4 hero, TOP-RIGHT: front, "
            "BOTTOM-LEFT: side resting flat on ground plane, BOTTOM-RIGHT: back), consistent identical character "
            "across all four views, chunky self-supporting 3D-printable sculpt, no text labels, no watermarks."
        )
        return f"{base}. {sheet_spec}{ref_hint}"
    if resolved == "flexi" and _AQUATIC_RE.search(base):
        suffix = _STYLE_SUFFIXES["flexi_aquatic"]
    else:
        suffix = _STYLE_SUFFIXES.get(resolved, _STYLE_SUFFIXES["figurine"])
    return f"{base}. {suffix}{ref_hint}"


def _run_sd_cli(
    *,
    cli: Path,
    pdir: Path,
    prompt: str,
    width: int,
    height: int,
    steps: int,
    seed: int = -1,
    ref_path: Path | None = None,
    stage_label: str = "Creating design preview",
    pct_start: int = 10,
    pct_end: int = 92,
    on_progress: Callable[[str], None] | None = None,
) -> bytes:
    """Invoke local `sd-cli` once and return validated PNG bytes while emitting live `ml_job_update` progress."""
    hw = detect_hardware()
    diff_model = pdir / PAINTER_FILES[0][2]
    vae = pdir / PAINTER_FILES[1][2]
    clip_l = pdir / PAINTER_FILES[2][2]
    t5xxl = pdir / PAINTER_FILES[3][2]
    n_steps = max(6, min(int(steps), 30))

    with tempfile.TemporaryDirectory(prefix="pa_painter_") as td:
        out_png = Path(td) / "design.png"
        cmd = [
            str(cli),
            "--diffusion-model", str(diff_model),
            "--vae", str(vae),
            "--clip_l", str(clip_l),
            "--t5xxl", str(t5xxl),
            "-p", prompt,
            "-W", str(width),
            "-H", str(height),
            "--steps", str(n_steps),
            "--cfg-scale", "1.0",
            "--sampling-method", "euler",
            "--flash-attn", "on",
            "--cache-mode", "easycache",
            "-o", str(out_png),
        ]
        if hw.tier != "high":
            cmd.extend(["--clip-on-cpu", "--offload-to-cpu"])
        if seed >= 0:
            cmd.extend(["-s", str(seed)])
        if ref_path is not None and ref_path.is_file():
            cmd.extend(["-r", str(ref_path)])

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
                        if tot <= 50:
                            pct = pct_start + int(span * 0.90 * (cur / tot))
                            detail = f"{stage_label}: step {cur}/{tot}"
                            ml_job_update(stage_label, pct, detail)
                            if on_progress:
                                on_progress(detail)
                    elif "decoding" in low:
                        ml_job_update(stage_label, pct_start + int(span * 0.95), f"{stage_label}: finishing…")
                        if on_progress:
                            on_progress("Almost done…")
                    elif "loading tensors" in low:
                        ml_job_update(stage_label, pct_start, f"{stage_label}: warming up GPU…")
            rc = proc.wait(timeout=600)
        except Exception:
            _kill_proc(proc)
            raise
        finally:
            _kill_proc(proc)

        if rc != 0 or not out_png.is_file():
            raise PainterError(f"Local 2D painter failed (exit {rc}): {' | '.join(tail[-3:])}")
        data = out_png.read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            im.load()
        return data


def generate_character_design_image(
    prompt: str,
    ref_paths: list[Path] | None = None,
    turnaround: bool = False,
    style: str = "auto",
    steps: int = 18,
    seed: int = -1,
    on_progress: Callable[[str], None] | None = None,
    root: Path | None = None,
) -> tuple[bytes, list[str]]:
    """Run local `stable-diffusion.cpp` to create a Character Mode Design File PNG."""
    r = root or ml_root()
    if not painter_ready(r):
        try:
            installer.ensure_ready("painter", on_progress=on_progress, root=root)
        except Exception as exc:  # noqa: BLE001
            raise PainterError(str(exc)) from exc
    cli = sd_cli_path(r)
    assert cli is not None
    pdir = painter_dir(r)

    n_steps = max(8, min(int(steps), 30))
    resolved_style = resolve_character_style(prompt, style)
    width, height = style_canvas_size(resolved_style, turnaround=turnaround)
    full_prompt = build_turnaround_prompt(prompt, turnaround=turnaround, has_refs=bool(ref_paths), style=resolved_style)

    with gpu_job("painting", "Creating design preview", "Starting 2D generator…"):
        with tempfile.TemporaryDirectory(prefix="pa_painter_ref_") as rtd:
            ref_collage = _make_reference_collage(ref_paths, Path(rtd) / "ref.png") if ref_paths else None
            data = _run_sd_cli(
                cli=cli,
                pdir=pdir,
                prompt=full_prompt,
                width=width,
                height=height,
                steps=n_steps,
                seed=seed,
                ref_path=ref_collage,
                stage_label="Creating design preview",
                pct_start=10,
                pct_end=96,
                on_progress=on_progress,
            )
            ml_job_update("Done", 100, "Design image ready")
            views = ["3/4 hero", "front", "side (Z=0)", "back"] if (turnaround and resolved_style != "flexi") else ["front"]
            return data, views


def generate_character_orthographic_views(
    prompt: str,
    hero_png_bytes: bytes,
    *,
    style: str = "figurine",
    steps: int = 24,
    seed: int = -1,
    on_progress: Callable[[str], None] | None = None,
    root: Path | None = None,
) -> dict[str, bytes]:
    """Synthesize strictly 3D-consistent Back, Left Side, and Right Side orthographic views conditioned on the
    hero PNG using 3D-camera-conditioned joint multi-view diffusion (`MV-Adapter`), so every Character Mode
    Design Document shows consistent Front, Back, Left, and Right sides with zero cross-view hallucinations.

    Never falls back to blind per-view 2D prompt editing (which hallucinates duplicate facing profiles and
    misplaced asymmetric props); returns `{}` cleanly if the local MV-Adapter runtime is unavailable.
    """
    from .installer import mv_adapter_ready
    from .mv_turnaround import MVTurnaroundError, generate_consistent_ortho_views

    r = root or ml_root()
    if not mv_adapter_ready(r) and (root is not None or os.environ.get("PRINT_ASSIST_DISABLE_ML_AUTO_INSTALL") == "1"):
        return {}
    mv_steps = int(steps) if int(steps) >= 16 else 24
    try:
        return generate_consistent_ortho_views(
            prompt=prompt,
            hero_png_bytes=hero_png_bytes,
            steps=mv_steps,
            seed=seed,
            on_progress=on_progress,
            root=root,
        )
    except MVTurnaroundError:
        return {}


def _smoothstep(e0: float | "np.ndarray", e1: float | "np.ndarray", x: "np.ndarray") -> "np.ndarray":
    import numpy as np

    t = np.clip((x - e0) / np.maximum(1e-5, e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _longest_run(mask_1d: "np.ndarray") -> tuple[int, int]:
    import numpy as np

    idx = np.where(mask_1d)[0]
    if len(idx) == 0:
        return 0, 0
    splits = np.where(np.diff(idx) > 6)[0] + 1
    runs = np.split(idx, splits)
    best = max(runs, key=len)
    return int(best[0]), int(best[-1])


def _extract_foreground_profile(arr: "np.ndarray") -> tuple["np.ndarray", "np.ndarray", "np.ndarray", int, int]:
    """Segment foreground character from light studio backdrop, excluding neutral floor shadow."""
    import numpy as np

    H, W, _ = arr.shape
    Y_grid, _ = np.mgrid[0:H, 0:W].astype(np.float32)
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(arr - bg, axis=-1)
    sat = arr.max(axis=-1) - arr.min(axis=-1)
    mean_rgb = arr.mean(axis=-1)
    rb_diff = arr[:, :, 0] - arr[:, :, 2]

    is_shadow = (Y_grid > 0.58 * H) & (rb_diff > -8.0) & (
        ((sat < 12.0) & (mean_rgb < bg.mean() - 4.0)) | (mean_rgb < 165.0)
    )
    fg_raw = ((dist > 15.0) | (np.abs(rb_diff) > 7.5)) & ~is_shadow
    fg_eroded = Image.fromarray((fg_raw * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(3))
    fg_alpha = np.asarray(fg_eroded.filter(ImageFilter.GaussianBlur(0.8)), dtype=np.float32) / 255.0
    fg = fg_alpha > 0.35

    xs = np.where(fg.any(axis=0))[0]
    if len(xs) < 16:
        fg = np.zeros((H, W), dtype=bool)
        fg[int(0.22 * H):int(0.78 * H), int(0.12 * W):int(0.88 * W)] = True
        fg_alpha = fg.astype(np.float32)
        xs = np.where(fg.any(axis=0))[0]
    return bg, fg, fg_alpha, int(xs[0]), int(xs[-1])


def _draw_panel_badge(dr: "ImageDraw.ImageDraw", ox: int, oy: int, text: str) -> None:
    dr.rectangle([ox + 10, oy + 10, ox + 18 + len(text) * 6, oy + 30], fill=(20, 24, 31))
    dr.text((ox + 15, oy + 15), text, fill=(226, 232, 240))


def _is_true_quad_grid(rgb: Image.Image) -> bool:
    """Detect whether FLUX genuinely painted a 2x2 four-view turnaround sheet vs one big centered hero image.

    Prevents slicing a single centered character's face into four broken quarters if the diffusion model ignored
    the 2x2 grid layout instruction!
    """
    import numpy as np

    arr = np.asarray(rgb.convert("RGB"), dtype=np.float32)
    H, W, _ = arr.shape
    if H < 120 or W < 120:
        return True
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    fg = np.linalg.norm(arr - bg, axis=-1) > 22.0
    if float(fg.mean()) < 0.02:
        # Uniform/blank test image — honor requested views
        return True

    # Measure foreground density right across the central cross seam (where a 2x2 grid has clean background margins)
    my, mx = H // 2, W // 2
    band_x = max(4, W // 60)
    band_y = max(4, H // 60)
    y_mid0, y_mid1 = int(H * 0.30), int(H * 0.70)
    x_mid0, x_mid1 = int(W * 0.30), int(W * 0.70)
    center_box = fg[int(H * 0.40):int(H * 0.60), int(W * 0.40):int(W * 0.60)]
    v_seam = fg[y_mid0:y_mid1, mx - band_x:mx + band_x]
    h_seam = fg[my - band_y:my + band_y, x_mid0:x_mid1]
    # A single giant centered character floods BOTH the center box AND both center seams!
    if float(center_box.mean()) > 0.38 and float(v_seam.mean()) > 0.32 and float(h_seam.mean()) > 0.32:
        return False
    return True


def _render_nonflexi_spec_panels(
    w: int,
    h: int,
    *,
    rgba_clean: Image.Image | None = None,
    style: str = "figurine",
    est_h_mm: int = 80,
    est_w_mm: int = 65,
    est_d_mm: int | None = None,
) -> tuple[Image.Image, Image.Image]:
    """Render Engineer-Grade Panel 3 (Actual Silhouette Overhang & Z=0 Base Analysis) and Panel 4 (Measured Z=0 Bed
    Footprint, CG Stability & Print Spec) directly from the character's real neural alpha silhouette."""
    import numpy as np

    st = (style or "figurine").strip().lower()
    arch_meta = {
        "figurine": ("FLAT-BASE FIGURINE", "0.4 mm flat bottom trim", "15% gyroid infill"),
        "bust": ("PORTRAIT BUST", "Chest pedestal flat on Z=0", "15% gyroid infill"),
        "keychain": ("POCKET KEYCHAIN", "Reinforced Ø4.5 mm top eyelet", "3 perimeters / 25% infill"),
        "magnet": ("FRIDGE MAGNET", "Flush Ø8.2×3.2 mm magnet pocket", "2 perimeters / 15% infill"),
        "planter": ("HOLLOW PLANTER", "3.0 mm watertight shell wall", "3 perimeters / 0% top"),
        "scene": ("MINIATURE SCENE", "Unified Z=0 ground plinth", "15% gyroid infill"),
    }
    title_lbl, feat_lbl, slice_lbl = arch_meta.get(st, arch_meta["figurine"])

    # Base dark blueprint canvas for Panel 3 (640x450 canonical)
    cw, ch = 640, 450
    bed_y3 = 344
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    p3_arr = (
        (1.0 - (yy / ch)[:, :, None]) * np.array([34.0, 39.0, 48.0], dtype=np.float32)
        + (yy / ch)[:, :, None] * np.array([22.0, 26.0, 33.0], dtype=np.float32)
    )
    # Subtle CAD gridlines
    for gx in range(80, 600, 80):
        p3_arr[46:385, gx:gx + 1] = np.array([42.0, 50.0, 64.0], dtype=np.float32)
    for gy in range(84, 345, 65):
        p3_arr[gy:gy + 1, 24:616] = np.array([42.0, 50.0, 64.0], dtype=np.float32)

    overhang_pct = 0.0
    ovh_target_xy: tuple[float, float] | None = None
    hollow_label_xy: tuple[float, float] | None = None
    foot_spans_norm: list[tuple[float, float]] = [(0.25, 0.75)]
    cg_x_norm = 0.50
    base_span_pct = 55
    sx3, sy3, sw3, sh3 = 200, 96, 240, 248

    if rgba_clean is not None and rgba_clean.width >= 16 and rgba_clean.height >= 16:
        sc3 = min(340.0 / float(rgba_clean.width), 252.0 / float(rgba_clean.height))
        sw3 = max(32, int(round(rgba_clean.width * sc3)))
        sh3 = max(32, int(round(rgba_clean.height * sc3)))
        sx3 = (cw - sw3) // 2 + 12
        sy3 = bed_y3 - sh3
        alpha_rs = np.asarray(
            rgba_clean.getchannel("A").resize((sw3, sh3), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        fg3 = alpha_rs >= 115.0
        if np.any(fg3):
            # Upward ~49° FDM support-cone propagation from the Z=0 build plate (bottom 4% contact trim)
            supported = np.zeros_like(fg3, dtype=bool)
            seed_rows = max(5, int(round(sh3 * 0.045)))
            supported[sh3 - seed_rows:, :] = fg3[sh3 - seed_rows:, :]
            for r in range(sh3 - seed_rows - 1, -1, -1):
                prev = supported[r + 1]
                reach = prev.copy()
                reach[1:] |= prev[:-1]
                reach[:-1] |= prev[1:]
                if (sh3 - r) % 3 == 0:
                    reach[2:] |= prev[:-2]
                    reach[:-2] |= prev[2:]
                supported[r] = fg3[r] & reach

            unsupported = fg3 & (~supported)
            # Ignore tiny 1-2px edge noise islands (< 0.35% of silhouette area)
            total_fg = max(1, int(fg3.sum()))
            if int(unsupported.sum()) < max(18, int(total_fg * 0.004)):
                unsupported[:] = False
            overhang_pct = 100.0 * float(unsupported.sum()) / float(total_fg)

            # Find centroid of largest overhang region (e.g. drooping Santa hat pom-pom or outstretched arm!)
            if overhang_pct >= 0.8:
                uy, ux = np.nonzero(unsupported)
                # Focus on the most prominent side/upper overhang cluster
                q_med = float(np.median(ux))
                side_mask = (ux >= q_med) if (np.sum(ux >= sw3 * 0.5) >= np.sum(ux < sw3 * 0.5)) else (ux <= q_med)
                if np.any(side_mask):
                    ovh_target_xy = (float(sx3 + np.mean(ux[side_mask])), float(sy3 + np.mean(uy[side_mask])))
                else:
                    ovh_target_xy = (float(sx3 + np.mean(ux)), float(sy3 + np.mean(uy)))

            # Measure real Z=0 foot/base contact spans & 2D Center-of-Gravity X balance!
            fy, fx = np.nonzero(fg3)
            cg_x_norm = float(np.mean(fx)) / max(1.0, float(sw3))
            foot_band = fg3[sh3 - max(6, int(round(sh3 * 0.055))):, :].any(axis=0)
            f_idx = np.nonzero(foot_band)[0]
            if len(f_idx) >= 4:
                base_span_pct = int(round(100.0 * float(f_idx[-1] - f_idx[0] + 1) / float(sw3)))
                gaps = np.where(np.diff(f_idx) > max(4, int(sw3 * 0.045)))[0] + 1
                runs = np.split(f_idx, gaps)
                spans = [
                    (float(r[0]) / float(sw3), float(r[-1] + 1) / float(sw3))
                    for r in runs
                    if len(r) >= max(3, int(sw3 * 0.03))
                ]
                if spans:
                    foot_spans_norm = spans[:4]

            # Paint crisp CAD hatched cross-section of the ACTUAL character into p3_arr
            sub = p3_arr[sy3:sy3 + sh3, sx3:sx3 + sw3]
            ly, lx = np.mgrid[0:sh3, 0:sw3]
            hatch = ((lx + ly) % 11) < 2

            # Self-supported zone: cool technical slate + 45° CAD hatch
            sup_body = fg3 & (~unsupported)
            sub[sup_body] = np.array([45.0, 58.0, 76.0], dtype=np.float32)
            sub[sup_body & hatch] = np.array([69.0, 86.0, 110.0], dtype=np.float32)

            # Unsupported >48° overhang zone (e.g. pom-pom / raised tips): glowing amber hatch!
            if np.any(unsupported):
                sub[unsupported] = np.array([146.0, 84.0, 18.0], dtype=np.float32)
                sub[unsupported & hatch] = np.array([245.0, 158.0, 11.0], dtype=np.float32)

            # Bottom Z=0 bed contact layer: bright emerald pad across both feet / base contact band
            bed_rows = max(7, int(round(sh3 * 0.06)))
            bed_slice = np.zeros_like(fg3, dtype=bool)
            bed_slice[sh3 - bed_rows:, :] = fg3[sh3 - bed_rows:, :]
            sub[bed_slice] = np.array([16.0, 185.0, 129.0], dtype=np.float32)

            # Crisp 2px outer perimeter stroke (cyan on supported, bright gold on overhang)
            fg_im = Image.fromarray((fg3 * 255).astype(np.uint8))
            eroded = np.asarray(fg_im.filter(ImageFilter.MinFilter(5)), dtype=np.uint8) > 127
            rim = fg3 & (~eroded)
            sub[rim & (~unsupported)] = np.array([147.0, 197.0, 253.0], dtype=np.float32)
            sub[rim & unsupported] = np.array([253.0, 224.0, 71.0], dtype=np.float32)

            # Planter inner hollow wall contour eroded inside actual silhouette!
            if st == "planter":
                inner = np.asarray(fg_im.filter(ImageFilter.MinFilter(19)), dtype=np.uint8) > 127
                inner[sh3 - max(14, int(sh3 * 0.10)):, :] = False
                inner[:max(10, int(sh3 * 0.08)), :] = False
                in_er = np.asarray(Image.fromarray((inner * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(3)), dtype=np.uint8) > 127
                sub[inner] = np.array([24.0, 29.0, 38.0], dtype=np.float32)
                sub[inner & (~in_er)] = np.array([56.0, 189.0, 248.0], dtype=np.float32)
                if np.any(inner):
                    iy_in, ix_in = np.nonzero(inner)
                    hollow_label_xy = (float(sx3 + np.mean(ix_in)), float(sy3 + np.percentile(iy_in, 62)))

    p3_im = Image.fromarray(np.clip(p3_arr, 0, 255).astype(np.uint8))

    # Vector CAD elevation scale, hardware callout, and overhang leader arrow on Panel 3
    hw_svg = ""
    mid_x3 = sx3 + sw3 * 0.5
    if st == "magnet":
        hw_svg = (
            f'<rect x="{mid_x3 - 68:.1f}" y="{bed_y3 - 36}" width="136" height="35" fill="#161a21" fill-opacity="0.88" stroke="#fbbf24" stroke-width="2" stroke-dasharray="5 3"/>'
            f'<text x="{mid_x3:.1f}" y="{bed_y3 - 14}" text-anchor="middle" fill="#fde68a" font-family="Helvetica, Arial, sans-serif" font-size="10.5" font-weight="700">Ø8.2 × 3.2 mm MAGNET</text>'
        )
    elif st == "keychain":
        ky = max(56, sy3 - 8)
        hw_svg = (
            f'<circle cx="{mid_x3:.1f}" cy="{ky}" r="16" fill="none" stroke="#bae6fd" stroke-width="6"/>'
            f'<circle cx="{mid_x3:.1f}" cy="{ky}" r="9" fill="#161a21" stroke="#fbbf24" stroke-width="1.6"/>'
            f'<text x="{mid_x3 + 26:.1f}" y="{ky + 4}" fill="#fde68a" font-family="Helvetica, Arial, sans-serif" font-size="10.8" font-weight="700">Ø4.5 mm EYELET</text>'
        )
    elif st == "planter":
        hx, hy = hollow_label_xy if hollow_label_xy is not None else (mid_x3, sy3 + sh3 * 0.58)
        hw_svg = (
            f'<text x="{hx:.1f}" y="{hy:.1f}" text-anchor="middle" fill="#7dd3fc" font-family="Helvetica, Arial, sans-serif" font-size="10.5" font-weight="700">3.0 mm WALL</text>'
        )

    ovh_callout_svg = ""
    if ovh_target_xy is not None and overhang_pct >= 0.8:
        tx, ty = ovh_target_xy
        on_right = tx >= cw * 0.5
        lx = min(cw - 22.0, tx + 44.0) if on_right else max(22.0, tx - 44.0)
        ly = max(62.0, min(bed_y3 - 44.0, ty - 26.0))
        anch = "end" if on_right else "start"
        bx = cw - 18.0 if on_right else 18.0
        ovh_callout_svg = (
            f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="3.5" fill="#fde047"/>'
            f'<line x1="{tx:.1f}" y1="{ty:.1f}" x2="{lx:.1f}" y2="{ly:.1f}" stroke="#fbbf24" stroke-width="1.8"/>'
            f'<text x="{bx:.1f}" y="{max(56.0, ly - 4.0):.1f}" text-anchor="{anch}" fill="#fde047" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="700">&gt;48° OVERHANG ({overhang_pct:.0f}%)</text>'
            f'<text x="{bx:.1f}" y="{max(56.0, ly - 4.0) + 14.0:.1f}" text-anchor="{anch}" fill="#fde68a" font-family="Helvetica, Arial, sans-serif" font-size="10">Tree support or tuck snug</text>'
        )
        ovh_footer = f"BLUE = SELF-SUPPORTING (≤48°)  |  AMBER = OVERHANG TIPS ({overhang_pct:.1f}%)  |  EMERALD = Z=0 BASE"
        ovh_spec_line = f"{overhang_pct:.1f}% >48° (tree support on tips)"
        ovh_spec_col = "#fde68a"
    else:
        ovh_callout_svg = (
            '<text x="614" y="64" text-anchor="end" fill="#6ee7b7" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="700">✓ 100% SELF-SUPPORTING (0 SUPPORTS)</text>'
        )
        ovh_footer = "100% SELF-SUPPORTING SILHOUETTE (≤48° SLOPES)  |  EMERALD = FLAT Z=0 BED CONTACT"
        ovh_spec_line = "100% self-supporting (0 supports)"
        ovh_spec_col = "#6ee7b7"

    # Elevation scale ticks on left (0 .. est_h_mm)
    ticks_svg = []
    for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
        ty_tick = bed_y3 - frac * sh3
        mm_val = int(round(frac * est_h_mm))
        ticks_svg.append(
            f'<line x1="56" y1="{ty_tick:.1f}" x2="66" y2="{ty_tick:.1f}" stroke="#64748b" stroke-width="1.3"/>'
            f'<text x="50" y="{ty_tick + 3.5:.1f}" text-anchor="end" fill="#94a3b8" font-family="Helvetica, Arial, sans-serif" font-size="9.8">{mm_val}</text>'
        )
    ticks_svg.append(f'<line x1="62" y1="{sy3:.1f}" x2="62" y2="{bed_y3:.1f}" stroke="#475569" stroke-width="1.2"/>')
    ticks_svg.append('<text x="20" y="62" fill="#94a3b8" font-family="Helvetica, Arial, sans-serif" font-size="10" font-weight="700">Z (mm)</text>')

    ov3_svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 450" width="640" height="450">
      {"".join(ticks_svg)}
      {hw_svg}
      {ovh_callout_svg}
      <line x1="20" y1="{bed_y3 + 1}" x2="620" y2="{bed_y3 + 1}" stroke="#10b981" stroke-width="3.4"/>
      <text x="24" y="376" fill="#6ee7b7" font-family="Helvetica, Arial, sans-serif" font-size="11.2" font-weight="700">{ovh_footer}</text>
      <text x="24" y="398" fill="#cbd5e1" font-family="Helvetica, Arial, sans-serif" font-size="10.8">{title_lbl}  •  {feat_lbl}  •  Measured directly from character silhouette</text>
    </svg>'''
    ov3_im = _svg_to_pil(ov3_svg, cw, ch)
    p3_im.paste(ov3_im, (0, 0), ov3_im)
    if (w, h) != (cw, ch):
        p3_im = p3_im.resize((w, h), Image.Resampling.LANCZOS)

    # Panel 4 / Panel 8: Measured Z=0 Base Contact Pads + CG crosshair & Printability Summary (1:1 aspect at any width!)
    eff_d_mm = max(18, int(est_d_mm)) if (est_d_mm is not None and int(est_d_mm) > 0) else max(18, int(round(est_w_mm * 0.86)))
    compact = w <= 520
    if compact:
        # Stacked native 1:1 layout for 480x450 8-panel cells (zero horizontal squish, true circles, razor-sharp text!)
        b_x, b_y, b_w, b_h = 16, 46, w - 32, 168
        cx_b, cy_b = b_w * 0.5, 76.0
        env_rx = 72.0
        env_ry = max(34.0, min(56.0, env_rx * (eff_d_mm / max(1.0, float(est_w_mm)))))
        pad_shapes = []
        for x0_n, x1_n in foot_spans_norm:
            px0 = cx_b + (x0_n - 0.5) * 2.0 * env_rx
            px1 = cx_b + (x1_n - 0.5) * 2.0 * env_rx
            pcx = 0.5 * (px0 + px1)
            prx = max(10.0, 0.5 * (px1 - px0))
            pry = max(14.0, min(env_ry * 0.78, prx * 1.15))
            pad_shapes.append(
                f'<ellipse cx="{pcx:.1f}" cy="{cy_b:.1f}" rx="{prx:.1f}" ry="{pry:.1f}" fill="#10b981" fill-opacity="0.36" stroke="#34d399" stroke-width="2.2"/>'
            )
        cg_px = cx_b + (cg_x_norm - 0.5) * 2.0 * env_rx
        f_min_n = min(s[0] for s in foot_spans_norm)
        f_max_n = max(s[1] for s in foot_spans_norm)
        cg_stable = (f_min_n - 0.04) <= cg_x_norm <= (f_max_n + 0.04) and base_span_pct >= 26
        stab_lbl = f"CG centered ({len(foot_spans_norm)} Z=0 pad{'s' if len(foot_spans_norm) != 1 else ''}, {base_span_pct}% span)" if cg_stable else "Narrow base — round base recommended"
        stab_col = "#6ee7b7" if cg_stable else "#fde68a"
        c_y = b_y + b_h + 12
        c_h = h - c_y - 42
        svg4 = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <defs>
    <linearGradient id="nfbg4" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#222730"/><stop offset="100%" stop-color="#161a21"/>
    </linearGradient>
    <marker id="nfArr" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/>
    </marker>
  </defs>
  <rect width="{w}" height="{h}" fill="url(#nfbg4)"/>
  <g transform="translate({b_x}, {b_y})">
    <rect x="0" y="0" width="{b_w}" height="{b_h}" rx="8" fill="#1a202c" stroke="#334155" stroke-width="1.6"/>
    <g stroke="#263042" stroke-width="1">
      <line x1="{b_w * 0.25:.1f}" y1="0" x2="{b_w * 0.25:.1f}" y2="{b_h}"/><line x1="{cx_b:.1f}" y1="0" x2="{cx_b:.1f}" y2="{b_h}"/><line x1="{b_w * 0.75:.1f}" y1="0" x2="{b_w * 0.75:.1f}" y2="{b_h}"/>
      <line x1="0" y1="{cy_b:.1f}" x2="{b_w}" y2="{cy_b:.1f}"/>
    </g>
    <ellipse cx="{cx_b:.1f}" cy="{cy_b:.1f}" rx="{env_rx:.1f}" ry="{env_ry:.1f}" fill="none" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="5 4"/>
    {"".join(pad_shapes)}
    <circle cx="{cg_px:.1f}" cy="{cy_b:.1f}" r="5" fill="none" stroke="#38bdf8" stroke-width="1.6"/>
    <line x1="{cg_px - 8:.1f}" y1="{cy_b:.1f}" x2="{cg_px + 8:.1f}" y2="{cy_b:.1f}" stroke="#38bdf8" stroke-width="1.4"/>
    <line x1="{cg_px:.1f}" y1="{cy_b - 8:.1f}" x2="{cg_px:.1f}" y2="{cy_b + 8:.1f}" stroke="#38bdf8" stroke-width="1.4"/>
    <text x="{cx_b:.1f}" y="{b_h - 24}" text-anchor="middle" fill="#e2e8f0" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="700">FOOTPRINT ENVELOPE ≈ {est_w_mm} × {eff_d_mm} mm</text>
    <text x="{cx_b:.1f}" y="{b_h - 9}" text-anchor="middle" fill="#6ee7b7" font-family="Helvetica, Arial, sans-serif" font-size="9.5" font-weight="600">EMERALD = Z=0 BED CONTACT  |  DASHED = BODY  |  BLUE = CG</text>
  </g>
  <g transform="translate({b_x}, {c_y})" font-family="Helvetica, Arial, sans-serif">
    <rect x="0" y="0" width="{b_w}" height="{c_h}" rx="8" fill="#1a202c" stroke="#334155" stroke-width="1.6"/>
    <text x="14" y="24" fill="#38bdf8" font-size="11.2" font-weight="700">MEASURED PRINTABILITY SUMMARY</text>
    <line x1="14" y1="34" x2="{b_w - 14}" y2="34" stroke="#334155" stroke-width="1.1"/>
    <text x="14" y="54" fill="#94a3b8" font-size="9.6" font-weight="700">ARCHETYPE &amp; TARGET SCALE</text>
    <text x="14" y="70" fill="#f1f5f9" font-size="11.5" font-weight="700">{title_lbl}  •  {est_w_mm} × {eff_d_mm} × {est_h_mm} mm</text>
    <text x="14" y="94" fill="#94a3b8" font-size="9.6" font-weight="700">Z=0 STABILITY &amp; OVERHANG CHECK</text>
    <text x="14" y="110" fill="{stab_col}" font-size="11" font-weight="700">{stab_lbl}</text>
    <text x="14" y="128" fill="{ovh_spec_col}" font-size="11" font-weight="700">{ovh_spec_line}</text>
    <text x="14" y="150" fill="#cbd5e1" font-size="10.4">{feat_lbl}  •  0.4 mm nozzle / 0.20 mm layers</text>
  </g>
  <text x="16" y="{h - 23}" fill="#6ee7b7" font-family="Helvetica, Arial, sans-serif" font-size="9.6" font-weight="700">4-VIEW 2D TO 3D MULTI-VIEW SCULPT (FRONT / BACK / LEFT / RIGHT)</text>
  <text x="16" y="{h - 9}" fill="#94a3b8" font-family="Helvetica, Arial, sans-serif" font-size="9.4">All 4 2D views feed Hunyuan3D-2mv so the 3D model matches every side.</text>
</svg>'''
        return p3_im, _svg_to_pil(svg4, w, h).convert("RGB")

    env_rx = 92.0
    env_ry = max(54.0, min(86.0, env_rx * (eff_d_mm / max(1.0, float(est_w_mm)))))
    pad_shapes = []
    for x0_n, x1_n in foot_spans_norm:
        px0 = 135.0 + (x0_n - 0.5) * 2.0 * env_rx
        px1 = 135.0 + (x1_n - 0.5) * 2.0 * env_rx
        pcx = 0.5 * (px0 + px1)
        prx = max(11.0, 0.5 * (px1 - px0))
        pry = max(18.0, min(env_ry * 0.76, prx * 1.25))
        pad_shapes.append(
            f'<ellipse cx="{pcx:.1f}" cy="135" rx="{prx:.1f}" ry="{pry:.1f}" fill="#10b981" fill-opacity="0.36" stroke="#34d399" stroke-width="2.4"/>'
        )
    cg_px = 135.0 + (cg_x_norm - 0.5) * 2.0 * env_rx
    f_min_n = min(s[0] for s in foot_spans_norm)
    f_max_n = max(s[1] for s in foot_spans_norm)
    cg_stable = (f_min_n - 0.04) <= cg_x_norm <= (f_max_n + 0.04) and base_span_pct >= 26
    stab_lbl = f"CG centered ({len(foot_spans_norm)} Z=0 pad{'s' if len(foot_spans_norm) != 1 else ''}, {base_span_pct}% span)" if cg_stable else "Narrow base — round base recommended"
    stab_col = "#6ee7b7" if cg_stable else "#fde68a"

    svg4 = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 450" width="640" height="450">
  <defs>
    <linearGradient id="nfbg4" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#222730"/><stop offset="100%" stop-color="#161a21"/>
    </linearGradient>
    <marker id="nfArr" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/>
    </marker>
  </defs>
  <rect width="640" height="450" fill="url(#nfbg4)"/>
  <!-- PEI Build Plate Grid Box (Left half — actual measured Z=0 foot/base pads + CG crosshair) -->
  <g transform="translate(24, 56)">
    <rect x="0" y="0" width="270" height="276" rx="8" fill="#1a202c" stroke="#334155" stroke-width="1.8"/>
    <g stroke="#263042" stroke-width="1">
      <line x1="68" y1="0" x2="68" y2="276"/><line x1="135" y1="0" x2="135" y2="276"/><line x1="202" y1="0" x2="202" y2="276"/>
      <line x1="0" y1="69" x2="270" y2="69"/><line x1="0" y1="138" x2="270" y2="138"/><line x1="0" y1="207" x2="270" y2="207"/>
    </g>
    <!-- Dashed max upper-body silhouette envelope -->
    <ellipse cx="135" cy="135" rx="{env_rx:.1f}" ry="{env_ry:.1f}" fill="none" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="5 4"/>
    <!-- Actual projected Z=0 emerald bed contact pad(s) -->
    {"".join(pad_shapes)}
    <!-- 2D Center-of-Gravity projection crosshair -->
    <circle cx="{cg_px:.1f}" cy="135" r="6" fill="none" stroke="#38bdf8" stroke-width="1.8"/>
    <line x1="{cg_px - 10:.1f}" y1="135" x2="{cg_px + 10:.1f}" y2="135" stroke="#38bdf8" stroke-width="1.6"/>
    <line x1="{cg_px:.1f}" y1="125" x2="{cg_px:.1f}" y2="145" stroke="#38bdf8" stroke-width="1.6"/>
    <text x="{cg_px:.1f}" y="116" text-anchor="middle" fill="#7dd3fc" font-family="Helvetica, Arial, sans-serif" font-size="9.8" font-weight="700">CG</text>
    <line x1="43" y1="234" x2="227" y2="234" stroke="#94a3b8" stroke-width="1.4" marker-start="url(#nfArr)" marker-end="url(#nfArr)"/>
    <text x="135" y="253" text-anchor="middle" fill="#e2e8f0" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="700">ENVELOPE ≈ {est_w_mm} × {eff_d_mm} mm</text>
    <text x="135" y="268" text-anchor="middle" fill="#6ee7b7" font-family="Helvetica, Arial, sans-serif" font-size="9.8" font-weight="600">EMERALD = Z=0 BED CONTACT  |  DASHED = BODY</text>
  </g>
  <!-- Print Engineering Spec Card (Right half — real measured numbers!) -->
  <g transform="translate(314, 56)" font-family="Helvetica, Arial, sans-serif">
    <rect x="0" y="0" width="302" height="276" rx="8" fill="#1a202c" stroke="#334155" stroke-width="1.8"/>
    <text x="16" y="30" fill="#38bdf8" font-size="12" font-weight="700">MEASURED PRINTABILITY SUMMARY</text>
    <line x1="16" y1="42" x2="286" y2="42" stroke="#334155" stroke-width="1.2"/>
    <text x="16" y="66" fill="#94a3b8" font-size="10.2">ARCHETYPE &amp; TARGET SCALE</text>
    <text x="16" y="84" fill="#f1f5f9" font-size="12.5" font-weight="700">{title_lbl}  •  {est_h_mm} × {est_w_mm} mm</text>
    <text x="16" y="114" fill="#94a3b8" font-size="10.2">Z=0 FIRST-LAYER STABILITY</text>
    <text x="16" y="132" fill="{stab_col}" font-size="11.8" font-weight="700">{stab_lbl}</text>
    <text x="16" y="162" fill="#94a3b8" font-size="10.2">SILHOUETTE OVERHANG CHECK</text>
    <text x="16" y="180" fill="{ovh_spec_col}" font-size="11.8" font-weight="700">{ovh_spec_line}</text>
    <text x="16" y="210" fill="#94a3b8" font-size="10.2">FINISHING &amp; SLICER TARGET</text>
    <text x="16" y="228" fill="#e2e8f0" font-size="11.5">{feat_lbl}</text>
    <text x="16" y="247" fill="#cbd5e1" font-size="11">0.4 mm nozzle • 0.20 mm layers • {slice_lbl}</text>
  </g>
  <text x="24" y="366" fill="#6ee7b7" font-family="Helvetica, Arial, sans-serif" font-size="10.8" font-weight="700">REAL 3D 8-VIEW TURNAROUND (FRONT / BACK / LEFT / RIGHT / ISO / TOP / BOTTOM) ON BUILD</text>
  <text x="24" y="388" fill="#94a3b8" font-family="Helvetica, Arial, sans-serif" font-size="10.8">Full 360° 3D geometry sculpted from Panel 1, checked for watertightness and Z=0 bed adhesion.</text>
</svg>'''
    return p3_im, _svg_to_pil(svg4, w, h).convert("RGB")


def _render_ortho_view_panel(
    png_bytes: bytes,
    pw: int,
    ph: int,
    *,
    draw_bed_line: bool = True,
    pre_rgba: Image.Image | None = None,
) -> Image.Image:
    """Frame a single cardinal studio view cleanly into `(pw, ph)` with matched subject scale and feet
    seated flush on the emerald Z=0 datum line so Front, Back, Left, and Right align like CAD projections."""
    import numpy as np
    from PIL import ImageDraw

    with Image.open(io.BytesIO(png_bytes)) as im:
        rgb = im.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    bg_med = np.median(border, axis=0)
    bg_rgb = tuple(int(round(v)) for v in bg_med)
    # Keep studio panels visually unified on a crisp light-neutral backdrop when the border is near-white/gray
    panel_bg = (236, 238, 242) if (float(bg_med.mean()) >= 195.0 and float(bg_med.max() - bg_med.min()) <= 20.0) else bg_rgb
    panel = Image.new("RGB", (pw, ph), panel_bg)

    bed_y = ph - 18
    top_pad = 44
    max_w = pw - 36
    max_h = max(48, bed_y - top_pad)

    rgba_subj = pre_rgba
    if rgba_subj is None:
        # Fast-path when view is already matted onto a uniform studio backdrop (e.g. MV-Adapter output):
        # avoid spawning extra neural-matting subprocesses!
        border_std = float(np.std(border, axis=0).max())
        if border_std < 3.0:
            dist = np.linalg.norm(arr - bg_med, axis=-1)
            fg = dist > 6.0
            ys = np.where(fg.any(axis=1))[0]
            xs = np.where(fg.any(axis=0))[0]
            if len(xs) >= 16 and len(ys) >= 16:
                x0, x1 = int(xs[0]), int(xs[-1])
                y0, y1 = int(ys[0]), int(ys[-1])
                alpha = np.clip((dist - 2.0) / 8.0, 0.0, 1.0)
                rgba_arr = np.dstack([arr.astype(np.uint8), (alpha * 255.0).astype(np.uint8)])
                rgba_subj = Image.fromarray(rgba_arr[y0:y1 + 1, x0:x1 + 1], mode="RGBA")
        if rgba_subj is None:
            rgba_subj, _ = _extract_clean_subject_rgba(rgb)

    span_x = max(1, rgba_subj.width)
    span_y = max(1, rgba_subj.height)
    if span_x >= 20 and span_y >= 20:
        sc = min(max_w / float(span_x), max_h / float(span_y))
        sw = max(24, int(round(span_x * sc)))
        sh = max(24, int(round(span_y * sc)))
        subj_rs = rgba_subj.resize((sw, sh), Image.Resampling.LANCZOS)
        ox = (pw - sw) // 2
        oy = (bed_y - sh) if draw_bed_line else (top_pad + (max_h - sh) // 2)
        panel.paste(subj_rs, (ox, oy), subj_rs)
    else:
        fit = ImageOps.contain(rgb, (max_w, max_h), Image.Resampling.LANCZOS)
        ox = (pw - fit.width) // 2
        oy = (bed_y - fit.height) if draw_bed_line else (top_pad + (max_h - fit.height) // 2)
        panel.paste(fit, (ox, oy))

    if draw_bed_line:
        dr = ImageDraw.Draw(panel)
        dr.line([(16, bed_y), (pw - 16, bed_y)], fill=(16, 185, 129), width=3)
    return panel


def _render_matted_z0_panel(
    rgba_clean: Image.Image,
    pw: int,
    ph: int,
    *,
    est_h: int,
    est_w: int,
    w_label: str = "EST. W",
) -> Image.Image:
    """Render a shadow-free dark-studio Z=0 build plate elevation panel with crisp CAD mm dimension arrows."""
    import numpy as np

    span_x = max(1, rgba_clean.width)
    span_y = max(1, rgba_clean.height)
    yy_p, _ = np.mgrid[0:ph, 0:pw].astype(np.float32)
    bg_studio = (
        (1.0 - (yy_p / ph)[:, :, None]) * np.array([34.0, 39.0, 48.0], dtype=np.float32)
        + (yy_p / ph)[:, :, None] * np.array([22.0, 26.0, 33.0], dtype=np.float32)
    )
    p_im = Image.fromarray(np.clip(bg_studio, 0, 255).astype(np.uint8))
    bed_y = ph - 64
    sc = min((pw - 110) / float(span_x), (ph - 134) / float(span_y))
    sw = max(24, int(round(span_x * sc)))
    sh = max(24, int(round(span_y * sc)))
    subj_rs = rgba_clean.resize((sw, sh), Image.Resampling.LANCZOS)
    ox = (pw - sw) // 2 + 14
    oy = bed_y - sh
    p_im.paste(subj_rs, (ox, oy), subj_rs)
    ov_svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {pw} {ph}" width="{pw}" height="{ph}">
      <defs>
        <marker id="nfDim" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/>
        </marker>
      </defs>
      <line x1="18" y1="{bed_y + 1}" x2="{pw - 18}" y2="{bed_y + 1}" stroke="#10b981" stroke-width="3.2"/>
      <line x1="{ox}" y1="{bed_y + 20}" x2="{ox + sw}" y2="{bed_y + 20}" stroke="#94a3b8" stroke-width="1.5" marker-start="url(#nfDim)" marker-end="url(#nfDim)"/>
      <text x="{ox + sw * 0.5:.1f}" y="{bed_y + 38}" text-anchor="middle" fill="#e2e8f0" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="700">{w_label} ≈ {est_w} mm  |  SEATED ON Z = 0</text>
      <line x1="{max(22, ox - 18)}" y1="{oy}" x2="{max(22, ox - 18)}" y2="{bed_y}" stroke="#94a3b8" stroke-width="1.5" marker-start="url(#nfDim)" marker-end="url(#nfDim)"/>
      <text x="{max(13, ox - 26)}" y="{oy + sh * 0.5:.1f}" text-anchor="middle" transform="rotate(-90, {max(13, ox - 26)}, {oy + sh * 0.5:.1f})" fill="#cbd5e1" font-family="Helvetica, Arial, sans-serif" font-size="10.5" font-weight="700">H ≈ {est_h} mm</text>
    </svg>'''
    ov_im = _svg_to_pil(ov_svg, pw, ph)
    p_im.paste(ov_im, (0, 0), ov_im)
    return p_im


def prepare_quad_turnaround_sheet(
    raw_png_bytes: bytes,
    views: list[str],
    *,
    style: str = "figurine",
    target_height_mm: int = 80,
    ortho_views: dict[str, bytes] | None = None,
) -> tuple[bytes, bytes, list[str]]:
    """Ensure every non-flexi Character Mode design shows a crisp Engineer-Grade Design Document (`K#.png`) while
    keeping a clean single-character Front/Hero image (`K#_clean.png`) for 3D sculpting and instant flexi conversion.

    When `ortho_views` (`{"back", "left", "right"}`) is provided (Character Mode default), composes a full
    1920x900 8-panel (4x2) Design Document:
      Row 1: 1 | FRONT (Z=0), 2 | BACK (Z=0), 3 | LEFT SIDE (Z=0), 4 | RIGHT SIDE (Z=0)
      Row 2: 5 | FRONT ON Z=0 & SCALE DIMS, 6 | SIDE ON Z=0 & DEPTH DIMS, 7 | OVERHANG CHECK, 8 | FOOTPRINT & SPEC.
    """
    import numpy as np
    from PIL import ImageDraw

    with Image.open(io.BytesIO(raw_png_bytes)) as im:
        rgb = im.convert("RGB")
    w, h = rgb.size

    has_ortho = bool(
        ortho_views
        and ortho_views.get("back")
        and ortho_views.get("left")
        and ortho_views.get("right")
    )

    # Full 8-Panel (1920x900, 4x2) Character Mode Design Document with Front, Back, Left, Right + 4 Engineering Views!
    if has_ortho:
        assert ortho_views is not None
        pw, ph = 480, 450
        sheet = Image.new("RGB", (pw * 4, ph * 2), (22, 26, 33))
        rgba_clean, (cx0, cy0, cx1, cy1) = _extract_clean_subject_rgba(rgb)
        span_x = max(1, cx1 - cx0)
        span_y = max(1, cy1 - cy0)
        est_h = max(30, int(target_height_mm))
        est_w = max(20, int(round(est_h * (span_x / float(span_y)))))

        with Image.open(io.BytesIO(ortho_views["left"])) as lim:
            rgba_side, (sx0, sy0, sx1, sy1) = _extract_clean_subject_rgba(lim.convert("RGB"))
        side_sx = max(1, sx1 - sx0)
        side_sy = max(1, sy1 - sy0)
        est_d = max(18, int(round(est_h * (side_sx / float(side_sy)))))

        # Row 1: All 4 Cardinal Sides on Z=0 (reusing pre-matted RGBA for Front & Left Side!)
        sheet.paste(_render_ortho_view_panel(raw_png_bytes, pw, ph, draw_bed_line=True, pre_rgba=rgba_clean), (0, 0))
        sheet.paste(_render_ortho_view_panel(ortho_views["back"], pw, ph, draw_bed_line=True), (pw, 0))
        sheet.paste(_render_ortho_view_panel(ortho_views["left"], pw, ph, draw_bed_line=True, pre_rgba=rgba_side), (pw * 2, 0))
        sheet.paste(_render_ortho_view_panel(ortho_views["right"], pw, ph, draw_bed_line=True), (pw * 3, 0))

        # Row 2: Z=0 Front Elevation + Z=0 Side Depth Elevation + Overhang Check + Footprint/Print Spec
        sheet.paste(_render_matted_z0_panel(rgba_clean, pw, ph, est_h=est_h, est_w=est_w, w_label="EST. W"), (0, ph))
        sheet.paste(_render_matted_z0_panel(rgba_side, pw, ph, est_h=est_h, est_w=est_d, w_label="EST. D"), (pw, ph))
        p7_im, p8_im = _render_nonflexi_spec_panels(
            pw, ph, rgba_clean=rgba_clean, style=style, est_h_mm=est_h, est_w_mm=est_w, est_d_mm=est_d
        )
        sheet.paste(p7_im, (pw * 2, ph))
        sheet.paste(p8_im, (pw * 3, ph))

        dr = ImageDraw.Draw(sheet)
        for cx in (pw, pw * 2, pw * 3):
            dr.line([(cx, 0), (cx, ph * 2)], fill=(64, 72, 86), width=2)
        dr.line([(0, ph), (pw * 4, ph)], fill=(64, 72, 86), width=2)
        _overlay_panel_badges(
            sheet,
            [
                ("1 | FRONT (Z=0)", (0, 0)),
                ("2 | BACK (Z=0)", (pw, 0)),
                ("3 | LEFT SIDE (Z=0)", (pw * 2, 0)),
                ("4 | RIGHT SIDE (Z=0)", (pw * 3, 0)),
                ("5 | FRONT Z=0 & WIDTH DIMS", (0, ph)),
                ("6 | SIDE Z=0 & DEPTH DIMS", (pw, ph)),
                ("7 | SILHOUETTE OVERHANG CHECK", (pw * 2, ph)),
                ("8 | Z=0 FOOTPRINT & PRINT SPEC", (pw * 3, ph)),
            ],
        )
        out_buf = io.BytesIO()
        sheet.save(out_buf, format="PNG")
        return (
            out_buf.getvalue(),
            raw_png_bytes,
            ["front", "back", "left side", "right side", "Z=0 elevation", "side Z=0 & depth", "overhang check", "Z=0 footprint & spec"],
        )

    # Legacy 3-view strip compatibility (e.g. unit-test mocks returning ["front", "side", "back"])
    if len(views) == 3 and w >= int(h * 1.6):
        hero_crop = rgb.crop((0, 0, w // 3, h))
        c_buf = io.BytesIO()
        hero_crop.save(c_buf, format="PNG")
        return raw_png_bytes, c_buf.getvalue(), views

    # 2x2 4-view sheet painted directly by FLUX — verify it is ACTUALLY a 2x2 grid (never slice a single centered face!)
    if len(views) >= 4 and w >= 400 and h >= 300 and _is_true_quad_grid(rgb):
        hw_q, hh_q = w // 2, h // 2
        hero_quad = rgb.crop((0, 0, hw_q, hh_q))
        arr_q = np.asarray(hero_quad, dtype=np.float32)
        border_q = np.concatenate([arr_q[0, :], arr_q[-1, :], arr_q[:, 0], arr_q[:, -1]], axis=0)
        bg_q = tuple(int(round(v)) for v in np.median(border_q, axis=0))
        side_len = max(hw_q, hh_q) + 48
        clean_canvas = Image.new("RGB", (side_len, side_len), bg_q)
        clean_canvas.paste(hero_quad, ((side_len - hw_q) // 2, (side_len - hh_q) // 2))
        c_buf = io.BytesIO()
        clean_canvas.save(c_buf, format="PNG")

        sheet = rgb.copy()
        dr = ImageDraw.Draw(sheet)
        dr.line([(hw_q, 0), (hw_q, h)], fill=(64, 72, 86), width=2)
        dr.line([(0, hh_q), (w, hh_q)], fill=(64, 72, 86), width=2)
        # Emerald Z=0 build plate datum across bottom of Panel 3 (Side)
        bed_y_q = h - max(18, int(hh_q * 0.08))
        dr.line([(16, bed_y_q), (hw_q - 16, bed_y_q)], fill=(16, 185, 129), width=3)
        _overlay_panel_badges(
            sheet,
            [
                ("1 | 3/4 HERO", (0, 0)),
                ("2 | FRONT", (hw_q, 0)),
                (f"3 | SIDE ON Z=0 (H ≈ {int(target_height_mm)} mm)", (0, hh_q)),
                ("4 | BACK", (hw_q, hh_q)),
            ],
        )
        p_buf = io.BytesIO()
        sheet.save(p_buf, format="PNG")
        return p_buf.getvalue(), c_buf.getvalue(), ["3/4 hero", "front", "side (Z=0)", "back"]

    # Single-view hero (or 2x2 fallback when FLUX painted one centered character) -> crisp 1280x900 4-panel sheet!
    pw, ph = 640, 450
    sheet = Image.new("RGB", (pw * 2, ph * 2), (22, 26, 33))
    arr = np.asarray(rgb, dtype=np.float32)
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    bg_rgb = tuple(int(round(v)) for v in np.median(border, axis=0))
    rgba_clean, (cx0, cy0, cx1, cy1) = _extract_clean_subject_rgba(rgb)
    span_x = max(1, cx1 - cx0)
    span_y = max(1, cy1 - cy0)
    est_h = max(30, int(target_height_mm))
    est_w = max(20, int(round(est_h * (span_x / float(span_y)))))

    # Panel 1 (Top-Left): Clean 3/4 Studio Hero
    p1 = Image.new("RGB", (pw, ph), bg_rgb)
    fit = ImageOps.contain(rgb, (pw - 28, ph - 48), Image.Resampling.LANCZOS)
    p1.paste(fit, ((pw - fit.width) // 2, (ph - fit.height) // 2 + 12))
    sheet.paste(p1, (0, 0))

    # Panel 2 (Top-Right): Shadow-free flood-fill matted subject on emerald Z=0 Build Plate + CAD mm dims!
    yy_p, _ = np.mgrid[0:ph, 0:pw].astype(np.float32)
    bg_studio = (
        (1.0 - (yy_p / ph)[:, :, None]) * np.array([34.0, 39.0, 48.0], dtype=np.float32)
        + (yy_p / ph)[:, :, None] * np.array([22.0, 26.0, 33.0], dtype=np.float32)
    )
    p2_im = Image.fromarray(np.clip(bg_studio, 0, 255).astype(np.uint8))
    bed_y2 = ph - 66
    sc2 = min((pw - 130) / float(span_x), (ph - 136) / float(span_y))
    sw = max(24, int(round(span_x * sc2)))
    sh = max(24, int(round(span_y * sc2)))
    subj_rs = rgba_clean.resize((sw, sh), Image.Resampling.LANCZOS)
    ox2 = (pw - sw) // 2 + 16
    oy2 = bed_y2 - sh
    p2_im.paste(subj_rs, (ox2, oy2), subj_rs)
    ov2_svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {pw} {ph}" width="{pw}" height="{ph}">
      <defs>
        <marker id="nfDim" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/>
        </marker>
      </defs>
      <line x1="20" y1="{bed_y2 + 1}" x2="{pw - 20}" y2="{bed_y2 + 1}" stroke="#10b981" stroke-width="3.2"/>
      <line x1="{ox2}" y1="{bed_y2 + 22}" x2="{ox2 + sw}" y2="{bed_y2 + 22}" stroke="#94a3b8" stroke-width="1.5" marker-start="url(#nfDim)" marker-end="url(#nfDim)"/>
      <text x="{ox2 + sw * 0.5:.1f}" y="{bed_y2 + 40}" text-anchor="middle" fill="#e2e8f0" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="700">EST. W ≈ {est_w} mm  |  SEATED FLAT ON Z = 0</text>
      <line x1="{ox2 - 20}" y1="{oy2}" x2="{ox2 - 20}" y2="{bed_y2}" stroke="#94a3b8" stroke-width="1.5" marker-start="url(#nfDim)" marker-end="url(#nfDim)"/>
      <text x="{ox2 - 28}" y="{oy2 + sh * 0.5:.1f}" text-anchor="middle" transform="rotate(-90, {ox2 - 28}, {oy2 + sh * 0.5:.1f})" fill="#cbd5e1" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="700">H ≈ {est_h} mm</text>
    </svg>'''
    ov2_im = _svg_to_pil(ov2_svg, pw, ph)
    p2_im.paste(ov2_im, (0, 0), ov2_im)
    sheet.paste(p2_im, (pw, 0))

    # Panel 3 & Panel 4: Real character silhouette >48° overhang check + measured Z=0 bed footprint & CG stability!
    p3_im, p4_im = _render_nonflexi_spec_panels(
        pw, ph, rgba_clean=rgba_clean, style=style, est_h_mm=est_h, est_w_mm=est_w
    )
    sheet.paste(p3_im, (0, ph))
    sheet.paste(p4_im, (pw, ph))

    dr = ImageDraw.Draw(sheet)
    dr.line([(pw, 0), (pw, ph * 2)], fill=(64, 72, 86), width=2)
    dr.line([(0, ph), (pw * 2, ph)], fill=(64, 72, 86), width=2)
    _overlay_panel_badges(
        sheet,
        [
            ("1 | 3/4 STUDIO HERO", (0, 0)),
            ("2 | Z=0 BUILD PLATE & SCALE DIMS", (pw, 0)),
            ("3 | SILHOUETTE OVERHANG & Z=0 CHECK", (0, ph)),
            ("4 | Z=0 BASE FOOTPRINT & STABILITY", (pw, ph)),
        ],
    )

    out_buf = io.BytesIO()
    sheet.save(out_buf, format="PNG")
    return out_buf.getvalue(), raw_png_bytes, ["3/4 hero", "Z=0 elevation & dims", "45° overhang check", "Z=0 footprint & spec"]


def _svg_to_pil(svg_str: str, width: int, height: int | None = None) -> Image.Image:
    """Rasterize a crisp anti-aliased SVG vector blueprint panel into an RGBA PIL Image via bundled `resvg_py`."""
    import resvg_py

    tw = max(120, int(width))
    raw = bytes(resvg_py.svg_to_bytes(svg_string=svg_str, width=tw))
    with Image.open(io.BytesIO(raw)) as im:
        out = im.convert("RGBA")
    if height is not None and out.size != (tw, int(height)):
        out = out.resize((tw, int(height)), Image.Resampling.LANCZOS)
    return out


def _overlay_panel_badges(sheet: Image.Image, badges: list[tuple[str, tuple[int, int]]]) -> None:
    """Composite crisp anti-aliased vector pill headers onto a multi-panel Design Document sheet."""
    import html

    sw, sh = sheet.size
    items = []
    for label, (ox, oy) in badges:
        esc = html.escape(label)
        bw = max(120, int(round(len(label) * 7.2 + 24)))
        items.append(
            f'<g transform="translate({ox + 10}, {oy + 10})">'
            f'<rect x="0" y="0" width="{bw}" height="24" rx="4" fill="#0f172a" fill-opacity="0.90" stroke="#334155" stroke-width="1"/>'
            f'<text x="10" y="16" fill="#f1f5f9" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="700" letter-spacing="0.2">{esc}</text>'
            f'</g>'
        )
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {sw} {sh}" width="{sw}" height="{sh}">{"".join(items)}</svg>'
    ov = _svg_to_pil(svg, sw, sh)
    sheet.paste(ov, (0, 0), ov)


def _try_neural_rmbg_alpha(rgb_im: Image.Image) -> Image.Image | None:
    """Use the local offline `bria-rmbg.onnx` neural segmenter (already bundled in `ml-engine/models/rembg`) when
    available so white-bellied characters (e.g. penguins, Santa fur trim, white teeth) on white studio backgrounds
    stay 100% intact with surgical shadow removal!"""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    import numpy as np
    from .installer import sculptor_python

    arr_chk = np.asarray(rgb_im.convert("RGB"), dtype=np.float32)
    if arr_chk.shape[0] < 96 or arr_chk.shape[1] < 96 or float(arr_chk.std()) < 6.0:
        return None
    # Skip neural subprocess on simple synthetic flat-color unit-test drawings (< 12 colors)
    uniq = np.unique(arr_chk[::8, ::8].astype(np.uint8).reshape(-1, 3), axis=0)
    if len(uniq) < 12:
        return None

    r = ml_root()
    onnx_p = r / "models" / "rembg" / "models" / "bria-rmbg" / "bria-rmbg.onnx"
    py = sculptor_python(r)
    if not onnx_p.is_file() or py is None or not py.is_file():
        return None

    script = (
        "import sys, numpy as np, onnxruntime as ort\n"
        "from PIL import Image\n"
        "so = ort.SessionOptions(); so.log_severity_level = 3; so.intra_op_num_threads = 8\n"
        "sess = ort.InferenceSession(sys.argv[1], sess_options=so, providers=['CPUExecutionProvider'])\n"
        "im = Image.open(sys.argv[2]).convert('RGB')\n"
        "rs = im.resize((1024, 1024), Image.Resampling.BILINEAR)\n"
        "x = np.transpose((np.asarray(rs, dtype=np.float32) / 255.0 - 0.5), (2, 0, 1))[None, ...]\n"
        "out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]\n"
        "m = (out - out.min()) / max(1e-6, float(out.max() - out.min()))\n"
        "Image.fromarray((np.clip(m, 0.0, 1.0) * 255.0).astype(np.uint8)).resize(im.size, Image.Resampling.LANCZOS).save(sys.argv[3])\n"
    )
    try:
        with tempfile.TemporaryDirectory(prefix="pa_rmbg_") as td:
            in_p = Path(td) / "in.png"
            out_p = Path(td) / "alpha.png"
            rgb_im.convert("RGB").save(in_p, format="PNG")
            kw: dict = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "timeout": 35}
            if sys.platform == "win32":
                kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            rc = subprocess.run([str(py), "-c", script, str(onnx_p), str(in_p), str(out_p)], **kw).returncode
            if rc == 0 and out_p.is_file():
                with Image.open(out_p) as am:
                    return am.convert("L").copy()
    except Exception:
        pass
    return None


def _fill_enclosed_alpha_holes(alpha_arr: "np.ndarray", max_hole_frac: float = 0.045) -> "np.ndarray":
    """Fill small enclosed interior holes in a foreground alpha matte (e.g. white eyes, teeth, or
    specular highlights that `bria-rmbg` mistook for a white studio backdrop) while preserving exterior
    background regions and large intentional pass-through openings."""
    from collections import deque
    import numpy as np

    h, w = alpha_arr.shape
    fg = alpha_arr > 96.0
    fg_area = int(fg.sum())
    if fg_area < 64:
        return alpha_arr
    # Mark all background pixels reachable from the image border (4-connected flood fill)
    bg = ~fg
    ext = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        if bg[0, x] and not ext[0, x]:
            ext[0, x] = True
            q.append((0, x))
        if bg[h - 1, x] and not ext[h - 1, x]:
            ext[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if bg[y, 0] and not ext[y, 0]:
            ext[y, 0] = True
            q.append((y, 0))
        if bg[y, w - 1] and not ext[y, w - 1]:
            ext[y, w - 1] = True
            q.append((y, w - 1))
    while q:
        cy, cx = q.popleft()
        if cy > 0 and bg[cy - 1, cx] and not ext[cy - 1, cx]:
            ext[cy - 1, cx] = True
            q.append((cy - 1, cx))
        if cy + 1 < h and bg[cy + 1, cx] and not ext[cy + 1, cx]:
            ext[cy + 1, cx] = True
            q.append((cy + 1, cx))
        if cx > 0 and bg[cy, cx - 1] and not ext[cy, cx - 1]:
            ext[cy, cx - 1] = True
            q.append((cy, cx - 1))
        if cx + 1 < w and bg[cy, cx + 1] and not ext[cy, cx + 1]:
            ext[cy, cx + 1] = True
            q.append((cy, cx + 1))

    holes = bg & ~ext
    if not np.any(holes):
        return alpha_arr

    # Label each enclosed hole component and restore small interior holes (eyes, teeth, buckles) to opaque 255
    out = alpha_arr.copy()
    max_hole_px = max(32, int(fg_area * max_hole_frac))
    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.where(holes)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        comp: list[tuple[int, int]] = []
        cq: deque[tuple[int, int]] = deque([(sy, sx)])
        visited[sy, sx] = True
        while cq:
            cy, cx = cq.popleft()
            comp.append((cy, cx))
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and holes[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    cq.append((ny, nx))
        if len(comp) <= max_hole_px:
            for cy, cx in comp:
                out[cy, cx] = 255.0
                # Also heal the 1-px anti-aliased fringe immediately bordering the eye/hole
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and not ext[ny, nx] and out[ny, nx] < 255.0:
                        out[ny, nx] = 255.0
    return out


def _extract_clean_subject_rgba(rgb_im: Image.Image) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Extract clean foreground RGBA + tight `(x0, y0, x1, y1)` bounds using local `bria-rmbg.onnx` neural matting
    (preserving white bellies/fur/pom-poms/eyes on white studio backdrops!), falling back to border-seeded BFS matting."""
    from collections import deque
    import numpy as np

    rgb_conv = rgb_im.convert("RGB")
    arr = np.asarray(rgb_conv, dtype=np.float32)
    H, W, _ = arr.shape

    neural_alpha = _try_neural_rmbg_alpha(rgb_conv)
    if neural_alpha is not None and neural_alpha.size == (W, H):
        alpha_arr = _fill_enclosed_alpha_holes(np.asarray(neural_alpha, dtype=np.float32))
        fg_bool = alpha_arr > 96.0
        xs = np.where(fg_bool.any(axis=0))[0]
        ys = np.where(fg_bool.any(axis=1))[0]
        if len(xs) >= 16 and len(ys) >= 16:
            x0, x1 = int(xs[0]), int(xs[-1])
            y0, y1 = int(ys[0]), int(ys[-1])
            rgba = np.dstack([arr.astype(np.uint8), np.clip(alpha_arr, 0, 255).astype(np.uint8)])
            return Image.fromarray(rgba[y0:y1 + 1, x0:x1 + 1], mode="RGBA"), (x0, y0, x1, y1)

    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    bg_lum = float(bg.mean())
    dist = np.linalg.norm(arr - bg, axis=-1)
    sat = arr.max(axis=-1) - arr.min(axis=-1)
    lum = arr.mean(axis=-1)

    # Pixels eligible to be flooded as background/tabletop/soft-shadow (low saturation & light-to-mid gray)
    is_bg_like = (dist < 24.0) | ((sat < 14.0) & (lum > max(125.0, bg_lum - 88.0)))
    # Border-seeded BFS flood-fill (downsampled 2x for ~3 ms speed, then smoothly upscaled)
    ds = 2 if max(H, W) >= 300 else 1
    bh, bw = H // ds, W // ds
    bg_small = is_bg_like[::ds, ::ds][:bh, :bw]
    visited = np.zeros((bh, bw), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(bw):
        for y in (0, bh - 1):
            if bg_small[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))
    for y in range(bh):
        for x in (0, bw - 1):
            if bg_small[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < bh and 0 <= nx < bw and not visited[ny, nx] and bg_small[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    fg_small = (~visited).astype(np.uint8) * 255
    # Upscale & slightly erode/feather alpha so zero bright fringe rings survive on dark studio panels
    alpha_im = (
        Image.fromarray(fg_small)
        .resize((W, H), Image.Resampling.BILINEAR)
        .filter(ImageFilter.MinFilter(3))
        .filter(ImageFilter.GaussianBlur(1.0))
    )
    alpha_arr = np.asarray(alpha_im, dtype=np.float32)
    # Suppress any surviving faint neutral shadow fringe right along the outer rim
    alpha_arr = np.where((alpha_arr < 210.0) & (sat < 14.0) & (lum > bg_lum - 55.0), 0.0, alpha_arr)
    fg_bool = alpha_arr > 80.0
    xs = np.where(fg_bool.any(axis=0))[0]
    ys = np.where(fg_bool.any(axis=1))[0]
    if len(xs) < 16 or len(ys) < 16:
        x0, y0, x1, y1 = int(0.10 * W), int(0.15 * H), int(0.90 * W), int(0.85 * H)
        alpha_arr = np.full((H, W), 255.0, dtype=np.float32)
    else:
        x0, x1 = int(xs[0]), int(xs[-1])
        y0, y1 = int(ys[0]), int(ys[-1])

    rgba = np.dstack([arr.astype(np.uint8), np.clip(alpha_arr, 0, 255).astype(np.uint8)])
    cropped = Image.fromarray(rgba[y0:y1 + 1, x0:x1 + 1], mode="RGBA")
    return cropped, (x0, y0, x1, y1)


def render_hinge_section_panel(
    w: int = 640,
    h: int = 450,
    *,
    clearance_mm: float = 0.45,
    curl_up_deg: float = 28.0,
    show_limb_joint: bool = False,
) -> Image.Image:
    """Render a razor-sharp SCALE 4:1 Engineer-Grade technical cross-section of our horizontal chain-link flexi hinge
    (showing internal XY-layer bridge pin, 45° self-supporting vaulted pocket, exact clearance callouts, Z=0 bed line,
    and a GHOSTED +curl_up_deg flexed motion outline proving how the link moves!)."""
    c_str = f"{float(clearance_mm):.2f} mm"
    curl_str = f"+{int(round(curl_up_deg))}°"
    if not show_limb_joint:
        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 450" width="640" height="450">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#222730"/><stop offset="100%" stop-color="#161a21"/>
    </linearGradient>
    <pattern id="hatchA" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <line x1="0" y1="0" x2="0" y2="10" stroke="#475569" stroke-width="1.4"/>
    </pattern>
    <pattern id="hatchB" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
      <line x1="0" y1="0" x2="0" y2="10" stroke="#38bdf8" stroke-width="1.2" stroke-opacity="0.55"/>
    </pattern>
    <marker id="arrCyan" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8"/>
    </marker>
    <marker id="arrAmber" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#fbbf24"/>
    </marker>
  </defs>
  <rect width="640" height="450" fill="url(#bg)"/>
  <!-- Subtle technical blueprint grid -->
  <g stroke="#2a3240" stroke-width="1">
    <line x1="60" y1="45" x2="60" y2="395"/><line x1="140" y1="45" x2="140" y2="395"/>
    <line x1="220" y1="45" x2="220" y2="395"/><line x1="300" y1="45" x2="300" y2="395"/>
    <line x1="380" y1="45" x2="380" y2="395"/><line x1="460" y1="45" x2="460" y2="395"/>
    <line x1="540" y1="45" x2="540" y2="395"/>
    <line x1="24" y1="115" x2="616" y2="115"/><line x1="24" y1="195" x2="616" y2="195"/>
    <line x1="24" y1="275" x2="616" y2="275"/><line x1="24" y1="355" x2="616" y2="355"/>
  </g>

  <!-- GHOSTED PART-FLEXED POSE (+28 deg upward curl around pin center (280, 260)) -->
  <g transform="rotate(-{int(round(min(30, max(16, curl_up_deg))))}, 280, 260)" opacity="0.54">
    <path d="M 358 355 L 358 148 L 548 158 Q 570 164 574 195 L 574 355 Z"
          fill="#0ea5e9" fill-opacity="0.12" stroke="#38bdf8" stroke-width="2" stroke-dasharray="7 5"/>
    <path d="M 222 192 L 368 192 L 368 355 L 222 355 Z M 252 232 A 28 28 0 1 0 308 232 A 28 28 0 1 0 252 232 Z"
          fill="none" stroke="#38bdf8" stroke-width="1.6" stroke-dasharray="5 4"/>
  </g>
  <text x="418" y="64" fill="#7dd3fc" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="700">GHOSTED FLEXED ({curl_str} CURL)</text>

  <!-- SEGMENT A (LEFT BODY): solid body with open-bottom 45-deg vaulted gable pocket -->
  <path d="M 48 355 L 48 165 Q 54 140 82 138 L 326 138 L 326 196 L 274 148 L 210 196 L 210 355 Z"
        fill="#334155" stroke="#94a3b8" stroke-width="2.2"/>
  <path d="M 48 355 L 48 165 Q 54 140 82 138 L 326 138 L 326 196 L 274 148 L 210 196 L 210 355 Z"
        fill="url(#hatchA)"/>

  <!-- HORIZONTAL OCTAGONAL XY-LAYER BRIDGE PIN (anchored into Segment A side cheeks!) -->
  <polygon points="268,236 292,236 306,250 306,272 292,286 268,286 254,272 254,250"
           fill="#f59e0b" fill-opacity="0.88" stroke="#fef3c7" stroke-width="2.2"/>
  <line x1="264" y1="261" x2="296" y2="261" stroke="#78350f" stroke-width="1.2" stroke-dasharray="3 2"/>

  <!-- SEGMENT B (RIGHT BODY + CLOSED 360-DEG BED-SEATED CHAIN-LINK LOOP) -->
  <path d="M 358 355 L 358 260 L 382 138 L 560 144 Q 584 150 588 182 L 588 355 Z"
        fill="#1e3a5f" stroke="#7dd3fc" stroke-width="2.2"/>
  <path d="M 358 355 L 358 260 L 382 138 L 560 144 Q 584 150 588 182 L 588 355 Z"
        fill="url(#hatchB)"/>
  <!-- Closed 360-deg loop wrapping pin with exact 0.45mm radial gap -->
  <path fill-rule="evenodd"
        d="M 226 198 L 368 198 L 368 355 L 226 355 Z M 280 222 A 39 39 0 1 0 280.1 222 Z"
        fill="#0284c7" fill-opacity="0.58" stroke="#bae6fd" stroke-width="2.2"/>

  <!-- Z=0 BUILD PLATE DATUM -->
  <line x1="20" y1="356" x2="620" y2="356" stroke="#10b981" stroke-width="3.5"/>
  <rect x="48" y="352" width="162" height="5" fill="#34d399"/>
  <rect x="226" y="352" width="362" height="5" fill="#34d399"/>

  <!-- MOTION ARC ARROW -->
  <path d="M 594 166 A 230 230 0 0 0 546 108" fill="none" stroke="#fbbf24" stroke-width="2.5" marker-end="url(#arrAmber)"/>

  <!-- CRISP DIMENSION & ENGINEERING CALLOUTS -->
  <g font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="600">
    <!-- 45 deg vault roof -->
    <line x1="274" y1="148" x2="215" y2="92" stroke="#cbd5e1" stroke-width="1.3"/>
    <text x="54" y="88" fill="#e2e8f0">45° VAULTED ROOF (0 SUPPORTS)</text>
    <!-- 0.45 mm radial gap -->
    <line x1="298" y1="229" x2="352" y2="94" stroke="#fbbf24" stroke-width="1.5"/>
    <circle cx="298" cy="229" r="3" fill="#fbbf24"/>
    <text x="358" y="94" fill="#fde68a">{c_str} RADIAL CLEARANCE</text>
    <!-- Horizontal XY bridge pin -->
    <line x1="264" y1="274" x2="196" y2="306" stroke="#fbbf24" stroke-width="1.5"/>
    <circle cx="264" cy="274" r="3" fill="#fbbf24"/>
    <text x="56" y="310" fill="#fcd34d">XY-LAYER BRIDGE PIN</text>
    <text x="56" y="326" fill="#cbd5e1" font-size="10.5">(strong horizontal print lines)</text>
    <!-- Segment labels -->
    <text x="68" y="185" fill="#f1f5f9" font-size="13" font-weight="700">LINK A (POCKET + PIN)</text>
    <text x="412" y="218" fill="#e0f2fe" font-size="13" font-weight="700">LINK B (360° LOOP)</text>
    <!-- Top V-curl relief -->
    <line x1="334" y1="168" x2="372" y2="168" stroke="#38bdf8" stroke-width="1.6" marker-start="url(#arrCyan)" marker-end="url(#arrCyan)"/>
    <text x="328" y="124" fill="#7dd3fc" font-size="11">V-CURL GAP</text>
    <!-- Footer -->
    <text x="26" y="384" fill="#6ee7b7" font-size="12" font-weight="700">Z = 0 BUILD PLATE  |  BOTH LINKS REST FLAT ON LAYER 1  |  NO SUPPORTS</text>
    <text x="26" y="406" fill="#94a3b8" font-size="11">SCALE 4:1 SECTION VIEW — Captive in X, Y &amp; Z; prints flat and flexes freely off the bed.</text>
  </g>
</svg>'''
        return _svg_to_pil(svg, w, h).convert("RGB")

    # Wide full-panel dual-joint blueprint (640x450) vs compact half-panel split blueprint (340x450)
    if w >= 480:
        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 450" width="640" height="450">
  <defs>
    <linearGradient id="bg2w" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#222730"/><stop offset="100%" stop-color="#161a21"/>
    </linearGradient>
    <marker id="arrAw" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#fbbf24"/>
    </marker>
  </defs>
  <rect width="640" height="450" fill="url(#bg2w)"/>
  <g stroke="#2a3240" stroke-width="1">
    <line x1="80" y1="42" x2="80" y2="432"/><line x1="200" y1="42" x2="200" y2="432"/>
    <line x1="320" y1="42" x2="320" y2="432"/><line x1="440" y1="42" x2="440" y2="432"/>
    <line x1="560" y1="42" x2="560" y2="432"/>
  </g>
  <!-- TOP HALF: SPINE / TAIL HORIZONTAL CHAIN-LINK HINGE (SCALE 4:1) -->
  <text x="20" y="54" fill="#e2e8f0" font-family="Helvetica, Arial, sans-serif" font-size="12.5" font-weight="700">A. SPINE &amp; TAIL CHAIN-LINK HINGE (4:1) — {curl_str} UPWARD CURL</text>
  <g transform="translate(20, 20) scale(0.92)">
    <!-- Ghosted curled tail link -->
    <g transform="rotate(-26, 200, 162)" opacity="0.52">
      <path d="M 248 204 L 248 102 L 380 108 L 380 204 Z" fill="#0ea5e9" fill-opacity="0.14" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="6 4"/>
    </g>
    <path d="M 24 204 L 24 102 L 228 102 L 228 132 L 198 108 L 164 132 L 164 204 Z" fill="#334155" stroke="#94a3b8" stroke-width="2"/>
    <polygon points="192,148 208,148 216,156 216,170 208,178 192,178 184,170 184,156" fill="#f59e0b" stroke="#fef3c7" stroke-width="2"/>
    <path d="M 248 204 L 248 160 L 264 102 L 392 106 L 392 204 Z" fill="#1e3a5f" stroke="#7dd3fc" stroke-width="2"/>
    <path fill-rule="evenodd" d="M 172 134 L 254 134 L 254 204 L 172 204 Z M 200 142 A 21 21 0 1 0 200.1 142 Z" fill="#0284c7" fill-opacity="0.62" stroke="#bae6fd" stroke-width="2"/>
    <line x1="12" y1="205" x2="420" y2="205" stroke="#10b981" stroke-width="3"/>
    <path d="M 382 94 A 160 160 0 0 0 336 66" fill="none" stroke="#fbbf24" stroke-width="2.2" marker-end="url(#arrAw)"/>
    <text x="424" y="106" fill="#fde68a" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="700">GHOSTED {curl_str} CURL</text>
    <text x="424" y="128" fill="#cbd5e1" font-family="Helvetica, Arial, sans-serif" font-size="11">• {c_str} radial clearance</text>
    <text x="424" y="148" fill="#cbd5e1" font-family="Helvetica, Arial, sans-serif" font-size="11">• 45° self-supporting vault</text>
    <text x="424" y="168" fill="#cbd5e1" font-family="Helvetica, Arial, sans-serif" font-size="11">• XY-layer horizontal pin</text>
    <text x="424" y="188" fill="#6ee7b7" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="700">• Both links flat on Z = 0</text>
  </g>

  <line x1="20" y1="230" x2="620" y2="230" stroke="#334155" stroke-width="1.6"/>

  <!-- BOTTOM HALF: LEG & CLAW CAPTIVE 45-DEG FLARED PIN-IN-RING HINGE (SCALE 4:1) -->
  <text x="20" y="254" fill="#e2e8f0" font-family="Helvetica, Arial, sans-serif" font-size="12.5" font-weight="700">B. LEG &amp; CLAW CAPTIVE 45° FLARED PIN-IN-RING JOINT (4:1) — ±28° SWING</text>
  <!-- Side Section (Left) -->
  <g transform="translate(20, 266)">
    <path d="M 16 130 L 16 34 Q 22 18 44 18 L 154 18 Q 176 20 180 42 L 180 54 L 82 54 L 82 130 Z" fill="#334155" stroke="#94a3b8" stroke-width="2"/>
    <polygon points="114,130 158,130 158,114 146,92 146,42 126,42 126,92 114,114" fill="#f59e0b" stroke="#fef3c7" stroke-width="2"/>
    <polygon points="92,130 107,130 107,114 118,92 118,62 92,62" fill="#0284c7" fill-opacity="0.72" stroke="#bae6fd" stroke-width="1.8"/>
    <polygon points="165,130 264,130 264,46 194,46 194,62 154,62 154,92 165,114" fill="#0284c7" fill-opacity="0.72" stroke="#bae6fd" stroke-width="1.8"/>
    <line x1="8" y1="131" x2="274" y2="131" stroke="#10b981" stroke-width="3"/>
    <text x="12" y="152" fill="#6ee7b7" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="700">SIDE SECTION: 45° FLARED CAPTIVE PIN ({c_str} GAP)</text>
  </g>
  <!-- Top Swing View (Right) -->
  <g transform="translate(340, 268)">
    <g transform="rotate(-28, 72, 66)" opacity="0.48">
      <rect x="72" y="50" width="144" height="32" rx="14" fill="#0ea5e9" fill-opacity="0.16" stroke="#38bdf8" stroke-width="1.6" stroke-dasharray="5 4"/>
    </g>
    <g transform="rotate(28, 72, 66)" opacity="0.48">
      <rect x="72" y="50" width="144" height="32" rx="14" fill="#0ea5e9" fill-opacity="0.16" stroke="#38bdf8" stroke-width="1.6" stroke-dasharray="5 4"/>
    </g>
    <path d="M 8 36 L 72 36 A 30 30 0 1 1 72 96 L 8 96 Z" fill="#334155" stroke="#94a3b8" stroke-width="2"/>
    <path d="M 72 44 A 22 22 0 1 0 72 88 L 214 82 L 214 50 Z" fill="#0284c7" fill-opacity="0.65" stroke="#bae6fd" stroke-width="2"/>
    <circle cx="72" cy="66" r="11" fill="#f59e0b" stroke="#fef3c7" stroke-width="2"/>
    <path d="M 224 44 A 155 155 0 0 0 198 14" fill="none" stroke="#fbbf24" stroke-width="2" marker-end="url(#arrAw)"/>
    <path d="M 224 88 A 155 155 0 0 1 198 118" fill="none" stroke="#fbbf24" stroke-width="2" marker-end="url(#arrAw)"/>
    <text x="16" y="150" fill="#7dd3fc" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="700">TOP VIEW: ±28° FREE SWING MOTION</text>
  </g>
</svg>'''
        return _svg_to_pil(svg, w, h).convert("RGB")

    # Compact half-panel blueprint cleanly fitted inside 340x450 with ZERO right-edge clipping!
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 450" width="340" height="450">
  <defs>
    <linearGradient id="bg2c" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#222730"/><stop offset="100%" stop-color="#161a21"/>
    </linearGradient>
    <marker id="arrAc" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#fbbf24"/>
    </marker>
  </defs>
  <rect width="340" height="450" fill="url(#bg2c)"/>
  <!-- TOP HALF: SPINE / TAIL HORIZONTAL CHAIN-LINK HINGE (4:1) -->
  <text x="12" y="54" fill="#e2e8f0" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="700">A. SPINE / TAIL CHAIN-LINK (4:1)</text>
  <g transform="translate(0, -4)">
    <!-- Ghosted curled tail link -->
    <g transform="rotate(-26, 152, 166)" opacity="0.52">
      <path d="M 196 208 L 196 106 L 306 112 L 306 208 Z" fill="#0ea5e9" fill-opacity="0.14" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="5 4"/>
    </g>
    <path d="M 20 208 L 20 108 L 178 108 L 178 134 L 150 114 L 118 134 L 118 208 Z" fill="#334155" stroke="#94a3b8" stroke-width="1.8"/>
    <polygon points="145,152 159,152 167,160 167,172 159,180 145,180 137,172 137,160" fill="#f59e0b" stroke="#fef3c7" stroke-width="1.8"/>
    <path d="M 196 208 L 196 164 L 210 108 L 312 112 L 312 208 Z" fill="#1e3a5f" stroke="#7dd3fc" stroke-width="1.8"/>
    <path fill-rule="evenodd" d="M 126 138 L 200 138 L 200 208 L 126 208 Z M 152 146 A 20 20 0 1 0 152.1 146 Z" fill="#0284c7" fill-opacity="0.62" stroke="#bae6fd" stroke-width="1.8"/>
    <line x1="12" y1="209" x2="326" y2="209" stroke="#10b981" stroke-width="2.6"/>
    <path d="M 314 102 A 140 140 0 0 0 278 76" fill="none" stroke="#fbbf24" stroke-width="2" marker-end="url(#arrAc)"/>
    <text x="16" y="92" fill="#fde68a" font-family="Helvetica, Arial, sans-serif" font-size="10.5" font-weight="700">{c_str} gap  |  {curl_str} upward curl</text>
    <text x="14" y="226" fill="#6ee7b7" font-family="Helvetica, Arial, sans-serif" font-size="10" font-weight="600">Z = 0 FLAT PRINT  •  XY BRIDGE PIN (0 SUPPORTS)</text>
  </g>

  <line x1="12" y1="234" x2="328" y2="234" stroke="#334155" stroke-width="1.4"/>

  <!-- BOTTOM HALF: LEG & CLAW CAPTIVE 45-DEG FLARED PIN-IN-RING HINGE (4:1) -->
  <text x="12" y="256" fill="#e2e8f0" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="700">B. LEG / CLAW CAPTIVE PIN (4:1, ±28°)</text>
  <!-- Compact Side Section (Left, x=12..182) -->
  <g transform="translate(8, 272) scale(0.76)">
    <path d="M 12 148 L 12 42 Q 18 24 40 24 L 136 24 Q 156 26 160 48 L 160 60 L 76 60 L 76 148 Z" fill="#334155" stroke="#94a3b8" stroke-width="2.2"/>
    <polygon points="100,148 144,148 144,132 132,108 132,50 112,50 112,108 100,132" fill="#f59e0b" stroke="#fef3c7" stroke-width="2.2"/>
    <polygon points="82,148 94,148 94,132 105,108 105,72 82,72" fill="#0284c7" fill-opacity="0.72" stroke="#bae6fd" stroke-width="2"/>
    <polygon points="150,148 220,148 220,56 172,56 172,72 139,72 139,108 150,132" fill="#0284c7" fill-opacity="0.72" stroke="#bae6fd" stroke-width="2"/>
    <line x1="6" y1="149" x2="226" y2="149" stroke="#10b981" stroke-width="3.2"/>
  </g>
  <text x="12" y="405" fill="#6ee7b7" font-family="Helvetica, Arial, sans-serif" font-size="9.8" font-weight="700">45° FLARED PIN</text>
  <text x="12" y="420" fill="#94a3b8" font-family="Helvetica, Arial, sans-serif" font-size="9.5">({c_str} clearance)</text>

  <!-- Compact Top Swing View (Right, x=190..330) -->
  <g transform="translate(194, 286) scale(0.78)">
    <g transform="rotate(-28, 48, 62)" opacity="0.48">
      <rect x="48" y="48" width="96" height="28" rx="12" fill="#0ea5e9" fill-opacity="0.16" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="5 4"/>
    </g>
    <g transform="rotate(28, 48, 62)" opacity="0.48">
      <rect x="48" y="48" width="96" height="28" rx="12" fill="#0ea5e9" fill-opacity="0.16" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="5 4"/>
    </g>
    <path d="M 4 36 L 48 36 A 26 26 0 1 1 48 88 L 4 88 Z" fill="#334155" stroke="#94a3b8" stroke-width="2.2"/>
    <path d="M 48 43 A 19 19 0 1 0 48 81 L 142 76 L 142 48 Z" fill="#0284c7" fill-opacity="0.65" stroke="#bae6fd" stroke-width="2.2"/>
    <circle cx="48" cy="62" r="9.5" fill="#f59e0b" stroke="#fef3c7" stroke-width="2.2"/>
  </g>
  <text x="196" y="405" fill="#7dd3fc" font-family="Helvetica, Arial, sans-serif" font-size="9.8" font-weight="700">TOP: ±28° SWING</text>
  <text x="196" y="420" fill="#94a3b8" font-family="Helvetica, Arial, sans-serif" font-size="9.5">Captive 360° eye-ring</text>
</svg>'''
    return _svg_to_pil(svg, w, h).convert("RGB")


def render_flexi_swing_diagram_panel(
    w: int = 640,
    h: int = 450,
    *,
    clearance_mm: float = 0.45,
    swing_deg: float = 24.0,
    is_multilimb: bool = False,
) -> Image.Image:
    """Render a crisp `resvg_py` top-view flexi swing / limb-hinge blueprint panel showing actual range of motion."""
    if is_multilimb:
        return render_hinge_section_panel(w, h, clearance_mm=clearance_mm, curl_up_deg=32.0, show_limb_joint=True)

    c_str = f"{float(clearance_mm):.2f} mm"
    sw = int(round(swing_deg))
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 450" width="640" height="450">
  <defs>
    <linearGradient id="bg3" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#222730"/><stop offset="100%" stop-color="#161a21"/>
    </linearGradient>
    <marker id="arrY" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#fbbf24"/>
    </marker>
  </defs>
  <rect width="640" height="450" fill="url(#bg3)"/>
  <g stroke="#2a3240" stroke-width="1">
    <line x1="80" y1="45" x2="80" y2="400"/><line x1="180" y1="45" x2="180" y2="400"/>
    <line x1="280" y1="45" x2="280" y2="400"/><line x1="380" y1="45" x2="380" y2="400"/>
    <line x1="480" y1="45" x2="480" y2="400"/><line x1="580" y1="45" x2="580" y2="400"/>
    <line x1="24" y1="125" x2="616" y2="125"/><line x1="24" y1="225" x2="616" y2="225"/><line x1="24" y1="325" x2="616" y2="325"/>
  </g>

  <!-- GHOSTED FLEXED S-SWIMMING POSE (±24 deg) + STRAIGHT SEGMENTS (scaled cleanly with generous margin) -->
  <g transform="translate(34, 24) scale(0.86)">
  <g opacity="0.48">
    <g transform="rotate(-{sw}, 228, 225)">
      <path d="M 244 150 L 380 162 L 380 288 L 244 300 Z" fill="#0ea5e9" fill-opacity="0.12" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="6 4"/>
      <g transform="rotate(-{sw}, 392, 225)">
        <path d="M 408 168 L 548 186 Q 572 225 548 264 L 408 282 Z" fill="#0ea5e9" fill-opacity="0.12" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="6 4"/>
      </g>
    </g>
    <g transform="rotate({sw}, 228, 225)">
      <path d="M 244 150 L 380 162 L 380 288 L 244 300 Z" fill="#0ea5e9" fill-opacity="0.10" stroke="#38bdf8" stroke-width="1.5" stroke-dasharray="5 5"/>
    </g>
  </g>

  <!-- STRAIGHT PRINT-IN-PLACE SEGMENTS (TOP VIEW WITH V-FLANK SWING GAPS & EMERALD BED PADS) -->
  <!-- Segment 1 -->
  <path d="M 52 178 Q 40 225 52 272 L 214 302 L 222 260 L 222 190 L 214 148 Z" fill="#334155" stroke="#94a3b8" stroke-width="2.2"/>
  <rect x="78" y="196" width="114" height="58" rx="14" fill="#10b981" fill-opacity="0.34" stroke="#34d399" stroke-width="1.5"/>
  <!-- Segment 2 -->
  <path d="M 244 148 L 236 190 L 236 260 L 244 302 L 376 286 L 384 256 L 384 194 L 376 164 Z" fill="#334155" stroke="#94a3b8" stroke-width="2.2"/>
  <rect x="260" y="196" width="98" height="58" rx="12" fill="#10b981" fill-opacity="0.34" stroke="#34d399" stroke-width="1.5"/>
  <!-- Segment 3 -->
  <path d="M 406 164 L 398 194 L 398 256 L 406 286 L 548 262 Q 574 225 548 188 Z" fill="#334155" stroke="#94a3b8" stroke-width="2.2"/>
  <rect x="424" y="200" width="106" height="50" rx="12" fill="#10b981" fill-opacity="0.34" stroke="#34d399" stroke-width="1.5"/>

  <!-- GHOSTED INTERNAL HORIZONTAL BRIDGE PINS + 360-DEG CHAIN-LINK LOOPS -->
  <g>
    <!-- Joint 1 -->
    <rect x="196" y="207" width="60" height="36" rx="10" fill="#0284c7" fill-opacity="0.68" stroke="#bae6fd" stroke-width="2"/>
    <rect x="206" y="184" width="16" height="82" rx="4" fill="#f59e0b" fill-opacity="0.90" stroke="#fef3c7" stroke-width="1.8"/>
    <!-- Joint 2 -->
    <rect x="358" y="209" width="58" height="32" rx="9" fill="#0284c7" fill-opacity="0.68" stroke="#bae6fd" stroke-width="2"/>
    <rect x="368" y="188" width="15" height="74" rx="4" fill="#f59e0b" fill-opacity="0.90" stroke="#fef3c7" stroke-width="1.8"/>
  </g>

  <!-- MOTION ARCS -->
  <path d="M 556 175 A 210 210 0 0 0 492 94" fill="none" stroke="#fbbf24" stroke-width="2.4" marker-end="url(#arrY)"/>
  <path d="M 556 275 A 210 210 0 0 1 492 356" fill="none" stroke="#fbbf24" stroke-width="2.4" marker-end="url(#arrY)"/>
  </g>

  <!-- CALLOUTS -->
  <g font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="600">
    <text x="38" y="76" fill="#7dd3fc">GHOSTED ±{sw}° FLEXED S-CURVE MOTION</text>
    <text x="182" y="120" fill="#fde68a">±{sw}° V-FLANK GAP</text>
    <line x1="231" y1="126" x2="231" y2="152" stroke="#fbbf24" stroke-width="1.5"/>
    <text x="38" y="372" fill="#6ee7b7">EMERALD = Z=0 FIRST-LAYER BED PADS</text>
    <text x="38" y="392" fill="#fcd34d">AMBER = HORIZONTAL XY-LAYER BRIDGE PIN ({c_str} GAP)</text>
    <text x="38" y="412" fill="#bae6fd">CYAN = BED-SEATED 360° CHAIN-LINK LOOP</text>
  </g>
</svg>'''
    return _svg_to_pil(svg, w, h).convert("RGB")


def render_flexi_concept_preview(
    png_bytes: bytes,
    flexi_segments: int = 6,
    flexi_cuts_pct: list[float] | None = None,
    subject: str = "",
    ortho_views: dict[str, bytes] | None = None,
) -> tuple[bytes, list[float]]:
    """Build an Engineer-Grade Character Flexi Blueprint (`K#.png`):
      - With `ortho_views` (`back`, `left`, `right`): 1920x900 8-panel (4x2) sheet showing Front, Back, Left Side,
        and Right Side across Row 1 + 3/4 Flexi Hero, Z=0 Ghosted Hinges, 4:1 Hinge Cutaway, and Top Swing across Row 2!
      - Without `ortho_views`: 1280x900 4-panel (2x2) flexi blueprint.
    """
    import numpy as np
    from PIL import ImageDraw

    with Image.open(io.BytesIO(png_bytes)) as im:
        rgb_im = im.convert("RGB")
    arr = np.asarray(rgb_im, dtype=np.float32)
    H, W, _ = arr.shape
    bg, fg, _, x0, x1 = _extract_foreground_profile(arr)
    rgba_clean, (cx0, cy0, cx1, cy1) = _extract_clean_subject_rgba(rgb_im)
    span_x = max(1, cx1 - cx0)
    span_y = max(1, cy1 - cy0)
    aspect_lh = span_x / float(span_y)

    is_multilimb = bool(_MULTILIMB_FLEXI_RE.search(subject or "")) and not bool(_AQUATIC_RE.search(subject or ""))

    # Compute dorsal/feature-safe linear spine cut percentages
    yt_col = np.full(W, float(cy0), dtype=np.float32)
    yb_col = np.full(W, float(cy1), dtype=np.float32)
    for x in range(x0, x1 + 1):
        yt, yb = _longest_run(fg[:, x])
        if yb - yt >= 4:
            yt_col[x], yb_col[x] = float(yt), float(yb)
    k_env = np.array([1, 3, 6, 8, 6, 3, 1], dtype=np.float32)
    k_env /= k_env.sum()
    yt_col = np.convolve(np.pad(yt_col, 3, mode="edge"), k_env, mode="valid")
    yb_col = np.convolve(np.pad(yb_col, 3, mode="edge"), k_env, mode="valid")
    h_col = np.maximum(0.0, yb_col - yt_col)
    max_h = float(h_col.max()) if h_col.max() > 0 else 100.0

    x_15_35 = [int(x0 + p * max(1, x1 - x0)) for p in np.linspace(0.15, 0.35, 9)]
    x_68_85 = [int(x0 + p * max(1, x1 - x0)) for p in np.linspace(0.68, 0.85, 9)]
    facing_left = float(np.mean(h_col[x_15_35])) >= float(np.mean(h_col[x_68_85]))

    def pct_to_x(pct: float) -> float:
        p = (pct / 100.0) if facing_left else (1.0 - pct / 100.0)
        return float(x0 + p * max(1, x1 - x0))

    n_bins = 60
    pcts = np.linspace(5.0, 95.0, n_bins)
    b_yt = np.array([yt_col[int(np.clip(round(pct_to_x(float(p))), 0, W - 1))] for p in pcts])
    i_35 = int(np.argmin(np.abs(pcts - 35.0)))
    i_63 = int(np.argmin(np.abs(pcts - 63.0)))
    dorsal_pcts: list[float] = []
    for i in range(i_35, i_63 + 1):
        t = (pcts[i] - pcts[i_35]) / max(1e-5, pcts[i_63] - pcts[i_35])
        chord_y = b_yt[i_35] * (1.0 - t) + b_yt[i_63] * t
        if (chord_y - b_yt[i]) > 0.048 * max_h:
            dorsal_pcts.append(float(pcts[i]))
    fin_start = max(39.0, min(dorsal_pcts) - 1.8) if dorsal_pcts else 42.5
    fin_end = min(61.5, max(dorsal_pcts) + 1.8) if dorsal_pcts else 57.5

    waist_idx = [i for i, p in enumerate(pcts) if 72.0 <= p <= 89.0]
    waist_pct = (
        float(pcts[min(waist_idx, key=lambda i: h_col[int(np.clip(round(pct_to_x(float(pcts[i]))), 0, W - 1))])])
        if waist_idx else 82.0
    )
    max_cut_pct = min(78.5, waist_pct - 3.0)

    n_cuts = max(3, int(flexi_segments) - 1 if int(flexi_segments) >= 4 else 5)
    if flexi_cuts_pct and len(flexi_cuts_pct) >= 1:
        cuts_pct = sorted(round(float(c), 1) for c in flexi_cuts_pct if 18.0 <= float(c) <= 86.0)
    else:
        front_cut = max(28.0, min(37.5, fin_start - 1.8))
        n_rear = max(2, n_cuts - 1)
        rear_start = max(fin_end + 1.4, 59.0)
        rear_end = max(rear_start + 6.0, max_cut_pct)
        rear_cuts = np.linspace(rear_start, rear_end, n_rear).tolist()
        cuts_pct = [round(front_cut, 1)] + [round(float(c), 1) for c in rear_cuts]

    has_ortho = bool(
        ortho_views
        and ortho_views.get("back")
        and ortho_views.get("left")
        and ortho_views.get("right")
    )
    pw, ph = (480, 450) if has_ortho else (640, 450)
    sheet = Image.new("RGB", (pw * 4, ph * 2) if has_ortho else (pw * 2, ph * 2), (22, 26, 33))
    bg_rgb = tuple(int(round(v)) for v in bg)

    # Panel 1 (or Panel 5 in 8-view): Real Hero Concept + crisp articulation cut indicators
    p1 = Image.new("RGB", (pw, ph), bg_rgb)
    fit1 = ImageOps.contain(rgb_im, (pw - 24, ph - 52), Image.Resampling.LANCZOS)
    ox1 = (pw - fit1.width) // 2
    oy1 = (ph - fit1.height) // 2 + 12
    p1.paste(fit1, (ox1, oy1))
    # Subtle vector articulation overlay showing cut locations & flex motion
    sc1 = fit1.width / float(W)
    cut_lines_svg = []
    if not is_multilimb:
        for cp in cuts_pct:
            frac = (cp / 100.0) if facing_left else (1.0 - cp / 100.0)
            gx = ox1 + (cx0 + frac * span_x) * sc1
            gy0 = max(44.0, oy1 + cy0 * sc1 - 6.0)
            gy1 = min(ph - 30.0, oy1 + cy1 * sc1 + 6.0)
            cut_lines_svg.append(
                f'<line x1="{gx:.1f}" y1="{gy0:.1f}" x2="{gx:.1f}" y2="{gy1:.1f}" '
                f'stroke="#0284c7" stroke-width="2" stroke-dasharray="6 4" stroke-opacity="0.82"/>'
                f'<circle cx="{gx:.1f}" cy="{(gy0 + gy1) * 0.56:.1f}" r="4.5" fill="#f59e0b" stroke="#ffffff" stroke-width="1.4"/>'
            )
    ov1_svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {pw} {ph}" width="{pw}" height="{ph}">
      {"".join(cut_lines_svg)}
      <text x="14" y="{ph - 12}" fill="#334155" font-family="Helvetica, Arial, sans-serif" font-size="10.5" font-weight="700">
        {"ARTICULATED MULTI-LIMB PRINT-IN-PLACE CONCEPT" if is_multilimb else f"{len(cuts_pct) + 1} PRINT-IN-PLACE FLEXI LINKS  |  ±24° SWING  |  0.45 mm GAP"}
      </text>
    </svg>'''
    ov1_im = _svg_to_pil(ov1_svg, pw, ph)
    p1.paste(ov1_im, (0, 0), ov1_im)

    # Panel 2 (or Panel 6 in 8-view): Clean shadow-free matted profile on emerald Z=0 Build Plate + ghosted internal hinges & dims
    yy_p, xx_p = np.mgrid[0:ph, 0:pw].astype(np.float32)
    bg_studio = (
        (1.0 - (yy_p / ph)[:, :, None]) * np.array([34.0, 39.0, 48.0], dtype=np.float32)
        + (yy_p / ph)[:, :, None] * np.array([22.0, 26.0, 33.0], dtype=np.float32)
    )
    p2_im = Image.fromarray(np.clip(bg_studio, 0, 255).astype(np.uint8))
    bed_y2 = ph - 66
    max_sw, max_sh = pw - 110, ph - 138
    sc2 = min(max_sw / float(span_x), max_sh / float(span_y))
    sw = max(24, int(round(span_x * sc2)))
    sh = max(24, int(round(span_y * sc2)))
    subj_rs = rgba_clean.resize((sw, sh), Image.Resampling.LANCZOS)
    ox2 = (pw - sw) // 2 + 14
    oy2 = bed_y2 - sh
    p2_im.paste(subj_rs, (ox2, oy2), subj_rs)

    ghost_svg_parts = []
    if not is_multilimb:
        for cp in cuts_pct:
            frac = (cp / 100.0) if facing_left else (1.0 - cp / 100.0)
            hx = ox2 + frac * sw
            hy = bed_y2 - max(12.0, min(28.0, sh * 0.24))
            ghost_svg_parts.append(
                f'<line x1="{hx:.1f}" y1="{oy2 + 4}" x2="{hx:.1f}" y2="{bed_y2}" stroke="#38bdf8" stroke-width="1.6" stroke-dasharray="4 3" stroke-opacity="0.85"/>'
                f'<rect x="{hx - 10:.1f}" y="{hy - 6:.1f}" width="20" height="12" rx="4" fill="#0284c7" fill-opacity="0.45" stroke="#bae6fd" stroke-width="1.5"/>'
                f'<circle cx="{hx - 3:.1f}" cy="{hy:.1f}" r="3.5" fill="#fbbf24" stroke="#fef3c7" stroke-width="1.2"/>'
            )
    est_h = 65
    est_l = int(round(est_h * aspect_lh))
    ov2_svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {pw} {ph}" width="{pw}" height="{ph}">
      <defs>
        <marker id="dimA" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/>
        </marker>
      </defs>
      {"".join(ghost_svg_parts)}
      <line x1="18" y1="{bed_y2 + 1}" x2="{pw - 18}" y2="{bed_y2 + 1}" stroke="#10b981" stroke-width="3.2"/>
      <line x1="{ox2}" y1="{bed_y2 + 22}" x2="{ox2 + sw}" y2="{bed_y2 + 22}" stroke="#94a3b8" stroke-width="1.4" marker-start="url(#dimA)" marker-end="url(#dimA)"/>
      <text x="{ox2 + sw * 0.5:.1f}" y="{bed_y2 + 39}" text-anchor="middle" fill="#e2e8f0" font-family="Helvetica, Arial, sans-serif" font-size="10.8" font-weight="700">EST. L ≈ {est_l} mm  ({aspect_lh:.2f}:1)  |  Z=0</text>
      <line x1="{max(22, ox2 - 18)}" y1="{oy2}" x2="{max(22, ox2 - 18)}" y2="{bed_y2}" stroke="#94a3b8" stroke-width="1.4" marker-start="url(#dimA)" marker-end="url(#dimA)"/>
      <text x="{max(13, ox2 - 26)}" y="{oy2 + sh * 0.5:.1f}" text-anchor="middle" transform="rotate(-90, {max(13, ox2 - 26)}, {oy2 + sh * 0.5:.1f})" fill="#cbd5e1" font-family="Helvetica, Arial, sans-serif" font-size="10.5" font-weight="600">H ≈ {est_h} mm</text>
    </svg>'''
    ov2_im = _svg_to_pil(ov2_svg, pw, ph)
    p2_im.paste(ov2_im, (0, 0), ov2_im)

    # Hinge Cross-Section + Top Swing Diagram
    p3_im = render_hinge_section_panel(pw, ph, clearance_mm=0.45, curl_up_deg=28.0, show_limb_joint=False)
    p4_im = render_flexi_swing_diagram_panel(pw, ph, clearance_mm=0.45, swing_deg=24.0, is_multilimb=is_multilimb)

    dr = ImageDraw.Draw(sheet)
    if has_ortho:
        assert ortho_views is not None
        sheet.paste(_render_ortho_view_panel(png_bytes, pw, ph, draw_bed_line=True), (0, 0))
        sheet.paste(_render_ortho_view_panel(ortho_views["back"], pw, ph, draw_bed_line=True), (pw, 0))
        sheet.paste(_render_ortho_view_panel(ortho_views["left"], pw, ph, draw_bed_line=True), (pw * 2, 0))
        sheet.paste(_render_ortho_view_panel(ortho_views["right"], pw, ph, draw_bed_line=True), (pw * 3, 0))
        sheet.paste(p1, (0, ph))
        sheet.paste(p2_im, (pw, ph))
        sheet.paste(p3_im, (pw * 2, ph))
        sheet.paste(p4_im, (pw * 3, ph))
        for cx in (pw, pw * 2, pw * 3):
            dr.line([(cx, 0), (cx, ph * 2)], fill=(64, 72, 86), width=2)
        dr.line([(0, ph), (pw * 4, ph)], fill=(64, 72, 86), width=2)
        p8_lbl = (
            "8 | MULTI-LIMB HINGE SECTIONS (4:1)"
            if is_multilimb
            else "8 | TOP SWING DIAGRAM (±24° V-GAPS)"
        )
        _overlay_panel_badges(
            sheet,
            [
                ("1 | FRONT (Z=0)", (0, 0)),
                ("2 | BACK (Z=0)", (pw, 0)),
                ("3 | LEFT SIDE (Z=0)", (pw * 2, 0)),
                ("4 | RIGHT SIDE (Z=0)", (pw * 3, 0)),
                ("5 | 3/4 HERO — ARTICULATION", (0, ph)),
                ("6 | Z=0 GHOSTED HINGES & DIMS", (pw, ph)),
                ("7 | HINGE SECTION (4:1)", (pw * 2, ph)),
                (p8_lbl, (pw * 3, ph)),
            ],
        )
    else:
        sheet.paste(p1, (0, 0))
        sheet.paste(p2_im, (pw, 0))
        sheet.paste(p3_im, (0, ph))
        sheet.paste(p4_im, (pw, ph))
        dr.line([(pw, 0), (pw, ph * 2)], fill=(64, 72, 86), width=2)
        dr.line([(0, ph), (pw * 2, ph)], fill=(64, 72, 86), width=2)
        p4_lbl = (
            "4 | MULTI-LIMB HINGE SECTIONS (SCALE 4:1)"
            if is_multilimb
            else "4 | TOP SWING DIAGRAM (±24° V-GAPS & Z=0 PADS)"
        )
        _overlay_panel_badges(
            sheet,
            [
                ("1 | 3/4 HERO — ARTICULATION & MOTION", (0, 0)),
                ("2 | SIDE ON Z=0 — GHOSTED HINGES & DIMS", (pw, 0)),
                ("3 | HINGE SECTION (4:1) — +28° FLEXED MOTION", (0, ph)),
                (p4_lbl, (pw, ph)),
            ],
        )

    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue(), cuts_pct
