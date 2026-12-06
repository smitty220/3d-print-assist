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
        "3D printable sculpted character bust from chest up resting on a clean flat bottom edge, centered "
        "three-quarter portrait view with generous margin around all edges, crisp facial features and hair volumes "
        "suitable for 3D printing, plain solid light-gray background, matte clay sculpt finish, no text, no watermarks."
    ),
    "keychain": (
        "3D printable chunky pocket keychain charm sculpt, compact sturdy silhouette with thick features and no "
        "fragile thin overhangs, centered front three-quarter view with generous margin, plain solid light-gray "
        "background, smooth matte vinyl toy finish, no metal chains or rings drawn, no text, no watermarks."
    ),
    "magnet": (
        "3D printable chunky fridge magnet character sculpt with a clean flat back surface and bold sculpted front "
        "details, centered front three-quarter view with generous margin, plain solid light-gray background, smooth "
        "matte vinyl finish, no text, no watermarks."
    ),
    "planter": (
        "3D printable cute character planter pot with a sturdy wide flat bottom and rounded hollow-ready body, "
        "centered three-quarter studio product photo with generous margin, plain solid light-gray background, smooth "
        "ceramic matte sculpt finish, empty interior with no soil or plants, no text, no watermarks."
    ),
    "scene": (
        "3D printable miniature character scene resting together on a single unified ground base, complete uncropped "
        "three-quarter studio product photo with generous margin around all edges, sturdy connected forms suitable "
        "for 3D printing, plain solid light-gray background, smooth matte sculpted finish, no text, no watermarks."
    ),
    "figurine": (
        "3D printable figurine studio product photo, complete uncropped centered hero three-quarter view standing "
        "stably with generous margin around all edges so the entire silhouette is fully visible, clean studio lighting, "
        "plain solid light-gray background, smooth sculpted vinyl toy finish suitable for 3D printing, no text, no watermarks."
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
    hw = detect_hardware()

    diff_model = pdir / PAINTER_FILES[0][2]
    vae = pdir / PAINTER_FILES[1][2]
    clip_l = pdir / PAINTER_FILES[2][2]
    t5xxl = pdir / PAINTER_FILES[3][2]

    n_steps = max(8, min(int(steps), 30))
    resolved_style = resolve_character_style(prompt, style)
    width, height = style_canvas_size(resolved_style, turnaround=turnaround)
    full_prompt = build_turnaround_prompt(prompt, turnaround=turnaround, has_refs=bool(ref_paths), style=resolved_style)

    with gpu_job("painting", "Creating design preview", "Starting 2D generator…"):
        with tempfile.TemporaryDirectory(prefix="pa_painter_") as td:
            td_path = Path(td)
            out_png = td_path / "design.png"
            cmd = [
                str(cli),
                "--diffusion-model", str(diff_model),
                "--vae", str(vae),
                "--clip_l", str(clip_l),
                "--t5xxl", str(t5xxl),
                "-p", full_prompt,
                "-W", str(width),
                "-H", str(height),
                "--steps", str(n_steps),
                "--cfg-scale", "1.0",
                "--sampling-method", "euler",
                "--flash-attn", "on",
                "--cache-mode", "easycache",
                "-o", str(out_png),
            ]
            # Keep text encoders on GPU for high-memory Apple Silicon / 12 GB+ NVIDIA cards; offload only on lower tiers.
            if hw.tier != "high":
                cmd.extend(["--clip-on-cpu", "--offload-to-cpu"])
            if seed >= 0:
                cmd.extend(["-s", str(seed)])
            if ref_paths:
                collage = _make_reference_collage(ref_paths, td_path / "ref.png")
                cmd.extend(["-r", str(collage)])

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
                                pct = 15 + int(75 * (cur / tot))
                                detail = f"Step {cur} of {tot}"
                                ml_job_update("Creating design preview", pct, detail)
                                if on_progress:
                                    on_progress(detail)
                        elif "decoding" in low:
                            ml_job_update("Finishing image", 92, "Almost done…")
                            if on_progress:
                                on_progress("Almost done…")
                        elif "loading tensors" in low:
                            ml_job_update("Creating design preview", 10, "Warming up GPU…")
                rc = proc.wait(timeout=600)
            except Exception:
                _kill_proc(proc)
                raise
            finally:
                _kill_proc(proc)

            if rc != 0 or not out_png.is_file():
                raise PainterError(f"Local 2D painter failed (exit {rc}): {' | '.join(tail[-3:])}")
            data = out_png.read_bytes()
            # Verify readable PNG
            with Image.open(io.BytesIO(data)) as im:
                im.load()
            ml_job_update("Done", 100, "Design image ready")
            views = ["3/4 hero", "front", "side (Z=0)", "back"] if (turnaround and resolved_style != "flexi") else ["front"]
            return data, views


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


def prepare_quad_turnaround_sheet(raw_png_bytes: bytes, views: list[str]) -> tuple[bytes, bytes, list[str]]:
    """Ensure every non-flexi Character Mode design shows a 4-view sheet (`K#.png`) while keeping
    a clean single-character hero image (`K#_clean.png`) for 3D sculpting and instant flexi conversion.
    """
    import numpy as np
    from PIL import ImageDraw

    with Image.open(io.BytesIO(raw_png_bytes)) as im:
        rgb = im.convert("RGB")
    w, h = rgb.size

    # Legacy 3-view strip compatibility (e.g. unit-test mocks returning ["front", "side", "back"])
    if len(views) == 3 and w >= int(h * 1.6):
        hero_crop = rgb.crop((0, 0, w // 3, h))
        c_buf = io.BytesIO()
        hero_crop.save(c_buf, format="PNG")
        return raw_png_bytes, c_buf.getvalue(), views

    # 2x2 4-view sheet painted directly by FLUX: extract clean top-left hero for sculptor & label the 4 quadrants
    if len(views) >= 4 and w >= 400 and h >= 300:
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
        dr.line([(hw_q, 0), (hw_q, h)], fill=(195, 202, 212), width=2)
        dr.line([(0, hh_q), (w, hh_q)], fill=(195, 202, 212), width=2)
        labels = [
            ("1 | 3/4 HERO", (0, 0)),
            ("2 | FRONT", (hw_q, 0)),
            ("3 | SIDE (Z=0 BED)", (0, hh_q)),
            ("4 | BACK", (hw_q, hh_q)),
        ]
        for lbl, (ox, oy) in labels:
            _draw_panel_badge(dr, ox, oy, lbl)
        p_buf = io.BytesIO()
        sheet.save(p_buf, format="PNG")
        return p_buf.getvalue(), c_buf.getvalue(), ["3/4 hero", "front", "side (Z=0)", "back"]

    # Single-view image fallback -> compose a 4-panel Character + Z=0 Print Reference Sheet automatically
    pw, ph = 560, 420
    sheet = Image.new("RGB", (pw * 2, ph * 2), (24, 28, 35))
    arr = np.asarray(rgb, dtype=np.float32)
    bg, fg, _, x0, x1 = _extract_foreground_profile(arr)
    bg_rgb = tuple(int(round(v)) for v in bg)

    # Panel 1 (Top-Left): 3/4 Studio Hero
    p1 = Image.new("RGB", (pw, ph), bg_rgb)
    fit = ImageOps.contain(rgb, (pw - 32, ph - 44), Image.Resampling.LANCZOS)
    p1.paste(fit, ((pw - fit.width) // 2, (ph - fit.height) // 2 + 12))
    sheet.paste(p1, (0, 0))

    # Measure silhouette heights for orthographic print-reference panels 2, 3, 4
    span = max(1, x1 - x0)
    n_s = 64
    xs_s = np.linspace(x0, x1, n_s)
    yts, ybs = [], []
    for xv in xs_s:
        yt, yb = _longest_run(fg[:, int(round(xv))])
        yts.append(float(yt))
        ybs.append(float(yb))
    yts_a = np.array(yts)
    ybs_a = np.array(ybs)
    hs_a = np.maximum(2.0, ybs_a - yts_a)
    y_bed_2d = float(np.percentile(ybs_a, 92))
    max_h = max(10.0, y_bed_2d - float(yts_a.min()))

    # Panel 2..4: Smooth 3D-shaded studio elevation, top envelope, and Z=0 bed contact panels
    k_s = np.array([1, 2, 4, 6, 4, 2, 1], dtype=np.float32)
    k_s /= k_s.sum()
    yts_s = np.convolve(np.pad(yts_a, 3, mode="edge"), k_s, mode="valid")
    ybs_s = np.convolve(np.pad(ybs_a, 3, mode="edge"), k_s, mode="valid")
    hs_s = np.maximum(2.0, ybs_s - yts_s)

    # Sample character dorsal/ventral colors from foreground pixels
    fg_pixels = arr[fg]
    if len(fg_pixels) > 40:
        dorsal_c = np.percentile(fg_pixels, 45, axis=0).astype(np.float32) / 255.0
        ventral_c = np.percentile(fg_pixels, 82, axis=0).astype(np.float32) / 255.0
    else:
        dorsal_c = np.array([0.42, 0.54, 0.68], dtype=np.float32)
        ventral_c = np.array([0.82, 0.84, 0.86], dtype=np.float32)

    bed_y2 = ph - 52
    sx_scale = (pw - 110) / max(1.0, float(span))
    sy_scale = min(sx_scale, (ph - 110) / max_h)
    ox2_local = int((pw - span * sx_scale) / 2)

    # Render Panel 2 (Side Z=0), Panel 3 (Top), and Panel 4 (Bottom Z=0) with smooth 3D volumetric shading
    yy_p, xx_p = np.mgrid[0:ph, 0:pw].astype(np.float32)
    bg_grad = (
        (1.0 - (yy_p / ph)[:, :, None]) * np.array([34.0, 39.0, 48.0], dtype=np.float32)
        + (yy_p / ph)[:, :, None] * np.array([22.0, 26.0, 33.0], dtype=np.float32)
    )

    # Panel 2: 3D-shaded Side Elevation on Z=0
    p2_arr = bg_grad.copy()
    x_src2 = x0 + (xx_p - ox2_local) / max(1e-5, sx_scale)
    in_x2 = (x_src2 >= x0) & (x_src2 <= x1)
    yt_2 = bed_y2 - (y_bed_2d - np.interp(x_src2, xs_s, yts_s)) * sy_scale
    yb_2 = np.minimum(float(bed_y2), bed_y2 - (y_bed_2d - np.interp(x_src2, xs_s, ybs_s)) * sy_scale)
    span_2 = np.maximum(3.0, yb_2 - yt_2)
    cov2 = _smoothstep(yt_2 - 1.2, yt_2 + 1.2, yy_p) * (1.0 - _smoothstep(yb_2 - 1.2, yb_2 + 1.2, yy_p))
    cov2 *= _smoothstep(x0 - 1.5, x0 + 1.5, x_src2) * (1.0 - _smoothstep(x1 - 1.5, x1 + 1.5, x_src2))
    v_norm2 = np.clip(((yy_p - yt_2) / span_2) * 2.0 - 1.0, -1.0, 1.0)  # -1 top, +1 bottom
    nz2 = np.sqrt(np.maximum(0.04, 1.0 - v_norm2 * v_norm2))
    sh2 = 0.30 + 0.54 * np.clip(-0.45 * v_norm2 + 0.72 * nz2, 0.0, 1.0) + 0.16 * nz2
    c_mix2 = _smoothstep(0.25, 0.65, v_norm2)[:, :, None]
    col2 = ((1.0 - c_mix2) * dorsal_c + c_mix2 * ventral_c) * sh2[:, :, None] * 255.0
    p2_arr = (1.0 - cov2[:, :, None]) * p2_arr + cov2[:, :, None] * col2
    sheet.paste(Image.fromarray(np.clip(p2_arr, 0, 255).astype(np.uint8)), (pw, 0))

    # Panel 3: 3D-shaded Top Envelope
    p3_arr = bg_grad.copy()
    cy3_l = ph * 0.52
    hw_3 = np.interp(x_src2, xs_s, hs_s * 0.36 * sy_scale)
    dy3 = yy_p - cy3_l
    cov3 = (1.0 - _smoothstep(np.maximum(1.5, hw_3 - 1.2), hw_3 + 1.2, np.abs(dy3))) * in_x2.astype(np.float32)
    u_lat3 = np.clip(dy3 / np.maximum(2.0, hw_3), -1.0, 1.0)
    nz3 = np.sqrt(np.maximum(0.04, 1.0 - u_lat3 * u_lat3))
    sh3 = 0.28 + 0.56 * np.clip(-0.35 * u_lat3 + 0.78 * nz3, 0.0, 1.0) + 0.16 * nz3
    p3_arr = (1.0 - cov3[:, :, None]) * p3_arr + cov3[:, :, None] * (dorsal_c * sh3[:, :, None] * 255.0)
    sheet.paste(Image.fromarray(np.clip(p3_arr, 0, 255).astype(np.uint8)), (0, ph))

    # Panel 4: 3D-shaded Bottom View + Z=0 Emerald Contact Pad
    p4_arr = bg_grad.copy()
    p4_arr = (1.0 - cov3[:, :, None]) * p4_arr + cov3[:, :, None] * (ventral_c * sh3[:, :, None] * 235.0)
    bed_contact = np.maximum(0.0, 1.0 - np.maximum(0.0, y_bed_2d - ybs_s) / (0.14 * max_h)) * (hs_s * 0.36 * sy_scale) * 0.62
    if float(bed_contact.max()) < 4.0:
        bed_contact = (hs_s * 0.36 * sy_scale) * 0.42
    bw_4 = np.interp(x_src2, xs_s, bed_contact)
    cov_pad4 = (1.0 - _smoothstep(np.maximum(0.8, bw_4 - 1.2), bw_4 + 1.2, np.abs(dy3))) * cov3 * (bw_4 > 1.5)
    em_col = np.array([16.0, 198.0, 136.0], dtype=np.float32) * (0.82 + 0.18 * nz3)[:, :, None]
    p4_arr = (1.0 - cov_pad4[:, :, None]) * p4_arr + cov_pad4[:, :, None] * em_col
    sheet.paste(Image.fromarray(np.clip(p4_arr, 0, 255).astype(np.uint8)), (pw, ph))

    dr = ImageDraw.Draw(sheet)
    dr.line([(pw + 24, bed_y2), (pw * 2 - 24, bed_y2)], fill=(52, 211, 153), width=3)
    dr.text((pw + 28, bed_y2 + 8), "Z = 0 BUILD PLATE", fill=(110, 231, 183))
    dr.text((pw + 24, ph * 2 - 28), "EMERALD = Z=0 FIRST-LAYER BED CONTACT", fill=(110, 231, 183))

    dr.line([(pw, 0), (pw, ph * 2)], fill=(64, 72, 86), width=2)
    dr.line([(0, ph), (pw * 2, ph)], fill=(64, 72, 86), width=2)
    for lbl, (ox, oy) in [
        ("1 | 3/4 STUDIO HERO", (0, 0)),
        ("2 | SIDE ELEVATION (Z=0 BED)", (pw, 0)),
        ("3 | TOP ENVELOPE", (0, ph)),
        ("4 | BOTTOM (Z=0 BED CONTACT)", (pw, ph)),
    ]:
        _draw_panel_badge(dr, ox, oy, lbl)

    out_buf = io.BytesIO()
    sheet.save(out_buf, format="PNG")
    return out_buf.getvalue(), raw_png_bytes, ["3/4 hero", "side (Z=0)", "top", "bottom (Z=0)"]


def render_flexi_concept_preview(
    png_bytes: bytes,
    flexi_segments: int = 6,
    flexi_cuts_pct: list[float] | None = None,
    subject: str = "",
) -> tuple[bytes, list[float]]:
    """Build an honest, species-agnostic 1280x900 4-Panel Flexi Design Sheet (`K#.png`) directly from the real
    generated hero image — NEVER drawing fake hardcoded shark shapes or distorting non-aquatic limbs!

    Panels:
      1. Top-Left:  Real uncropped 3/4 Hero Concept (exact image FLUX painted)
      2. Top-Right: High-resolution Detail Close-Up (front/head/claws/face crop of the real image)
      3. Bot-Left:  Actual Extracted Silhouette resting on the Z=0 Build Plate (with spine cut markers only for
                    linear single-spine creatures, or multi-limb joint callouts for scorpions/spiders/crabs/dragons)
      4. Bot-Right: Print-in-Place Flexi Engineering Spec card (real measured aspect ratio, joint strategy, clearances)
    """
    import numpy as np
    from PIL import ImageDraw

    with Image.open(io.BytesIO(png_bytes)) as im:
        rgb_im = im.convert("RGB")
    arr = np.asarray(rgb_im, dtype=np.float32)
    H, W, _ = arr.shape
    bg, fg, _, x0, x1 = _extract_foreground_profile(arr)
    ys_all = np.where(fg.any(axis=1))[0]
    y0_fg = int(ys_all[0]) if len(ys_all) >= 8 else int(0.18 * H)
    y1_fg = int(ys_all[-1]) if len(ys_all) >= 8 else int(0.84 * H)
    span_x = max(1, x1 - x0)
    span_y = max(1, y1_fg - y0_fg)
    aspect_lh = span_x / float(span_y)

    # Detect multi-limb articulated creatures (scorpions, spiders, crabs, dragons, octopuses) vs linear spine bodies
    is_multilimb = bool(_MULTILIMB_FLEXI_RE.search(subject or "")) and not bool(_AQUATIC_RE.search(subject or ""))

    # Compute dorsal/feature-safe linear spine cut percentages (used for linear-spine flexis & backwards compatibility)
    yt_col = np.full(W, float(y0_fg), dtype=np.float32)
    yb_col = np.full(W, float(y1_fg), dtype=np.float32)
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

    x_15_35 = [int(x0 + p * span_x) for p in np.linspace(0.15, 0.35, 9)]
    x_68_85 = [int(x0 + p * span_x) for p in np.linspace(0.68, 0.85, 9)]
    facing_left = float(np.mean(h_col[x_15_35])) >= float(np.mean(h_col[x_68_85]))

    def pct_to_x(pct: float) -> float:
        p = (pct / 100.0) if facing_left else (1.0 - pct / 100.0)
        return float(x0 + p * span_x)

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

    # Compose honest 1280x900 4-panel studio concept sheet
    pw, ph = 640, 450
    sheet = Image.new("RGB", (pw * 2, ph * 2), (22, 26, 33))
    bg_rgb = tuple(int(round(v)) for v in bg)

    # Panel 1 (Top-Left): Unmodified real 3/4 Hero Concept
    p1 = Image.new("RGB", (pw, ph), bg_rgb)
    fit1 = ImageOps.contain(rgb_im, (pw - 24, ph - 48), Image.Resampling.LANCZOS)
    p1.paste(fit1, ((pw - fit1.width) // 2, (ph - fit1.height) // 2 + 12))
    sheet.paste(p1, (0, 0))

    # Panel 2 (Top-Right): Real high-res Detail Close-Up (front-center crop of the actual painted image)
    crop_w = max(int(span_x * 0.64), int(W * 0.48))
    crop_h = int(round(crop_w * (ph / float(pw))))
    if crop_h < int(span_y * 1.15):
        crop_h = min(H, int(span_y * 1.15))
        crop_w = min(W, int(round(crop_h * (pw / float(ph)))))
    cx_focus = (x0 + int(0.42 * span_x)) if facing_left else (x1 - int(0.42 * span_x))
    cy_focus = (y0_fg + y1_fg) // 2
    cl = max(0, min(W - crop_w, cx_focus - crop_w // 2))
    ct = max(0, min(H - crop_h, cy_focus - crop_h // 2))
    detail_crop = rgb_im.crop((cl, ct, min(W, cl + crop_w), min(H, ct + crop_h)))
    p2 = Image.new("RGB", (pw, ph), bg_rgb)
    fit2 = ImageOps.contain(detail_crop, (pw - 24, ph - 48), Image.Resampling.LANCZOS)
    p2.paste(fit2, ((pw - fit2.width) // 2, (ph - fit2.height) // 2 + 12))
    sheet.paste(p2, (pw, 0))

    # Panel 3 (Bottom-Left): REAL extracted foreground silhouette seated on the Z=0 build plate
    yy_p, xx_p = np.mgrid[0:ph, 0:pw].astype(np.float32)
    bg_studio = (
        (1.0 - (yy_p / ph)[:, :, None]) * np.array([34.0, 39.0, 48.0], dtype=np.float32)
        + (yy_p / ph)[:, :, None] * np.array([22.0, 26.0, 33.0], dtype=np.float32)
    )
    p3_im = Image.fromarray(np.clip(bg_studio, 0, 255).astype(np.uint8))
    bed_y3 = ph - 58
    # Clean studio mask excluding soft white/light-gray tabletop drop shadow
    bg_dist_full = np.linalg.norm(arr - bg, axis=-1)
    fg_clean = fg & (bg_dist_full > 26.0)
    if int(fg_clean.sum()) < 100:
        fg_clean = fg
    fg_crop = rgb_im.crop((x0, y0_fg, x1 + 1, y1_fg + 1))
    mask_crop = Image.fromarray((fg_clean[y0_fg:y1_fg + 1, x0:x1 + 1] * 255).astype(np.uint8))
    max_sw, max_sh = pw - 88, ph - 124
    sc3 = min(max_sw / float(span_x), max_sh / float(span_y))
    sw = max(16, int(round(span_x * sc3)))
    sh = max(16, int(round(span_y * sc3)))
    fg_rs = fg_crop.resize((sw, sh), Image.Resampling.LANCZOS)
    mk_rs = mask_crop.resize((sw, sh), Image.Resampling.LANCZOS)
    ox3 = (pw - sw) // 2
    oy3 = bed_y3 - sh
    p3_im.paste(fg_rs, (ox3, oy3), mk_rs)
    d3 = ImageDraw.Draw(p3_im)
    # Subtle studio grid lines
    for gx in range(40, pw - 20, 64):
        d3.line([(gx, 38), (gx, bed_y3)], fill=(45, 52, 64), width=1)
    # Only draw linear spine cut guides for single-spine creatures (never slice through multi-limb scorpions!)
    if not is_multilimb:
        for cp in cuts_pct:
            frac = (cp / 100.0) if facing_left else (1.0 - cp / 100.0)
            cx_cut = int(round(ox3 + frac * sw))
            for gy in range(max(42, oy3 - 8), bed_y3, 10):
                d3.line([(cx_cut, gy), (cx_cut, min(bed_y3 - 2, gy + 5))], fill=(56, 189, 248), width=2)
    d3.line([(20, bed_y3 + 1), (pw - 20, bed_y3 + 1)], fill=(16, 185, 129), width=3)
    p3_footer = (
        "Z = 0 BUILD PLATE  |  MULTI-LIMB PRINT-IN-PLACE JOINTS (LEGS, CLAWS & TAIL)"
        if is_multilimb
        else f"Z = 0 BUILD PLATE  |  {len(cuts_pct) + 1} LINEAR SPINE SEGMENTS  |  HORIZONTAL CHAIN-LINK HINGES"
    )
    d3.text((22, bed_y3 + 12), p3_footer, fill=(110, 231, 183))
    sheet.paste(p3_im, (0, ph))

    # Panel 4 (Bottom-Right): Honest Print-in-Place Flexi Engineering Spec Card
    p4_im = Image.fromarray(np.clip(bg_studio, 0, 255).astype(np.uint8))
    d4 = ImageDraw.Draw(p4_im)
    spec_lines = [
        ("PRINT-IN-PLACE FLEXI PLAN", (241, 245, 249)),
        ("", (148, 163, 184)),
        (f"Measured Silhouette Aspect:  {aspect_lh:.2f} : 1  (W : H)", (191, 219, 254)),
        (
            "Articulation Mode:  Multi-Limb Print-in-Place (Blender)"
            if is_multilimb
            else f"Articulation Mode:  Linear Spine ({len(cuts_pct) + 1} Segments)",
            (110, 231, 183),
        ),
        ("Build Plate Orientation:  100% Seated Flat on Z = 0", (226, 232, 240)),
        ("Joint Clearance:  0.45 mm radial gap (support-free)", (226, 232, 240)),
        (
            "Hinge Architecture:  Horizontal Chain-Link Spine + Captive Limb Pins"
            if is_multilimb
            else "Hinge Architecture:  Horizontal Chain-Link Bridge (XY Layer Lines)",
            (226, 232, 240),
        ),
        ("", (148, 163, 184)),
        ("Verification After 3D Build:", (250, 204, 21)),
        ("  - Real 3D 4-View Sheet (ISO, Side Z=0, Top, Bottom Bed Pads)", (203, 213, 225)),
        ("  - Per-segment Z=0 bed contact & watertight manifold check", (203, 213, 225)),
        ("  - Zero fake 2D views - approve Hero above to build real 3D!", (148, 163, 184)),
    ]
    y_txt = 66
    for line_txt, col in spec_lines:
        if line_txt:
            d4.text((34, y_txt), line_txt, fill=col)
        y_txt += 26
    d4.rounded_rectangle([24, 52, pw - 24, ph - 48], radius=10, outline=(64, 76, 94), width=2)
    sheet.paste(p4_im, (pw, ph))

    dr = ImageDraw.Draw(sheet)
    dr.line([(pw, 0), (pw, ph * 2)], fill=(64, 72, 86), width=2)
    dr.line([(0, ph), (pw * 2, ph)], fill=(64, 72, 86), width=2)
    for lbl, (ox, oy) in [
        ("1 | HERO CONCEPT (3/4 STUDIO VIEW)", (0, 0)),
        ("2 | DETAIL CLOSE-UP", (pw, 0)),
        ("3 | REAL SILHOUETTE ON Z=0 BUILD PLATE", (0, ph)),
        ("4 | PRINT-IN-PLACE FLEXI SPEC", (pw, ph)),
    ]:
        _draw_panel_badge(dr, ox, oy, lbl)

    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue(), cuts_pct
