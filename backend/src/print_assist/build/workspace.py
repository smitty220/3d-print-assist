"""The open design and its build state: what was last built, what is out of date, and every change made to it.

The design being edited is a working copy: changes stay unsaved (the title shows •) until `save()` writes it to the
design's project.json and records a version in its git history. A small recovery copy (.recovery.json) is written on
every change, so work survives a crash; `undo()` / `redo()` step through every change, the AI's included.

Every change goes through `change()` (a list of ops, applied together or not at all). In manual mode a change only
marks what it affects as out of date (⚡); `update()` rebuilds. In auto mode a change rebuilds at once. Changes by the
AI are always built and checked before they are kept: if they would make a feature fail, they are refused and the
design is left as it was, so the AI never leaves the model out of date or broken.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..concepts import Concept, Concepts
from ..features.design import BuildResult
from ..features.library import FEATURES
from ..features.model import Design
from ..geometry.tessellate import mesh_shape
from ..images import GeneratedImage, Images
from ..project import Project
from . import ops as design_ops
from .engine import Engine, plan

FEATURE_LABEL = {k: f.label for k, f in FEATURES.items()}


class ChangeRefused(ValueError):
    pass


RECOVERY = ".recovery.json"
CHECKPOINTS_DIR = ".checkpoints"
UNDO_LIMIT = 100
CHECKPOINT_LIMIT = 100


def design_hash(raw_json: str) -> str:
    """Short stable fingerprint of a serialized Design snapshot."""
    return hashlib.sha256(raw_json.encode("utf-8")).hexdigest()[:12]


@dataclass
class Step:
    """One change on the undo stack: the design before it, and what it was."""

    before: str  # the design as JSON
    label: str
    actor: str


@dataclass
class CheckpointMeta:
    """Metadata for a persisted design alteration checkpoint (before & after snapshots stored on disk)."""

    id: str
    seq: int
    label: str
    actor: str
    at: float
    before_hash: str
    after_hash: str

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    def to_stage_summary(self) -> dict:
        return {
            "undo_id": self.id,
            "restore_id": self.id,
            "before_hash": self.before_hash,
            "after_hash": self.after_hash,
            "first_seq": self.seq,
            "last_seq": self.seq,
            "label": self.label,
            "changes": [{"id": self.id, "label": self.label, "seq": self.seq}],
        }


@dataclass
class Activity:
    actor: str
    text: str
    at: float = field(default_factory=time.time)
    ok: bool = True
    checkpoint: dict | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class Workspace:
    def __init__(self, project: Project, engine: Engine | None = None, defer_build: bool = False):
        self.project = project
        self.engine = engine or Engine()
        self.lock = threading.RLock()
        self.rev = 0  # bumps on every change to the design
        self.built_rev = -1  # the rev the last update built
        self._building = False
        self.last: BuildResult | None = None  # the last update (statuses)
        self.last_good: BuildResult | None = None  # the last update that built completely (what is shown)
        self.built_hashes: dict[str, str] = {}
        self.built_params: dict = {}
        self.activity: list[Activity] = []
        self._mesh: tuple[int, dict[str, dict]] | None = None
        self._checks: tuple[tuple, dict] | None = None  # the print checks, for one build, palette and printer
        self._checks_lock = threading.Lock()
        self._layout: tuple[tuple, object, dict] | None = None  # the resolved print layout and plate meshes, for one key
        self.sculpts_dir = project.root / "sculpts"
        self.sculpts_dir.mkdir(parents=True, exist_ok=True)
        self._sculpt_cache: dict[str, tuple[tuple, object]] = {}
        self.concepts = Concepts(project.root / "concepts")
        self.images = Images(project.root / "images")
        self.working: Design = project.data.design.model_copy(deep=True)
        self.saved_json = self.working.model_dump_json()
        self.undo_stack: list[Step] = []
        self.redo_stack: list[Step] = []
        self.checkpoints_dir = project.root / CHECKPOINTS_DIR
        self._checkpoints: list[CheckpointMeta] = []
        self._checkpoint_next_seq: int = 1
        self.active_checkpoint_seq: int | None = None
        self._load_checkpoints()
        rec = project.root / RECOVERY
        self.recovery = rec.exists() and rec.read_text(encoding="utf-8") != self.saved_json
        if defer_build and (self.working.features or self.working.sculpts):
            self._building = True
            threading.Thread(target=self._background_initial_build, daemon=True).start()
        else:
            self.update()

    def _background_initial_build(self) -> None:
        """Build heavy CAD geometry on a background thread after open so File > Open returns instantaneously."""
        try:
            with self.lock:
                trial = self.working.model_copy(deep=True)
                rules = self.project.data.rules
                fonts_dir = self.project.root / "fonts"
                rev_snap = self.rev
            result = self.engine.build(trial, rules, fonts_dir=fonts_dir)
            with self.lock:
                if self.rev == rev_snap:
                    self.last = result
                    self.built_rev = rev_snap
                    self.built_hashes = dict(result.hashes)
                    self.built_params = dict(result.param_values)
                    if result.complete:
                        self.last_good = result
        except Exception as exc:  # noqa: BLE001
            with self.lock:
                self.log("system", f"Initial build error: {exc}", ok=False)
        finally:
            with self.lock:
                self._building = False

    @property
    def design(self) -> Design:
        return self.working

    @property
    def dirty(self) -> bool:
        return self.working.model_dump_json() != self.saved_json

    def file_state(self) -> dict:
        return {"open": True, "slug": self.project.slug, "name": self.project.data.name, "dirty": self.dirty,
                "recovery": self.recovery,
                "undo": self.undo_stack[-1].label if self.undo_stack else None,
                "redo": self.redo_stack[-1].label if self.redo_stack else None}

    def _set(self, design: Design) -> None:
        """Make `design` the working copy (caller holds the lock) and keep the recovery copy current."""
        self.working = design
        self.rev += 1
        rec = self.project.root / RECOVERY
        if self.dirty:
            rec.write_text(self.working.model_dump_json(), encoding="utf-8")
        else:
            rec.unlink(missing_ok=True)

    @property
    def mode(self) -> str:
        return self.project.data.settings.update_mode

    def log(self, actor: str, text: str, ok: bool = True, checkpoint: dict | None = None) -> None:
        self.activity.append(Activity(actor, text, ok=ok, checkpoint=checkpoint))
        del self.activity[:-200]

    # ---------- persistent checkpoints (for per-stage AI chat undo/rollback) ----------

    def current_design_hash(self) -> str:
        with self.lock:
            return design_hash(self.working.model_dump_json())

    def _load_checkpoints(self) -> None:
        idx = self.checkpoints_dir / "index.json"
        if not idx.is_file():
            return
        try:
            raw = json.loads(idx.read_text(encoding="utf-8"))
            items = []
            for item in raw.get("items", []):
                if isinstance(item, dict) and "id" in item and "seq" in item:
                    items.append(CheckpointMeta(
                        id=str(item["id"]),
                        seq=int(item["seq"]),
                        label=str(item.get("label") or "Change"),
                        actor=str(item.get("actor") or design_ops.USER),
                        at=float(item.get("at") or 0.0),
                        before_hash=str(item.get("before_hash") or ""),
                        after_hash=str(item.get("after_hash") or ""),
                    ))
            self._checkpoints = items
            self._checkpoint_next_seq = max(
                int(raw.get("next_seq") or 1),
                max((c.seq for c in items), default=0) + 1,
            )
            saved_active = raw.get("active_seq")
            self.active_checkpoint_seq = int(saved_active) if isinstance(saved_active, int) else None
            self._sync_active_checkpoint_seq()
        except Exception:  # noqa: BLE001 - corrupt checkpoint index must never break opening a design
            self._checkpoints = []

    def _save_checkpoint_index(self) -> None:
        try:
            self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "next_seq": self._checkpoint_next_seq,
                "active_seq": self.active_checkpoint_seq,
                "items": [c.to_dict() for c in self._checkpoints],
            }
            tmp = self.checkpoints_dir / "index.json.tmp"
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self.checkpoints_dir / "index.json")
        except Exception:  # noqa: BLE001
            pass

    def _sync_active_checkpoint_seq(self) -> None:
        if not self._checkpoints:
            return
        cur = design_hash(self.working.model_dump_json())
        for cp in reversed(self._checkpoints):
            if cp.after_hash == cur:
                self.active_checkpoint_seq = cp.seq
                return
        for cp in reversed(self._checkpoints):
            if cp.before_hash == cur:
                self.active_checkpoint_seq = cp.seq - 1
                return

    def _record_checkpoint(self, before_json: str, after_json: str, label: str, actor: str) -> CheckpointMeta:
        seq = self._checkpoint_next_seq
        self._checkpoint_next_seq += 1
        cp_id = f"cp_{seq:04d}"
        meta = CheckpointMeta(
            id=cp_id,
            seq=seq,
            label=label,
            actor=actor,
            at=time.time(),
            before_hash=design_hash(before_json),
            after_hash=design_hash(after_json),
        )
        try:
            self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
            snap = {**meta.to_dict(), "before": before_json, "after": after_json}
            tmp = self.checkpoints_dir / f"{cp_id}.json.tmp"
            tmp.write_text(json.dumps(snap), encoding="utf-8")
            tmp.replace(self.checkpoints_dir / f"{cp_id}.json")
        except Exception:  # noqa: BLE001
            pass
        self._checkpoints.append(meta)
        while len(self._checkpoints) > CHECKPOINT_LIMIT:
            old = self._checkpoints.pop(0)
            try:
                (self.checkpoints_dir / f"{old.id}.json").unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                pass
        self.active_checkpoint_seq = seq
        self._save_checkpoint_index()
        return meta

    def latest_checkpoint_seq(self) -> int:
        with self.lock:
            return self._checkpoints[-1].seq if self._checkpoints else 0

    def checkpoints_since(self, since_seq: int) -> list[CheckpointMeta]:
        with self.lock:
            return [c for c in self._checkpoints if c.seq > since_seq]

    def checkpoint_state(self) -> dict:
        with self.lock:
            return {
                "design_hash": design_hash(self.working.model_dump_json()),
                "active_seq": self.active_checkpoint_seq,
                "checkpoints": [c.to_dict() for c in self._checkpoints],
            }

    def restore_checkpoint(self, cp_id: str, target: str = "before", actor: str = design_ops.USER) -> dict:
        """Restore the working design to immediately before (`target='before'`) or after (`target='after'`) a checkpoint."""
        if target not in ("before", "after"):
            raise ChangeRefused(f"invalid restore target {target!r}")
        with self.lock:
            meta = next((c for c in self._checkpoints if c.id == cp_id), None)
            if meta is None:
                raise ChangeRefused(f"no checkpoint {cp_id!r}")
            snap_path = self.checkpoints_dir / f"{cp_id}.json"
            if not snap_path.is_file():
                raise ChangeRefused(f"checkpoint snapshot {cp_id!r} is no longer on disk")
            try:
                snap = json.loads(snap_path.read_text(encoding="utf-8"))
                target_json = snap[target]
                restored = Design.model_validate_json(target_json)
            except Exception as exc:  # noqa: BLE001
                raise ChangeRefused(f"could not read checkpoint {cp_id!r}: {exc}") from exc
            cur_json = self.working.model_dump_json()
            verb_label = f"Roll back: {meta.label}" if target == "before" else f"Restore: {meta.label}"
            self.undo_stack.append(Step(cur_json, verb_label, actor))
            del self.undo_stack[:-UNDO_LIMIT]
            self.redo_stack.clear()
            self._set(restored)
            self._sculpt_cache.clear()
            self._checks = None
            self._mesh = None
            self.active_checkpoint_seq = (meta.seq - 1) if target == "before" else meta.seq
            self._save_checkpoint_index()
            self.update()
            log_text = f"Rolled back before: {meta.label}" if target == "before" else f"Restored stage: {meta.label}"
            self.log(actor, log_text)
            return {
                "checkpoint_id": meta.id,
                "target": target,
                "label": meta.label,
                "restored": log_text,
                "design_hash": design_hash(self.working.model_dump_json()),
                "active_seq": self.active_checkpoint_seq,
                "tree": self.tree(),
            }

    # ---------- changes ----------

    def change(self, ops: list[dict], actor: str = design_ops.USER, message: str = "", base_rev: int | None = None) -> list:
        """Apply ops together. Returns what each op made (new ids). Raises OpError or ChangeRefused, leaving the design
        unchanged."""
        with self.lock:
            if base_rev is not None and base_rev != self.rev:
                raise ChangeRefused(f"the design changed since revision {base_rev} (now {self.rev}); read it again")
            waiting = self.concepts.pending() if actor != design_ops.USER else None
            if waiting is not None:
                raise ChangeRefused(
                    f"concept {waiting.id} ({waiting.title}) is waiting for the user's answer in the app "
                    "before changing the model"
                )
            trial = self.design.model_copy(deep=True)
            made = [design_ops.apply(trial, op, actor) for op in ops]
            if actor != design_ops.USER:
                before = {f.id for f in (self.last.features if self.last else []) if f.status == "fail"}
                result = self.engine.build(trial, self.project.data.rules, fonts_dir=self.project.root / "fonts")
                broken = [f for f in result.features if f.status == "fail" and f.id not in before]
                if broken:
                    msg = "; ".join(f"{f.id}: {f.error}" for f in broken)
                    self.log(actor, f"Refused: {message or 'change'} ({msg})", ok=False)
                    raise ChangeRefused(f"not kept, it would make {msg}")
            label = message or ", ".join(op.get("op", "?") for op in ops)
            before_json = self.working.model_dump_json()
            self.undo_stack.append(Step(before_json, label, actor))
            del self.undo_stack[:-UNDO_LIMIT]
            self.redo_stack.clear()
            self._set(trial)
            after_json = self.working.model_dump_json()
            cp = self._record_checkpoint(before_json, after_json, label, actor)
            self.log(actor, label, checkpoint=cp.to_stage_summary())
            if actor != design_ops.USER or self.mode == "auto":
                self.update()
            return made

    # ---------- undo, save, versions ----------

    def _step(self, src: list[Step], dst: list[Step], verb: str, actor: str) -> str:
        with self.lock:
            if not src:
                raise ChangeRefused(f"nothing to {verb}")
            had_sculpts = bool(self.working.sculpts)
            step = src.pop()
            dst.append(Step(self.working.model_dump_json(), step.label, step.actor))
            self._set(Design.model_validate_json(step.before))
            self._sculpt_cache.clear()
            self._checks = None
            self._mesh = None
            self._sync_active_checkpoint_seq()
            self._save_checkpoint_index()
            self.log(actor, f"{verb.capitalize()}: {step.label}")
            if self.mode == "auto" or had_sculpts or bool(self.working.sculpts):
                self.update()
            return step.label

    def undo(self, actor: str = design_ops.USER) -> str:
        return self._step(self.undo_stack, self.redo_stack, "undo", actor)

    def redo(self, actor: str = design_ops.USER) -> str:
        return self._step(self.redo_stack, self.undo_stack, "redo", actor)

    def save(self, message: str = "") -> bool:
        """Write the working copy to disk and record a version. Returns whether a version was recorded."""
        with self.lock:
            self.project.data.design = self.working.model_copy(deep=True)
            self.project.save()
            self.saved_json = self.working.model_dump_json()
            (self.project.root / RECOVERY).unlink(missing_ok=True)
            self.recovery = False
            try:
                (self.project.root / "thumbnail.png").write_bytes(self.render("iso", 320))
            except Exception:  # noqa: BLE001 - a thumbnail is a nicety
                pass
            self.rev += 1
            committed = self.project.checkpoint(message.strip() or "Save")
            self.log(design_ops.USER, f"Saved{': ' + message if message else ''}")
            return committed

    def revert_to_saved(self) -> None:
        with self.lock:
            had_sculpts = bool(self.working.sculpts)
            self.undo_stack.append(Step(self.working.model_dump_json(), "Revert to saved", design_ops.USER))
            self._set(Design.model_validate_json(self.saved_json))
            self._sculpt_cache.clear()
            self._checks = None
            self._mesh = None
            self._sync_active_checkpoint_seq()
            self._save_checkpoint_index()
            self.recovery = False
            if self.mode == "auto" or had_sculpts or bool(self.working.sculpts):
                self.update()

    def recover(self, keep: bool) -> None:
        """Take the recovery copy as the working copy (keep), or throw it away."""
        with self.lock:
            rec = self.project.root / RECOVERY
            if keep and rec.exists():
                had_sculpts = bool(self.working.sculpts)
                self.undo_stack.append(Step(self.working.model_dump_json(), "Recover unsaved changes", design_ops.USER))
                self._set(Design.model_validate_json(rec.read_text(encoding="utf-8")))
                self._sculpt_cache.clear()
                self._checks = None
                self._mesh = None
                self._sync_active_checkpoint_seq()
                self._save_checkpoint_index()
                if self.mode == "auto" or had_sculpts or bool(self.working.sculpts):
                    self.update()
            elif not keep:
                rec.unlink(missing_ok=True)
            self.recovery = False

    def restore_version(self, commit: str) -> None:
        """Load a saved version into the working copy (unsaved until you save; undo brings back what was there)."""
        with self.lock:
            run = subprocess.run(["git", "show", f"{commit}:project.json"], cwd=self.project.root,
                                 capture_output=True, text=True, encoding="utf-8")
            if run.returncode != 0:
                raise ChangeRefused(f"no saved version {commit!r}")
            had_sculpts = bool(self.working.sculpts)
            self.undo_stack.append(Step(self.working.model_dump_json(), f"Restore version {commit}", design_ops.USER))
            self._set(Design.model_validate(json.loads(run.stdout)["design"]))
            self._sculpt_cache.clear()
            self._checks = None
            self._mesh = None
            self._sync_active_checkpoint_seq()
            self._save_checkpoint_index()
            if self.mode == "auto" or had_sculpts or bool(self.working.sculpts):
                self.update()

    def set_mode(self, mode: str) -> None:
        with self.lock:
            self.project.data.settings.update_mode = mode
            self.project.save()
            if mode == "auto":
                self.update()

    # ---------- building ----------

    def update(self) -> BuildResult:
        with self.lock:
            result = self.engine.build(self.design, self.project.data.rules, fonts_dir=self.project.root / "fonts")
            self.last = result
            self.built_rev = self.rev
            self.built_hashes = dict(result.hashes)
            self.built_params = dict(result.param_values)
            if result.complete:
                self.last_good = result
            return result

    def build_variant(self, variant: str | None) -> tuple[Design, BuildResult]:
        """Build the design with a variant's parameter values (None: as it is), reusing the engine's cache."""
        from ..variants import with_variant

        with self.lock:
            d = self.design
            v = None
            if variant:
                v = d.variant(variant)
                if v is None:
                    raise ValueError(f"no variant {variant!r}")
            vd = with_variant(d, v)
            result = self.engine.build(vd, self.project.data.rules, fonts_dir=self.project.root / "fonts")
            return vd, result

    def pending(self) -> list[str]:
        """Ids of the sketches and features whose inputs changed since the last update."""
        p = plan(self.design, self.project.data.rules)
        return [k for k, h in p.hashes().items() if self.built_hashes.get(k) != h]

    def revert_last_ai(self, actor: str = design_ops.USER) -> str:
        """Undo back to just before the last change an AI made (later changes go onto the redo stack too)."""
        with self.lock:
            if not any(st.actor != design_ops.USER for st in self.undo_stack):
                raise ChangeRefused("there is no AI change to revert")
            while True:
                ai = self.undo_stack[-1].actor != design_ops.USER
                label = self.undo(actor)
                if ai:
                    self.update()
                    return f"AI: {label}"

    # ---------- Character Mode sculpts ----------

    def _consumed_cad_bodies(self) -> set[str]:
        return {
            bid
            for sm in self.design.sculpts
            for bid in (*(sm.prep.cut_bodies or []), *(sm.prep.union_bodies or []))
        }

    def _cad_tool_meshes(self, prep) -> tuple[list[tuple], list[tuple]]:
        from ..geometry.tessellate import triangles

        if (prep.cut_bodies or prep.union_bodies) and (self.last_good is None or self.pending()):
            self.update()
        good = self.last_good
        if not good or not good.parts:
            return [], []
        cuts = [triangles(good.parts[bid], 0.05, 0.3) for bid in (prep.cut_bodies or []) if bid in good.parts]
        unions = [triangles(good.parts[bid], 0.05, 0.3) for bid in (prep.union_bodies or []) if bid in good.parts]
        return cuts, unions

    def _unconsumed_cad_prepared_parts(self) -> list:
        from ..geometry.mesh_prep import PreparedPart
        from ..geometry.tessellate import triangles

        good = self.last_good
        if not good or not good.parts:
            return []
        consumed = self._consumed_cad_bodies()
        d = self.design
        extra = []
        for b in d.bodies:
            if b.id in good.parts and b.id not in consumed:
                pts, tris = triangles(good.parts[b.id], 0.05, 0.3)
                extra.append(PreparedPart(name=b.name, points=pts, tris=tris, color=d.body_color(b), filament=b.filament))
        return extra

    def _sculpt_concept_id(self, sm) -> str:
        cid = getattr(sm, "concept_id", "") or ""
        if cid and self.concepts.clean_image_path(cid) is not None:
            return cid
        for c in reversed(self.concepts.items):
            if c.mode == "character" or c.image_file:
                p = self.concepts.clean_image_path(c.id)
                if p is not None and p.is_file():
                    return c.id
        return ""

    def _sculpt_concept_image(self, sm) -> Path | None:
        cid = self._sculpt_concept_id(sm)
        return self.concepts.clean_image_path(cid) if cid else None

    def _sculpt_ortho_views(self, sm) -> dict[str, Path]:
        cid = self._sculpt_concept_id(sm)
        return self.concepts.ortho_view_paths(cid) if cid else {}

    def _sculpt_paint_path(self, sid: str) -> Path:
        return self.sculpts_dir / f"{sid}_paint.json"

    def _load_sculpt_paint(self, sid: str, expected_source_file: str | None = None) -> dict | None:
        pp = self._sculpt_paint_path(sid)
        if not pp.is_file():
            return None
        try:
            data = json.loads(pp.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                saved_src = data.get("source_file")
                if expected_source_file and saved_src and str(saved_src) != str(expected_source_file):
                    return None
                if "rle" in data and "face_filaments" not in data:
                    data["face_filaments"] = self._decode_rle(data["rle"])
                if "pts_z" in data and "tris_z" in data and "custom_points" not in data:
                    pts_a, tris_a = self._decode_mesh_b64(str(data["pts_z"]), str(data["tris_z"]))
                    if pts_a is not None and tris_a is not None:
                        data["custom_points"] = pts_a
                        data["custom_tris"] = tris_a
            return data
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _encode_mesh_b64(points: np.ndarray, tris: np.ndarray) -> tuple[str, str]:
        import base64
        import zlib

        p_b = zlib.compress(np.asarray(points, dtype=np.float32).tobytes(), level=1)
        t_b = zlib.compress(np.asarray(tris, dtype=np.int32).tobytes(), level=1)
        return base64.b64encode(p_b).decode("ascii"), base64.b64encode(t_b).decode("ascii")

    @staticmethod
    def _decode_mesh_b64(pts_z: str, tris_z: str) -> tuple[np.ndarray | None, np.ndarray | None]:
        import base64
        import zlib

        try:
            p_arr = np.frombuffer(zlib.decompress(base64.b64decode(pts_z)), dtype=np.float32).astype(np.float64)
            t_arr = np.frombuffer(zlib.decompress(base64.b64decode(tris_z)), dtype=np.int32).copy()
            if len(p_arr) % 3 != 0 or len(t_arr) % 3 != 0:
                return None, None
            return p_arr.reshape(-1, 3), t_arr.reshape(-1, 3)
        except Exception:  # noqa: BLE001
            return None, None

    @staticmethod
    def _encode_rle(vals: list[int]) -> list[int]:
        if not vals:
            return []
        out: list[int] = []
        cur = int(vals[0])
        cnt = 1
        for v in vals[1:]:
            iv = int(v)
            if iv == cur:
                cnt += 1
            else:
                out.extend((cur, cnt))
                cur = iv
                cnt = 1
        out.extend((cur, cnt))
        return out

    @staticmethod
    def _decode_rle(rle: list[int]) -> list[int]:
        out: list[int] = []
        for i in range(0, len(rle) - 1, 2):
            out.extend([int(rle[i])] * int(rle[i + 1]))
        return out

    def _sculpt_cache_key(self, sm, raw_path: Path, color: str, c_img: Path | None, ortho_views: dict[str, Path]) -> tuple:
        good_id = id(self.last_good) if (self.last_good and self.last_good.parts) else 0
        uses_cad = bool(sm.prep.cut_bodies or sm.prep.union_bodies)
        multi_ex = self.project.printer.slots > 1
        ortho_key = tuple(sorted((k, str(v), v.stat().st_mtime) for k, v in (ortho_views or {}).items() if v.is_file()))
        pp = self._sculpt_paint_path(sm.id)
        paint_mtime = pp.stat().st_mtime if pp.is_file() else 0.0
        uv_sidecar = raw_path.with_name(f"{raw_path.stem}.uvtex.glb")
        uvtex_mtime = uv_sidecar.stat().st_mtime if uv_sidecar.is_file() else 0.0
        return (
            sm.source_file,
            raw_path.stat().st_mtime,
            uvtex_mtime,
            sm.prep.model_dump_json(),
            sm.name,
            color,
            sm.filament,
            good_id if uses_cad else 0,
            str(c_img) if c_img else "",
            ortho_key,
            multi_ex,
            paint_mtime,
        )

    def _prepared_sculpts(self):
        from ..geometry.mesh_prep import MeshPrepError, prepare_print_mesh

        out = []
        d = self.design
        multi_ex = self.project.printer.slots > 1
        for sm in d.sculpts:
            p = self.sculpts_dir / sm.source_file
            if not p.is_file():
                continue
            fil = d.filament(sm.filament)
            color = fil.color if fil else (sm.color or "#b8c2cc")
            c_img = self._sculpt_concept_image(sm)
            ortho_views = self._sculpt_ortho_views(sm)
            key = self._sculpt_cache_key(sm, p, color, c_img, ortho_views)
            paint_mtime = key[-1]
            cached = self._sculpt_cache.get(sm.id)
            if cached is None or cached[0] != key:
                cuts, unions = self._cad_tool_meshes(sm.prep)
                paint_ov = self._load_sculpt_paint(sm.id, expected_source_file=sm.source_file) if paint_mtime > 0.0 else None
                try:
                    prepared = prepare_print_mesh(
                        p, sm.prep, name=sm.name, color=color, filament=sm.filament,
                        cad_cuts=cuts, cad_unions=unions,
                        concept_image_path=c_img,
                        extra_view_paths=ortho_views or None,
                        multi_extruder=multi_ex,
                        printer_slots=self.project.printer.slots,
                        paint_override=paint_ov,
                    )
                except MeshPrepError:
                    continue
                self._sculpt_cache[sm.id] = (key, prepared)
            out.append((sm, self._sculpt_cache[sm.id][1]))
        return out

    def _ensure_paint_palette(self, base_pal: dict[int, str] | None, primary_color: str | None) -> dict[int, str]:
        from ..geometry.mesh_paint import normalize_hex

        # Never inject phantom unused slots (like a duplicate red slot 5) when the sculpt already has a real palette!
        if base_pal:
            return {int(k): normalize_hex(v) for k, v in sorted(base_pal.items(), key=lambda kv: int(kv[0]))}
        return {1: normalize_hex(primary_color, "#527292")}

    def get_sculpt_paint(self, sid: str) -> dict:
        with self.lock:
            sm = self.design.sculpt(sid)
            if sm is None:
                raise ChangeRefused(f"no sculpt {sid!r}")
            prepared = next((ps for s, ps in self._prepared_sculpts() if s.id == sid), None)
            if prepared is None or not prepared.parts:
                raise ChangeRefused(f"sculpt {sid!r} is not built")
            part0 = prepared.parts[0]
            saved = self._load_sculpt_paint(sid, expected_source_file=sm.source_file)
            pal = self._ensure_paint_palette(part0.palette, part0.color or sm.color)
            counts: dict[str, int] = {}
            if part0.face_filaments is not None and len(part0.face_filaments) == len(part0.tris):
                uniq, cnt = np.unique(part0.face_filaments, return_counts=True)
                counts = {str(int(u)): int(c) for u, c in zip(uniq, cnt)}
            else:
                counts = {"1": len(part0.tris)}
            return {
                "id": sid,
                "name": sm.name,
                "triangles": len(part0.tris),
                "palette": {str(k): v for k, v in sorted(pal.items())},
                "slot_counts": counts,
                "can_undo": bool(saved and saved.get("undo")),
                "has_custom_paint": saved is not None,
            }

    def sculpt_print_estimate(
        self,
        sid: str | None = None,
        *,
        infill_pct: float = 15.0,
        walls: int = 2,
        price_per_kg: float = 25.0,
    ) -> dict:
        """Grams per filament slot, colour swaps, purge waste, print time and cost for one sculpt (or all of them)."""
        from ..geometry.print_estimate import estimate_print

        with self.lock:
            sculpts = self._prepared_sculpts()
            if sid is not None:
                sculpts = [(sm, ps) for sm, ps in sculpts if sm.id == sid]
                if not sculpts:
                    raise ChangeRefused(f"sculpt {sid!r} is not built")
            parts = [p for _, ps in sculpts for p in ps.parts]
            palette: dict[int, str] = {}
            for sm, ps in sculpts:
                for p in ps.parts:
                    if p.palette:
                        for k, v in p.palette.items():
                            palette.setdefault(int(k), v)
                    elif p.color:
                        palette.setdefault(int(p.filament or 1), p.color)
            for f in self.design.filaments:
                palette.setdefault(int(f.slot), f.color)
            rules = self.project.data.rules
            printer = self.project.printer
            nozzle = float(printer.nozzles[0].dia) if printer.nozzles else float(rules.nozzle)
            return estimate_print(
                parts,
                palette=palette,
                printer_id=printer.id,
                printer_slots=printer.slots,
                layer_mm=float(rules.layer),
                nozzle_mm=nozzle,
                density_kg_m3=float(rules.density),
                infill_pct=infill_pct,
                walls=walls,
                price_per_kg=price_per_kg,
            )

    def _rekey_cached_sculpt(self, sm, prepared) -> None:
        """Update `_sculpt_cache[sm.id]` in-place after an interactive paint/palette/undo mutation
        so viewport strokes execute in ~25 ms without re-running `prepare_print_mesh` from scratch!"""
        raw_path = self.sculpts_dir / sm.source_file
        if not raw_path.is_file():
            self._sculpt_cache.pop(sm.id, None)
            return
        fil = self.design.filament(sm.filament)
        color = fil.color if fil else (sm.color or "#b8c2cc")
        c_img = self._sculpt_concept_image(sm)
        ortho_views = self._sculpt_ortho_views(sm)
        key = self._sculpt_cache_key(sm, raw_path, color, c_img, ortho_views)
        self._sculpt_cache[sm.id] = (key, prepared)
        self._checks = None

    def apply_sculpt_paint_stroke(
        self,
        actor: str,
        sid: str,
        *,
        mode: str,
        hit_point: list[float],
        hit_points: list[list[float]] | None = None,
        filament: int,
        from_filament: int | None = None,
        crease_deg: float = 26.0,
        radius_mm: float = 4.0,
        band_mm: float = 5.0,
        same_color_only: bool = False,
    ) -> dict:
        from ..geometry.mesh_paint import (
            brush_paint_triangles,
            bucket_fill_triangles,
            cut_color_contours_watertight,
            gap_fill_triangles,
            height_range_paint_triangles,
            pick_triangle_filament,
            smart_fill_triangles,
        )

        with self.lock:
            sm = self.design.sculpt(sid)
            if sm is None:
                raise ChangeRefused(f"no sculpt {sid!r}")
            prepared = next((ps for s, ps in self._prepared_sculpts() if s.id == sid), None)
            if prepared is None or not prepared.parts:
                raise ChangeRefused(f"sculpt {sid!r} is not built")
            part0 = prepared.parts[0]
            n_tris = len(part0.tris)
            if part0.face_filaments is not None and len(part0.face_filaments) == n_tris:
                cur_fils = np.asarray(part0.face_filaments, dtype=np.int32).copy()
            else:
                cur_fils = np.ones(n_tris, dtype=np.int32)

            if mode == "pick":
                picked = pick_triangle_filament(part0.points, part0.tris, cur_fils, hit_point)
                state = self.get_sculpt_paint(sid)
                state["picked_filament"] = int(picked)
                state["painted_triangles"] = 0
                return state

            saved = self._load_sculpt_paint(sid, expected_source_file=sm.source_file) or {}
            undo_list = list(saved.get("undo") or [])
            pal = self._ensure_paint_palette(part0.palette, part0.color or sm.color)
            slot = max(1, min(8, int(filament)))
            if mode not in ("gap_fill", "smooth_seams") and slot not in pal:
                extra_defaults = {
                    1: "#527292", 2: "#ece6d6", 3: "#e0b341", 4: "#1d2128",
                    5: "#3b82f6", 6: "#e8c15a", 7: "#9333ea", 8: "#14b8a6",
                }
                pal[slot] = extra_defaults.get(slot, "#8b95a5")

            old_pts = part0.points
            old_tris = part0.tris
            new_pts = old_pts
            new_tris = old_tris

            if mode == "brush":
                new_pts, new_tris, new_fils, n_painted = brush_paint_triangles(
                    old_pts, old_tris, cur_fils, hit_point, slot,
                    hit_points=hit_points,
                    radius_mm=radius_mm,
                    crease_deg=crease_deg,
                    same_color_only=same_color_only,
                    adaptive_subdivide=True,
                    return_geometry=True,
                )
            elif mode == "height_range":
                new_pts, new_tris, new_fils, n_painted = height_range_paint_triangles(
                    old_pts, old_tris, cur_fils, hit_point, slot,
                    hit_points=hit_points,
                    band_mm=band_mm,
                    same_color_only=same_color_only,
                    adaptive_subdivide=True,
                    return_geometry=True,
                )
            elif mode == "gap_fill":
                new_fils, n_painted = gap_fill_triangles(old_pts, old_tris, cur_fils)
            elif mode == "smooth_seams":
                import trimesh

                c_pts, c_tris, c_fils = cut_color_contours_watertight(
                    old_pts, old_tris, cur_fils, smooth_iters=2, edge_fair_iters=10,
                )
                if trimesh.Trimesh(vertices=c_pts, faces=c_tris, process=False).is_watertight:
                    new_pts, new_tris, new_fils = c_pts, c_tris, c_fils
                    n_painted = max(1, abs(len(new_tris) - len(old_tris)))
                else:
                    new_fils, n_painted = cur_fils, 0
            elif mode == "merge":
                src = max(1, min(8, int(from_filament or 0)))
                hit = cur_fils == src
                n_painted = int(hit.sum()) if src != slot else 0
                new_fils = np.where(hit, slot, cur_fils).astype(np.int32) if n_painted else cur_fils
                if n_painted > 0 and src in pal:
                    pal.pop(src, None)
            elif mode == "bucket":
                new_fils, n_painted = bucket_fill_triangles(
                    old_pts, old_tris, cur_fils, hit_point, slot,
                )
            else:
                new_fils, n_painted = smart_fill_triangles(
                    old_pts, old_tris, cur_fils, hit_point, slot,
                    crease_deg=crease_deg,
                )

            if n_painted > 0:
                topo_changed = len(new_tris) != len(old_tris)
                had_custom_geom = bool("pts_z" in saved and "tris_z" in saved)
                if topo_changed or had_custom_geom:
                    old_pz, old_tz = (
                        (str(saved["pts_z"]), str(saved["tris_z"]))
                        if (had_custom_geom and not topo_changed)
                        else self._encode_mesh_b64(old_pts, old_tris)
                    )
                    undo_entry: list[int] | dict = {
                        "rle": self._encode_rle(cur_fils.tolist()),
                        "pts_z": old_pz,
                        "tris_z": old_tz,
                    }
                else:
                    undo_entry = self._encode_rle(cur_fils.tolist())
                undo_list.append(undo_entry)
                del undo_list[:-20]

                payload: dict = {
                    "source_file": sm.source_file,
                    "palette": {str(k): v for k, v in sorted(pal.items())},
                    "rle": self._encode_rle(new_fils.tolist()),
                    "undo": undo_list,
                }
                if topo_changed or had_custom_geom:
                    npz, ntz = self._encode_mesh_b64(new_pts, new_tris)
                    payload["pts_z"] = npz
                    payload["tris_z"] = ntz

                self.sculpts_dir.mkdir(parents=True, exist_ok=True)
                self._sculpt_paint_path(sid).write_text(json.dumps(payload), encoding="utf-8")

                # Instant in-memory update (skips 5-20s full `prepare_print_mesh` rebuild!)
                part0.points = new_pts
                part0.tris = new_tris
                part0.face_filaments = new_fils
                part0.palette = dict(pal)
                part0.color = pal.get(1) or part0.color
                prepared.triangles = sum(p.triangles for p in prepared.parts)
                self._rekey_cached_sculpt(sm, prepared)
                self.rev += 1
                self.built_rev = self.rev
                if mode == "merge":
                    self.log(actor, f"Merged Slot {from_filament} into Slot {slot} on {sid} ({n_painted:,} tris)")
                else:
                    self.log(actor, f"Painted {n_painted:,} tris on {sid} (Slot {slot}, {mode})")

            state = self.get_sculpt_paint(sid)
            state["painted_triangles"] = int(n_painted)
            return state

    def update_sculpt_palette(self, actor: str, sid: str, palette_patch: dict[str, str]) -> dict:
        from ..geometry.mesh_paint import normalize_hex

        with self.lock:
            sm = self.design.sculpt(sid)
            if sm is None:
                raise ChangeRefused(f"no sculpt {sid!r}")
            prepared = next((ps for s, ps in self._prepared_sculpts() if s.id == sid), None)
            if prepared is None or not prepared.parts:
                raise ChangeRefused(f"sculpt {sid!r} is not built")
            part0 = prepared.parts[0]
            saved = self._load_sculpt_paint(sid, expected_source_file=sm.source_file) or {}
            pal = self._ensure_paint_palette(part0.palette, part0.color or sm.color)
            for k, v in palette_patch.items():
                if str(k).isdigit():
                    sl = max(1, min(8, int(k)))
                    pal[sl] = normalize_hex(v, pal.get(sl, "#527292"))
            cur_fils_arr = (
                np.asarray(part0.face_filaments, dtype=np.int32).copy()
                if (part0.face_filaments is not None and len(part0.face_filaments) == len(part0.tris))
                else np.ones(len(part0.tris), dtype=np.int32)
            )
            payload: dict = {
                "source_file": sm.source_file,
                "palette": {str(k): v for k, v in sorted(pal.items())},
                "rle": self._encode_rle(cur_fils_arr.tolist()),
                "undo": list(saved.get("undo") or []),
            }
            if "pts_z" in saved and "tris_z" in saved:
                payload["pts_z"] = saved["pts_z"]
                payload["tris_z"] = saved["tris_z"]
            self.sculpts_dir.mkdir(parents=True, exist_ok=True)
            self._sculpt_paint_path(sid).write_text(json.dumps(payload), encoding="utf-8")

            part0.face_filaments = cur_fils_arr
            part0.palette = dict(pal)
            part0.color = pal.get(1) or part0.color
            self._rekey_cached_sculpt(sm, prepared)
            self.rev += 1
            self.built_rev = self.rev
            self.log(actor, f"Updated paint palette for {sid}")
            return self.get_sculpt_paint(sid)

    def undo_sculpt_paint(self, actor: str, sid: str) -> dict:
        with self.lock:
            sm = self.design.sculpt(sid)
            if sm is None:
                raise ChangeRefused(f"no sculpt {sid!r}")
            saved = self._load_sculpt_paint(sid, expected_source_file=sm.source_file)
            if saved and saved.get("undo"):
                undo_list = list(saved["undo"])
                prev_entry = undo_list.pop()
                if isinstance(prev_entry, dict):
                    prev_rle = prev_entry.get("rle") or []
                    prev_pz = prev_entry.get("pts_z")
                    prev_tz = prev_entry.get("tris_z")
                else:
                    prev_rle = prev_entry
                    prev_pz = None
                    prev_tz = None
                payload: dict = {
                    "source_file": sm.source_file,
                    "palette": saved.get("palette") or {},
                    "rle": prev_rle,
                    "undo": undo_list,
                }
                if prev_pz and prev_tz:
                    payload["pts_z"] = prev_pz
                    payload["tris_z"] = prev_tz
                self._sculpt_paint_path(sid).write_text(json.dumps(payload), encoding="utf-8")

                cached = self._sculpt_cache.get(sid)
                prev_fils = np.asarray(self._decode_rle(prev_rle), dtype=np.int32)
                if cached is not None and cached[1].parts:
                    prepared = cached[1]
                    part0 = prepared.parts[0]
                    if prev_pz and prev_tz:
                        dp, dt = self._decode_mesh_b64(str(prev_pz), str(prev_tz))
                        if dp is not None and dt is not None and len(dt) == len(prev_fils):
                            part0.points = dp
                            part0.tris = dt
                            part0.face_filaments = prev_fils
                            prepared.triangles = sum(p.triangles for p in prepared.parts)
                            self._rekey_cached_sculpt(sm, prepared)
                        else:
                            self._sculpt_cache.pop(sid, None)
                    elif len(prev_fils) == len(part0.tris):
                        part0.face_filaments = prev_fils
                        self._rekey_cached_sculpt(sm, prepared)
                    else:
                        self._sculpt_cache.pop(sid, None)
                else:
                    self._sculpt_cache.pop(sid, None)
                self.rev += 1
                self.built_rev = self.rev
                self.log(actor, f"Undid last paint stroke on {sid}")
            return self.get_sculpt_paint(sid)

    def reset_sculpt_paint(self, actor: str, sid: str) -> dict:
        with self.lock:
            if self.design.sculpt(sid) is None:
                raise ChangeRefused(f"no sculpt {sid!r}")
            pp = self._sculpt_paint_path(sid)
            if pp.is_file():
                pp.unlink()
            self._sculpt_cache.pop(sid, None)
            self.rev += 1
            self.built_rev = self.rev
            self.log(actor, f"Reset custom paint on {sid}")
            return self.get_sculpt_paint(sid)

    def inspect_sculpt_anatomy(self, sid: str) -> dict:
        from ..geometry.mesh_prep import inspect_sculpt_anatomy_file

        with self.lock:
            sm = self.design.sculpt(sid)
            if sm is None:
                raise ChangeRefused(f"no sculpt {sid!r}")
            raw_path = self.sculpts_dir / sm.source_file
            anat = inspect_sculpt_anatomy_file(raw_path, sm.prep)
            anat["id"] = sm.id
            anat["name"] = sm.name
            anat["current_prep"] = sm.prep.model_dump()
            return anat

    def add_sculpt(self, actor: str, name: str, raw_bytes: bytes, ext: str = ".glb", concept_id: str = "",
                   prep=None, color: str | None = "#b8c2cc", filament: int | None = None,
                   replace_id: str = "", source_script: str = "", uvtex_bytes: bytes | None = None):
        from ..features.model import SculptMesh, SculptPrep
        from ..geometry.mesh_prep import prepare_print_mesh

        norm_ext = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
        if norm_ext not in (".glb", ".gltf", ".obj", ".stl", ".ply", ".3mf"):
            norm_ext = ".glb"
        with self.lock:
            trial = self.design.model_copy(deep=True)
            rep_id = (replace_id or "").strip()
            existing = trial.sculpt(rep_id) if rep_id else None
            sid = existing.id if existing is not None else trial.next_sculpt_id()
            # Keep distinct non-colliding filenames on replacement so Undo/Rollback always restores prior meshes cleanly.
            self.sculpts_dir.mkdir(parents=True, exist_ok=True)
            if existing is not None:
                n = self.rev + 1
                while (self.sculpts_dir / f"{sid}_r{n}{norm_ext}").exists():
                    n += 1
                fname = f"{sid}_r{n}{norm_ext}"
                pp_old = self._sculpt_paint_path(sid)
                if pp_old.is_file():
                    pp_old.unlink()
            else:
                fname = f"{sid}_raw{norm_ext}"
                if (self.sculpts_dir / fname).exists():
                    n = self.rev + 1
                    while (self.sculpts_dir / f"{sid}_r{n}{norm_ext}").exists():
                        n += 1
                    fname = f"{sid}_r{n}{norm_ext}"
            raw_path = self.sculpts_dir / fname
            raw_path.write_bytes(raw_bytes)
            if uvtex_bytes:
                raw_path.with_name(f"{raw_path.stem}.uvtex.glb").write_bytes(uvtex_bytes)
            if source_script:
                (self.sculpts_dir / f"{sid}_blender.py").write_text(source_script, encoding="utf-8")
                (self.sculpts_dir / f"{Path(fname).stem}_blender.py").write_text(source_script, encoding="utf-8")
            use_prep = prep if isinstance(prep, SculptPrep) else SculptPrep.model_validate(prep or {})
            cuts, unions = self._cad_tool_meshes(use_prep)
            c_img = self.concepts.clean_image_path(concept_id) if concept_id else None
            c_ortho = self.concepts.ortho_view_paths(concept_id) if concept_id else {}
            multi_ex = self.project.printer.slots > 1
            prepared = prepare_print_mesh(
                raw_path, use_prep, name=name or sid, color=color, filament=filament,
                cad_cuts=cuts, cad_unions=unions,
                concept_image_path=c_img,
                extra_view_paths=c_ortho or None,
                multi_extruder=multi_ex,
                printer_slots=self.project.printer.slots,
            )
            sm = SculptMesh(
                id=sid,
                name=(name or sid).strip(),
                source_file=fname,
                concept_id=concept_id,
                filament=filament,
                color=color,
                prep=use_prep,
                watertight=prepared.watertight,
                triangles=prepared.triangles,
                volume_mm3=round(prepared.volume_mm3, 2),
            )
            if existing is not None:
                idx = next(i for i, s in enumerate(trial.sculpts) if s.id == sid)
                trial.sculpts[idx] = sm
            else:
                trial.sculpts.append(sm)
            before_json = self.working.model_dump_json()
            label = f"Sculpt {sm.name}"
            self.undo_stack.append(Step(before_json, label, actor))
            del self.undo_stack[:-UNDO_LIMIT]
            self.redo_stack.clear()
            self._set(trial)
            self._checks = None
            self._mesh = None
            cp = self._record_checkpoint(before_json, self.working.model_dump_json(), label, actor)
            self._sculpt_cache[sid] = (
                self._sculpt_cache_key(sm, raw_path, color or "#b8c2cc", c_img, c_ortho),
                prepared,
            )
            self.built_rev = self.rev
            self.log(actor, f"Sculpted {sm.id} ({sm.name}): {sm.triangles:,} tris, watertight={sm.watertight}", checkpoint=cp.to_stage_summary())
            return sm

    def update_sculpt_prep(self, actor: str, sid: str, patch: dict):
        from ..features.model import SculptPrep
        from ..geometry.mesh_prep import prepare_print_mesh

        with self.lock:
            trial = self.design.model_copy(deep=True)
            sm = trial.sculpt(sid)
            if sm is None:
                raise ChangeRefused(f"no sculpt {sid!r}")
            raw_path = self.sculpts_dir / sm.source_file
            data = sm.prep.model_dump()
            for k, v in patch.items():
                if k in data and v is not None:
                    data[k] = v
            new_prep = SculptPrep.model_validate(data)
            if "name" in patch and patch["name"]:
                sm.name = str(patch["name"]).strip()
            if "color" in patch:
                sm.color = patch["color"]
            if "filament" in patch:
                sm.filament = patch["filament"]
            fil = trial.filament(sm.filament)
            color = fil.color if fil else (sm.color or "#b8c2cc")
            cuts, unions = self._cad_tool_meshes(new_prep)
            c_img = self._sculpt_concept_image(sm)
            c_ortho = self._sculpt_ortho_views(sm)
            multi_ex = self.project.printer.slots > 1
            pp = self._sculpt_paint_path(sid)
            paint_ov = self._load_sculpt_paint(sid) if pp.is_file() else None
            prepared = prepare_print_mesh(
                raw_path, new_prep, name=sm.name, color=color, filament=sm.filament,
                cad_cuts=cuts, cad_unions=unions,
                concept_image_path=c_img,
                extra_view_paths=c_ortho or None,
                multi_extruder=multi_ex,
                printer_slots=self.project.printer.slots,
                paint_override=paint_ov,
            )
            sm.prep = new_prep
            sm.watertight = prepared.watertight
            sm.triangles = prepared.triangles
            sm.volume_mm3 = round(prepared.volume_mm3, 2)
            before_json = self.working.model_dump_json()
            label = f"Prep {sm.name}"
            self.undo_stack.append(Step(before_json, label, actor))
            del self.undo_stack[:-UNDO_LIMIT]
            self.redo_stack.clear()
            self._set(trial)
            self._sculpt_cache[sid] = (
                self._sculpt_cache_key(sm, raw_path, color, c_img, c_ortho),
                prepared,
            )
            self._checks = None
            self._mesh = None
            self.built_rev = self.rev
            cp = self._record_checkpoint(before_json, self.working.model_dump_json(), label, actor)
            self.log(actor, f"Updated print prep for {sm.id} ({sm.name})", checkpoint=cp.to_stage_summary())
            return sm

    def delete_sculpt(self, actor: str, sid: str) -> None:
        with self.lock:
            trial = self.design.model_copy(deep=True)
            if trial.sculpt(sid) is None:
                raise ChangeRefused(f"no sculpt {sid!r}")
            trial.sculpts = [s for s in trial.sculpts if s.id != sid]
            before_json = self.working.model_dump_json()
            label = f"Delete sculpt {sid}"
            self.undo_stack.append(Step(before_json, label, actor))
            del self.undo_stack[:-UNDO_LIMIT]
            self.redo_stack.clear()
            self._set(trial)
            self._sculpt_cache.pop(sid, None)
            self._checks = None
            self._mesh = None
            self.built_rev = self.rev
            cp = self._record_checkpoint(before_json, self.working.model_dump_json(), label, actor)
            self.log(actor, f"Removed sculpt {sid}", checkpoint=cp.to_stage_summary())

    def export_current(self, fmt: str, path: Path) -> Path:
        """Export either Character Mode sculpted meshes (plus any hybrid CAD parts) or Engineer Mode OpenCascade solids."""
        from ..export import export
        from ..geometry.mesh_prep import export_prepared_meshes

        with self.lock:
            good = self.last_good
            sculpts = self._prepared_sculpts()
            if sculpts:
                parts = [p for _, ps in sculpts for p in ps.parts] + self._unconsumed_cad_prepared_parts()
                return export_prepared_meshes(parts, self.project.printer, fmt, path, self.project.data.name, self.design)
            names = {b.id: b.name for b in self.design.bodies}
            colors = {b.id: self.design.body_color(b) for b in self.design.bodies}
            return export(good.parts if good else {}, names, self.project.printer, fmt, path,
                          self.project.data.name, colors, self.design)

    # ---------- concepts ----------

    def propose_concept(self, actor: str, **kw) -> Concept:
        with self.lock:
            c = self.concepts.propose(actor=actor, **kw)
            self.log(actor, f"Concept {c.id}: {c.title} (waiting for your answer)")
            return c

    def generate_image(self, actor: str, **kw) -> GeneratedImage:
        # Not under the lock: a picture takes seconds to come back, and the design can change meanwhile.
        img = self.images.generate(actor=actor, **kw)
        self.log(actor, f"Image {img.id}: {img.prompt[:80]} (~${img.cost_usd:.2f})")
        return img

    def upload_image(self, data: bytes, ext: str, note: str = "", actor: str = design_ops.USER) -> GeneratedImage:
        with self.lock:
            img = self.images.add_upload(data=data, ext=ext, note=note, actor=actor)
            self.log(actor, f"Uploaded reference image {img.id}: {img.prompt[:80]}")
            return img

    def delete_image(self, iid: str, actor: str = design_ops.USER) -> None:
        with self.lock:
            self.images.delete(iid)
            self.log(actor, f"Removed image {iid}")

    def answer_concept(self, cid: str, decision: str, note: str = "") -> Concept:
        with self.lock:
            c = self.concepts.respond(cid, decision, note)  # type: ignore[arg-type]
            verdict = "approved" if c.status == "approved" else "changes asked"
            self.log(design_ops.USER, f"Concept {c.id} {verdict}" + (f": {c.note}" if c.note else ""))
            return c

    def checks(self) -> dict:
        """The print checks of the last good build, worked out once per build (and palette and printer): requests that
        arrive while they run wait and share the result, and always get the newest build's."""
        from ..validate import validate

        with self._checks_lock:
            with self.lock:
                good, design = self.last_good, self.design
                sculpt_sig = json.dumps([s.model_dump() for s in design.sculpts])
                key = (id(good), design.model_dump_json(include={"filaments", "bodies"}), sculpt_sig,
                       self.project.data.settings.printer, repr(self.project.data.rules))
                stale = bool(self.pending())
                sculpts = self._prepared_sculpts()
            if self._checks is None or self._checks[0] != key:
                rep = validate(good, self.project.data.rules, self.project.printer, design=design).to_dict()
                if sculpts:
                    from ..geometry.mesh_prep import analyze_sculpt_printability

                    bed = self.project.printer.bed
                    max_ov = float(self.project.data.rules.max_overhang)
                    all_ok = all(ps.watertight for _, ps in sculpts)
                    total_tris = sum(ps.triangles for _, ps in sculpts)
                    total_vol = sum(ps.volume_mm3 for _, ps in sculpts)
                    mass_g = total_vol * float(self.project.data.rules.density) * 1e-6  # solid, g
                    try:
                        from ..geometry.print_estimate import estimate_print

                        _pr_nozzle = (
                            float(self.project.printer.nozzles[0].dia) if self.project.printer.nozzles
                            else float(self.project.data.rules.nozzle)
                        )
                        est = estimate_print(
                            [p for _, ps in sculpts for p in ps.parts],
                            printer_id=self.project.printer.id,
                            printer_slots=self.project.printer.slots,
                            layer_mm=float(self.project.data.rules.layer),
                            nozzle_mm=_pr_nozzle,
                            density_kg_m3=float(self.project.data.rules.density),
                        )
                    except Exception:  # noqa: BLE001
                        est = None
                    bmin = [min(ps.bbox_min[i] for _, ps in sculpts) for i in range(3)]
                    bmax = [max(ps.bbox_max[i] for _, ps in sculpts) for i in range(3)]
                    dims = [bmax[i] - bmin[i] for i in range(3)]
                    fits = dims[0] <= bed[0] and dims[1] <= bed[1] and dims[2] <= bed[2]

                    all_sculpt_parts = [p for _, ps in sculpts for p in ps.parts]
                    _pr_nozzle = (
                        float(self.project.printer.nozzles[0].dia) if self.project.printer.nozzles
                        else float(self.project.data.rules.nozzle)
                    )
                    pr = analyze_sculpt_printability(all_sculpt_parts, max_overhang_deg=max_ov)
                    try:
                        from ..geometry.print_estimate import analyze_thin_features
                        thin = analyze_thin_features(all_sculpt_parts, nozzle_mm=_pr_nozzle)
                    except Exception:  # noqa: BLE001
                        thin = None
                    n_comp = pr["component_count"]
                    n_seat = pr["seated_count"]
                    n_float = pr["floating_count"]
                    bed_area = pr["total_bed_area_mm2"]
                    min_comp_area = pr["min_component_bed_area_mm2"]
                    if n_float > 0 or bed_area < 20.0:
                        bed_status = "fail"
                        bed_detail = (
                            f"{n_float} of {n_comp} part(s)/segment(s) float above Z=0 build plate "
                            f"(bed contact {bed_area:.0f} mm²) — increase flatten_bottom_mm or re-seat on bed"
                        )
                    elif min_comp_area < 12.0:
                        bed_status = "warn"
                        bed_detail = (
                            f"All {n_seat}/{n_comp} part(s) touch Z=0 ({bed_area:.0f} mm² total), "
                            f"but smallest segment pad is {min_comp_area:.1f} mm² (brim or wider flatten recommended)"
                        )
                    else:
                        bed_status = "ok"
                        bed_detail = (
                            f"All {n_seat}/{n_comp} segment(s) seated flat on Z=0 ({bed_area:.0f} mm² bed contact)"
                            if n_comp > 1
                            else f"Flat on Z=0 build plate ({bed_area:.0f} mm² first-layer contact)"
                        )

                    ov_area = pr["overhang_area_mm2"]
                    ov_pct = float(pr.get("overhang_pct") or 0.0)
                    ov_deg = float(pr.get("overhang_deg") or max_ov)
                    ov_status = "warn" if (ov_area > 180.0 and ov_pct >= 2.0) or ov_area > 400.0 else "ok"
                    ov_detail = (
                        f"{ov_area:.0f} mm² ({ov_pct:.1f}% of surface) steeper than {ov_deg:.0f}° — enable Organic/Tree supports in slicer, or click Fix It to clean spikes / adjust pose"
                        if ov_status == "warn"
                        else f"Self-supporting (< {ov_deg:.0f}° overhang budget)"
                    )

                    sculpt_findings = [
                        {
                            "stage": "part", "code": "manifold", "title": "Watertight mesh",
                            "status": "ok" if all_ok else "fail",
                            "detail": f"{total_tris:,} triangles, closed solid" if all_ok else "Non-manifold edges found",
                            "value": total_tris, "quantity": "count", "refs": [sm.id for sm, _ in sculpts], "points": [],
                        },
                        {
                            "stage": "part", "code": "bed_contact", "title": "Bed adhesion & Z=0 seating",
                            "status": bed_status,
                            "detail": bed_detail,
                            "value": bed_area, "quantity": "area", "refs": [sm.id for sm, _ in sculpts], "points": [],
                        },
                        {
                            "stage": "part", "code": "overhang", "title": "Overhangs",
                            "status": ov_status,
                            "detail": ov_detail,
                            "value": ov_area, "quantity": "area", "refs": [sm.id for sm, _ in sculpts], "points": [],
                        },
                        *(
                            [{
                                "stage": "part", "code": "thin_walls", "title": "Thin features",
                                "status": "warn" if (thin["thin_pct"] >= 1.5 or (thin["thin_pct"] >= 0.8 and thin["thin_area_mm2"] >= 60.0)) else "ok",
                                "detail": (
                                    f"{thin['thin_pct']:.1f}% of surface ({thin['thin_area_mm2']:.0f} mm²) thinner than {thin['min_wall_mm']:.1f} mm "
                                    f"(2× {thin['nozzle_mm']:.2g} mm nozzle; min ~{thin['min_thickness_mm']:.2f} mm) — scale up or thicken fragile tips"
                                    if (thin["thin_pct"] >= 1.5 or (thin["thin_pct"] >= 0.8 and thin["thin_area_mm2"] >= 60.0))
                                    else f"Wall thickness clears {thin['min_wall_mm']:.1f} mm minimum (2× {thin['nozzle_mm']:.2g} mm nozzle)"
                                ),
                                "value": thin["min_thickness_mm"] if thin["min_thickness_mm"] is not None else thin["min_wall_mm"],
                                "quantity": "length", "refs": [sm.id for sm, _ in sculpts], "points": [],
                            }]
                            if thin is not None else []
                        ),
                        *(
                            [{
                                "stage": "part", "code": "filament_slots", "title": "Filament slots",
                                "status": "warn",
                                "detail": (
                                    f"Uses {len(est['slots'])} painted colours, but {self.project.printer.name} has "
                                    f"{self.project.printer.slots} slot{'s' if self.project.printer.slots != 1 else ''} — "
                                    "merge an accent slot in Color & Export"
                                ),
                                "value": len(est["slots"]), "quantity": "count",
                                "refs": [sm.id for sm, _ in sculpts], "points": [],
                            }]
                            if (est is not None and len(est.get("slots") or []) > int(self.project.printer.slots))
                            else []
                        ),
                        {
                            "stage": "part", "code": "bed", "title": "Fits the bed",
                            "status": "ok" if fits else "fail",
                            "detail": f"{dims[0]:.1f} × {dims[1]:.1f} × {dims[2]:.1f} mm (bed {bed[0]:.0f} × {bed[1]:.0f} × {bed[2]:.0f} mm)",
                            "value": None, "quantity": None, "refs": [], "points": [],
                        },
                        {
                            "stage": "part", "code": "mass", "title": "Filament",
                            "status": "ok",
                            "detail": (
                                f"~{est['model_g']:.0f} g printed at {est['assumptions']['infill_pct']:.0f}% infill"
                                + (f" + ~{est['purge_g']:.0f} g purge ({est['swaps']:,} colour swaps)" if est["purge_g"] > 0 else "")
                                + f" · {mass_g:.0f} g if solid ({total_vol / 1000:.1f} cm³)"
                            ) if est else f"~{mass_g:.0f} g if solid ({total_vol / 1000:.1f} cm³)",
                            "value": round(est["total_g"] if est else mass_g, 1), "quantity": "mass", "refs": [], "points": [],
                        },
                    ]
                    if not (good and good.parts):
                        rep["part"] = sculpt_findings
                    else:
                        rep["part"] = [*rep.get("part", []), *sculpt_findings]
                    # Recompute summary counts across all active findings so Character Mode never shows a stale fail badge!
                    all_f = [*rep.get("preflight", []), *rep.get("part", [])]
                    rep["counts"] = {
                        "ok": sum(1 for item in all_f if item.get("status") == "ok"),
                        "warn": sum(1 for item in all_f if item.get("status") == "warn"),
                        "fail": sum(1 for item in all_f if item.get("status") == "fail"),
                    }
                self._checks = (key, rep)
            return self._checks[1] | {"stale": stale}

    def render(self, view: str = "iso", size: int = 640) -> bytes:
        """A picture of the last good part from a standard view, or of one plate of the print layout: "plate2" (iso),
        "plate2-top" (from above), with the bed under it; "plate2-bottom" (from below, without the bed) shows the faces
        that print on the bed."""
        from ..geometry.mesh_prep import render_prepared_meshes
        from ..geometry.render import render

        with self.lock:
            good = self.last_good
            sculpts = self._prepared_sculpts()
            bodies = []
            colors = {b.id: self.design.body_color(b) for b in self.design.bodies}
            if (m := re.fullmatch(r"plate(\d+)(?:-(\w+))?", view)) is not None:
                from build123d import Box, Location

                bed = self.project.printer.bed
                if good is not None:
                    lay = self._resolved()[1]
                    bodies = [(s, colors.get(b)) for p in lay.placed if p.item.plate == int(m[1]) for b, s in p.parts]
                view = m[2] or "iso"
                if view != "bottom":  # from below, the bed would hide the faces that print on it
                    bodies.append((Location((bed[0] / 2, bed[1] / 2, -0.5)) * Box(bed[0], bed[1], 1), "#44484f"))
            elif sculpts:
                parts = [p for _, ps in sculpts for p in ps.parts] + self._unconsumed_cad_prepared_parts()
                return render_prepared_meshes(parts, view, size)
            elif good is not None and good.parts:
                bodies = [(shape, colors.get(bid)) for bid, shape in good.parts.items()]
        return render(bodies, view, size)

    def _resolved(self):
        """The print layout resolved against the last good part (caller holds the lock and has a good part). Worked out
        only when something asks for it, then kept until the part, the layout or the printer changes."""
        from ..export.layout import resolve

        bed = self.project.printer.bed
        key = (id(self.last_good), json.dumps([p.model_dump() for p in self.design.layout]),
               json.dumps([p.model_dump() for p in self.design.plates]), tuple(bed))
        if self._layout is None or self._layout[0] != key:
            self._layout = (key, resolve(self.design, self.last_good.parts, (bed[0], bed[1])), {})
        return self._layout

    def layout(self) -> dict:
        """The print layout as it would be exported: each plate's objects and their boxes, problems, and the solids
        of the last good part that no item takes yet (with their centres in the assembled model)."""
        from ..export.layout import report

        with self.lock:
            if self.last_good is None:
                return {"plates": [], "problems": ["nothing is built"], "unplaced": [], "bed": None}
            bed = self.project.printer.bed
            return report(self._resolved()[1], self.design) | {"bed": [bed[0], bed[1]]}

    def plate_mesh(self, n: int) -> dict:
        """One plate's objects for the view: per part its body, colour and triangles (base64 little-endian float32
        positions and uint32 indices) in plate coordinates, with the bed size and the plate's tower spot."""
        import base64

        from ..export.layout import TOWER
        from ..geometry.tessellate import triangles

        with self.lock:
            if self.last_good is None:
                raise ValueError("nothing is built")
            _, lay, meshes = self._resolved()
            colors = {b.id: self.design.body_color(b) for b in self.design.bodies}
            if n not in meshes:
                b64 = lambda a: base64.b64encode(a.tobytes()).decode()  # noqa: E731
                objs = []
                for p in lay.placed:
                    if p.item.plate != n:
                        continue
                    parts = []
                    for bid, shape in p.parts:
                        pts, tris = triangles(shape, 0.05, 0.3)
                        parts.append({"body": bid, "positions": b64(pts.astype("<f4")), "indices": b64(tris.astype("<u4"))})
                    objs.append({"id": p.item.id, "name": p.item.name, "copy": p.copy, "box": list(p.box),
                                 "parts": parts})
                meshes[n] = objs
            bed = self.project.printer.bed
            pl = self.design.plates[n - 1] if n <= len(self.design.plates) else None
            return {"plate": n, "bed": [bed[0], bed[1]], "tower": pl.tower if pl else None, "tower_size": TOWER,
                    "objects": [{**o, "parts": [{**q, "color": colors.get(q["body"])} for q in o["parts"]]}
                                for o in meshes[n]]}

    def faces(self, body: str = "B1") -> list[dict]:
        """The shown part's faces, compactly: what the AI needs to pick one (index, name, type, centre, normal, area)."""
        from build123d import GeomType

        good = self.last_good
        shape = good.parts.get(body) if good else None
        if shape is None:
            return []
        names = good.body_names.get(body, [])
        out = []
        for i, f in enumerate(shape.faces()):
            c = f.center()
            item = {"index": i, "name": names[i] if i < len(names) else None, "type": f.geom_type.name.lower(),
                    "center": [round(c.X, 2), round(c.Y, 2), round(c.Z, 2)], "area": round(f.area, 1)}
            if f.geom_type == GeomType.PLANE:
                n = f.normal_at()
                item["normal"] = [round(n.X, 3), round(n.Y, 3), round(n.Z, 3)]
            out.append(item)
        return out

    # ---------- what the UI and the AI read ----------

    def tree(self) -> dict:
        with self.lock:
            d = self.design
            p = plan(d, self.project.data.rules)
            r = p.resolved
            hashes = p.hashes()
            stale = {k for k, h in hashes.items() if self.built_hashes.get(k) != h}
            last = {f.id: f for f in (self.last.features if self.last else [])}

            params = []
            for prm in d.parameters:
                err = r.errors.get(f"param:{prm.name}")
                val = r.values.get(prm.name)
                status = "fail" if err else ("stale" if self.built_params.get(prm.name) != val else "ok")
                params.append({"name": prm.name, "quantity": prm.quantity, "expr": prm.expr, "value": val,
                               "comment": prm.comment, "relation": prm.quantity != "text" and not _literal(prm.expr),
                               "status": status, "error": err,
                               "users": sorted(r.users.get(prm.name, set())), "inputs": sorted(r.inputs.get(f"param:{prm.name}", set()))})

            features = []
            for i, (fi, fp) in enumerate(zip(d.features, p.features)):
                built = last.get(fi.id)
                if fi.id in stale:
                    status, message = "stale", "inputs changed since the last update"
                elif built is not None:
                    status, message = built.status, built.error or built.message
                else:
                    status, message = "stale", None
                features.append({
                    "id": fi.id, "kind": fi.kind, "label": FEATURE_LABEL.get(fi.kind, fi.kind), "index": i, "body": fi.body,
                    "status": status, "message": message, "error": (built.error if built else None) or fp.error,
                    "locked": fi.locked, "suppressed": fi.suppressed, "params": fp.params, "exprs": fi.exprs,
                    "refs": fi.refs, "edges": [e.model_dump() for e in fi.edges], "faces": [f.model_dump() for f in fi.faces],
                    "inputs": sorted(r.inputs.get(f"feature:{fi.id}", set())),
                    "driven": built.driven if built else {},
                })

            sketches = []
            built_sk = self.last.sketch_status if self.last else {}
            sk_err = self.last.sketch_errors if self.last else {}
            for sk in d.sketches:
                status = "stale" if sk.id in stale else built_sk.get(sk.id, "stale")
                sketches.append({"id": sk.id, "name": sk.name, "status": status,
                                 "error": sk_err.get(sk.id) or p.sketches[sk.id].error,
                                 "placement": sk.placement.model_dump(), "dof": sk.report.dof if sk.report else None,
                                 "used_by": [f.id for f in d.features if sk.id in f.refs.values()],
                                 "inputs": sorted(r.inputs.get(f"sketch:{sk.id}", set()))})

            rank = {"ok": 0, "warn": 1, "skipped": 2, "fail": 3, "stale": 4}
            bodies = []
            for b in d.bodies:
                mine = [f for f in features if f["body"] == b.id]
                worst = max((f["status"] for f in mine), key=lambda s: rank.get(s, 0), default="ok")
                fed = [f["id"] for f in features if b.id in (f["params"].get("into"), f["params"].get("tool")) and f["body"] != b.id]
                bodies.append({"id": b.id, "name": b.name, "color": d.body_color(b), "own_color": b.color,
                               "filament": b.filament, "status": worst, "features": [f["id"] for f in mine], "fed_by": fed})

            pending = [k for k in hashes if k in stale]
            failed = bool(self.last and not self.last.complete)
            return {
                "name": self.project.data.name, "slug": self.project.slug, "dirty": self.dirty,
                "undo": self.undo_stack[-1].label if self.undo_stack else None,
                "redo": self.redo_stack[-1].label if self.redo_stack else None,
                "rev": self.rev, "built_rev": self.built_rev, "building": self._building, "mode": self.mode,
                "creation_mode": self.project.data.settings.creation_mode,
                "direct_build": self.project.data.settings.direct_build,
                "pending": pending, "pending_count": len(pending), "stale": bool(pending), "failed": failed,
                "exportable": (not pending and not failed and self.last_good is not None) or bool(d.sculpts),
                "rollback": d.rollback, "params": params, "features": features, "sketches": sketches, "bodies": bodies,
                "sculpts": [s.model_dump() for s in d.sculpts],
                "errors": r.errors, "filaments": [f.model_dump() for f in d.filaments],
                "variants": [v.model_dump() for v in d.variants], "colorways": [c.model_dump() for c in d.colorways],
                "references": [x.model_dump() for x in d.references],
                "print_layout": {"items": len(d.layout),
                                 "plates": max([len(d.plates), *(p.plate for p in d.layout)]) if d.layout else 0},
            }

    def part(self) -> dict:
        """The last good part, one mesh per body (meshes cached until the next good update; names and colours current)."""
        from ..geometry.mesh_prep import to_viewer_mesh

        with self.lock:
            good = self.last_good
            if self._mesh is None or self._mesh[0] != id(good):
                meshes = {}
                for bid, shape in (good.parts if good else {}).items():
                    m = mesh_shape(shape, bid).to_dict()
                    m["face_names"] = good.body_names.get(bid, [])
                    meshes[bid] = m
                self._mesh = (id(good), meshes)
            meshes = self._mesh[1]
            d = self.design
            consumed = self._consumed_cad_bodies()
            bodies = [{"id": b.id, "name": b.name, "color": d.body_color(b), "mesh": meshes[b.id]}
                      for b in d.bodies if b.id in meshes and b.id not in consumed]
            sculpt_vol = 0.0
            for sm, prepared in self._prepared_sculpts():
                sculpt_vol += prepared.volume_mm3
                for idx, p in enumerate(prepared.parts):
                    bid = sm.id if idx == 0 else f"{sm.id}_{idx + 1}"
                    bodies.append({"id": bid, "name": p.name or sm.name, "color": p.color, "mesh": to_viewer_mesh(p, bid)})
            pending = self.pending()
            total_vol = (good.volume if good else 0.0) + sculpt_vol
            total_mass = (good.mass if good else 0.0) + sculpt_vol * 1.24e-6
            return {"bodies": bodies, "volume": total_vol, "mass": total_mass,
                    "rev": self.rev, "built_rev": self.built_rev, "building": self._building, "stale": bool(pending),
                    "failed": bool(self.last and not self.last.complete)}


def _literal(expr: str) -> bool:
    try:
        float(expr)
        return True
    except ValueError:
        return False
