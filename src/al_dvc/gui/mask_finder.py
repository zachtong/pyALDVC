"""Regions that cannot be tracked, proposed by the search and chosen by the user.

:class:`MaskFinder` runs the texture search (:mod:`al_dvc.mask`) on the current frame off the UI
thread and holds what it found: candidate regions, each one either excluded from the mask or kept.
The search only proposes; the slice viewer draws the candidates and a click on one toggles it, the
finder dialog lists them, and :meth:`MaskFinder.apply` turns the choice into one replayable operation
of the mask history (:func:`al_dvc.gui.mask_editor.texture_op`).

The candidates belong to the frame they were found on (by its identity, not its row): changing the
frame or the sequence drops them, and a search that ends on another frame is discarded.

Teaching by painting (:mod:`al_dvc.mask.painted`): with a paint tool chosen, a drag on the slices adds a
stroke "leave out" or "keep"; :meth:`MaskFinder.learn` searches again, now learnt from the strokes (with
``auto_learn`` every stroke does). What
a stroke does not change is not computed again: the texture measurement and the block features are kept
per frame and settings, the trained probability per set of strokes, so a stroke costs a training and a
prediction, and a new sensitivity only the regions. A stroke that arrives while a search runs is queued
and learnt from when it ends. Strokes belong to their frame too.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, QThread, Signal

from .mask_editor import labels_in, texture_op

logger = logging.getLogger(__name__)

KEPT, EXCLUDED = 1, 2  # classes of a candidate voxel on the slices (0: not a candidate)
MEASURE_SHARE = 0.85  # share of the progress bar the texture measurement takes in a full search
TOOLS = ("leave", "keep", "erase")  # the paint tools; None: a click on the slices toggles a candidate
DEFAULT_BRUSH = 4.0  # voxels

__all__ = [
    "EXCLUDED",
    "KEPT",
    "TOOLS",
    "Candidates",
    "MaskFinder",
    "TextureMaskWorker",
    "field_key",
    "label_projection",
    "stroke_distance",
]


def label_projection(labels: NDArray) -> NDArray:
    """``(ny, nx)``: the label met first when looking through the volume along z; 0 where there is none.

    The picture of every candidate at once. One slice at a time, so nothing volume-sized is allocated.
    """
    out = np.zeros(labels.shape[1:], dtype=labels.dtype)
    for z in range(labels.shape[0] - 1, -1, -1):  # backwards: the lowest z wins
        plane = labels[z]
        np.copyto(out, plane, where=plane != 0)
    return out


def stroke_distance(stroke, h: float, v: float) -> float:
    """Distance from the point ``(h, v)`` of the stroke's slice to the stroke's path."""
    pts = stroke.points if len(stroke.points) > 1 else stroke.points * 2
    best = math.inf
    for (h0, v0), (h1, v1) in zip(pts[:-1], pts[1:]):
        dh, dv = h1 - h0, v1 - v0
        seg2 = dh * dh + dv * dv
        t = 0.0 if seg2 == 0.0 else min(max(((h - h0) * dh + (v - v0) * dv) / seg2, 0.0), 1.0)
        best = min(best, math.hypot(h - (h0 + t * dh), v - (v0 + t * dv)))
    return best


def field_key(uid: str, voxel_size, params) -> tuple:
    """What a texture measurement depends on: the frame, the voxel size, and the parameters other than the
    sensitivity and the size floor (which only decide what is made of it)."""
    feature = None if params is None or params.feature_size is None else tuple(params.feature_size)
    scale = None if params is None else params.scale
    normalise = bool(params is not None and params.normalise_slices)
    multiscale = bool(params is None or params.multiscale)  # measures fine blocks as well
    return (str(uid), tuple(float(v) for v in voxel_size), scale, normalise, feature, multiscale)


class TextureMaskWorker(QThread):
    """The texture search on a worker thread, with stage progress and a cancel between stages.

    The search has two parts: measuring the texture level of the volume (the long one, a pass over
    every voxel) and finding the regions in it for a sensitivity (short). With ``field`` -- the
    measurement of an earlier search with the same settings -- only the second part runs, which is
    what makes the sensitivity an adjustment and not a new search.
    """

    progress = Signal(float, str)
    finished_result = Signal(object)  # al_dvc.mask.TextureMaskResult
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        volume,
        voxel_size,
        params,
        uid: str,
        parent=None,
        field=None,
        strokes=(),
        paint=None,
        features=None,
        painted=None,
    ) -> None:
        super().__init__(parent)
        self._volume = volume
        self._voxel_size = tuple(float(v) for v in voxel_size)
        self._params = params
        self.uid = str(uid)
        self.key = field_key(uid, voxel_size, params)
        self.field = field  # al_dvc.mask.TextureField: given, or measured here
        self.strokes = tuple(strokes)  # learn from these; none: the texture search
        self.paint = paint  # al_dvc.mask.painted.PaintParams
        self.features = features  # al_dvc.mask.painted.BlockFeatures: given, or computed here when painting
        self.painted = painted  # (1 - p on the blocks, PaintedModel): given for these strokes, or learnt here
        self.projection: NDArray | None = None  # label_projection of the result, made here and not on the UI thread
        self._stop = False

    def cancel(self) -> None:
        self._stop = True

    def _search(self):
        from al_dvc.mask import TextureMaskCancelled, TextureMaskParams, segment_field
        from al_dvc.mask import painted as pm

        params = self._params if self._params is not None else TextureMaskParams()

        def stopped() -> bool:
            return self._stop

        start = 0.0
        if self.field is None:
            self.field = pm.texture_field(
                self._volume,
                self._voxel_size,
                params.scale,
                params.feature_size,
                params.normalise_slices,
                fine=params.multiscale,
                progress=lambda f, stage: self.progress.emit(MEASURE_SHARE * float(f), stage),
                cancelled=stopped,
            )
            start = MEASURE_SHARE
        self._volume = None  # the rest works on the measurement: the frame can be released
        field = self.field
        if self.strokes:
            if self.features is None:
                self.progress.emit(start, pm.STAGE_FEATURES)
                self.features = pm.block_features(field, self.paint.budget_mb * 1e6)
            if self._stop:
                raise TextureMaskCancelled()
            if self.painted is None:
                self.progress.emit(start, pm.STAGE_TRAIN)
                model = pm.train_painted(field, self.features, self.strokes, self.paint)
                self.progress.emit(start, pm.STAGE_PREDICT)
                self.painted = (pm.painted_level(field, self.features, model, self.paint), model)
            if self._stop:
                raise TextureMaskCancelled()
            cells = pm.painted_cells(self.strokes, field, 1)
            level = pm.taught_level(field, self.painted[0], params.sensitivity, cells)
            # learnt from the strokes at the scale; the regions below it are added and the strokes decide them
            field = replace(field, level=level, notes=field.notes + ("painted",), cache={})
        result = segment_field(
            field,
            params,
            progress=lambda f, stage: self.progress.emit(start + (1.0 - start) * float(f), stage),
            cancelled=stopped,
        )
        return pm.strokes_decide(result, self.strokes) if self.strokes else result

    def run(self) -> None:  # noqa: D401 - QThread entry point
        try:
            result = self._search()
        except Exception as exc:
            if self._stop:  # the search's own cancellation, whatever it raises
                self.cancelled.emit()
                return
            logger.exception("The search for regions without texture failed")
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        if self._stop:
            self.cancelled.emit()
            return
        try:
            self.projection = label_projection(result.labels)
        except Exception:  # the overview is a convenience: the result stands without it
            logger.exception("The overview of the candidate regions could not be made")
        self.finished_result.emit(result)


@dataclass
class Candidates:
    """What a search found on one frame and which of its regions the user excludes."""

    uid: str  # identity of the frame
    result: Any  # al_dvc.mask.TextureMaskResult
    voxel_size: tuple[float, float, float]
    excluded: set[int] = field(default_factory=set)
    projection: NDArray | None = None  # (ny, nx) label seen first along z: every candidate in one picture
    background: NDArray | None = None  # (rows, columns) grey values seen along z, on the coarse grid of the search
    strokes: tuple = ()  # the strokes the regions were learnt from; () for the texture search
    paint: Any = None  # their al_dvc.mask.painted.PaintParams
    model: Any = None  # their al_dvc.mask.painted.PaintedModel: what the classifier learnt from

    @property
    def labels(self) -> NDArray:
        return self.result.labels

    @property
    def regions(self) -> tuple:
        return tuple(self.result.regions)

    def classes(self) -> NDArray[np.uint8]:
        """Look-up table indexed by label: 0 for the material, :data:`KEPT` or :data:`EXCLUDED` for a candidate."""
        top = max((int(r.label) for r in self.regions), default=0)
        lut = np.zeros(top + 1, dtype=np.uint8)
        for r in self.regions:
            lut[int(r.label)] = EXCLUDED if int(r.label) in self.excluded else KEPT
        return lut

    def excluded_voxels(self) -> int:
        return sum(int(r.voxels) for r in self.regions if int(r.label) in self.excluded)


class MaskFinder(QObject):
    """The search for regions without texture on the current frame, and the user's choice among them."""

    changed = Signal()  # candidates found, dropped, or one of them toggled
    search_state = Signal(str)  # "started" | "finished" | "cancelled" | "failed"
    progress = Signal(float, str)
    strokes_changed = Signal()  # a stroke painted, erased, undone or cleared
    tool_changed = Signal()  # the paint tool or the brush

    def __init__(self, state) -> None:
        from al_dvc.mask.painted import PaintParams

        super().__init__(state)
        self._state = state
        self._worker: TextureMaskWorker | None = None
        self._field: tuple | None = None  # (key, TextureField) of the last measurement: a grid of blocks, small
        self._features: tuple | None = None  # (key, PaintParams, BlockFeatures) of the last painted search
        self._painted: tuple | None = None  # (key, strokes, PaintParams, (1 - p, model)) of the last strokes
        self._voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self._params = None  # of the last search: a stroke searches again with them
        self._pending = False  # strokes changed while a search ran: search again when it ends
        self.candidates: Candidates | None = None
        self.strokes: list = []  # al_dvc.mask.painted.Stroke, in the order painted, on the frame _strokes_uid
        self._strokes_uid: str | None = None
        self.tool: str | None = None  # one of TOOLS; None: clicks on the slices toggle candidates
        self.brush: float = DEFAULT_BRUSH
        # learn from the strokes only when asked (the "learn" button): a user painting several strokes does not
        # want a search after each; with this on, every stroke searches again
        self.auto_learn: bool = False
        self.paint = PaintParams()
        state.current_frame_changed.connect(lambda _i: self._drop_if_stale())
        state.volumes_changed.connect(self._drop_if_stale)

    # ------------------------------------------------------------------ the frame the candidates belong to
    def _current_uid(self) -> str | None:
        volumes, i = self._state.volumes, self._state.current_frame
        return volumes[i].uid if 0 <= i < len(volumes) else None

    def _drop_if_stale(self) -> None:
        uid = self._current_uid()
        if self._field is not None and self._field[0][0] != uid:
            self._field = None
            self._features = None
            self._painted = None
        if self.strokes and self._strokes_uid != uid:  # painted on another frame: meaningless here
            self.strokes = []
            self._painted = None
            self.strokes_changed.emit()
        if self.candidates is not None and self.candidates.uid != uid:
            self.clear()

    def visible(self) -> Candidates | None:
        """The candidates to draw: those of the frame on screen."""
        cand = self.candidates
        return cand if cand is not None and cand.uid == self._current_uid() else None

    def measured(self, params=None) -> bool:
        """The texture of the frame on screen is measured for these settings: a search is only its short part."""
        uid = self._current_uid()
        if uid is None or self._field is None:
            return False
        return self._field[0] == field_key(uid, self._state.para.voxel_size, params)

    # ------------------------------------------------------------------ the search
    def running(self) -> bool:
        """A search is owned, from its start to its terminal signal."""
        return self._worker is not None

    def thread_running(self) -> bool:
        """The thread itself is alive: what a shutdown waits for."""
        return self._worker is not None and self._worker.isRunning()

    def start(self, params=None) -> TextureMaskWorker | None:
        """Search the current frame for regions without texture; returns the worker, or ``None``.

        ``params`` is an :class:`al_dvc.mask.TextureMaskParams` (default: the automatic ones). The physical
        scale of the search is the voxel size of the analysis parameters. When the frame's texture is
        already measured for these settings (only the sensitivity changed) the frame is not read again.
        """
        uid = self._current_uid()
        if uid is None or self.running():
            return None
        self._params = params
        self._pending = False
        voxel_size = tuple(float(v) for v in self._state.para.voxel_size)
        measured = self._field[1] if self.measured(params) else None
        key = field_key(uid, voxel_size, params)
        strokes = tuple(self.strokes)
        features = painted = None
        if strokes and measured is not None:
            if self._features is not None and self._features[:2] == (key, self.paint):
                features = self._features[2]
            if features is not None and self._painted is not None and self._painted[:3] == (key, strokes, self.paint):
                painted = self._painted[3]
        volume = None
        if measured is None:
            try:
                volume = self._state.volume_array(self._state.current_frame)
            except Exception as exc:
                self._state.log(f"the frame could not be read for the mask search: {exc}", "error")
                self.search_state.emit("failed")
                return None
        worker = TextureMaskWorker(
            volume,
            voxel_size,
            params,
            uid,
            parent=self,
            field=measured,
            strokes=strokes,
            paint=self.paint,
            features=features,
            painted=painted,
        )
        worker.progress.connect(self.progress)
        worker.finished_result.connect(lambda result, w=worker: self._done(w, result))
        worker.failed.connect(lambda message, w=worker: self._ended(w, "failed", message))
        worker.cancelled.connect(lambda w=worker: self._ended(w, "cancelled"))
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        self._voxel_size = voxel_size
        worker.start()
        self.search_state.emit("started")
        return worker

    def cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()

    def _done(self, worker: TextureMaskWorker, result) -> None:
        if worker is not self._worker:
            return
        shape = self._state.volume_shape()
        if worker.uid != self._current_uid() or shape is None or tuple(result.labels.shape) != tuple(shape):
            self._state.log("Mask search discarded: the frame changed while it was running", "warning")
            self._ended(worker, "cancelled")
            return
        if worker.field is not None:
            self._field = (worker.key, worker.field)
        if worker.features is not None:
            self._features = (worker.key, worker.paint, worker.features)
        if worker.painted is not None:
            self._painted = (worker.key, worker.strokes, worker.paint, worker.painted)
        suggested = {int(r.label) for r in result.regions if getattr(r, "suggested", True)}
        background = None
        if worker.field is not None:
            background = np.asarray(worker.field.block_mean, dtype=np.float32).mean(axis=0)
        painting = bool(worker.strokes)
        self.candidates = Candidates(
            worker.uid,
            result,
            self._voxel_size,
            suggested,
            worker.projection,
            background,
            strokes=worker.strokes,
            paint=worker.paint if painting else None,
            model=worker.painted[1] if painting and worker.painted is not None else None,
        )
        self._ended(worker, "finished")
        self.changed.emit()

    def _ended(self, worker: TextureMaskWorker, state: str, message: str = "") -> None:
        if worker is self._worker:
            self._worker = None
        if message:
            self._state.log(f"Mask search failed: {message}", "error")
        self.search_state.emit(state)
        if self._pending and self._worker is None and state != "cancelled":
            self.start(self._params)  # the strokes painted while it ran

    def restart_pending(self) -> bool:
        """Strokes changed while a search ran; it will run again when that one ends."""
        return self._pending

    def _restart(self) -> None:
        """Search again for the strokes as they are now: at once, or when the search under way ends."""
        if self._current_uid() is None:
            return
        if self.running():
            self._pending = True
        else:
            self.start(self._params)

    # ------------------------------------------------------------------ painting
    def set_tool(self, tool: str | None) -> None:
        """Choose a paint tool (``leave``, ``keep``, ``erase``) or none (clicks toggle candidates)."""
        if tool is not None and tool not in TOOLS:
            raise ValueError(f"tool must be one of {TOOLS} or None, got {tool!r}")
        if tool != self.tool:
            self.tool = tool
            self.tool_changed.emit()

    def set_search_params(self, params) -> None:
        """The settings a stroke searches with (the window's), without searching now."""
        self._params = params

    def set_brush(self, radius: float) -> None:
        radius = float(radius)
        if not radius > 0.0:
            raise ValueError(f"the brush radius must be positive, got {radius}")
        if radius != self.brush:
            self.brush = radius
            self.tool_changed.emit()

    def learn(self) -> bool:
        """Search again, learning from the strokes as they are now; False when there is no frame."""
        if self._current_uid() is None:
            return False
        self._restart()
        return True

    def unlearned(self) -> bool:
        """The strokes differ from those the candidates on screen were learnt from (strokes to learn, or removed)."""
        cand = self.visible()
        learnt = cand.strokes if cand is not None else ()
        return tuple(self.strokes) != tuple(learnt)

    def _strokes_edited(self) -> None:
        self.strokes_changed.emit()
        if self.auto_learn:
            self._restart()

    def add_stroke(self, stroke) -> bool:
        """Learn from one more stroke on the frame on screen; False when there is no frame."""
        uid = self._current_uid()
        if uid is None:
            return False
        if self._strokes_uid != uid:
            self.strokes = []
        self._strokes_uid = uid
        self.strokes.append(stroke)
        self._strokes_edited()
        return True

    def erase_at(self, plane: str, index: int, h: float, v: float, radius: float) -> bool:
        """Remove the strokes of the slice ``index`` of ``plane`` that pass within their brush and ``radius`` of
        ``(h, v)``; True when one was removed."""
        keep = [
            s
            for s in self.strokes
            if not (s.plane == plane and s.index == int(index) and stroke_distance(s, h, v) <= s.radius + float(radius))
        ]
        if len(keep) == len(self.strokes):
            return False
        self.strokes = keep
        self._strokes_edited()
        return True

    def undo_stroke(self) -> bool:
        if not self.strokes:
            return False
        self.strokes.pop()
        self._strokes_edited()
        return True

    def clear_strokes(self) -> None:
        """Forget every stroke: the search is the texture search again."""
        if not self.strokes:
            return
        self.strokes = []
        self._painted = None
        self._strokes_edited()

    # ------------------------------------------------------------------ the choice
    def clear(self) -> None:
        if self.candidates is not None:
            self.candidates = None
            self.changed.emit()

    def forget(self) -> None:
        """Drop the candidates, the strokes and what was computed for them (the finder window was closed)."""
        self._field = None
        self._features = None
        self._painted = None
        self._pending = False
        if self.strokes:
            self.strokes = []
            self.strokes_changed.emit()
        self.set_tool(None)
        self.clear()

    def label_at(self, z: int, y: int, x: int) -> int:
        """Label of the candidate at a voxel of the frame on screen; 0 for the material or outside."""
        cand = self.visible()
        if cand is None:
            return 0
        labels = cand.labels
        if not (0 <= z < labels.shape[0] and 0 <= y < labels.shape[1] and 0 <= x < labels.shape[2]):
            return 0
        return int(labels[z, y, x])

    def set_excluded(self, label: int, excluded: bool | None = None) -> bool:
        """Exclude or keep one candidate (``None`` toggles); False when there is no such candidate."""
        cand = self.candidates
        label = int(label)
        if cand is None or label <= 0 or not any(int(r.label) == label for r in cand.regions):
            return False
        want = (label not in cand.excluded) if excluded is None else bool(excluded)
        if want == (label in cand.excluded):
            return True
        (cand.excluded.add if want else cand.excluded.discard)(label)
        self.changed.emit()
        return True

    def set_all(self, excluded: bool) -> None:
        cand = self.candidates
        if cand is None:
            return
        cand.excluded = {int(r.label) for r in cand.regions} if excluded else set()
        self.changed.emit()

    def apply(self) -> bool:
        """The excluded candidates leave the mask of the frame, as one operation of its history.

        A frame without a mask gets one that is everything but the regions; a frame with a mask loses the
        regions from it. Returns False when nothing is excluded.
        """
        cand = self.visible()
        if cand is None or not cand.excluded or self._state.auto_mask_running():
            return False
        chosen = sorted(cand.excluded)
        region = labels_in(cand.labels, chosen)
        seeds = [tuple(int(v) for v in r.seed) for r in cand.regions if int(r.label) in cand.excluded]
        mode = "cut" if self._state.current_mask() is not None else "replace"
        op = texture_op(
            cand.result.params.as_dict(), cand.voxel_size, seeds, mode=mode, strokes=cand.strokes or None, paint=cand.paint
        )
        self._state.ensure_mask_editor().apply_computed(op, region)
        self.candidates = None  # before the mask is published: the slices are drawn once, without them
        if self.strokes:  # applied: the next painting starts afresh
            self.strokes = []
            self._painted = None
            self.strokes_changed.emit()
        self._state.push_mask()
        self.changed.emit()
        return True
