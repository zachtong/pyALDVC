"""What the frames of an imported file are: the choice a user makes for a file that holds more than one volume.

No Qt here. :class:`ImportChoice` is what the import dialog returns (or what a script decides), and
:func:`frame_options` turns it, for one file, into the reader options of the frames that file gives:
one frame for a chosen time point, one per time point for a time series stored in a single file.
"""

from __future__ import annotations

from dataclasses import dataclass

from al_dvc.io.layout import LUMINANCE, VolumeLayout

__all__ = ["ImportChoice", "default_choice", "file_voxel_size", "frame_options", "summary_fields"]


@dataclass(frozen=True)
class ImportChoice:
    """Which volumes of a file become frames.

    Args:
        channel: channel index from 0, :data:`~al_dvc.io.layout.LUMINANCE` for the luminance of a
            colour image, ``None`` for the reader's default.
        scene: scene (series, position) index, ``None`` for the first.
        axes: axis letters to read the file with, ``None`` to take the file's own.
        time: the one time point that becomes a frame (ignored with ``all_times``).
        all_times: every time point of the file becomes a frame, in order.
        use_voxel_size: copy the voxel size the file records into the analysis parameters.
        apply_to_all: the other files added with this one take the same choice without asking.
    """

    channel: int | None = None
    scene: int | None = None
    axes: str | None = None
    time: int | None = None
    all_times: bool = False
    use_voxel_size: bool = False
    apply_to_all: bool = True


def default_choice(layout: VolumeLayout) -> ImportChoice:
    """What the dialog proposes: the first channel (luminance for a colour image), every time point of a
    time series, the axes as found (kept explicitly when they were guessed), the file's voxel size."""
    return ImportChoice(
        channel=(LUMINANCE if layout.is_colour else 0) if layout.n_channels > 1 else None,
        scene=layout.scene if layout.n_scenes > 1 else None,
        axes=layout.axes if layout.guessed else None,
        time=0 if layout.n_times > 1 else None,
        all_times=layout.n_times > 1,
        use_voxel_size=file_voxel_size(layout) is not None,
    )


def frame_options(layout: VolumeLayout, choice: ImportChoice) -> list[dict]:
    """Reader options of the frames one file gives under ``choice``, in time order.

    Only what the file gives a choice of is named: a single-channel file gets no ``channel``, so the
    options of a plain stack stay empty. A channel or time point the file does not have is clamped to
    its last one here; the read itself reports a selection that is out of range.
    """
    base: dict = {}
    if choice.scene is not None and layout.n_scenes > 1:
        base["scene"] = int(choice.scene)
    if choice.axes:
        base["axes"] = str(choice.axes)
    if choice.channel is not None and layout.n_channels > 1:
        base["channel"] = int(choice.channel)
    n_times = layout.n_times
    if n_times <= 1:
        return [base]
    if choice.all_times:
        return [{**base, "time": t} for t in range(n_times)]
    return [{**base, "time": int(choice.time or 0)}]


def file_voxel_size(layout: VolumeLayout) -> tuple[tuple[float, float, float], str] | None:
    """``((x, y, z), unit)`` when the file records a complete, positive voxel size and its unit; else ``None``.

    A size without its unit, or without the slice spacing, is shown to the user but never copied into the
    parameters: half a calibration would scale the results wrongly without a trace.
    """
    size = layout.voxel_size
    if size is None or not layout.unit or len(size) != 3:
        return None
    try:
        values = tuple(float(s) for s in size)  # a missing entry is None: float() raises
    except (TypeError, ValueError):
        return None
    if not all(v > 0.0 and v == v and v != float("inf") for v in values):
        return None
    return values, layout.unit  # type: ignore[return-value]


def summary_fields(layout: VolumeLayout) -> dict:
    """The numbers the dialog's summary line shows: channels, time points, scenes, the volume size and dtype."""
    nz, ny, nx = layout.volume_shape
    return {
        "channels": layout.n_channels,
        "times": layout.n_times,
        "scenes": layout.n_scenes,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "dtype": layout.dtype or "?",
        "axes": layout.axes,
        "voxels": int(nx) * int(ny) * int(nz),
    }
