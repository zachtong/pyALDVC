"""Automatic masks: the regions of a volume that have no texture to track.

``texture_candidates(volume, voxel_size)`` proposes them; the caller decides which to leave out
(``result.mask(exclude)``). The measurement and the segmentation are also available separately
(``texture_field`` then ``segment_field``), so that the sensitivity can be changed without
reading the volume again.
"""

from .texture_level import (
    NOTE_FEATURE_FALLBACK,
    NOTE_NONFINITE,
    NOTE_SCALE_RAISED,
    NOTE_UNEVEN,
    TextureField,
    TextureMaskCancelled,
    texture_field,
)
from .texture_mask import (
    KINDS,
    STAGES,
    Region,
    TextureMaskParams,
    TextureMaskResult,
    regions_at,
    segment_field,
    texture_candidates,
    thresholds_for,
)

NOTES = (NOTE_NONFINITE, NOTE_UNEVEN, NOTE_SCALE_RAISED, NOTE_FEATURE_FALLBACK)

__all__ = [
    "KINDS",
    "NOTES",
    "NOTE_FEATURE_FALLBACK",
    "NOTE_NONFINITE",
    "NOTE_SCALE_RAISED",
    "NOTE_UNEVEN",
    "STAGES",
    "Region",
    "TextureField",
    "TextureMaskCancelled",
    "TextureMaskParams",
    "TextureMaskResult",
    "regions_at",
    "segment_field",
    "texture_candidates",
    "texture_field",
    "thresholds_for",
]
