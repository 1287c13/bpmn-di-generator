"""Шаг 8 (полосные сжатия) — функции прототипа `bpmn-di-generator.py`.

Псевдокод — `pseudocode/step-08-band-compression.md`: полосы — столбцы и
строки сетки, коллайдер — видимое (элемент, габарит артефакта, плашка
подписи), зазор `SPACE`, `align_gaps` раздвигает тесные зазоры.
Имена `valid` / `geometry` / `_labels_ok` — прежние имена bmlab для
`valid_geo` / `geometry_geo` / `_labels_placeable` прототипа.
"""
from .proto import load_prototype

_P = load_prototype()

EPS = _P.EPS
SPACE = _P.SPACE
LANE_GAP = _P.LANE_GAP
MAX_ROUNDS = _P.MAX_ROUNDS
valid_geo = _P.valid_geo
valid = _P.valid_geo
capture = _P.capture
shift_limit = _P.shift_limit
compact = _P.compact
align_gaps = _P.align_gaps
rect_seg_dist = _P.rect_seg_dist
artifact_offsets = _P.artifact_offsets
art_rects = _P.art_rects
lane_bands = _P.lane_bands
lane_gap_ok = _P.lane_gap_ok
move_artifacts = _P.move_artifacts
label_geo = _P.label_geo
geometry_geo = _P.geometry_geo
geometry = _P.geometry_geo
place_labels = _P.place_labels_geo
_place_labels_at = _P._place_labels_at
_labels_placeable = _P._labels_placeable
_labels_ok = _P._labels_placeable
