"""Шаг 7 (подписи) — функции прототипа `bpmn-di-generator.py`.

Псевдокод — `pseudocode/step-07-labels.md`, дока — `docs/step-07-labels.md`:
размер плашки, кандидаты (выход/изгиб/середина участка), валидность,
рост ячейки (`_grow_to_fit`, `_conflict_growth`).
"""
from .proto import load_prototype

_P = load_prototype()

wrap_words = _P.wrap_words
plate_size = _P.plate_size
geometry = _P.geometry
collect_labels = _P.collect_labels
candidates = _P.candidates
place_labels = _P.place_labels
geometry_geo = _P.geometry_geo
place_labels_geo = _P.place_labels_geo
