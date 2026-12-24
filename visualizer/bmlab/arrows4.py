"""Шаг 4 (линии тока) — функции прототипа `bpmn-di-generator.py`.

Правила — readme.md «Шаг 4», псевдокод — `pseudocode/step-04-arrow-routes.md`.
Сдвиги прототипа (optimize_layout) в модели не выполняются: сетка шага 3
плотная. Потоки сообщений и ассоциации на этом шаге не считаются.
"""
from .proto import load_prototype

_P = load_prototype()

VISUAL_INDENT = _P.VISUAL_INDENT
handle = _P.handle
element_box = _P.element_box
grid_coords = _P.grid_coords
first_outgoing = _P.first_outgoing
arrow_type = _P.arrow_type
route_sequence_flows = _P.route_sequence_flows
resolve_artifacts = _P.resolve_artifacts
