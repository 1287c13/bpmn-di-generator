"""Модель BPMN — из прототипа `bpmn-di-generator.py` (одна реализация).

Визуализатор не держит собственной копии алгоритма: модель и шаги 1–9 берутся
из прототипа (см. `bmlab/proto.py`). Модуль оставлен ради имён, которые
импортируют генераторы картинок: `Diagram`, `NS`, `FLOW_NODE_TAGS`,
`ARTIFACT_TAGS`, `CONTAINER_TAGS`.
"""
from .proto import load_prototype

_P = load_prototype()

NS = _P.NS
FLOW_NODE_TAGS = _P.FLOW_NODE_TAGS
ARTIFACT_TAGS = _P.ARTIFACT_TAGS
CONTAINER_TAGS = _P.CONTAINER_TAGS
Diagram = _P.Diagram

# --- уровень схемы (пулы, дорожки, межпроцессные потоки, шаг 9) ------------
scheme_blocks = _P.scheme_blocks
pool_shapes = _P.pool_shapes
build_di_layer = _P.build_di_layer
route_cross_message_flows = _P.route_cross_message_flows
place_cross_message_labels = _P.place_cross_message_labels
route_message_flows = _P.route_message_flows
association_lines = _P.association_lines
content_bbox = _P.content_bbox
subprocess_size = _P.subprocess_size
group_frames = _P.group_frames
layout_structure = _P.layout_structure
shift_isolated_fragments = _P.shift_isolated_fragments
find_event_places = _P.find_event_places
apply_event_places = _P.apply_event_places
SUBPROCESS_PAD = _P.SUBPROCESS_PAD
SUBPROCESS_HEADER = _P.SUBPROCESS_HEADER
POOL_GAP = _P.POOL_GAP
POOL_PAD = _P.POOL_PAD
POOL_HEADER = _P.POOL_HEADER
BLACKBOX_H = _P.BLACKBOX_H
