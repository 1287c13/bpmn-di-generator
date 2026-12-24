"""Шаг 6 (потоки сообщений и ассоциации) — функции прототипа.

Псевдокод — `pseudocode/step-06-message-association.md`: створы, коридоры,
развод наложений, обходной роутер (`route_detour`), ассоциации
«элемент ↔ артефакт» и «элемент ↔ элемент» (в т.ч. с концом внутри
подпроцесса — `nested`).
"""
from .proto import load_prototype

_P = load_prototype()

stub_l = _P.stub_l
stub_r = _P.stub_r
route_ports = _P.route_ports
message_route = _P.message_route
route_message_flows = _P.route_message_flows
association_lines = _P.association_lines
association_route = _P.association_route
route_detour = _P.route_detour
