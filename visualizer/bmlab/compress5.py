"""Шаг 5 (сжатие раскладки) — функции прототипа `bpmn-di-generator.py`.

Псевдокод — `pseudocode/step-05-compression.md`: H-проходы до стабилизации,
V-проходы до стабилизации, пока пара проходов не даст сдвигов; пустые
столбцы и строки не удаляются. `derive` — имя прежнего bmlab для
`derive_grid` прототипа.
"""
from .proto import load_prototype

_P = load_prototype()

build_state = _P.build_state
valid_grid = _P.valid_grid
compress = _P.compress
derive_grid = _P.derive_grid
derive = _P.derive_grid
