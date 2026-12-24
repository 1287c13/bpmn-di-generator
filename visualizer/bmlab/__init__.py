"""Оснастка генерации иллюстраций: адаптер над прототипом + рисование кадров.

Алгоритм (шаги 1–9) живёт только в прототипе `bpmn-di-generator.py`;
модули `model/grid3/arrows4/compress5/msg6/labels7/bands8` переэкспортируют
его функции (см. `proto.py`), `draw.py` рисует формы кадра, `gifs.py` —
склейка GIF, `webshots.py` — скриншоты через headless Chrome, `palette.py` —
цвета ветвей.
"""
