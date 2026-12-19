# Шаг 4. Маршруты стрелок

Цель шага — для каждой стрелки BPMN XML (sequence flow, message flow,
association) рассчитать геометрию: упорядоченный список точек (waypoints)
ломаной от границы источника до границы цели и позицию подписи. Алгоритм
перебирает стрелки в BPMN XML и рассчитывает геометрию по правилам.

Реестр правил — `readme.md`, раздел «Шаг 4. Маршруты стрелок» (реестры A, B,
C). Здесь — псевдокод: линии тока (как в прототипе `bpmn-di-generator.py`),
сдвиги, потоки сообщений, ассоциации.

Обозначения:

```text
elem(e)    — элемент структуры: (x, y) — левый верхний угол габарита,
             w, h — габарит (с подписью); центр = (x + w/2, y + h/2)
c(e), r(e) — номера столбца и строки сетки (1-based):
             c = (шаг − 1)·n + ветка,  r = (роль − 1)·n + ветка
v          — visual_indent = 12.5 (поле ячейки), 2·v = 25
gap        — gateway_gap = 25
handle(e, s), s ∈ {r, l, t, b} — хендл (A7)
gateway(e) := 'Gateway' in id(e)                       (A4)
upper(g, k) := k — первая исходящая связь g (XML)      (A5)
```

## A. Линии тока (sequence flow) — как в прототипе

```text
route_sequence_flow(k):                                # k — sequenceFlow
    src := elem(sourceRef(k));  tgt := elem(targetRef(k))
    right := c(src) < c(tgt)
    down  := r(src) < r(tgt)
    up    := r(src) > r(tgt)

    # A6. тип — лестница условий, первое сработавшее
    если right и down и gateway(src) и не upper(src, k):     тип := bl
    иначе если right и down:                                 тип := rt
    иначе если right и up и gateway(tgt) и не upper(tgt, k): тип := rb
    иначе если right и up:                                   тип := tl
    иначе если gateway(src) и gateway(tgt)
               и не upper(src, k):                           тип := bb
    иначе если не right:                                     тип := tt
    иначе:                                                   тип := rl

    # A7. хендлы — середины сторон габарита
    handle(e, r) = (e.x + e.w,    e.y + e.h/2)
    handle(e, l) = (e.x,          e.y + e.h/2)
    handle(e, b) = (e.x + e.w/2,  e.y + e.h)
    handle(e, t) = (e.x + e.w/2,  e.y)
    first := handle(src, тип[0]);  last := handle(tgt, тип[1])

    # A8–A9. ломаная
    если тип ∈ {bl, tl}:        waypoints := [first, (first.x, last.y), last]
    иначе если тип ∈ {rb, rt}:  waypoints := [first, (last.x, first.y), last]
    иначе если тип == bb:
        low  := max(r(src), r(tgt))              # нижняя из двух строк
        cand := { e ∈ элементы этой структуры : r(e) == low }
        big  := argmax h(e) по cand              # самый высокий в строке
        y    := big.y + big.h + v                # низ его ячейки
        waypoints := [first, (first.x, y), (last.x, y), last]
    иначе (rl, tt):             waypoints := [first, last]

    # A10. подпись — от первой точки выхода
    label := (first.x + v/2, first.y + v/2)
    edges[k] := {waypoints, label}
```

## A11–A12. Сдвиги (optimize_layout) — после всех линий тока

```text
optimize_shifts():                       # только горизонталь (axis = cols)
    idx := len(grid.cols)
    пока idx > 0:
        idx := shift_boundary(idx)

shift_boundary(idx):                     # граница перед столбцом idx
    если grid.cols[idx − 1] == 0: вернуть idx − 1       # нулевой столбец
        # (в прототипе пустой список-подмножество = «не задан» (falsy) →
        #  зазор считается по всем объектам полосы ≤ 0 → shift = 0)
    border := Σ grid.cols[:idx − 1]
    S := объекты с x ≥ border            # сдвигаемые: элементы + waypoints
    T := объекты с x <  border           # статические
        # объекты: элементы; точки waypoints (промежуточные — add_gap);
        # подписи стрелок is_label — в расчёт входят, но не сдвигаются;
        # виртуальные точки (A12; в прототипе фактически не возникают)
    dist := []
    для каждой строки i сетки:
        a := min x по S в строке i, иначе ∞
        b := max x по T в строке i, иначе 0
        если a помечен add_gap: a := a − gap           # промежуточные точки
        если b помечен add_gap: b := b + gap
        dist += [a − b]
    shift := max(min(dist) − 2·v, 0)                   # зазор − 25
    если shift == 0: вернуть idx − 1
    для каждого объекта в S:
        элемент:  elem.x −= shift
        точка:    edges[родитель].waypoints[№ точки].x −= shift   # не label
    d := min x среди сдвинутых элементов
    lane := номер полосы сетки, содержащей d
    вернуть (idx − 1, если lane == idx, иначе lane)

# A12. виртуальные waypoints — в прототипе не появляются (баг):
virtual_waypoints(axis):
    # у каждой стрелки — точки, у которых координата по axis повторяется
    # (> 1 раз: для cols — вертикальный отрезок)
    const := эта координата
    [start, end] := min/max по другой оси
    acc := 0                             # ВНИМАНИЕ: acc НЕ сбрасывается
    для bar из grid[axis]:               # на каждую стрелку (баг прототипа)
        acc += bar
        если start < acc < end:
            добавить точку (const, (2·acc + bar)/2)    # = acc + bar/2
```

## B. Потоки сообщений (message flow) — проект

Прототип сообщения не обрабатывает; правила — новые (модель шага 2, уровень 3:
выход «вниз» напротив конфликтной зоны и «Г» вверх-влево; сквозные каналы).

```text
route_message_flow(k):                                # k — messageFlow
    src := elem(sourceRef(k));  tgt := elem(targetRef(k))

    # B3. выход из источника
    если r(src) < r(tgt):                             # цель ниже
        # вниз: из нижней стороны резерва по вертикальной конфликтной
        # полосе (x = правый внутренний край резерва − L/2) вниз через
        # полосу резерва линий и нижнее кольцо — до низа ячейки
        waypoints += выход_вниз(src)
    иначе:
        # «Г» вверх-влево: из центра верхней стороны резерва вверх до оси
        # верхней полосы резерва линий (y = середина полосы), затем влево
        # по полосе через кольцо — до левого края ячейки
        waypoints += выход_Г_вверх_влево(src)

    # B5. маршрут по каналам: граф пересечений строк (r, b) × столбцов (s, b)
    #     узлы — клетки (занятые слоты — препятствия), рёбра — оси каналов;
    #     сначала минимум поворотов, затем длина
    waypoints += кратчайший путь по осям каналов от выхода к входу

    # B4. вход в цель — зеркально B3
    waypoints += вход_в_цель(tgt)                     # сверху по конфликтной
                                                      # полосе либо по полосе
                                                      # резерва линий сбоку
    # B7. подпись — как A10 (от первой точки выхода)
    label := (waypoints[0].x + v/2, waypoints[0].y + v/2)
```

## C. Ассоциации (association) — ПОСЛЕ всей автораскладки (не этот этап)

```text
route_association(k):                                 # k — association
    если артефакт цели внутри бассейна:               # C2 — кольцо элемента
        waypoints := [точка на границе элемента,
                      точка на границе артефакта]      # строго прямая
    иначе:                                            # C3 — вне бассейна
        corridor := коридор выхода из бассейна без пересечений
        если corridor найден:
            waypoints := [элемент → по коридору из бассейна → прямая к цели]
        иначе:                                        # C4
            сдвиги схемы (как A11); повторить поиск
```

## Порядок (алгоритм)

```text
route_arrows(structure):
    1. для связей в порядке XML:
           sequenceFlow → route_sequence_flow(k)      # реестр A, A1–A10
    2. optimize_shifts()                              # A11–A12, только cols
    3. для связей в порядке XML:
           messageFlow → route_message_flow(k)        # реестр B, B1–B7
    4. ассоциации — ПОСЛЕ всей автораскладки          # реестр C, C1–C5
```

## Контроль (`examples/1`)

Прогон прототипа (все структуры, 38 sequence flow): `rl` — 23, `bl` — 6,
`rb` — 5, `rt` — 2, `tl` — 1, `bb` — 1, `tt` — 0 (обратных связей нет).
Наша модель (уровень процесса — 27 sequence flow, роли из `laneSet` как есть,
без переназначений дорожек прототипа): `rl` — 12, `rb` — 6, `bl` — 5,
`tl` — 2, `rt` — 2, `bb` — 0; у `Flow_00nx5ye`, `Flow_0q5ae1s`, `Flow_1ckgman`,
`Flow_1ld45i2` тип отличается от прототипного из-за ролей (см. readme).

| Тип | Стрелка | Источник → цель |
|---|---|---|
| `rl` | `Flow_1bipqg4` | Ev_1 → Task_1 |
| `bl` | `Flow_1fdiq3k` | ?8 → Task_8 |
| `rb` | `Flow_03otscp` | Task_10 → ?12 |
| `rt` | `Flow_00323j2` | ?5 → Task_3 |
| `tl` | `Flow_17z1fyf` | ?10 → Task_7 |
| `bb` | `Flow_1gwjs5m` | ?3.1 → ?4.1 (Subprocess 2; на уровне процесса `bb` нет) |

| Тип | Стрелка | Источник → цель |
|---|---|---|
| `rl` | `Flow_1bipqg4` | Ev_1 → Task_1 |
| `bl` | `Flow_1fdiq3k` | ?8 → Task_8 |
| `rb` | `Flow_03otscp` | Task_10 → ?12 |
| `rt` | `Flow_00323j2` | ?5 → Task_3 |
| `tl` | `Flow_17z1fyf` | ?10 → Task_7 |
| `bb` | `Flow_1gwjs5m` | ?3.1 → ?4.1 (Subprocess 2) |

Потоки сообщений (`examples/1`): `MessageFlow_1` «Запрос» Task_5 → Task_10,
`MessageFlow_2` «Данные» Task_6 → Task_8, `MessageFlow_3` «Ответ» Task_3 →
Task_8.1 — цель во всех трёх ниже по роли, кандидаты на выход «вниз».
Ассоциации: `Association_1` Task_10 → `TextAnnotation_1`, `Association_2`
Task_8.1 → `TextAnnotation_2`, `Association_3` Task_6 →
`DataObjectReference_1` «Договор» — все внутри бассейна (кольцо элемента),
по C2 — строго прямые.
