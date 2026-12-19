"""Шаг 3: размеры элементов и расстановка по сети (чистая реализация).

Опирается на правила шагов 1–2 (readme, pseudocode/):
  * у элемента структуры есть ветка (branch) и шаг (step) — псевдокод шага 1;
  * роль (role) — дорожка laneSet, в которой перечислен элемент; события и
    шлюзы берут дорожку первого входящего источника, если его ветка
    совпадает с веткой элемента (как в calc_grid_sizes прототипа);
  * сеть — глобальная сетка: столбцы (шаг s, ветка b) × строки (роль r,
    ветка b); число веток n — максимум по структуре; столбцы/строки общие
    для всех тайлов, поэтому коридоры стыкуются и идут сквозь всю сеть;
  * слот элемента — пересечение его столбца и строки: диагональная ячейка
    (b, b) подсети ветвей тайла (s, r);
  * ячейка — резервы уровня 3: элемент в центре (резерв элемента), полосы
    резерва линий L над/под ним, кольцо резерва артефактов R по периметру;
    требуемый размер ячейки: w + 2R на h + 2L + 2R;
  * пустой коридор — g; размер столбца = max по размещённым в нём
    элементам, размер строки = max по размещённым в ней элементам.

Шаг 3 не считает координаты линий (стрелки — следующий шаг) и не размещает
артефакты: он назначает размеры элементов, ставит элементы в их слоты и
расширяет под них коридоры (столбец и строку ветки).
"""
ARTIFACT_RING = 10.0   # R — кольцо резерва артефактов (по всем сторонам)
LINE_BAND = 8.0        # L — полоса резерва линий (над и под элементом)
ARTIFACT_GAP = 8.0     # G — мин. зазор между артефактом и объектом (элементом)
CORRIDOR_MIN = 8.0     # g — пустой коридор (базовый размер ячейки сетки)


# --- 3a. Разбор структуры: ветки, шаги, роли, размеры ------------------------

def outgoing(diagram, eid):
    """Цели исходящих связей в порядке <bpmn:outgoing> элемента (порядок XML)."""
    return [diagram.flows[f]['target']
            for f in diagram.nodes[eid]['outgoing'] if f in diagram.flows]


def incoming(diagram, eid):
    """Источники входящих связей в порядке <bpmn:incoming> элемента."""
    return [diagram.flows[f]['source']
            for f in diagram.nodes[eid]['incoming'] if f in diagram.flows]


def structure_elements(diagram, sp_id=None):
    """Элементы структуры: процесс (sp_id=None) или подпроцесс sp_id.

    Порядок — порядок объявления в XML (узлы подпроцесса сюда не попадают:
    у них другой parent, это отдельная структура со своей нумерацией).
    """
    return [nid for nid, n in diagram.nodes.items() if n['parent'] == sp_id]


def _start_events(diagram, elems):
    return [e for e in elems if diagram.nodes[e]['tag'] == 'startEvent']


def assign_branches(diagram, elems):
    """Ветки — обход со стеком (LIFO); псевдокод шага 1a."""
    branch = {}
    stack = []

    def walk(e, num):
        cur = e
        while True:
            tg = outgoing(diagram, cur)
            if not tg:
                return
            stack.extend(tg[1:])        # остальные — отложенные начала ветвей
            nxt = tg[0]                 # первая связь — продолжение ветки
            if nxt not in branch:
                branch[nxt] = num
            cur = nxt                   # уже размеченный идём насквозь

    counter = 0
    for s in _start_events(diagram, elems):
        if s not in branch:
            counter += 1
            branch[s] = counter
            walk(s, counter)
        while stack:                    # разбор стека с конца (LIFO)
            x = stack.pop()
            if x not in branch:
                counter += 1
                branch[x] = counter
                walk(x, counter)
    return branch


def assign_steps(diagram, elems):
    """Шаги — волна в ширину, слияние ждёт все входы; псевдокод шага 1b."""
    step = {}
    wave = list(_start_events(diagram, elems))
    delayed = []
    k = 1
    while wave:
        next_wave = []
        for e in wave:
            if e in step:
                continue
            src = incoming(diagram, e)
            if len(src) < 2:            # старт или обычное продолжение
                step[e] = k
                next_wave.extend(outgoing(diagram, e))
            elif e not in delayed:      # слияние — ждём все входы
                delayed.append(e)
        for e in list(delayed):         # в порядке добавления в очередь
            if e in step:
                delayed.remove(e)
                continue
            src = incoming(diagram, e)
            if all(s in step for s in src) and \
                    not any(step.get(s) == k for s in src):
                step[e] = k
                next_wave.extend(outgoing(diagram, e))
                delayed.remove(e)
        wave = next_wave
        k += 1
    return step


def element_size(diagram, eid):
    """Габарит элемента (с подписью) — заглушка из DI-слоя.

    Подпись остаётся внутри резерва элемента: место под неё резервируется
    в ячейке вместе с формой (ячейка растёт), но **центровка элемента — по
    собственной геометрии** (форме), а не по объединению с подписью: центр
    ячейки = центр формы, иначе линии, выходящие из центра элемента, «поедут»
    из-за того, что подпись пририсована сбоку/снизу.

    Поэтому габарит симметричен относительно формы: половина габарита по
    каждой оси = max(полуформа, выступ подписи за центр), а форма стоит
    ровно в центре габарита (и ячейки). Подпись — часть содержимого резерва
    элемента, в резерв артефактов (кольцо) не выносится.

    Возвращает {'w', 'h', 'shape': {dx, dy, w, h}, 'label': {dx, dy, w, h} | None}:
    смещения — относительно левого верхнего угла габарита.

    TODO (1): считать размер по правилам, как в yarbp (шрифт, переносы,
        отступы вокруг текста), и убедиться, что в расчёт входят подписи
        артефактов, событий и шлюзов (подписи стрелок — не входят).
    TODO (2): размер подпроцесса — рекурсивно: прогнать ВСЕ проходы
        алгоритма для собственной структуры подпроцесса (его сеть строится
        независимо, как у процесса); делать, когда алгоритм будет готов
        целиком. Пока у подпроцесса размер-заглушка из DI.
    """
    b = diagram.di_shapes[eid]
    sx, sy, sw, sh = b['x'], b['y'], b['w'], b['h']
    cx, cy = sx + sw / 2.0, sy + sh / 2.0          # центр формы
    x0, y0, x1, y1 = sx, sy, sx + sw, sy + sh
    label_rect = None
    if b.get('label_w') is not None:
        label_rect = (b['label_x'], b['label_y'], b['label_w'], b['label_h'])
        x0, y0 = min(x0, label_rect[0]), min(y0, label_rect[1])
        x1 = max(x1, label_rect[0] + label_rect[2])
        y1 = max(y1, label_rect[1] + label_rect[3])
    half_w = max(cx - x0, x1 - cx)                 # симметрично вокруг формы
    half_h = max(cy - y0, y1 - cy)
    ox, oy = cx - half_w, cy - half_h              # левый верхний угол габарита
    label = None
    if label_rect is not None:
        lx, ly, lw, lh = label_rect
        label = {'dx': lx - ox, 'dy': ly - oy, 'w': lw, 'h': lh}
    return {
        'w': 2 * half_w, 'h': 2 * half_h,
        'shape': {'dx': sx - ox, 'dy': sy - oy, 'w': sw, 'h': sh},
        'label': label,
    }


def role_of(diagram, eid):
    """Роль элемента — номер его дорожки в laneSet (с 1)."""
    idx = diagram.lane_index(eid)
    return None if idx is None else idx + 1


def assign_roles(diagram, elems, branch):
    """Роли (дорожки) элементов структуры — по правилам прототипа.

    База — дорожка laneSet, в которой элемент перечислен (flowNodeRef).
    **События и шлюзы переназначаются** (calc_grid_sizes прототипа, флаги
    change_event_lanes / change_closing_gateways_lanes): если у элемента,
    чей тег содержит 'Event' или 'Gateway', есть входящие связи и его ветка
    совпадает с веткой ПЕРВОГО входящего источника (<bpmn:incoming> в
    порядке XML), роль = роль этого источника (из кэша — если источник сам
    переназначен, — иначе его дорожка laneSet); значение кэшируется и
    передаётся дальше по цепочке (например, ?11 → ?12 → ... или ?6 → Ev_4).
    Иначе — своя дорожка laneSet. Элементы обходятся в порядке XML.
    """
    cache = {}
    roles = {}
    for eid in elems:                      # порядок XML
        node = diagram.nodes[eid]
        base = role_of(diagram, eid)
        role = base
        if 'Event' in node['tag'] or 'Gateway' in node['tag']:
            srcs = [diagram.flows[f]['source'] for f in node['incoming']
                    if f in diagram.flows]
            if srcs and branch.get(eid) is not None \
                    and branch.get(eid) == branch.get(srcs[0]):
                src_role = cache.get(srcs[0]) or role_of(diagram, srcs[0])
                if src_role is not None:
                    role = src_role
                    cache[eid] = role
        roles[eid] = role
    return roles


def artifact_size(diagram, aid):
    """Габарит артефакта (форма ∪ подпись) из DI-слоя — для кольца резерва."""
    b = diagram.di_shapes[aid]
    sx, sy, sw, sh = b['x'], b['y'], b['w'], b['h']
    x0, y0, x1, y1 = sx, sy, sx + sw, sy + sh
    label_rect = None
    if b.get('label_w') is not None:
        label_rect = (b['label_x'], b['label_y'], b['label_w'], b['label_h'])
        x0, y0 = min(x0, label_rect[0]), min(y0, label_rect[1])
        x1 = max(x1, label_rect[0] + label_rect[2])
        y1 = max(y1, label_rect[1] + label_rect[3])
    label = None
    if label_rect is not None:
        lx, ly, lw, lh = label_rect
        label = {'dx': lx - x0, 'dy': ly - y0, 'w': lw, 'h': lh}
    return {
        'w': x1 - x0, 'h': y1 - y0,
        'shape': {'dx': sx - x0, 'dy': sy - y0, 'w': sw, 'h': sh},
        'label': label,
    }


def element_artifacts(diagram, elems):
    """Артефакты структуры, привязанные ассоциациями к её элементам.

    Возвращает {id элемента: [артефакт, ...]}. Артефакт — словарь с габаритом
    ('w', 'h', 'shape', 'label'), тегом, текстом/именем и ориентацией:
    'horizontal' — вдоль длинной стороны (в полосу над/под элементом),
    'thickness' — толщина, которую нужно заложить в кольцо резерва артефактов.
    """
    hosts = set(elems)
    out = {}
    for assoc in diagram.associations.values():
        src, tgt = assoc['source'], assoc['target']
        if src in hosts and tgt in diagram.artifacts:
            host, aid = src, tgt
        elif tgt in hosts and src in diagram.artifacts:
            host, aid = tgt, src
        else:
            continue
        art = dict(diagram.artifacts[aid])
        art.update(artifact_size(diagram, aid))
        if art['label'] is not None:
            art['label'] = dict(art['label'], text=art['name'])
        art['horizontal'] = art['w'] >= art['h']
        art['thickness'] = art['h'] if art['horizontal'] else art['w']
        out.setdefault(host, []).append(art)
    return out


# --- 3b. Сеть: глобальная сетка (столбцы и строки) ---------------------------

class Grid:
    """Сеть структуры: столбцы (шаг, ветка) × строки (роль, ветка)."""

    def __init__(self, n_steps, n_branches, n_roles):
        self.n_steps = n_steps
        self.n_branches = n_branches
        self.n_roles = n_roles
        self.cols = [(s, b) for s in range(1, n_steps + 1)
                     for b in range(1, n_branches + 1)]
        self.rows = [(r, b) for r in range(1, n_roles + 1)
                     for b in range(1, n_branches + 1)]
        self.col_index = {key: i for i, key in enumerate(self.cols)}
        self.row_index = {key: i for i, key in enumerate(self.rows)}
        self.widths = [CORRIDOR_MIN] * len(self.cols)
        self.heights = [CORRIDOR_MIN] * len(self.rows)

    def slot(self, step, branch, role):
        """Индексы (столбец, строка) слота элемента: ячейка (b, b) тайла."""
        return (self.col_index[(step, branch)],
                self.row_index[(role, branch)])


def required_cell(item):
    """Требуемый размер ячейки: габарит элемента + резервы + артефакты.

    Модель нижнего уровня (резервы слота) считается, хотя и не рисуется:
    кольцо резерва артефактов толщиной R = max(ARTIFACT_RING, толщина
    привязанных артефактов + 2·ARTIFACT_GAP) — артефакт центрируется в полосе
    кольца и отстоит от резерва элемента (объекта) и от края ячейки не меньше
    чем на G = ARTIFACT_GAP. Артефакт лежит вдоль длинной стороны
    (горизонтальный — в полосу над/под элементом, вертикальный — в боковую),
    и его длина должна влезть в свободный отрезок кольца вне конфликтных зон
    (отступ max(L, G) от углов) — поэтому ячейка растёт и под длину артефакта.
    """
    ring = item.get('ring', ARTIFACT_RING)
    inset = max(LINE_BAND, ARTIFACT_GAP)
    w = item['w'] + 2 * ring
    h = item['h'] + 2 * LINE_BAND + 2 * ring
    for art in item.get('artifacts', ()):
        if art['horizontal']:
            w = max(w, art['w'] + 2 * ring + 2 * inset)
        else:
            h = max(h, art['h'] + 2 * ring + 2 * inset)
    return w, h


def build_network(diagram, sp_id=None):
    """Сеть структуры: элементы с позициями (ветка/шаг/роль/размер) и сетка.

    Координаты и размеры ячеек на этом шаге ещё базовые — сетка получает
    размеры по мере размещения элементов (place).
    """
    elems = structure_elements(diagram, sp_id)
    branch = assign_branches(diagram, elems)
    step = assign_steps(diagram, elems)
    roles = assign_roles(diagram, elems, branch)
    artifacts = element_artifacts(diagram, elems)
    items = []
    for xml_idx, eid in enumerate(elems):
        size = element_size(diagram, eid)
        label = size['label']
        if label is not None:
            label = dict(label, text=diagram.nodes[eid]['name'])
        arts = artifacts.get(eid, [])
        ring = ARTIFACT_RING
        if arts:                    # кольцо под артефакты + зазор G с двух сторон
            ring = max(ring, max(a['thickness'] for a in arts)
                       + 2 * ARTIFACT_GAP)
        items.append({
            'id': eid,
            'tag': diagram.nodes[eid]['tag'],
            'branch': branch[eid],
            'step': step[eid],
            'role': roles[eid],
            'w': size['w'], 'h': size['h'],     # габарит: форма + подпись
            'shape': size['shape'],
            'label': label,
            'ring': ring,                       # толщина кольца артефактов
            'artifacts': arts,
            'xml_idx': xml_idx,
        })
    n_branches = max(it['branch'] for it in items)
    n_steps = max(it['step'] for it in items)
    n_roles = len(diagram.lanes) or max(it['role'] for it in items)
    return Grid(n_steps, n_branches, n_roles), items


def placement_order(items):
    """Порядок постановки: по шагам, внутри шага — по номерам веток."""
    return sorted(items, key=lambda it: (it['step'], it['branch'],
                                         it['role'], it['xml_idx']))


# --- 3c. Постановка элемента: ячейка расширяется (коридоры ветки) ------------

def offsets(sizes):
    """Накопленные координаты границ ячеек: len(sizes)+1 значений."""
    out = [0.0]
    for size in sizes:
        out.append(out[-1] + size)
    return out


def place(grid, item, widths=None, heights=None):
    """Новая геометрия сетки после постановки элемента (без мутации grid).

    Элемент занимает слот (step, branch, role): столбец (step, branch) и
    строка (role, branch) — коридоры ветки в тайлах шага/роли — обязаны
    стать не меньше требуемой ячейки элемента (max по уже размещённым).
    """
    ci, ri = grid.slot(item['step'], item['branch'], item['role'])
    req_w, req_h = required_cell(item)
    widths = list(grid.widths if widths is None else widths)
    heights = list(grid.heights if heights is None else heights)
    widths[ci] = max(widths[ci], req_w)
    heights[ri] = max(heights[ri], req_h)
    return widths, heights


def element_center(widths, heights, col_idx, row_idx):
    """Центр ячейки слота: центр габарита = центр формы элемента."""
    xs = offsets(widths)
    ys = offsets(heights)
    return ((xs[col_idx] + xs[col_idx + 1]) / 2,
            (ys[row_idx] + ys[row_idx + 1]) / 2)


def artifact_rects(item, x0, y0, cell_w, cell_h):
    """Где лежат артефакты элемента в кольце его ячейки (координаты сетки).

    Модель нижнего уровня: резерв артефактов — кольцо по периметру ячейки
    толщиной ring; конфликтные зоны (продолжение полос резерва линий в
    кольцо) — отрезки от углов, артефакты их не занимают. Свободные отрезки
    кольца: по горизонтали [R+gap, W-R-gap], по вертикали [R+gap, H-R-gap],
    где gap = max(L, G); артефакт в полосе кольца центрирован, поэтому его
    зазор до резерва элемента (объекта) и до края ячейки — G = ARTIFACT_GAP.
    Горизонтальные артефакты кладутся в нижнюю полосу кольца, вертикальные —
    в правую (центрируются в свободном отрезке; несколько — рядком).

    Возвращает [{'art': артефакт, 'x', 'y'}] — левый верхний угол габарита
    артефакта в координатах сетки.
    """
    ring = item.get('ring', ARTIFACT_RING)
    gap = max(LINE_BAND, ARTIFACT_GAP)          # отступ от углов/зон + зазор
    out = []
    horiz = [a for a in item.get('artifacts', ()) if a['horizontal']]
    if horiz:
        span0, span1 = x0 + ring + gap, x0 + cell_w - ring - gap
        total = sum(a['w'] for a in horiz) + gap * (len(horiz) - 1)
        cx = span0 + max(0.0, (span1 - span0 - total) / 2.0)
        for art in horiz:
            fy = y0 + cell_h - ring + (ring - art['h']) / 2.0
            out.append({'art': art, 'x': cx, 'y': fy})
            cx += art['w'] + gap
    vert = [a for a in item.get('artifacts', ()) if not a['horizontal']]
    if vert:
        span0, span1 = y0 + ring + gap, y0 + cell_h - ring - gap
        total = sum(a['h'] for a in vert) + gap * (len(vert) - 1)
        cy = span0 + max(0.0, (span1 - span0 - total) / 2.0)
        for art in vert:
            fx = x0 + cell_w - ring + (ring - art['w']) / 2.0
            out.append({'art': art, 'x': fx, 'y': cy})
            cy += art['h'] + gap
    return out


def placement_states(grid, items, interp=3):
    """Состояния анимации: сетка появляется, элементы ставятся по одному.

    Кадр — словарь {'widths', 'heights', 'placed', 'hold'}: размеры
    столбцов/строк, список размещённых элементов и признак «пауза» (кадр,
    пришедший на смену скачку). Переход геометрии между постановками
    разбит на interp шагов линейной интерполяции.
    """
    widths = list(grid.widths)
    heights = list(grid.heights)
    placed = []
    states = [{'widths': widths, 'heights': heights, 'placed': [],
               'hold': True}]
    for item in placement_order(items):
        old_w, old_h = widths, heights
        widths, heights = place(grid, item, widths, heights)
        placed = placed + [item]
        for k in range(1, interp + 1):
            t = k / float(interp)
            states.append({
                'widths': [a + (b - a) * t for a, b in zip(old_w, widths)],
                'heights': [a + (b - a) * t for a, b in zip(old_h, heights)],
                'placed': placed,
                'hold': k == interp,
            })
    return states
