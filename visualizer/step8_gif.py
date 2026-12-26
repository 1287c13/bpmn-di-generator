"""Шаг 8: полосные сжатия — GIF на examples/1.

Финал шага 7 (элементы с артефактами, линии тока, потоки сообщений,
ассоциации, подписи) — схема сжимается полосами: внутри шага сетки
игнорируются, работаем с чистыми координатами; сетка — только идентификатор
полос (все элементы одного столбца / одной строки). Горизонтальный проход:
столбцы по очереди слева направо, полоса сдвигается влево на максимально
возможную величину; вертикальный: строки сверху вниз, сдвиг вверх; проходы
повторяются до стабилизации (как шаг 5). Полоса движется целиком —
выравнивание и геометрия внутри колонок/строк не меняются. Предел сдвига —
зазор до соседних видимых объектов не меньше SPACE (пустой резерв ячейки
коллайдером не считается) и корректность линий тока (тип стрелки заморожен
с шага 4, ломаная по новым
координатам; единственное изменение — удаление вертикального звена, когда
концы легли на одну горизонталь). Артефакты едут со своими элементами,
потоки сообщений, ассоциации и подписи пересчитываются заново по правилам
шагов 6–7.

Кадры ч/б: на каждый сдвиг — два кадра (до и после); подсвечивается полоса —
светло-серая полоса на месте её элементов; светлая рамка начального габарита
схемы остаётся в кадре (видно, сколько пустого места убрано); финал — чистая
схема без подсветки, отдельным PNG 2×.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bmlab import bands8, compress5, grid3, labels7
from bmlab.arrows4 import route_sequence_flows
from bmlab.gifs import prepare_frames, save_gif
from bmlab.model import Diagram
from step3_gif import artifact_svg, element_svg
from step4_gif import flow_svg
from step6_gif import assoc_svg
from step7_gif import label_svg

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))   # visualizer
REPO_ROOT = os.path.dirname(SCRIPT_DIR)                   # корень репозитория
EX2 = os.path.join(REPO_ROOT, 'examples', '2', '2.bpmn')
IMAGES = os.path.join(REPO_ROOT, 'docs', 'images', 'example-2')
WORK = Path(tempfile.gettempdir()) / 'bpmn-layout-viz' / 'step8'
FRAMES = WORK / 'frames'

FW = 1200                       # ширина кадра GIF, px
PNG_FW = 2400                   # ширина финального PNG (2x от кадра GIF), px
MARGIN = 22.0                   # поля кадра, px
DPR = 2                         # рендер в 2x и уменьшение (сглаживание)
START_HOLD, BEFORE, AFTER, END_HOLD = 900, 130, 250, 1300   # мс

HILITE = '#E9E9E9'              # подсветка полосы (столбец/строка)
GHOST = '#C8C8C8'               # рамка начального габарита схемы

GIF_NAME = 'step-08-band-compression.gif'
PNG_NAME = 'step-08-band-compression.png'


def content_bbox(geom):
    """Габарит содержимого кадра: боксы, артефакты, подписи."""
    x0, y0, x1, y1 = 1e18, 1e18, -1e18, -1e18
    for b in geom['boxes'].values():
        x0, y0 = min(x0, b[0]), min(y0, b[1])
        x1, y1 = max(x1, b[0] + b[2]), max(y1, b[1] + b[3])
    for pls in geom['places'].values():
        for pl in pls:
            art = pl['art']
            x0, y0 = min(x0, pl['x']), min(y0, pl['y'])
            x1, y1 = max(x1, pl['x'] + art['w']), max(y1, pl['y'] + art['h'])
    for lb in geom['labels']:
        r = lb['rect']
        x0, y0 = min(x0, r[0]), min(y0, r[1])
        x1, y1 = max(x1, r[0] + r[2]), max(y1, r[1] + r[3])
    return (x0, y0, x1, y1)


def make_plan(bbox, width=FW, margin=MARGIN):
    """План кадра: масштаб по габариту содержимого и его левому верхнему углу."""
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    scale = (width - 2 * margin) / w
    fh = int(round(h * scale + 2 * margin))
    return {'scale': scale, 'fw': width, 'fh': fh, 'k': width / float(FW),
            'x0': x0, 'y0': y0, 'w': w, 'h': h, 'margin': margin}


def _unnamed(flows, kind):
    """Копии линий для отрисовки без имён (подписи рисует шаг 8)."""
    return [{'id': f['id'], 'kind': kind, 'waypoints': f['waypoints'],
             'name': ''} for f in flows]


def strip_rect(geom, band_ids, axis):
    """Прямоугольник подсветки полосы (в координатах схемы): столбец —
    по x-диапазону элементов полосы на всю высоту содержимого; строка —
    по y-диапазону на всю ширину."""
    x0, y0, x1, y1 = content_bbox(geom)
    bx0 = min(geom['boxes'][i][0] for i in band_ids)
    by0 = min(geom['boxes'][i][1] for i in band_ids)
    bx1 = max(geom['boxes'][i][0] + geom['boxes'][i][2] for i in band_ids)
    by1 = max(geom['boxes'][i][1] + geom['boxes'][i][3] for i in band_ids)
    if axis == 'h':
        return (bx0, y0, bx1 - bx0, y1 - y0)
    return (x0, by0, x1 - x0, by1 - by0)


def svg_frame(geom, plan, items, frame=None, strip=None):
    """SVG-кадр: рамка начального габарита (frame), подсветка полосы (strip),
    элементы с артефактами, линии всех видов, подписи."""
    s, fw = plan['scale'], plan['fw']
    fh, k = plan['fh'], plan['k']
    ox, oy = plan['x0'], plan['y0']
    m = plan['margin']

    def X(x):
        return m + (x - ox) * s

    def Y(y):
        return m + (y - oy) * s

    parts = []
    if strip is not None:
        sx, sy, sw, sh = strip
        parts.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" '
                     'fill="%s"/>'
                     % (X(sx), Y(sy), sw * s, sh * s, HILITE))
    if frame is not None:
        fx, fy, fw_, fh_ = frame
        parts.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" '
                     'fill="none" stroke="%s" stroke-width="%.2f"/>'
                     % (X(fx), Y(fy), fw_ * s, fh_ * s, GHOST, 0.6 * k))
    for it in items:
        bx = geom['boxes'][it['id']]
        parts.append(element_svg(it, X(bx[0] + bx[2] / 2.0),
                                 Y(bx[1] + bx[3] / 2.0), s, k))
        for place in geom['places'].get(it['id'], ()):
            parts.append(artifact_svg(place['art'], X(place['x']),
                                      Y(place['y']), s, k))
    for fl in _unnamed(geom['flows'], 'sequence'):
        parts.append(flow_svg(fl, X, Y, s, k))
    for fl in _unnamed(geom['msg_flows'], 'message'):
        parts.append(flow_svg(fl, X, Y, s, k))
    for a in geom['assoc']:
        parts.append(assoc_svg(a['waypoints'], X, Y, s, k))
    for lab in geom['labels']:
        parts.append(label_svg(lab, X, Y, s, k))
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
            'viewBox="0 0 %d %d"><rect x="0" y="0" width="%d" height="%d" '
            'fill="#FFFFFF"/>%s</svg>'
            % (fw, fh, fw, fh, fw, fh, ''.join(parts)))


PAGE = ('<!DOCTYPE html><html><head><meta charset="utf-8"><style>'
        'html,body{margin:0;padding:0;background:#fff;overflow:hidden}'
        '</style></head><body><div id="root"></div></body></html>')

WAIT = ('const done = arguments[arguments.length - 1];'
        'requestAnimationFrame(function () { requestAnimationFrame(done); });')


def shoot_frames(svgs, fh, fw=FW, out_dir=None):
    """Снять кадры headless Chrome: SVG → скриншот → уменьшить до 1x."""
    from PIL import Image
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    out_dir = Path(out_dir) if out_dir else FRAMES
    WORK.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    page = WORK / 'frame.html'
    page.write_text(PAGE, encoding='utf-8')
    opts = Options()
    opts.add_argument('--headless=new')
    opts.add_argument('--disable-gpu')
    opts.add_argument('--hide-scrollbars')
    opts.add_argument('--force-device-scale-factor=%d' % DPR)
    opts.add_argument('--window-size=%d,%d' % (fw + 80, fh + 300))
    driver = webdriver.Chrome(options=opts)
    paths = []
    try:
        driver.set_window_size(fw + 80, fh + 300)
        driver.get(page.as_uri())
        for i, svg in enumerate(svgs):
            driver.execute_script(
                'document.getElementById("root").innerHTML = arguments[0];',
                svg)
            driver.execute_async_script(WAIT)
            raw = out_dir / ('%03d-raw.png' % i)
            driver.save_screenshot(str(raw))
            im = Image.open(raw)
            im = im.crop((0, 0, fw * DPR, fh * DPR)).resize((fw, fh),
                                                           Image.LANCZOS)
            out = out_dir / ('%03d.png' % i)
            im.save(out)
            im.close()
            raw.unlink()
            paths.append(str(out))
            if i % 10 == 0:
                print('frame %d/%d' % (i + 1, len(svgs)), flush=True)
    finally:
        driver.quit()
    return paths


def boxes_bbox(boxes):
    """Габарит боксов элементов (чистые координаты)."""
    xs = [b[0] for b in boxes.values()]
    ys = [b[1] for b in boxes.values()]
    x2 = [b[0] + b[2] for b in boxes.values()]
    y2 = [b[1] + b[3] for b in boxes.values()]
    return min(xs), min(ys), max(x2), max(y2)


def min_gap(boxes, axis):
    """Фактический минимальный зазор между соседними боксами по оси (сверка).

    Соседние — пары с перекрытием проекций на другую ось; зазор — между
    обращёнными сторонами. В расчёте шага не участвует: коллайдер — сам
    элемент (его форма), и зазор после сжатия — SPACE.
    """
    best = None
    ids = list(boxes)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = boxes[ids[i]], boxes[ids[j]]
            if axis == 0:
                if not (a[1] + bands8.EPS < b[1] + b[3]
                        and b[1] + bands8.EPS < a[1] + a[3]):
                    continue
                g = max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2])
            else:
                if not (a[0] + bands8.EPS < b[0] + b[2]
                        and b[0] + bands8.EPS < a[0] + a[2]):
                    continue
                g = max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3])
            if g > bands8.EPS:
                best = g if best is None else min(best, g)
    return best


def probe(boxes0, boxes_f, log, diagram, items, fds, places0, labels7rec):
    """Печать модели шага 8 (для сверки, без рендера)."""
    nh = sum(1 for e in log if e['axis'] == 'h')
    nv = len(log) - nh
    print('moves: %d (h %d, v %d); SPACE=%g' % (len(log), nh, nv, bands8.SPACE))
    for e in log:
        name = 'col' if e['axis'] == 'h' else 'row'
        print('  %s %2d  shift %8.2f  %s'
              % (name, e['band'], e['delta'],
                 ('geometry: ' + e['why']) if e['why'] else 'gap'))
    b0 = boxes_bbox(boxes0)
    bf = boxes_bbox(boxes_f)
    print('boxes bbox: (%.1f,%.1f)..(%.1f,%.1f) %.1f x %.1f -> '
          '(%.1f,%.1f)..(%.1f,%.1f) %.1f x %.1f'
          % (b0[0], b0[1], b0[2], b0[3], b0[2] - b0[0], b0[3] - b0[1],
             bf[0], bf[1], bf[2], bf[3], bf[2] - bf[0], bf[3] - bf[1]))
    geom = bands8.geometry(diagram, items, fds, boxes_f, places0, boxes0)
    places7 = {lb['id']: lb['place'] for lb in labels7rec}
    changed = [lb['id'] for lb in geom['labels']
               if places7.get(lb['id']) != lb['place']]
    print('labels: %d; place changed vs step 7: %d %s'
          % (len(geom['labels']), len(changed), changed))
    arts = bands8.artifact_offsets(places0, boxes0)
    arects = bands8.art_rects(arts, boxes_f)
    print('flows valid:', bands8.valid(fds, boxes_f, geom['flows'], arects))
    print('gaps after: X=%g Y=%g'
          % (min_gap(boxes_f, 0), min_gap(boxes_f, 1)))
    own = {fd['id']: (fd['src'], fd['tgt']) for fd in fds}
    cb = None
    for fl in geom['flows']:
        for p, q in zip(fl['waypoints'], fl['waypoints'][1:]):
            for bid, box in boxes_f.items():
                if bid in own[fl['id']]:
                    continue
                d = bands8.rect_seg_dist(box, p, q)
                cb = d if cb is None else min(cb, d)
    print('min clearance line->foreign box: %.2f' % cb)


def main(probe_only=False):
    diagram = Diagram(path=EX2)
    grid, items = grid3.build_network(diagram)
    widths, heights = list(grid.widths), list(grid.heights)
    for item in grid3.placement_order(items):
        widths, heights = grid3.place(grid, item, widths, heights)
    flows = route_sequence_flows(diagram, grid, items, widths, heights)
    state0 = compress5.build_state(grid, items, diagram, flows, widths, heights)
    state_c, _log5 = compress5.compress(state0)
    state_f, lab7, _llog7 = labels7.place_labels(state_c, diagram, grid, items)

    # --- шаг 8: чистые координаты; полосы — по сеточным идентификаторам
    boxes0, _sf = compress5.derive(state_f)
    boxes0 = {k: list(v) for k, v in boxes0.items()}
    fds = state_f['flow_defs']
    cols, rows = bands8.capture(state_f, items)
    places0 = labels7.geometry(state_f, diagram, grid, items)['places']
    arts = bands8.artifact_offsets(places0, boxes0)
    roles = {it['id']: it['role'] for it in items}
    attached = {it['id']: it['attached'] for it in items
                if it.get('attached')}
    def labels_ok(nb):
        return bands8._labels_ok(diagram, items, fds, nb, places0, boxes0,
                                 lane_gap=bands8.LANE_GAP)

    def lane_labels(nb):                  # содержимое дорожки — и подписи
        res = bands8._place_labels_at(diagram, items, fds, nb, places0,
                                      boxes0, kinds=('element',))
        return res[0] if res is not None else None

    boxes_f, log = bands8.compact(
        fds, boxes0, cols, rows, arts,
        labels_ok=labels_ok,
        roles=roles, lane_gap=bands8.LANE_GAP, attached=attached,
        lane_labels=lane_labels)

    if probe_only:
        probe(boxes0, boxes_f, log, diagram, items, fds, places0, lab7)
        return

    states = [boxes0] + [e['boxes'] for e in log]
    geoms = [bands8.geometry(diagram, items, fds, st, places0, boxes0,
                             cols, rows)
             for st in states]
    bbox0 = content_bbox(geoms[0])
    plan = make_plan(bbox0)
    frame0 = (bbox0[0], bbox0[1], bbox0[2] - bbox0[0], bbox0[3] - bbox0[1])
    svgs = [svg_frame(geoms[0], plan, items, frame=frame0, strip=None)]
    for i, e in enumerate(log):
        sb = strip_rect(geoms[i], e['ids'], e['axis'])
        sa = strip_rect(geoms[i + 1], e['ids'], e['axis'])
        svgs.append(svg_frame(geoms[i], plan, items, frame=frame0, strip=sb))
        svgs.append(svg_frame(geoms[i + 1], plan, items, frame=frame0,
                              strip=sa))
    svgs.append(svg_frame(geoms[-1], plan, items, frame=frame0, strip=None))
    durations = [START_HOLD] + [BEFORE, AFTER] * len(log) + [END_HOLD]
    print('frames:', len(svgs), flush=True)
    paths = shoot_frames(svgs, plan['fh'])
    imgs = prepare_frames(paths, crop=False)
    os.makedirs(IMAGES, exist_ok=True)
    gif = save_gif(imgs, os.path.join(IMAGES, GIF_NAME), durations, colors=32)

    bbox_f = content_bbox(geoms[-1])
    kpng = PNG_FW / float(FW)
    hi_plan = make_plan(bbox_f, width=PNG_FW, margin=MARGIN * kpng)
    hi_svg = svg_frame(geoms[-1], hi_plan, items, frame=None, strip=None)
    hi_path = shoot_frames([hi_svg], hi_plan['fh'], hi_plan['fw'],
                           WORK / 'png')[0]
    png = os.path.join(IMAGES, PNG_NAME)
    shutil.copyfile(hi_path, png)
    print('gif:', gif)
    print('png:', png, hi_plan['fw'], 'x', hi_plan['fh'])


if __name__ == '__main__':
    main(probe_only='--probe' in sys.argv)

