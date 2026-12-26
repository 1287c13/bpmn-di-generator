"""Шаг 9: финальный сдвиг изолированных фрагментов — GIF на examples/2.

Раскладка — как в `layout_structure` прототипа: шаги 3–8 (сетка, стрелки,
сжатие, подписи, полосные сжатия) → изолированные фрагменты шага 9.

Кадр — раскладка процесса 1 примера 2 целиком (элементы с артефактами,
линии всех видов, подписи). Кадры короткой серии:
  1) раскладка после шага 8;
  2) подсвечен фрагмент ловящей ссылки — «Блок расчёта» (корень `Event_2`);
  3) фрагмент сдвинут влево целиком (предел — коллайдеры шага 8);
  4) подсвечен событийный подпроцесс «Обработать отзыв заявления»
     (`Activity_22`) — он не сдвигается влево, а переносится в свободное
     место своей дорожки в створе чужих элементов;
  5) подпроцесс выведен из своей колонки (перенос на предварительное место);
  6) схема сдвинута целиком к стартовому событию (как после шага 8), цель
     подпроцесса пересчитана по якорю — финал.
Компакция освободившейся колонки на кадрах не разыгрывается — она уже
показана шагом 8; здесь достаточно одного сдвига всей схемы.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bmlab import bands8, compress5, grid3, labels7, model
from bmlab.arrows4 import route_sequence_flows
from bmlab.gifs import prepare_frames, save_gif
from bmlab.model import Diagram
from step8_gif import (content_bbox, make_plan, shoot_frames, svg_frame)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))   # visualizer
REPO_ROOT = os.path.dirname(SCRIPT_DIR)                   # корень репозитория
EX2 = os.path.join(REPO_ROOT, 'examples', '2', '2.bpmn')
IMAGES = os.path.join(REPO_ROOT, 'docs', 'images', 'example-2')
WORK = Path(tempfile.gettempdir()) / 'bpmn-layout-viz' / 'step9'

FW = 1200                       # ширина кадра GIF, px
PNG_FW = 2400                   # ширина финального PNG (2x от кадра GIF), px
MARGIN = 22.0                   # поля кадра, px
START_HOLD, STEP_HOLD, END_HOLD = 1400, 900, 2800   # мс

GIF_NAME = 'step-09-isolated-fragments.gif'
PNG_NAME = 'step-09-isolated-fragments.png'


def frag_rect(boxes, ids, pad=0.0):
    """Габарит фрагмента (x, y, w, h) по его боксам (+ поле подсветки)."""
    x0 = min(boxes[i][0] for i in ids)
    y0 = min(boxes[i][1] for i in ids)
    x1 = max(boxes[i][0] + boxes[i][2] for i in ids)
    y1 = max(boxes[i][1] + boxes[i][3] for i in ids)
    return (x0 - pad, y0 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad)


def with_outline(svg, plan, rect, k):
    """Рамка вокруг фрагмента поверх кадра (пунктир) — видно, что двигается.

    Подсветка-заливка ложится под элементы, и у одиночного элемента
    (событийный подпроцесс) её не видно — рамка поверх кадра показывает
    фрагмент явно.
    """
    s, m = plan['scale'], plan['margin']
    ox, oy = plan['x0'], plan['y0']
    tag = ('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="none" '
           'stroke="#111111" stroke-width="%.2f" stroke-dasharray="%.1f %.1f"/>'
           % (m + (rect[0] - ox) * s, m + (rect[1] - oy) * s,
              rect[2] * s, rect[3] * s, 1.1 * k, 5.0 * k, 3.5 * k))
    return svg.replace('</svg>', tag + '</svg>')


def union_bbox(geoms):
    """Общий габарит содержимого всех кадров (кадр не «прыгает»)."""
    bs = [content_bbox(g) for g in geoms]
    return (min(b[0] for b in bs), min(b[1] for b in bs),
            max(b[2] for b in bs), max(b[3] for b in bs))


def build_states(diagram):
    """Цепочка шагов 3–9 прототипа + снимки геометрии для кадров."""
    grid, items = grid3.build_network(diagram)
    widths, heights = list(grid.widths), list(grid.heights)
    for it in grid3.placement_order(items):
        widths, heights = grid3.place(grid, it, widths, heights)
    flows = route_sequence_flows(diagram, grid, items, widths, heights)
    state0 = compress5.build_state(grid, items, diagram, flows, widths, heights)
    state_c, _log5 = compress5.compress(state0)
    state_f, _labs, _log7 = labels7.place_labels(state_c, diagram, grid, items)

    boxes0, _flows = compress5.derive(state_f)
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

    def labels_ok_frag(nb):               # линии шага 6 — не коллайдеры
        return bands8._labels_ok(diagram, items, fds, nb, places0, boxes0,
                                 kinds=('element', 'flow'), lines=False,
                                 lane_gap=bands8.LANE_GAP)

    def lane_labels(nb):                  # содержимое дорожки — и подписи
        res = bands8._place_labels_at(diagram, items, fds, nb, places0,
                                      boxes0, kinds=('element',))
        return res[0] if res is not None else None

    boxes8, _log8 = bands8.compact(
        fds, boxes0, cols, rows, arts, roles=roles,
        lane_gap=bands8.LANE_GAP, labels_ok=labels_ok, attached=attached,
        lane_labels=lane_labels)
    boxes8 = bands8.align_gaps(boxes8, cols, rows)

    # --- шаг 9: фрагменты ловящих ссылок (сдвиг влево) --------------------
    boxes_s, log9 = model.shift_isolated_fragments(
        diagram, items, fds, boxes8, arts, space=bands8.SPACE,
        labels_ok=labels_ok_frag, attached=attached)
    # --- шаг 9: событийные подпроцессы (перенос в створ чужих) ------------
    plans = model.find_event_places(
        diagram, items, fds, boxes_s, arts, roles, space=bands8.SPACE,
        labels_ok=labels_ok_frag, attached=attached)
    boxes_final, log_ev = boxes_s, []
    boxes_mid, log8b, boxes_got = None, [], None
    cols_f, rows_f = cols, rows
    if plans:
        moved = set(i for p in plans for i in p['ids'])
        cols_f = {k: [i for i in v if i not in moved]
                  for k, v in cols.items()}
        rows_f = {k: [i for i in v if i not in moved]
                  for k, v in rows.items()}
        cols_f = {k: v for k, v in cols_f.items() if v}
        rows_f = {k: v for k, v in rows_f.items() if v}
        boxes_tmp, log_pre = model.apply_event_places(
            plans, boxes_s, fds, arts, roles, space=bands8.SPACE,
            labels_ok=labels_ok_frag, attached=attached)
        if len(log_pre) == len(plans):     # фрагменты выведены — компакция
            boxes_mid = boxes_tmp
            got, log8b = bands8.compact(
                fds, boxes_tmp, cols_f, rows_f, arts, roles=roles,
                lane_gap=bands8.LANE_GAP, labels_ok=labels_ok,
                attached=attached, lane_labels=lane_labels)
            got = bands8.align_gaps(got, cols_f, rows_f)
            boxes_got = got
            plans = model.find_event_places(   # место — заново по скомпакти-
                diagram, items, fds, got, arts, roles, space=bands8.SPACE,
                labels_ok=labels_ok_frag, attached=attached)  # рованной
            got2, log_ev = model.apply_event_places(
                plans, got, fds, arts, roles, space=bands8.SPACE,
                labels_ok=labels_ok_frag, attached=attached)
            boxes_final = got2 if len(log_ev) == len(plans) else got

    def geo(boxes, c=cols, r=rows):
        return bands8.geometry(diagram, items, fds, boxes, places0, boxes0,
                               c, r)

    # кадры: (боксы, подсветка-заливка, пунктирная рамка фрагмента)
    PAD = 10.0
    link_box = frag_rect(boxes8, log9[0]['ids'], PAD) if log9 else None
    ev_box = frag_rect(boxes_s, plans[0]['ids'], PAD) if plans else None
    ev_mid = frag_rect(boxes_mid, plans[0]['ids'], PAD) \
        if boxes_mid is not None else None
    ev_fin = frag_rect(boxes_final, plans[0]['ids'], PAD) if plans else None
    shots = [(boxes8, None, None, 'grid'),
             (boxes8, link_box, link_box, 'grid'),
             (boxes_s, None, None, 'grid'),
             (boxes_s, ev_box, ev_box, 'grid')]
    if boxes_mid is not None:              # подпроцесс выведен из колонки
        shots.append((boxes_mid, ev_mid, ev_mid, 'geo'))
    # схема сдвинута целиком к стартовому событию (как после шага 8) +
    # цель подпроцесса пересчитана по якорю
    shots.append((boxes_final, ev_fin, ev_fin, 'geo'))

    geoms, strips, outlines, kinds = [], [], [], []
    for boxes, st, ol, kind in shots:
        geoms.append(geo(boxes, cols_f, rows_f) if kind != 'grid'
                     else geo(boxes))
        strips.append(st)
        outlines.append(ol)
        kinds.append(kind)
    return {'items': items, 'geoms': geoms, 'strips': strips,
            'outlines': outlines, 'kinds': kinds,
            'log': {'shift': log9, 'plans': plans, 'event': log_ev,
                    'compact': log8b, 'mid': boxes_mid}}


def probe(states):
    """Печать модели шага 9 (для сверки, без рендера)."""
    log = states['log']
    print('фрагменты ловящих ссылок: %d' % len(log['shift']))
    for e in log['shift']:
        print('  %-12s элементов %2d  сдвиг %.2f  %s'
              % (e['frag'], len(e['ids']), e['delta'], e['why'] or ''))
    print('событийные подпроцессы: планов %d, перенесено %d'
          % (len(log['plans']), len(log['event'])))
    for p in log['plans']:
        print('  план %-12s x=%.1f y=%.1f  элементов %d'
              % (p['frag'], p['x'], p['y'], len(p['ids'])))
    for e in log['event']:
        print('  перенос %-12s dx=%.2f dy=%.2f -> (%.1f, %.1f)'
              % (e['frag'], e['dx'], e['dy'], e['to'][0], e['to'][1]))
    print('компакция без фрагмента: сдвигов %d; кадров всего %d'
          % (len(log['compact']), len(states['geoms'])))
    b0 = content_bbox(states['geoms'][0])
    bf = content_bbox(states['geoms'][-1])
    print('габарит содержимого: %.1f x %.1f -> %.1f x %.1f'
          % (b0[2] - b0[0], b0[3] - b0[1], bf[2] - bf[0], bf[3] - bf[1]))


def main(probe_only=False):
    diagram = Diagram(path=EX2)
    states = build_states(diagram)
    if probe_only:
        probe(states)
        return
    bbox = union_bbox(states['geoms'])
    plan = make_plan(bbox)
    b0 = content_bbox(states['geoms'][0])
    frame0 = (b0[0], b0[1], b0[2] - b0[0], b0[3] - b0[1])
    svgs = []
    for g, st, ol in zip(states['geoms'], states['strips'],
                         states['outlines']):
        svg = svg_frame(g, plan, states['items'], frame=frame0, strip=st)
        if ol is not None:
            svg = with_outline(svg, plan, ol, plan['k'])
        svgs.append(svg)
    durations = [START_HOLD] + [STEP_HOLD] * (len(svgs) - 2) + [END_HOLD]
    print('frames:', len(svgs), flush=True)
    paths = shoot_frames(svgs, plan['fh'])
    imgs = prepare_frames(paths, crop=False)
    os.makedirs(IMAGES, exist_ok=True)
    gif = save_gif(imgs, os.path.join(IMAGES, GIF_NAME), durations,
                   colors=32)
    kpng = PNG_FW / float(FW)
    hi_plan = make_plan(bbox, width=PNG_FW, margin=MARGIN * kpng)
    hi_svg = svg_frame(states['geoms'][-1], hi_plan, states['items'],
                       frame=None, strip=None)
    hi_path = shoot_frames([hi_svg], hi_plan['fh'], hi_plan['fw'],
                           WORK / 'png')[0]
    png = os.path.join(IMAGES, PNG_NAME)
    shutil.copyfile(hi_path, png)
    print('gif:', gif)
    print('png:', png, hi_plan['fw'], 'x', hi_plan['fh'])


if __name__ == '__main__':
    main(probe_only='--probe' in sys.argv)

