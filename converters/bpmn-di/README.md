# Конвертер `bpmn-di` — BPMN-раскладка портом `bpmn-di-generator`

Каталог — **готовый к встраиванию конвертер ЯРБП** (`! как бпмн-ди`): та же
структура, что у конвертеров проекта yarbp (`src/js/converters/<id>/`), тот же
контракт (`index.js` + `converter.js` + `renderer.js` + `suggestions.js`).
Копируется в yarbp целиком:

```text
src/js/converters/bpmn-di/          ← весь этот каталог
```

и добавляется одной строкой в `CONVERTER_DEFINITIONS` (`registry.js`):

```js
import { bpmnDiConverter } from './bpmn-di/index.js';
```

## Что внутри

| Файл | Роль | Откуда |
| --- | --- | --- |
| `index.js` | паспорт конвертера (`id: 'bpmn-di'`, `names: ['bpmn-di','бпмн-ди']`) | по контракту yarbp |
| `converter.js` | AST → модель (`buildModel`) → DI → XML | из `bpmn/converter.js` |
| `BpmnDiGenerator.js` | `recalculateDi(model, options)` — вызов раскладки | из `bpmn/BpmnDiGenerator.js` (без кэша) |
| `serializeBpmn.js` | модель → BPMN 2.0 XML с DI-слоем | **копия** из `bpmn/` |
| `renderer.js`, `BpmnDiagram.js` | панель результата (XML и предпросмотр bpmn-js) | **копии** из `bpmn/` |
| `suggestions.js`, `suggestionSources.js` | словарь подсказок разметки | **копии** из `bpmn/` |
| `layout/index.js` | реестр модулей раскладки (модуль один) | из `bpmn/layout/index.js` |
| `layout/algorithms.js` | словарь директивы `! алгоритм-автораскладки` | из `bpmn/layout/algorithms.js` |
| `layout/dibpmn/**` | **порт** `bpmn-di-generator.py` | этот репозиторий |

Генерация DI-слоя взята из существующего конвертера `bpmn` (та же
`serializeBpmn` + запись геометрии в модель), автораскладка — порт
`bpmn-di-generator.py` (шаги 1–9, см. `readme.md` этого репозитория).

Импорты, которые работают только внутри yarbp (ожидаемо): `../../core/…`,
`../../utils/…`, `../shared/bpmnModel/…`, `../contract.js`. Свой код порта
(`layout/dibpmn/**`) зависимостей не имеет — это ES-модули без импортов вне
каталога, как и требует контракт модуля раскладки.

## Порт: что где лежит

| Файл порта | Разделы `bpmn-di-generator.py` |
| --- | --- |
| `constants.js` | «Константы шагов», наборы тегов |
| `textMetrics.js` | `wrap_words`, `plate_size`, `text_lines` |
| `diagram.js` | `class Diagram` (разбор) → адаптер `BpmnDefinitions` → `Diagram` |
| `geometry.js` | `_rects_overlap`, `_seg_hits_rect`, `_seg_crosses_rect`, `_seg_orient`, `rect_seg_dist`, `rect_dist`, `_box_hit_point` |
| `step01Branches.js` | «Шаг 1»: `outgoing`, `incoming`, `structure_elements`, `link_pairs`, `boundary_children`, `rootElements`, `assign_branches`, `assign_steps` |
| `ring.js` | `class Ring`, `required_cell`, `artifact_rects`, `span_need` |
| `sizes.js` | `element_size`, `is_collapsed`, `role_of`, `assign_roles`, `artifact_size`, `element_artifacts`, `element_groups`, `group_frames` |
| `grid.js` | `class Grid`, `build_network`, `placement_order`, `offsets`, `place`, `element_center`, `element_box`, `attach_box`, `item_boxes`, `grid_coords` |
| `step04Flows.js` | «Шаг 4»: `handle`, `first_outgoing`, `arrow_type`, `route_sequence_flows`, `resolve_artifacts` (A14) |
| `step05Compress.js` | «Шаг 5»: `grid_flow_type`, `grid_waypoints`, `derive_grid`, `valid_grid`, `build_state`, `_recalc`, `try_step`, `_elem_at`, `_analyze`, `h_pass`, `v_pass`, `compress` |
| `frame.js` | `content_bbox`, `subprocess_size` |
| `structure.js` | `layout_structure` (оркестровка шагов) |
| `convertDi.js` | `_add_structure_di` (DI-записи структуры и подпроцессов) |
| `BpmnDiLayoutGenerator.js` | контракт модуля раскладки: `new(model, options).generate()` |

### Состояние порта

Портирован **весь алгоритм**: шаги 1–9 (ветки и шаги, модель сетки, размеры и
размещение, линии тока, сжатие сетки, потоки сообщений и ассоциации, подписи,
полосные сжатия, изолированные фрагменты), сборка DI-словаря (`pool_shapes`,
`scheme_blocks`, `route_cross_message_flows`, `place_cross_message_labels`,
`build_di_layer`) и запись геометрии в модель.

Сверка с прототипом — `tests/bpmn-di/run.py`:

```powershell
python tests\bpmn-di\run.py --di examples\1\1.bpmn examples\2\2.bpmn
```

сравнивает **итоговый DI-словарь** порта (`shapes` + `edges`) со словарём
`BpmnLayoutGenerator.generate_di_layer` прототипа тем же допуском 1e-6.
«Пиксель в пиксель» — это и есть равенство этих чисел: фигуры, подписи,
ломаные, пулы, дорожки, «чёрные ящики» и межпроцессные потоки сообщений.

`examples/2/2.bpmn` (большая наивная схема) — самая тяжёлая: прототип тратит
на неё ~70 с, порт на порядок быстрее (плоские массивы вместо аллокаций в
горячих проверках, отсев звеньев по габаритам, переиспользование ломаных в
пробах шага 8, целочисленный Дейкстра развода потоков сообщений, кэши
`plateSize`/`placementOrder`/подписей элементов). Итоговый DI совпадает с
прототипом в пределах допуска сверки 1e-6; полная побитовая идентичность
сохраняется при 60 итерациях биссекции `maxValid` (в порте 40 — см. п. 10
отличий).

## Контракт порта yarbp (PORT-CONTRACT.md)

§1 контракта внесён в upstream; структура каталога и точки входа (§2)
сохранены. Изменённые файлы:

| Файл | Что сделано |
| --- | --- |
| `layout/dibpmn/diagram.js` | `defaultShapeSize` отдаёт `{ w, h }` (`DEFAULT_SIZES` записаны как `{ width, height }`); у привязок данными (`dataInputAssociation` / `dataOutputAssociation`) имя не берётся — в BPMN у них нет подписи |
| `suggestions.js` | `doc` директивы `! алгоритм-автораскладки` строится из `LAYOUT_ALGORITHM_TITLES` |
| `tests/bpmn-di/run.py`, `tests/bpmn-di/port.js` | прогон `--no-bounds`: модель с `bounds: null` у всех узлов против модели, где `bounds` равны `DEFAULT_SIZES` (геометрия совпадает с допуском 1e-6) |

Новых полей модели адаптеру `diagram.js` не понадобилось (§3.5).

## Отличия порта от исходника

1. **Вход — модель, а не файл.** Прототип разбирает `.bpmn` и берёт размеры
   форм из исходного DI-слоя (`di_shapes`); в yarbp геометрия приходит из
   разметки (`node.bounds`) или не приходит вовсе — тогда берутся размеры форм
   по умолчанию (`DEFAULT_SIZES`, те же числа, что у конвертера `bpmn`).
2. **Шлюзы по тегу.** В исходнике шлюз опознаётся подстрокой `Gateway` в id
   (`A4`); здесь — подстрокой в id **или** в теге элемента (разметка yarbp id
   по тегу не строит).
3. **Порядок дорожек.** Прототип сортирует дорожки по `y` фигуры дорожки из
   DI; в модели геометрии дорожек нет — порядок берётся как объявлен.
4. **Узел вне дорожек** получает роль 1 — как в исходнике (`role_of`): у
   процесса без `laneSet` одна дорожка, пул без дорожек получает свою рамку
   вокруг содержимого (`pool_shapes`).
5. **Членство в группах** — по `group.owners` модели (в исходнике — по
   `categoryValueRef` узла).
6. **Сноски** берутся из `collaboration.textAnnotations` (yarbp переносит туда
   сноски процессов).
7. **Кэша раскладки нет** (`BpmnDiGenerator.js`): порт детерминирован и
   считает раскладку целиком.
8. **Директива `! не-сдвигать-события-конца`** разбирается (словарь подсказок
   её знает), но порт её не читает — у него своя раскладка конечных событий.
9. **Имя привязки данными не подпись.** Модель yarbp кладёт в `name` у
   `dataInputAssociation` / `dataOutputAssociation` имя объекта данных
   (наследство прежнего DI); в BPMN подписи у привязки нет — адаптер имя
   отбрасывает, иначе шаг 7 пытается поставить плашку и падает
   (`labels: no place for DataOutputAssociation_1 ...`).
10. **Биссекция `maxValid` — 40 итераций вместо 60.** Порог максимального
    сдвига полосы (шаг 8) ищется делением пополам с точностью `lim / 2^40`
    (≈ 1e-9 ед. — на три порядка ниже допуска сверки 1e-6); число
    проходов/раундов алгоритма не меняется. При 60 итерациях DI порта
    совпадает с прототипом побитово.

## Директивы

```yarbp
! как БПМН-ДИ
! алгоритм-автораскладки bpmn-di
```

Алиасы значения: `bpmn-di`, `bpmn.di`, `bpmndi`, `di`, `бпмн-ди`, `бпмн.ди`,
`ди`. Неизвестное значение — предупреждение конвертера и раскладка по
умолчанию (она же единственная).

## Проверка

```powershell
python tests\bpmn-di\run.py                                   # шаги 1–5 на simple.bpmn
python tests\bpmn-di\run.py --di                              # DI-слой simple.bpmn
python tests\bpmn-di\run.py --di examples\1\1.bpmn examples\2\2.bpmn
python tests\bpmn-di\run.py --di tests\bpmn-di\cases\pool-no-lanes.bpmn
python tests\bpmn-di\run.py --no-bounds                       # модель без bounds vs DEFAULT_SIZES
python tests\bpmn-di\run.py --no-bounds examples\1\1.bpmn
```

`run.py` поднимает локальный HTTP-сервер (Chrome не грузит ES-модули из
`file://`), гоняет `tests/bpmn-di/port.js` в headless Chrome и сравнивает
результат с `tests/bpmn-di/reference.py` — эталон считает сам прототип
(`bpmn-di-generator.py`). `--di` сверяет итоговый DI-словарь (`shapes` +
`edges`) с `BpmnLayoutGenerator.generate_di_layer`; без флага сверяются
промежуточные шаги 1–5 и проверяется, что генератор заполняет геометрию.
`--no-bounds` — прогон «модель без `bounds`»: одна и та же модель с
`bounds: null` у всех узлов и с `bounds`, равными `DEFAULT_SIZES`, — геометрия
обоих прогонов обязана совпасть (допуск 1e-6).

`examples/2/2.bpmn` считается долго (прототип ~70 с), поэтому запускать её
лучше отдельной командой, а не в общем прогоне.
