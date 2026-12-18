"""Адаптер над прототипом bpmn-di-generator.py: пошаговый прогон + сцены."""
import importlib.util
import os

from .model import Diagram

_HERE = os.path.dirname(os.path.abspath(__file__))   # visualizer/bmlab
_VISUALIZER_DIR = os.path.dirname(_HERE)             # visualizer
REPO_ROOT = os.path.dirname(_VISUALIZER_DIR)         # корень репозитория
PROTO_PATH = os.path.join(REPO_ROOT, 'bpmn-di-generator.py')


def load_prototype():
    spec = importlib.util.spec_from_file_location('bpmn_di_generator',
                                                  PROTO_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _snapshot(gen):
    return {
        'elems': {k: dict(v) for k, v in gen.elem_params.items()},
        'edges': {k: {'waypoints': [tuple(p) for p in v['waypoints']],
                      'label': v.get('label')}
                  for k, v in gen.edges_params.items()},
    }


def _make_instrumented_class(mod):
    class Instrumented(mod.BpmnLayoutGenerator):
        def __init__(self):
            super().__init__()
            self.opt_steps = []

        def _shift_elements(self, idx, axis):
            before = _snapshot(self)
            res = super()._shift_elements(idx, axis)
            after = _snapshot(self)
            self.opt_steps.append({
                'idx': idx, 'axis': axis, 'next': res,
                'before': before, 'after': after,
            })
            return res

    return Instrumented


class StepRun:
    """Прототип, запущенный по шагам с доступом к промежуточным состояниям."""

    def __init__(self, bpmn_path):
        self.bpmn_path = bpmn_path
        self.mod = load_prototype()
        with open(bpmn_path, 'r', encoding='utf-8') as f:
            self.source_xml = f.read()
        self.diagram = Diagram(xml_text=self.source_xml)

        # файл читаем сами в UTF-8: прототип открывает путь без encoding,
        # на Windows это cp1251 и кириллица в именах ломается
        mgr = self.mod.BpmnXmlManager(None)
        mgr.set_input_xml(self.source_xml)
        mgr.collect_sizes()
        self.mgr = mgr
        self.process_repr = mgr.extract_process_dict_repr()

        self.gen = _make_instrumented_class(self.mod)()
        self.gen.repr = list(self.process_repr.values())[0]['children']
        self.gen.sizes = mgr.sizes_dict

    def structures(self):
        """Структуры прототипа: процесс и подпроцессы."""
        yield self.gen.repr
        for sp in self.gen.subprocesses:
            yield sp

    # --- шаги алгоритма ---
    def pass_branches(self):
        self.gen.call_process_handler('add_structure_attrs')

    def pass_columns(self):
        self.gen.call_process_handler('calc_grid_structure')

    def pass_grid(self):
        self.gen.calc_grid_sizes()

    def pass_coords(self):
        self.gen.call_process_handler('calc_elems_coords')

    def pass_edges(self):
        self.gen.call_process_handler('calc_edges')

    def pass_optimize(self):
        self.gen.optimize_layout()

    def pass_pool(self):
        self.gen.update_pool()

    def to_di_xml(self):
        return self.mgr.generate_di_layer_xml(
            {**self.gen.elem_params, **self.gen.edges_params})

    def di_xml(self, elems=None, edges=None):
        """DI-слой исходника с подменённой геометрией из переданных словарей."""
        self.mgr.set_input_xml(self.source_xml)
        payload = {}
        if elems is not None:
            payload.update(elems)
        if edges is not None:
            payload.update(edges)
        return self.mgr.generate_di_layer_xml(payload)

    def lane_shape_ids(self):
        """id фигур дорожек/пула (их прячем, пока раскладка не готова)."""
        ids = list(self.diagram.di_lanes.keys())
        return ids
