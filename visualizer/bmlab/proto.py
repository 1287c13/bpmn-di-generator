"""Адаптер над прототипом `bpmn-di-generator.py`: модель и шаги 1–9.

Визуализатор не держит собственной реализации алгоритма: `bmlab` вызывает
прототип (единственная реализация — шаги 1–9, пример 2 целиком: несколько
процессов, контейнеры, граничные и link-события, группы, артефакты).
`StepRun` нужен шагу 1 (`step1_gif.py`): ветки и шаги каждой структуры
(процесс и каждый контейнер — своей нумерацией).
"""
import importlib.util
import os

_HERE = os.path.dirname(os.path.abspath(__file__))   # visualizer/bmlab
_VISUALIZER_DIR = os.path.dirname(_HERE)             # visualizer
REPO_ROOT = os.path.dirname(_VISUALIZER_DIR)         # корень репозитория
PROTO_PATH = os.path.join(REPO_ROOT, 'bpmn-di-generator.py')

_CACHE = {}


def load_prototype():
    """Прототип (один экземпляр модуля на процесс визуализатора)."""
    if 'mod' not in _CACHE:
        spec = importlib.util.spec_from_file_location(
            'bpmn_di_generator', PROTO_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CACHE['mod'] = mod
    return _CACHE['mod']


class StepRun:
    """Прототип, запущенный по шагам: ветки и шаги каждой структуры.

    structures() отдаёт словари узлов {id: {'id', 'tag', 'branch', 'col'}}
    в порядке: процесс, затем его контейнеры (рекурсивно, по XML), затем
    следующий процесс.
    """

    def __init__(self, bpmn_path):
        self.bpmn_path = bpmn_path
        self.mod = load_prototype()
        with open(bpmn_path, 'r', encoding='utf-8') as f:
            self.source_xml = f.read()
        self.pdiagram = self.mod.Diagram(xml_text=self.source_xml)
        self._structs = []
        self._elems = []
        for pid in self.pdiagram.processes:
            self._collect(pid)

    def _collect(self, sp_id):
        elems = self.mod.structure_elements(self.pdiagram, sp_id)
        if not elems:
            return
        st = {}
        for eid in elems:
            st[eid] = {'id': eid, 'tag': self.pdiagram.nodes[eid]['tag']}
        self._structs.append(st)
        self._elems.append(elems)
        for eid in elems:
            if self.pdiagram.nodes[eid]['tag'] in self.mod.CONTAINER_TAGS:
                self._collect(eid)

    def structures(self):
        """Структуры: процесс и каждый контейнер (своя нумерация ветвей)."""
        for st in self._structs:
            yield st

    # --- шаги алгоритма ---
    def pass_branches(self):
        for st, elems in zip(self._structs, self._elems):
            for eid, num in self.mod.assign_branches(
                    self.pdiagram, elems).items():
                st[eid]['branch'] = num

    def pass_columns(self):
        for st, elems in zip(self._structs, self._elems):
            for eid, num in self.mod.assign_steps(
                    self.pdiagram, elems).items():
                st[eid]['col'] = num
