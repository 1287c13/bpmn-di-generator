"""Адаптер над прототипом bpmn-di-generator.py: шаг 1 по структурам.

Прототип реализует новый алгоритм (шаги 1–8); для иллюстрации шага 1 нужны
ветки (assign_branches) и шаги (assign_steps) каждой структуры — процесса и
подпроцессов. StepRun вызывает эти функции прототипа и раскладывает
результат по словарям узлов (branch / col) для step1_gif.
"""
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


class StepRun:
    """Прототип, запущенный по шагам: ветки и шаги каждой структуры.

    structures() отдаёт словари узлов {id: {'id', 'tag', 'branch', 'col'}}
    в порядке: процесс, затем подпроцессы (в порядке XML, с вложенными).
    """

    def __init__(self, bpmn_path):
        self.bpmn_path = bpmn_path
        self.mod = load_prototype()
        with open(bpmn_path, 'r', encoding='utf-8') as f:
            self.source_xml = f.read()
        self.diagram = Diagram(xml_text=self.source_xml)   # модель bmlab
        self.pdiagram = self.mod.Diagram(xml_text=self.source_xml)
        self._structs = []
        self._elems = []
        self._collect(None)

    def _collect(self, sp_id):
        elems = self.mod.structure_elements(self.pdiagram, sp_id)
        st = {}
        for eid in elems:
            st[eid] = {'id': eid, 'tag': self.pdiagram.nodes[eid]['tag']}
        self._structs.append(st)
        self._elems.append(elems)
        for eid in elems:
            if self.pdiagram.nodes[eid]['tag'] == 'subProcess':
                self._collect(eid)

    def structures(self):
        """Структуры: процесс и подпроцессы."""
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
