import sys
import json
import copy
from PySide6.QtCore import QObject, QThread, Signal, Qt
from PySide6.QtWidgets import QApplication, QDialog, QVBoxLayout, QPlainTextEdit, QPushButton, QLabel, QComboBox
from PySide6.QtGui import (QPainter, QColor, QPen, QIcon, QBrush, QPixmap, QFont, QKeySequence)
from solver.symbolic_solver import InitiateSolver
import sympy as sp
import os
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog,
    QDialogButtonBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout,
    QLabel, QLayout, QLineEdit, QListWidget, QMainWindow, QMessageBox,
    QPlainTextEdit, QPushButton, QRadioButton, QSizePolicy, QStackedLayout,
    QStackedWidget, QStyle, QVBoxLayout, QWidget
)

from gui.dialog_helpers import (ToolsGUI, SignalStdout, ThreadInitiate)
#from dialog_helpers import (ToolsGUI, SignalStdout, ThreadInitiate)

DialogTools = ToolsGUI()

class_methods = {
    "solve": {}
}

# ==========================================
# DIALOG KONFIGURACJI SYMBOLI
# ==========================================
class ManageSymbols(QDialog):
    def __init__(self, full_sym_dict: dict, subs_sym_dict: dict, mode: str, icon_pth: str = None) -> QDialog:
        """
        Adjust symbols
        Args:
            - full_sym_dict: dict
            - subs_sym_dict: dict
            - mode = "AG" | "SOL"
        """
        super().__init__()
        title_txt = "Aggregation substitution configuration" if mode == "AG" else "Solution substitution configuration"
        self.setWindowTitle(f"{title_txt}")
        self.setMinimumSize(300, 400)
        self.setModal(False)
        self.full_sym_dict = full_sym_dict
        self.keept_syms_dict = {}
        self.substituted_dict = subs_sym_dict
        self.filter_keep_syms_dict()
        self.current_type = None
        self.current_sym = None
        self.final_substituted_dict = None
        if icon_pth:
            self.setWindowIcon(QIcon(icon_pth))

        # Layouty:
        main_lt = QVBoxLayout(self)
        mid_h_lt = QHBoxLayout()
        bottom_lt = QHBoxLayout()

        self.left_lt = QVBoxLayout()
        self.midd_lt = QVBoxLayout()
        self.right_lt = QVBoxLayout()

        mid_h_lt.addLayout(self.left_lt)
        mid_h_lt.addWidget(DialogTools.create_separator(Line_direction = "V"))
        mid_h_lt.addLayout(self.midd_lt)
        mid_h_lt.addWidget(DialogTools.create_separator(Line_direction = "V"))
        mid_h_lt.addLayout(self.right_lt)

        main_lt.addLayout(mid_h_lt)
        main_lt.addWidget(DialogTools.create_separator(Line_direction = "V"))
        main_lt.addLayout(bottom_lt)

        # komponowanie layoutów głównych
        self.subs_list = QListWidget() # wpierdalam tutaj bo kontrola statusu guzików w compose_left_lt się do trgo odnosi
        self.compose_left_lt()
        self.compose_right_lt()
        self.compose_midd_lt() # na końcu bo midd_lt zależy od widżetu listy

        # layout dolny:
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close_dialog)
        save_btn = QPushButton("Apply changes")
        save_btn.clicked.connect(self.apply_changes)
        close_btn.setDefault(False)
        save_btn.setDefault(False)
        bottom_lt.addWidget(save_btn)
        bottom_lt.addWidget(close_btn)

    def compose_left_lt(self, alter_list: bool = True):
        DialogTools.clearLayout(self.left_lt)

        main_label = QLabel("Substituted")
        DialogTools.widget_font_resize(main_label, 13, centering = True)
        self.left_lt.addWidget(main_label)

        self.left_lt.addWidget(DialogTools.create_separator())

        self.left_lt.addStretch(2)
        
        self.type_box = DialogTools.makeLayout1(parent_lt = self.left_lt,
                                                sub_layout = QHBoxLayout(),
                                                widget = QComboBox(),
                                                label_txt = "Category: ",
                                                widget_contents = sorted([type for type in self.substituted_dict.keys()]),
                                                set_widgetCurrentItem = self.current_type,
                                                font_size = 11)

        if self.type_box.currentText() in self.substituted_dict:
            current_sym_list = sorted([sym for sym in self.substituted_dict[self.type_box.currentText()]])
        else:
            current_sym_list = []
            print("chujnia z grzybnią")
        self.symbol_box = DialogTools.makeLayout1(parent_lt = self.left_lt,
                                                sub_layout = QHBoxLayout(),
                                                widget = QComboBox(),
                                                label_txt = "Symbol: ",
                                                widget_contents = current_sym_list,
                                                font_size = 11,
                                                set_widgetCurrentItem = self.current_sym)


        val_label = DialogTools.makeLayout1(parent_lt = self.left_lt,
                                            sub_layout = QHBoxLayout(),
                                            widget = QLabel(),
                                            label_txt = "Value: ",
                                            widget_contents = "",
                                            font_size = 11)

        self.left_lt.addStretch(3)
        
        def _alter_val_label():
            self.current_sym = self.symbol_box.currentText()
            if self.current_sym:
                self.current_type = self.type_box.currentText()
                self.current_sym = self.symbol_box.currentText()
                self.subs_list.clearSelection()
                self.subs_list.setCurrentRow(-1)
                val_label.setText(f"{self.substituted_dict[self.type_box.currentText()][self.symbol_box.currentText()]}")

        def _refres_and_assign_type():
            self.current_type = self.type_box.currentText()
            self.current_sym = self.symbol_box.currentText()
            self.subs_list.clearSelection()
            self.subs_list.setCurrentRow(-1)
            self.compose_left_lt(alter_list)

        # wywołanie za pierwszym razem:
        _alter_val_label()
        if not self.current_type:
            self.current_type = self.type_box.currentText()

        self.symbol_box.textActivated.connect(_alter_val_label)
        self.symbol_box.textActivated.connect(self.manage_move_btn_status)
        self.type_box.textActivated.connect(_refres_and_assign_type)
        self.type_box.textActivated.connect(self.manage_move_btn_status)

    def extract_syms(self, sym_contener: list | dict) -> list | dict:
        """
        converts list to sym dict
        if sym_contener isinsance list - returns dict and vice versa
        """
        if isinstance(sym_contener, list):
            new_dict = {}
            for item in sym_contener:
                item_lst = item.split(":")
                sym = item_lst[0].strip()
                type = item_lst[1].strip()
                if type in new_dict:
                    new_dict[type][sym] = self.full_sym_dict[type][sym]
                else:
                    new_dict[type] = {f"{sym}": self.full_sym_dict[type][sym]}
            return new_dict
        
        elif isinstance(sym_contener, dict):
            new_list = []
            for type, sym_dict in sym_contener.items():
                for sym in sym_dict.keys():
                    new_list.append(f"{sym} : {type}")
            return new_list

    def filter_keep_syms_dict(self):
        self.keept_syms_dict = copy.deepcopy(self.full_sym_dict)
        for type, subs_dict in self.full_sym_dict.items():
            if type in self.substituted_dict:
                for sym in subs_dict.keys():
                    if sym in self.substituted_dict[type]:
                        del self.keept_syms_dict[type][sym]
    
    def refill_list(self, sym_list: list):
        self.subs_list.clear()
        self.subs_list.addItems(sym_list)
    
    def compose_right_lt(self):
        main_label = QLabel("Keep symbolic")
        DialogTools.widget_font_resize(main_label, 13, centering = True)
        self.right_lt.addWidget(main_label)

        self.right_lt.addWidget(DialogTools.create_separator())

        self.refill_list(self.extract_syms(self.keept_syms_dict))

        self.right_lt.addStretch()
        self.right_lt.addWidget(self.subs_list, stretch = 5)       

        self.subs_list.currentRowChanged.connect(self.manage_move_btn_status)

    def manage_move_btn_status(self):
        # zarządzanie przyciskiem odejmowania:
        item = self.subs_list.currentItem()
        if item:
            self.remove_btn.setEnabled(True)
            self.current_sym = self.current_type = None
        else:
            self.remove_btn.setEnabled(False)

        self.remove_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        # zarządzanie przyciskiem dodawania
        if self.current_sym and self.current_type:
            self.add_btn.setEnabled(True)
        else:
            self.add_btn.setEnabled(False)

        self.add_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def compose_midd_lt(self):
        self.midd_lt.addStretch(2)

        self.add_btn = QPushButton("▶")
        self.add_btn.setFixedSize(30,30)
        self.add_btn.setDefault(False)
        self.add_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        DialogTools.widget_font_resize(self.add_btn, 13)
        self.midd_lt.addWidget(self.add_btn)

        self.midd_lt.addStretch()

        self.remove_btn = QPushButton("◀")
        self.remove_btn.setFixedSize(30,30)
        self.remove_btn.setDefault(False)
        self.remove_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        DialogTools.widget_font_resize(self.remove_btn, 13)
        self.midd_lt.addWidget(self.remove_btn)

        self.midd_lt.addStretch(2)

        self.manage_move_btn_status()

        self.add_btn.clicked.connect(self.transfer_to_unsubs)
        self.remove_btn.clicked.connect(self.transfer_to_subs)

    def transfer_to_unsubs(self):

        # updateowanie słowników:
        if self.current_sym and self.current_type:
            del self.substituted_dict[self.current_type][self.current_sym]
            if not self.substituted_dict[self.current_type]:
                del self.substituted_dict[self.current_type]
            self.keept_syms_dict.setdefault(self.current_type, {})[self.current_sym] = self.full_sym_dict[self.current_type][self.current_sym]

        # refreshowanie:
        self.refill_list(sym_list = self.extract_syms(sym_contener = self.keept_syms_dict))
        self.manage_move_btn_status()
        self.compose_left_lt()
        self.current_type = self.type_box.currentText()
        self.current_sym = self.symbol_box.currentText()

    def transfer_to_subs(self):
        row = self.subs_list.currentRow()
        if row != -1:
            item_str = self.subs_list.takeItem(row).text().split(":")
            self.current_sym = item_str[0].strip()
            self.current_type = item_str[1].strip()
            del item_str
            self.substituted_dict.setdefault(self.current_type, {})[self.current_sym] = self.full_sym_dict[self.current_type][self.current_sym]
            del self.keept_syms_dict[self.current_type][self.current_sym]
            if not self.keept_syms_dict[self.current_type]:
                del self.keept_syms_dict[self.current_type]
            self.compose_left_lt(alter_list = False)
            self.manage_move_btn_status()

    def apply_changes(self):
        self.final_substituted_dict = copy.deepcopy(self.substituted_dict)

    def close_dialog(self):
        self.accept()

# ==========================================
# DIALOG KONFIGURACJI SOLVERA
# ==========================================
class SymSolverDialog(QDialog):
    def __init__(self, base_args: dict, icon_path: str):
        """
        Dialog initiating symbolic solver,
        Args:
        - base_args (dict), eg.
            {
                "mesh_json_pth": mesh_pth,
                "load_mesh_json_pth": load_pth,
                "mesh_topology": "Generalized_Coordinate_Framing",
                "saving_directory": result_pth,
                "system_materials_dict": system_materials,
                "local_dict": sympy_LOCAL,
            }
        """
        super().__init__()
        self.base_args = base_args
        self.setWindowTitle(f"Symbolic Solver - {os.path.basename(self.base_args["load_mesh_json_pth"])} - {os.path.basename(self.base_args["mesh_json_pth"])}")
        self.setMinimumSize(600, 730)
        self.setModal(False)
        self.icon_pth = icon_path
        if self.icon_pth:
            self.setWindowIcon(QIcon(self.icon_pth))
        
        # DODANE: stan wątku i dynamicznego przycisku resetu:
        self.watek = None
        self.przechwytywacz = None
        self._solver_terminated = False
        self.reset_btn = None

        # Pobranie symboli:
        def _get_JSON_dict(file_pth):
            with open(file_pth, "r", encoding = "utf-8") as file:
                json_dict = json.load(file)
            return json_dict

        # tworzenie głównego słownika:
        loads_syms = _get_JSON_dict(self.base_args["load_mesh_json_pth"])["load_symbol_substitutes"]
        mesh_syms = _get_JSON_dict(self.base_args["mesh_json_pth"])["symbol_substitutes"]
        self.Full_symbols_dict = loads_syms | mesh_syms
        if "length" in self.Full_symbols_dict:
            length_symbols = loads_syms.get("length", {}) | mesh_syms.get("length", {})
            self.Full_symbols_dict["length"] = length_symbols

        self.aggregation_subs = copy.deepcopy(self.Full_symbols_dict) # dopiero w dialogu symboli jest wszystko dostosowywane
        self.solution_subs = copy.deepcopy(self.Full_symbols_dict)

        # Główne layouty:
        self.main_lt = QVBoxLayout(self)
        self.config_lt = QVBoxLayout()
        log_label = QLabel("Solver logs:")
        log_label = DialogTools.widget_font_resize(log_label, 12, True)
        self.solver_log = QPlainTextEdit()
        self.solver_log.setFixedSize(575, 270)
        self.solver_log.setReadOnly(True)
        # kompozycja:
        self.main_lt.addLayout(self.config_lt)
        self.main_lt.addStretch()
        self.middle_lt = QHBoxLayout()
        self.main_lt.addLayout(self.middle_lt)
        self.solve_btn = QPushButton("Run Solver")
        self.solve_btn.setDefault(False)
        self.solve_btn.setStyleSheet("""
                                        QPushButton {
                                            font-weight: bold;
                                            font-size: 10pt;
                                            background-color: #e1e1e1;
                                            color: #111111;
                                            border: 1px solid #adadad;
                                            border-radius: 3px;
                                            padding: 5px 14px;
                                        }
                                        QPushButton:hover {
                                            background-color: #e5f1fb;
                                            border: 1px solid #0078d7;
                                        }
                                        QPushButton:pressed {
                                            background-color: #cce4f7;
                                            border: 1px solid #005499;
                                        }
                                        QPushButton:disabled {
                                            background-color: #cccccc;
                                            color: #7a7a7a;
                                            border: 1px solid #bfbfbf;
                                        }
                                    """)

        # DODANE: przycisk Terminate (ukryty do startu solvera):
        self.terminate_btn = QPushButton("Terminate")
        self.terminate_btn.setDefault(False)
        self.terminate_btn.setStyleSheet("""
                                            QPushButton {
                                                font-weight: bold;
                                                font-size: 10pt;
                                                background-color: #d9534f;
                                                color: #ffffff;
                                                border: 1px solid #b52b27;
                                                border-radius: 3px;
                                                padding: 5px 14px;
                                            }
                                            QPushButton:hover {
                                                background-color: #c9302c;
                                                border: 1px solid #9e2420;
                                            }
                                            QPushButton:pressed {
                                                background-color: #ac2925;
                                                border: 1px solid #761c19;
                                            }
                                            QPushButton:disabled {
                                                background-color: #e6b8b7;
                                                color: #f5f5f5;
                                                border: 1px solid #d4a1a0;
                                            }
                                        """)
        self.terminate_btn.hide()

        self.middle_lt.addWidget(log_label)
        self.middle_lt.addWidget(self.solve_btn)
        self.middle_lt.addWidget(self.terminate_btn) # DODANE
        self.main_lt.addWidget(self.solver_log)

        # DODANE: dolny layout z przyciskiem zamykania dialogu:
        self.bottom_lt = QHBoxLayout()
        self.close_btn = QPushButton("Close")
        self.close_btn.setDefault(False)
        self.close_btn.setStyleSheet("""
                                        QPushButton {
                                            font-weight: bold;
                                            font-size: 9pt;
                                            background-color: #e1e1e1;
                                            color: #111111;
                                            border: 1px solid #adadad;
                                            border-radius: 3px;
                                            padding: 4px 16px;
                                        }
                                        QPushButton:hover {
                                            background-color: #e5f1fb;
                                            border: 1px solid #0078d7;
                                        }
                                        QPushButton:pressed {
                                            background-color: #cce4f7;
                                            border: 1px solid #005499;
                                        }
                                        QPushButton:disabled {
                                            background-color: #cccccc;
                                            color: #7a7a7a;
                                            border: 1px solid #bfbfbf;
                                        }
                                    """)
        self.bottom_lt.addStretch()
        self.bottom_lt.addWidget(self.close_btn)
        self.main_lt.addLayout(self.bottom_lt)

        self.solve_btn.clicked.connect(self.start_solver)
        self.terminate_btn.clicked.connect(self.terminate_solver) # DODANE
        self.close_btn.clicked.connect(self.close) # DODANE

        # komponowanie layoutu konfiguracji solvera:
        self.compose_config()
        
    def compose_config(self):
        # kompozycja:
        solutionConfig_label = DialogTools.widget_font_resize(widget = QLabel("Solution configuration:"),
                                                            font_size = 13,
                                                            centering = False)
        solutionConfig_lt = QVBoxLayout()
        solverConfig_label = DialogTools.widget_font_resize(widget = QLabel("Solver configuration:"),
                                                            font_size = 13,
                                                            centering = False)
        solverConfig_lt = QHBoxLayout()
        outputConfig_label = DialogTools.widget_font_resize(widget = QLabel("Additional outputs: "),
                                                            font_size = 13,
                                                            centering = False)
        solverConfig2_lt = QHBoxLayout()
        outputConfig_lt = QHBoxLayout()

        self.config_lt.addWidget(solutionConfig_label)
        self.config_lt.addLayout(solutionConfig_lt)
        self.config_lt.addWidget(DialogTools.create_separator())
        self.config_lt.addWidget(solverConfig_label)
        self.config_lt.addLayout(solverConfig_lt)
        self.config_lt.addLayout(solverConfig2_lt)
        self.config_lt.addWidget(DialogTools.create_separator())
        self.config_lt.addStretch()
        self.config_lt.addLayout(outputConfig_lt)
        self.config_lt.addWidget(DialogTools.create_separator())

        # parent_lt
        # sub_layout
        # label_txt
        #widget

        self.name_line = DialogTools.makeLayout1(parent_lt = solutionConfig_lt,
                                                 widget = QLineEdit(),
                                                 sub_layout = QHBoxLayout(),
                                                 label_txt = "Solution name: ")
        
        self.aggregation_btn = DialogTools.makeLayout1(parent_lt = solutionConfig_lt,
                                            widget = QPushButton(),
                                            sub_layout = QHBoxLayout(),
                                            label_txt = "Symbols left for aggregation: ",
                                            widget_contents = "Configure aggregation")
        self.aggregation_btn.setDefault(False)
        
        self.solution_btn = DialogTools.makeLayout1(parent_lt = solutionConfig_lt,
                                            widget = QPushButton(),
                                            sub_layout = QHBoxLayout(),
                                            label_txt = "Symbols left for solution: ",
                                            widget_contents = "Configure solution")
        self.solution_btn.setDefault(False)

        self.aggregation_btn.clicked.connect(lambda: self.open_sym_config(type = "AG"))
        self.solution_btn.clicked.connect(lambda: self.open_sym_config(type = "SOL"))

        overwrite_label = QLabel("Overwrite params with symbols: ")
        DialogTools.widget_font_resize(overwrite_label, 11)
        solutionConfig_lt.addWidget(overwrite_label)
        el_check_lt, self.element_overwrite_check = DialogTools.makeLayout2(parent_lt = None,
                                                               widget = QCheckBox(),
                                                               label_txt = "Element length",
                                                               sub_layout = QHBoxLayout(),
                                                               return_layout = True,
                                                               return_widget = True)
        lenght_syms_list = [symbol for symbol in self.Full_symbols_dict.get("length", {}).keys()]
        lenght_syms_list.append("_SUBSTITUTE_")

        el_length_box_lt, self.element_length_box = DialogTools.makeLayout1(parent_lt = None,
                                                                            sub_layout = QHBoxLayout(),
                                                                            widget = QComboBox(),
                                                                            label_txt = "Express in existing metric: ",
                                                                            widget_contents = lenght_syms_list,
                                                                            set_widgetCurrentItem = "_SUBSTITUTE_",
                                                                            return_layout = True,
                                                                            return_widget = True)
        
        kirchof_lt, self.kirchhoff_overwrite_check = DialogTools.makeLayout2(parent_lt = None,
                                                                widget = QCheckBox(),
                                                                label_txt = "Kirchhoff modulus",
                                                                sub_layout = QHBoxLayout(),
                                                                return_layout = True,
                                                                return_widget = True)
        
        shear_lt, self.shear_overwrite_check = DialogTools.makeLayout2(parent_lt = None,
                                                                widget = QCheckBox(),
                                                                label_txt = "Shear parameter",
                                                                sub_layout = QHBoxLayout(),
                                                                return_layout = True,
                                                                return_widget = True)

        overwrite_layout = QHBoxLayout()
        solutionConfig_lt.addLayout(overwrite_layout)
        DialogTools.layout_assembley1(content_list = [el_length_box_lt, kirchof_lt], local_lt = QVBoxLayout(),
                                      parent_lt = overwrite_layout, return_lt = False, return_contents = False)
        DialogTools.layout_assembley1(content_list = [el_check_lt, shear_lt], local_lt = QVBoxLayout(),
                                parent_lt = overwrite_layout, return_lt = False, return_contents = False)


        def _manage_lengthBox_status():
            if self.element_overwrite_check.isChecked():
                self.element_length_box.setEnabled(False)
            else:
                self.element_length_box.setEnabled(True)

        self.element_overwrite_check.clicked.connect(_manage_lengthBox_status)

        checkbox_lt_args = {
                    "parent_lt": None,
                    "add_stretch": True,
                    "font_size": 10,
                    "label_styleSheet": "",
                    "widget_styleSheet": "",
                    "return_widget": True,
                    "return_layout": True,
                    "return_label": False,
        }

        # wypełnienie sekcji solvera:
        fallback_lst = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "10", "12"]
        solver_list = ["DM (DomainMatrix)","LU (Lower-Upper Decomposition)"]
        fallback_lt, self.DM_fallback_Box = DialogTools.makeLayout1(parent_lt = None,
                                                            widget = QComboBox(),
                                                            label_txt = "DM irrational fallback limit:",
                                                            sub_layout = QHBoxLayout(),
                                                            widget_contents = fallback_lst,
                                                            set_widgetCurrentItem = "2",
                                                            font_size = 10,
                                                            add_stretch = True,
                                                            return_widget = True,
                                                            return_layout = True)
        DialogTools.widget_font_resize(self.DM_fallback_Box, 8)
        
        sle_solve_lt, self.SLEsolver_Box = DialogTools.makeLayout1(parent_lt = None,
                                                            widget = QComboBox(),
                                                            label_txt = "SLE Solver Method:",
                                                            sub_layout = QHBoxLayout(),
                                                            widget_contents = solver_list,
                                                            set_widgetCurrentItem = "DM (DomainMatrix)",
                                                            font_size = 10,
                                                            add_stretch = True,
                                                            return_widget = True,
                                                            return_layout = True)
        DialogTools.widget_font_resize(self.SLEsolver_Box, 8)

        agr_only_lt, self.agg_only_check = DialogTools.makeLayout2(**checkbox_lt_args,
                                                            widget = QCheckBox(),
                                                            sub_layout = QHBoxLayout(),
                                                            label_txt = "Aggregate only")

        float_solve_lt, self.float_solve_check = DialogTools.makeLayout2(**checkbox_lt_args,
                                                            widget = QCheckBox(),
                                                            sub_layout = QHBoxLayout(),
                                                            label_txt = "Compute with float")
        
        verbose_lt, self.verbose_log_check = DialogTools.makeLayout2(**checkbox_lt_args,
                                                            widget = QCheckBox(),
                                                            sub_layout = QHBoxLayout(),
                                                            label_txt = "Verbose logging")
        

        DialogTools.layout_assembley1(content_list = [fallback_lt, sle_solve_lt],
                                      local_lt = QHBoxLayout(),
                                      parent_lt = solverConfig_lt,
                                      return_lt = False, return_contents = False)
        DialogTools.layout_assembley1(content_list = [agr_only_lt, float_solve_lt, verbose_lt],
                                      local_lt = QHBoxLayout(),
                                      parent_lt = solverConfig2_lt,
                                      return_lt = False, return_contents = False)


        # wypełnianie sekcji outputa:
        latex_lt, self.save_LaTeX_check = DialogTools.makeLayout2(**checkbox_lt_args,
                                                                    widget = QCheckBox(),
                                                                    sub_layout = QHBoxLayout(),
                                                                    label_txt = "LaTeX notation (.json)")
        txt_rap_lt, self.txt_Raport_check = DialogTools.makeLayout2( **checkbox_lt_args,
                                                                    widget = QCheckBox(),
                                                                    sub_layout = QHBoxLayout(),
                                                                    label_txt = "Plain text report (.txt)")  
        DialogTools.layout_assembley1(parent_lt = None,
                                        local_lt = outputConfig_lt,
                                        return_lt = False,
                                        return_contents = False,
                                        content_list = [outputConfig_label, latex_lt, txt_rap_lt])
        # dodaję strecze:
        outputConfig_lt.addStretch(3)

        self.config_widgets_list = [
            self.name_line,
            self.aggregation_btn,
            self.solution_btn,
            self.element_overwrite_check,
            self.element_length_box,
            self.kirchhoff_overwrite_check,
            self.shear_overwrite_check,
            self.DM_fallback_Box,
            self.SLEsolver_Box,
            self.save_LaTeX_check,
            self.agg_only_check,
            self.float_solve_check,
            self.txt_Raport_check,
            self.verbose_log_check,
        ]

    def open_sym_config(self, type: str):
        if type == "AG":
            sym_subs = copy.deepcopy(self.aggregation_subs)
        elif type == "SOL":
            sym_subs = copy.deepcopy(self.solution_subs)
        dialog = ManageSymbols(full_sym_dict = self.Full_symbols_dict, subs_sym_dict = sym_subs, mode = type, icon_pth = self.icon_pth)
        del sym_subs
        if dialog.exec() == QDialog.Accepted:
            if type == "AG":
                if dialog.final_substituted_dict is not None:
                    self.aggregation_subs = copy.deepcopy(dialog.final_substituted_dict)
            elif type == "SOL":
                if dialog.final_substituted_dict is not None:
                    self.solution_subs = copy.deepcopy(dialog.final_substituted_dict)
        
    # walidacja i przygotowanie konfiguracji:
    def validate_inputs(self) -> bool:
        # sprawdzenie nazwy:
        base_flag = True
        solution_name = self.name_line.text()
        forbidden_chars = r'\/:*?"<>|!#'
        if not solution_name or not solution_name.strip():
            mesBOX_txt = "Solution name was not provided."
            base_flag = False
        elif any(char in solution_name for char in forbidden_chars):
            found = [char for char in forbidden_chars if char in solution_name]
            mesBOX_txt = (
                f"Solution name ({solution_name}) contains forbidden characters:\n"
                f" - Found: {', '.join(found)}\n"
                f" - Forbidden chars: {forbidden_chars}"
            )
            base_flag = False
        if not base_flag:
            QMessageBox.warning(self, "Invalid Folder Name", mesBOX_txt)
            return False

        # Sprawdzenie ustawienia nadpisania długości elementu:
        if self.element_overwrite_check.isEnabled() and self.element_overwrite_check.isChecked():
            length_ov = True
        elif self.element_length_box.currentText() == "_SUBSTITUTE_":
            length_ov = False
        else:
            length_ov = self.element_length_box.currentText()

        self.base_args.update({
            "agregation_symbol_dict": self.aggregation_subs,
            "solution_symbol_dict": self.solution_subs,
            "overwrite_element_length": length_ov,
            "overwrite_kirchhoff": self.kirchhoff_overwrite_check.isChecked(),
            "overwrite_shear_param": self.shear_overwrite_check.isChecked(),
            "DM_fallback_limit": int(self.DM_fallback_Box.currentText()),
            "SLE_solveSetting": self.SLEsolver_Box.currentText().split("(")[0].strip(),
            "basename": solution_name,
            "saveLaTeX": self.save_LaTeX_check.isChecked(),
            "agregate_only": self.agg_only_check.isChecked(),
            "generate_txt_raport": self.txt_Raport_check.isChecked(),
            "float_solving": self.float_solve_check.isChecked(),
            "verbose_logs": self.verbose_log_check.isChecked()
        })

        return True
    
    # STartuje solver        
    def start_solver(self):
        if not self.validate_inputs():
            return
        self._solver_terminated = False # DODANE

        # Konfiguracja przechwytywania i uruchomienie wątku
        self.przechwytywacz = SignalStdout()
        self.przechwytywacz.nowy_tekst.connect(self.add_log_txt)

        self.watek = ThreadInitiate(flow = self.przechwytywacz, 
                                    class_to_capture = InitiateSolver,
                                    class_args = self.base_args,
                                    class_methods = class_methods)
        
        
        self.watek.start()
        self.watek.finished.connect(self.recompose_after_solution)

        # blokowanie widżetów:
        for widget in self.config_widgets_list:
            widget.setEnabled(False)
        self.close_btn.setEnabled(False) # DODANE

        # zamiana przycisku start na terminate:
        self.solve_btn.hide() # DODANE
        self.terminate_btn.show() # DODANE

    # DODANE: przerwanie pracy solvera:
    def terminate_solver(self):
        self._solver_terminated = True

        if self.watek is not None and self.watek.isRunning():
            # odłączenie sygnału finished żeby terminate nie wywołał recompose_after_solution:
            try:
                self.watek.finished.disconnect(self.recompose_after_solution)
            except (TypeError, RuntimeError):
                pass

            self.watek.terminate()
            self.watek.wait()

        # odłączenie przechwytywacza logów:
        if self.przechwytywacz is not None:
            try:
                self.przechwytywacz.nowy_tekst.disconnect(self.add_log_txt)
            except (TypeError, RuntimeError):
                pass

        # popup informujący o przerwaniu operacji:
        QMessageBox.warning(self, "Solver Terminated", "Solver operation has been terminated.")

        # odblokowanie widżetów i powrót do stanu sprzed startu:
        self.reset_solver_state()

    # DODANE: przywrócenie dialogu do stanu sprzed startu kalkulacji:
    def reset_solver_state(self):
        for widget in self.config_widgets_list:
            widget.setEnabled(True)

        # zachowanie logiki blokowania pola element_length_box:
        if self.element_overwrite_check.isChecked():
            self.element_length_box.setEnabled(False)

        self.close_btn.setEnabled(True)

        if self.reset_btn is not None:
            self.middle_lt.removeWidget(self.reset_btn)
            self.reset_btn.deleteLater()
            self.reset_btn = None

        self.terminate_btn.hide()
        self.solve_btn.show()
        self.solve_btn.setEnabled(True)

        self.solver_log.clear()
        self.watek = None
        self.przechwytywacz = None
        self._solver_terminated = False

    def add_log_txt(self, tekst):
        # insertPlainText nie dodaje zbędnych pustych linii (w przeciwieństwie do appendPlainText)
        self.solver_log.insertPlainText(tekst)
        # Automatyczne przewijanie na sam dół
        self.solver_log.ensureCursorVisible()
            
    # rekompozycja po ukończeniu pracy solvera:
    def recompose_after_solution(self):
        # zabezpieczenie gdyby sygnał finished wszedł mimo terminate:
        if self._solver_terminated:
            return

        if self.przechwytywacz is not None:
            try:
                self.przechwytywacz.nowy_tekst.disconnect(self.add_log_txt)
            except (TypeError, RuntimeError):
                pass

        self.close_btn.setEnabled(True)
        self.terminate_btn.hide()

        # dodanie przycisku przywracającego solver do stanu sprzed startu:
        if self.reset_btn is None:
            self.reset_btn = QPushButton("Reset Solver")
            self.reset_btn.setDefault(False)
            self.reset_btn.setStyleSheet("""
                                            QPushButton {
                                                font-weight: bold;
                                                font-size: 10pt;
                                                background-color: #e1e1e1;
                                                color: #111111;
                                                border: 1px solid #adadad;
                                                border-radius: 3px;
                                                padding: 5px 14px;
                                            }
                                            QPushButton:hover {
                                                background-color: #e5f1fb;
                                                border: 1px solid #0078d7;
                                            }
                                            QPushButton:pressed {
                                                background-color: #cce4f7;
                                                border: 1px solid #005499;
                                            }
                                            QPushButton:disabled {
                                                background-color: #cccccc;
                                                color: #7a7a7a;
                                                border: 1px solid #bfbfbf;
                                            }
                                        """)
            self.reset_btn.clicked.connect(self.reset_solver_state)
            self.middle_lt.addWidget(self.reset_btn)

        # popup informujący o zakończeniu pracy solvera:
        QMessageBox.information(self, "Solver Finished", "Solver has finished calculations.")

# ==========================================
# URUCHOMIENIE APLIKACJI
# ==========================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    dialog = SymSolverDialog()
    dialog.exec()
