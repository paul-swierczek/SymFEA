"""
GUI Dialogs for post processor / latex dialog
"""

import copy
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import sys

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure
from sympy.printing.latex import LatexPrinter

from PySide6.QtCore import QByteArray, QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtSvgWidgets import QGraphicsSvgItem
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGraphicsItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
    QLineEdit,
    QPlainTextEdit
)

from gui.dialog_helpers import AuxilaryCanvas, ToolsGUI, ThreadInitiate, SignalStdout
from solver.elements import (
    El_SpringSym,
    El_2N2DOF_BarSym,
    El_2N4DOF_TrussSym,
    El_Spring_2DSym,
    El_2N4DOF_EBSym,
    El_2N6DOF_EB_QSym,
    El_2N4DOF_T_FISym,
    El_2N4DOF_T_RISym,
    El_2N4DOF_T_EXSym,
    El_2N6DOF_EBSym,
    El_2N8DOF_EB_QSym,
    El_2N6DOF_T_FISym,
    El_2N6DOF_T_RISym,
    El_2N6DOF_T_EXSym,
)
from solver.post_processor_functions import SolutionReconstruct
#from dialog_helpers import (AuxilaryCanvas, ButtonsDialog, ToolsGUI)


ELEMENT_CONFIG = {
    "Spring": El_SpringSym,
    "2N2DOF_Bar": El_2N2DOF_BarSym,
    "2N4DOF_Truss": El_2N4DOF_TrussSym,
    "Spring_2D": El_Spring_2DSym,
    "2N4DOF_EB": El_2N4DOF_EBSym,
    "2N6DOF_EB_Q": El_2N6DOF_EB_QSym,
    "2N4DOF_T_FI": El_2N4DOF_T_FISym,
    "2N4DOF_T_RI": El_2N4DOF_T_RISym,
    "2N4DOF_T_EX": El_2N4DOF_T_EXSym,
    "2N6DOF_EB": El_2N6DOF_EBSym,
    "2N8DOF_EB_Q": El_2N8DOF_EB_QSym,
    "2N6DOF_T_FI": El_2N6DOF_T_FISym,
    "2N6DOF_T_RI": El_2N6DOF_T_RISym,
    "2N6DOF_T_EX": El_2N6DOF_T_EXSym,
}


# ==============================================
# Dialog przeglądu Latex

class _SciLatexPrinter(LatexPrinter):
    """Pomocniczy printer SymPy formatujący floaty w notacji naukowej."""

    def __init__(self, decimals: int, **settings):
        super().__init__(settings)
        self._decimals = decimals

    def _print_Float(self, expr):
        try:
            fval = float(expr)
            if math.isfinite(fval):
                if fval == 0.0:
                    return "0"
                s = f"{fval:.{self._decimals}e}"
                mant, exp_str = s.split("e")
                mant_clean = mant.rstrip("0").rstrip(".") if "." in mant else mant
                exp_int = int(exp_str)
                if exp_int == 0:
                    return mant_clean
                return rf"{mant_clean} \cdot 10^{{{exp_int}}}"
        except (OverflowError, ValueError):
            pass
        return super()._print_Float(expr)


class _LaTeXGraphicsView(QGraphicsView):
    """Wektorowy widok SVG z panoramowaniem, zoomem pod kursorem i zoomem prostokątem."""

    zoomChanged = Signal(int)

    MIN_SCALE = 0.005
    MAX_SCALE = 100.0

    def __init__(self, scene: QGraphicsScene, parent: QWidget | None = None):
        super().__init__(scene, parent)
        self.setBackgroundBrush(Qt.GlobalColor.white)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.TextAntialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)

        self._mid_panning = False
        self._mid_pan_start = QPoint()
        self._has_vector_content = False

    def set_has_vector_content(self, flag: bool):
        self._has_vector_content = flag

    def set_interaction_mode(self, mode: str):
        if mode == "zoom_rect":
            self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)

    def _emit_zoom(self):
        self.zoomChanged.emit(int(round(self.transform().m11() * 100.0)))

    def zoom_by(self, factor: float):
        if not self._has_vector_content:
            return
        current = self.transform().m11()
        target = max(self.MIN_SCALE, min(self.MAX_SCALE, current * factor))
        if current > 0:
            real_factor = target / current
            self.scale(real_factor, real_factor)
            self._emit_zoom()

    def reset_zoom_100(self):
        if not self._has_vector_content:
            return
        self.resetTransform()
        self.centerOn(self.sceneRect().center())
        self._emit_zoom()

    def fit_content(self):
        if not self._has_vector_content or self.sceneRect().isEmpty():
            return
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._emit_zoom()

    def fit_rect(self, scene_rect: QRectF):
        if not self._has_vector_content or scene_rect.isEmpty():
            return
        self.fitInView(scene_rect, Qt.AspectRatioMode.KeepAspectRatio)
        current = self.transform().m11()
        if current > self.MAX_SCALE:
            s = self.MAX_SCALE / current
            self.scale(s, s)
        self._emit_zoom()

    def _restore_mode_cursor(self):
        if self.dragMode() == QGraphicsView.DragMode.RubberBandDrag:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)

    def wheelEvent(self, event):
        delta_y = event.angleDelta().y()
        if self._has_vector_content and delta_y != 0:
            steps = delta_y / 120.0
            factor = 1.2 ** steps
            self.zoom_by(factor)
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton and self._has_vector_content:
            self._mid_panning = True
            self._mid_pan_start = event.position().toPoint()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._mid_panning:
            cur_pos = event.position().toPoint()
            delta = cur_pos - self._mid_pan_start
            self._mid_pan_start = cur_pos
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x()
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y()
            )
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton and self._mid_panning:
            self._mid_panning = False
            self._restore_mode_cursor()
            event.accept()
            return
        if (
            self._has_vector_content
            and self.dragMode() == QGraphicsView.DragMode.RubberBandDrag
            and event.button() == Qt.MouseButton.LeftButton
        ):
            rb_rect = self.rubberBandRect()
            super().mouseReleaseEvent(event)
            if rb_rect.width() > 6 and rb_rect.height() > 6:
                self.fit_rect(self.mapToScene(rb_rect).boundingRect())
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._has_vector_content:
            self.fit_content()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class LaTeXViewerDialog(QDialog):
    def __init__(
        self,
        latex_json_pth: str | None = None,
        smsh_json_pth: str | None = None,
        sympy_local: dict | None = None,
        icon_path: str | None = None,
        parent: QWidget | None = None,
    ):
        """
        Dialog wyświetlający wyrażenia LaTeX jako wektorowy SVG (QGraphicsView)
        z plików LaTeX JSON i Smsh JSON, przykładowe macierze z modułu `elements`
        oraz wykresy funkcji/rozkładów (w zmiennej xi in [0, 1] lub x in [0, l]).

        Args:
            latex_json_pth: Ścieżka do pliku LaTeX JSON.
            smsh_json_pth: Ścieżka do pliku Smsh JSON z wynikami.
            sympy_local: Słownik `locals` przekazywany do `sp.sympify`.
            icon_path: Ścieżka do ikony okna.
            sym_values: Słownik wartości symboli dla siatek symbolicznych w formacie
                `{"str(symbol)": sp.Rational}` (używany do rysowania wykresów).
            parent: Widget nadrzędny Qt.
        """
        super().__init__(parent)
        self.setWindowTitle("LaTeX Viewer (SVG)")
        self.setMinimumSize(1100, 780)
        self.setModal(False)

        self.icon_pth = icon_path
        if self.icon_pth:
            self.setWindowIcon(QIcon(self.icon_pth))

        self.tools = ToolsGUI()
        self.sympy_local = sympy_local if sympy_local is not None else {}

        # Wczytanie plików JSON (odporne na brak pliku / None / błędny JSON):
        self.latex_dict = self._load_json_safe(latex_json_pth)
        self.smsh_dict = self._load_json_safe(smsh_json_pth)

        sym_values = (self.smsh_dict.get("symbol_substitutes", {})
                           if isinstance(self.smsh_dict, dict)
                           else {})
        # konwersja na sp.rational:
        self.sym_values = {}
        if sym_values:
            try:
                for sym, str_val in sym_values.items():
                    self.sym_values[sym] = sp.Rational(str_val)
            except Exception as e:
                QMessageBox.warning(self, 
                                    "Symbol conversion error",
                    f"An exception occurred while extracting symbolic data:\n{e}"
                                    )
                sym_values = {}


        self.mesh_summary = (
            self.smsh_dict.get("solution_summary", {})
            if isinstance(self.smsh_dict, dict)
            else {}
        )
        self.mesh_type = self.mesh_summary.get("mesh_type", "")
        self.elements_post = (
            self.smsh_dict.get("elements_post", {})
            if isinstance(self.smsh_dict, dict)
            else {}
        )

        # Stan renderowanego SVG: (title, payload, allow_wrap, subtitle_tex)
        self._last_render_spec = None
        # Stan aktualnie wyświetlanego rozkładu/funkcji (do przełączania xi <-> x):
        self._current_post_spec: dict | None = None
        self._plot_splitter_initialized = False

        self._svg_renderer: QSvgRenderer | None = None
        self._svg_item: QGraphicsSvgItem | None = None
        self._current_svg_bytes: bytes | None = None
        self.text_font_size = 12.0

        # Budowa UI:
        self._compose_ui()
        self._populate_initial_data()

        # Sygnały:
        self.font_size_box.currentTextChanged.connect(self._on_font_size_changed)
        self.rounding_box.currentTextChanged.connect(self._on_rounding_changed)
        self.sci_notation_check.toggled.connect(self._on_render_option_changed)
        self.wrap_len_box.currentTextChanged.connect(self._on_render_option_changed)

        self.show_global_btn.clicked.connect(self.show_global_expr)
        self.element_id_box.currentTextChanged.connect(self._on_element_changed)
        self.show_el_matrix_btn.clicked.connect(self.show_element_matrix)
        self.post_mode_box.currentIndexChanged.connect(self._on_post_mode_changed)
        self.post_var_box.currentIndexChanged.connect(self._on_post_var_changed)
        self.show_post_btn.clicked.connect(self.show_post_expr)
        self.show_template_btn.clicked.connect(self.show_template_matrix)
        self.close_btn.clicked.connect(self.close)

        # Sygnały paska narzędzi SVG:
        self.pan_btn.clicked.connect(lambda: self.svg_view.set_interaction_mode("pan"))
        self.zoom_rect_btn.clicked.connect(
            lambda: self.svg_view.set_interaction_mode("zoom_rect")
        )
        self.zoom_in_btn.clicked.connect(lambda: self.svg_view.zoom_by(1.25))
        self.zoom_out_btn.clicked.connect(lambda: self.svg_view.zoom_by(0.8))
        self.fit_btn.clicked.connect(self.svg_view.fit_content)
        self.zoom_100_btn.clicked.connect(self.svg_view.reset_zoom_100)
        self.save_svg_btn.clicked.connect(self.save_svg)
        self.save_png_btn.clicked.connect(self.save_png)
        self.svg_view.zoomChanged.connect(
            lambda pct: self.zoom_label.setText(f"{pct}%")
        )

        # Komunikat startowy:
        if not self.latex_dict and not self.elements_post:
            self._draw_plain_message("No valid LaTeX JSON or Smsh JSON files loaded.")
        else:
            self._draw_plain_message(
                "Select an expression on the left panel and click Show."
            )

    # ========================================
    # Bezpieczne ładowanie JSON
    # ========================================
    def _load_json_safe(self, file_pth: str | None) -> dict:
        if (
            not file_pth
            or not isinstance(file_pth, str)
            or not os.path.isfile(file_pth)
        ):
            return {}
        try:
            with open(file_pth, "r", encoding="utf-8") as file:
                data = json.load(file)
            return data if isinstance(data, dict) else {}
        except Exception as e:
            QMessageBox.warning(
                self,
                "JSON Load Warning",
                f"Could not read file:\n{file_pth}\n\n{type(e).__name__}: {e}",
            )
            return {}

    # ========================================
    # Kompozycja layoutu
    # ========================================
    def _compose_ui(self):
        self.main_lt = QHBoxLayout(self)

        # Lewy panel (kontrolki + Close na samym dole):
        left_panel = QWidget(self)
        left_panel.setMinimumWidth(300)
        left_panel.setMaximumWidth(370)
        self.left_lt = QVBoxLayout(left_panel)
        self.left_lt.setContentsMargins(6, 6, 6, 6)

        # Prawy panel (splitter pionowy: góra = SVG, dół = wykres Matplotlib):
        self.right_lt = QVBoxLayout()
        self.right_lt.setContentsMargins(0, 0, 0, 0)

        self.right_splitter = QSplitter(Qt.Orientation.Vertical, self)

        # --- Górna część prawego panelu: pasek narzędzi SVG + QGraphicsView ---
        svg_container = QWidget(self)
        svg_lt = QVBoxLayout(svg_container)
        svg_lt.setContentsMargins(0, 0, 0, 0)

        self.toolbar_lt = QHBoxLayout()
        self.toolbar_lt.setContentsMargins(0, 0, 0, 2)
        self.toolbar_lt.setSpacing(4)

        self.pan_btn = QPushButton("Pan")
        self.pan_btn.setCheckable(True)
        self.pan_btn.setChecked(True)
        self.pan_btn.setDefault(False)

        self.zoom_rect_btn = QPushButton("Zoom rect")
        self.zoom_rect_btn.setCheckable(True)
        self.zoom_rect_btn.setDefault(False)

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_group.addButton(self.pan_btn)
        self._mode_group.addButton(self.zoom_rect_btn)

        self.zoom_in_btn = QPushButton("+")
        self.zoom_in_btn.setFixedWidth(32)
        self.zoom_in_btn.setToolTip("Zoom in (or mouse wheel)")
        self.zoom_in_btn.setDefault(False)

        self.zoom_out_btn = QPushButton("-")
        self.zoom_out_btn.setFixedWidth(32)
        self.zoom_out_btn.setToolTip("Zoom out (or mouse wheel)")
        self.zoom_out_btn.setDefault(False)

        self.fit_btn = QPushButton("Fit")
        self.fit_btn.setToolTip("Fit full expression in view (or double-click)")
        self.fit_btn.setDefault(False)

        self.zoom_100_btn = QPushButton("100%")
        self.zoom_100_btn.setToolTip("Reset zoom to 100%")
        self.zoom_100_btn.setDefault(False)

        self.save_svg_btn = QPushButton("Save SVG")
        self.save_svg_btn.setDefault(False)
        self.save_svg_btn.setEnabled(False)

        self.save_png_btn = QPushButton("Save PNG")
        self.save_png_btn.setDefault(False)
        self.save_png_btn.setEnabled(False)

        self.zoom_label = QLabel("100%")
        self.zoom_label.setMinimumWidth(46)
        self.zoom_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )

        self.toolbar_lt.addWidget(self.pan_btn)
        self.toolbar_lt.addWidget(self.zoom_rect_btn)
        self.toolbar_lt.addWidget(self.tools.create_separator(Line_direction="V"))
        self.toolbar_lt.addWidget(self.zoom_out_btn)
        self.toolbar_lt.addWidget(self.zoom_in_btn)
        self.toolbar_lt.addWidget(self.fit_btn)
        self.toolbar_lt.addWidget(self.zoom_100_btn)
        self.toolbar_lt.addWidget(self.tools.create_separator(Line_direction="V"))
        self.toolbar_lt.addWidget(self.save_svg_btn)
        self.toolbar_lt.addWidget(self.save_png_btn)
        self.toolbar_lt.addStretch()
        self.toolbar_lt.addWidget(self.zoom_label)

        self.scene = QGraphicsScene(self)
        self.svg_view = _LaTeXGraphicsView(self.scene, self)

        svg_lt.addLayout(self.toolbar_lt)
        svg_lt.addWidget(self.svg_view, stretch=1)

        # --- Dolna część prawego panelu: pasek Matplotlib + AuxilaryCanvas ---
        self.plot_container = QWidget(self)
        plot_lt = QVBoxLayout(self.plot_container)
        plot_lt.setContentsMargins(0, 4, 0, 0)
        plot_lt.setSpacing(2)

        self.plot_canvas = AuxilaryCanvas(
            parent=self.plot_container, width=6, height=4, dpi=100
        )
        self.plot_canvas.axes.set_aspect("auto")
        self.plot_toolbar = NavigationToolbar2QT(self.plot_canvas, self.plot_container)

        self.plot_info_label = self.tools.widget_font_resize(
            widget=QLabel(""), font_size=8, centering=False
        )
        self.plot_info_label.setWordWrap(True)
        self.plot_info_label.setStyleSheet("color: #444444; padding: 0 4px;")

        plot_lt.addWidget(self.plot_toolbar)
        plot_lt.addWidget(self.plot_canvas, stretch=1)
        plot_lt.addWidget(self.plot_info_label)

        self.right_splitter.addWidget(svg_container)
        self.right_splitter.addWidget(self.plot_container)
        self.right_splitter.setStretchFactor(0, 1)
        self.right_splitter.setStretchFactor(1, 1)
        self.plot_container.setVisible(False)

        self.right_lt.addWidget(self.right_splitter, stretch=1)

        self.main_lt.addWidget(left_panel, stretch=0)
        self.main_lt.addWidget(self.tools.create_separator(Line_direction="V"))
        self.main_lt.addLayout(self.right_lt, stretch=1)

        # --- Sekcja 1: Ustawienia wyświetlania ---
        display_label = self.tools.widget_font_resize(
            widget=QLabel("Display settings:"), font_size=12, centering=False
        )
        self.left_lt.addWidget(display_label)

        font_sizes = [
            "6", "8", "10", "11", "12", "14", "16", "18", "20", "24", "28", "32"
        ]
        self.font_size_box = self.tools.makeLayout1(
            parent_lt=self.left_lt,
            widget=QComboBox(),
            sub_layout=QHBoxLayout(),
            label_txt="Font size: ",
            widget_contents=font_sizes,
            set_widgetCurrentItem="12",
            add_stretch=False,
            font_size=9,
        )
        self.font_size_box.setEditable(True)
        self._expand_widget(self.font_size_box)

        rounding_items = [
            "Exact (Rational)",
            "0",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "8",
            "10",
            "12",
        ]
        self.rounding_box = self.tools.makeLayout1(
            parent_lt=self.left_lt,
            widget=QComboBox(),
            sub_layout=QHBoxLayout(),
            label_txt="Rational -> Float (dec): ",
            widget_contents=rounding_items,
            set_widgetCurrentItem="Exact (Rational)",
            add_stretch=False,
            font_size=9,
        )
        self._expand_widget(self.rounding_box)

        self.sci_notation_check = self.tools.makeLayout2(
            parent_lt=self.left_lt,
            widget=QCheckBox(),
            sub_layout=QHBoxLayout(),
            label_txt="Scientific notation: ",
            add_stretch=True,
            font_size=9,
        )
        self.sci_notation_check.setEnabled(False)

        wrap_items = ["No wrap", "60", "80", "100", "140", "180", "240"]
        self.wrap_len_box = self.tools.makeLayout1(
            parent_lt=self.left_lt,
            widget=QComboBox(),
            sub_layout=QHBoxLayout(),
            label_txt="Wrap line length: ",
            widget_contents=wrap_items,
            set_widgetCurrentItem="100",
            add_stretch=False,
            font_size=9,
        )
        self._expand_widget(self.wrap_len_box)

        self.left_lt.addWidget(self.tools.create_separator())

        # --- Sekcja 2: General mesh expressions (LaTeX JSON) ---
        global_label = self.tools.widget_font_resize(
            widget=QLabel("General mesh exprs (LaTeX JSON):"),
            font_size=12,
            centering=False,
        )
        self.left_lt.addWidget(global_label)

        self.global_status_label = self.tools.widget_font_resize(
            widget=QLabel(""), font_size=8, centering=False
        )
        self.left_lt.addWidget(self.global_status_label)

        self.global_expr_box = self.tools.makeLayout1(
            parent_lt=self.left_lt,
            widget=QComboBox(),
            sub_layout=QVBoxLayout(),
            label_txt="Expression key:",
            widget_contents="",
            add_stretch=False,
            font_size=9,
        )
        self._expand_widget(self.global_expr_box)

        self.show_global_btn = QPushButton("Show global expression")
        self.show_global_btn.setDefault(False)
        self.left_lt.addWidget(self.show_global_btn)

        self.left_lt.addWidget(self.tools.create_separator())

        # --- Sekcja 3: Wyniki dla wybranego elementu (Smsh JSON) ---
        element_label = self.tools.widget_font_resize(
            widget=QLabel("Element expressions (Smsh JSON):"),
            font_size=12,
            centering=False,
        )
        self.left_lt.addWidget(element_label)

        self.smsh_status_label = self.tools.widget_font_resize(
            widget=QLabel(""), font_size=8, centering=False
        )
        self.left_lt.addWidget(self.smsh_status_label)

        self.element_id_box = self.tools.makeLayout1(
            parent_lt=self.left_lt,
            widget=QComboBox(),
            sub_layout=QHBoxLayout(),
            label_txt="Element ID: ",
            widget_contents="",
            add_stretch=False,
            font_size=9,
        )
        self._expand_widget(self.element_id_box)

        self.el_info_label = self.tools.widget_font_resize(
            widget=QLabel(""), font_size=8, centering=False
        )
        self.el_info_label.setWordWrap(True)
        self.left_lt.addWidget(self.el_info_label)

        # Podsekcja 3a: macierze i wektory elementu
        self.el_matrix_box = self.tools.makeLayout1(
            parent_lt=self.left_lt,
            widget=QComboBox(),
            sub_layout=QVBoxLayout(),
            label_txt="Element matrices / vectors:",
            widget_contents="",
            add_stretch=False,
            font_size=9,
        )
        self._expand_widget(self.el_matrix_box)

        self.show_el_matrix_btn = QPushButton("Show matrix / vector")
        self.show_el_matrix_btn.setDefault(False)
        self.left_lt.addWidget(self.show_el_matrix_btn)

        # Podsekcja 3b: rozkłady i funkcje (basic_post_calcs vs advanced_post_calcs)
        self.post_mode_box = self.tools.makeLayout1(
            parent_lt=self.left_lt,
            widget=QComboBox(),
            sub_layout=QHBoxLayout(),
            label_txt="Post-calc type: ",
            widget_contents="",
            add_stretch=False,
            font_size=9,
        )
        self.post_mode_box.addItem("Basic (basic_post_calcs)", "basic_post_calcs")
        self.post_mode_box.addItem(
            "Advanced (advanced_post_calcs)", "advanced_post_calcs"
        )
        self._expand_widget(self.post_mode_box)

        self.post_var_box = self.tools.makeLayout1(
            parent_lt=self.left_lt,
            widget=QComboBox(),
            sub_layout=QHBoxLayout(),
            label_txt="Variable: ",
            widget_contents="",
            add_stretch=False,
            font_size=9,
        )
        self.post_var_box.addItem("Normalized: xi ∈ [0, 1]", "xi")
        self.post_var_box.addItem("Local: x ∈ [0, l]", "x")
        self._expand_widget(self.post_var_box)

        self.post_expr_box = self.tools.makeLayout1(
            parent_lt=self.left_lt,
            widget=QComboBox(),
            sub_layout=QVBoxLayout(),
            label_txt="Distributions / functions:",
            widget_contents="",
            add_stretch=False,
            font_size=9,
        )
        self._expand_widget(self.post_expr_box)

        self.show_post_btn = QPushButton("Show distribution / function")
        self.show_post_btn.setDefault(False)
        self.left_lt.addWidget(self.show_post_btn)

        # Podsekcja 3c: przykładowe macierze z modułu `elements`
        self.template_matrix_box = self.tools.makeLayout1(
            parent_lt=self.left_lt,
            widget=QComboBox(),
            sub_layout=QVBoxLayout(),
            label_txt="Element formulation matrices:",
            widget_contents="",
            add_stretch=False,
            font_size=9,
        )
        self._expand_widget(self.template_matrix_box)

        self.show_template_btn = QPushButton("Show model matrix")
        self.show_template_btn.setDefault(False)
        self.left_lt.addWidget(self.show_template_btn)

        # Dolny przycisk Close w lewym panelu:
        self.left_lt.addStretch()
        self.left_lt.addWidget(self.tools.create_separator())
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
                                    """)
        self.left_lt.addWidget(self.close_btn)

    @staticmethod
    def _expand_widget(widget: QWidget):
        widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    # ========================================
    # Wypełnienie comboboxów danymi z JSON
    # ========================================
    def _populate_initial_data(self):
        if self.latex_dict:
            keys = list(self.latex_dict.keys())
            self.tools.setWidgetContents(self.global_expr_box, keys)
            self.global_status_label.setText(f"Loaded {len(keys)} expressions.")
            self.global_expr_box.setEnabled(True)
            self.show_global_btn.setEnabled(True)
        else:
            self.global_expr_box.clear()
            self.global_expr_box.addItem("- not available -")
            self.global_status_label.setText("LaTeX JSON missing or empty.")
            self.global_expr_box.setEnabled(False)
            self.show_global_btn.setEnabled(False)

        if self.elements_post:
            el_ids = sorted(
                self.elements_post.keys(),
                key=lambda k: (0, int(k)) if str(k).isdigit() else (1, str(k)),
            )
            self.smsh_status_label.setText(
                f"Mesh type: {self.mesh_type or 'unknown'} | Elements: {len(el_ids)}"
            )
            self.element_id_box.setEnabled(True)
            self.element_id_box.blockSignals(True)
            self.tools.setWidgetContents(self.element_id_box, el_ids)
            self.element_id_box.blockSignals(False)
            self._on_element_changed(self.element_id_box.currentText())
        else:
            self.smsh_status_label.setText("Smsh JSON missing or empty.")
            self.el_info_label.setText("")
            for box in (
                self.element_id_box,
                self.el_matrix_box,
                self.post_mode_box,
                self.post_expr_box,
                self.template_matrix_box,
            ):
                box.blockSignals(True)
                box.clear()
                box.addItem("- not available -")
                box.setEnabled(False)
                box.blockSignals(False)
            self.post_var_box.setEnabled(False)
            for btn in (
                self.show_el_matrix_btn,
                self.show_post_btn,
                self.show_template_btn,
            ):
                btn.setEnabled(False)

    # ========================================
    # Obsługa zmiany elementu i podsekcji
    # ========================================
    def _on_element_changed(self, el_id: str):
        el_data = self.elements_post.get(el_id)
        if not isinstance(el_data, dict):
            self.el_info_label.setText("")
            self.el_matrix_box.setEnabled(False)
            self.show_el_matrix_btn.setEnabled(False)
            self.post_mode_box.setEnabled(False)
            self.post_var_box.setEnabled(False)
            self.post_expr_box.setEnabled(False)
            self.show_post_btn.setEnabled(False)
            self.template_matrix_box.setEnabled(False)
            self.show_template_btn.setEnabled(False)
            return

        el_type = el_data.get("type", "unknown")
        nodes = el_data.get("nodes", [])
        length = el_data.get("length", "?")
        if self.mesh_type == "Generalized_Coordinate_Framing":
            theta = el_data.get("theta", "?")
            self.el_info_label.setText(
                f"Type: {el_type} | Nodes: {nodes} | L = {length} | θ = {theta}"
            )
        else:
            self.el_info_label.setText(
                f"Type: {el_type} | Nodes: {nodes} | L = {length}"
            )

        matrix_keys = [
            key
            for key, val in el_data.items()
            if isinstance(val, list) and len(val) > 0 and isinstance(val[0], list)
        ]
        self.el_matrix_box.clear()
        if matrix_keys:
            self.el_matrix_box.addItems(matrix_keys)
            self.el_matrix_box.setEnabled(True)
            self.show_el_matrix_btn.setEnabled(True)
        else:
            self.el_matrix_box.addItem("- not available -")
            self.el_matrix_box.setEnabled(False)
            self.show_el_matrix_btn.setEnabled(False)

        has_basic = bool(el_data.get("basic_post_calcs"))
        has_adv = bool(el_data.get("advanced_post_calcs"))
        has_post = has_basic or has_adv
        self.post_mode_box.setEnabled(has_post)
        self.post_var_box.setEnabled(has_post)
        self.post_mode_box.blockSignals(True)
        if not has_basic and has_adv:
            self.post_mode_box.setCurrentIndex(1)
        elif has_basic:
            self.post_mode_box.setCurrentIndex(0)
        self.post_mode_box.blockSignals(False)
        self._on_post_mode_changed()

        self.template_matrix_box.clear()
        if el_type in ELEMENT_CONFIG and self.mesh_type in (
            "Generalized_Coordinate_Framing",
            "Parallel_Beam_Approach",
        ):
            self.template_matrix_box.addItem(
                "[Template] Stiffness matrix", "latex_stiffness_matrix"
            )
            self.template_matrix_box.addItem(
                "[Element] Shape matrix", "shape_matrix"
            )
            if self.mesh_type == "Generalized_Coordinate_Framing":
                self.template_matrix_box.addItem(
                    "[Template] Global stiffness matrix",
                    "latex_global_stiffness_matrix",
                )
                self.template_matrix_box.addItem(
                    "[Element] Transformation matrix",
                    "transformation_matrix",
                )
            self.template_matrix_box.setEnabled(True)
            self.show_template_btn.setEnabled(True)
        else:
            if el_type not in ELEMENT_CONFIG:
                self.template_matrix_box.addItem(f"- unsupported type: {el_type} -")
            else:
                self.template_matrix_box.addItem(
                    f"- unsupported mesh_type: {self.mesh_type} -"
                )
            self.template_matrix_box.setEnabled(False)
            self.show_template_btn.setEnabled(False)

    def _on_post_mode_changed(self):
        el_id = self.element_id_box.currentText()
        el_data = self.elements_post.get(el_id, {})
        mode_key = self.post_mode_box.currentData()
        post_dict = el_data.get(mode_key, {}) if mode_key else {}

        self.post_expr_box.clear()
        if isinstance(post_dict, dict) and post_dict:
            self.post_expr_box.addItems(list(post_dict.keys()))
            self.post_expr_box.setEnabled(True)
            self.show_post_btn.setEnabled(True)
        else:
            self.post_expr_box.addItem(f"- no data under {mode_key} -")
            self.post_expr_box.setEnabled(False)
            self.show_post_btn.setEnabled(False)

    def _on_post_var_changed(self):
        if self._current_post_spec is not None:
            self._render_current_post()

    # ========================================
    # Opcje wyświetlania (rozmiar, zaokrąglenie, zawijanie)
    # ========================================
    def _get_font_size(self) -> float | None:
        raw_txt = self.font_size_box.currentText().strip().replace(",", ".")
        try:
            val = float(raw_txt)
            if val > 0:
                return val
        except ValueError:
            pass
        return None

    def _get_rounding_decimals(self) -> int | None:
        txt = self.rounding_box.currentText()
        if txt == "Exact (Rational)":
            return None
        try:
            return int(txt)
        except ValueError:
            return None

    def _get_wrap_len(self) -> int | None:
        txt = self.wrap_len_box.currentText()
        if txt == "No wrap":
            return None
        try:
            return int(txt)
        except ValueError:
            return 100

    def _on_font_size_changed(self):
        font_size = self._get_font_size()
        if font_size is None:
            return
        self.text_font_size = font_size
        if self._svg_item is not None:
            self._apply_svg_font_scale()

    def _on_rounding_changed(self):
        use_float = self._get_rounding_decimals() is not None
        self.sci_notation_check.setEnabled(use_float)
        self._on_render_option_changed()

    def _on_render_option_changed(self):
        if self._last_render_spec is not None:
            title, payload, allow_wrap, subtitle_tex = self._last_render_spec
            self._render_payload(
                title, payload, allow_wrap=allow_wrap, subtitle_tex=subtitle_tex
            )

    # ========================================
    # Pomocnicze etykiety dla zmiennych xi i x
    # ========================================
    def _format_length_tex(self, raw_length) -> str:
        try:
            return sp.latex(sp.sympify(raw_length, locals=self.sympy_local))
        except Exception:
            return self._escape_latex_text(str(raw_length))

    def _build_xi_subtitle_tex(
        self, raw_length, prefix: str = "Scaled to element length"
    ) -> str:
        safe_prefix = self._escape_latex_text(prefix)
        if raw_length is not None:
            len_tex = self._format_length_tex(raw_length)
            return (
                rf"\text{{{safe_prefix} }} l = {len_tex}, "
                rf"\quad \xi = \frac{{x}}{{l}} \;\; (x \in [0, l], \; \xi \in [0, 1])"
            )
        return (
            rf"\text{{{safe_prefix} }} l, "
            rf"\quad \xi = \frac{{x}}{{l}} \;\; (x \in [0, l], \; \xi \in [0, 1])"
        )

    def _build_x_subtitle_tex(self, raw_length) -> str:
        if raw_length is not None:
            len_tex = self._format_length_tex(raw_length)
            return (
                rf"\text{{Local element coordinate }} x \in [0, l], "
                rf"\quad l = {len_tex}"
            )
        return r"\text{Local element coordinate } x \in [0, l]"

    def _set_plot_visible(self, visible: bool):
        self.plot_container.setVisible(visible)
        if visible and not self._plot_splitter_initialized:
            total_h = max(self.right_splitter.height(), 600)
            self.right_splitter.setSizes([int(total_h * 0.42), int(total_h * 0.58)])
            self._plot_splitter_initialized = True

    # ========================================
    # Generowanie obiektów do wyświetlenia
    # ========================================
    def show_global_expr(self):
        key = self.global_expr_box.currentText()
        if key not in self.latex_dict:
            return
        raw_latex = self.latex_dict[key]
        if not isinstance(raw_latex, str):
            QMessageBox.warning(
                self, "Invalid Entry", f"Key '{key}' is not a LaTeX string."
            )
            return
        self._current_post_spec = None
        self._set_plot_visible(False)
        self._last_render_spec = (key, raw_latex, False, None)
        self._render_payload(key, raw_latex, allow_wrap=False, subtitle_tex=None)

    def show_element_matrix(self):
        el_id = self.element_id_box.currentText()
        mat_key = self.el_matrix_box.currentText()
        el_data = self.elements_post.get(el_id, {})
        raw_mat = el_data.get(mat_key)
        if not raw_mat:
            return
        try:
            sym_mat = sp.Matrix(
                [
                    [sp.sympify(val, locals=self.sympy_local) for val in row]
                    for row in raw_mat
                ]
            )
        except Exception as e:
            QMessageBox.warning(
                self,
                "SymPy Parse Error",
                f"Failed to parse '{mat_key}' for element {el_id}:\n{type(e).__name__}: {e}",
            )
            return

        self._current_post_spec = None
        self._set_plot_visible(False)
        title = f"Element {el_id} - {mat_key}"
        self._last_render_spec = (title, sym_mat, False, None)
        self._render_payload(title, sym_mat, allow_wrap=False, subtitle_tex=None)

    def show_post_expr(self):
        el_id = self.element_id_box.currentText()
        mode_key = self.post_mode_box.currentData()
        expr_key = self.post_expr_box.currentText()
        el_data = self.elements_post.get(el_id, {})
        expr_str = el_data.get(mode_key, {}).get(expr_key)
        if expr_str is None:
            return
        try:
            sym_expr = sp.sympify(expr_str, locals=self.sympy_local)
        except Exception as e:
            QMessageBox.warning(
                self,
                "SymPy Parse Error",
                f"Failed to parse '{expr_key}' ({mode_key}) for element {el_id}:\n{type(e).__name__}: {e}",
            )
            return

        raw_length = el_data.get("length")
        length_expr = None
        if raw_length is not None:
            try:
                length_expr = sp.sympify(raw_length, locals=self.sympy_local)
            except Exception as e:
                QMessageBox.warning(
                    self,
                    "SymPy Parse Error",
                    f"Failed to parse element length '{raw_length}' for element {el_id}:\n{type(e).__name__}: {e}",
                )
                return

        self._current_post_spec = {
            "el_id": el_id,
            "mode_key": mode_key,
            "expr_key": expr_key,
            "expr_xi": sym_expr,
            "raw_length": raw_length,
            "length_expr": length_expr,
        }
        self._render_current_post()

    def _render_current_post(self):
        spec = self._current_post_spec
        if spec is None:
            return

        el_id = spec["el_id"]
        mode_key = spec["mode_key"]
        expr_key = spec["expr_key"]
        expr_xi = spec["expr_xi"]
        raw_length = spec["raw_length"]
        length_expr = spec["length_expr"]
        var_mode = self.post_var_box.currentData() or "xi"

        mode_label = "Basic" if mode_key == "basic_post_calcs" else "Advanced"
        title = f"Element {el_id} [{mode_label}] - {expr_key}"

        self._set_plot_visible(True)

        # Wyszukanie symbolu xi w wyrażeniu (niezależnie od założeń SymPy):
        xi_sym = next(
            (s for s in expr_xi.free_symbols if str(s) == "xi"),
            self.sympy_local.get("xi")
            if isinstance(self.sympy_local.get("xi"), sp.Symbol)
            else sp.Symbol("xi"),
        )
        x_sym = (
            self.sympy_local.get("x")
            if isinstance(self.sympy_local.get("x"), sp.Symbol)
            else sp.Symbol("x")
        )

        if var_mode == "x":
            if length_expr is None or length_expr == 0:
                self._last_render_spec = (
                    title,
                    expr_xi,
                    True,
                    self._build_xi_subtitle_tex(raw_length),
                )
                self._render_payload(
                    title,
                    expr_xi,
                    allow_wrap=True,
                    subtitle_tex=self._build_xi_subtitle_tex(raw_length),
                )
                self._draw_plot_message(
                    f"Cannot convert to local variable x: invalid or missing element length ({raw_length})."
                )
                return

            expr_display = expr_xi.subs(xi_sym, x_sym / length_expr)
            subtitle_tex = self._build_x_subtitle_tex(raw_length)
        else:
            expr_display = expr_xi
            subtitle_tex = self._build_xi_subtitle_tex(
                raw_length, prefix="Scaled to element length"
            )

        self._last_render_spec = (title, expr_display, True, subtitle_tex)
        self._render_payload(
            title, expr_display, allow_wrap=True, subtitle_tex=subtitle_tex
        )
        self._plot_post_expr(
            title=title,
            expr_key=expr_key,
            expr_xi=expr_xi,
            xi_sym=xi_sym,
            length_expr=length_expr,
            var_mode=var_mode,
        )

    def _substitute_sym_values(self, expr: sp.Basic, exclude_names: set[str]):
        """
        Podstawia wartości z `self.sym_values` dla wolnych symboli poza `exclude_names`.
        Zwraca krotkę: (expr_po_podstawieniu, słownik_użytych_podstawień, lista_brakujących_nazw).
        """
        subs_map = {}
        used_info = {}
        missing = []
        for sym in sorted(expr.free_symbols, key=lambda s: str(s)):
            name = str(sym)
            if name in exclude_names:
                continue
            if name in self.sym_values:
                val = self.sym_values[name]
                subs_map[sym] = val
                used_info[name] = val
            else:
                missing.append(name)
        result = expr.subs(subs_map) if subs_map else expr
        return result, used_info, missing

    def _plot_post_expr(
        self,
        title: str,
        expr_key: str,
        expr_xi: sp.Basic,
        xi_sym: sp.Symbol,
        length_expr: sp.Basic | None,
        var_mode: str,
    ):
        # 1. Podstawienie wartości symboli do wyrażenia f(xi):
        expr_sub, used_expr, missing_expr = self._substitute_sym_values(
            expr_xi, exclude_names={"xi"}
        )

        used_all = dict(used_expr)
        missing_all = list(missing_expr)

        # 2. Wyznaczenie dziedziny (dla x potrzebujemy numerycznej długości elementu l):
        l_num = None
        if var_mode == "x":
            if length_expr is None:
                self._draw_plot_message("Cannot plot: element length 'l' is missing.")
                return
            len_sub, used_len, missing_len = self._substitute_sym_values(
                length_expr, exclude_names=set()
            )
            used_all.update(used_len)
            for m in missing_len:
                if m not in missing_all:
                    missing_all.append(m)
            if not missing_len:
                try:
                    l_eval = complex(sp.N(len_sub, 15))
                    if abs(l_eval.imag) > 1e-12:
                        self._draw_plot_message(
                            f"Cannot plot: element length is complex ({l_eval})."
                        )
                        return
                    l_num = float(l_eval.real)
                    if not math.isfinite(l_num) or l_num <= 0.0:
                        self._draw_plot_message(
                            f"Cannot plot: element length must be positive (got {l_num})."
                        )
                        return
                except Exception as e:
                    self._draw_plot_message(
                        f"Cannot evaluate element length numerically:\n{type(e).__name__}: {e}"
                    )
                    return

        if missing_all:
            missing_str = ", ".join(missing_all)
            self._draw_plot_message(
                "Cannot plot expression: missing numeric values in `sym_values` for:\n"
                f"{missing_str}"
            )
            return

        # 3. Konwersja współczynników (np. bardzo dużych Rational) do floatów przed lambdify:
        try:
            expr_num = sp.N(expr_sub, 15)
            xi_vals = np.linspace(0.0, 1.0, 500)
            func = sp.lambdify(xi_sym, expr_num, modules=["numpy"])
            y_raw = func(xi_vals)

            if np.ndim(y_raw) == 0:
                y_arr = np.full_like(xi_vals, complex(y_raw), dtype=np.complex128)
            else:
                y_arr = np.asarray(y_raw, dtype=np.complex128)

            if np.any(np.abs(y_arr.imag) > 1e-10):
                self._draw_plot_message(
                    "Cannot plot expression: evaluation produced complex values."
                )
                return

            y_vals = y_arr.real.astype(float)
            if not np.all(np.isfinite(y_vals)):
                self._draw_plot_message(
                    "Cannot plot expression: evaluation produced NaN or Inf values."
                )
                return
        except Exception as e:
            self._draw_plot_message(
                f"Plot evaluation error:\n{type(e).__name__}: {e}"
            )
            return

        # 4. Rysowanie na AuxilaryCanvas (bez usetex, aby podkreślenia w nazwach nie powodowały błędów):
        if var_mode == "x" and l_num is not None:
            t_vals = xi_vals * l_num
            x_label = f"x  [0, {l_num:g}]"
            t_min, t_max = 0.0, l_num
        else:
            t_vals = xi_vals
            x_label = "ξ  [0, 1]"
            t_min, t_max = 0.0, 1.0

        with plt.rc_context({"text.usetex": False}):
            ax = self.plot_canvas.axes
            ax.clear()
            ax.set_aspect("auto")
            ax.plot(t_vals, y_vals, color="#1f77b4", linewidth=2.0)
            ax.axhline(0.0, color="#666666", linewidth=0.8, linestyle="--")
            ax.fill_between(t_vals, y_vals, 0.0, color="#1f77b4", alpha=0.12)
            ax.grid(True, which="both", linestyle=":", linewidth=0.6, alpha=0.75)
            ax.set_xlim(t_min, t_max)
            ax.margins(y=0.15)
            ax.set_xlabel(x_label, fontsize=9)
            ax.set_ylabel(expr_key, fontsize=9)
            ax.set_title(title, fontsize=10)
            ax.tick_params(labelsize=8)
            self._refresh_plot_canvas()

        if used_all:
            subs_txt = ", ".join(f"{k} = {v}" for k, v in used_all.items())
            self.plot_info_label.setText(f"Substituted for plot: {subs_txt}")
        else:
            self.plot_info_label.setText("")

    def _draw_plot_message(self, message: str):
        with plt.rc_context({"text.usetex": False}):
            ax = self.plot_canvas.axes
            ax.clear()
            ax.set_aspect("auto")
            ax.set_axis_off()
            ax.text(
                0.5,
                0.5,
                message,
                ha="center",
                va="center",
                fontsize=9.5,
                color="#333333",
                transform=ax.transAxes,
                wrap=True,
            )
            self._refresh_plot_canvas()
        self.plot_info_label.setText("")

    def show_template_matrix(self):
        el_id = self.element_id_box.currentText()
        method_name = self.template_matrix_box.currentData()
        el_data = self.elements_post.get(el_id, {})
        if not el_data or not method_name:
            return

        el_type = el_data.get("type")
        el_class = ELEMENT_CONFIG.get(el_type)
        if el_class is None:
            QMessageBox.warning(
                self,
                "Unsupported Element",
                f"Element type '{el_type}' not in ELEMENT_CONFIG.",
            )
            return

        el_params = el_data.get("element_mesh_params")
        el_length = el_data.get("length")
        if el_params is None or el_length is None:
            QMessageBox.warning(
                self,
                "Missing Element Data",
                f"Element {el_id} is missing 'element_mesh_params' or 'length'.",
            )
            return

        try:
            if self.mesh_type == "Generalized_Coordinate_Framing":
                if "theta" not in el_data:
                    QMessageBox.warning(
                        self,
                        "Missing Theta",
                        f"Element {el_id} is missing 'theta' for Generalized_Coordinate_Framing.",
                    )
                    return
                theta_expr = sp.sympify(el_data["theta"], locals=self.sympy_local)
                el_obj = el_class(
                    el_dict=el_params,
                    sym_dict={},
                    el_length=el_length,
                    theta=theta_expr,
                    local_dict=self.sympy_local,
                )
            elif self.mesh_type == "Parallel_Beam_Approach":
                el_obj = el_class(
                    el_dict=el_params,
                    sym_dict={},
                    el_length=el_length,
                    local_dict=self.sympy_local,
                )
            else:
                QMessageBox.warning(
                    self,
                    "Unsupported Mesh Type",
                    f"Mesh type '{self.mesh_type}' is not supported.",
                )
                return

            if not hasattr(el_obj, method_name):
                QMessageBox.warning(
                    self,
                    "Method Missing",
                    f"Class {el_class.__name__} has no method '{method_name}()'.",
                )
                return

            if method_name == "shape_matrix":
                xi_sym = self.sympy_local.get("xi")
                if not isinstance(xi_sym, sp.Symbol):
                    xi_sym = sp.Symbol("xi")
                result = el_obj.shape_matrix(xi_sym)
            else:
                result = getattr(el_obj, method_name)()
        except Exception as e:
            QMessageBox.warning(
                self,
                "Template Matrix Error",
                f"Error calling {el_class.__name__}.{method_name}() for element {el_id}:\n"
                f"{type(e).__name__}: {e}",
            )
            return

        self._current_post_spec = None
        self._set_plot_visible(False)

        if method_name == "shape_matrix":
            title = f"Element {el_id} ({el_type}) - shape_matrix(xi)"
            subtitle_tex = self._build_xi_subtitle_tex(
                el_length, prefix="Shape matrix scaled to element length"
            )
        else:
            title = f"Element {el_id} ({el_type}) - {method_name}()"
            subtitle_tex = None

        if isinstance(result, str):
            payload = result.strip()
            if payload.startswith("$") and payload.endswith("$"):
                payload = payload.strip("$").strip()
            self._last_render_spec = (title, payload, False, subtitle_tex)
            self._render_payload(
                title, payload, allow_wrap=False, subtitle_tex=subtitle_tex
            )
        else:
            allow_wrap = not isinstance(result, sp.MatrixBase)
            self._last_render_spec = (title, result, allow_wrap, subtitle_tex)
            self._render_payload(
                title, result, allow_wrap=allow_wrap, subtitle_tex=subtitle_tex
            )

    def _refresh_plot_canvas(self):
        """Bezpiecznie dopasowuje marginesy i zleca przerysowanie wykresu."""
        fig = self.plot_canvas.fig
        w_px = fig.get_figwidth() * fig.dpi
        h_px = fig.get_figheight() * fig.dpi
        if w_px > 10 and h_px > 10 and self.plot_canvas.width() > 10 and self.plot_canvas.height() > 10:
            try:
                fig.tight_layout()
            except (np.linalg.LinAlgError, ValueError):
                pass
        self.plot_canvas.draw_idle()


    # ========================================
    # Konwersja sp.Rational -> float i łamanie linii
    # ========================================
    @staticmethod
    def _escape_latex_text(text: str) -> str:
        mapping = {
            "\\": r"\textbackslash{}",
            "_": r"\_",
            "%": r"\%",
            "&": r"\&",
            "#": r"\#",
            "$": r"\$",
            "{": r"\{",
            "}": r"\}",
        }
        return re.sub(r"[\\_%&#${}]", lambda m: mapping[m.group(0)], str(text))

    @staticmethod
    def _wrap_latex_plus_minus(latex_cleaned: str, max_len: int = 100) -> str:
        out = []
        brace_depth = 0
        lr_depth = 0
        env_depth = 0
        chars_since_break = 0
        i = 0
        n = len(latex_cleaned)

        while i < n:
            if latex_cleaned.startswith(r"\left", i):
                lr_depth += 1
            elif latex_cleaned.startswith(r"\right", i):
                lr_depth = max(0, lr_depth - 1)
            elif latex_cleaned.startswith(r"\begin", i):
                env_depth += 1
            elif latex_cleaned.startswith(r"\end", i):
                env_depth = max(0, env_depth - 1)

            ch = latex_cleaned[i]
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth = max(0, brace_depth - 1)

            if (
                chars_since_break >= max_len
                and ch in ("+", "-")
                and brace_depth == 0
                and lr_depth == 0
                and env_depth == 0
            ):
                out.append(r" \\ ")
                chars_since_break = 0

            out.append(ch)
            chars_since_break += 1
            i += 1

        return "".join(out)

    @staticmethod
    def _number_to_sympy_float(
        num: sp.Rational | sp.Float, decimals: int, use_sci: bool = False
    ) -> sp.Number:
        prec = max(decimals + 20, 30)
        val_sym = num.evalf(prec)
        if use_sci:
            # W notacji naukowej nie zaokrąglamy do stałej liczby miejsc po przecinku,
            # bo wyzerowałoby to małe współczynniki (np. 1e-31); formatuje je _SciLatexPrinter.
            try:
                fval = float(val_sym)
                if math.isfinite(fval):
                    return sp.Integer(0) if fval == 0.0 else sp.Float(fval)
            except (OverflowError, ValueError):
                pass
            return sp.Float(val_sym, max(decimals + 2, 15))

        try:
            fval = float(val_sym)
            if math.isfinite(fval):
                if decimals == 0:
                    return sp.Integer(int(round(fval)))
                rounded = round(fval, decimals)
                if rounded == 0.0:
                    return sp.Integer(0)
                if rounded.is_integer():
                    return sp.Integer(int(rounded))
                s = f"{rounded:.{decimals}f}".rstrip("0").rstrip(".")
                return sp.Float(s)
        except (OverflowError, ValueError):
            pass
        return sp.Float(val_sym, max(decimals, 2))

    @staticmethod
    def _format_rational_str(num: int, den: int, decimals: int, use_sci: bool) -> str:
        rat = sp.Rational(num, den)
        if rat.q == 1:
            return str(int(rat.p))
        val_sym = rat.evalf(max(decimals + 10, 20))
        try:
            fval = float(val_sym)
            if math.isfinite(fval):
                if fval == 0.0:
                    return "0"
                if use_sci:
                    s = f"{fval:.{decimals}e}"
                    mant, exp_str = s.split("e")
                    mant_clean = mant.rstrip("0").rstrip(".") if "." in mant else mant
                    exp_int = int(exp_str)
                    if exp_int == 0:
                        return mant_clean
                    return rf"{mant_clean} \cdot 10^{{{exp_int}}}"
                if decimals == 0:
                    return str(int(round(fval)))
                s = f"{fval:.{decimals}f}".rstrip("0").rstrip(".")
                return "0" if s in ("", "-0") else s
        except (OverflowError, ValueError):
            pass
        return str(sp.Float(val_sym, max(decimals, 2)))

    @staticmethod
    def _absorb_rationals_into_abs(expr: sp.Basic, prec: int) -> sp.Basic:
        """
        Wciąga ułamek wymierny stojący przed Abs(...) do jego wnętrza jako Float
        o wysokiej precyzji (zachowując znak na zewnątrz). Zapobiega to wyzerowaniu
        bardzo małych współczynników (np. 1e-31 * |1e38 * xi - 1e38|) przy zaokrąglaniu
        oraz ponownemu wyciąganiu wspólnego czynnika wymiernego przez SymPy.
        """
        def _transform(node):
            if not isinstance(node, sp.Basic) or not node.args:
                return node
            new_args = tuple(_transform(a) for a in node.args)
            if new_args != node.args:
                node = node.func(*new_args)

            if isinstance(node, sp.Mul):
                coeff, rest = node.as_coeff_Mul(rational=True)
                if isinstance(coeff, sp.Rational) and coeff.q != 1 and coeff != 0:
                    factors = list(sp.Mul.make_args(rest))
                    for idx, fac in enumerate(factors):
                        if isinstance(fac, sp.Abs):
                            sign = sp.Integer(-1) if coeff < 0 else sp.Integer(1)
                            abs_c_f = abs(coeff).evalf(prec)
                            inner_scaled = sp.expand_mul(abs_c_f * fac.args[0])
                            factors[idx] = sp.Abs(inner_scaled)
                            return sign * sp.Mul(*factors)
            return node

        return _transform(expr)

    def _replace_rationals_in_sympy(
        self, obj, decimals: int, use_sci: bool = False
    ):
        prec = max(decimals + 20, 30)

        def _replace_expr(expr):
            if not isinstance(expr, sp.Basic):
                return expr
            expr = self._absorb_rationals_into_abs(expr, prec)
            numbers = [
                n
                for n in expr.atoms(sp.Rational, sp.Float)
                if not (isinstance(n, sp.Rational) and n.q == 1)
            ]
            if not numbers:
                return expr
            rep_map = {
                n: self._number_to_sympy_float(n, decimals, use_sci=use_sci)
                for n in numbers
            }
            return expr.xreplace(rep_map)

        if isinstance(obj, sp.MatrixBase):
            return obj.applyfunc(_replace_expr)
        return _replace_expr(obj)

    def _replace_rationals_in_latex_str(
        self, latex_str: str, decimals: int, use_sci: bool
    ) -> str:
        def _read_braced(s: str, start_idx: int):
            if start_idx >= len(s) or s[start_idx] != "{":
                return None, start_idx
            depth = 0
            i = start_idx
            n = len(s)
            while i < n:
                ch = s[i]
                if ch == "\\" and i + 1 < n and s[i + 1] in ("{", "}"):
                    i += 2
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return s[start_idx + 1 : i], i + 1
                i += 1
            return None, start_idx

        def _has_top_level_add_sub(expr_str: str) -> bool:
            brace_depth = 0
            paren_depth = 0
            lr_depth = 0
            i = 0
            n = len(expr_str)
            while i < n:
                if expr_str.startswith(r"\left", i):
                    lr_depth += 1
                    i += 5
                    continue
                if expr_str.startswith(r"\right", i):
                    lr_depth = max(0, lr_depth - 1)
                    i += 6
                    continue
                ch = expr_str[i]
                if ch == "{":
                    brace_depth += 1
                elif ch == "}":
                    brace_depth = max(0, brace_depth - 1)
                elif ch == "(":
                    paren_depth += 1
                elif ch == ")":
                    paren_depth = max(0, paren_depth - 1)
                elif (
                    ch in ("+", "-")
                    and brace_depth == 0
                    and paren_depth == 0
                    and lr_depth == 0
                ):
                    return True
                i += 1
            return False

        def _process(s: str) -> str:
            out = []
            i = 0
            n = len(s)
            while i < n:
                if s.startswith(r"\frac", i) and not (i + 5 < n and s[i + 5].isalpha()):
                    j = i + 5
                    while j < n and s[j].isspace():
                        j += 1
                    num_raw, j_after_num = _read_braced(s, j)
                    if num_raw is not None:
                        k = j_after_num
                        while k < n and s[k].isspace():
                            k += 1
                        den_raw, j_after_den = _read_braced(s, k)
                        if den_raw is not None:
                            new_num = _process(num_raw)
                            new_den = _process(den_raw)
                            den_match = re.fullmatch(r"\s*(-?\d+)\s*", new_den)
                            num_match = re.match(
                                r"^\s*(-?\d+)(?![.\^_\d])(.*)$",
                                new_num,
                                flags=re.DOTALL,
                            )
                            if den_match and num_match and int(den_match.group(1)) != 0:
                                rest = num_match.group(2).strip()
                                if not rest or not _has_top_level_add_sub(rest):
                                    val_str = self._format_rational_str(
                                        int(num_match.group(1)),
                                        int(den_match.group(1)),
                                        decimals,
                                        use_sci,
                                    )
                                    if not rest:
                                        out.append(val_str)
                                    elif val_str == "0":
                                        out.append("0")
                                    elif val_str == "1":
                                        out.append(rest)
                                    elif val_str == "-1":
                                        out.append(f"- {rest}")
                                    else:
                                        out.append(f"{val_str} {rest}")
                                    i = j_after_den
                                    continue
                            out.append(rf"\frac{{{new_num}}}{{{new_den}}}")
                            i = j_after_den
                            continue
                out.append(s[i])
                i += 1
            return "".join(out)

        return _process(latex_str)

    # ========================================
    # Kompilacja LaTeX -> wektorowy SVG
    # ========================================
    @staticmethod
    def _extract_tex_error(log_path: str, stdout_text: str) -> str:
        text = ""
        if os.path.isfile(log_path):
            try:
                with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
            except OSError:
                text = ""
        if not text:
            text = stdout_text
        for line in text.splitlines():
            if line.startswith("!"):
                return line.strip()
        tail = text.strip().splitlines()[-3:]
        return " | ".join(tail) if tail else "Unknown LaTeX error."

    @staticmethod
    def _build_tex_document(
        title_tex: str, body_tex: str, subtitle_tex: str | None = None
    ) -> str:
        if subtitle_tex:
            header_lines = f"{title_tex} \\\\\n{subtitle_tex} \\\\[6pt]\n"
        else:
            header_lines = f"{title_tex} \\\\[6pt]\n"
        return (
            "\\documentclass[10pt]{article}\n"
            "\\usepackage[utf8]{inputenc}\n"
            "\\usepackage[T1]{fontenc}\n"
            "\\usepackage{amsmath}\n"
            "\\usepackage{amssymb}\n"
            "\\setcounter{MaxMatrixCols}{100}\n"
            "\\pagestyle{empty}\n"
            "\\begin{document}\n"
            "\\setbox0=\\hbox{\\tiny $\\begin{gathered}\n"
            f"{header_lines}"
            f"{body_tex}\n"
            "\\end{gathered}$}\n"
            "\\hoffset=-1in\n"
            "\\voffset=-1in\n"
            "\\topmargin=12pt\n"
            "\\oddsidemargin=12pt\n"
            "\\evensidemargin=12pt\n"
            "\\headheight=0pt\n"
            "\\headsep=0pt\n"
            "\\topskip=0pt\n"
            "\\parindent=0pt\n"
            "\\ifx\\pdfpagewidth\\undefined\n"
            "  \\paperwidth=\\dimexpr\\wd0+24pt\\relax\n"
            "  \\paperheight=\\dimexpr\\ht0+\\dp0+24pt\\relax\n"
            "\\else\n"
            "  \\pdfpagewidth=\\dimexpr\\wd0+24pt\\relax\n"
            "  \\pdfpageheight=\\dimexpr\\ht0+\\dp0+24pt\\relax\n"
            "\\fi\n"
            "\\noindent\\box0\n"
            "\\end{document}\n"
        )

    def _compile_latex_to_svg(
        self, title_tex: str, body_tex: str, subtitle_tex: str | None = None
    ) -> bytes:
        latex_exe = shutil.which("latex")
        pdflatex_exe = shutil.which("pdflatex")
        dvisvgm_exe = shutil.which("dvisvgm")
        pdftocairo_exe = shutil.which("pdftocairo")
        pdf2svg_exe = shutil.which("pdf2svg")

        can_dvi = bool(latex_exe and dvisvgm_exe)
        can_pdf = bool(pdflatex_exe and (dvisvgm_exe or pdftocairo_exe or pdf2svg_exe))
        if not can_dvi and not can_pdf:
            raise RuntimeError(
                "Missing LaTeX->SVG tools in PATH. "
                "Install/expose `latex` + `dvisvgm` (or `pdflatex` + `pdftocairo`/`pdf2svg`)."
            )

        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        tex_source = self._build_tex_document(
            title_tex, body_tex, subtitle_tex=subtitle_tex
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tex_path = os.path.join(tmp_dir, "formula.tex")
            log_path = os.path.join(tmp_dir, "formula.log")
            dvi_path = os.path.join(tmp_dir, "formula.dvi")
            pdf_path = os.path.join(tmp_dir, "formula.pdf")
            svg_path = os.path.join(tmp_dir, "formula.svg")

            with open(tex_path, "w", encoding="utf-8") as f:
                f.write(tex_source)

            if can_dvi:
                proc_tex = subprocess.run(
                    [
                        latex_exe,
                        "-interaction=nonstopmode",
                        "-halt-on-error",
                        "formula.tex",
                    ],
                    cwd=tmp_dir,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                    timeout=300,
                    creationflags=creationflags,
                )
                if proc_tex.returncode != 0 or not os.path.isfile(dvi_path):
                    raise RuntimeError(
                        self._extract_tex_error(log_path, proc_tex.stdout)
                    )

                proc_svg = subprocess.run(
                    [
                        dvisvgm_exe,
                        "--no-fonts",
                        "--bbox=min",
                        "formula.dvi",
                        "-o",
                        "formula.svg",
                    ],
                    cwd=tmp_dir,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                    timeout=300,
                    creationflags=creationflags,
                )
                if proc_svg.returncode != 0 or not os.path.isfile(svg_path):
                    raise RuntimeError(
                        f"dvisvgm failed: {(proc_svg.stderr or proc_svg.stdout).strip()[:300]}"
                    )
            else:
                proc_pdf = subprocess.run(
                    [
                        pdflatex_exe,
                        "-interaction=nonstopmode",
                        "-halt-on-error",
                        "formula.tex",
                    ],
                    cwd=tmp_dir,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                    timeout=300,
                    creationflags=creationflags,
                )
                if proc_pdf.returncode != 0 or not os.path.isfile(pdf_path):
                    raise RuntimeError(
                        self._extract_tex_error(log_path, proc_pdf.stdout)
                    )

                if dvisvgm_exe:
                    conv_cmd = [
                        dvisvgm_exe,
                        "--pdf",
                        "--no-fonts",
                        "--bbox=min",
                        "formula.pdf",
                        "-o",
                        "formula.svg",
                    ]
                elif pdftocairo_exe:
                    conv_cmd = [pdftocairo_exe, "-svg", "formula.pdf", "formula.svg"]
                else:
                    conv_cmd = [pdf2svg_exe, "formula.pdf", "formula.svg"]

                proc_conv = subprocess.run(
                    conv_cmd,
                    cwd=tmp_dir,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                    timeout=300,
                    creationflags=creationflags,
                )
                if proc_conv.returncode != 0 or not os.path.isfile(svg_path):
                    raise RuntimeError(
                        f"PDF->SVG failed: {(proc_conv.stderr or proc_conv.stdout).strip()[:300]}"
                    )

            with open(svg_path, "rb") as f:
                return f.read()

    @staticmethod
    def _compile_mathtext_to_svg(body_tex: str) -> bytes:
        with plt.rc_context(
            {
                "text.usetex": False,
                "font.family": "serif",
                "svg.fonttype": "path",
            }
        ):
            fig = Figure(figsize=(6.0, 2.0), dpi=100, facecolor="white")
            canvas = FigureCanvasSVG(fig)
            ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
            ax.set_facecolor("white")
            ax.set_axis_off()
            ax.text(
                0.5,
                0.5,
                rf"${body_tex}$",
                fontsize=10,
                ha="center",
                va="center",
                transform=ax.transAxes,
                parse_math=True,
            )
            buf = io.BytesIO()
            canvas.print_svg(buf, bbox_inches="tight", pad_inches=0.15)
            return buf.getvalue()

    # ========================================
    # Wyświetlanie i eksport SVG / PNG
    # ========================================
    def _apply_svg_font_scale(self):
        if self._svg_item is None:
            return
        scale = self.text_font_size / 10.0
        self._svg_item.setScale(scale)
        bounds = self._svg_item.sceneBoundingRect()
        pad = max(20.0, 0.04 * max(bounds.width(), bounds.height()))
        self.scene.setSceneRect(bounds.adjusted(-pad, -pad, pad, pad))

    def _show_svg_bytes(self, svg_bytes: bytes):
        renderer = QSvgRenderer(QByteArray(svg_bytes))
        if not renderer.isValid():
            raise RuntimeError("Generated SVG could not be parsed by QSvgRenderer.")

        self.scene.clear()
        self._svg_renderer = renderer
        self._current_svg_bytes = svg_bytes

        item = QGraphicsSvgItem()
        item.setSharedRenderer(self._svg_renderer)
        item.setCacheMode(QGraphicsItem.CacheMode.NoCache)
        if item.boundingRect().isEmpty():
            header = svg_bytes[:300].decode("utf-8", errors="ignore")
            raise RuntimeError(f"Generated SVG has empty bounding box.\nSVG start: {header}")

        self.scene.addItem(item)
        self._svg_item = item
        self._apply_svg_font_scale()

        self.svg_view.set_has_vector_content(True)
        self.svg_view.fit_content()
        self.save_svg_btn.setEnabled(True)
        self.save_png_btn.setEnabled(True)

    def _render_payload(
        self,
        title: str,
        payload,
        allow_wrap: bool = False,
        subtitle_tex: str | None = None,
    ):
        decimals = self._get_rounding_decimals()
        use_sci = self.sci_notation_check.isChecked() and (decimals is not None)
        wrap_len = self._get_wrap_len()

        if isinstance(payload, str):
            body_tex = payload
            if decimals is not None:
                body_tex = self._replace_rationals_in_latex_str(
                    body_tex, decimals, use_sci
                )
        else:
            sym_obj = payload
            if decimals is not None:
                sym_obj = self._replace_rationals_in_sympy(
                    sym_obj, decimals, use_sci=use_sci
                )
            if use_sci:
                body_tex = _SciLatexPrinter(decimals=decimals).doprint(sym_obj)
            else:
                body_tex = sp.latex(sym_obj)

        if allow_wrap and wrap_len is not None:
            body_tex = self._wrap_latex_plus_minus(body_tex, max_len=wrap_len)

        title_tex = rf"\text{{{self._escape_latex_text(title)}}}"

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            try:
                svg_bytes = self._compile_latex_to_svg(
                    title_tex, body_tex, subtitle_tex=subtitle_tex
                )
                self._show_svg_bytes(svg_bytes)
            except Exception as tex_err:
                try:
                    svg_bytes = self._compile_mathtext_to_svg(body_tex)
                    self._show_svg_bytes(svg_bytes)
                except Exception:
                    self._draw_plain_message(
                        "Could not render LaTeX expression to SVG.\n"
                        "Try enabling Rational -> Float rounding or check that "
                        "latex + dvisvgm (or pdflatex + pdftocairo/pdf2svg) are in PATH.\n\n"
                        f"Details: {type(tex_err).__name__}: {str(tex_err)[:260]}"
                    )
        finally:
            QApplication.restoreOverrideCursor()

    def _draw_plain_message(self, message: str):
        self.scene.clear()
        self._svg_renderer = None
        self._svg_item = None
        self._current_svg_bytes = None
        self.save_svg_btn.setEnabled(False)
        self.save_png_btn.setEnabled(False)
        self.svg_view.set_has_vector_content(False)
        self.svg_view.resetTransform()
        self.zoom_label.setText("100%")

        text_item = self.scene.addText(message)
        font = text_item.font()
        font.setPointSize(10)
        text_item.setFont(font)
        bounds = text_item.boundingRect()
        pad = 30.0
        self.scene.setSceneRect(bounds.adjusted(-pad, -pad, pad, pad))
        self.svg_view.centerOn(bounds.center())

    def save_svg(self):
        if not self._current_svg_bytes:
            return
        file_pth, _ = QFileDialog.getSaveFileName(
            self, "Save SVG", "", "SVG Image (*.svg)"
        )
        if not file_pth:
            return
        if not file_pth.lower().endswith(".svg"):
            file_pth += ".svg"
        try:
            with open(file_pth, "wb") as f:
                f.write(self._current_svg_bytes)
        except OSError as e:
            QMessageBox.warning(
                self, "Save Error", f"Could not save SVG to:\n{file_pth}\n\n{e}"
            )

    def save_png(self):
        if self._svg_renderer is None or not self._svg_renderer.isValid():
            return
        file_pth, _ = QFileDialog.getSaveFileName(
            self, "Save PNG", "", "PNG Image (*.png)"
        )
        if not file_pth:
            return
        if not file_pth.lower().endswith(".png"):
            file_pth += ".png"

        default_size = self._svg_renderer.defaultSize()
        base_w = max(1.0, float(default_size.width()))
        base_h = max(1.0, float(default_size.height()))
        scale = max(3.0, self.text_font_size / 10.0 * 2.0)
        max_px = 8000.0
        scale = min(scale, max_px / base_w, max_px / base_h)
        out_w = max(1, int(round(base_w * scale)))
        out_h = max(1, int(round(base_h * scale)))
        margin = max(16, int(round(0.03 * max(out_w, out_h))))

        image = QImage(
            out_w + 2 * margin, out_h + 2 * margin, QImage.Format.Format_ARGB32
        )
        image.fill(Qt.GlobalColor.white)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self._svg_renderer.render(painter, QRectF(margin, margin, out_w, out_h))
        painter.end()

        if not image.save(file_pth, "PNG"):
            QMessageBox.warning(
                self, "Save Error", f"Could not save PNG to:\n{file_pth}"
            )

# Dialog przeglądu Latex
# ==============================================




# ==============================================
# Dialogi post processora

# klasa rozpakowująca pliki dla dalszej pracy:
canvas = None
LoadsCore = None
Smsh_dict = None
sympy_LOCAL = None

icon_path = None
PostCore = None
DialogTools = None
LayerVisibility = None
current_solution_func = None

DISTRIBUTION_CONFIG = {
    "Spring": {
        "basic": {
            "displacement": {
                "full displacement": "basic_full_displacement_func",
                "u displacement": "basic_u_displacement_func",
            },
            "field_functions": {
                "N distribution": "basic_N_distribution",
            },
        },
        "advanced": {
            "displacement": {
                "full displacement": "advanced_full_displacement_func",
                "u displacement": "advanced_u_displacement_func",
            },
            "field_functions": {
                "N distribution": "advanced_N_distribution",
            },
        },
    },
    "2N2DOF_Bar": {
        "basic": {
            "displacement": {
                "full displacement": "basic_full_displacement_func",
                "u displacement": "basic_u_displacement_func",
            },
            "field_functions": {
                "N distribution": "basic_N_distribution",
                "max normal stress": "basic_max_normal_stress_distribution",
            },
        },
        "advanced": {
            "displacement": {
                "full displacement": "advanced_full_displacement_func",
                "u displacement": "advanced_u_displacement_func",
            },
            "field_functions": {
                "N distribution": "advanced_N_distribution",
                "max normal stress": "advanced_max_normal_stress_distribution",
            },
        },
    },
    "2N4DOF_Truss": {
        "basic": {
            "displacement": {
                "full displacement": "basic_full_displacement_func",
                "u displacement": "basic_u_displacement_func",
            },
            "field_functions": {
                "N distribution": "basic_N_distribution",
                "max normal stress": "basic_max_normal_stress_distribution",
            },
        },
        "advanced": {
            "displacement": {
                "full displacement": "advanced_full_displacement_func",
                "u displacement": "advanced_u_displacement_func",
            },
            "field_functions": {
                "N distribution": "advanced_N_distribution",
                "max normal stress": "advanced_max_normal_stress_distribution",
            },
        },
    },
    "Spring_2D": {
        "basic": {
            "displacement": {
                "full displacement": "basic_full_displacement_func",
                "u displacement": "basic_u_displacement_func",
            },
            "field_functions": {
                "N distribution": "basic_N_distribution",
            },
        },
        "advanced": {
            "displacement": {
                "full displacement": "advanced_full_displacement_func",
                "u displacement": "advanced_u_displacement_func",
            },
            "field_functions": {
                "N distribution": "advanced_N_distribution",
            },
        },
    },
    "2N4DOF_EB": {
        "basic": {
            "displacement": {
                "full displacement": "basic_full_displacement_func",
                "w displacement": "basic_w_displacement_func",
            },
            "field_functions": {
                "M distribution": "basic_M_distribution",
                "V distribution": "basic_V_distribution",
                "max bending normal stress": "basic_max_bending_normal_stress_distribution",
                "max shear stress": "basic_max_shear_stress_distribution",
            },
        },
        "advanced": {
            "displacement": {
                "full displacement": "advanced_full_displacement_func",
                "w displacement": "advanced_w_displacement_func",
            },
            "field_functions": {
                "M distribution": "advanced_M_distribution",
                "V distribution": "advanced_V_distribution",
                "max bending normal stress": "advanced_max_bending_normal_stress_distribution",
                "max shear stress": "advanced_max_shear_stress_distribution",
            },
        },
    },
    "2N6DOF_EB_Q": {
        "basic": {
            "displacement": {
                "full displacement": "basic_full_displacement_func",
                "w displacement": "basic_w_displacement_func",
            },
            "field_functions": {
                "M distribution": "basic_M_distribution",
                "V distribution": "basic_V_distribution",
                "max bending normal stress": "basic_max_bending_normal_stress_distribution",
                "max shear stress": "basic_max_shear_stress_distribution",
            },
        },
        "advanced": {
            "displacement": {
                "full displacement": "advanced_full_displacement_func",
                "w displacement": "advanced_w_displacement_func",
            },
            "field_functions": {
                "M distribution": "advanced_M_distribution",
                "V distribution": "advanced_V_distribution",
                "max bending normal stress": "advanced_max_bending_normal_stress_distribution",
                "max shear stress": "advanced_max_shear_stress_distribution",
            },
        },
    },
    "2N4DOF_T_FI": {
        "basic": {
            "displacement": {
                "full displacement": "basic_full_displacement_func",
                "w displacement": "basic_w_displacement_func",
            },
            "field_functions": {
                "M distribution": "basic_M_distribution",
                "V distribution": "basic_V_distribution",
                "max bending normal stress": "basic_max_bending_normal_stress_distribution",
                "max shear stress": "basic_max_shear_stress_distribution",
            },
        },
        "advanced": {
            "displacement": {
                "full displacement": "advanced_full_displacement_func",
                "w displacement": "advanced_w_displacement_func",
            },
            "field_functions": {
                "M distribution": "advanced_M_distribution",
                "V distribution": "advanced_V_distribution",
                "max bending normal stress": "advanced_max_bending_normal_stress_distribution",
                "max shear stress": "advanced_max_shear_stress_distribution",
            },
        },
    },
    "2N4DOF_T_RI": {
        "basic": {
            "displacement": {
                "full displacement": "basic_full_displacement_func",
                "w displacement": "basic_w_displacement_func",
            },
            "field_functions": {
                "M distribution": "basic_M_distribution",
                "V distribution": "basic_V_distribution",
                "max bending normal stress": "basic_max_bending_normal_stress_distribution",
                "max shear stress": "basic_max_shear_stress_distribution",
            },
        },
        "advanced": {
            "displacement": {
                "full displacement": "advanced_full_displacement_func",
                "w displacement": "advanced_w_displacement_func",
            },
            "field_functions": {
                "M distribution": "advanced_M_distribution",
                "V distribution": "advanced_V_distribution",
                "max bending normal stress": "advanced_max_bending_normal_stress_distribution",
                "max shear stress": "advanced_max_shear_stress_distribution",
            },
        },
    },
    "2N4DOF_T_EX": {
        "basic": {
            "displacement": {
                "full displacement": "basic_full_displacement_func",
                "w displacement": "basic_w_displacement_func",
            },
            "field_functions": {
                "M distribution": "basic_M_distribution",
                "V distribution": "basic_V_distribution",
                "max bending normal stress": "basic_max_bending_normal_stress_distribution",
                "max shear stress": "basic_max_shear_stress_distribution",
            },
        },
        "advanced": {
            "displacement": {
                "full displacement": "advanced_full_displacement_func",
                "w displacement": "advanced_w_displacement_func",
            },
            "field_functions": {
                "M distribution": "advanced_M_distribution",
                "V distribution": "advanced_V_distribution",
                "max bending normal stress": "advanced_max_bending_normal_stress_distribution",
                "max shear stress": "advanced_max_shear_stress_distribution",
            },
        },
    },
    "2N6DOF_EB": {
        "basic": {
            "displacement": {
                "full displacement": "basic_full_displacement_func",
                "u displacement": "basic_u_displacement_func",
                "w displacement": "basic_w_displacement_func",
            },
            "field_functions": {
                "N distribution": "basic_N_distribution",
                "M distribution": "basic_M_distribution",
                "V distribution": "basic_V_distribution",
                "max normal stress": "basic_max_normal_stress_distribution",
                "max bending normal stress": "basic_max_bending_normal_stress_distribution",
                "max combined normal stress": "basic_max_combined_normal_stress_distribution",
                "max shear stress": "basic_max_shear_stress_distribution",
                "huber stress": "basic_huber_stress_distribution",
            },
        },
        "advanced": {
            "displacement": {
                "full displacement": "advanced_full_displacement_func",
                "u displacement": "advanced_u_displacement_func",
                "w displacement": "advanced_w_displacement_func",
            },
            "field_functions": {
                "N distribution": "advanced_N_distribution",
                "M distribution": "advanced_M_distribution",
                "V distribution": "advanced_V_distribution",
                "max normal stress": "advanced_max_normal_stress_distribution",
                "max bending normal stress": "advanced_max_bending_normal_stress_distribution",
                "max combined normal stress": "advanced_max_combined_normal_stress_distribution",
                "max shear stress": "advanced_max_shear_stress_distribution",
                "huber stress": "advanced_huber_stress_distribution",
            },
        },
    },
    "2N8DOF_EB_Q": {
        "basic": {
            "displacement": {
                "full displacement": "basic_full_displacement_func",
                "u displacement": "basic_u_displacement_func",
                "w displacement": "basic_w_displacement_func",
            },
            "field_functions": {
                "N distribution": "basic_N_distribution",
                "M distribution": "basic_M_distribution",
                "V distribution": "basic_V_distribution",
                "max normal stress": "basic_max_normal_stress_distribution",
                "max bending normal stress": "basic_max_bending_normal_stress_distribution",
                "max combined normal stress": "basic_max_combined_normal_stress_distribution",
                "max shear stress": "basic_max_shear_stress_distribution",
                "huber stress": "basic_huber_stress_distribution",
            },
        },
        "advanced": {
            "displacement": {
                "full displacement": "advanced_full_displacement_func",
                "u displacement": "advanced_u_displacement_func",
                "w displacement": "advanced_w_displacement_func",
            },
            "field_functions": {
                "N distribution": "advanced_N_distribution",
                "M distribution": "advanced_M_distribution",
                "V distribution": "advanced_V_distribution",
                "max normal stress": "advanced_max_normal_stress_distribution",
                "max bending normal stress": "advanced_max_bending_normal_stress_distribution",
                "max combined normal stress": "advanced_max_combined_normal_stress_distribution",
                "max shear stress": "advanced_max_shear_stress_distribution",
                "huber stress": "advanced_huber_stress_distribution",
            },
        },
    },
    "2N6DOF_T_FI": {
        "basic": {
            "displacement": {
                "full displacement": "basic_full_displacement_func",
                "u displacement": "basic_u_displacement_func",
                "w displacement": "basic_w_displacement_func",
            },
            "field_functions": {
                "N distribution": "basic_N_distribution",
                "M distribution": "basic_M_distribution",
                "V distribution": "basic_V_distribution",
                "max normal stress": "basic_max_normal_stress_distribution",
                "max bending normal stress": "basic_max_bending_normal_stress_distribution",
                "max combined normal stress": "basic_max_combined_normal_stress_distribution",
                "max shear stress": "basic_max_shear_stress_distribution",
                "huber stress": "basic_huber_stress_distribution",
            },
        },
        "advanced": {
            "displacement": {
                "full displacement": "advanced_full_displacement_func",
                "u displacement": "advanced_u_displacement_func",
                "w displacement": "advanced_w_displacement_func",
            },
            "field_functions": {
                "N distribution": "advanced_N_distribution",
                "M distribution": "advanced_M_distribution",
                "V distribution": "advanced_V_distribution",
                "max normal stress": "advanced_max_normal_stress_distribution",
                "max bending normal stress": "advanced_max_bending_normal_stress_distribution",
                "max combined normal stress": "advanced_max_combined_normal_stress_distribution",
                "max shear stress": "advanced_max_shear_stress_distribution",
                "huber stress": "advanced_huber_stress_distribution",
            },
        },
    },
    "2N6DOF_T_RI": {
        "basic": {
            "displacement": {
                "full displacement": "basic_full_displacement_func",
                "u displacement": "basic_u_displacement_func",
                "w displacement": "basic_w_displacement_func",
            },
            "field_functions": {
                "N distribution": "basic_N_distribution",
                "M distribution": "basic_M_distribution",
                "V distribution": "basic_V_distribution",
                "max normal stress": "basic_max_normal_stress_distribution",
                "max bending normal stress": "basic_max_bending_normal_stress_distribution",
                "max combined normal stress": "basic_max_combined_normal_stress_distribution",
                "max shear stress": "basic_max_shear_stress_distribution",
                "huber stress": "basic_huber_stress_distribution",
            },
        },
        "advanced": {
            "displacement": {
                "full displacement": "advanced_full_displacement_func",
                "u displacement": "advanced_u_displacement_func",
                "w displacement": "advanced_w_displacement_func",
            },
            "field_functions": {
                "N distribution": "advanced_N_distribution",
                "M distribution": "advanced_M_distribution",
                "V distribution": "advanced_V_distribution",
                "max normal stress": "advanced_max_normal_stress_distribution",
                "max bending normal stress": "advanced_max_bending_normal_stress_distribution",
                "max combined normal stress": "advanced_max_combined_normal_stress_distribution",
                "max shear stress": "advanced_max_shear_stress_distribution",
                "huber stress": "advanced_huber_stress_distribution",
            },
        },
    },
    "2N6DOF_T_EX": {
        "basic": {
            "displacement": {
                "full displacement": "basic_full_displacement_func",
                "u displacement": "basic_u_displacement_func",
                "w displacement": "basic_w_displacement_func",
            },
            "field_functions": {
                "N distribution": "basic_N_distribution",
                "M distribution": "basic_M_distribution",
                "V distribution": "basic_V_distribution",
                "max normal stress": "basic_max_normal_stress_distribution",
                "max bending normal stress": "basic_max_bending_normal_stress_distribution",
                "max combined normal stress": "basic_max_combined_normal_stress_distribution",
                "max shear stress": "basic_max_shear_stress_distribution",
                "huber stress": "basic_huber_stress_distribution",
            },
        },
        "advanced": {
            "displacement": {
                "full displacement": "advanced_full_displacement_func",
                "u displacement": "advanced_u_displacement_func",
                "w displacement": "advanced_w_displacement_func",
            },
            "field_functions": {
                "N distribution": "advanced_N_distribution",
                "M distribution": "advanced_M_distribution",
                "V distribution": "advanced_V_distribution",
                "max normal stress": "advanced_max_normal_stress_distribution",
                "max bending normal stress": "advanced_max_bending_normal_stress_distribution",
                "max combined normal stress": "advanced_max_combined_normal_stress_distribution",
                "max shear stress": "advanced_max_shear_stress_distribution",
                "huber stress": "advanced_huber_stress_distribution",
            },
        },
    },
}

# inicjazja zmiennych
class InitiatePostData:
    def __init__(self, canvas_class: FigureCanvas, LoadsCore_class: type, Smsh_directory: str, full_icon_path: str,
                 local_dict: dict):
        global canvas, LoadsCore, Smsh_dict, DialogTools, PostCore, LayerVisibility, icon_path, sympy_LOCAL, current_solution_func
        canvas = canvas_class
        icon_path = full_icon_path
        LoadsCore = LoadsCore_class
        sympy_LOCAL = local_dict
        DialogTools = ToolsGUI()
        with open(Smsh_directory, "r", encoding="utf-8") as f:
            Smsh_dict = json.load(f)

        PostCore = PostCoreEngine()
        LayerVisibility = Smsh_dict.get("LayerVisibility", {
                                                            "solution": False,
                                                            "load_mesh": False,
                                                            "mesh": True,
                                                            "classic": False,
                                                            "simple": True
                                                        })
        current_solution_func = Smsh_dict.get("current_solution_func", None)

        self.start_flag = PostCore.init_post_core()
        if self.start_flag:
            PostCore.saving_directory = Smsh_directory
            PostCore.manage_canvas_layers()


# czyszczenie zmiennych
class DawsosIdzieNaPiwo:
    def __init__(self):
        global canvas, LoadsCore, Smsh_dict, DialogTools, PostCore, LayerVisibility, current_solution_func, icon_path, sympy_LOCAL
        PostCore.remove_colorbar()
        LoadsCore.delete_loadseditor_data()
        canvas.clear_mesh()
        canvas.delete_mesheditor_data()
        canvas = None
        LoadsCore = None
        Smsh_dict = None
        DialogTools = None
        icon_path = None
        PostCore = None
        LayerVisibility = None
        current_solution_func = None
        sympy_LOCAL = None
        print("Dawsos poszedł na piwsko")
        

# kontrola stanu górnej części panelu okna post processora:
class SolutionPanel:
    """
    Controls post processors solution panel
    """
    def __init__(self, solution_panel_lt: QVBoxLayout):
        self.sol_lt = solution_panel_lt
        self.basic_displacement = None
        self.basic_field_output = None
        self.advanced_displacement = None
        self.advanced_field_output = None
        self.solution_type = None

        DialogTools.clearLayout(self.sol_lt)

        label = QLabel("Results")
        DialogTools.widget_font_resize(label, 14, True)

        self.sol_lt.addWidget(label)

        def _control_btn_stat(btn_txt: str):
            active_stylesheet = "background-color: #dcdcdc; color: #111111; border: 1px solid #3a3a3a; border-radius: 6px; padding: 4px 10px;"
            if btn_txt == "Basic":
                self.advanced_btn.setStyleSheet("")
                self.basic_btn.setStyleSheet(active_stylesheet)
                self.solution_type = "basic"
            elif btn_txt == "Advanced":
                self.advanced_btn.setStyleSheet(active_stylesheet)
                self.basic_btn.setStyleSheet("")
                self.solution_type = "advanced"

            self.apply_distribution_mode(btn_txt)

        self.basic_btn = QPushButton("Basic")
        self.advanced_btn = QPushButton("Advanced")
        
        self.basic_btn.clicked.connect(lambda: _control_btn_stat("Basic"))
        self.advanced_btn.clicked.connect(lambda: _control_btn_stat("Advanced"))


        DialogTools.layout_assembley1(local_lt = QHBoxLayout(), return_contents = False, return_lt = False, 
                                      content_list = [self.basic_btn, self.advanced_btn], parent_lt = self.sol_lt, streach_centering = False)

        self.disp_label, self.displacement_box = DialogTools.makeLayout1(parent_lt = self.sol_lt, widget = QComboBox(), sub_lt_centering = False,
                                                        sub_layout = QVBoxLayout(), label_txt = "Displacement:", 
                                                        widget_contents = [], add_stretch = False, return_label = True)
        self.field_label, self.field_output_box = DialogTools.makeLayout1(parent_lt = self.sol_lt, widget = QComboBox(), sub_lt_centering = False,
                                                sub_layout = QVBoxLayout(), label_txt = "Field Output:", 
                                                widget_contents = [], add_stretch = False, return_label = True)

        DialogTools.widget_font_resize(self.disp_label, 11, False)
        DialogTools.widget_font_resize(self.field_label, 11, False)
        self.refresh_distribution_lists(smsh_dict = Smsh_dict)

        active_box_style = ("""QComboBox {
                                background-color: rgba(0, 0, 0, 8);
                                border: 1px solid rgba(0, 0, 0, 30);
                                border-radius: 4px;
                                padding: 4px 8px;
                                color: #222222;
                            }
                            QComboBox:hover {
                                background-color: rgba(0, 0, 0, 15);
                                border: 1px solid rgba(0, 0, 0, 60);
                            }
                            QComboBox:focus {
                                border: 1px solid rgba(0, 120, 215, 160);
                                background-color: #ffffff;
                            }
                            QComboBox::drop-down {
                                border: none;
                                width: 24px;
                            }
                            QComboBox::down-arrow {
                                width: 0;
                                height: 0;
                                border-left: 4px solid transparent;
                                border-right: 4px solid transparent;
                                border-top: 5px solid #555555;
                                margin-right: 6px;
                            }
                            QComboBox QAbstractItemView {
                                background-color: #ffffff;
                                color: #222222;
                                border: 1px solid #cccccc;
                                border-radius: 4px;
                                selection-background-color: #e6f2fa;
                                selection-color: #000000;
                                outline: none;
                                padding: 2px;}""")
        
        def _manage_label_combobox_status(box_name: str = "displacement"):
            """
            box_name = "displacement" or "field"
            """
            if box_name == "displacement":
                self.displacement_box.setStyleSheet(active_box_style)
                self.field_output_box.setStyleSheet("")
            elif box_name == "field":
                self.displacement_box.setStyleSheet("")
                self.field_output_box.setStyleSheet(active_box_style)

        self.displacement_box.activated.connect(lambda: _manage_label_combobox_status("displacement"))
        self.field_output_box.activated.connect(lambda: _manage_label_combobox_status("field"))


        _control_btn_stat(btn_txt = "Basic")
        _manage_label_combobox_status()

        plot_btn = QPushButton("Plot Solution")
        plot_btn.clicked.connect(self.draw_solution)
        self.sol_lt.addWidget(plot_btn)
        self.sol_lt.addWidget(DialogTools.create_separator(color = "#CBC8C8", Line_direction = "H", thickness = 2))

        def _open_reconstruct_dialog():
            dialog = ReconstructDialog(Smsh = Smsh_dict, local_dict = sympy_LOCAL, icon_path = icon_path)
            dialog.exec()
            self.refresh_distribution_lists(smsh_dict = Smsh_dict, active_mode = "Advanced")


        field_calc_btn = QPushButton("Reconstruct Field Output\n(Advanced Solution)")
        field_calc_btn.clicked.connect(_open_reconstruct_dialog)
        self.sol_lt.addWidget(field_calc_btn)

        disp_settings_btn = QPushButton("Plot Settings")
        self.sol_lt.addWidget(disp_settings_btn)

        def _open_plot_setting_dialog():
            dialog = PlotSettingsDialog(canvas)
            dialog.exec()

        disp_settings_btn.clicked.connect(_open_plot_setting_dialog)

        save_btn = QPushButton("Save Solution File")
        self.sol_lt.addWidget(save_btn)
        save_btn.clicked.connect(PostCore.save_Smsh)


    def refresh_distribution_lists(self, smsh_dict: dict, active_mode: str = "Basic") -> None:
        """
        Jednorazowo analizuje smsh_dict i aktualizuje 4 listy rozkładów:
            self.basic_displacement
            self.basic_field_output
            self.advanced_displacement
            self.advanced_field_output
        Wywołuj po wczytaniu pliku wyników lub po zakończeniu obliczeń postprocessingu.
        """
        not_calc_suffix = " (not calculated)"
        elements_post = smsh_dict.get("elements_post", {})

        def _collect_for_mode(mode: str) -> tuple[list[str], list[str]]:
            post_key = "basic_post_calcs" if mode == "basic" else "advanced_post_calcs"
            disp_status: dict[str, list[bool]] = {}
            field_status: dict[str, list[bool]] = {}

            for el_data in elements_post.values():
                el_type = el_data.get("type")
                if el_type not in DISTRIBUTION_CONFIG:
                    continue

                el_cfg = DISTRIBUTION_CONFIG[el_type][mode]
                post_calcs = el_data.get(post_key, {})

                # Przemieszczenia
                disp_cfg = el_cfg.get("displacement", {})
                components = [k for lbl, k in disp_cfg.items() if lbl != "full displacement"]
                for label, func_key in disp_cfg.items():
                    if label == "full displacement":
                        is_calc = (func_key in post_calcs) or (
                            bool(components) and all(c in post_calcs for c in components)
                        )
                    else:
                        is_calc = func_key in post_calcs
                    disp_status.setdefault(label, []).append(is_calc)

                # Siły wewnętrzne i naprężenia
                for label, func_key in el_cfg.get("field_functions", {}).items():
                    is_calc = func_key in post_calcs
                    field_status.setdefault(label, []).append(is_calc)

            disp_list = [
                label if all(flags) else f"{label}{not_calc_suffix}"
                for label, flags in disp_status.items()
            ]
            field_list = [
                label if all(flags) else f"{label}{not_calc_suffix}"
                for label, flags in field_status.items()
            ]
            return disp_list, field_list

        self.basic_displacement, self.basic_field_output = _collect_for_mode("basic")
        self.advanced_displacement, self.advanced_field_output = _collect_for_mode("advanced")

        # Od razu zaktualizuj comboboxy dla aktualnie wybranego trybu
        self.apply_distribution_mode(active_mode)

    def apply_distribution_mode(self, mode: str) -> None:
        """Natychmiastowo podstawia gotowe listy do comboboxów bez iteracji po elementach."""
        mode = mode.lower()
        self.displacement_box.clear()
        self.field_output_box.clear()

        active_stylesheet = "background-color: #dcdcdc; color: #111111; border: 1px solid #3a3a3a; border-radius: 6px; padding: 4px 10px;"
        if mode == "basic":
            self.displacement_box.addItems(self.basic_displacement)
            self.field_output_box.addItems(self.basic_field_output)
            self.advanced_btn.setStyleSheet("")
            self.basic_btn.setStyleSheet(active_stylesheet)
            self.solution_type = "basic"
        elif mode == "advanced":
            self.displacement_box.addItems(self.advanced_displacement)
            self.field_output_box.addItems(self.advanced_field_output)
            self.advanced_btn.setStyleSheet(active_stylesheet)
            self.basic_btn.setStyleSheet("")
            self.solution_type = "advanced"

    def draw_solution(self):
        """
        Controls wether solution can be drawed, if so
        connects to drawing method
        """
        global current_solution_func, LayerVisibility
        solution_keys = {"full displacement": "_full_displacement_func",
                         "u displacement": "_u_displacement_func",
                         "w displacement": "_w_displacement_func",
                         "N distribution": "_N_distribution",
                         "M distribution": "_M_distribution",
                         "V distribution": "_V_distribution",
                         "max normal stress": "_max_normal_stress_distribution",
                         "max bending normal stress": "_max_bending_normal_stress_distribution",
                         "max combined normal stress": "_max_combined_normal_stress_distribution",
                         "max shear stress": "_max_shear_stress_distribution",
                         "huber stress": "_huber_stress_distribution"}

        def _check_if_solution_exists(combobox: QComboBox) -> False | str:
            """
            Returns solution key if solution is calculated, else returns False
            """
            sol_name = combobox.currentText()
            if sol_name in solution_keys:
                return solution_keys[sol_name]
            else:
                return False
            
        # sprawdzenie który combobox:
        if self.field_output_box.styleSheet():
            combobox = self.field_output_box
        elif self.displacement_box.styleSheet():
            combobox = self.displacement_box
        else:
            QMessageBox.warning(canvas, "Plot warning", "Solution plot is not selected")
            return

        

        sol_key = _check_if_solution_exists(combobox = combobox)
        if sol_key:
            sol_key = f"{self.solution_type}{sol_key}"
            print(current_solution_func)
            current_solution_func = sol_key
            print(current_solution_func)
            LayerVisibility["solution"] = True
            PostCore.manage_canvas_layers()
        else:
            QMessageBox.warning(canvas, "Plot error", "Selected solution is not calculated:\n"
                                f"{combobox.currentText()}")
            return



# Dialog ustawień wizualnych:
class PlotSettingsDialog(QDialog):
    def __init__(self, parent: QDialog):
            super().__init__(parent)
            self.setWindowIcon(QIcon(icon_path))
            self.setWindowTitle("Plot Settings")
            self.vis_dict = PostCore.solution_v_settings

            main_lt = QVBoxLayout(self)
            main_h_lt = QHBoxLayout()
            self.dislacement_lt = QVBoxLayout()
            self.field_lt = QVBoxLayout()
            self.common_lt = QVBoxLayout()
            bottom_lt = QHBoxLayout()


            main_lt.addLayout(main_h_lt)

            main_h_lt.addLayout(self.dislacement_lt)
            main_h_lt.addWidget(DialogTools.create_separator(Line_direction = "V"))
            main_h_lt.addLayout(self.field_lt)

            main_lt.addWidget(DialogTools.create_separator())
            main_lt.addLayout(self.common_lt)

            self.Make_GUI()
            
            main_lt.addStretch()
            main_lt.addWidget(DialogTools.create_separator())
            main_lt.addLayout(bottom_lt)

            apply_btn = QPushButton("Apply Changes")
            reset_btn = QPushButton("Reset to Default")
            close_btn = QPushButton("Close")
            DialogTools.layout_assembley1(return_lt = False, return_contents = False, streach_centering = False,
                                          parent_lt = None, local_lt = bottom_lt, content_list = [apply_btn, reset_btn, close_btn])

            apply_btn.clicked.connect(self.apply_changes)
            reset_btn.clicked.connect(self.reset_to_default)
            close_btn.clicked.connect(self.close_dialog)
            
    def Make_GUI(self):
        common_vis_params = {
            "color": ["white", "black", "blue", "green", "red", "gray", "pink"],
            "linewidth": ["0.25", "0.5", "0.75", "1", "1.25", "1.5", "1.75", "2", "3", "4", "5", "6", "7", "8", "9", "10", "12", "16"],
            "linestyle": ["-", "--", "-.", ":"],
            "text_size": ["0", "2", "6", "8", "10", "12", "14", "16", "18", "20"],
            "transparency": ["0", "0.1", "0.25", "0.4", "0.5", "0.6", "0.75", "0.9", "1.0"]}

        DialogTools.clearLayout(self.dislacement_lt)
        DialogTools.clearLayout(self.field_lt)
        DialogTools.clearLayout(self.common_lt)

        displacement_label = QLabel("Displacement:")
        DialogTools.widget_font_resize(displacement_label, 14)
        field_label = QLabel("Field:")
        DialogTools.widget_font_resize(field_label, 14)
        common_label = QLabel("Common:")
        DialogTools.widget_font_resize(common_label, 14)
        self.dislacement_lt.addWidget(displacement_label)
        self.field_lt.addWidget(field_label)
        self.common_lt.addWidget(common_label)
        
        # sekcja przemieszczeń
        self.d_scale = DialogTools.makeLayout1(parent_lt = self.dislacement_lt,
                                               sub_layout = QHBoxLayout(),
                                               widget = QLineEdit(),
                                               label_txt = "scale: ",
                                               set_widgetCurrentItem = str(self.vis_dict["d_scale"]))

        self.d_line_thickness = DialogTools.makeLayout1(parent_lt = self.dislacement_lt,
                                                        sub_layout = QHBoxLayout(),
                                                        widget = QComboBox(),
                                                        label_txt = "line thickness: ",
                                                        widget_contents = common_vis_params["linewidth"],
                                                        set_widgetCurrentItem = str(self.vis_dict["d_line_thickness"]))

        self.d_transparency = DialogTools.makeLayout1(parent_lt = self.dislacement_lt,
                                                      sub_layout = QHBoxLayout(),
                                                      widget = QComboBox(),
                                                      label_txt = "line transparency: ",
                                                      widget_contents = common_vis_params["transparency"],
                                                      set_widgetCurrentItem = str(self.vis_dict["d_transparency"]))

        self.d_linestyle = DialogTools.makeLayout1(parent_lt = self.dislacement_lt,
                                                   sub_layout = QHBoxLayout(),
                                                   widget = QComboBox(),
                                                   label_txt = "linestyle: ",
                                                   widget_contents = common_vis_params["linestyle"],
                                                   set_widgetCurrentItem = str(self.vis_dict["d_linestyle"]))

        self.d_color = DialogTools.makeLayout1(parent_lt = self.dislacement_lt,
                                               sub_layout = QHBoxLayout(),
                                               widget = QComboBox(),
                                               label_txt = "color: ",
                                               widget_contents = common_vis_params["color"],
                                               set_widgetCurrentItem = str(self.vis_dict["d_color"]))

        self.dislacement_lt.addStretch()

        # sekcja pól (f_)
        self.f_scale = DialogTools.makeLayout1(parent_lt = self.field_lt,
                                               sub_layout = QHBoxLayout(),
                                               widget = QLineEdit(),
                                               label_txt = "scale: ",
                                               set_widgetCurrentItem = str(self.vis_dict["f_scale"]))

        self.f_line_thickness = DialogTools.makeLayout1(parent_lt = self.field_lt,
                                                        sub_layout = QHBoxLayout(),
                                                        widget = QComboBox(),
                                                        label_txt = "line thickness: ",
                                                        widget_contents = common_vis_params["linewidth"],
                                                        set_widgetCurrentItem = str(self.vis_dict["f_line_thickness"]))

        self.f_centerline_style = DialogTools.makeLayout1(parent_lt = self.field_lt,
                                                          sub_layout = QHBoxLayout(),
                                                          widget = QComboBox(),
                                                          label_txt = "centerline style: ",
                                                          widget_contents = common_vis_params["linestyle"],
                                                          set_widgetCurrentItem = str(self.vis_dict["f_centerline_style"]))

        self.f_centerline_transparency = DialogTools.makeLayout1(parent_lt = self.field_lt,
                                                                 sub_layout = QHBoxLayout(),
                                                                 widget = QComboBox(),
                                                                 label_txt = "centerline transparency: ",
                                                                 widget_contents = common_vis_params["transparency"],
                                                                 set_widgetCurrentItem = str(self.vis_dict["f_centerline_transparency"]))

        self.f_centerline_color = DialogTools.makeLayout1(parent_lt = self.field_lt,
                                                          sub_layout = QHBoxLayout(),
                                                          widget = QComboBox(),
                                                          label_txt = "centerline color: ",
                                                          widget_contents = common_vis_params["color"],
                                                          set_widgetCurrentItem = str(self.vis_dict["f_centerline_color"]))

        self.f_transparency = DialogTools.makeLayout1(parent_lt = self.field_lt,
                                                      sub_layout = QHBoxLayout(),
                                                      widget = QComboBox(),
                                                      label_txt = "transparency: ",
                                                      widget_contents = common_vis_params["transparency"],
                                                      set_widgetCurrentItem = str(self.vis_dict["f_transparency"]))

        self.f_linestyle = DialogTools.makeLayout1(parent_lt = self.field_lt,
                                                   sub_layout = QHBoxLayout(),
                                                   widget = QComboBox(),
                                                   label_txt = "linestyle: ",
                                                   widget_contents = common_vis_params["linestyle"],
                                                   set_widgetCurrentItem = str(self.vis_dict["f_linestyle"]))

        self.f_color = DialogTools.makeLayout1(parent_lt = self.field_lt,
                                               sub_layout = QHBoxLayout(),
                                               widget = QComboBox(),
                                               label_txt = "color: ",
                                               widget_contents = common_vis_params["color"],
                                               set_widgetCurrentItem = str(self.vis_dict["f_color"]))

        self.f_infill_transparency = DialogTools.makeLayout1(parent_lt = self.field_lt,
                                                             sub_layout = QHBoxLayout(),
                                                             widget = QComboBox(),
                                                             label_txt = "infill transparency: ",
                                                             widget_contents = common_vis_params["transparency"],
                                                             set_widgetCurrentItem = str(self.vis_dict["f_infill_transparency"]))

        # sekcja ogólna (common)

        colormap_lt = QHBoxLayout()
        self.colormap = DialogTools.makeLayout2(parent_lt = self.common_lt,
                                                sub_layout = colormap_lt,
                                                widget = QCheckBox(),
                                                label_txt = "colormap: ",
                                                add_stretch = False)
        self.colormap.setChecked(bool(self.vis_dict["colormap"]))
        open_colors = QPushButton("Adjust Colormap Colors")
        colormap_lt.addWidget(open_colors)
        colormap_lt.addStretch()

        def _set_color_btn_stat():
            if self.colormap.isChecked():
                open_colors.setEnabled(True)
            else:
                open_colors.setEnabled(False)

        _set_color_btn_stat()
        open_colors.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.colormap.clicked.connect(_set_color_btn_stat)

        def _open_colors_dialog():
            dialog = ColormapColorsDialog(self, self.vis_dict)
            dialog.exec()

        open_colors.clicked.connect(_open_colors_dialog)

        scale_lt = QHBoxLayout()
        self.auto_scale = DialogTools.makeLayout2(parent_lt = self.common_lt,
                                                sub_layout = scale_lt,
                                                widget = QCheckBox(),
                                                label_txt = "auto scaling: ")
        self.auto_scale.setChecked(bool(self.vis_dict["auto_scale"]))


        self.min_scale = DialogTools.makeLayout1(parent_lt = scale_lt,
                                        sub_layout = QHBoxLayout(),
                                        widget = QLineEdit(),
                                        label_txt = "min: ",
                                        set_widgetCurrentItem = str(self.vis_dict["min"]))
        
        self.max_scale = DialogTools.makeLayout1(parent_lt = scale_lt,
                                        sub_layout = QHBoxLayout(),
                                        widget = QLineEdit(),
                                        label_txt = "max: ",
                                        set_widgetCurrentItem = str(self.vis_dict["max"]))
        def _manage_scale_lines():
            if self.auto_scale.isChecked():
                self.min_scale.setEnabled(False)
                self.max_scale.setEnabled(False)
            else:
                self.min_scale.setEnabled(True)
                self.max_scale.setEnabled(True)

        self.auto_scale.clicked.connect(_manage_scale_lines)

        _manage_scale_lines()

        self.n_samples = DialogTools.makeLayout1(parent_lt = self.common_lt,
                                                 sub_layout = QHBoxLayout(),
                                                 widget = QComboBox(),
                                                 label_txt = "n samples: ",
                                                 widget_contents = ["1", "5", "10", "15", "20", "25", "40", "50", "75", "100"],
                                                 set_widgetCurrentItem = str(self.vis_dict["n_samples"]))
        
        self.on_element = DialogTools.makeLayout2(parent_lt = self.common_lt,
                                                sub_layout = QHBoxLayout(),
                                                widget = QCheckBox(),
                                                label_txt = "on element: ")
        self.on_element.setChecked(bool(self.vis_dict["on_element"]))


        self.text_size = DialogTools.makeLayout1(parent_lt = self.common_lt,
                                                 sub_layout = QHBoxLayout(),
                                                 widget = QComboBox(),
                                                 label_txt = "text size: ",
                                                 widget_contents = common_vis_params["text_size"],
                                                 set_widgetCurrentItem = str(self.vis_dict["text_size"]))

        self.text_transparency = DialogTools.makeLayout1(parent_lt = self.common_lt,
                                                         sub_layout = QHBoxLayout(),
                                                         widget = QComboBox(),
                                                         label_txt = "text transparency: ",
                                                         widget_contents = common_vis_params["transparency"],
                                                         set_widgetCurrentItem = str(self.vis_dict["text_transparency"]))

        self.textbox_color = DialogTools.makeLayout1(parent_lt = self.common_lt,
                                                     sub_layout = QHBoxLayout(),
                                                     widget = QComboBox(),
                                                     label_txt = "textbox color: ",
                                                     widget_contents = common_vis_params["color"],
                                                     set_widgetCurrentItem = str(self.vis_dict["textbox_color"]))

        self.textbox_transparency = DialogTools.makeLayout1(parent_lt = self.common_lt,
                                                            sub_layout = QHBoxLayout(),
                                                            widget = QComboBox(),
                                                            label_txt = "textbox transparency: ",
                                                            widget_contents = common_vis_params["transparency"],
                                                            set_widgetCurrentItem = str(self.vis_dict["textbox_transparency"]))

    def apply_changes(self):
        try:
            d_scale = float(self.d_scale.text())
            f_scale = float(self.f_scale.text())
            min_scale = float(self.min_scale.text())
            max_scale = float(self.max_scale.text())
        except ValueError:
            QMessageBox.warning(self,
                                "Warning",
                                "Scale values must be float numbers.")
            return

        if min_scale > max_scale:
            QMessageBox.warning(self, "Warning", "Minimum scale must be lower than maximum")
            return

        self.vis_dict["d_scale"] = d_scale
        self.vis_dict["d_line_thickness"] = float(self.d_line_thickness.currentText())
        self.vis_dict["d_transparency"] = float(self.d_transparency.currentText())
        self.vis_dict["d_linestyle"] = self.d_linestyle.currentText()
        self.vis_dict["d_color"] = self.d_color.currentText()

        self.vis_dict["f_scale"] = f_scale
        self.vis_dict["f_line_thickness"] = float(self.f_line_thickness.currentText())
        self.vis_dict["f_centerline_style"] = self.f_centerline_style.currentText()
        self.vis_dict["f_centerline_transparency"] = float(self.f_centerline_transparency.currentText())
        self.vis_dict["f_centerline_color"] = self.f_centerline_color.currentText()
        self.vis_dict["f_transparency"] = float(self.f_transparency.currentText())
        self.vis_dict["f_linestyle"] = self.f_linestyle.currentText()
        self.vis_dict["f_color"] = self.f_color.currentText()
        self.vis_dict["f_infill_transparency"] = float(self.f_infill_transparency.currentText())

        self.vis_dict["colormap"] = self.colormap.isChecked()
        self.vis_dict["auto_scale"] = self.auto_scale.isChecked()
        self.vis_dict["min"] = min_scale
        self.vis_dict["max"] = max_scale
        self.vis_dict["n_samples"] = int(self.n_samples.currentText())
        self.vis_dict["on_element"] = self.on_element.isChecked()
        self.vis_dict["text_size"] = int(self.text_size.currentText())
        self.vis_dict["text_transparency"] = float(self.text_transparency.currentText())
        self.vis_dict["textbox_color"] = self.textbox_color.currentText()
        self.vis_dict["textbox_transparency"] = float(self.textbox_transparency.currentText())

        PostCore.manage_canvas_layers()
        self.Make_GUI()
    
    def reset_to_default(self):
        self.vis_dict = PostCore.default_solution_settings.copy()
        PostCore.manage_canvas_layers()
        self.Make_GUI()

    def close_dialog(self):
        self.accept()


class ColormapColorsDialog(QDialog):
    def __init__(self, parent: QDialog, vis_dict: dict):
        super().__init__(parent)
        self.setWindowIcon(QIcon(icon_path))
        self.setWindowTitle("Plot Settings - colormap colors")
        self.vis_dict = vis_dict

        main_lt = QVBoxLayout(self)
        self.middle_lt = QVBoxLayout()
        bottom_lt = QHBoxLayout()
        label = QLabel("Adjust Colormap Colors:")
        DialogTools.widget_font_resize(label, 14)
        main_lt.addWidget(label)
        main_lt.addWidget(DialogTools.create_separator())
        main_lt.addLayout(self.middle_lt)
        main_lt.addWidget(DialogTools.create_separator())
        main_lt.addLayout(bottom_lt)

        self.Make_GUI()

        apply_btn = QPushButton("Apply Changes")
        reset_btn = QPushButton("Reset to Default")
        close_btn = QPushButton("Close")
        bottom_lt.addWidget(apply_btn)
        bottom_lt.addWidget(reset_btn)
        bottom_lt.addWidget(close_btn)

        apply_btn.clicked.connect(self.apply_changes)
        reset_btn.clicked.connect(self.reset_to_default)
        close_btn.clicked.connect(self.close_dialog)
        
    def Make_GUI(self):
        DialogTools.clearLayout(self.middle_lt)
        COLORS = [
                "None",
                "navy",
                "blue",
                "royalblue",
                "deepskyblue",
                "cyan",
                "teal",
                "green",
                "limegreen",
                "yellow",
                "gold",
                "orange",
                "darkorange",
                "tomato",
                "red",
                "crimson",
                "purple",
            ]

        current_mid_colors = self.vis_dict["mid_colors"]

        def set_combobox_txt(widget: QComboBox, color: callable):
            try:
                current_color = color()
                DialogTools.setWidgetContents(widget = widget,
                                              textToSet = current_color)
            except Exception:
                DialogTools.setWidgetContents(widget = widget,
                                              textToSet = "None")

        def set_btn_color(widget: QPushButton, color: callable):
            try:
                current_color = color()
                if current_color == "None":
                    widget.setStyleSheet("")
                else:
                    widget.setStyleSheet(f"background-color: {current_color}")
            except Exception:
                widget.setStyleSheet("")

        def bind_color_picker(combo: QComboBox, btn: QPushButton, initial_color: callable):
            set_combobox_txt(combo, initial_color)
            set_btn_color(btn, initial_color)
            combo.currentTextChanged.connect(
                lambda text, b=btn: set_btn_color(b, lambda: text)
            )

        max_lt, self.max_color = DialogTools.makeLayout1(parent_lt = self.middle_lt,
                                                        sub_layout = QHBoxLayout(),
                                                        widget = QComboBox(),
                                                        widget_contents = COLORS,
                                                        label_txt = "Max Color: ",
                                                        add_stretch = False,
                                                        font_size = 11,
                                                        return_layout = True)
        max_color_mark = QPushButton()
        bind_color_picker(self.max_color, max_color_mark, lambda: self.vis_dict["max_color"])
        max_lt.addWidget(max_color_mark)

        mid1_lt, self.mid1_color = DialogTools.makeLayout1(parent_lt = self.middle_lt,
                                                        sub_layout = QHBoxLayout(),
                                                        widget = QComboBox(),
                                                        widget_contents = COLORS,
                                                        label_txt = "Mid Color 1: ",
                                                        add_stretch = False,
                                                        font_size = 11,
                                                        return_layout = True)
        mid1_color_mark = QPushButton()
        bind_color_picker(self.mid1_color, mid1_color_mark, lambda: current_mid_colors[0])
        mid1_lt.addWidget(mid1_color_mark)

        mid2_lt, self.mid2_color = DialogTools.makeLayout1(parent_lt = self.middle_lt,
                                                        sub_layout = QHBoxLayout(),
                                                        widget = QComboBox(),
                                                        widget_contents = COLORS,
                                                        label_txt = "Mid Color 2: ",
                                                        add_stretch = False,
                                                        font_size = 11,
                                                        return_layout = True)
        mid2_color_mark = QPushButton()
        bind_color_picker(self.mid2_color, mid2_color_mark, lambda: current_mid_colors[1])
        mid2_lt.addWidget(mid2_color_mark)

        mid3_lt, self.mid3_color = DialogTools.makeLayout1(parent_lt = self.middle_lt,
                                                        sub_layout = QHBoxLayout(),
                                                        widget = QComboBox(),
                                                        widget_contents = COLORS,
                                                        label_txt = "Mid Color 3: ",
                                                        add_stretch = False,
                                                        font_size = 11,
                                                        return_layout = True)
        mid3_color_mark = QPushButton()
        bind_color_picker(self.mid3_color, mid3_color_mark, lambda: current_mid_colors[2])
        mid3_lt.addWidget(mid3_color_mark)

        min_lt, self.min_color = DialogTools.makeLayout1(parent_lt = self.middle_lt,
                                                        sub_layout = QHBoxLayout(),
                                                        widget = QComboBox(),
                                                        widget_contents = COLORS,
                                                        label_txt = "Min Color: ",
                                                        add_stretch = False,
                                                        font_size = 11,
                                                        return_layout = True)
        min_color_mark = QPushButton()
        bind_color_picker(self.min_color, min_color_mark, lambda: self.vis_dict["min_color"])
        min_lt.addWidget(min_color_mark)

    def apply_changes(self):
        max_color = self.max_color.currentText()
        min_color = self.min_color.currentText()
        if max_color == "None" or min_color == "None":
            QMessageBox.warning(self, "Invalid color selection", "Max or Min colors cannot be 'None'")
            return
        
        color_list = []
        for combobox in [self.mid1_color, self.mid2_color, self.mid3_color]:
            box_color = combobox.currentText()
            if box_color != "None":
                color_list.append(box_color)

        self.vis_dict["max_color"] = max_color
        self.vis_dict["mid_colors"] = color_list
        self.vis_dict["min_color"] = min_color

        self.Make_GUI()

    def reset_to_default(self):
        self.vis_dict["max_color"] = PostCore.default_solution_settings["max_color"]
        self.vis_dict["mid_colors"] = PostCore.default_solution_settings["mid_colors"]
        self.vis_dict["min_color"] = PostCore.default_solution_settings["min_color"]
        self.Make_GUI()

    def close_dialog(self):
        self.accept()


# Dialog kontroli warstw:
class VisibilityDialog(QDialog):
    """
    Dialog for setting canvas layers
    """
    def __init__(self, parent: QDialog):
        super().__init__(parent)
        self.setWindowIcon(QIcon(icon_path))
        self.setWindowTitle("Visibility dialog")
        main_lt = QVBoxLayout(self)
        checks_lt = QVBoxLayout()
        bottom_lt = QHBoxLayout()
        label = QLabel("Set Layer Visibility")
        DialogTools.widget_font_resize(label, 14, False)
        main_lt.addWidget(label)
        main_lt.addWidget(DialogTools.create_separator())
        main_lt.addLayout(checks_lt)
        main_lt.addLayout(bottom_lt)

        # Ustawienie checkboxów:
        self.solution = DialogTools.makeLayout2(parent_lt = checks_lt,
                                                widget = QCheckBox(),
                                                sub_layout = QHBoxLayout(),
                                                label_txt = "Solution Fields",
                                                font_size = 11,
                                                add_stretch = True)
        self.load_mesh = DialogTools.makeLayout2(parent_lt = checks_lt,
                                                widget = QCheckBox(),
                                                sub_layout = QHBoxLayout(),
                                                label_txt = "Load mesh",
                                                font_size = 11,
                                                add_stretch = True)

        mesh_lt, self.mesh = DialogTools.makeLayout2(parent_lt = checks_lt,
                                                widget = QCheckBox(),
                                                sub_layout = QHBoxLayout(),
                                                label_txt = "Mesh",
                                                font_size = 11,
                                                add_stretch = True,
                                                return_layout = True)
        mesh_lt.addStretch()
        self.mesh_style_btn = DialogTools.makeLayout2(parent_lt = None,
                                                 sub_layout = mesh_lt,
                                                 widget = QPushButton(),
                                                 label_txt = "Mesh Theme:",
                                                 font_size = 11)
        self.mesh_style_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.mesh_style_btn.setEnabled(False)
        if LayerVisibility["classic"]:
            self.mesh_style_btn.setText("classic")
        if LayerVisibility["simple"]:
            self.mesh_style_btn.setText("simple")
        if LayerVisibility["mesh"]:
            self.mesh.setChecked(True)
            self.mesh_style_btn.setEnabled(True)
        if LayerVisibility["load_mesh"]:
            self.load_mesh.setChecked(True)
        if LayerVisibility["solution"]:
            self.solution.setChecked(True)

        apply_btn = QPushButton("Apply Canges")
        close_btn = QPushButton("Close")
        apply_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        close_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        DialogTools.layout_assembley1(content_list = [apply_btn, close_btn],
                                      local_lt = bottom_lt,
                                      streach_centering = True,
                                      return_contents = False,
                                      return_lt = False,
                                      parent_lt = None)

        def _manage_style_btn_status():
            if self.mesh.isChecked():
                if self.mesh_style_btn.isEnabled():
                    if self.mesh_style_btn.text() == "simple":
                        self.mesh_style_btn.setText("classic")
                    elif self.mesh_style_btn.text() == "classic":
                        self.mesh_style_btn.setText("simple")
                self.mesh_style_btn.setEnabled(True)
            else:
                self.mesh_style_btn.setEnabled(False)

        self.mesh.clicked.connect(_manage_style_btn_status)
        self.mesh_style_btn.clicked.connect(_manage_style_btn_status)

        apply_btn.clicked.connect(self.apply_changes)
        close_btn.clicked.connect(self.close_dialog)


    def apply_changes(self):
        global LayerVisibility
        def _theme_bool(theme_txt: str) -> bool:
            if self.mesh_style_btn.text() == theme_txt:
                return True
            else:
                return False
        LayerVisibility = {
            "solution": self.solution.isChecked(),
            "load_mesh": self.load_mesh.isChecked(),
            "mesh": self.mesh.isChecked(),
            "classic": _theme_bool("classic"),
            "simple": _theme_bool("simple")
        }

        PostCore.manage_canvas_layers()


    def close_dialog(self):
        self.accept()
        

RECONSTRUCT_METHODS = {
    "solveReconstruction": {}
}

_PRIMARY_BTN_STYLE = """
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
"""

_TERMINATE_BTN_STYLE = """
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
"""

_CLOSE_BTN_STYLE = """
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
"""


class ReconstructDialog(QDialog):
    def __init__(self, Smsh: dict, local_dict: dict, icon_path: str | None = None):
        """
        Dialog initiating solution reconstruction on global `Smsh_dict`.

        Args:
            local_dict (dict): SymPy local symbol mapping (e.g. sympy_LOCAL).
            icon_path (str | None): Optional path to window icon.
        """
        super().__init__()
        self.local_dict = local_dict
        self.Smsh_dict = Smsh
        self.setWindowTitle("Solution Reconstruction")
        self.setMinimumSize(600, 420)
        self.setModal(False)
        if icon_path:
            self.setWindowIcon(QIcon(icon_path))

        # Stan wątku i przycisków:
        self.watek = None
        self.przechwytywacz = None
        self._terminated = False
        self.reset_btn = None

        # Główne layouty:
        self.main_lt = QVBoxLayout(self)
        self.config_lt = QVBoxLayout()
        self.middle_lt = QHBoxLayout()
        self.bottom_lt = QHBoxLayout()

        # Sekcja konfiguracji (jedyna opcja: verbose_logs):
        config_label = DialogTools.widget_font_resize(
            widget=QLabel("Reconstruction configuration:"),
            font_size=13,
            centering=False,
        )
        self.config_lt.addWidget(config_label)

        verbose_lt, self.verbose_log_check= DialogTools.makeLayout2(
            parent_lt=self.config_lt,
            widget=QCheckBox(),
            sub_layout=QHBoxLayout(),
            label_txt="Verbose logging",
            add_stretch=True,
            font_size=10,
            return_widget=True,
            return_layout=True,
        )
        verbose_lt.addStretch()
        self.float_solving_check = DialogTools.makeLayout2(
            parent_lt=verbose_lt,
            widget=QCheckBox(),
            sub_layout=QHBoxLayout(),
            label_txt="Conduct computations in float",
            add_stretch=True,
            font_size=10,
            return_widget=True,
            return_layout=False,
        )
        verbose_lt.addStretch()
        self.config_lt.addWidget(DialogTools.create_separator())

        # Sekcja środkowa (nagłówek logów + Start / Terminate):
        log_label = DialogTools.widget_font_resize(QLabel("Reconstruction logs:"), 12, True)

        self.start_btn = QPushButton("Run Reconstruction")
        self.start_btn.setDefault(False)
        self.start_btn.setStyleSheet(_PRIMARY_BTN_STYLE)

        self.terminate_btn = QPushButton("Terminate")
        self.terminate_btn.setDefault(False)
        self.terminate_btn.setStyleSheet(_TERMINATE_BTN_STYLE)
        self.terminate_btn.hide()

        self.middle_lt.addWidget(log_label)
        self.middle_lt.addWidget(self.start_btn)
        self.middle_lt.addWidget(self.terminate_btn)

        # Okno logów:
        self.log_output = QPlainTextEdit()
        self.log_output.setMinimumSize(575, 270)
        self.log_output.setReadOnly(True)

        # Dolna sekcja (Close):
        self.close_btn = QPushButton("Close")
        self.close_btn.setDefault(False)
        self.close_btn.setStyleSheet(_CLOSE_BTN_STYLE)
        self.bottom_lt.addStretch()
        self.bottom_lt.addWidget(self.close_btn)

        # Złożenie głównego layoutu:
        self.main_lt.addLayout(self.config_lt)
        self.main_lt.addLayout(self.middle_lt)
        self.main_lt.addWidget(self.log_output)
        self.main_lt.addLayout(self.bottom_lt)

        # Sygnały:
        self.start_btn.clicked.connect(self.start_reconstruction)
        self.terminate_btn.clicked.connect(self.terminate_reconstruction)
        self.close_btn.clicked.connect(self.close)

    def start_reconstruction(self):
        global Smsh_dict
        self._terminated = False

        class_args = {
            "solution_mesh": self.Smsh_dict,
            "local_dict": self.local_dict,
            "verbose_logs": self.verbose_log_check.isChecked(),
            "float_solving": self.float_solving_check.isChecked()
        }

        self.przechwytywacz = SignalStdout()
        self.przechwytywacz.nowy_tekst.connect(self.add_log_txt)

        self.watek = ThreadInitiate(
            flow=self.przechwytywacz,
            class_to_capture=SolutionReconstruct,
            class_args=class_args,
            class_methods=RECONSTRUCT_METHODS,
        )
        self.watek.finished.connect(self.recompose_after_reconstruction)
        self.watek.start()

        self.verbose_log_check.setEnabled(False)
        self.float_solving_check.setEnabled(False)
        self.close_btn.setEnabled(False)
        self.start_btn.hide()
        self.terminate_btn.show()

    def terminate_reconstruction(self):
        self._terminated = True

        if self.watek is not None and self.watek.isRunning():
            try:
                self.watek.finished.disconnect(self.recompose_after_reconstruction)
            except (TypeError, RuntimeError):
                pass

            self.watek.terminate()
            self.watek.wait()
            # Przywrócenie stdout, bo terminate() pomija blok finally w ThreadInitiate:
            sys.stdout = sys.__stdout__

        if self.przechwytywacz is not None:
            try:
                self.przechwytywacz.nowy_tekst.disconnect(self.add_log_txt)
            except (TypeError, RuntimeError):
                pass

        QMessageBox.warning(
            self,
            "Reconstruction Terminated",
            "Reconstruction operation has been terminated.",
        )
        self.reset_state()

    def reset_state(self):
        self.verbose_log_check.setEnabled(True)
        self.float_solving_check.setEnabled(True)
        self.close_btn.setEnabled(True)

        if self.reset_btn is not None:
            self.middle_lt.removeWidget(self.reset_btn)
            self.reset_btn.deleteLater()
            self.reset_btn = None

        self.terminate_btn.hide()
        self.start_btn.show()
        self.start_btn.setEnabled(True)

        self.log_output.clear()
        self.watek = None
        self.przechwytywacz = None
        self._terminated = False

    def add_log_txt(self, tekst: str):
        self.log_output.insertPlainText(tekst)
        self.log_output.ensureCursorVisible()

    def recompose_after_reconstruction(self):
        if self._terminated:
            return

        if self.przechwytywacz is not None:
            try:
                self.przechwytywacz.nowy_tekst.disconnect(self.add_log_txt)
            except (TypeError, RuntimeError):
                pass

        self.close_btn.setEnabled(True)
        self.terminate_btn.hide()

        if self.reset_btn is None:
            self.reset_btn = QPushButton("Reset")
            self.reset_btn.setDefault(False)
            self.reset_btn.setStyleSheet(_PRIMARY_BTN_STYLE)
            self.reset_btn.clicked.connect(self.reset_state)
            self.middle_lt.addWidget(self.reset_btn)

        QMessageBox.information(
            self,
            "Reconstruction Finished",
            "Solution reconstruction has finished.",
        )

    def closeEvent(self, event):
        # Blokuje również przycisk "X" okna w trakcie liczenia:
        if self.watek is not None and self.watek.isRunning():
            event.ignore()
            return
        super().closeEvent(event)

# Dialogi post processora
# ==============================================


# Klasa silnika post processora
class PostCoreEngine:
    """
    Contains drawing functions for post processor
    """
    def __init__(self):
        node_disp_float = Smsh_dict.get("node_displacement_float", {})
        node_coords_float = Smsh_dict.get("node_coordinates_float", {})
        if node_disp_float:
            self.node_disp_float = {int(k) if k.isdigit() else k: v for k, v in node_disp_float.items()}
        else:
            self.node_disp_float = {}

        if node_coords_float:
            self.node_coords_float = {int(k) if k.isdigit() else k: v for k, v in node_coords_float.items()}
        else:
            self.node_coords_float = {}

        self.drawn_obj_dict = {"nodal": {}, "elemental": {}}
        self.solution_v_settings = Smsh_dict.get("solution_v_settings", {})
        self.colorbar = None
        self.cmap = None
        self.norm = None
        self._active_solution_key = None
        self.cax = None
        self.saving_directory = None

        # grupy elemenów:
        self.element_group_map = {
            "Spring": "spring",
            "Spring_2D": "spring",
            "2N2DOF_Bar": "bar",
            "2N4DOF_Truss": "bar",
            "2N4DOF_EB": "beam",
            "2N6DOF_EB_Q": "beam",
            "2N4DOF_T_FI": "beam",
            "2N4DOF_T_RI": "beam",
            "2N4DOF_T_EX": "beam",
            "2N6DOF_EB": "frame",
            "2N8DOF_EB_Q": "frame",
            "2N6DOF_T_FI": "frame",
            "2N6DOF_T_RI": "frame",
            "2N6DOF_T_EX": "frame",
        }

        # konfig rysowania
        self.drawing_config = {
            # =========================================================================
            # BASIC
            # =========================================================================
            "basic_full_displacement_func": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_spline("basic_w_displacement_func", e_id),
                    "color_pts": lambda e_id: self._add_fields_full_disp(
                        self._get_func_pts("basic_w_displacement_func", self.solution_v_settings["n_samples"], e_id),
                        self._get_func_pts("basic_u_displacement_func", self.solution_v_settings["n_samples"], e_id),
                        "basic_full_displacement_func",
                        e_id
                    ),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_spline("basic_w_displacement_func", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_w_displacement_func", self.solution_v_settings["n_samples"], e_id),
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line("basic_u_displacement_func", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_u_displacement_func", self.solution_v_settings["n_samples"], e_id),
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line("basic_u_displacement_func", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_u_displacement_func", self.solution_v_settings["n_samples"], e_id),
                },
            },
            "basic_u_displacement_func": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_line("basic_u_displacement_func", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_u_displacement_func", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line("basic_u_displacement_func", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_u_displacement_func", self.solution_v_settings["n_samples"], e_id),
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line("basic_u_displacement_func", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_u_displacement_func", self.solution_v_settings["n_samples"], e_id),
                },
            },
            "basic_w_displacement_func": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_spline("basic_w_displacement_func", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_w_displacement_func", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_spline("basic_w_displacement_func", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_w_displacement_func", self.solution_v_settings["n_samples"], e_id),
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
            },
            "basic_N_distribution": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_field("basic_N_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_N_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_field("basic_N_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_N_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_field("basic_N_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_N_distribution", self.solution_v_settings["n_samples"], e_id),
                },
            },
            "basic_M_distribution": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_field("basic_M_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_M_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_field("basic_M_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_M_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
            },
            "basic_V_distribution": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_field("basic_V_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_V_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_field("basic_V_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_V_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
            },
            "basic_max_normal_stress_distribution": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_field("basic_max_normal_stress_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_max_normal_stress_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_field("basic_max_normal_stress_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_max_normal_stress_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
            },
            "basic_max_bending_normal_stress_distribution": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_field("basic_max_bending_normal_stress_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_max_bending_normal_stress_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_field("basic_max_bending_normal_stress_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_max_bending_normal_stress_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
            },
            "basic_max_combined_normal_stress_distribution": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_field("basic_max_combined_normal_stress_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_max_combined_normal_stress_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
            },
            "basic_max_shear_stress_distribution": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_field("basic_max_shear_stress_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_max_shear_stress_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_field("basic_max_shear_stress_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_max_shear_stress_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
            },
            "basic_huber_stress_distribution": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_field("basic_huber_stress_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("basic_huber_stress_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
            },

            # =========================================================================
            # ADVANCED
            # =========================================================================
            "advanced_full_displacement_func": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_spline("advanced_w_displacement_func", e_id),
                    "color_pts": lambda e_id: self._add_fields_full_disp(
                        self._get_func_pts("advanced_w_displacement_func", self.solution_v_settings["n_samples"], e_id),
                        self._get_func_pts("advanced_u_displacement_func", self.solution_v_settings["n_samples"], e_id),
                        "advanced_full_displacement_func",
                        e_id
                    ),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_spline("advanced_w_displacement_func", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_w_displacement_func", self.solution_v_settings["n_samples"], e_id),
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line("advanced_u_displacement_func", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_u_displacement_func", self.solution_v_settings["n_samples"], e_id),
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line("advanced_u_displacement_func", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_u_displacement_func", self.solution_v_settings["n_samples"], e_id),
                },
            },
            "advanced_u_displacement_func": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_line("advanced_u_displacement_func", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_u_displacement_func", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line("advanced_u_displacement_func", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_u_displacement_func", self.solution_v_settings["n_samples"], e_id),
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line("advanced_u_displacement_func", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_u_displacement_func", self.solution_v_settings["n_samples"], e_id),
                },
            },
            "advanced_w_displacement_func": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_spline("advanced_w_displacement_func", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_w_displacement_func", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_spline("advanced_w_displacement_func", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_w_displacement_func", self.solution_v_settings["n_samples"], e_id),
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
            },
            "advanced_N_distribution": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_field("advanced_N_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_N_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_field("advanced_N_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_N_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_field("advanced_N_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_N_distribution", self.solution_v_settings["n_samples"], e_id),
                },
            },
            "advanced_M_distribution": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_field("advanced_M_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_M_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_field("advanced_M_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_M_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
            },
            "advanced_V_distribution": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_field("advanced_V_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_V_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_field("advanced_V_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_V_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
            },
            "advanced_max_normal_stress_distribution": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_field("advanced_max_normal_stress_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_max_normal_stress_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_field("advanced_max_normal_stress_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_max_normal_stress_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
            },
            "advanced_max_bending_normal_stress_distribution": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_field("advanced_max_bending_normal_stress_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_max_bending_normal_stress_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_field("advanced_max_bending_normal_stress_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_max_bending_normal_stress_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
            },
            "advanced_max_combined_normal_stress_distribution": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_field("advanced_max_combined_normal_stress_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_max_combined_normal_stress_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
            },
            "advanced_max_shear_stress_distribution": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_field("advanced_max_shear_stress_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_max_shear_stress_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_field("advanced_max_shear_stress_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_max_shear_stress_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
            },
            "advanced_huber_stress_distribution": {
                "frame": {
                    "drawing_func": lambda e_id: self.draw_field("advanced_huber_stress_distribution", e_id),
                    "color_pts": lambda e_id: self._get_func_pts("advanced_huber_stress_distribution", self.solution_v_settings["n_samples"], e_id),
                },
                "beam": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "bar": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
                "spring": {
                    "drawing_func": lambda e_id: self.draw_line(None, e_id),
                    "color_pts": None,
                },
            },
        }
        
        # domyślny słownik ustawień:
        self.default_solution_settings = {
            "d_line_thickness": 4.0,
            "d_transparency": 1.0,
            "d_linestyle": "-",
            "d_scale": 1000,
            "d_color": "gray",
            "n_samples": 25,
            "f_line_thickness": 1.5,
            "f_centerline_style": ":",
            "f_centerline_transparency": 1.0,
            "f_centerline_color": "gray",
            "f_transparency": 1.0,
            "f_linestyle": "-",
            "f_scale": 2000,
            "f_color": "gray",
            "f_infill_transparency": 0.6,
            "on_element": False,
            "colormap": True,
            "auto_scale": True,
            "min": 0,
            "max": 0,
            "min_color": "blue",
            "max_color": "red",
            "mid_colors": ["cyan", "green", "yellow"],
            "text_size": 6,
            "text_transparency": 1.0,
            "textbox_color": "white",
            "textbox_transparency": 0.75,
        }

    # inicializacja słowników węzłowych:
    def init_post_core(self) -> bool:
        """
        Initiates date for PostCoreEngine, returns bool which signalises if
        the procedure went okay.
        """
        # inicjacja słowników
        try:
            if not self.node_disp_float:
                if Smsh_dict["solution_summary"]["mesh_type"] == "Generalized_Coordinate_Framing":
                    for n_id, n_dict in Smsh_dict["nodes_post"].items():
                        displacement = n_dict["displacement"]
                        self.node_disp_float[int(n_id)] = {"X": float(sp.sympify(displacement["X"]).evalf()), 
                                                "Z":float(sp.sympify(displacement["Z"]).evalf())}
                elif Smsh_dict["solution_summary"]["mesh_type"] == "Parallel_Beam_Approach":
                    for n_id, n_dict in Smsh_dict["nodes_post"].items():
                        displacement = n_dict["displacement"]
                        self.node_disp_float[int(n_id)] = {"X": 0.0, 
                                                "Z":float(sp.sympify(displacement["Z"]).evalf())}
                else:
                    raise ValueError("Inproper solution file dictonary layout")
                Smsh_dict["node_displacement_float"] = self.node_disp_float

            # tworzenie gotowych koordynat we float:
            if not self.node_coords_float:
                for n_id in canvas.nodes.keys():
                    x, z, no_coords_flag = canvas.get_node_coordinates(n_id, MessageBox = False)
                    self.node_coords_float[int(n_id)] = {"X": x, "Z": z}
                Smsh_dict["node_coordinates_float"] = self.node_coords_float
            if not self.solution_v_settings:
                self.solution_v_settings = copy.deepcopy(self.default_solution_settings)

            self.get_displacement_length_theta(scale = self.solution_v_settings["d_scale"])
            return True
        except Exception as e:
            QMessageBox.critical(canvas, "Solution file import error",
                                 "Could not extract solution (_Smsh.json) data.\n"
                                 f"Reason:\n{e}")
            return False

    # funkcja zarządzająca rysowaniem obiektów:
    def manage_canvas_layers(self):
        global current_solution_func
        self.remove_colorbar()
        canvas.clear_mesh()
        canvas.canvas_settings()
        print("Drawing:")
        if LayerVisibility["mesh"]:
            if LayerVisibility["classic"]:
                canvas.draw_mesh(Raport_dialog = False)
                print("- classic mesh")
            elif LayerVisibility["simple"]:
                canvas.draw_simple_mesh()
                print(" - simple mesh")
        if LayerVisibility["load_mesh"]:
            LoadsCore.draw_load_mesh()
            print(" - load mesh")
        if LayerVisibility["solution"]:
            self.plot_solution(solution_key = current_solution_func)
            print(" - solution")

        canvas.draw()
            
    # zapisanie:
    def save_Smsh(self):
        try:
            Smsh_dict.update({
                "node_displacement_float": self.node_disp_float,
                "node_coordinates_float": self.node_coords_float,
                "solution_v_settings": self.solution_v_settings,
                "LayerVisibility": LayerVisibility,
                "current_solution_func": current_solution_func
            })
            with open(self.saving_directory, "w", encoding="utf-8") as f:
                json.dump(Smsh_dict, f, indent=4, ensure_ascii=False)
            QMessageBox.information(canvas, "Information", "Solution saved at:\n"
                                    f"{self.saving_directory}")
        except Exception as e:
            QMessageBox.critical(canvas, "Saving error", "Could not save solution, reason:\n"
                                 f"{e}")

    # funkcja wyznaczająca odpowiednią długość elementu oraz kąt theta dla skali przemieszczeń:
    def get_displacement_length_theta(self, scale: float):
        for e_id, e_dict in canvas.elements.items():
            n1_id = e_dict["node_1_id"]
            n2_id = e_dict["node_2_id"]
            node_1_cords = self.node_coords_float[n1_id]
            node_1_disp = self.node_disp_float[n1_id]
            node_2_cords = self.node_coords_float[n2_id]
            node_2_disp = self.node_disp_float[n2_id]
            dx = (node_2_cords["X"] + scale * node_2_disp["X"]) - (node_1_cords["X"] + scale * node_1_disp["X"])
            dz = (node_2_cords["Z"] + scale * node_2_disp["Z"]) - (node_1_cords["Z"] + scale * node_1_disp["Z"])

            length = np.hypot(dz, dx)
            theta = np.arctan2(dz, dx)
            Smsh_dict["elements_post"][str(e_id)]["length_canvas"] = length
            Smsh_dict["elements_post"][str(e_id)]["theta_canvas"] = theta

    @staticmethod
    def _fits_in_float64(expr) -> bool:
        """
        Sprawdza, czy wszystkie stałe liczbowe w wyrażeniu mieszczą się bezpiecznie w float64.
        """
        for num in expr.atoms(sp.Number):
            if num == 0:
                continue
            try:
                val = abs(float(num))
            except OverflowError:
                return False
            if not (1e-250 < val < 1e250):
                return False
        return True

    # funkcja wyznaczająca listę wartości dla danego rozkładu:
    def _get_func_pts(self, func_key: str, res_pts: int, e_id: str | int) -> list:
        """
        converts field functions to list
        """
        post_dict = Smsh_dict["elements_post"][str(e_id)]
        cache = post_dict.setdefault("post_calc_list", {})

        # zwracanie jeśli już jest obliczone
        if func_key in cache and len(cache[func_key]) == res_pts:
            return cache[func_key]

        prefix = func_key.split("_")[0]
        if prefix == "basic":
            dict_key = "basic_post_calcs"
        elif prefix == "advanced":
            dict_key = "advanced_post_calcs"
        else:
            raise ValueError(f"Unknown field function: '{func_key}'")

        field_func = sp.sympify(post_dict[dict_key][func_key], locals = sympy_LOCAL).evalf()
        points = np.linspace(0.0, 1.0, res_pts)

        # Szybka ścieżka: NumPy (float64)
        etas = None
        if self._fits_in_float64(field_func):
            try:
                func_np = sp.lambdify("xi", field_func, modules = "numpy")
                with np.errstate(over = "raise", invalid = "raise", divide = "raise"):
                    raw_etas = np.asarray(func_np(points), dtype = float)
                    etas = np.broadcast_to(raw_etas, points.shape)
                if not np.all(np.isfinite(etas)):
                    etas = None
            except (OverflowError, FloatingPointError, TypeError, ValueError):
                etas = None

        # Fallback: dowolna precyzja SymPy/mpmath (dla bardzo dużych/małych współczynników)
        if etas is None:
            xi_sym = next((s for s in field_func.free_symbols if s.name == "xi"), None)
            if xi_sym is None:
                val = float(sp.re(field_func.evalf(15)))
                etas = np.full(points.shape, val, dtype = float)
            else:
                etas = np.array(
                    [float(sp.re(field_func.evalf(15, subs = {xi_sym: float(t)}))) for t in points],
                    dtype = float
                )

        cache[func_key] = [{"xi": float(x), "eta": float(e)} for x, e in zip(points, etas)]
        return cache[func_key]

    # skalowanie funkcji:
    def get_scaled_func(self, func_pts: list, scale_fac_xi, scale_fac_eta) -> list:
        """
        returns list of scaled field points
        """
        scaled_list = []
        for point in func_pts:
            scaled_list.append({"x_loc": point["xi"] * scale_fac_xi, "z_loc": point["eta"] * scale_fac_eta})

        return scaled_list

    # sumowanie rozkładów (de facto tylko dla full_displacement):
    def _add_fields_full_disp(self, func_pts_1: list, func_pts_2: list, func_key: str, e_id: int) -> list:
        elem_post = Smsh_dict["elements_post"][str(e_id)]
        post_calcs = elem_post.setdefault("post_calc_list", {})

        if func_key in post_calcs and len(post_calcs[func_key]) == self.solution_v_settings["n_samples"]:
            return post_calcs[func_key]

        summed_pts = []
        for pts_1, pts_2 in zip(func_pts_1, func_pts_2):
            summed_val = float(np.hypot(pts_1["eta"], pts_2["eta"]))
            summed_pts.append({"xi": pts_1["xi"], "eta": summed_val})

        post_calcs[func_key] = summed_pts
        return summed_pts


    # rysowanie węzłów:
    def draw_displaced_node(self, n_id: int, scale: float, return_node_coords: bool = False):

        coords = self.node_coords_float[n_id]
        disp = self.node_disp_float[n_id]
        x = coords["X"] + disp["X"] * scale
        z = coords["Z"] + disp["Z"] * scale
        if return_node_coords:
            return x, z
        
        if n_id in self.drawn_obj_dict["nodal"]:
            canvas.remove_visualOBJ(self.drawn_obj_dict["nodal"][n_id])
            
        marker = canvas.axes.plot(x, z, marker = canvas.load_mesh_default_visual_settings["node_marker"][canvas.map_node_constraints(n_id, MessageBox = False, log = False)],
                                color = canvas.load_mesh_default_visual_settings["simplified_mesh_color"],
                                markersize = canvas.load_mesh_default_visual_settings["simplified_node_size"],
                                alpha = canvas.load_mesh_default_visual_settings["simplified_mesh_transparency"],
                                linestyle = 'None')
        drawn_dict = {"marker": marker}
        if canvas.load_mesh_default_visual_settings["draw_labels"] == "Show":
            if canvas.load_mesh_default_visual_settings["simplified_mesh_transparency"] + 0.2 < 1:
                transparency = canvas.load_mesh_default_visual_settings["simplified_mesh_transparency"] + 0.2
            else:
                transparency = canvas.load_mesh_default_visual_settings["simplified_mesh_transparency"]

            label = canvas.axes.text(x, z, f"n_{n_id}",
                                color = canvas.load_mesh_default_visual_settings["simplified_mesh_color"],
                                fontsize = canvas.load_mesh_default_visual_settings["simplified_label_size"],
                                alpha = canvas.load_mesh_default_visual_settings["simplified_mesh_transparency"],
                                bbox = dict(
                                        boxstyle = 'round,pad=0.15',
                                        fc = 'white',
                                        ec = 'none',
                                        alpha = transparency))
            drawn_dict.update({"label": label})

        self.drawn_obj_dict["nodal"][n_id] = drawn_dict


    def draw_nodes(self, scale: float):
        for n_id in self.node_disp_float.keys():
            self.draw_displaced_node(n_id, scale = scale)

        canvas.draw()

    # ====================================
    # Pomocnicze: skala kolorów i etykiety
    # ====================================
    def remove_colorbar(self):
        """
        Bezpiecznie usuwa pasek kolorów i jego oś z figury matplotlib.
        """
        fig = canvas.axes.figure
        if self.colorbar is not None:
            try:
                self.colorbar.remove()
            except Exception as e:
                print(f"Could not remove colorbar:\n{e}")
            finally:
                self.colorbar = None

        if getattr(self, "cax", None) is not None:
            try:
                if self.cax in fig.axes:
                    fig.delaxes(self.cax)
            except Exception as e:
                print(f"Could not remove colorbar axes:\n{e}")
            finally:
                self.cax = None

    def colormap_func(
        self,
        solution_key: str,
        min_color: str | None = None,
        max_color: str | None = None,
        mid_colors: tuple | list | None = None,
    ):
        """
        Tworzy mapę kolorów (cmap), normalizację (norm) oraz pasek kolorów (colorbar)
        na osobnej osi cax dla podanego solution_key. Zwraca (cmap, norm) lub (None, None).
        """
        self.remove_colorbar()
        self.cmap = None
        self.norm = None

        v_set = self.solution_v_settings
        if not v_set.get("colormap", False):
            return None, None

        # Sprawdzenie czy którykolwiek element ma zdefiniowane color_pts
        config_for_sol = self.drawing_config.get(solution_key, {})
        all_vals = []
        has_colorable_element = False

        for e_id in canvas.elements.keys():
            e_type = Smsh_dict["elements_post"][str(e_id)]["type"]
            e_group = self.element_group_map[e_type]
            color_func = config_for_sol.get(e_group, {}).get("color_pts", None)

            if color_func is not None:
                has_colorable_element = True
                if v_set.get("auto_scale", True):
                    pts = color_func(e_id)
                    all_vals.extend([float(pt["eta"]) for pt in pts])

        if not has_colorable_element:
            return None, None

        # Ustalenie zakresu min / max
        if v_set.get("auto_scale", True):
            if not all_vals:
                return None, None
            vmin = float(min(all_vals))
            vmax = float(max(all_vals))
            v_set["min"] = vmin
            v_set["max"] = vmax
        else:
            vmin = float(v_set["min"])
            vmax = float(v_set["max"])
            if vmin > vmax:
                vmin, vmax = vmax, vmin

        # Pobranie kolorów ze słownika, jeśli nie nadpisano ich w argumencie
        if min_color is None:
            min_color = v_set.get("min_color", "blue")
        if max_color is None:
            max_color = v_set.get("max_color", "red")
        if mid_colors is None:
            mid_colors = v_set.get("mid_colors", ["cyan", "green", "yellow"])

        # Budowa gradientu: min -> kolory pośrednie -> max
        color_list = [min_color, *mid_colors, max_color] if mid_colors else [min_color, max_color]

        self.cmap = LinearSegmentedColormap.from_list("post_cmap", color_list)

        # Zabezpieczenie dla stałej wartości na całej konstrukcji (vmin == vmax)
        if np.isclose(vmin, vmax):
            delta = abs(vmin) * 0.05 if vmin != 0 else 1.0
            self.norm = Normalize(vmin = vmin - delta, vmax = vmax + delta)
            ticks = [vmin]
        else:
            self.norm = Normalize(vmin = vmin, vmax = vmax)
            ticks = None

        # Stały margines po prawej i osobna oś dla paska (nie kurczy canvas.axes)
        fig = canvas.axes.figure
        fig.subplots_adjust(right = 0.80)
        self.cax = fig.add_axes([0.85, 0.15, 0.02, 0.68])

        sm = ScalarMappable(cmap = self.cmap, norm = self.norm)
        sm.set_array([])
        self.colorbar = fig.colorbar(sm, cax = self.cax)

        if ticks is not None:
            self.colorbar.set_ticks(ticks)

        self.colorbar.ax.tick_params(labelsize = v_set["text_size"])
        self.colorbar.ax.set_title(
            f"{solution_key}\nmin: {vmin:.4g}\nmax: {vmax:.4g}",
            fontsize = v_set["text_size"],
            pad = 20
        )

        return self.cmap, self.norm

    def _get_element_color_values(self, e_id: int) -> np.ndarray | None:
        """
        Zwraca tablicę wartości 'eta' do kolorowania elementu lub None,
        jeśli kolorowanie jest wyłączone / niedostępne dla tego elementu.
        """
        v_set = self.solution_v_settings
        if not v_set.get("colormap", False) or self.cmap is None or self.norm is None:
            return None

        e_type = Smsh_dict["elements_post"][str(e_id)]["type"]
        e_group = self.element_group_map[e_type]
        color_func = self.drawing_config.get(self._active_solution_key, {}).get(e_group, {}).get("color_pts", None)

        if color_func is None:
            return None

        pts = color_func(e_id)
        return np.array([float(pt["eta"]) for pt in pts], dtype = float)

    def _draw_gradient_line(self, x_pts: np.ndarray, z_pts: np.ndarray, color_vals: np.ndarray,
                            linewidth: float, linestyle: str, alpha: float) -> LineCollection:
        """
        Rysuje linię łamaną pokolorowaną gradientem przez LineCollection.
        """
        points = np.column_stack([x_pts, z_pts]).reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis = 1)
        seg_vals = 0.5 * (color_vals[:-1] + color_vals[1:])

        lc = LineCollection(
            segments,
            cmap = self.cmap,
            norm = self.norm,
            linewidths = linewidth,
            linestyles = linestyle,
            alpha = alpha
        )
        lc.set_array(seg_vals)
        canvas.axes.add_collection(lc)
        return lc

    def _draw_element_label(self, x_txt: float, z_txt: float, text: str, theta: float):
        """
        Rysuje etykietę tekstową na elemencie w stylu draw_element_load.
        """
        v_set = self.solution_v_settings
        return canvas.axes.text(
            x_txt, z_txt, text,
            color = "black",
            ha = 'center',
            va = 'center',
            rotation = np.rad2deg(theta),
            rotation_mode = "anchor",
            fontsize = v_set["text_size"],
            alpha = v_set["text_transparency"],
            bbox = dict(
                boxstyle = 'round,pad=0.15',
                fc = v_set["textbox_color"],
                ec = 'none',
                alpha = v_set["textbox_transparency"]
            )
        )

    def _draw_corrupt_element(self, e_id: int, x: float, z: float, err_msg: str):
        """
        Awaryjna etykieta w razie błędu rysowania elementu (wzór z LoadsCore).
        """
        print(f"Error - drawing element solution id {e_id}:\n{err_msg}")
        label = canvas.axes.text(
            x, z, f"e_{e_id}: Corrupted solution",
            color = "red",
            ha = 'center',
            va = 'center',
            fontsize = 14,
            alpha = 1,
            bbox = dict(
                boxstyle = 'round,pad=0.15',
                fc = 'white',
                ec = 'none',
                alpha = 0.8
            )
        )
        self.drawn_obj_dict["elemental"][e_id] = {"error": label}

    # ====================================
    # Zaktualizowane funkcje sterujące
    # ====================================

    def plot_solution(self, solution_key: str):
        self._active_solution_key = solution_key
        if not self._active_solution_key:
            QMessageBox.warning(canvas, "Plot error", "Cannot plot solution, invalid solution key:\n"
                                f"solution key: {self._active_solution_key}")
            return
        v_set = self.solution_v_settings

        # aktualizacja długości i kątów dla bieżącej skali przemieszczeń
        self.get_displacement_length_theta(scale = v_set["d_scale"])

        # wyznaczenie skali kolorów i narysowanie colorbara
        self.colormap_func(solution_key = solution_key)

        # rysowanie węzłów
        self.draw_nodes(scale = v_set["d_scale"])

        # rysowanie elementów
        for e_id in canvas.elements.keys():
            self.draw_element_solution(e_id = e_id, solution_key = solution_key)

        # LineCollection i PolyCollection wymagają odświeżenia granic osi
        canvas.axes.autoscale_view()

    def draw_element_solution(self, e_id: int, solution_key: str):
        self._active_solution_key = solution_key
        e_type = Smsh_dict["elements_post"][str(e_id)]["type"]
        e_group = self.element_group_map[e_type]
        if not self.solution_v_settings["on_element"]:
            self.drawing_config[solution_key][e_group]["drawing_func"](e_id)
        else:
            self.draw_line(func_key = solution_key, e_id = e_id)

    # ====================================
    # Główne funkcje rysujące
    # ====================================

    def draw_line(self, func_key: str | None, e_id: int, draw: bool = False):
        if e_id in self.drawn_obj_dict["elemental"]:
            canvas.remove_visualOBJ(self.drawn_obj_dict["elemental"][e_id])

        v_set = self.solution_v_settings
        d_scale = v_set["d_scale"]

        n1_id = canvas.elements[e_id]["node_1_id"]
        n2_id = canvas.elements[e_id]["node_2_id"]
        x_1, z_1 = self.draw_displaced_node(n1_id, scale = d_scale, return_node_coords = True)
        x_2, z_2 = self.draw_displaced_node(n2_id, scale = d_scale, return_node_coords = True)

        m_x = (x_1 + x_2) / 2
        m_z = (z_1 + z_2) / 2
        theta = Smsh_dict["elements_post"][str(e_id)]["theta_canvas"]

        try:
            color_vals = self._get_element_color_values(e_id) if func_key is not None else None

            if color_vals is not None and len(color_vals) >= 2:
                n_pts = len(color_vals)
                x_pts = np.linspace(x_1, x_2, n_pts)
                z_pts = np.linspace(z_1, z_2, n_pts)
                line = self._draw_gradient_line(
                    x_pts, z_pts, color_vals,
                    linewidth = v_set["d_line_thickness"],
                    linestyle = v_set["d_linestyle"],
                    alpha = v_set["d_transparency"]
                )
            else:
                line = canvas.axes.plot(
                    [x_1, x_2], [z_1, z_2],
                    linestyle = v_set["d_linestyle"],
                    linewidth = v_set["d_line_thickness"],
                    color = v_set["d_color"],
                    alpha = v_set["d_transparency"]
                )

            label = self._draw_element_label(m_x, m_z, f"e_{e_id}", theta)
            self.drawn_obj_dict["elemental"][e_id] = {"line": line, "label": label}

        except Exception as e:
            self._draw_corrupt_element(e_id, m_x, m_z, str(e))

        if draw:
            canvas.draw()

    def draw_spline(self, func_key: str | None, e_id: int, draw: bool = False):
        if func_key is None:
            self.draw_line(None, e_id, draw = draw)
            return

        if e_id in self.drawn_obj_dict["elemental"]:
            canvas.remove_visualOBJ(self.drawn_obj_dict["elemental"][e_id])

        v_set = self.solution_v_settings
        d_scale = v_set["d_scale"]
        n_samples = v_set["n_samples"]

        n1_id = canvas.elements[e_id]["node_1_id"]
        n2_id = canvas.elements[e_id]["node_2_id"]

        # Geometria NIEODKSZTAŁCONA (baza dla funkcji u(xi) i w(xi))
        x_1_0 = self.node_coords_float[n1_id]["X"]
        z_1_0 = self.node_coords_float[n1_id]["Z"]
        elem_post = Smsh_dict["elements_post"][str(e_id)]
        L_0 = elem_post["length_float"]
        theta_0 = elem_post["theta_float"]

        # Pozycje przesuniętych węzłów (tylko do wyznaczenia środka dla etykiety/błędu)
        x_1, z_1 = self.draw_displaced_node(n1_id, scale = d_scale, return_node_coords = True)
        x_2, z_2 = self.draw_displaced_node(n2_id, scale = d_scale, return_node_coords = True)
        m_x = (x_1 + x_2) / 2
        m_z = (z_1 + z_2) / 2
        theta_canvas = elem_post["theta_canvas"]

        try:
            w_pts = self._get_func_pts(func_key, n_samples, e_id)
            scaled_w = self.get_scaled_func(w_pts, scale_fac_xi = L_0, scale_fac_eta = d_scale)

            x_loc = np.array([pt["x_loc"] for pt in scaled_w], dtype = float)
            z_loc = np.array([pt["z_loc"] for pt in scaled_w], dtype = float)

            # Dodanie przemieszczenia osiowego u(xi), jeśli istnieje dla tego elementu (ramy)
            prefix = func_key.split("_")[0]
            dict_key = f"{prefix}_post_calcs"
            u_key = f"{prefix}_u_displacement_func"
            if u_key in elem_post.get(dict_key, {}):
                u_pts = self._get_func_pts(u_key, n_samples, e_id)
                u_loc = np.array([float(pt["eta"]) * d_scale for pt in u_pts], dtype = float)
                x_loc = x_loc + u_loc

            cos_t = np.cos(theta_0)
            sin_t = np.sin(theta_0)
            x_final = x_loc * cos_t - z_loc * sin_t + x_1_0
            z_final = x_loc * sin_t + z_loc * cos_t + z_1_0

            color_vals = self._get_element_color_values(e_id)

            if color_vals is not None and len(color_vals) == len(x_final):
                spline = self._draw_gradient_line(
                    x_final, z_final, color_vals,
                    linewidth = v_set["d_line_thickness"],
                    linestyle = v_set["d_linestyle"],
                    alpha = v_set["d_transparency"]
                )
            else:
                spline = canvas.axes.plot(
                    x_final, z_final,
                    linestyle = v_set["d_linestyle"],
                    linewidth = v_set["d_line_thickness"],
                    color = v_set["d_color"],
                    alpha = v_set["d_transparency"]
                )

            # Pozycja tekstu jak w draw_element_load
            mid = min(int(round(len(x_final) / 2)), len(x_final) - 1)
            x_txt = (m_x + x_final[mid]) / 2
            z_txt = (m_z + z_final[mid]) / 2
            label = self._draw_element_label(x_txt, z_txt, f"e_{e_id}", theta_canvas)

            self.drawn_obj_dict["elemental"][e_id] = {"spline": spline, "label": label}

        except Exception as e:
            self._draw_corrupt_element(e_id, m_x, m_z, str(e))

        if draw:
            canvas.draw()

    def draw_field(self, func_key: str | None, e_id: int, draw: bool = False):
        if func_key is None:
            self.draw_line(None, e_id, draw = draw)
            return

        if e_id in self.drawn_obj_dict["elemental"]:
            canvas.remove_visualOBJ(self.drawn_obj_dict["elemental"][e_id])

        v_set = self.solution_v_settings
        d_scale = v_set["d_scale"]
        f_scale = v_set["f_scale"]

        n1_id = canvas.elements[e_id]["node_1_id"]
        n2_id = canvas.elements[e_id]["node_2_id"]
        x_1, z_1 = self.draw_displaced_node(n1_id, scale = d_scale, return_node_coords = True)
        x_2, z_2 = self.draw_displaced_node(n2_id, scale = d_scale, return_node_coords = True)

        m_x = (x_1 + x_2) / 2
        m_z = (z_1 + z_2) / 2
        L = Smsh_dict["elements_post"][str(e_id)]["length_canvas"]
        theta = Smsh_dict["elements_post"][str(e_id)]["theta_canvas"]

        try:
            if f_scale == 0:
                raise ValueError("Field scale (f_scale) cannot be 0.")

            func_pts = self._get_func_pts(func_key, v_set["n_samples"], e_id)
            scaled_pts = self.get_scaled_func(func_pts, scale_fac_xi = L, scale_fac_eta = 1.0 / f_scale)

            x_loc = np.array([pt["x_loc"] for pt in scaled_pts], dtype = float)
            z_loc = np.array([pt["z_loc"] for pt in scaled_pts], dtype = float)

            cos_t = np.cos(theta)
            sin_t = np.sin(theta)
            # punkty na osi elementu (centerline)
            x_base = x_loc * cos_t + x_1
            z_base = x_loc * sin_t + z_1
            # punkty obwiedni wykresu
            x_final = x_loc * cos_t - z_loc * sin_t + x_1
            z_final = x_loc * sin_t + z_loc * cos_t + z_1

            # rysowanie osi (centerline)
            centerline = canvas.axes.plot(
                [x_1, x_2], [z_1, z_2],
                linestyle = v_set["f_centerline_style"],
                linewidth = v_set["f_line_thickness"],
                color = v_set["f_centerline_color"],
                alpha = v_set["f_centerline_transparency"]
            )

            color_vals = self._get_element_color_values(e_id)

            if color_vals is not None and len(color_vals) == len(x_final):
                # kolorowana obwiednia
                distribution = self._draw_gradient_line(
                    x_final, z_final, color_vals,
                    linewidth = v_set["f_line_thickness"],
                    linestyle = v_set["f_linestyle"],
                    alpha = v_set["f_transparency"]
                )
                # kolorowane wypełnienie (trapezy między osią a krzywą)
                polys = []
                for i in range(len(x_final) - 1):
                    polys.append([
                        (x_base[i], z_base[i]),
                        (x_base[i + 1], z_base[i + 1]),
                        (x_final[i + 1], z_final[i + 1]),
                        (x_final[i], z_final[i])
                    ])
                seg_vals = 0.5 * (color_vals[:-1] + color_vals[1:])
                infill = PolyCollection(
                    polys,
                    cmap = self.cmap,
                    norm = self.norm,
                    alpha = v_set["f_infill_transparency"],
                    edgecolors = "none"
                )
                infill.set_array(seg_vals)
                canvas.axes.add_collection(infill)
            else:
                # jednolita obwiednia
                distribution = canvas.axes.plot(
                    x_final, z_final,
                    linestyle = v_set["f_linestyle"],
                    linewidth = v_set["f_line_thickness"],
                    color = v_set["f_color"],
                    alpha = v_set["f_transparency"]
                )
                # jednolite wypełnienie (zamknięty wielokąt działa poprawnie dla dowolnego kąta theta)
                poly_x = np.concatenate([x_base, x_final[::-1]])
                poly_z = np.concatenate([z_base, z_final[::-1]])
                infill = canvas.axes.fill(
                    poly_x, poly_z,
                    color = v_set["f_color"],
                    alpha = v_set["f_infill_transparency"],
                    edgecolor = "none"
                )

            # pozycja tekstu jak w draw_element_load
            mid = min(int(round(len(x_final) / 2)), len(x_final) - 1)
            x_txt = (m_x + x_final[mid]) / 2
            z_txt = (m_z + z_final[mid]) / 2
            label = self._draw_element_label(x_txt, z_txt, f"e_{e_id}", theta)

            self.drawn_obj_dict["elemental"][e_id] = {
                "centerline": centerline,
                "distribution": distribution,
                "infill": infill,
                "label": label
            }

        except Exception as e:
            self._draw_corrupt_element(e_id, m_x, m_z, str(e))

        if draw:
            canvas.draw()
    










