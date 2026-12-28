# --- Biblioteka standardowa ---
import math
import sys
from collections.abc import Callable
from typing import Any, Optional

# --- Obliczenia i matematyka ---
import numpy as np
import sympy as sp

# --- Matplotlib ---
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar
)
from matplotlib.figure import Figure
from matplotlib.patches import Circle

# --- PySide6 (GUI) ---
from PySide6.QtCore import QObject, QSize, Qt, QThread, Signal
from PySide6.QtGui import (
    QBrush, QColor, QFont, QIcon, QKeySequence, QPainter, QPen, QPixmap
)
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog,
    QDialogButtonBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout,
    QLabel, QLayout, QLineEdit, QListWidget, QMainWindow, QMessageBox,
    QPlainTextEdit, QPushButton, QRadioButton, QSizePolicy, QStackedLayout,
    QStackedWidget, QStyle, QVBoxLayout, QWidget, QFrame
)


# ========================================
# Klasa dialogu zwracająca listę
# ========================================
class ListReportLog(QDialog):
    def __init__(self, parent = None, canvas = None, title = "No title", label_text = "Report:",  display_list = "No list", minimum_width = 400, minimum_height = 400):
        super().__init__(parent)
        self.canvas = canvas
        # Ustawienia interakcji:
        self.setModal(False)
        self.setWindowTitle(title)
        self.setMinimumWidth(minimum_width)
        self.setMinimumHeight(minimum_height)
        # Layouty:
        self.main_layout = QVBoxLayout(self) # Główny layout, po to aby przyciski dolne były zawsze w tym samym miejscu
        # Dodawanie Listy:
        label = QLabel(f"{label_text}")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.main_layout.addWidget(label)
        Log_list = QListWidget()
        Log_list.addItems(display_list)
        self.main_layout.addWidget(Log_list)

        # Dolna sekcja:
        close_btn = QPushButton("close")
        self.main_layout.addWidget(close_btn)
        close_btn.clicked.connect(self.close_dialog)

    def close_dialog(self):
        self.accept()


# ========================================
# Klasa dialogu pomocniczego canvasa:
# ========================================
class AuxilaryCanvas(FigureCanvas):
    def __init__(self, parent = None, width = 3, height = 3, dpi = 100):
        self.fig = Figure(figsize = (width, height), dpi = dpi)
        super().__init__(self.fig)          
        self.setParent(parent)              
        self.axes = self.fig.add_subplot(1, 1, 1)
        self.axes.set_aspect("equal")
        self.axes.clear()


# ========================================
# Klasa dialogu pomocniczego z przyciskami:
# ========================================
class ButtonsDialog(QDialog):
    """
    Niemodalne okno dialogowe wyświetlające tekst informacyjny oraz dynamicznie 
    generowany zestaw przycisków w dolnej części okna.
    
    Supportowane layouty:
    "H" , "V"


    Po kliknięciu wybranego przycisku okno zostaje zaakceptowane (zamknięte), 
    a przypisana do niego wartość zapisuje się w atrybucie `return_val`.

    Attributes:
        canvas: Opcjonalny obiekt płótna (np. z QGIS lub Matplotlib).
        return_val (Any): Wartość przypisana do klikniętego przycisku (domyślnie None).
        main_layout (QVBoxLayout): Główny układ pionowy okna.
        btns_dict (dict): Słownik przechowujący utworzone obiekty QPushButton 
            oraz powiązane z nimi wartości zwracane.
    """

    def __init__(self, parent = None, canvas = None, title = "No title", information_text = "Report:",  lt_type: str = "H",
                 buttons_dict = {"btn_1": "return_val_1", "btn_2": "return_val_2"}, visuals = {"btn_2": "red;white"},
                 font_size: int = 10, minimum_width = 200, minimum_height = 200, info_txt_center: bool = True):
            super().__init__(parent)
            self.canvas = canvas
            # Ustawienia interakcji:
            self.setModal(False)
            self.setWindowTitle(title)
            self.setMinimumWidth(minimum_width)
            self.setMinimumHeight(minimum_height)
            # Layouty:
            if lt_type == "V":
                self.main_layout = QHBoxLayout(self)
                bottom_lt = QVBoxLayout()
                separator = ToolsGUI().create_separator(Line_direction = "V")
            else:
                self.main_layout = QVBoxLayout(self)
                bottom_lt = QHBoxLayout()
                separator = ToolsGUI().create_separator(Line_direction = "H")
            # Dodawanie Listy:
            label = QLabel(f"{information_text}")
            if info_txt_center:
                label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label_font = label.font()
            label_font.setPointSize(font_size)
            label.setFont(label_font)
            self.main_layout.addWidget(label)
            self.main_layout.addStretch()
            self.main_layout.addWidget(separator)
            self.return_val = None
    
            # Dolna sekcja:
            self.main_layout.addStretch()
            self.main_layout.addLayout(bottom_lt)
            self.btns_dict = {}
            for btn_name, return_val in buttons_dict.items():
                self.btns_dict[btn_name] = {"widget": QPushButton(f"{btn_name}"),
                                            "return_val": return_val}
                self.btns_dict[btn_name]["widget"].setFocusPolicy(Qt.FocusPolicy.NoFocus)
                try:
                    if btn_name in visuals:
                         colors = visuals[btn_name]
                         color_1 = colors.split(";")[0]
                         color_2 = colors.split(";")[1]
                         self.btns_dict[btn_name]["widget"].setStyleSheet(f"background-color: {color_1}; color: {color_2}")
                except Exception as e:
                    print(f"{type(e).__name__}: {e}")

                bottom_lt.addWidget(self.btns_dict[btn_name]["widget"])
                self.btns_dict[btn_name]["widget"].clicked.connect(lambda checked = False, val = return_val: self.close_dialog(val)) 
                # Trzeba pierwszy argument przypisać, bo przycisk zawsze pierwszą wartość przypisuje false

    def close_dialog(self, return_val):
         self.return_val = return_val
         self.accept()


# ========================================
# Klasa pomocnicza budowania layoutów i widgetwów
# ========================================
class ToolsGUI:
    """
    Tools for making dialogs:
    - clearLayout
    - makeLayout1
    - makeLayout2
    - validateWidget
    - QLabel_font_resize
    """
    def __init__(self):
        return
    
    def clearLayout(self, lt_to_clear: QLayout):
        """
        Clears given layout with all of its components (widgets, spacers, sub layouts)
        """
        if lt_to_clear is None:
            return
        while lt_to_clear.count():
            item = lt_to_clear.takeAt(0)
            widget = item.widget()
            sub_layout = item.layout()
            if widget:
                widget.deleteLater()
            elif sub_layout:
                self.clearLayout(sub_layout)
            else:
                del item
        return

    
    def setStyleSheet(self, widget: QWidget, style: str):
        """
        Sets a style sheet for given widget.

        Args.
         - widget: QWidget object (QLabel, QLineEdit, QPushButton ect.)
         - style: (str): "color1;color2" eg. "red;white"
        """
        if style.strip() == "":
            widget.setStyleSheet("")
        else:
            try:
                bg_c = style.split(";")[0]
                text_c = style.split(";")[1]
                widget.setStyleSheet(f"background-color: {bg_c} ; color: {text_c}")
            except Exception as e:
                print(f"An error occured while setting style sheets for widget:\n" f"{type(e).__name__}: {e}")
                widget.setStyleSheet("")

    
    def setWidgetContents(self, widget: QLabel | QLineEdit | QPushButton | QComboBox | QListWidget,
                          textToSet: str | callable, styleOnMissingText: str = "", clearOldList: bool = True):
        """
        sets current text, changes lists, allows usung lambda function for lazy evaluation.
        styleSheet: Colors formatted as "<background>;<text>"
        (e.g., "red;white").
        """
        def TryAgain_ComboBox(text_to_fill):
            try:
                again_text = str(int(float(text_to_fill)))
                widget.setCurrentText(again_text)
            except Exception:
                pass

        def TryAgain_ListWidget(text_to_fill):
            try:
                again_text = str(int(text_to_fill))
                i = 0
                while i < widget.count():
                    if widget.item(i).text() == again_text:
                        widget.setCurrentRow(i)
                        break
                    i += 1
            except Exception:
                pass         

        try:
            newText = textToSet() if callable(textToSet) else textToSet 
            if isinstance(newText, list):
                newText = [str(row) for row in newText]
            else:
                newText = str(newText)
        except Exception:
            newText = ""
            self.setStyleSheet(widget, styleOnMissingText)

        if isinstance(widget, QLabel | QLineEdit | QPushButton):
            widget.setText(newText)

        elif isinstance(widget, QComboBox):
            if isinstance(newText, list):
                if clearOldList:
                    widget.clear()
                widget.addItems(newText)
            else:
                widget.setCurrentText(newText)
                if widget.findText(newText) == -1:
                    TryAgain_ComboBox(newText)

        elif isinstance(widget, QListWidget):
            if isinstance(newText, list):
                if clearOldList:
                    widget.clear()
                widget.addItems(newText)
            else:
                found = False
                i = 0
                while i < widget.count():
                    if widget.item(i).text() == newText:
                        widget.setCurrentRow(i)
                        found = True
                        break
                    i += 1
                if not found:
                    TryAgain_ListWidget(newText)

    
    def makeLayout1(self, parent_lt: QHBoxLayout | QVBoxLayout | None, widget: QLabel | QLineEdit | QPushButton | QComboBox | QListWidget,
                    sub_layout: QHBoxLayout | QVBoxLayout,
                    label_txt: str, 
                    widget_contents: list | callable | str = "",
                    set_widgetCurrentItem: str = "",
                    add_stretch: bool = True,
                    sub_lt_centering: bool = False,
                    font_size: int = 10,
                    label_styleSheet: str = "",
                    widget_styleSheet: str = "",
                    styleOnMissingText: str = "",
                    return_widget: bool = True,
                    return_layout: bool = False,
                    return_label: bool = False) -> None | QWidget | tuple[QLayout, QWidget] | tuple[QLayout, QLabel, QWidget] | tuple[QLabel, QWidget]:
        """
        Creates a simple horizontal or vertical layout with a QLabel and a QWidget.
        supported widgets: QLabel | QLineEdit | QPushButton | QComboBox | QListWidget

        Layout structure:
            QLabel(label_txt) | QWidget(widget_txt)

        Args:
            label_styleSheet: Colors formatted as "<background>;<text>"
              (e.g., "red;white").
            widget_styleSheet: Colors formatted as "<background>;<text>"
              (e.g., "white;black").
        """
        if parent_lt is not None:
            if sub_lt_centering:
                if isinstance(sub_layout, QHBoxLayout):
                    sub_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)
                elif isinstance(sub_layout, QVBoxLayout):
                    sub_layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)
                else:
                    print("[ERROR] - ToolsGUI - Unsupported layout")
            
            parent_lt.addLayout(sub_layout)
        # 1st widget
        label = QLabel()
        self.setStyleSheet(label, label_styleSheet)
        self.setWidgetContents(label, label_txt, styleOnMissingText)
        label_font = label.font()
        label_font.setPointSize(font_size)
        label.setFont(label_font)
        # 2nd widget
        self.setStyleSheet(widget, widget_styleSheet)
        self.setWidgetContents(widget, widget_contents, styleOnMissingText)
        if set_widgetCurrentItem:
            self.setWidgetContents(widget, set_widgetCurrentItem, styleOnMissingText)
        widget_font = widget.font()
        widget_font.setPointSize(font_size)
        widget.setFont(widget_font)
        # layout:
        sub_layout.addWidget(label)
        sub_layout.addWidget(widget)
        if add_stretch:
            sub_layout.addStretch()
        returns = []
        if return_layout:
            returns.append(sub_layout)
        if return_label:
            returns.append(label)
        if return_widget:
            returns.append(widget)
        if not returns:
            return
        elif len(returns) == 1:
            return returns[0]
        else:
            return tuple(returns)

    
    def validateWidget(self, widget: QLabel | QLineEdit | QPushButton | QComboBox,
                    validationFunc: Callable[[], Any],
                    styleOnPassed: str = "", styleOnFailed: str = "red;white",
                    return_val: bool = False, return_flag: bool = True) -> Any | bool | tuple[Any, bool] | None:
        """Sets style sheet on a widget according to the provided validation function.

        Args:
            validationFunc: Callable returning either `bool` or `tuple[val, bool]`.
            styleOnPassed: Colors formatted as "<background>;<text>" when valid.
            styleOnFailed: Colors formatted as "<background>;<text>" when invalid.
        """
        res = validationFunc()
        if isinstance(res, tuple):
            val, flag = res
        else:
            val, flag = res, bool(res)

        style_sheet = styleOnPassed if flag else styleOnFailed
        self.setStyleSheet(widget, style_sheet)

        if return_val and return_flag:
            return val, flag
        elif return_flag:
            return flag
        elif return_val:
            return val
        return None
                        

    def widget_font_resize(self, widget: QLabel, font_size: int, centering: bool = False) -> QLabel:
        font = widget.font()
        font.setPointSize(font_size)
        widget.setFont(font)
        if centering:
            widget.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return widget

    
    def layout_assembley1(self, content_list: list[QWidget | QLayout, QWidget | QLayout], local_lt: QHBoxLayout | QVBoxLayout,
                         parent_lt: QHBoxLayout | QVBoxLayout | None, return_lt: bool = True, return_contents: bool = True, streach_centering: bool = True) -> tuple[QLayout , QWidget | QLayout, QWidget | QLayout]:
        """
        Makes layout of multiple widgets / layouts, supports unlimited amout of them.
            supported widgets: QCheckBox, QListWidget, QComboBox, QLabel, QLineEdit, QPushButton
            supported layouts: QVBoxLayout, QHBoxLayout
            returns: local_lt, tuple(contents)
        Args:
         - parent lt: parent layout
         - content_list: list of existing layouts / widgets
         - local_lt: executed layout class eg. QHBoxLayout()
         - return_lt (bool): if true returns: local_lt
         - return_contents (bool): if true returns contents of content_list in form of a tuple
        """
        for item in content_list:
            if streach_centering:
                local_lt.addStretch()
            if isinstance(item, QWidget):
                local_lt.addWidget(item)
            elif isinstance(item, QLayout):
                local_lt.addLayout(item)
            else:
                print(f"[ERROR] - unsupported object: {item}")
            if streach_centering:
                local_lt.addStretch()

        if parent_lt is not None:
            parent_lt.addLayout(local_lt)
        return_lst = []
        if return_lt:
            return_lst.append(return_lt)
        if return_contents:
            return_lst.extend(content_list)
        return tuple(return_lst)


    def layout_assembley2(self, content_list: list[tuple[QLayout | QWidget], tuple[QLayout | QWidget]], local_lt: QHBoxLayout | QVBoxLayout,
                         parent_lt: QHBoxLayout | QVBoxLayout, return_local_lt: bool = True, return_widgets: bool = True, 
                         return_layouts: bool = True, streach_centering: bool = True) -> tuple[QLayout , QWidget | QLayout, QWidget | QLayout]:
        """
        Makes layout of multiple layouts/ layouts, supports unlimited amout of them.
            supported widgets: QCheckBox, QListWidget, QComboBox, QLabel, QLineEdit, QPushButton
            supported layouts: QVBoxLayout, QHBoxLayout
            return order: local_lt, QLayout, QWidget, QLayout, QWidget (...)
        Args:
         - parent lt: parent layout
         - content_list: list of tuples (QLayout, QWidget)
         - local_lt: executed layout class eg. QHBoxLayout()
         - return_local_lt (bool): if true returns: local_lt
         - return_widgets (bool): if true returns contents widgets
         - return_layouts (bool): if true returns contents layouts
        """
        return_lst = []
        if return_local_lt:
            return_lst.append(local_lt)

        for item in content_list:
            layout, widget = item
            if streach_centering:
                local_lt.addStretch()
            local_lt.addLayout(layout)
            if streach_centering:
                local_lt.addStretch()
            if return_layouts:
                return_lst.append(layout)
            if return_widgets:
                return_lst.append(widget)

        parent_lt.addLayout(local_lt)
        return tuple(return_lst)


    def makeLayout2(self, parent_lt: QHBoxLayout | QVBoxLayout | None, widget: QLabel | QLineEdit | QPushButton | QComboBox | QListWidget | QCheckBox,
                    sub_layout: QHBoxLayout | QVBoxLayout,
                    label_txt: str, 
                    add_stretch: bool = True,
                    font_size: int = 10,
                    label_styleSheet: str = "",
                    widget_styleSheet: str = "",
                    return_widget: bool = True,
                    return_layout: bool = False,
                    return_label: bool = False) -> None | QWidget | tuple[QLayout, QWidget] | tuple[QLayout, QLabel, QWidget] | tuple[QLabel, QWidget]:
        """
        Creates a simple horizontal or vertical layout with a QLabel and a QWidget.
        supports all widgets, does not set QWidget contents
        Layout structure:
            QLabel(label_txt) | QWidget(widget_txt)

        Args:
            if parent_lt is None, sub layout is not assigned
            label_styleSheet: Colors formatted as "<background>;<text>"
              (e.g., "red;white").
            widget_styleSheet: Colors formatted as "<background>;<text>"
              (e.g., "white;black").
        """
        if parent_lt is not None:
            parent_lt.addLayout(sub_layout)
        # 1st widget
        label = QLabel()
        self.setStyleSheet(label, label_styleSheet)
        self.setWidgetContents(label, label_txt)
        label_font = label.font()
        label_font.setPointSize(font_size)
        label.setFont(label_font)
        # 2nd widget
        if widget_styleSheet:
            self.setStyleSheet(widget, widget_styleSheet)
        # layout:
        sub_layout.addWidget(label)
        sub_layout.addWidget(widget)
        if add_stretch:
            sub_layout.addStretch()
        returns = []
        if return_layout:
            returns.append(sub_layout)
        if return_label:
            returns.append(label)
        if return_widget:
            returns.append(widget)
        if not returns:
            return
        elif len(returns) == 1:
            return returns[0]
        else:
            return tuple(returns)

    @staticmethod    
    def create_separator(color: str = "#8b8a8a", Line_direction: str = "H", thickness: int = 1) -> QFrame:
            """
            Creates separator widget:
            usage: QLayout.addWidget(create_separator(color="#cccccc"))
            Line_direction = "H" | "V"
            """
            line = QFrame()
            line.setFrameShadow(QFrame.Shadow.Plain)
            if Line_direction == "H":
                line.setFrameShape(QFrame.Shape.HLine)
                line.setFixedHeight(thickness)
            elif Line_direction == "V":
                line.setFrameShape(QFrame.Shape.VLine)
                line.setFixedWidth(thickness)

            line.setStyleSheet(
                f"background-color: {color}; border: none;"
            )
            return line

# ==========================================
#  KLASA PRZECHWYTUJĄCA PRINTY (STRUMIEŃ)
# ==========================================
class SignalStdout(QObject):
    """
    Captures print() signals
    """
    # Sygnał, który bezpiecznie prześle tekst z wątku roboczego do okna GUI
    nowy_tekst = Signal(str)

    def write(self, text):
        # Emitujemy sygnał za każdym razem, gdy Python wywoła print()
        self.nowy_tekst.emit(text)

    def flush(self):
        pass


# ==========================================
# WĄTEK ROBOCZY (żeby nie zamrozić okna)
# ==========================================
class ThreadInitiate(QThread):
    """
    Initiates class and assigned methods on other thread
    Args:
     - flow an initiated flow (SignalStdout) class
     - class_to_capture (class): not initiated class object
     - class_args (dict): {"class_argument_1": val_1, "class_argument_2": val_2, (...)}
     - class_methods (dict): {"method_1": {method_arg_1: val_1, (...)}, (...)}
    """
    def __init__(self, flow, class_to_capture, class_args: dict, class_methods: dict):
        super().__init__()
        self.flow = flow
        self.class_to_capture = class_to_capture
        self.calss_args = class_args
        self.class_methods = class_methods

    def run(self):
        old_stdout = sys.stdout
        sys.stdout = self.flow  # Przekierowanie print()
        try:
            # Wywołanie Twojej zaimportowanej klasy
            initiated_class = self.class_to_capture(**self.calss_args)
            for method, args in self.class_methods.items():
                func = getattr(initiated_class, method)
                func(**args)
        finally:
            # Zawsze przywracamy normalne działanie konsoli po zakończeniu
            sys.stdout = old_stdout
        

# ==========================================
# WĄTEK ROBOCZY (żeby nie zamrozić okna)
# ==========================================
class SimpleThreadInitiate(QThread):
    """
    Runs a given callable with keyword arguments in a separate QThread.
    Access `self.result` after the thread finishes (`self.error` if failed).

    Args:
        method (callable): Function or method to execute in the worker thread.
        method_args (dict): Keyword arguments passed to `method` (e.g. {"arg1": val1}).
    """
    def __init__(self, method, method_args: dict | None = None, parent=None):
        super().__init__(parent)
        self.method = method
        self.method_args = method_args or {}
        self.result = None
        self.error = None

    def run(self):
        try:
            self.result = self.method(**self.method_args)
        except Exception as e:
            self.error = e
            print(f"ERROR:\n{e}")
