import json
import os
import re
import time

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtGui import QColor, QIcon, QPixmap
from PyQt5.QtWidgets import QDialog, QMainWindow, QMessageBox

from ui.mainwindow import Ui_MainWindow
from ui_logic.login_logic import LoginDialog
from utils.config_util import get_config
from utils.logger_util import mylog


class ImageLoaderThread(QtCore.QThread):
    image_loaded = QtCore.pyqtSignal(int, QPixmap)
    PREVIEW_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
    PREVIEW_RETRY_COUNT = 2
    PREVIEW_RETRY_INTERVAL_SEC = 0.5

    def __init__(self, request_id, image_path, width, height):
        super().__init__()
        self.request_id = request_id
        self.image_path = image_path
        self.width = width
        self.height = height

    def find_preview_image(self):
        if not os.path.isdir(self.image_path):
            return None

        try:
            files = [
                entry.path
                for entry in os.scandir(self.image_path)
                if entry.is_file() and os.path.splitext(entry.name)[1].lower() in self.PREVIEW_EXTENSIONS
            ]
        except OSError as exc:
            mylog.warning(f"Failed to list preview directory {self.image_path}: {exc}")
            return None

        if not files:
            return None

        left_images = [
            path for path in files
            if os.path.basename(path).lower().startswith("left_")
        ]
        if not left_images:
            return None

        return sorted(left_images)[0]

    def run(self):
        try:
            image_path = None
            for attempt in range(self.PREVIEW_RETRY_COUNT):
                image_path = self.find_preview_image()
                if image_path:
                    break
                time.sleep(self.PREVIEW_RETRY_INTERVAL_SEC)

            if not image_path:
                mylog.warning(f"No preview image found under {self.image_path}")
                return

            img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
            if img is None:
                mylog.error(f"Failed to decode image: {image_path}")
                return

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.width, self.height))
            h, w, ch = img.shape
            bytes_per_line = ch * w
            qimg = QtGui.QImage(img, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
            self.image_loaded.emit(self.request_id, QPixmap.fromImage(qimg))
        except Exception as exc:
            mylog.error(f"Failed to load preview image: {exc}", exc_info=True)


class MainWindow(QMainWindow, Ui_MainWindow):
    update_ui_signal = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.setWindowIcon(QIcon("ui/SICK-logo.png"))
        self.code_num = 0
        self.ocr_num = 0
        self.image_loader = None
        self.image_request_id = 0
        self.start_time = time.time()

        self.config = get_config()

        pixmap = self.create_colored_pixmap(1088, 560, "black")
        self.label.setPixmap(pixmap)

        self.label_5.setText(str(self.config.get("WCS_Server", {}).get("ocr_id", "")))
        self.set_label_background(self.label_5, "#0f6b9c")
        self.set_label_background(self.label_8, "red")
        self.set_label_background(self.label_ftp, "red")
        self.set_label_background(self.label_6, "red")

        self.runtime_timer = QtCore.QTimer(self)
        self.runtime_timer.timeout.connect(self.update_runtime_display)
        self.runtime_timer.start(1000)
        self.update_runtime_display()

        self.disable_menu_buttons()

        self.action_login.triggered.connect(self.show_login_dialog)
        self.action_logout.triggered.connect(self.logout)
        self.action1_2.triggered.connect(self.add_templates)
        self.update_ui_signal.connect(self.update_ui)

    @QtCore.pyqtSlot(object)
    def update_ui(self, result_dict):
        try:
            self.clear_ui_elements()

            if isinstance(result_dict["message"], str):
                message_data = json.loads(result_dict["message"])
            else:
                message_data = result_dict["message"]

            image_path = message_data.get("image_path", "")
            if os.path.exists(image_path):
                self.image_request_id += 1
                self.image_loader = ImageLoaderThread(self.image_request_id, image_path, 1088, 560)
                self.image_loader.image_loaded.connect(self.update_main_label_image)
                self.image_loader.finished.connect(self.image_loader.deleteLater)
                self.image_loader.start()
            else:
                mylog.warning(f"Image path does not exist: {image_path}")

            self.update_text_fields(result_dict)
            self.set_line_edits(self.lineEdit_4, str(self.ocr_num))
            self.set_line_edits(self.lineEdit_3, str(self.code_num))
        except Exception as exc:
            mylog.error(f"Failed to update UI: {exc}", exc_info=True)

    def update_text_fields(self, result_dict):
        box_model = str(result_dict.get("boxModel", ""))
        self.set_line_edits(self.lineEdit_5, box_model)

        if box_model == "3":
            content = result_dict.get("boxModel3", [{}])[0]
            if content:
                self.set_line_edits(self.lineEdit_2, json.dumps(content, ensure_ascii=False))
                self.ocr_num += 1
        elif box_model == "1":
            items = result_dict.get("boxModel1", [])
            if items:
                barcodes = ";".join(item.get("boxBarcode", "") for item in items)
                stamps = [item.get("stampAB") for item in items if item.get("stampAB")]
                self.set_line_edits(self.lineEdit, barcodes)
                self.set_line_edits(self.lineEdit_2, ";".join(stamps))
                self.ocr_num += 1
        elif box_model == "2":
            items = result_dict.get("boxModel2", [])
            if items:
                barcodes = ";".join(item.get("barcode", "") for item in items)
                self.set_line_edits(self.lineEdit, barcodes)
                self.code_num += 1

    def logout(self):
        if hasattr(self, "login_dialog"):
            self.login_dialog.logining = False
        self.disable_menu_buttons()

    def disable_menu_buttons(self):
        self.action_login.setEnabled(True)
        self.menu_2.setEnabled(False)
        self.action_logout.setEnabled(False)

    def enable_menu_buttons(self):
        self.menu_2.setEnabled(True)
        self.action_logout.setEnabled(True)

    def show_login_dialog(self):
        self.login_dialog = LoginDialog()
        if self.login_dialog.exec_() == QDialog.Accepted:
            self.enable_menu_buttons()
            self.action_login.setEnabled(False)

    def add_templates(self):
        QMessageBox.warning(
            self,
            "功能不可用",
            "当前版本未提供模板导出接口，已阻止调用未定义的 ai_model。",
        )
        mylog.warning("Template export is disabled because no valid ai_model interface is available.")

    def update_runtime_display(self):
        elapsed_time = int(time.time() - self.start_time)
        days = elapsed_time // (24 * 3600)
        hours = (elapsed_time % (24 * 3600)) // 3600
        minutes = (elapsed_time % 3600) // 60
        seconds = elapsed_time % 60
        self.lineEdit_6.setText(f"{days}天{hours}小时{minutes}分{seconds}秒")

    def create_colored_pixmap(self, width, height, color):
        pixmap = QPixmap(width, height)
        pixmap.fill(QColor(color))
        return pixmap

    def update_main_label_image(self, request_id, pixmap):
        if request_id != self.image_request_id:
            return
        self.label.setPixmap(pixmap)
        self.label.setScaledContents(True)

    def set_line_edits(self, lineedit, value):
        if lineedit.text() != str(value):
            lineedit.setText(str(value))

    def set_label_background(self, label, color):
        style = label.styleSheet() or ""
        style = re.sub(r"background-color\s*:\s*[^;]+;", "", style, flags=re.IGNORECASE)
        style = re.sub(r"background\s*:\s*[^;]+;", "", style, flags=re.IGNORECASE)
        if re.search(r"QLabel\s*\{", style):
            style = re.sub(r"(QLabel\s*\{)", rf"\1\n    background-color: {color};", style, count=1)
            label.setStyleSheet(style)
            return

        style = style.strip()
        if style:
            label.setStyleSheet(f"background-color: {color};\n{style}")
        else:
            label.setStyleSheet(f"background-color: {color};")

    def clear_ui_elements(self):
        self.set_line_edits(self.lineEdit, "")
        self.set_line_edits(self.lineEdit_2, "")
        self.set_line_edits(self.lineEdit_3, "")
        self.set_line_edits(self.lineEdit_4, "")
        self.set_line_edits(self.lineEdit_5, "")

    def closeEvent(self, event):
        self.runtime_timer.stop()
        if self.image_loader and self.image_loader.isRunning():
            self.image_loader.quit()
            self.image_loader.wait(1000)
        super().closeEvent(event)
