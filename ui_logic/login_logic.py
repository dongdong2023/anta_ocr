import os

from PyQt5.QtWidgets import QDialog, QMessageBox

from ui.login import Ui_Form
from utils.logger_util import mylog


class LoginDialog(QDialog, Ui_Form):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.logining = False
        self.buttonBox.accepted.connect(self.on_accept)
        self.buttonBox.rejected.connect(self.on_reject)

    def on_accept(self):
        user = self.lineEdit.text()
        passwd = self.lineEdit_2.text()
        expected_user = os.getenv("OCR_UI_USERNAME", "")
        expected_password = os.getenv("OCR_UI_PASSWORD", "")

        if not expected_user or not expected_password:
            mylog.error("OCR UI credentials are not configured in environment variables.")
            self.show_error("未配置登录凭据，请设置 OCR_UI_USERNAME 和 OCR_UI_PASSWORD。")
            return

        if user == expected_user and passwd == expected_password:
            self.logining = True
            mylog.info("Login succeeded.")
            self.accept()
        else:
            mylog.error("Login failed because the provided credentials are invalid.")
            self.show_error("用户名或密码错误")

    def on_reject(self):
        mylog.info("Login cancelled.")
        self.reject()

    def show_error(self, message):
        msg_box = QMessageBox(self)
        msg_box.setIcon(QMessageBox.Critical)
        msg_box.setWindowTitle("错误")
        msg_box.setText(message)
        msg_box.setStandardButtons(QMessageBox.Ok)
        msg_box.setStyleSheet(
            """
            QMessageBox {
                background-color: #f2dede;
                color: #a94442;
                font-size: 14px;
                font-family: Arial, sans-serif;
                border-radius: 10px;
            }
            QMessageBox QPushButton {
                background-color: #d9534f;
                color: white;
                font-size: 14px;
                border-radius: 5px;
                padding: 10px;
            }
            QMessageBox QPushButton:hover {
                background-color: #c9302c;
            }
            QMessageBox QPushButton:pressed {
                background-color: #ac2925;
            }
        """
        )
        msg_box.exec_()
