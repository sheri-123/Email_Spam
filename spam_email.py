import sys
import re
import os
import joblib
from PyQt5 import QtCore, QtGui, QtWidgets

# === Load the model and vectorizer ===
model_path = r"F:\Python\Spam Email\spam_model.pkl"
vectorizer_path = r"F:\Python\Spam Email\vectorizer.pkl"

model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

# === Text cleaning and prediction ===
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

def predict_spam(email):
    cleaned = clean_text(email)
    vec = vectorizer.transform([cleaned])
    result = model.predict(vec)[0]
    return "🚫 Spam" if result == 1 else "📩 Ham (Not Spam)"

# === PyQt5 GUI ===
class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(737, 540)
        self.centralwidget = QtWidgets.QWidget(MainWindow)
        self.centralwidget.setObjectName("centralwidget")

        # Background (optional image)
        self.label = QtWidgets.QLabel(self.centralwidget)
        self.label.setGeometry(QtCore.QRect(0, 0, 731, 541))
        self.label.setPixmap(QtGui.QPixmap("pic1.jpg"))  # Optional: replace with your background image
        self.label.setScaledContents(True)
        self.label.setObjectName("label")

        # Title
        self.label_2 = QtWidgets.QLabel(self.centralwidget)
        self.label_2.setGeometry(QtCore.QRect(40, 20, 641, 61))
        font = QtGui.QFont()
        font.setPointSize(30)
        font.setBold(True)
        font.setItalic(True)
        self.label_2.setFont(font)
        self.label_2.setStyleSheet("color: white;")
        self.label_2.setAlignment(QtCore.Qt.AlignCenter)
        self.label_2.setObjectName("label_2")

        # Input box (multi-line)
        self.textEdit = QtWidgets.QTextEdit(self.centralwidget)
        self.textEdit.setGeometry(QtCore.QRect(130, 110, 471, 221))
        font = QtGui.QFont()
        font.setPointSize(12)
        self.textEdit.setFont(font)
        self.textEdit.setPlaceholderText("Enter your email message here...")
        self.textEdit.setObjectName("textEdit")

        # Button
        self.pushButton = QtWidgets.QPushButton(self.centralwidget)
        self.pushButton.setGeometry(QtCore.QRect(130, 350, 471, 41))
        font = QtGui.QFont()
        font.setPointSize(14)
        font.setBold(True)
        self.pushButton.setFont(font)
        self.pushButton.setCursor(QtGui.QCursor(QtCore.Qt.PointingHandCursor))
        self.pushButton.setStyleSheet("color: white; background-color: rgb(85, 170, 127);")
        self.pushButton.setObjectName("pushButton")

        # Label for result
        self.label_3 = QtWidgets.QLabel(self.centralwidget)
        self.label_3.setGeometry(QtCore.QRect(140, 420, 351, 21))
        font = QtGui.QFont()
        font.setPointSize(14)
        font.setBold(True)
        self.label_3.setFont(font)
        self.label_3.setStyleSheet("color: white;")
        self.label_3.setObjectName("label_3")

        self.label_4 = QtWidgets.QLabel(self.centralwidget)
        self.label_4.setGeometry(QtCore.QRect(140, 450, 471, 71))
        font = QtGui.QFont()
        font.setPointSize(14)
        font.setBold(True)
        self.label_4.setFont(font)
        self.label_4.setStyleSheet("color: black; background-color: white;")
        self.label_4.setAlignment(QtCore.Qt.AlignCenter)
        self.label_4.setText("")
        self.label_4.setObjectName("label_4")

        MainWindow.setCentralWidget(self.centralwidget)

        self.retranslateUi(MainWindow)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

        # Connect button click to prediction handler
        self.pushButton.clicked.connect(self.handle_prediction)

    def handle_prediction(self):
        email_text = self.textEdit.toPlainText()
        if email_text.strip() == "":
            self.label_4.setText("⚠️ Please enter a message first.")
        else:
            result = predict_spam(email_text)
            self.label_4.setText(result)

    def retranslateUi(self, MainWindow):
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_translate("MainWindow", "Spam Email Detection"))
        self.label_2.setText(_translate("MainWindow", "Spam Email Detection Model"))
        self.pushButton.setText(_translate("MainWindow", "Check Email"))
        self.label_3.setText(_translate("MainWindow", "Result Will Show Below Box"))

# === Start the application ===
if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    MainWindow = QtWidgets.QMainWindow()
    MainWindow.setFixedSize(730, 540)
    ui = Ui_MainWindow()
    ui.setupUi(MainWindow)
    MainWindow.show()
    sys.exit(app.exec_())
