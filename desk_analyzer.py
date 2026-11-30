import sys
import time
import cv2
import numpy as np

from PyQt5.QtWidgets import (
    QApplication,
    QWidget,
    QPushButton,
    QLabel,
    QFileDialog,
    QVBoxLayout,
    QHBoxLayout,
    QMessageBox
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt


class DeskAnalyzer(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("책상 정리도 분석 비전 에이전트")
        self.setGeometry(100, 100, 1100, 760)

        self.original_image = None
        self.result_image = None
        self.edge_image = None
        self.heatmap_image = None
        self.image_path = None

        self.init_ui()

    def init_ui(self):
        self.load_button = QPushButton("이미지 불러오기")
        self.analyze_button = QPushButton("정리도 분석")
        self.save_button = QPushButton("결과 저장")
        self.save_mid_button = QPushButton("중간 결과 저장")

        self.load_button.clicked.connect(self.load_image)
        self.analyze_button.clicked.connect(self.analyze_image)
        self.save_button.clicked.connect(self.save_result)
        self.save_mid_button.clicked.connect(self.save_intermediate_results)

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.load_button)
        button_layout.addWidget(self.analyze_button)
        button_layout.addWidget(self.save_button)
        button_layout.addWidget(self.save_mid_button)

        self.image_label = QLabel("이미지를 불러오세요")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet(
            "border: 1px solid gray; background-color: #f5f5f5;"
        )
        self.image_label.setFixedHeight(520)

        self.result_label = QLabel(
            "복잡 격자 수: -\n"
            "시각적 복잡도: -\n"
            "평균 엣지 밀도: -\n"
            "정리도 점수: -\n"
            "진단 결과: -\n"
            "처리 시간: -"
        )
        self.result_label.setStyleSheet(
            "font-size: 15px; padding: 10px; border: 1px solid #cccccc;"
        )

        layout = QVBoxLayout()
        layout.addLayout(button_layout)
        layout.addWidget(self.image_label)
        layout.addWidget(self.result_label)

        self.setLayout(layout)

    def read_image(self, file_path):
        data = np.fromfile(file_path, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return image

    def write_image(self, file_path, image):
        ext = file_path.split(".")[-1]
        success, encoded = cv2.imencode("." + ext, image)

        if success:
            encoded.tofile(file_path)
            return True

        return False

    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "책상 이미지 선택",
            "",
            "Image Files (*.png *.jpg *.jpeg *.bmp)"
        )

        if file_path:
            self.image_path = file_path
            self.original_image = self.read_image(file_path)

            if self.original_image is None:
                QMessageBox.warning(self, "오류", "이미지를 불러올 수 없습니다.")
                return

            self.result_image = self.original_image.copy()
            self.edge_image = None
            self.heatmap_image = None

            self.show_image(self.original_image)

            self.result_label.setText(
                "복잡 격자 수: -\n"
                "시각적 복잡도: -\n"
                "평균 엣지 밀도: -\n"
                "정리도 점수: -\n"
                "진단 결과: -\n"
                "처리 시간: -"
            )

    def show_image(self, image):
        if image is None:
            return

        display_image = image.copy()
        display_image = self.resize_for_display(
            display_image,
            max_width=1000,
            max_height=520
        )

        rgb_image = cv2.cvtColor(display_image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w

        q_image = QImage(
            rgb_image.data,
            w,
            h,
            bytes_per_line,
            QImage.Format_RGB888
        )

        pixmap = QPixmap.fromImage(q_image)
        self.image_label.setPixmap(pixmap)

    def resize_for_display(self, image, max_width=1000, max_height=520):
        h, w = image.shape[:2]
        scale = min(max_width / w, max_height / h)

        if scale < 1:
            new_w = int(w * scale)
            new_h = int(h * scale)
            image = cv2.resize(image, (new_w, new_h))

        return image

    def analyze_image(self):
        if self.original_image is None:
            QMessageBox.warning(self, "알림", "먼저 이미지를 불러오세요.")
            return

        start_time = time.time()

        result, edge, heatmap, info = self.analyze_desk(self.original_image)

        end_time = time.time()
        processing_time = end_time - start_time

        self.result_image = result
        self.edge_image = edge
        self.heatmap_image = heatmap

        self.show_image(self.result_image)

        self.result_label.setText(
            f"복잡 격자 수: {info['complex_cells']}개\n"
            f"시각적 복잡도: {info['complexity_ratio']:.2f}%\n"
            f"평균 엣지 밀도: {info['avg_edge_density']:.2f}%\n"
            f"정리도 점수: {info['score']:.1f}점\n"
            f"진단 결과: {info['diagnosis']}\n"
            f"처리 시간: {processing_time:.4f}초"
        )

    def analyze_desk(self, image):
        resized = cv2.resize(image, (900, 600))
        result = resized.copy()

        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 120)

        rows = 6
        cols = 9

        h, w = edges.shape
        cell_h = h // rows
        cell_w = w // cols

        total_cells = rows * cols
        total_edge_density = 0.0
        complex_cells = 0

        threshold_density = 0.075

        heatmap_layer = np.zeros_like(resized, dtype=np.uint8)

        for r in range(rows):
            for c in range(cols):
                y1 = r * cell_h
                y2 = (r + 1) * cell_h
                x1 = c * cell_w
                x2 = (c + 1) * cell_w

                cell = edges[y1:y2, x1:x2]

                edge_pixels = cv2.countNonZero(cell)
                cell_area = cell.shape[0] * cell.shape[1]
                density = edge_pixels / cell_area

                total_edge_density += density

                intensity = min(255, int(density * 1800))

                if density > threshold_density:
                    complex_cells += 1
                    heatmap_layer[y1:y2, x1:x2] = (0, intensity, 255)
                else:
                    heatmap_layer[y1:y2, x1:x2] = (0, intensity, 0)

        complexity_ratio = (complex_cells / total_cells) * 100
        avg_edge_density = (total_edge_density / total_cells) * 100

        score = 100 - (complexity_ratio * 0.4) - (avg_edge_density * 1.2)

        if complexity_ratio > 35:
            score -= (complexity_ratio - 35) * 1.4

        if complexity_ratio > 50:
            score -= (complexity_ratio - 50) * 2.0

        score = max(0, min(100, score))

        diagnosis = self.classify_score(score)

        heatmap = cv2.addWeighted(resized, 0.65, heatmap_layer, 0.35, 0)

        overlay = result.copy()
        cv2.rectangle(overlay, (15, 15), (360, 135), (0, 0, 0), -1)
        result = cv2.addWeighted(overlay, 0.45, result, 0.55, 0)

        cv2.putText(
            result,
            f"Complexity: {complexity_ratio:.1f}%",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        cv2.putText(
            result,
            f"Score: {score:.1f}",
            (30, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        cv2.putText(
            result,
            f"Cells: {complex_cells}",
            (30, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        info = {
            "complex_cells": complex_cells,
            "complexity_ratio": complexity_ratio,
            "avg_edge_density": avg_edge_density,
            "score": score,
            "diagnosis": diagnosis
        }

        return result, edges, heatmap, info

    def classify_score(self, score):
        if score >= 85:
            return "정리 상태 양호"
        elif score >= 70:
            return "보통 수준"
        elif score >= 55:
            return "다소 어수선함"
        else:
            return "정리 필요"

    def save_result(self):
        if self.result_image is None:
            QMessageBox.warning(self, "알림", "저장할 결과 이미지가 없습니다.")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "결과 이미지 저장",
            "desk_analysis_result.png",
            "Image Files (*.png *.jpg *.jpeg)"
        )

        if file_path:
            success = self.write_image(file_path, self.result_image)

            if success:
                QMessageBox.information(
                    self,
                    "저장 완료",
                    "결과 이미지가 저장되었습니다."
                )
            else:
                QMessageBox.warning(
                    self,
                    "저장 실패",
                    "결과 이미지를 저장할 수 없습니다."
                )

    def save_intermediate_results(self):
        if self.edge_image is None or self.heatmap_image is None:
            QMessageBox.warning(
                self,
                "알림",
                "먼저 정리도 분석을 실행하세요."
            )
            return

        folder_path = QFileDialog.getExistingDirectory(
            self,
            "중간 결과 저장 폴더 선택"
        )

        if folder_path:
            edge_success = self.write_image(
                f"{folder_path}/01_canny_edge.png",
                self.edge_image
            )
            heatmap_success = self.write_image(
                f"{folder_path}/02_complexity_heatmap.png",
                self.heatmap_image
            )

            if edge_success and heatmap_success:
                QMessageBox.information(
                    self,
                    "저장 완료",
                    "중간 결과 이미지가 저장되었습니다.\n"
                    "01_canny_edge.png\n"
                    "02_complexity_heatmap.png"
                )
            else:
                QMessageBox.warning(
                    self,
                    "저장 실패",
                    "중간 결과 이미지를 저장할 수 없습니다."
                )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DeskAnalyzer()
    window.show()
    sys.exit(app.exec_())