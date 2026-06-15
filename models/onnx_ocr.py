import os
import time

import cv2
import numpy as np

from models.onnxocr.onnx_paddleocr import ONNXPaddleOcr, sav2Img
from utils.logger_util import mylog


class OcrInferencer:
    def __init__(self, use_angle_cls=False, use_gpu=True):
        self.model = ONNXPaddleOcr(use_angle_cls=use_angle_cls, use_gpu=use_gpu)
        self.warmup_complete = False
        self._warm_up()

    def _warm_up(self):
        sample_path = "box.jpg"
        img = cv2.imread(sample_path)
        if img is None:
            img = np.zeros((640, 640, 3), dtype=np.uint8)

        try:
            for _ in range(3):
                self.infer(img)
            self.warmup_complete = True
            mylog.info("[OCR] warm-up completed")
        except Exception as exc:
            mylog.warning(f"[OCR] warm-up failed: {exc}")

    def infer(self, img):
        return self.model.ocr(img)

    def save_result_img(self, img, result, save_path=None):
        os.makedirs("images/ocr_result", exist_ok=True)
        save_path = save_path or f"images/ocr_result/{int(time.time())}.jpg"
        sav2Img(img, result, name=save_path)
        mylog.info(f"OCR result image saved: {save_path}")
