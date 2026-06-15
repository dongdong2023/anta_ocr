import time
from typing import List, Tuple

import cv2
import numpy as np

from utils.logger_util import MyLogger
from utils.onnx_runtime_util import create_session


model_logger = MyLogger().get_tag_logger("model")


def convert_xywh_to_xyxy(box):
    x1, y1, w, h = box
    return [x1, y1, x1 + w, y1 + h]


class ONNX_Detector:
    def __init__(
        self,
        onnx_model_path: str,
        input_shape=640,
        confidence_thres: float = 0.25,
        iou_thres: float = 0.45,
        use_gpu: bool = True,
        gpu_id=0,
        gpu_mem_gb=2,
    ):
        self.session = create_session(
            onnx_model_path,
            use_gpu=use_gpu,
            gpu_id=gpu_id,
            gpu_mem_gb=gpu_mem_gb,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_width = self.input_height = input_shape
        self.confidence_thres = confidence_thres
        self.iou_thres = iou_thres
        self.classes = ["po", "qty", "size", "ean", "gs1", "good_no"]
        self.color_palette = np.random.uniform(0, 255, size=(len(self.classes), 3))

    def letterbox(self, img: np.ndarray, new_shape: Tuple[int, int]) -> Tuple[np.ndarray, Tuple[int, int]]:
        shape = img.shape[:2]
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        dw, dh = dw / 2, dh / 2

        if shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return img, (top, left)

    def preprocess(self, img: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
        self.img_height, self.img_width = img.shape[:2]
        img, pad = self.letterbox(img, (self.input_height, self.input_width))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = (img.transpose(2, 0, 1) * 0.00392157).astype(np.float32)
        img = np.expand_dims(img, axis=0)
        return img, pad

    def postprocess(self, image: np.ndarray, output: List[np.ndarray], pad: Tuple[int, int]) -> list:
        preds = np.squeeze(output[0]).T
        gain = min(self.input_height / self.img_height, self.input_width / self.img_width)
        preds[:, 0] -= pad[1]
        preds[:, 1] -= pad[0]

        conf_mask = np.max(preds[:, 4:], axis=1) >= self.confidence_thres
        preds = preds[conf_mask]
        if preds.shape[0] == 0:
            return []

        class_ids = np.argmax(preds[:, 4:], axis=1)
        scores = np.max(preds[:, 4:], axis=1)

        x, y, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        left = (x - w / 2) / gain
        top = (y - h / 2) / gain
        width = w / gain
        height = h / gain
        boxes = np.stack([left, top, width, height], axis=1).astype(np.int32)

        indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.confidence_thres, self.iou_thres)
        indices = np.array(indices).flatten() if len(indices) > 0 else []

        results = []
        for i in indices:
            box = convert_xywh_to_xyxy(boxes[i])
            results.append([box, float(scores[i]), int(class_ids[i])])
        return results

    def predict(self, image: np.ndarray) -> list:
        start_time = time.time()
        try:
            img_data, pad = self.preprocess(image)
            outputs = self.session.run(None, {self.input_name: img_data})
            results = self.postprocess(image, outputs, pad)
            model_logger.debug(f"[ONNX_Detector] latency={(time.time() - start_time) * 1000:.2f} ms")
            return results
        except Exception as exc:
            model_logger.error(f"[ONNX_Detector] inference failed: {exc}", exc_info=True)
            return []
