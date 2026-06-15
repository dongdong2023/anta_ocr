import cv2
import numpy as np

from utils.logger_util import mylog
from utils.onnx_runtime_util import create_session


class ONNX_Classification:
    def __init__(self, onnx_model_path, class_names=None, use_gpu=True, gpu_id=0, gpu_mem_gb=0.5):
        self.session = create_session(
            onnx_model_path,
            use_gpu=use_gpu,
            gpu_id=gpu_id,
            gpu_mem_gb=gpu_mem_gb,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        self.input_height = int(input_shape[2])
        self.input_width = int(input_shape[3])
        self.class_names = class_names or []
        self.warmup_complete = False
        self._warm_up_model()

    def _warm_up_model(self):
        try:
            dummy_input = np.zeros((1, 3, self.input_height, self.input_width), dtype=np.float32)
            for _ in range(2):
                self.session.run(None, {self.input_name: dummy_input})
            self.warmup_complete = True
            mylog.info("[ONNX_Classification] model warm-up completed")
        except Exception as exc:
            mylog.error(f"Error during model warm-up: {exc}", exc_info=True)

    def preprocess(self, img):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.input_width, self.input_height), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        return np.expand_dims(img, axis=0)

    def predict(self, img):
        try:
            input_tensor = self.preprocess(img)
            output = self.session.run(None, {self.input_name: input_tensor})
            probs = output[0][0]

            if np.max(probs) > 1.0:
                probs = np.exp(probs) / np.sum(np.exp(probs))

            class_id = int(np.argmax(probs))
            confidence = float(probs[class_id])
            class_name = self.class_names[class_id] if self.class_names else f"class_{class_id}"
            return class_id, confidence, class_name
        except Exception as exc:
            mylog.error(f"Error during prediction: {exc}", exc_info=True)
            return -1, 0.0, "unknown"
