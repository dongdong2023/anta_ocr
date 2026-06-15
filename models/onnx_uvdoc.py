import cv2
import numpy as np

from utils.logger_util import MyLogger
from utils.onnx_runtime_util import create_session


model_logger = MyLogger().get_tag_logger("model")


class UnwarpModel:
    def __init__(self, onnx_model_path, use_gpu=True, gpu_id=0, gpu_mem_gb=0.3):
        self.session = create_session(
            onnx_model_path,
            use_gpu=use_gpu,
            gpu_id=gpu_id,
            gpu_mem_gb=gpu_mem_gb,
        )
        self.input_name = self.session.get_inputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        self.input_height = int(input_shape[2])
        self.input_width = int(input_shape[3])
        self.warmup_complete = False

        try:
            dummy_input = np.zeros((1, 3, self.input_height, self.input_width), dtype=np.float32)
            self.session.run(None, {self.input_name: dummy_input})
            self.warmup_complete = True
            model_logger.debug("[Warmup] Unwarp model pre-warmed successfully.")
        except Exception as exc:
            model_logger.warning(f"[Warmup] Failed to warm up unwarp model: {exc}")

    def preprocess(self, img: np.ndarray):
        img_resized = cv2.resize(img, (self.input_width, self.input_height), interpolation=cv2.INTER_AREA)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_input = (img_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        return np.ascontiguousarray(img_input)

    @staticmethod
    def bilinear_unwarping_opencv(warped_img, point_positions, img_size):
        h, w = img_size[1], img_size[0]
        grid = np.transpose(point_positions, (1, 2, 0))
        grid = cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR)
        grid = (grid + 1) * 0.5
        map_x = (grid[..., 0] * (w - 1)).astype(np.float32)
        map_y = (grid[..., 1] * (h - 1)).astype(np.float32)
        return cv2.remap(warped_img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def predict_and_unwarp(self, img: np.ndarray):
        img_input = self.preprocess(img)
        output = self.session.run(None, {self.input_name: img_input})[0][0]
        warped = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        unwarped = self.bilinear_unwarping_opencv(warped, output, (img.shape[1], img.shape[0]))
        return cv2.cvtColor((unwarped * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
