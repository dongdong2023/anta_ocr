import cv2
import re
import subprocess
import threading
import time
import numpy as np


from models.onnx_uvdoc import UnwarpModel
from models.onnx_ocr import OcrInferencer
from models.onnx_detector import ONNX_Detector
from models.onnx_classification import ONNX_Classification
from utils.logger_util import MyLogger, get_model_timing_logger
from utils.config_util import get_config
from utils.model_utils import warmup
from utils.img_utils import save_image_with_check,draw_boxes

model_logger = MyLogger().get_tag_logger("model")
model_timing_logger = get_model_timing_logger()
pattern = re.compile(r"^Datacode;[AB];(\d+,){7}\d+$")
_gpu_status_lock = threading.Lock()
_gpu_status_cache = {"text": "gpu_status=pending", "updated_at": 0.0, "refreshing": False}
_GPU_STATUS_TTL_SEC = 2.0


def _query_gpu_status():
    cmd = [
        "nvidia-smi",
        "--query-gpu=pstate,temperature.gpu,power.draw,utilization.gpu,memory.used,memory.total,clocks.sm",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True, timeout=2)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "nvidia-smi failed")
    line = completed.stdout.strip().splitlines()[0]
    values = [part.strip() for part in line.split(",")]
    if len(values) != 7:
        raise RuntimeError(f"unexpected nvidia-smi output: {line}")
    pstate, temp, power, util, mem_used, mem_total, sm_clock = values
    return (
        f"gpu_pstate={pstate} gpu_temp_c={temp} gpu_power_w={power} "
        f"gpu_util_pct={util} gpu_mem_mb={mem_used}/{mem_total} gpu_sm_clock_mhz={sm_clock}"
    )


def _refresh_gpu_status_async():
    try:
        text = _query_gpu_status()
    except Exception as exc:
        text = f"gpu_status_error={type(exc).__name__}:{exc}"
    with _gpu_status_lock:
        _gpu_status_cache["text"] = text
        _gpu_status_cache["updated_at"] = time.perf_counter()
        _gpu_status_cache["refreshing"] = False


def get_cached_gpu_status():
    now = time.perf_counter()
    with _gpu_status_lock:
        text = _gpu_status_cache["text"]
        is_stale = now - _gpu_status_cache["updated_at"] > _GPU_STATUS_TTL_SEC
        if is_stale and not _gpu_status_cache["refreshing"]:
            _gpu_status_cache["refreshing"] = True
            threading.Thread(target=_refresh_gpu_status_async, daemon=True).start()
        return text


def merge_adjacent_boxes(ocr_list, y_threshold=4):
    merged = []
    used = set()

    for i, a in enumerate(ocr_list):
        if i in used:
            continue

        text_a, box_a = a['text'], a['bbox']
        x1a, y1a, x2a, y2a = box_a
        cy_a = (y1a + y2a) / 2

        merged_text = text_a
        merged_box = list(box_a)

        for j in range(i + 1, len(ocr_list)):
            if j in used:
                continue

            text_b, box_b = ocr_list[j]['text'], ocr_list[j]['bbox']
            x1b, y1b, x2b, y2b = box_b
            cy_b = (y1b + y2b) / 2

            # 判断垂直方向是否在同一水平线上
            if abs(cy_a - cy_b) <= y_threshold:
                # 判断是否 x 重叠或间距为1
                horizontally_close = (
                        x1b <= merged_box[2] and x2b >= merged_box[0] or  # 重叠
                        abs(x1b - merged_box[2]) <= 1 or abs(x2b - merged_box[0]) <= 1  # 紧邻
                )

                if horizontally_close:
                    # 合并文本
                    merged_text += ' ' + text_b
                    # 合并 bbox：取包围框
                    merged_box = [
                        min(merged_box[0], x1b),
                        min(merged_box[1], y1b),
                        max(merged_box[2], x2b),
                        max(merged_box[3], y2b)
                    ]
                    used.add(j)

        merged.append({'text': merged_text, 'bbox': merged_box})
        used.add(i)

    return merged


def convert_ocr_results_to_json(rec_texts, rec_boxes):
    """
    将 OCR 输出转换为标准 JSON 格式列表。
    每项包括：文本内容 'text' 和矩形框 'bbox'（格式：[x_min, y_min, x_max, y_max]）
    """
    ocr_results = []
    for text, box in zip(rec_texts, rec_boxes):
        if text.strip():  # 跳过空文本
            box_array = np.array(box, dtype=np.int32)
            x_coords = box_array[:, 0]
            y_coords = box_array[:, 1]

            # 获取左上角和右下角坐标
            x_min, y_min = np.min(x_coords), np.min(y_coords)
            x_max, y_max = np.max(x_coords), np.max(y_coords)

            # 构造矩形框 [x1, y1, x2, y2]
            bbox = [int(x_min), int(y_min), int(x_max), int(y_max)]
            ocr_results.append({'text': text, 'bbox': bbox})
    return ocr_results


def filter_best_layout_per_class(layout_results):
    """
    保留 layout_results 中每个类别得分最高的一个 box。
    :param layout_results: List of (box, score, class_idx)
    :return: Filtered list with best box per class
    """
    best_layouts = {}  # class_idx -> (box, score)

    for box, score, class_idx in layout_results:
        if class_idx not in best_layouts or score > best_layouts[class_idx][1]:
            best_layouts[class_idx] = (box, score)

    # 将结果还原为原始格式 [(box, score, class_idx), ...]
    return [(box, score, class_idx) for class_idx, (box, score) in best_layouts.items()]


def parse_ocr_result(data, class_id, barcode_dict):
    barcode_dict["scanModel"] = class_id

    # PO - 提取纯数字项
    po_items = data.get("PO", [])
    barcode_dict["PO"] = next((item["text"] for item in po_items if item["text"].isdigit()), None)

    # qty - 提取纯数字项
    qty_items = data.get("qty", [])
    if qty_items:
        # 为每个项添加中线 Y 坐标
        for item in qty_items:
            y1, y2 = item["bbox"][1], item["bbox"][3]
            item["cy"] = (y1 + y2) / 2

        # 按中线 Y 坐标排序
        sorted_items = sorted(qty_items, key=lambda x: x["cy"])

        # 按Y聚类分组（设定一个阈值）
        lines = []
        current_line = [sorted_items[0]]

        for item in sorted_items[1:]:
            if abs(item["cy"] - current_line[-1]["cy"]) <= 5:  # 行间距阈值
                current_line.append(item)
            else:
                lines.append(current_line)
                current_line = [item]
        lines.append(current_line)

        # 如果有第二行，从第二行中找纯数字
        if len(lines) >= 2:
            barcode_dict["qty"] = " ".join(i["text"] for i in lines[1])
        else:
            barcode_dict["qty"] = " ".join(i["text"] for i in lines[0])
    else:
        barcode_dict["qty"] = None

    # size - 如果有两行，取第二行的text；否则为None
    size_items = data.get("size", [])
    barcode_dict["size"] = size_items[1]["text"] if len(size_items) >= 2 else None

    # EAN - 连接所有text后提取12位数字
    ean_text = "".join([item["text"] for item in data.get("EAN", [])])
    # 保留字母、数字和括号
    ean_cleaned = re.sub(r"[^0-9()]", "", ean_text)
    if "EAN" not in barcode_dict:
        barcode_dict["EAN"] = ean_cleaned or None

    # goodNo - 拼接所有text作为完整货号
    good_no_items = data.get("goodNo", [])
    if good_no_items:
        # 为每个项计算中线 Y 坐标
        for item in good_no_items:
            y1, y2 = item["bbox"][1], item["bbox"][3]
            item["cy"] = (y1 + y2) / 2

        # 按 Y 坐标排序
        sorted_items = sorted(good_no_items, key=lambda x: x["cy"])

        # 分行（使用行间距阈值进行聚类）
        lines = []
        current_line = [sorted_items[0]]

        for item in sorted_items[1:]:
            if abs(item["cy"] - current_line[-1]["cy"]) <= 5:  # 阈值可调
                current_line.append(item)
            else:
                lines.append(current_line)
                current_line = [item]
        lines.append(current_line)

        # 拼接文本：同一行空格连接，不同行换行连接
        joined_lines = [" ".join(i["text"] for i in line) for line in lines]
        barcode_dict["goodNo"] = "\n".join(joined_lines)
    else:
        barcode_dict["goodNo"] = None

    # GS1 - 提取第一个text，去除所有非字母数字字符
    if "GS1" not in barcode_dict:
        gs1_raw = data.get("GS1", [])
        if gs1_raw:
            clean_gs1 = re.sub(r'[^A-Za-z0-9]', '', gs1_raw[0]["text"])
            barcode_dict["GS1"] = clean_gs1
        else:
            barcode_dict["GS1"] = None

    return barcode_dict


def rotate_image(image, angle):
    rotations = {
        0: lambda img: img,
        90: lambda img: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
        180: lambda img: cv2.rotate(img, cv2.ROTATE_180),
        270: lambda img: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
    }
    return rotations.get(angle, lambda img: img)(image)


def _log_ocr_time_statistics(time_stats):
    model_logger.debug("=== OCR模型内部执行时间统计 ===")
    for key, val in time_stats.items():
        model_logger.debug(f"{key}: {val:.3f}s")


def get_ean_gs1(left_result, order_box):
    try:
        x1, y1, x2, y2 = map(int, order_box)  # 确保是整数
        barcode_dict = {}
        for result in left_result:
            coords = list(map(int, result.split(';')[-1].split(',')))
            barcode_text = result.split(';')[1]
            if coords[0] > x1 and coords[1] > y1 and coords[2] < x2 and coords[3] < y2:
                if len(barcode_text) < 20:
                    barcode_dict['EAN'] = barcode_text
                else:
                    barcode_dict['GS1'] = barcode_text
        if 'EAN' not in barcode_dict and 'GS1' in barcode_dict:
            # GS1 AI "01" prefixes the GTIN; use its first 13 data digits as EAN.
            if len(barcode_dict['GS1']) >= 24:
                barcode_dict['EAN'] = barcode_dict['GS1'][3:16]
            else:
                barcode_dict['EAN'] = barcode_dict['GS1'][2:15]

        return barcode_dict
    except Exception as e:
        model_logger.error(f"Error in get_ean_gs1: {e}")
        return {}


def _log_time_statistics(time_stats):
    """记录时间统计信息并保存到 Excel"""
    model_logger.debug("=== 模型执行时间统计 ===")
    model_logger.debug(f"总执行时间: {time_stats['total']:.3f}s")
    model_logger.debug(f"QR分类模型: {time_stats['qr_cls']:.3f}s")
    model_logger.debug(f"分割模型: {time_stats['seg_model']:.3f}s")
    model_logger.debug(f"模板分类模型: {time_stats['template_cls']:.3f}s")
    model_logger.debug(f"OCR模型: {time_stats['ocr_model']:.3f}s")
    model_logger.debug(f"ean: {time_stats['ean']:.3f}s")

    # 计算其他处理时间
    other_time = time_stats['total'] - (
            time_stats['qr_cls'] + time_stats['seg_model'] +
            time_stats['template_cls'] + time_stats['ocr_model'] + time_stats['ean']
    )
    model_logger.debug(f"其他处理时间: {other_time:.3f}s")


def write_model_timing_statistics(time_stats):
    other_time = calculate_other_model_time(time_stats)
    model_timing_logger.debug(
        f"[MODEL_TIMING] total={time_stats['total']:.3f}s "
        f"qr_cls={time_stats['qr_cls']:.3f}s seg_model={time_stats['seg_model']:.3f}s "
        f"template_cls={time_stats['template_cls']:.3f}s ocr_model={time_stats['ocr_model']:.3f}s "
        f"ean={time_stats['ean']:.3f}s other={other_time:.3f}s"
    )


def calculate_other_model_time(time_stats):
    return time_stats['total'] - (
        time_stats['qr_cls']
        + time_stats['seg_model']
        + time_stats['template_cls']
        + time_stats['ocr_model']
        + time_stats['ean']
    )


def write_ocr_timing_statistics(time_stats):
    timing_text = " ".join(f"{key}={val:.3f}s" for key, val in time_stats.items())
    model_timing_logger.debug(f"[OCR_TIMING] {timing_text}")


class AIModelProcessor:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(AIModelProcessor, cls).__new__(cls)  # 不传递 args 和 kwargs
        return cls._instance

    def __init__(self):
        if hasattr(self, 'initialized') and self.initialized:
            return
        self.initialized = True  # 标记为已初始化
        self.config = get_config()
        self.enable_save = self.config["save_img"]
        self.last_model_timing = {}
        self.last_ocr_model_detail_text = ""
        self.last_ocr_predict_detail_text = ""
        self._load_models()
        model_logger.debug("All models loaded successfully.")

    def _load_models(self):
        class_names = ["A", "B"]
        self.pipeline = OcrInferencer(use_angle_cls=False, use_gpu=self.config['Model']['use_gpu'])
        self.qr_cls_model = warmup(ONNX_Classification, self.config['Model']['qr_cls']['model_path'], class_names,
                                   self.config['Model']['use_gpu'])
        self.template_cls_model = warmup(ONNX_Classification, self.config['Model']['template_cls']['model_path'],
                                         class_names, self.config['Model']['use_gpu'])
        self.seg_model = warmup(ONNX_Detector, self.config['Model']['seg']['model_path'],
                                self.config['Model']['seg']['imgsz'], self.config['Model']['seg']['conf'],
                                self.config['Model']['seg']['iou'], self.config['Model']['use_gpu'])
        if self.config['Model']['uvdoc']['model_use']:
            self.uvdoc_model = UnwarpModel(
                self.config['Model']['uvdoc']['model_path'],
                use_gpu=self.config['Model']['use_gpu'],
            )
        self.doc_cls_model = warmup(ONNX_Classification, self.config['Model']['angle_cls']['model_path'],
                                    ["0", "180", "270", "90"], self.config['Model']['use_gpu'])

        self.doc_layout_model = warmup(ONNX_Detector,
                                       self.config['Model']['doc_detection']['model_path'],
                                       self.config['Model']['doc_detection']['imgsz'],
                                       self.config['Model']['doc_detection']['conf'],
                                       self.config['Model']['doc_detection']['iou'],
                                       self.config['Model']['use_gpu'])

        self.classes = ['PO', 'qty', 'size', 'EAN', 'GS1', 'goodNo']


    def predict(self, input_img, json_message):
        # 初始化时间统计字典
        time_stats = {
            'total': 0,
            'qr_cls': 0,
            'seg_model': 0,
            'template_cls': 0,
            'ocr_model': 0,
            'ean': 0,
            'other': 0
        }
        total_start_time = time.time()
        try:
            ocr_camera = self.config["Camera"]["ocr_camera"]
            camera_result = json_message.get(ocr_camera)
            if camera_result is None:
                return {'boxModel': 2}  # 没有检测到物体，返回 boxModel 2

            if input_img is None:
                raise ValueError("Failed to read OCR image")

            # QR 识别
            if any(pattern.match(value) for value in camera_result):
                model_logger.debug(f"Camera '{ocr_camera}' contains Datacode payloads")
                return self._handle_qr(camera_result, input_img, time_stats)

            # OCR识别 + 模板分类
            model_logger.debug(f"Camera '{ocr_camera}' uses OCR and barcode segmentation flow")
            return self._handle_ocr_and_segmentation(camera_result, input_img, time_stats)
        except Exception as e:
            model_logger.error(f"Error during model inference: {e}", exc_info=True)
            return {'boxModel': 2}
        finally:
            # 确保总时间被记录
            time_stats['total'] = time.time() - total_start_time
            self.last_model_timing = dict(time_stats)
            self.last_model_timing['other'] = calculate_other_model_time(time_stats)
            write_model_timing_statistics(time_stats)

    def _handle_qr(self, left_result, input_img, time_stats):
        message = {'boxModel': 2}
        try:
            for value in left_result:
                if not value.startswith("Datacode;A") and not value.startswith("Datacode;B"):
                    continue  # 过滤非 A/B 的项

                # 提取坐标
                coords = list(map(int, value.split(';')[-1].split(',')))
                x_vals = coords[::2]
                y_vals = coords[1::2]
                x_min, y_min = min(x_vals), min(y_vals)

                # 截取 QR 区域
                qconf = self.config['QR_image']
                img_h, img_w = input_img.shape[:2]
                y1 = max(0, y_min - qconf['y_min'])
                y2 = min(img_h, y_min + qconf['y_max'])
                x1 = max(0, x_min + qconf['x_min'])
                x2 = min(img_w, x_min + qconf['x_max'])
                if y1 >= y2 or x1 >= x2:
                    model_logger.warning(
                        f"Skip invalid QR crop bounds={(x1, y1, x2, y2)} for image shape={(img_w, img_h)}"
                    )
                    continue
                qr_img = input_img[
                         y1:y2,
                         x1:x2,
                         :]
                if qr_img.size == 0:
                    model_logger.warning("Skip empty QR crop after bounds adjustment")
                    continue

                # OCR 分类 - 统计时间
                qr_start_time = time.time()
                class_id, confidence, class_name = self.qr_cls_model.predict(qr_img)
                time_stats['qr_cls'] += time.time() - qr_start_time

                # 判断 QR 结果概率
                message['boxModel'] = 1
                message['stampAB'] = class_name

                if self.enable_save:
                    save_dir = 'images/B' if class_id else 'images/A'
                    save_image_with_check(qr_img, save_dir, str(time.time()))
        except Exception as e:
            model_logger.error(f"QR handling failed: {e}", exc_info=True)
        return message

    def _handle_ocr_and_segmentation(self, left_result, input_img, time_stats):
        message = {'boxModel': 2}
        try:
            seg_start_time = time.time()
            # x1 y1 x2 y2
            roi = self.config['Model']['seg']['roi']
            roi_img = input_img[roi[1]:roi[3], roi[0]:roi[2], :]
            det_results = self.seg_model.predict(roi_img)
            time_stats['seg_model'] = time.time() - seg_start_time
            if self.enable_save:
                save_image_with_check(input_img, 'images/seg', str(time.time()))
                img_draw=draw_boxes(roi_img, det_results)
                save_image_with_check(img_draw, 'images/seg_det', str(time.time()))

            if det_results:
                ocr_results = []
                pad = self.config['Model']['seg']['pad']
                h, w = input_img.shape[:2]

                for r in det_results:
                    x1, y1, x2, y2 = map(int, r[0])
                    crop_width, crop_height = x2 - x1, y2 - y1
                    model_logger.debug(f"Crop size: {crop_width}x{crop_height}")
                    if crop_width * crop_height <= self.config['order_size'][0] or crop_width * crop_height >= self.config['order_size'][1]:
                        continue

                    # 扩展边界
                    x1, y1 = max(x1 - pad, 0), max(y1 - pad, 0)
                    x2, y2 = min(x2 + pad, w), min(y2 + pad, h)

                    cls_img = roi_img[y1:y2, x1:x2, :]
                    if self.enable_save:
                        save_image_with_check(cls_img, 'images/cls', str(time.time()))
                    # try:
                    template_start_time = time.time()
                    class_id, confidence, class_name = self.template_cls_model.predict(cls_img)
                    model_logger.debug(f"Template class: {class_name} with confidence {confidence:.4f}")
                    time_stats['template_cls'] += time.time() - template_start_time

                    if class_id > 0:
                        continue
                    ean_start_time = time.time()
                    barcode_dict = get_ean_gs1(left_result, [x1 + roi[0], y1 + roi[1], x2 + roi[0], y2 + roi[1]])
                    time_stats['ean'] += time.time() - ean_start_time

                    ocr_start_time = time.time()
                    result = self.ocr_model_predict(cls_img, class_id, barcode_dict)
                    time_stats['ocr_model'] += time.time() - ocr_start_time

                    ocr_results.append(result)

                if ocr_results:
                    message['boxModel'] = 3
                    message['ocr'] = ocr_results
        except Exception as e:
            model_logger.error(f"OCR and segmentation handling failed: {e}", exc_info=True)

        return message
    def doc_cls_predict(self, image):
            try:
                class_id, confidence, class_name = self.doc_cls_model.predict(image)
                return rotate_image(image, int(class_name))
            except Exception as e:
                model_logger.error(f"Document classification failed: {e}", exc_info=True)
                return image  # Fallback: 原图不旋转

    def _get_ocr_provider_summary(self):
        try:
            model = self.pipeline.model
            det_providers = model.text_detector.det_onnx_session.get_providers()
            rec_providers = model.text_recognizer.rec_onnx_session.get_providers()
            rec_batch_num = model.text_recognizer.rec_batch_num
            return det_providers, rec_providers, rec_batch_num
        except Exception:
            return [], [], None

    def ocr_predict(self, image):
        total_start = time.perf_counter()
        infer_start = time.perf_counter()
        result = self.pipeline.infer(image)[0]
        infer_time = time.perf_counter() - infer_start
        box_count = len(result) if result is not None else 0

        rec_boxes = [line[0] for line in result]
        rec_texts = [line[1][0] for line in result]

        save_time = 0.0
        if self.enable_save:
            save_start = time.perf_counter()
            self.pipeline.save_result_img(image, result, str(time.time()) + '.jpg')
            save_time = time.perf_counter() - save_start

        convert_start = time.perf_counter()
        ocr_results = convert_ocr_results_to_json(rec_texts, rec_boxes)
        convert_time = time.perf_counter() - convert_start

        merge_start = time.perf_counter()
        merged_results = merge_adjacent_boxes(ocr_results)
        merge_time = time.perf_counter() - merge_start

        det_providers, rec_providers, rec_batch_num = self._get_ocr_provider_summary()
        gpu_status = get_cached_gpu_status()
        self.last_ocr_predict_detail_text = (
            f"ocr_predict_total={time.perf_counter() - total_start:.3f}s "
            f"infer={infer_time:.3f}s save={save_time:.3f}s convert={convert_time:.3f}s "
            f"merge={merge_time:.3f}s box_count={box_count} output_count={len(merged_results)} "
            f"image_shape={getattr(image, 'shape', None)} save_img={self.enable_save} "
            f"rec_batch_num={rec_batch_num} det_providers={det_providers} rec_providers={rec_providers} "
            f"{gpu_status}"
        )
        model_timing_logger.info(f"[OCR_PREDICT_DETAIL] {self.last_ocr_predict_detail_text}")
        return merged_results

    def match_layout_with_ocr(self, layout_results, ocr_results):
        """
        将 OCR 结果与 layout 分类框对齐，每个 class_name 映射到匹配的 OCR 列表。
        只匹配得分最高的 layout 框（你应在传入 layout_results 前调用 filter_best_layout_per_class）。
        """
        result_dict = {cls: [] for cls in self.classes}
        for box, score, class_idx in layout_results:
            if class_idx >= len(self.classes):
                continue  # 避免索引越界
            class_name = self.classes[class_idx]
            x1, y1, x2, y2 = box
            matched_ocr_list = []
            for ocr in ocr_results:
                bbox = ocr['bbox']
                cx = (bbox[0] + bbox[2]) / 2
                cy = (bbox[1] + bbox[3]) / 2
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    matched_ocr_list.append(ocr)

            result_dict[class_name] = matched_ocr_list

        return result_dict


    def ocr_model_predict(self,image, class_id, barcode_dict):
        time_stats = {'total': 0, 'uvdoc': 0, 'angle_cls': 0, 'ocr': 0, 'layout': 0, 'matching': 0}
        total_start_time = time.time()

        # 文档矫正模型
        if self.config['Model']['uvdoc']['model_use']:
            uvdoc_start_time = time.time()
            image = self.uvdoc_model.predict_and_unwarp(image)
            time_stats['uvdoc'] = time.time() - uvdoc_start_time

        # 角度分类模型
        angle_cls_start_time = time.time()
        image = self.doc_cls_predict(image)
        time_stats['angle_cls'] = time.time() - angle_cls_start_time

        # OCR识别
        ocr_start_time = time.time()
        ocr_results = self.ocr_predict(image)
        time_stats['ocr'] = time.time() - ocr_start_time

        # 文档布局检测
        layout_start_time = time.time()
        doc_layout_results = self.doc_layout_model.predict(image)
        if self.enable_save:
            save_image_with_check(image, 'images/order', str(time.time()))
            img_draw = draw_boxes(image, doc_layout_results)
            save_image_with_check(img_draw, 'images/order_det', str(time.time()))
        filtered_layouts = filter_best_layout_per_class(doc_layout_results)
        time_stats['layout'] = time.time() - layout_start_time

        # 结果匹配与解析
        matching_start_time = time.time()
        result_dict = self.match_layout_with_ocr(filtered_layouts, ocr_results)
        model_logger.debug(result_dict)
        parsed = parse_ocr_result(result_dict, class_id, barcode_dict)
        time_stats['matching'] = time.time() - matching_start_time

        # 计算总时间
        time_stats['total'] = time.time() - total_start_time

        # 记录时间统计
        self.last_ocr_model_detail_text = (
            f"ocr_model_total={time_stats['total']:.3f}s "
            f"ocr_model_uvdoc={time_stats['uvdoc']:.3f}s "
            f"ocr_model_angle_cls={time_stats['angle_cls']:.3f}s "
            f"ocr_model_ocr={time_stats['ocr']:.3f}s "
            f"ocr_model_layout={time_stats['layout']:.3f}s "
            f"ocr_model_matching={time_stats['matching']:.3f}s"
        )
        model_timing_logger.info(f"[OCR_MODEL_DETAIL] {self.last_ocr_model_detail_text}")
        write_ocr_timing_statistics(time_stats)

        return parsed






