import argparse
import copy
import logging
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark OCR + template flow with OCR detector/recognizer timing details."
    )
    parser.add_argument("image_path", help="Path to the input OCR image.")
    parser.add_argument("--iterations", type=int, default=200, help="Number of timed runs. Default: 200.")
    parser.add_argument("--warmup", type=int, default=3, help="Warm-up runs before timing. Default: 3.")
    parser.add_argument(
        "--ocr-device",
        choices=("gpu", "cpu"),
        default="gpu",
        help="Run PaddleOCR det/rec ONNX on GPU or CPU. Other models keep config.yaml settings. Default: gpu.",
    )
    parser.add_argument(
        "--rec-batch-num",
        type=int,
        default=None,
        help="Override PaddleOCR recognition batch size for this benchmark.",
    )
    parser.add_argument(
        "--camera-result",
        action="append",
        default=[],
        help="Optional camera result string passed to get_ean_gs1. Can be specified multiple times.",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional log file path. Default: logs/ocr_detail_benchmark_YYYYMMDD_HHMMSS.log.",
    )
    parser.add_argument(
        "--production-ocr",
        action="store_true",
        help=(
            "Use the original production ocr_predict/ocr_model_predict methods. "
            "This matches main-process OCR timing, but det/rec sub-timing will not be available."
        ),
    )
    return parser.parse_args()


def setup_logger(log_file):
    log_path = Path(log_file) if log_file else Path("logs") / (
        "ocr_detail_benchmark_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".log"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("ocr_detail_benchmark")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s.%(msecs)03d | %(message)s", "%Y%m%d %H:%M:%S")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return logger, log_path


def load_image(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    return image


def make_time_stats():
    return {
        "total": 0.0,
        "qr_cls": 0.0,
        "seg_model": 0.0,
        "template_cls": 0.0,
        "ocr_model": 0.0,
        "ean": 0.0,
        "other": 0.0,
    }


def calculate_other_time(time_stats):
    return time_stats["total"] - (
        time_stats["qr_cls"]
        + time_stats["seg_model"]
        + time_stats["template_cls"]
        + time_stats["ocr_model"]
        + time_stats["ean"]
    )


def patch_ocr_predict_with_detail(processor):
    from models.onnxocr.predict_system import sorted_boxes
    from models.onnxocr.utils import get_minarea_rect_crop, get_rotate_crop_image

    def detailed_ocr_predict(image):
        model = processor.pipeline.model
        detail = {
            "ocr_det": 0.0,
            "ocr_crop": 0.0,
            "ocr_rec": 0.0,
        "ocr_filter": 0.0,
        "box_count": 0,
        "rec_batch_count": 0,
        "rec_batch_times_ms": [],
    }

        ori_im = image.copy()

        start = time.perf_counter()
        dt_boxes = model.text_detector(image)
        detail["ocr_det"] = time.perf_counter() - start
        if dt_boxes is None:
            processor._last_ocr_detail = detail
            return []

        start = time.perf_counter()
        dt_boxes = sorted_boxes(dt_boxes)
        img_crop_list = []
        for box in dt_boxes:
            tmp_box = copy.deepcopy(box)
            if model.args.det_box_type == "quad":
                img_crop = get_rotate_crop_image(ori_im, tmp_box)
            else:
                img_crop = get_minarea_rect_crop(ori_im, tmp_box)
            img_crop_list.append(img_crop)
        detail["ocr_crop"] = time.perf_counter() - start
        detail["box_count"] = len(img_crop_list)
        rec_batch_num = getattr(model.text_recognizer, "rec_batch_num", 1) or 1
        detail["rec_batch_count"] = (len(img_crop_list) + rec_batch_num - 1) // rec_batch_num

        if model.use_angle_cls:
            img_crop_list, _ = model.text_classifier(img_crop_list)

        rec_res, rec_batch_times = timed_text_recognizer(model.text_recognizer, img_crop_list)
        detail["ocr_rec"] = sum(rec_batch_times) / 1000.0
        detail["rec_batch_times_ms"] = rec_batch_times

        start = time.perf_counter()
        filter_boxes, filter_rec_res = [], []
        for box, rec_result in zip(dt_boxes, rec_res):
            _, score = rec_result
            if score >= model.drop_score:
                filter_boxes.append(box)
                filter_rec_res.append(rec_result)
        rec_boxes = [line for line in filter_boxes]
        rec_texts = [line[0] for line in filter_rec_res]
        ocr_results = processor.convert_ocr_results_to_json(rec_texts, rec_boxes)
        merged_results = processor.merge_adjacent_boxes(ocr_results)
        detail["ocr_filter"] = time.perf_counter() - start
        processor._last_ocr_detail = detail
        return merged_results

    import models.ai_model_processor as ai_module

    def detailed_ocr_model_predict(image, class_id, barcode_dict):
        detail = {
            "uvdoc": 0.0,
            "angle_cls": 0.0,
            "ocr_total": 0.0,
            "ocr_det": 0.0,
            "ocr_crop": 0.0,
            "ocr_rec": 0.0,
            "ocr_filter": 0.0,
            "layout": 0.0,
            "matching": 0.0,
            "box_count": 0,
            "rec_batch_count": 0,
        }
        processor._last_ocr_detail = detail

        if processor.config["Model"]["uvdoc"]["model_use"]:
            start = time.perf_counter()
            image = processor.uvdoc_model.predict_and_unwarp(image)
            detail["uvdoc"] = time.perf_counter() - start

        start = time.perf_counter()
        image = processor.doc_cls_predict(image)
        detail["angle_cls"] = time.perf_counter() - start

        start = time.perf_counter()
        ocr_results = processor.ocr_predict(image)
        detail.update(getattr(processor, "_last_ocr_detail", {}))
        detail["ocr_total"] = time.perf_counter() - start

        start = time.perf_counter()
        doc_layout_results = processor.doc_layout_model.predict(image)
        if processor.enable_save:
            ai_module.save_image_with_check(image, "images/order", str(time.time()))
            img_draw = ai_module.draw_boxes(image, doc_layout_results)
            ai_module.save_image_with_check(img_draw, "images/order_det", str(time.time()))
        filtered_layouts = ai_module.filter_best_layout_per_class(doc_layout_results)
        detail["layout"] = time.perf_counter() - start

        start = time.perf_counter()
        result_dict = processor.match_layout_with_ocr(filtered_layouts, ocr_results)
        parsed = ai_module.parse_ocr_result(result_dict, class_id, barcode_dict)
        detail["matching"] = time.perf_counter() - start
        processor._last_ocr_detail = detail
        processor._ocr_detail_runs.append(detail)
        return parsed

    processor.convert_ocr_results_to_json = ai_module.convert_ocr_results_to_json
    processor.merge_adjacent_boxes = ai_module.merge_adjacent_boxes
    processor.ocr_predict = detailed_ocr_predict
    processor.ocr_model_predict = detailed_ocr_model_predict


def run_once(processor, image, camera_result):
    time_stats = make_time_stats()
    processor._ocr_detail_runs = []
    start = time.perf_counter()
    result = processor._handle_ocr_and_segmentation(camera_result, image, time_stats)
    time_stats["total"] = time.perf_counter() - start
    time_stats["other"] = calculate_other_time(time_stats)
    detail = summarize_ocr_details(getattr(processor, "_ocr_detail_runs", []))
    return result, time_stats, detail


def timed_text_recognizer(text_recognizer, img_list):
    img_num = len(img_list)
    width_list = []
    for img in img_list:
        width_list.append(img.shape[1] / float(img.shape[0]))
    indices = np.argsort(np.array(width_list))
    rec_res = [["", 0.0]] * img_num
    batch_num = text_recognizer.rec_batch_num
    rec_batch_times = []

    for beg_img_no in range(0, img_num, batch_num):
        end_img_no = min(img_num, beg_img_no + batch_num)
        norm_img_batch = []
        img_c, img_h, img_w = text_recognizer.rec_image_shape[:3]
        max_wh_ratio = img_w / img_h
        for ino in range(beg_img_no, end_img_no):
            h, w = img_list[indices[ino]].shape[0:2]
            wh_ratio = w * 1.0 / h
            max_wh_ratio = max(max_wh_ratio, wh_ratio)
        for ino in range(beg_img_no, end_img_no):
            norm_img = text_recognizer.resize_norm_img(img_list[indices[ino]], max_wh_ratio)
            norm_img = norm_img[np.newaxis, :]
            norm_img_batch.append(norm_img)

        norm_img_batch = np.concatenate(norm_img_batch)
        norm_img_batch = norm_img_batch.copy()
        input_feed = text_recognizer.get_input_feed(text_recognizer.rec_input_name, norm_img_batch)

        start = time.perf_counter()
        outputs = text_recognizer.rec_onnx_session.run(
            text_recognizer.rec_output_name, input_feed=input_feed
        )
        rec_batch_times.append((time.perf_counter() - start) * 1000.0)

        preds = outputs[0]
        rec_result = text_recognizer.postprocess_op(preds)
        for rno in range(len(rec_result)):
            rec_res[indices[beg_img_no + rno]] = rec_result[rno]

    return rec_res, rec_batch_times


def summarize_ocr_details(details):
    summary = {
        "uvdoc": 0.0,
        "angle_cls": 0.0,
        "ocr_total": 0.0,
        "ocr_det": 0.0,
        "ocr_crop": 0.0,
        "ocr_rec": 0.0,
        "ocr_filter": 0.0,
        "layout": 0.0,
        "matching": 0.0,
        "box_count": 0,
        "rec_batch_count": 0,
        "rec_batch_times_ms": [],
        "ocr_call_count": len(details),
    }
    for detail in details:
        for key in (
            "uvdoc",
            "angle_cls",
            "ocr_total",
            "ocr_det",
            "ocr_crop",
            "ocr_rec",
            "ocr_filter",
            "layout",
            "matching",
        ):
            summary[key] += detail.get(key, 0.0)
        summary["box_count"] += detail.get("box_count", 0)
        summary["rec_batch_count"] += detail.get("rec_batch_count", 0)
        summary["rec_batch_times_ms"].extend(detail.get("rec_batch_times_ms", []))
    return summary


def run_warmup(processor, image, camera_result, warmup, logger):
    if warmup <= 0:
        return
    logger.info("warmup_start runs=%d", warmup)
    for index in range(1, warmup + 1):
        result, stats, detail = run_once(processor, image, camera_result)
        logger.info(
            "warmup_run=%d/%d total_ms=%.3f ocr_model_ms=%.3f det_ms=%.3f rec_ms=%.3f box_count=%d rec_batches=%d box_model=%s ocr_items=%d",
            index,
            warmup,
            stats["total"] * 1000.0,
            stats["ocr_model"] * 1000.0,
            detail.get("ocr_det", 0.0) * 1000.0,
            detail.get("ocr_rec", 0.0) * 1000.0,
            detail.get("box_count", 0),
            detail.get("rec_batch_count", 0),
            result.get("boxModel"),
            len(result.get("ocr", [])),
        )
    logger.info("warmup_done")


def run_benchmark(processor, image, camera_result, iterations, logger):
    total_values = []
    ocr_values = []
    det_values = []
    rec_values = []
    seg_values = []
    template_values = []
    logger.info("benchmark_start iterations=%d", iterations)
    for index in range(1, iterations + 1):
        result, stats, detail = run_once(processor, image, camera_result)

        total_ms = stats["total"] * 1000.0
        ocr_ms = stats["ocr_model"] * 1000.0
        seg_ms = stats["seg_model"] * 1000.0
        template_ms = stats["template_cls"] * 1000.0
        det_ms = detail.get("ocr_det", 0.0) * 1000.0
        crop_ms = detail.get("ocr_crop", 0.0) * 1000.0
        rec_ms = detail.get("ocr_rec", 0.0) * 1000.0
        filter_ms = detail.get("ocr_filter", 0.0) * 1000.0
        total_values.append(total_ms)
        ocr_values.append(ocr_ms)
        seg_values.append(seg_ms)
        template_values.append(template_ms)
        det_values.append(det_ms)
        rec_values.append(rec_ms)

        logger.info(
            (
                "run=%d/%d total_ms=%.3f ocr_model_ms=%.3f ocr_avg_ms=%.3f "
                "uvdoc_ms=%.3f angle_ms=%.3f ocr_total_ms=%.3f det_ms=%.3f det_avg_ms=%.3f "
                "crop_ms=%.3f rec_ms=%.3f rec_avg_ms=%.3f filter_ms=%.3f layout_ms=%.3f matching_ms=%.3f "
                "seg_ms=%.3f template_cls_ms=%.3f box_count=%d rec_batches=%d rec_batch_times_ms=%s "
                "box_model=%s ocr_items=%d"
            ),
            index,
            iterations,
            total_ms,
            ocr_ms,
            average(ocr_values),
            detail.get("uvdoc", 0.0) * 1000.0,
            detail.get("angle_cls", 0.0) * 1000.0,
            detail.get("ocr_total", 0.0) * 1000.0,
            det_ms,
            average(det_values),
            crop_ms,
            rec_ms,
            average(rec_values),
            filter_ms,
            detail.get("layout", 0.0) * 1000.0,
            detail.get("matching", 0.0) * 1000.0,
            seg_ms,
            template_ms,
            detail.get("box_count", 0),
            detail.get("rec_batch_count", 0),
            format_batch_times(detail.get("rec_batch_times_ms", [])),
            result.get("boxModel"),
            len(result.get("ocr", [])),
        )

    logger.info(
        (
            "benchmark_summary runs=%d total_avg_ms=%.3f total_min_ms=%.3f total_max_ms=%.3f total_median_ms=%.3f total_p95_ms=%.3f "
            "seg_avg_ms=%.3f seg_max_ms=%.3f seg_p95_ms=%.3f template_avg_ms=%.3f template_max_ms=%.3f template_p95_ms=%.3f "
            "ocr_avg_ms=%.3f ocr_min_ms=%.3f ocr_max_ms=%.3f ocr_median_ms=%.3f ocr_p95_ms=%.3f "
            "det_avg_ms=%.3f det_max_ms=%.3f det_p95_ms=%.3f rec_avg_ms=%.3f rec_max_ms=%.3f rec_p95_ms=%.3f"
        ),
        len(ocr_values),
        average(total_values),
        min(total_values),
        max(total_values),
        statistics.median(total_values),
        percentile(total_values, 95),
        average(seg_values),
        max(seg_values),
        percentile(seg_values, 95),
        average(template_values),
        max(template_values),
        percentile(template_values, 95),
        average(ocr_values),
        min(ocr_values),
        max(ocr_values),
        statistics.median(ocr_values),
        percentile(ocr_values, 95),
        average(det_values),
        max(det_values),
        percentile(det_values, 95),
        average(rec_values),
        max(rec_values),
        percentile(rec_values, 95),
    )


def average(values):
    return sum(values) / len(values) if values else 0.0


def format_batch_times(values):
    return "[" + ",".join(f"{value:.3f}" for value in values) + "]"


def percentile(values, percent):
    sorted_values = sorted(values)
    if not sorted_values:
        return 0.0
    index = int(round((percent / 100.0) * (len(sorted_values) - 1)))
    return sorted_values[index]


def main():
    args = parse_args()
    logger, log_path = setup_logger(args.log_file)
    image_path = Path(args.image_path)
    image = load_image(image_path)

    logger.info("loading_models_start")
    from models.ai_model_processor import AIModelProcessor
    from models.onnx_ocr import OcrInferencer

    processor = AIModelProcessor()
    if args.ocr_device == "cpu":
        logger.info("switch_ocr_pipeline_to_cpu_start")
        processor.pipeline = OcrInferencer(use_angle_cls=False, use_gpu=False)
        logger.info("switch_ocr_pipeline_to_cpu_done")
    if args.rec_batch_num is not None:
        if args.rec_batch_num <= 0:
            raise ValueError("--rec-batch-num must be greater than 0")
        old_batch_num = processor.pipeline.model.text_recognizer.rec_batch_num
        processor.pipeline.model.text_recognizer.rec_batch_num = args.rec_batch_num
        logger.info("override_rec_batch_num old=%d new=%d", old_batch_num, args.rec_batch_num)
    if args.production_ocr:
        logger.info("detail_patch=off production_ocr=on")
    else:
        patch_ocr_predict_with_detail(processor)
        logger.info("detail_patch=on production_ocr=off")
    logger.info("loading_models_done")
    logger.info(
        "config image=%s iterations=%d warmup=%d ocr_device=%s image_shape=%s camera_result_count=%d production_ocr=%s log_file=%s",
        image_path,
        args.iterations,
        args.warmup,
        args.ocr_device,
        image.shape,
        len(args.camera_result),
        args.production_ocr,
        log_path,
    )

    run_warmup(processor, image, args.camera_result, args.warmup, logger)
    run_benchmark(processor, image, args.camera_result, args.iterations, logger)


if __name__ == "__main__":
    main()
