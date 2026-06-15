import argparse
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
        description="Benchmark AIModelProcessor OCR + template flow with RapidOCR replacing only OCR det/rec."
    )
    parser.add_argument("image_path", help="Path to the input OCR image.")
    parser.add_argument("--iterations", type=int, default=100, help="Number of timed runs. Default: 100.")
    parser.add_argument("--warmup", type=int, default=3, help="Warm-up runs before timing. Default: 3.")
    parser.add_argument(
        "--rapidocr-device",
        choices=("cpu", "gpu"),
        default="cpu",
        help="RapidOCR ONNXRuntime device. Default: cpu.",
    )
    parser.add_argument(
        "--rec-batch-num",
        type=int,
        default=6,
        help="RapidOCR recognition batch size. Default: 6.",
    )
    parser.add_argument(
        "--det-model",
        default="model_path/ppocrv5/det/det.onnx",
        help="RapidOCR detection model path.",
    )
    parser.add_argument(
        "--rec-model",
        default="model_path/ppocrv5/rec/rec.onnx",
        help="RapidOCR recognition model path.",
    )
    parser.add_argument(
        "--cls-model",
        default="model_path/angle_cls.onnx",
        help="RapidOCR classification model path. Initialized by RapidOCR even when disabled.",
    )
    parser.add_argument(
        "--rec-keys-path",
        default="model_path/ppocrv5/ppocrv5_dict.txt",
        help="RapidOCR recognition dictionary path. Use empty string to read model metadata.",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional log file path. Default: logs/rapidocr_template_benchmark_YYYYMMDD_HHMMSS.log.",
    )
    return parser.parse_args()


def setup_logger(log_file):
    log_path = Path(log_file) if log_file else Path("logs") / (
        "rapidocr_template_benchmark_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".log"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("rapidocr_template_benchmark")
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


def build_rapidocr(device, rec_batch_num, det_model, rec_model, cls_model, rec_keys_path):
    from rapidocr import RapidOCR

    use_cuda = device == "gpu"
    params = {
        "Global.model_root_dir": ".",
        "Global.use_cls": False,
        "Global.log_level": "error",
        "Det.model_path": det_model,
        "Rec.model_path": rec_model,
        "Rec.rec_batch_num": rec_batch_num,
        # RapidOCR initializes Cls even when calls disable cls; point it at a local model to avoid downloads.
        "Cls.model_path": cls_model,
        "EngineConfig.onnxruntime.intra_op_num_threads": 4,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "EngineConfig.onnxruntime.use_cuda": use_cuda,
        "EngineConfig.onnxruntime.cuda_ep_cfg.device_id": 0,
        "EngineConfig.onnxruntime.cuda_ep_cfg.arena_extend_strategy": "kNextPowerOfTwo",
        "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search": "HEURISTIC",
        "EngineConfig.onnxruntime.cuda_ep_cfg.do_copy_in_default_stream": True,
    }
    if rec_keys_path and rec_keys_path.lower() != "none":
        params["Rec.rec_keys_path"] = rec_keys_path
    return RapidOCR(params=params)


def patch_processor_ocr_with_rapidocr(processor, rapidocr_engine):
    import models.ai_model_processor as ai_module

    def rapidocr_predict(image):
        start = time.perf_counter()
        output = rapidocr_engine(image, use_cls=False)
        total = time.perf_counter() - start

        boxes = output.boxes if output.boxes is not None else []
        texts = output.txts if output.txts is not None else []
        scores = output.scores if output.scores is not None else []
        ocr_results = convert_rapidocr_results_to_json(texts, boxes)
        merged = ai_module.merge_adjacent_boxes(ocr_results)

        elapse_list = output.elapse_list or []
        det_sec = float(elapse_list[0]) if len(elapse_list) > 0 and elapse_list[0] is not None else 0.0
        rec_sec = float(elapse_list[2]) if len(elapse_list) > 2 and elapse_list[2] is not None else 0.0
        processor._last_rapidocr_detail = {
            "rapid_total": total,
            "rapid_elapse": float(output.elapse or 0.0),
            "rapid_det": det_sec,
            "rapid_rec": rec_sec,
            "box_count": len(boxes),
            "text_count": len(texts),
            "score_count": len(scores),
        }
        processor._rapidocr_detail_runs.append(dict(processor._last_rapidocr_detail))
        return merged

    processor.ocr_predict = rapidocr_predict


def convert_rapidocr_results_to_json(texts, boxes):
    ocr_results = []
    for text, box in zip(texts, boxes):
        if not str(text).strip():
            continue
        box_array = np.array(box, dtype=np.int32)
        x_coords = box_array[:, 0]
        y_coords = box_array[:, 1]
        bbox = [
            int(np.min(x_coords)),
            int(np.min(y_coords)),
            int(np.max(x_coords)),
            int(np.max(y_coords)),
        ]
        ocr_results.append({"text": str(text), "bbox": bbox})
    return ocr_results


def run_once(processor, image):
    time_stats = make_time_stats()
    processor._last_rapidocr_detail = {}
    processor._rapidocr_detail_runs = []
    start = time.perf_counter()
    result = processor._handle_ocr_and_segmentation([], image, time_stats)
    time_stats["total"] = time.perf_counter() - start
    time_stats["other"] = calculate_other_time(time_stats)
    return result, time_stats, summarize_details(getattr(processor, "_rapidocr_detail_runs", []))


def summarize_details(details):
    summary = {
        "rapid_total": 0.0,
        "rapid_elapse": 0.0,
        "rapid_det": 0.0,
        "rapid_rec": 0.0,
        "box_count": 0,
        "text_count": 0,
        "score_count": 0,
        "ocr_call_count": len(details),
    }
    for detail in details:
        for key in ("rapid_total", "rapid_elapse", "rapid_det", "rapid_rec"):
            summary[key] += detail.get(key, 0.0)
        for key in ("box_count", "text_count", "score_count"):
            summary[key] += detail.get(key, 0)
    return summary


def run_warmup(processor, image, warmup, logger):
    if warmup <= 0:
        return
    logger.info("warmup_start runs=%d", warmup)
    for index in range(1, warmup + 1):
        result, stats, detail = run_once(processor, image)
        logger.info(
            "warmup_run=%d/%d total_ms=%.3f ocr_model_ms=%.3f rapid_total_ms=%.3f rapid_det_ms=%.3f rapid_rec_ms=%.3f box_count=%d box_model=%s ocr_items=%d",
            index,
            warmup,
            stats["total"] * 1000.0,
            stats["ocr_model"] * 1000.0,
            detail.get("rapid_total", 0.0) * 1000.0,
            detail.get("rapid_det", 0.0) * 1000.0,
            detail.get("rapid_rec", 0.0) * 1000.0,
            detail.get("box_count", 0),
            result.get("boxModel"),
            len(result.get("ocr", [])),
        )
    logger.info("warmup_done")


def run_benchmark(processor, image, iterations, logger):
    ocr_values = []
    rapid_total_values = []
    rapid_det_values = []
    rapid_rec_values = []
    logger.info("benchmark_start iterations=%d", iterations)
    for index in range(1, iterations + 1):
        result, stats, detail = run_once(processor, image)
        ocr_ms = stats["ocr_model"] * 1000.0
        rapid_total_ms = detail.get("rapid_total", 0.0) * 1000.0
        rapid_det_ms = detail.get("rapid_det", 0.0) * 1000.0
        rapid_rec_ms = detail.get("rapid_rec", 0.0) * 1000.0
        ocr_values.append(ocr_ms)
        rapid_total_values.append(rapid_total_ms)
        rapid_det_values.append(rapid_det_ms)
        rapid_rec_values.append(rapid_rec_ms)

        logger.info(
            (
                "run=%d/%d total_ms=%.3f ocr_model_ms=%.3f ocr_avg_ms=%.3f "
                "rapid_total_ms=%.3f rapid_total_avg_ms=%.3f rapid_det_ms=%.3f rapid_rec_ms=%.3f "
                "seg_ms=%.3f template_cls_ms=%.3f box_count=%d text_count=%d box_model=%s ocr_items=%d"
            ),
            index,
            iterations,
            stats["total"] * 1000.0,
            ocr_ms,
            average(ocr_values),
            rapid_total_ms,
            average(rapid_total_values),
            rapid_det_ms,
            rapid_rec_ms,
            stats["seg_model"] * 1000.0,
            stats["template_cls"] * 1000.0,
            detail.get("box_count", 0),
            detail.get("text_count", 0),
            result.get("boxModel"),
            len(result.get("ocr", [])),
        )

    logger.info(
        (
            "benchmark_summary runs=%d ocr_avg_ms=%.3f ocr_min_ms=%.3f ocr_max_ms=%.3f ocr_median_ms=%.3f ocr_p95_ms=%.3f "
            "rapid_total_avg_ms=%.3f rapid_total_max_ms=%.3f rapid_total_p95_ms=%.3f "
            "rapid_det_avg_ms=%.3f rapid_det_max_ms=%.3f rapid_det_p95_ms=%.3f "
            "rapid_rec_avg_ms=%.3f rapid_rec_max_ms=%.3f rapid_rec_p95_ms=%.3f"
        ),
        len(ocr_values),
        average(ocr_values),
        min(ocr_values),
        max(ocr_values),
        statistics.median(ocr_values),
        percentile(ocr_values, 95),
        average(rapid_total_values),
        max(rapid_total_values),
        percentile(rapid_total_values, 95),
        average(rapid_det_values),
        max(rapid_det_values),
        percentile(rapid_det_values, 95),
        average(rapid_rec_values),
        max(rapid_rec_values),
        percentile(rapid_rec_values, 95),
    )


def average(values):
    return sum(values) / len(values) if values else 0.0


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

    processor = AIModelProcessor()
    processor.enable_save = False
    rapidocr_engine = build_rapidocr(
        args.rapidocr_device,
        args.rec_batch_num,
        args.det_model,
        args.rec_model,
        args.cls_model,
        args.rec_keys_path,
    )
    patch_processor_ocr_with_rapidocr(processor, rapidocr_engine)
    logger.info("loading_models_done")
    logger.info(
        (
            "config image=%s iterations=%d warmup=%d rapidocr_device=%s rec_batch_num=%d "
            "det_model=%s rec_model=%s cls_model=%s rec_keys_path=%s image_shape=%s log_file=%s"
        ),
        image_path,
        args.iterations,
        args.warmup,
        args.rapidocr_device,
        args.rec_batch_num,
        args.det_model,
        args.rec_model,
        args.cls_model,
        args.rec_keys_path,
        image.shape,
        log_path,
    )

    run_warmup(processor, image, args.warmup, logger)
    run_benchmark(processor, image, args.iterations, logger)


if __name__ == "__main__":
    main()
