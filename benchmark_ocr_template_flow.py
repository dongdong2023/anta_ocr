import argparse
import logging
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark the OCR + template classification branch in ai_model_processor.py."
    )
    parser.add_argument("image_path", help="Path to the input OCR image.")
    parser.add_argument(
        "--iterations",
        type=int,
        default=1000,
        help="Number of timed runs. Default: 1000.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="Warm-up runs before timing. Default: 3.",
    )
    parser.add_argument(
        "--camera-result",
        action="append",
        default=[],
        help=(
            "Optional camera result string passed to get_ean_gs1. "
            "Can be specified multiple times. Default: empty list."
        ),
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional log file path. Default: logs/ocr_template_benchmark_YYYYMMDD_HHMMSS.log.",
    )
    return parser.parse_args()


def setup_logger(log_file):
    log_path = Path(log_file) if log_file else Path("logs") / (
        "ocr_template_benchmark_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".log"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("ocr_template_benchmark")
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


def load_image(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    return image


def run_once(processor, image, camera_result):
    time_stats = make_time_stats()
    start = time.perf_counter()
    result = processor._handle_ocr_and_segmentation(camera_result, image, time_stats)
    time_stats["total"] = time.perf_counter() - start
    time_stats["other"] = calculate_other_time(time_stats)
    return result, time_stats


def run_warmup(processor, image, camera_result, warmup, logger):
    if warmup <= 0:
        return

    logger.info("warmup_start runs=%d", warmup)
    for index in range(1, warmup + 1):
        result, stats = run_once(processor, image, camera_result)
        logger.info(
            "warmup_run=%d/%d total_ms=%.3f ocr_model_ms=%.3f box_model=%s ocr_items=%d",
            index,
            warmup,
            stats["total"] * 1000.0,
            stats["ocr_model"] * 1000.0,
            result.get("boxModel"),
            len(result.get("ocr", [])),
        )
    logger.info("warmup_done")


def run_benchmark(processor, image, camera_result, iterations, logger):
    if iterations <= 0:
        raise ValueError("--iterations must be greater than 0")

    total_ms_values = []
    ocr_ms_values = []
    seg_ms_values = []
    template_ms_values = []

    logger.info("benchmark_start iterations=%d", iterations)
    for index in range(1, iterations + 1):
        result, stats = run_once(processor, image, camera_result)

        total_ms = stats["total"] * 1000.0
        seg_ms = stats["seg_model"] * 1000.0
        template_ms = stats["template_cls"] * 1000.0
        ocr_ms = stats["ocr_model"] * 1000.0
        ean_ms = stats["ean"] * 1000.0
        other_ms = stats["other"] * 1000.0

        total_ms_values.append(total_ms)
        seg_ms_values.append(seg_ms)
        template_ms_values.append(template_ms)
        ocr_ms_values.append(ocr_ms)

        logger.info(
            (
                "run=%d/%d total_ms=%.3f ocr_model_ms=%.3f ocr_avg_ms=%.3f "
                "seg_ms=%.3f template_cls_ms=%.3f ean_ms=%.3f other_ms=%.3f "
                "ocr_min_ms=%.3f ocr_max_ms=%.3f box_model=%s ocr_items=%d"
            ),
            index,
            iterations,
            total_ms,
            ocr_ms,
            sum(ocr_ms_values) / len(ocr_ms_values),
            seg_ms,
            template_ms,
            ean_ms,
            other_ms,
            min(ocr_ms_values),
            max(ocr_ms_values),
            result.get("boxModel"),
            len(result.get("ocr", [])),
        )

    logger.info(
        (
            "benchmark_summary runs=%d total_avg_ms=%.3f total_min_ms=%.3f total_max_ms=%.3f "
            "ocr_avg_ms=%.3f ocr_min_ms=%.3f ocr_max_ms=%.3f ocr_median_ms=%.3f ocr_p95_ms=%.3f "
            "seg_avg_ms=%.3f template_cls_avg_ms=%.3f"
        ),
        len(ocr_ms_values),
        average(total_ms_values),
        min(total_ms_values),
        max(total_ms_values),
        average(ocr_ms_values),
        min(ocr_ms_values),
        max(ocr_ms_values),
        statistics.median(ocr_ms_values),
        percentile(ocr_ms_values, 95),
        average(seg_ms_values),
        average(template_ms_values),
    )


def average(values):
    return sum(values) / len(values) if values else 0.0


def calculate_other_time(time_stats):
    return time_stats["total"] - (
        time_stats["qr_cls"]
        + time_stats["seg_model"]
        + time_stats["template_cls"]
        + time_stats["ocr_model"]
        + time_stats["ean"]
    )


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
    try:
        from models.ai_model_processor import AIModelProcessor
    except ModuleNotFoundError as exc:
        logger.error("loading_models_failed missing_dependency=%s", exc.name)
        raise

    processor = AIModelProcessor()
    logger.info("loading_models_done")
    logger.info(
        "config image=%s iterations=%d warmup=%d image_shape=%s camera_result_count=%d log_file=%s",
        image_path,
        args.iterations,
        args.warmup,
        image.shape,
        len(args.camera_result),
        log_path,
    )

    run_warmup(processor, image, args.camera_result, args.warmup, logger)
    run_benchmark(processor, image, args.camera_result, args.iterations, logger)


if __name__ == "__main__":
    main()
