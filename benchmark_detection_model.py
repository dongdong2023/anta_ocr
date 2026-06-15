import argparse
import logging
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

from models.onnx_detector import ONNX_Detector
from utils.config_util import get_config


MODEL_CHOICES = ("seg", "doc_detection")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark an ONNX detection model with one input image."
    )
    parser.add_argument("image_path", help="Path to the input image.")
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="seg",
        help="Detection model config key to benchmark. Default: seg.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=1000,
        help="Number of timed inference runs. Default: 1000.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Warm-up runs before timing. Default: 10.",
    )
    parser.add_argument(
        "--no-roi",
        action="store_true",
        help="For seg model, use the full image instead of Model.seg.roi.",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional log file path. Default: logs/detection_benchmark_YYYYMMDD_HHMMSS.log.",
    )
    return parser.parse_args()


def setup_logger(log_file):
    log_path = Path(log_file) if log_file else Path("logs") / (
        "detection_benchmark_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".log"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("detection_benchmark")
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


def load_image(image_path, model_key, config, no_roi):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")

    if model_key == "seg" and not no_roi:
        roi = config["Model"]["seg"].get("roi")
        if roi:
            x1, y1, x2, y2 = map(int, roi)
            image = image[y1:y2, x1:x2, :]
            if image.size == 0:
                raise ValueError(f"Model.seg.roi produced an empty image: {roi}")

    return image


def build_detector(model_key, config):
    model_config = config["Model"][model_key]
    return ONNX_Detector(
        model_config["model_path"],
        model_config["imgsz"],
        model_config["conf"],
        model_config["iou"],
        config["Model"]["use_gpu"],
    )


def run_warmup(detector, image, warmup, logger):
    if warmup <= 0:
        return

    logger.info("warmup_start runs=%d", warmup)
    for index in range(1, warmup + 1):
        detector.predict(image)
        logger.info("warmup_run=%d/%d done", index, warmup)
    logger.info("warmup_done")


def run_benchmark(detector, image, iterations, logger):
    if iterations <= 0:
        raise ValueError("--iterations must be greater than 0")

    latencies_ms = []
    logger.info("benchmark_start iterations=%d", iterations)

    for index in range(1, iterations + 1):
        start = time.perf_counter()
        results = detector.predict(image)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(elapsed_ms)

        avg_ms = sum(latencies_ms) / len(latencies_ms)
        logger.info(
            "run=%d/%d elapsed_ms=%.3f avg_ms=%.3f min_ms=%.3f max_ms=%.3f detections=%d",
            index,
            iterations,
            elapsed_ms,
            avg_ms,
            min(latencies_ms),
            max(latencies_ms),
            len(results),
        )

    logger.info(
        "benchmark_summary runs=%d avg_ms=%.3f min_ms=%.3f max_ms=%.3f median_ms=%.3f p95_ms=%.3f",
        len(latencies_ms),
        sum(latencies_ms) / len(latencies_ms),
        min(latencies_ms),
        max(latencies_ms),
        statistics.median(latencies_ms),
        percentile(latencies_ms, 95),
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
    config = get_config()
    image_path = Path(args.image_path)

    image = load_image(image_path, args.model, config, args.no_roi)
    detector = build_detector(args.model, config)

    logger.info(
        "config image=%s model=%s iterations=%d warmup=%d use_gpu=%s image_shape=%s log_file=%s",
        image_path,
        args.model,
        args.iterations,
        args.warmup,
        config["Model"]["use_gpu"],
        image.shape,
        log_path,
    )

    run_warmup(detector, image, args.warmup, logger)
    run_benchmark(detector, image, args.iterations, logger)


if __name__ == "__main__":
    main()
