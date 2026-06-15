import os
import queue
import threading

import cv2
import numpy as np

from utils.logger_util import mylog


_SAVE_QUEUE = queue.Queue(maxsize=256)
_SAVE_WORKER_STARTED = False
_SAVE_WORKER_LOCK = threading.Lock()
_MAX_DEBUG_IMAGE_EDGE = 1920
_JPEG_QUALITY = 90


def _start_save_worker():
    global _SAVE_WORKER_STARTED
    if _SAVE_WORKER_STARTED:
        return

    with _SAVE_WORKER_LOCK:
        if _SAVE_WORKER_STARTED:
            return

        worker = threading.Thread(target=_save_worker, daemon=True)
        worker.start()
        _SAVE_WORKER_STARTED = True


def _save_worker():
    while True:
        image, output_path = _SAVE_QUEUE.get()
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cv2.imwrite(output_path, image, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
        except Exception as exc:
            mylog.error(f"Failed to save debug image {output_path}: {exc}", exc_info=True)
        finally:
            _SAVE_QUEUE.task_done()


def _prepare_image_for_save(image):
    if not isinstance(image, np.ndarray):
        raise ValueError("Input should be a numpy array representing an image.")

    prepared = image
    height, width = prepared.shape[:2]
    longest_edge = max(height, width)
    if longest_edge > _MAX_DEBUG_IMAGE_EDGE:
        scale = _MAX_DEBUG_IMAGE_EDGE / float(longest_edge)
        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))
        prepared = cv2.resize(prepared, (new_width, new_height), interpolation=cv2.INTER_AREA)

    if not prepared.flags["C_CONTIGUOUS"]:
        prepared = np.ascontiguousarray(prepared)

    return prepared.copy()


def save_image_with_check(image, folder_path, image_name):
    _start_save_worker()
    output_path = os.path.join(folder_path, f"{image_name}.jpg")
    if _SAVE_QUEUE.full():
        mylog.warning(f"Skipping debug image because save queue is full: {output_path}")
        return

    try:
        prepared_image = _prepare_image_for_save(image)
        _SAVE_QUEUE.put_nowait((prepared_image, output_path))
    except queue.Full:
        mylog.warning(f"Skipping debug image because save queue is full: {output_path}")


def draw_boxes(img, boxes, color=(0, 255, 0), thickness=2):
    img_draw = img.copy()
    for box in boxes:
        x1, y1, x2, y2 = map(int, box[0])
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(img_draw, f"{box[1]:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness)
    return img_draw
