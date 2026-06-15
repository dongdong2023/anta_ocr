import glob
import json
import os
import posixpath
import queue
import sys
import tempfile
import threading
import time
import traceback
import cv2
import numpy as np
import psutil
from PyQt5.QtWidgets import QApplication, QMessageBox

from models.ai_model_processor import AIModelProcessor
from ui_logic.mainwindow_logic import MainWindow
from utils.config_util import load_config
from utils.dws_client import TcpClient, format_payload_for_log
from utils.ftp_client import FileTransferClient
from utils.general_util import json_format_data
from utils.logger_util import MyLogger, get_timing_logger
from utils.statistics import stats
from utils.wcs_server import TcpServer


main_logger = MyLogger().get_tag_logger("main")
timing_logger = get_timing_logger()

config = None

MESSAGE_QUEUE_MAXSIZE = 128
SFTP_QUEUE_MAXSIZE = 64
WCS_RETRY_QUEUE_MAXSIZE = 128
QUEUE_PUT_TIMEOUT_SEC = 1.0
QUEUE_MAX_WAIT_SEC = 5.0
WCS_RETRY_BASE_DELAY_SEC = 1.0
WCS_RETRY_MAX_DELAY_SEC = 10.0

message_queue = queue.Queue(maxsize=MESSAGE_QUEUE_MAXSIZE)
sftp_queue = queue.Queue(maxsize=SFTP_QUEUE_MAXSIZE)
wcs_retry_queue = queue.Queue(maxsize=WCS_RETRY_QUEUE_MAXSIZE)

ai_model_processor = None
main_window = None
dws_client = None
wcs_server = None
sftp_client = None
message_consumer_thread = None
sftp_consumer_thread = None
wcs_retry_consumer_thread = None

PROCESS_WARN_THRESHOLD_SEC = 3.0
OCR_IMAGE_LOOKUP_RETRY_INTERVAL_SEC = 0.01
OCR_IMAGE_STABLE_CHECK_INTERVAL_SEC = 0.01
OCR_IMAGE_READY_TIMEOUT_SEC = 1
FTP_IMAGE_UPLOAD_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
FTP_IMAGE_READY_TIMEOUT_SEC = 1.5
FTP_IMAGE_STABLE_CHECK_INTERVAL_SEC = 0.05
_trigger_sequence = 0
_trigger_sequence_lock = threading.Lock()
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
LOCK_FILE = os.path.join(PROJECT_ROOT, "app.lock")
EXIT_ALREADY_RUNNING = 10
EXIT_STARTUP_HEALTH_FAILED = 20
EXIT_STARTUP_RUNTIME_FAILED = 21
SUPPORTED_CAMERA_DIRECTIONS = {
    3: {"left", "back", "top"},
    5: {"left", "right", "front", "back", "top"},
}


class StartupError(RuntimeError):
    pass


class StartupHealthError(StartupError):
    pass


class StartupRuntimeError(StartupError):
    pass


def _resolve_project_path(path_value):
    if os.path.isabs(path_value):
        return path_value
    return os.path.join(PROJECT_ROOT, path_value)


def _read_config_value(current_config, *path_parts):
    current_value = current_config
    for part in path_parts:
        if not isinstance(current_value, dict) or part not in current_value:
            raise KeyError(".".join(path_parts))
        current_value = current_value[part]
    return current_value


def validate_startup_health():
    global config

    config = load_config(force_reload=True)
    errors = []

    required_paths = [
        ("Camera", "camera_num"),
        ("Camera", "ocr_camera"),
        ("Model", "qr_cls", "model_path"),
        ("Model", "seg", "model_path"),
        ("Model", "template_cls", "model_path"),
        ("Model", "doc_detection", "model_path"),
        ("Model", "angle_cls", "model_path"),
        ("WCS_Server", "ip"),
        ("WCS_Server", "post"),
        ("WCS_Server", "ocr_id"),
        ("DWS_Client", "ip"),
        ("DWS_Client", "post"),
        ("FTP_Client", "protocol"),
        ("FTP_Client", "ip"),
        ("FTP_Client", "port"),
    ]

    for key_path in required_paths:
        try:
            value = _read_config_value(config, *key_path)
            if value in ("", None):
                errors.append(f"Config value is empty: {'.'.join(key_path)}")
        except KeyError:
            errors.append(f"Missing config key: {'.'.join(key_path)}")

    try:
        camera_num = int(_read_config_value(config, "Camera", "camera_num"))
        ocr_camera = str(_read_config_value(config, "Camera", "ocr_camera"))
        expected_directions = SUPPORTED_CAMERA_DIRECTIONS.get(camera_num)
        if expected_directions is None:
            errors.append(f"Unsupported Camera.camera_num: {camera_num}")
        elif ocr_camera not in expected_directions:
            errors.append(
                f"Camera.ocr_camera={ocr_camera!r} is invalid for camera_num={camera_num}; "
                f"expected one of {sorted(expected_directions)}"
            )
    except Exception as exc:
        errors.append(f"Invalid camera configuration: {exc}")

    model_key_paths = [
        ("Model", "qr_cls", "model_path"),
        ("Model", "seg", "model_path"),
        ("Model", "template_cls", "model_path"),
        ("Model", "doc_detection", "model_path"),
        ("Model", "angle_cls", "model_path"),
    ]

    try:
        if bool(_read_config_value(config, "Model", "uvdoc", "model_use")):
            model_key_paths.append(("Model", "uvdoc", "model_path"))
    except KeyError:
        errors.append("Missing config key: Model.uvdoc.model_use")

    for key_path in model_key_paths:
        try:
            model_path = _resolve_project_path(str(_read_config_value(config, *key_path)))
            if not os.path.exists(model_path):
                errors.append(f"Model file does not exist: {'.'.join(key_path)} -> {model_path}")
        except KeyError:
            errors.append(f"Missing config key: {'.'.join(key_path)}")

    ui_asset_paths = [
        os.path.join(PROJECT_ROOT, "ui", "SICK-logo.png"),
        os.path.join(PROJECT_ROOT, "ui", "favicon.ico"),
    ]
    for asset_path in ui_asset_paths:
        if not os.path.exists(asset_path):
            errors.append(f"Required UI asset does not exist: {asset_path}")

    if errors:
        raise StartupHealthError("\n".join(errors))

    main_logger.info("[STARTUP] health check passed")
    return config


def show_startup_error(title, message):
    app = QApplication.instance()
    created_app = False
    if app is None:
        app = QApplication(sys.argv)
        created_app = True

    msg_box = QMessageBox()
    msg_box.setIcon(QMessageBox.Critical)
    msg_box.setWindowTitle(title)
    msg_box.setText(message)
    msg_box.setStandardButtons(QMessageBox.Ok)
    msg_box.exec_()

    if created_app:
        app.quit()


def update_ui_safely(data):
    if main_window:
        main_window.update_ui_signal.emit(data)
    else:
        main_logger.error("main_window is None, cannot update UI")


def update_connection_status(status, label):
    if not main_window:
        return
    color = "green" if status == "connected" else "red"
    main_logger.debug(f"[UI] update {label.objectName()} status={status} color={color}")
    main_window.set_label_background(label, color)


def update_ftp_status(is_connected):
    if not main_window:
        return
    color = "green" if is_connected else "red"
    main_logger.debug(f"[UI] update {main_window.label_ftp.objectName()} connected={is_connected} color={color}")
    main_window.set_label_background(main_window.label_ftp, color)


def build_json_fallback_path(ocr_uuid):
    runtime_root = os.path.join(tempfile.gettempdir(), "ocr_nwe_ui_fast_p0fix_runtime", str(ocr_uuid))
    os.makedirs(runtime_root, exist_ok=True)
    return os.path.join(runtime_root, "1.json")


def write_result_json(img_path, result_json):
    json_save_path = os.path.join(img_path, "1.json")
    try:
        with open(json_save_path, "w", encoding="utf-8") as json_file:
            json.dump(result_json, json_file, indent=4, ensure_ascii=False)
        return json_save_path, False
    except (FileNotFoundError, PermissionError):
        fallback_path = build_json_fallback_path(result_json["ocrUuid"])
        with open(fallback_path, "w", encoding="utf-8") as json_file:
            json.dump(result_json, json_file, indent=4, ensure_ascii=False)
        main_logger.warning(f"[JSON] image directory is unavailable, wrote fallback result to {fallback_path}")
        return fallback_path, True


def enqueue_with_backpressure(target_queue, item, queue_name):
    wait_start = time.time()

    while True:
        try:
            target_queue.put(item, timeout=QUEUE_PUT_TIMEOUT_SEC)
            waited = time.time() - wait_start
            if waited >= QUEUE_PUT_TIMEOUT_SEC:
                main_logger.warning(f"[QUEUE] {queue_name} enqueue waited {waited:.2f}s")
            return True
        except queue.Full:
            waited = time.time() - wait_start
            main_logger.warning(
                f"[QUEUE] {queue_name} is full (size={target_queue.qsize()}/{target_queue.maxsize}), "
                f"waited {waited:.2f}s"
            )
            if waited >= QUEUE_MAX_WAIT_SEC:
                main_logger.error(f"[QUEUE] dropping item because {queue_name} stayed full for {waited:.2f}s")
                return False


def enqueue_wcs_retry(result_json, img_path):
    payload = {
        "payload": result_json,
        "img_path": img_path,
        "attempt": 1,
        "payload_kind": "json_result",
        "ocr_uuid": result_json.get("ocrUuid"),
    }
    if not enqueue_with_backpressure(wcs_retry_queue, payload, "wcs_retry_queue"):
        main_logger.error(
            f"[WCS] failed to enqueue retry ocrUuid={result_json.get('ocrUuid')} img_path={img_path}"
        )


def enqueue_wcs_raw_retry(raw_message):
    payload = {
        "payload": raw_message,
        "img_path": None,
        "attempt": 1,
        "payload_kind": "raw_dws",
        "ocr_uuid": None,
    }
    if not enqueue_with_backpressure(wcs_retry_queue, payload, "wcs_retry_queue"):
        main_logger.error(f"[WCS] failed to enqueue raw DWS retry payload={str(raw_message)[:200]}")


def send_raw_message_to_wcs(raw_message):
    if wcs_server and wcs_server.send(raw_message):
        stats.update(wcs_sent_num=1)
        main_logger.debug(f"[WCS] forwarded raw DWS payload bytes={len(str(raw_message).encode('utf-8'))}")
        return True

    main_logger.error(f"[WCS] raw DWS forward failed payload={str(raw_message)[:200]}")
    enqueue_wcs_raw_retry(raw_message)
    return False


def parse_dws_json_message(message):
    try:
        parsed = json.loads(message)
    except json.JSONDecodeError:
        return None

    if not isinstance(parsed, dict):
        main_logger.warning(
            f"[DWS] JSON payload is not an object, forwarding as raw payload_type={type(parsed).__name__}"
        )
        return None

    return parsed


def wcs_retry_consumer():
    main_logger.debug("[QUEUE] wcs retry consumer started")
    while True:
        try:
            message = wcs_retry_queue.get()
            if message is None:
                break

            payload = message["payload"]
            payload_kind = message.get("payload_kind", "unknown")
            ocr_uuid = message.get("ocr_uuid")

            if wcs_server and wcs_server.send(payload):
                stats.update(wcs_sent_num=1)
                main_logger.info(
                    f"[WCS] retry send succeeded attempt={message['attempt']} "
                    f"payload_kind={payload_kind} "
                    f"ocrUuid={ocr_uuid}"
                )
                continue

            retry_delay = min(
                WCS_RETRY_BASE_DELAY_SEC * (2 ** max(message["attempt"] - 1, 0)),
                WCS_RETRY_MAX_DELAY_SEC,
            )
            main_logger.warning(
                f"[WCS] retry send pending attempt={message['attempt']} "
                f"retry_in={retry_delay:.1f}s "
                f"payload_kind={payload_kind} "
                f"ocrUuid={ocr_uuid}"
            )
            time.sleep(retry_delay)
            message["attempt"] += 1
            if not enqueue_with_backpressure(wcs_retry_queue, message, "wcs_retry_queue"):
                main_logger.error(
                    f"[WCS] dropped retry payload after queue saturation "
                    f"payload_kind={payload_kind} "
                    f"ocrUuid={ocr_uuid}"
                )
        except Exception as exc:
            main_logger.error(f"WCS retry consumer failed: {exc}", exc_info=True)
            main_logger.error(traceback.format_exc())


def next_trigger_id():
    global _trigger_sequence

    with _trigger_sequence_lock:
        _trigger_sequence += 1
        return f"{int(time.time() * 1000)}-{_trigger_sequence}"


def format_stage_times(stage_times):
    return " ".join(f"{key}={value:.3f}s" for key, value in stage_times.items())


def format_json_for_log(data):
    try:
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        return str(data)


def format_model_timing_for_log(model_timing):
    if not model_timing:
        return ""
    keys = ("total", "qr_cls", "seg_model", "template_cls", "ocr_model", "ean")
    parts = []
    for key in keys:
        if key in model_timing:
            label = "model_total" if key == "total" else key
            parts.append(f"{label}={model_timing[key]:.3f}s")
    return " " + " ".join(parts) if parts else ""


def decode_image_file(image_file):
    try:
        image_data = np.fromfile(image_file, dtype=np.uint8)
        if image_data.size == 0:
            return None
        return cv2.imdecode(image_data, cv2.IMREAD_COLOR)
    except Exception as exc:
        main_logger.debug(f"OCR image decode failed file={image_file} error={exc}")
        return None


def is_file_size_stable(image_file):
    try:
        size1 = os.path.getsize(image_file)
        time.sleep(OCR_IMAGE_STABLE_CHECK_INTERVAL_SEC)
        size2 = os.path.getsize(image_file)
    except OSError as exc:
        main_logger.debug(f"OCR image size check failed file={image_file} error={exc}")
        return False
    return size1 == size2 and size2 > 0


def find_ocr_images_with_retry(img_path, ocr_camera):
    pattern = os.path.join(img_path, f"{ocr_camera}_*.jpg")
    last_unreadable_image_files = []
    last_unstable_image_files = []
    deadline = time.perf_counter() + OCR_IMAGE_READY_TIMEOUT_SEC
    attempt = 0
    while True:
        attempt += 1
        image_files = sorted(glob.glob(pattern))
        unreadable_image_files = []
        unstable_image_files = []
        for image_file in image_files:
            if not is_file_size_stable(image_file):
                unstable_image_files.append(image_file)
                continue
            input_img = decode_image_file(image_file)
            if input_img is None:
                unreadable_image_files.append(image_file)
                continue
            main_logger.debug(
                f"OCR image ready wait={OCR_IMAGE_READY_TIMEOUT_SEC - max(deadline - time.perf_counter(), 0):.3f}s "
                f"attempts={attempt} file={image_file} shape={input_img.shape}"
            )
            return [(image_file, input_img)]
        if unstable_image_files:
            last_unstable_image_files = unstable_image_files
            if attempt == 1:
                main_logger.debug(f"OCR image exists but is still being written files={unstable_image_files[:3]}")
        if unreadable_image_files:
            last_unreadable_image_files = unreadable_image_files
            if attempt == 1:
                main_logger.debug(f"OCR image exists but is not readable yet files={unreadable_image_files[:3]}")
        if time.perf_counter() >= deadline:
            break
        time.sleep(OCR_IMAGE_LOOKUP_RETRY_INTERVAL_SEC)
    if last_unstable_image_files:
        main_logger.warning(
            f"OCR image size stayed unstable after "
            f"{OCR_IMAGE_READY_TIMEOUT_SEC:.3f}s attempts={attempt} files={last_unstable_image_files[:3]}"
        )
    if last_unreadable_image_files:
        main_logger.warning(
            f"OCR image exists but stayed unreadable after "
            f"{OCR_IMAGE_READY_TIMEOUT_SEC:.3f}s attempts={attempt} files={last_unreadable_image_files[:3]}"
        )
    return []


def list_upload_image_files(img_path):
    image_files = []
    if not os.path.isdir(img_path):
        return image_files

    for root, _, files in os.walk(img_path):
        for file_name in files:
            if file_name.lower().endswith(FTP_IMAGE_UPLOAD_EXTENSIONS):
                image_files.append(os.path.join(root, file_name))
    return sorted(image_files)


def are_upload_image_files_stable(image_files):
    try:
        first_sizes = {image_file: os.path.getsize(image_file) for image_file in image_files}
        time.sleep(FTP_IMAGE_STABLE_CHECK_INTERVAL_SEC)
        second_sizes = {image_file: os.path.getsize(image_file) for image_file in image_files}
    except OSError as exc:
        main_logger.debug(f"[FTP] image size check failed: {exc}")
        return False

    return all(
        first_sizes.get(image_file) == second_sizes.get(image_file)
        and second_sizes.get(image_file, 0) > 0
        for image_file in image_files
    )


def find_upload_image_files_with_retry(img_path, expected_image_count=None):
    deadline = time.perf_counter() + FTP_IMAGE_READY_TIMEOUT_SEC
    last_image_files = []
    wait_reason_logged = False

    while True:
        image_files = list_upload_image_files(img_path)
        last_image_files = image_files
        count_ready = expected_image_count is None or len(image_files) == expected_image_count
        if image_files and count_ready and are_upload_image_files_stable(image_files):
            return image_files

        if time.perf_counter() >= deadline:
            if expected_image_count is not None and len(last_image_files) != expected_image_count:
                main_logger.warning(
                    f"[FTP] image count not ready after {FTP_IMAGE_READY_TIMEOUT_SEC:.1f}s "
                    f"actual={len(last_image_files)} expected={expected_image_count} img_path={img_path}"
                )
            elif last_image_files:
                main_logger.warning(
                    f"[FTP] image files not stable after {FTP_IMAGE_READY_TIMEOUT_SEC:.1f}s "
                    f"count={len(last_image_files)} img_path={img_path}"
                )
            return last_image_files

        if not wait_reason_logged:
            if expected_image_count is not None and len(image_files) != expected_image_count:
                main_logger.debug(
                    f"[FTP] waiting for image count actual={len(image_files)} "
                    f"expected={expected_image_count} img_path={img_path}"
                )
            elif image_files:
                main_logger.debug(f"[FTP] waiting for stable image files count={len(image_files)} img_path={img_path}")
            wait_reason_logged = True
        time.sleep(FTP_IMAGE_STABLE_CHECK_INTERVAL_SEC)


def process_message(message):
    flow_started_at = None
    raw_message = message
    trigger_id = "direct"
    if isinstance(message, dict) and "message" in message:
        raw_message = message.get("message")
        flow_started_at = message.get("received_at")
        trigger_id = message.get("trigger_id", trigger_id)

    processing_started_at = time.perf_counter()
    if flow_started_at is None:
        flow_started_at = processing_started_at

    start_time = processing_started_at
    stage_times = {"queue_wait": max(processing_started_at - flow_started_at, 0.0)}
    model_inference_used = False
    process_status = "started"
    img_path = "-"
    box_model = "-"
    dws_to_wcs = None
    main_logger.debug(
        f"[TRIGGER {trigger_id}] ===== BEGIN bytes={len(str(raw_message).encode('utf-8'))} "
        f"queue_wait={stage_times['queue_wait']:.3f}s ====="
    )
    try:
        parse_start = time.perf_counter()
        json_message = parse_dws_json_message(raw_message)
        stage_times["json_parse"] = time.perf_counter() - parse_start

        if json_message is None:
            send_raw_message_to_wcs(raw_message)
            process_status = "raw_forwarded"
            stage_times["processing_total"] = time.perf_counter() - start_time
            stage_times["end_to_end_total"] = time.perf_counter() - flow_started_at
            timing_logger.info(
                f"[FLOW_TIMING] trigger_id={trigger_id} type=raw_forwarded "
                f"json_received_to_wcs={stage_times['end_to_end_total']:.3f}s "
                f"queue_wait={stage_times['queue_wait']:.3f}s json_parse={stage_times['json_parse']:.3f}s"
            )
            return

        stats.update(trigger_num=1)
        img_path = json_message["image_path"]
        main_logger.info("==================== TRIGGER START ====================")
        main_logger.info(f"[DWS] received payload={format_payload_for_log(raw_message)}")

        precheck_start = time.perf_counter()
        expected_cam_num = int(config["Camera"]["camera_num"])
        actual_cam_num = int(json_message["cam_num"])
        if actual_cam_num != expected_cam_num:
            main_logger.error(f"Camera list length mismatch: actual={actual_cam_num} expected={expected_cam_num}")
            directions_to_check = ["left", "back", "top"] if expected_cam_num == 3 else [
                "left",
                "right",
                "front",
                "back",
                "top",
            ]
            for direction in directions_to_check:
                if direction not in json_message or not json_message.get(direction):
                    stats.update(**{f"{direction}_img_num": 1})
                    json_message[direction] = ["Barcode;noread"]
        stage_times["precheck"] = time.perf_counter() - precheck_start

        ocr_start = time.perf_counter()
        ocr_camera = config["Camera"]["ocr_camera"]
        ocr_camera_result = json_message.get(ocr_camera, [])
        if any("Barcode;noread" in value for value in ocr_camera_result):
            ocr_result = {"boxModel": 2}
        else:
            ocr_img_files = find_ocr_images_with_retry(img_path, ocr_camera)
            if ocr_img_files:
                ocr_img_path, input_img = ocr_img_files[0]
                model_inference_used = True
                main_logger.debug(f"OCR image ready file={ocr_img_path} shape={input_img.shape}")
                ocr_result = ai_model_processor.predict(input_img, json_message)
            else:
                main_logger.error(f"OCR image missing under {img_path}")
                ocr_result = {"boxModel": 2}
        stage_times["ocr"] = time.perf_counter() - ocr_start
        main_logger.info(f"[OCR] latency={stage_times['ocr']:.3f}s result={format_json_for_log(ocr_result)}")

        box_model = ocr_result.get("boxModel", -1)
        if box_model == 1:
            stats.update(box_type1=1)
        elif box_model == 2:
            stats.update(box_type2=1)
        else:
            stats.update(box_type3=1)

        format_start = time.perf_counter()
        result_json = json_format_data(ocr_result, json_message)
        stage_times["format"] = time.perf_counter() - format_start
        result_json["useTime"] = round(time.perf_counter() - flow_started_at, 3)

        wcs_start = time.perf_counter()
        if wcs_server.send(result_json):
            stage_times["wcs_send"] = time.perf_counter() - wcs_start
            dws_to_wcs = time.perf_counter() - flow_started_at
            stats.update(wcs_sent_num=1)
            process_status = "ok"
            main_logger.info(
                "[WCS] send succeeded "
                f"ocrUuid={result_json.get('ocrUuid')} "
                f"sendTime={result_json.get('sendTime')} "
                f"boxModel={result_json.get('boxModel')} "
                f"dws_to_wcs={dws_to_wcs:.3f}s "
                f"img_path={img_path} "
                f"payload={format_json_for_log(result_json)}"
            )
        else:
            stage_times["wcs_send"] = time.perf_counter() - wcs_start
            dws_to_wcs = time.perf_counter() - flow_started_at
            process_status = "wcs_retry"
            main_logger.error(
                "[WCS] send failed "
                f"ocrUuid={result_json.get('ocrUuid')} "
                f"boxModel={result_json.get('boxModel')} "
                f"dws_to_wcs={dws_to_wcs:.3f}s "
                f"img_path={img_path} "
                f"payload={format_json_for_log(result_json)}"
            )
            enqueue_wcs_retry(dict(result_json), img_path)

        json_save_start = time.perf_counter()
        json_save_path, json_uses_fallback = write_result_json(img_path, result_json)
        stage_times["json_write"] = time.perf_counter() - json_save_start

        ui_start = time.perf_counter()
        result_json["message"] = raw_message
        update_ui_safely(result_json)
        stage_times["ui_update"] = time.perf_counter() - ui_start

        enqueue_start = time.perf_counter()
        if not enqueue_with_backpressure(
            sftp_queue,
            {
                "image_path": img_path,
                "imgUrl": result_json["imgUrl"],
                "json_path": json_save_path,
                "json_uses_fallback": json_uses_fallback,
                "expected_image_count": actual_cam_num,
            },
            "sftp_queue",
        ):
            main_logger.error(f"[QUEUE] failed to enqueue SFTP upload for {img_path}")
        stage_times["sftp_enqueue"] = time.perf_counter() - enqueue_start

        total_time = time.perf_counter() - start_time
        flow_total_time = time.perf_counter() - flow_started_at
        flow_type = "model_inference" if model_inference_used else "format_only"
        dws_to_wcs_for_log = dws_to_wcs if dws_to_wcs is not None else flow_total_time
        model_timing_text = ""
        if model_inference_used:
            model_timing_text = format_model_timing_for_log(getattr(ai_model_processor, "last_model_timing", {}))
            ocr_model_detail = getattr(ai_model_processor, "last_ocr_model_detail_text", "")
            if ocr_model_detail:
                model_timing_text = f"{model_timing_text} {ocr_model_detail}"
            ocr_predict_detail = getattr(ai_model_processor, "last_ocr_predict_detail_text", "")
            if ocr_predict_detail:
                model_timing_text = f"{model_timing_text} {ocr_predict_detail}"
        stats.record_json_flow(flow_type, dws_to_wcs_for_log)
        stage_times["processing_total"] = total_time
        stage_times["end_to_end_total"] = flow_total_time
        timing_logger.info(
            f"[FLOW_TIMING] trigger_id={trigger_id} type={flow_type} json_received_to_wcs={dws_to_wcs_for_log:.3f}s "
            f"queue_wait={stage_times['queue_wait']:.3f}s json_parse={stage_times['json_parse']:.3f}s "
            f"ocr={stage_times['ocr']:.3f}s format={stage_times['format']:.3f}s "
            f"wcs_send={stage_times['wcs_send']:.3f}s"
            f"{model_timing_text}"
        )
        if total_time > PROCESS_WARN_THRESHOLD_SEC:
            main_logger.warning(
                f"[SLOW_MESSAGE] total latency {total_time:.3f}s exceeded {PROCESS_WARN_THRESHOLD_SEC:.3f}s"
            )

        stats.log_status(interval=10)
    except Exception as exc:
        process_status = "error"
        main_logger.error(f"Message processing failed: {exc}", exc_info=True)
        main_logger.error(traceback.format_exc())
    finally:
        main_logger.debug(
            f"[TRIGGER {trigger_id}] ===== END status={process_status} boxModel={box_model} "
            f"img_path={img_path} total={time.perf_counter() - start_time:.3f}s ====="
        )


def message_consumer():
    main_logger.debug("[QUEUE] message consumer started")
    while True:
        try:
            message = message_queue.get()
            if message is None:
                break
            process_message(message)
        except Exception as exc:
            main_logger.error(f"Message consumer failed: {exc}", exc_info=True)
            main_logger.error(traceback.format_exc())


def handle_dws_message(message):
    queue_item = {
        "message": message,
        "received_at": time.perf_counter(),
        "trigger_id": next_trigger_id(),
    }
    if not enqueue_with_backpressure(message_queue, queue_item, "message_queue"):
        main_logger.error(f"[QUEUE] message dropped: {str(message)[:200]}")


def sftp_consumer():
    main_logger.debug("[QUEUE] sftp consumer started")
    while True:
        try:
            message = sftp_queue.get()
            if message is None:
                break

            update_ftp_status(sftp_client.is_connected())
            remote_dir = message["imgUrl"].lstrip("/")
            expected_image_count = message.get("expected_image_count")
            image_files = find_upload_image_files_with_retry(message["image_path"], expected_image_count)
            if image_files:
                main_logger.info(
                    f"[FTP] image files ready count={len(image_files)} "
                    f"expected={expected_image_count} img_path={message['image_path']} remote_dir={remote_dir}"
                )
            else:
                main_logger.warning(
                    f"[FTP] no image files found before upload "
                    f"img_path={message['image_path']} remote_dir={remote_dir}"
                )
            success = sftp_client.upload_files(message["image_path"], remote_dir)
            if success and message.get("json_uses_fallback"):
                remote_json_path = posixpath.join(remote_dir, "1.json")
                success = sftp_client.upload_file(message["json_path"], remote_json_path)
                if success:
                    try:
                        os.remove(message["json_path"])
                    except OSError:
                        pass
            update_ftp_status(sftp_client.is_connected())
            if success:
                stats.update(sftp_upload_num=1)
                main_logger.info(
                    f"[FTP] upload succeeded img_path={message['image_path']} remote_dir={remote_dir}"
                )
            else:
                main_logger.error(
                    f"[FTP] upload failed img_path={message['image_path']} remote_dir={remote_dir}"
                )
            main_logger.info("===================== TRIGGER END =====================")
        except Exception as exc:
            main_logger.error(f"SFTP consumer failed: {exc}", exc_info=True)
            main_logger.error(traceback.format_exc())


def start_background_workers():
    global message_consumer_thread, sftp_consumer_thread, wcs_retry_consumer_thread

    if not message_consumer_thread or not message_consumer_thread.is_alive():
        message_consumer_thread = threading.Thread(target=message_consumer, daemon=True)
        message_consumer_thread.start()

    if not sftp_consumer_thread or not sftp_consumer_thread.is_alive():
        sftp_consumer_thread = threading.Thread(target=sftp_consumer, daemon=True)
        sftp_consumer_thread.start()

    if not wcs_retry_consumer_thread or not wcs_retry_consumer_thread.is_alive():
        wcs_retry_consumer_thread = threading.Thread(target=wcs_retry_consumer, daemon=True)
        wcs_retry_consumer_thread.start()


def cleanup_runtime_resources(stop_workers=False):
    global dws_client, wcs_server, sftp_client

    if dws_client is not None:
        try:
            dws_client.stop()
        except Exception as exc:
            main_logger.warning(f"Failed to stop DWS client cleanly: {exc}")
        finally:
            dws_client = None

    if wcs_server is not None:
        try:
            wcs_server.stop()
        except Exception as exc:
            main_logger.warning(f"Failed to stop WCS server cleanly: {exc}")
        finally:
            wcs_server = None

    if sftp_client is not None:
        try:
            sftp_client.close()
            update_ftp_status(False)
        except Exception as exc:
            main_logger.warning(f"Failed to close FTP/SFTP client cleanly: {exc}")
        finally:
            sftp_client = None

    if stop_workers:
        for target_queue in (message_queue, sftp_queue, wcs_retry_queue):
            try:
                target_queue.put_nowait(None)
            except queue.Full:
                pass


def start_app():
    global main_window, dws_client, wcs_server, sftp_client, ai_model_processor

    try:
        ai_model_processor = AIModelProcessor()
        main_logger.info("AI models initialized")

        start_background_workers()

        def thread_exception_hook(args):
            main_logger.error(f"[THREAD] {args.exc_type.__name__}: {args.exc_value}")
            main_logger.error("".join(traceback.format_tb(args.exc_traceback)))

        threading.excepthook = thread_exception_hook

        app = QApplication(sys.argv)
        main_window = MainWindow()

        wcs_server = TcpServer(
            config["WCS_Server"]["ip"],
            config["WCS_Server"]["post"],
            lambda msg: main_logger.debug(f"WCS Message: {msg}"),
        )
        wcs_server.connection_status_signal.connect(
            lambda status: update_connection_status(status, main_window.label_8)
        )
        wcs_server.start()

        dws_client = TcpClient(config["DWS_Client"]["ip"], config["DWS_Client"]["post"], handle_dws_message)
        dws_client.connection_status_signal.connect(
            lambda status: update_connection_status(status, main_window.label_6)
        )
        dws_client.start()

        ftp_config = config["FTP_Client"]
        sftp_client = FileTransferClient(
            protocol=ftp_config.get("protocol", "ftp"),
            host=ftp_config["ip"],
            port=int(ftp_config.get("port", 21)),
            user=ftp_config.get("username"),
            password=str(ftp_config.get("password", "")),
            passive_mode=ftp_config.get("passive_mode"),
        )
        if sftp_client.connect():
            update_ftp_status(True)
        else:
            update_ftp_status(False)
            main_logger.error("FTP/SFTP connection failed during startup")

        main_window.show()
        exit_code = app.exec_()

        main_logger.info(f"[EXIT] QApplication returned {exit_code}")
        stats.log_status(force=True)
        cleanup_runtime_resources(stop_workers=True)
        sys.exit(exit_code)
    except StartupError:
        raise
    except Exception as exc:
        raise StartupRuntimeError(f"Application failed during startup: {exc}") from exc
    finally:
        cleanup_runtime_resources(stop_workers=False)


def debug_process_info():
    pid = os.getpid()
    process = psutil.Process(pid)
    parent = psutil.Process(process.ppid())
    main_logger.info(
        f"[DEBUG] pid={pid}, process={process.name()}, parent_pid={process.ppid()}, parent={parent.name()}"
    )


def is_already_running():
    if os.path.exists(LOCK_FILE):
        try:
            with open(LOCK_FILE, "r") as file_obj:
                pid = int(file_obj.read())
            if psutil.pid_exists(pid):
                return True
        except Exception as exc:
            main_logger.warning(f"Failed to read lock file {LOCK_FILE}: {exc}")
    with open(LOCK_FILE, "w") as file_obj:
        file_obj.write(str(os.getpid()))
    return False


def release_lock():
    try:
        with open(LOCK_FILE, "r") as file_obj:
            pid = int(file_obj.read())
        if pid == os.getpid() and os.path.exists(LOCK_FILE):
            os.remove(LOCK_FILE)
    except FileNotFoundError:
        return
    except Exception as exc:
        main_logger.warning(f"Failed to release lock file {LOCK_FILE}: {exc}")


if __name__ == "__main__":
    try:
        if is_already_running():
            show_startup_error("程序已运行", "检测到程序已经在运行，请勿重复启动。")
            sys.exit(EXIT_ALREADY_RUNNING)

        validate_startup_health()
        debug_process_info()
        main_logger.info("[STARTUP] application bootstrap begin")
        start_app()
    except StartupHealthError as exc:
        main_logger.error(f"[STARTUP] health check failed:\n{exc}")
        show_startup_error("启动校验失败", str(exc))
        sys.exit(EXIT_STARTUP_HEALTH_FAILED)
    except StartupRuntimeError as exc:
        main_logger.error(f"[STARTUP] runtime initialization failed: {exc}\n{traceback.format_exc()}")
        show_startup_error("启动失败", str(exc))
        sys.exit(EXIT_STARTUP_RUNTIME_FAILED)
    finally:
        release_lock()
        main_logger.info("application exited")
