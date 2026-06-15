import time
from threading import Lock

from utils.logger_util import get_timing_logger


class Statistics:
    def __init__(self):
        self._lock = Lock()
        self.started_at = time.time()
        self.trigger_num = 0
        self.left_img_num = 0
        self.right_img_num = 0
        self.front_img_num = 0
        self.back_img_num = 0
        self.top_img_num = 0
        self.box_type1 = 0
        self.box_type2 = 0
        self.box_type3 = 0
        self.wcs_sent_num = 0
        self.sftp_upload_num = 0
        self.model_flow_num = 0
        self.model_flow_total_sec = 0.0
        self.format_only_flow_num = 0
        self.format_only_flow_total_sec = 0.0

    def update(self, **kwargs):
        with self._lock:
            for key, value in kwargs.items():
                setattr(self, key, getattr(self, key) + value)

    def record_json_flow(self, flow_type, elapsed_sec):
        with self._lock:
            if flow_type == "model_inference":
                self.model_flow_num += 1
                self.model_flow_total_sec += elapsed_sec
            elif flow_type == "format_only":
                self.format_only_flow_num += 1
                self.format_only_flow_total_sec += elapsed_sec

    @staticmethod
    def _average(total, count):
        if count <= 0:
            return 0.0
        return total / count

    def snapshot(self):
        with self._lock:
            return {
                "uptime_sec": max(time.time() - self.started_at, 0.0),
                "trigger_num": self.trigger_num,
                "left_img_num": self.left_img_num,
                "right_img_num": self.right_img_num,
                "front_img_num": self.front_img_num,
                "back_img_num": self.back_img_num,
                "top_img_num": self.top_img_num,
                "box_type1": self.box_type1,
                "box_type2": self.box_type2,
                "box_type3": self.box_type3,
                "wcs_sent_num": self.wcs_sent_num,
                "sftp_upload_num": self.sftp_upload_num,
                "model_flow_num": self.model_flow_num,
                "model_flow_avg_sec": self._average(self.model_flow_total_sec, self.model_flow_num),
                "format_only_flow_num": self.format_only_flow_num,
                "format_only_flow_avg_sec": self._average(
                    self.format_only_flow_total_sec, self.format_only_flow_num
                ),
            }

    def log_status(self, force=False, interval=10):
        status = self.snapshot()
        if not force and interval > 0 and status["trigger_num"] % interval != 0:
            return
        get_timing_logger().info(
            f"[STATS] uptime={status['uptime_sec']:.1f}s, "
            f"jsonReceived={status['trigger_num']}, "
            f"modelFlow={status['model_flow_num']} avg={status['model_flow_avg_sec']:.3f}s, "
            f"formatOnlyFlow={status['format_only_flow_num']} avg={status['format_only_flow_avg_sec']:.3f}s, "
            f"left={status['left_img_num']}, right={status['right_img_num']}, "
            f"front={status['front_img_num']}, back={status['back_img_num']}, top={status['top_img_num']}, "
            f"boxType1={status['box_type1']}, boxType2={status['box_type2']}, boxType3={status['box_type3']}, "
            f"wcsSent={status['wcs_sent_num']}, sftpUploaded={status['sftp_upload_num']}"
        )


stats = Statistics()
