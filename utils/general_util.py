import time
from datetime import datetime

from utils.config_util import get_config


def get_image_path(timestamp_ms):
    config = get_config()
    now = datetime.fromtimestamp(timestamp_ms / 1000)
    return (
        f'/ocr{config["WCS_Server"]["ocr_id"]}/'
        f"{now.year}/{str(now.month).zfill(2)}/{str(now.day).zfill(2)}/"
        f"{str(now.hour).zfill(2)}/{timestamp_ms}"
    )


def format_send_time(timestamp_ms):
    timestamp = datetime.fromtimestamp(timestamp_ms / 1000)
    return timestamp.strftime("%Y-%m-%d %H:%M:%S.") + f"{timestamp_ms % 1000:03d}"


def get_model_info(dws_data, message):
    model = []
    items = list(dws_data.items())
    for key, value in items:
        model_json = {"bcrId": key}
        for data in value:
            parts = data.split(";")
            if len(parts) < 2:
                continue

            ean_value = parts[1]
            if ("Datacode" in data) and (key == "left"):
                if "qrCodeAB" in model_json:
                    model_json["qrCodeAB"] += "," + ean_value
                else:
                    model_json["qrCodeAB"] = ean_value
                    model_json["stampAB"] = message["stampAB"]
            elif ("Datacode" in data) and (key == "right"):
                if "qrCodeAB" in model_json:
                    model_json["qrCodeAB"] += "," + ean_value
                else:
                    model_json["qrCodeAB"] = ean_value
            else:
                if "boxBarcode" in model_json:
                    model_json["boxBarcode"] += "," + ean_value
                else:
                    model_json["boxBarcode"] = ean_value

        model.append(model_json)

    return model


def json_format_data(message, dws_data):
    config = get_config()
    formatted_dws_data = {
        key: value
        for key, value in dws_data.items()
        if key not in {"image_path", "cam_num"}
    }

    timestamp_ms = int(time.time() * 1000)
    sendtime = format_send_time(timestamp_ms)
    ocruuid = str(timestamp_ms)
    dev_no = config["WCS_Server"]["ocr_id"]
    img_url = get_image_path(timestamp_ms)

    if message["boxModel"] == 1:
        model = get_model_info(formatted_dws_data, message)
        result_json = {
            "devNo": dev_no,
            "ocrUuid": ocruuid,
            "boxModel": "1",
            "imgUrl": img_url,
            "boxModel1": model,
            "sendTime": sendtime,
        }
    elif message["boxModel"] == 2:
        model2 = []
        for key, value in formatted_dws_data.items():
            bcrid_code_list = []
            for code_value in value:
                parts = code_value.split(";")
                if len(parts) >= 2:
                    bcrid_code_list.append(parts[1])
            model2.append({"bcrId": key, "barcode": ",".join(bcrid_code_list)})
        result_json = {
            "devNo": dev_no,
            "ocrUuid": ocruuid,
            "boxModel": "2",
            "imgUrl": img_url,
            "boxModel2": model2,
            "sendTime": sendtime,
        }
    else:
        ocr_result = []
        for result in message["ocr"]:
            ocr_result.append(
                {
                    "scanModel": result["scanModel"],
                    "PO": result["PO"],
                    "EAN": result["EAN"],
                    "goodNo": result["goodNo"],
                    "size": result["size"],
                    "qty": result["qty"],
                    "GS1": result["GS1"],
                }
            )
        result_json = {
            "devNo": dev_no,
            "ocrUuid": ocruuid,
            "boxModel": "3",
            "imgUrl": img_url,
            "boxModel3": ocr_result,
            "sendTime": sendtime,
        }
    return result_json
