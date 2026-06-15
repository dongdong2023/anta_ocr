import argparse
import json
import socket
import time


DEFAULT_IMAGE_PATH = "G:/SICK DWS/image/2025/10/28/15/20251028153346129"
DEFAULT_MESSAGE = {
    "left": ["Barcode;1233213;3000;10;3500;700"],
    "right": ["Barcode;noread"],
    "top": ["Barcode;noread"],
    "back": ["Barcode;noread"],
    "front": ["Barcode;noread"],
    "image_path": DEFAULT_IMAGE_PATH,
    "cam_num": 5,
}


def build_payload(image_path):
    message = dict(DEFAULT_MESSAGE)
    message["image_path"] = image_path
    return b"\x02" + json.dumps(message, ensure_ascii=False).encode("utf-8") + b"\x03"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2002)
    parser.add_argument("--listen", action="store_true")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--interval", type=float, default=0.0)
    parser.add_argument("--hold-seconds", type=float, default=10.0)
    parser.add_argument("--send-delay", type=float, default=1.0)
    parser.add_argument("--image-path", default=DEFAULT_IMAGE_PATH)
    args = parser.parse_args()
    payload = build_payload(args.image_path)

    if args.listen:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((args.host, args.port))
            server.listen(1)
            print(f"[DWS] waiting for client on {args.host}:{args.port}")
            conn, addr = server.accept()
            with conn:
                print(f"[DWS] client connected from {addr}")
                time.sleep(args.send_delay)
                for index in range(args.count):
                    conn.sendall(payload)
                    print(f"[DWS] payload sent {index + 1}/{args.count}")
                    if index < args.count - 1 and args.interval > 0:
                        time.sleep(args.interval)
                time.sleep(args.hold_seconds)
        return

    for index in range(args.count):
        with socket.create_connection((args.host, args.port), timeout=5) as conn:
            conn.sendall(payload)
        print(f"[DWS] payload sent to {args.host}:{args.port} {index + 1}/{args.count}")
        if index < args.count - 1 and args.interval > 0:
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
