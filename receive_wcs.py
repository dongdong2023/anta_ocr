import argparse
import socket
import time


STX = b"\x02"
ETX = b"\x03"


def extract_frames(buffer):
    frames = []
    while True:
        stx_index = buffer.find(STX)
        if stx_index < 0:
            return frames, b""
        if stx_index > 0:
            buffer = buffer[stx_index:]
        etx_index = buffer.find(ETX, 1)
        if etx_index < 0:
            return frames, buffer
        frames.append(buffer[1:etx_index])
        buffer = buffer[etx_index + 1 :]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=40000)
    parser.add_argument("--retry-seconds", type=float, default=15.0)
    parser.add_argument("--recv-timeout", type=float, default=15.0)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()

    deadline = time.time() + args.retry_seconds
    conn = None
    while time.time() < deadline:
        try:
            conn = socket.create_connection((args.host, args.port), timeout=2)
            break
        except OSError:
            time.sleep(0.5)

    if conn is None:
        raise TimeoutError(f"Unable to connect to WCS server at {args.host}:{args.port}")

    with conn:
        conn.settimeout(args.recv_timeout)
        print(f"[WCS] connected to {args.host}:{args.port}")
        received = 0
        buffer = b""
        while received < args.count:
            data = conn.recv(65535)
            if not data:
                break
            buffer += data
            frames, buffer = extract_frames(buffer)
            for frame in frames:
                received += 1
                print(f"[WCS] frame {received}/{args.count}")
                print(frame.decode("utf-8", errors="replace"))
                if received >= args.count:
                    break


if __name__ == "__main__":
    main()
