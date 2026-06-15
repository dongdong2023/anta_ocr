import json
import socket
import threading
import time
import unittest
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.wcs_server import TcpServer, extract_framed_messages


def decode_outbound_frame(raw):
    assert raw[0:1] == b"\x02"
    assert raw[-1:] == b"\x03"
    frame_length = int.from_bytes(raw[1:5], byteorder="big")
    payload = raw[5:-1]
    return frame_length, payload


class WcsFrameParsingTests(unittest.TestCase):
    def test_extract_single_frame(self):
        frames, remain = extract_framed_messages(b'\x02{"ok":1}\x03', ("127.0.0.1", 1))
        self.assertEqual(frames, [b'{"ok":1}'])
        self.assertEqual(remain, b"")

    def test_extract_sticky_and_partial_frames(self):
        data = b'\x02{"a":1}\x03\x02{"b":2}'
        frames, remain = extract_framed_messages(data, ("127.0.0.1", 1))
        self.assertEqual(frames, [b'{"a":1}'])
        self.assertEqual(remain, b'\x02{"b":2}')

    def test_extract_drops_prefix_bytes(self):
        frames, remain = extract_framed_messages(b"garbage\x02{\"ok\":1}\x03", ("127.0.0.1", 1))
        self.assertEqual(frames, [b'{"ok":1}'])
        self.assertEqual(remain, b"")


class WcsServerIntegrationTests(unittest.TestCase):
    def test_initial_disconnected_status_is_emitted_once(self):
        server = TcpServer("127.0.0.1", 0, heartbeat_interval=60)
        statuses = []
        server.connection_status_signal.connect(statuses.append)

        server._emit_connection_status()
        server._emit_connection_status()

        self.assertEqual(statuses, ["disconnected"])

    def test_server_receives_fragmented_frames_and_ignores_heartbeat(self):
        received = []
        received_event = threading.Event()

        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.bind(("127.0.0.1", 0))
        port = server_sock.getsockname()[1]
        server_sock.close()

        server = TcpServer("127.0.0.1", port, data_callback=lambda data: received.append(data), heartbeat_interval=60)
        server.start()
        time.sleep(0.2)

        client = socket.create_connection(("127.0.0.1", port), timeout=3)
        try:
            payload = b'\x02{"boxModel":"2","imgUrl":"/ocr2/test"}\x03'
            client.sendall(b'\x02heartbeat\x03' + payload[:8])
            time.sleep(0.05)
            client.sendall(payload[8:])

            deadline = time.time() + 3
            while time.time() < deadline:
                if received:
                    received_event.set()
                    break
                time.sleep(0.05)

            self.assertTrue(received_event.is_set(), "server did not receive expected payload")
            self.assertEqual(received[0]["boxModel"], "2")
            self.assertEqual(received[0]["imgUrl"], "/ocr2/test")
        finally:
            client.close()
            server.stop()

    def test_server_send_wraps_payload_with_stx_length_etx(self):
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.bind(("127.0.0.1", 0))
        port = server_sock.getsockname()[1]
        server_sock.close()

        server = TcpServer("127.0.0.1", port, heartbeat_interval=60)
        server.start()
        time.sleep(0.2)

        client = socket.create_connection(("127.0.0.1", port), timeout=3)
        client.settimeout(3)
        try:
            deadline = time.time() + 3
            while time.time() < deadline and server.client_conn is None:
                time.sleep(0.05)

            self.assertTrue(server.send({"status": "ok", "value": 1}))
            raw = client.recv(4096)
            frame_length, payload_bytes = decode_outbound_frame(raw)
            self.assertEqual(frame_length, len(raw))
            payload = json.loads(payload_bytes.decode("utf-8"))
            self.assertEqual(payload, {"status": "ok", "value": 1})
        finally:
            client.close()
            server.stop()

    def test_create_message_adds_total_length_field(self):
        server = TcpServer("127.0.0.1", 0, heartbeat_interval=60)

        heartbeat = server._create_message("heartbeat")

        frame_length, payload_bytes = decode_outbound_frame(heartbeat)
        self.assertEqual(frame_length, 15)
        self.assertEqual(len(heartbeat), 15)
        self.assertEqual(payload_bytes, b"heartbeat")

    def test_create_message_length_includes_stx_length_payload_and_etx(self):
        server = TcpServer("127.0.0.1", 0, heartbeat_interval=60)

        frame = server._create_message({"devNo": "001", "boxModel": "1"})

        frame_length, payload_bytes = decode_outbound_frame(frame)
        self.assertEqual(frame_length, len(frame))
        self.assertEqual(frame_length, 1 + 4 + len(payload_bytes) + 1)

    def test_server_allows_two_clients_and_rejects_third(self):
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.bind(("127.0.0.1", 0))
        port = server_sock.getsockname()[1]
        server_sock.close()

        server = TcpServer("127.0.0.1", port, heartbeat_interval=60)
        server.start()
        time.sleep(0.2)

        clients = []
        try:
            for _ in range(2):
                client = socket.create_connection(("127.0.0.1", port), timeout=3)
                client.settimeout(3)
                clients.append(client)

            deadline = time.time() + 3
            while time.time() < deadline:
                with server._client_lock:
                    if len(server._clients) == 2:
                        break
                time.sleep(0.05)

            with server._client_lock:
                self.assertEqual(len(server._clients), 2)

            self.assertTrue(server.send({"status": "ok"}))
            for client in clients:
                raw = client.recv(4096)
                frame_length, payload_bytes = decode_outbound_frame(raw)
                self.assertEqual(frame_length, len(raw))
                payload = json.loads(payload_bytes.decode("utf-8"))
                self.assertEqual(payload, {"status": "ok"})

            third_client = socket.create_connection(("127.0.0.1", port), timeout=3)
            third_client.settimeout(3)
            try:
                deadline = time.time() + 3
                rejected = False
                while time.time() < deadline:
                    data = third_client.recv(4096)
                    if data == b"":
                        rejected = True
                        break
                self.assertTrue(rejected, "third client was not rejected")
            finally:
                third_client.close()
        finally:
            for client in clients:
                client.close()
            server.stop()


if __name__ == "__main__":
    unittest.main()
