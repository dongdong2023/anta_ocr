import socket
import threading
import time
import unittest
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.dws_client import TcpClient, decode_frame, extract_framed_messages


class DwsFrameParsingTests(unittest.TestCase):
    def test_extract_single_frame(self):
        data = b'\x02{"cam_num":5}\x03'
        frames, remain = extract_framed_messages(data)
        self.assertEqual(frames, [b'{"cam_num":5}'])
        self.assertEqual(remain, b"")

    def test_extract_sticky_frames(self):
        data = b'\x02{"cam_num":5}\x03\x02{"cam_num":3}\x03'
        frames, remain = extract_framed_messages(data)
        self.assertEqual(frames, [b'{"cam_num":5}', b'{"cam_num":3}'])
        self.assertEqual(remain, b"")

    def test_extract_partial_frame_keeps_buffer(self):
        data = b'\x02{"cam_num":5'
        frames, remain = extract_framed_messages(data)
        self.assertEqual(frames, [])
        self.assertEqual(remain, data)

    def test_extract_drops_prefix_bytes(self):
        data = b"noise\x02{\"cam_num\":5}\x03"
        frames, remain = extract_framed_messages(data)
        self.assertEqual(frames, [b'{"cam_num":5}'])
        self.assertEqual(remain, b"")

    def test_decode_frame_filters_heartbeat_but_keeps_non_json_payload(self):
        self.assertIsNone(decode_frame(b"heartbeat"))
        self.assertEqual(decode_frame(b"devState01_00_01_01_01"), "devState01_00_01_01_01")
        self.assertEqual(decode_frame(b'{"cam_num":'), '{"cam_num":')
        self.assertEqual(decode_frame(b'{"cam_num":5}'), '{"cam_num":5}')


class DwsClientIntegrationTests(unittest.TestCase):
    def test_initial_disconnected_status_is_emitted_once(self):
        client = TcpClient("127.0.0.1", 1, lambda _message: None)
        statuses = []
        client.connection_status_signal.connect(statuses.append)

        client.handle_connection_failure(ConnectionRefusedError("boom"))
        client.handle_connection_failure(ConnectionRefusedError("boom"))

        self.assertEqual(statuses, ["disconnected"])

    def test_client_receives_fragmented_and_sticky_frames(self):
        received = []
        received_event = threading.Event()
        payload_1 = b'\x02{"cam_num":5,"left":["Barcode;1233213;3000;10;3500;700"]}\x03'
        payload_2 = b'\x02{"cam_num":3,"right":["Barcode;noread"]}\x03'

        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]

        def callback(message):
            received.append(message)
            if len(received) >= 2:
                received_event.set()

        def server_worker():
            conn, _ = server.accept()
            try:
                conn.sendall(payload_1[:10])
                time.sleep(0.05)
                conn.sendall(payload_1[10:] + payload_2)
                time.sleep(0.2)
            finally:
                conn.close()
                server.close()

        threading.Thread(target=server_worker, daemon=True).start()

        client = TcpClient("127.0.0.1", port, callback, reconnect_delay=0.1)
        try:
            client.start()
            self.assertTrue(received_event.wait(timeout=3), "client did not receive expected framed messages")
            self.assertEqual(len(received), 2)
            self.assertIn('"cam_num":5', received[0])
            self.assertIn('"cam_num":3', received[1])
        finally:
            client.stop()

    def test_client_forwards_non_json_frames(self):
        received = []
        received_event = threading.Event()
        payload = b"\x02devState01_00_01_01_01\x03"

        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]

        def callback(message):
            received.append(message)
            received_event.set()

        def server_worker():
            conn, _ = server.accept()
            try:
                conn.sendall(payload)
                time.sleep(0.2)
            finally:
                conn.close()
                server.close()

        threading.Thread(target=server_worker, daemon=True).start()

        client = TcpClient("127.0.0.1", port, callback, reconnect_delay=0.1)
        try:
            client.start()
            self.assertTrue(received_event.wait(timeout=3), "client did not receive non-json frame")
            self.assertEqual(received, ["devState01_00_01_01_01"])
        finally:
            client.stop()


if __name__ == "__main__":
    unittest.main()
