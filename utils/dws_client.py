import socket
import threading
import time

from PyQt5.QtCore import QObject, pyqtSignal

from utils.logger_util import mylog


STX = b"\x02"
ETX = b"\x03"
CONNECT_TIMEOUT = 10
RECONNECT_DELAY = 5
MAX_RECONNECT_DELAY = 30


def extract_framed_messages(buffer):
    messages = []

    while True:
        stx_index = buffer.find(STX)
        if stx_index < 0:
            return messages, b""

        if stx_index > 0:
            buffer = buffer[stx_index:]

        etx_index = buffer.find(ETX, 1)
        if etx_index < 0:
            return messages, buffer

        frame = buffer[1:etx_index]
        messages.append(frame)
        buffer = buffer[etx_index + 1 :]


def decode_frame(frame):
    try:
        payload = frame.decode("utf-8").strip()
    except UnicodeDecodeError:
        return None

    if not payload:
        return None

    if payload == "heartbeat":
        return None

    return payload


def format_payload_for_log(payload):
    return payload.replace("\r", "\\r").replace("\n", "\\n")


class TcpClient(QObject):
    connection_status_signal = pyqtSignal(str)

    def __init__(self, host, port, message_callback, reconnect_delay=RECONNECT_DELAY):
        super().__init__()
        self.host = host
        self.port = port
        self.message_callback = message_callback
        self.reconnect_delay = reconnect_delay

        self.client_socket = None
        self.disconnect_flag = True
        self.receive_thread = None
        self.reconnect_thread = None
        self._buffer = b""
        self._stop_event = threading.Event()
        self._reconnect_event = threading.Event()
        self._socket_lock = threading.RLock()
        self._status_lock = threading.Lock()
        self._last_status = None
        self._last_connect_error = None

    def _emit_status(self, status):
        with self._status_lock:
            if status == self._last_status:
                return
            self._last_status = status
        self.connection_status_signal.emit(status)

    def handle_connection_failure(self, error):
        self._last_connect_error = str(error)
        self.disconnect_flag = True
        self._emit_status("disconnected")

    def connect(self):
        with self._socket_lock:
            if self.client_socket is not None:
                self.close()

            try:
                client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                client_socket.settimeout(CONNECT_TIMEOUT)
                client_socket.connect((self.host, self.port))
                client_socket.settimeout(1.0)
                self.client_socket = client_socket
                self.disconnect_flag = False
                self._buffer = b""
                self._last_connect_error = None
                self._emit_status("connected")
                mylog.debug("Connected to server.")
                return True
            except (socket.timeout, ConnectionRefusedError) as exc:
                self.handle_connection_failure(exc)
            except Exception as exc:
                self.handle_connection_failure(exc)
        return False

    def _request_reconnect(self):
        if not self._stop_event.is_set():
            self._reconnect_event.set()

    def _handle_disconnect(self, reason):
        if self._stop_event.is_set():
            self.disconnect_flag = True
            self._emit_status("disconnected")
            self.close()
            return
        if reason:
            mylog.error(f"Error while receiving data: {reason}")
        self.disconnect_flag = True
        self._emit_status("disconnected")
        self.close()
        self._request_reconnect()

    def receive_data(self):
        while not self._stop_event.is_set() and not self.disconnect_flag:
            try:
                received_data = self.client_socket.recv(4096)
                if not received_data:
                    raise ConnectionError("Server disconnected.")

                self._buffer += received_data
                frames, self._buffer = extract_framed_messages(self._buffer)
                for frame in frames:
                    payload = decode_frame(frame)
                    if payload is not None:
                        self.message_callback(payload)

            except socket.timeout:
                continue
            except (socket.error, ConnectionError) as exc:
                self._handle_disconnect(exc)
                return
            except Exception as exc:
                mylog.error(f"Unexpected error in receive_data: {exc}", exc_info=True)
                self._handle_disconnect(exc)
                return

    def close(self):
        with self._socket_lock:
            if self.client_socket:
                try:
                    self.client_socket.shutdown(socket.SHUT_RDWR)
                except Exception as exc:
                    mylog.warning(f"Error during socket shutdown: {exc}")
                finally:
                    self.client_socket.close()
                    mylog.debug("Connection closed.")
                    self.client_socket = None
            self._buffer = b""

    def reconnect_loop(self):
        while not self._stop_event.is_set():
            self._reconnect_event.wait()
            self._reconnect_event.clear()

            attempt = 0
            while not self._stop_event.is_set() and self.disconnect_flag:
                attempt += 1
                retry_delay = min(self.reconnect_delay * (2 ** max(attempt - 1, 0)), MAX_RECONNECT_DELAY)
                mylog.debug(f"Attempting to reconnect attempt={attempt}...")
                if self.connect():
                    self.start_receiving_thread()
                    mylog.debug("Reconnected successfully.")
                    break
                mylog.warning(
                    f"Reconnect attempt={attempt} failed: {self._last_connect_error}; retry_in={retry_delay}s"
                )
                time.sleep(retry_delay)

    def start_receiving_thread(self):
        if self.receive_thread and self.receive_thread.is_alive():
            return
        self.receive_thread = threading.Thread(target=self.receive_data, daemon=True)
        self.receive_thread.start()

    def start(self):
        self._stop_event.clear()
        if not self.reconnect_thread or not self.reconnect_thread.is_alive():
            self.reconnect_thread = threading.Thread(target=self.reconnect_loop, daemon=True)
            self.reconnect_thread.start()
        self._request_reconnect()

    def stop(self):
        mylog.debug("Stopping the client...")
        self._stop_event.set()
        self.disconnect_flag = True
        self._reconnect_event.set()
        self.close()

        current_thread = threading.current_thread()
        if self.receive_thread and self.receive_thread.is_alive() and self.receive_thread is not current_thread:
            self.receive_thread.join(timeout=2)
        if self.reconnect_thread and self.reconnect_thread.is_alive() and self.reconnect_thread is not current_thread:
            self.reconnect_thread.join(timeout=2)

        self._emit_status("disconnected")
        mylog.debug("Client stopped.")
