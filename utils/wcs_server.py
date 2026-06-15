import json
import socket
import threading
import time

from PyQt5.QtCore import QObject, pyqtSignal

from utils.logger_util import get_heartbeat_logger, mylog


STX = b"\x02"
ETX = b"\x03"
LENGTH_FIELD_SIZE = 4
PORT_IN_USE_ERRNOS = {98, 10048}


heartbeat_log = get_heartbeat_logger()


def extract_framed_messages(buffer, client_address=None):
    frames = []

    while True:
        stx_index = buffer.find(STX)
        if stx_index < 0:
            if buffer:
                mylog.error(f"Discarding invalid data from {client_address}: {buffer.hex()}")
            return frames, b""

        if stx_index > 0:
            invalid_prefix = buffer[:stx_index]
            mylog.error(f"Discarding invalid prefix from {client_address}: {invalid_prefix.hex()}")
            buffer = buffer[stx_index:]

        etx_index = buffer.find(ETX, 1)
        if etx_index < 0:
            return frames, buffer

        frames.append(buffer[1:etx_index])
        buffer = buffer[etx_index + 1 :]


class TcpServer(QObject):
    connection_status_signal = pyqtSignal(str)

    def __init__(self, ip, port, data_callback=None, heartbeat_interval=8, max_clients=2):
        super().__init__()
        self.tcp_socket = None
        self.client_conn = None
        self.client_address = None
        self.max_clients = max_clients
        self.ip = ip
        self.port = port
        self.running = False
        self.data_callback = data_callback
        self.heartbeat_interval = heartbeat_interval
        self._clients = {}
        self._send_lock = threading.Lock()
        self._client_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._server_thread = None
        self._heartbeat_thread = None
        self._last_status = None

    def start(self):
        try:
            self._stop_event.clear()
            self._initialize_socket()
            self._start_server_thread()
            self._start_heartbeat_thread()
        except Exception as exc:
            mylog.error(f"Failed to start server: {exc}", exc_info=True)
            self.stop()
            raise

    def stop(self):
        self.running = False
        self._stop_event.set()
        self._close_server()
        self._close_client()

    def _initialize_socket(self):
        try:
            self.tcp_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.tcp_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.tcp_socket.bind((self.ip, self.port))
            self.tcp_socket.listen(self.max_clients)
            self.tcp_socket.setblocking(False)
            self.running = True
            mylog.debug(f"TCP server is listening on {self.ip}:{self.port}")
        except socket.error as exc:
            mylog.error(f"Failed to bind to {self.ip}:{self.port}: {exc}")
            if getattr(exc, "errno", None) in PORT_IN_USE_ERRNOS:
                raise RuntimeError(f"Port {self.port} is already in use.") from exc
            raise

    def _start_server_thread(self):
        if self._server_thread and self._server_thread.is_alive():
            return
        self._server_thread = threading.Thread(target=self._handle_connections, daemon=True)
        self._server_thread.start()

    def _start_heartbeat_thread(self):
        if self._heartbeat_thread and self._heartbeat_thread.is_alive():
            return
        self._heartbeat_thread = threading.Thread(target=self._send_heartbeat, daemon=True)
        self._heartbeat_thread.start()
        heartbeat_log.debug("TCP server started heartbeat")

    def _handle_connections(self):
        while self.running and not self._stop_event.is_set():
            try:
                client_conn, client_address = self.tcp_socket.accept()
                with self._client_lock:
                    if len(self._clients) >= self.max_clients:
                        client_conn.close()
                        mylog.error(
                            f"Rejected new connection from {client_address} because max clients "
                            f"({self.max_clients}) are active."
                        )
                        continue

                    client_conn.setblocking(False)
                    self._clients[client_conn] = {
                        "address": client_address,
                        "buffer": b"",
                    }
                    self._refresh_primary_client()

                mylog.debug(f"New connection from {client_address}")
                self._emit_connection_status()
                threading.Thread(
                    target=self._receive_data,
                    args=(client_conn,),
                    daemon=True,
                ).start()
            except BlockingIOError:
                time.sleep(0.1)
            except OSError as exc:
                if self._stop_event.is_set() or not self.running:
                    return
                mylog.error(f"Error handling connection: {exc}", exc_info=True)
            except Exception as exc:
                if self._stop_event.is_set() or not self.running:
                    return
                mylog.error(f"Error handling connection: {exc}", exc_info=True)

    def _receive_data(self, client_conn):
        while self.running and not self._stop_event.is_set():
            with self._client_lock:
                client_state = self._clients.get(client_conn)

            if not client_state:
                break
            client_address = client_state["address"]

            try:
                received_data = client_conn.recv(4096)
                if not received_data:
                    mylog.debug(f"Client {client_address} disconnected.")
                    break
                self._process_received_data(client_conn, received_data)
            except BlockingIOError:
                time.sleep(0.01)
            except OSError as exc:
                if self._stop_event.is_set() or not self.running:
                    break
                mylog.error(f"Error receiving data from {client_address}: {exc}")
                break
            except Exception as exc:
                if self._stop_event.is_set() or not self.running:
                    break
                mylog.error(f"Unexpected error receiving data from {client_address}: {exc}", exc_info=True)
                break
        self._close_client(client_conn)

    def _process_received_data(self, client_conn, received_data):
        with self._client_lock:
            client_state = self._clients.get(client_conn)
            if not client_state:
                return
            client_address = client_state["address"]
            client_state["buffer"] += received_data
            frames, client_state["buffer"] = extract_framed_messages(client_state["buffer"], client_address)

        for frame in frames:
            self._handle_frame(frame, client_address)

    def _handle_frame(self, frame, client_address):
        try:
            decoded = frame.decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            mylog.error(f"Failed to decode data from {client_address}: {exc}")
            return

        if not decoded:
            mylog.error(f"Received empty frame from {client_address}")
            return

        if decoded == "heartbeat":
            heartbeat_log.debug(f"Received heartbeat from {client_address}")
            return

        try:
            data = json.loads(decoded)
            mylog.debug(f"Received JSON data: {data}")
            if self.data_callback:
                self.data_callback(data)
        except json.JSONDecodeError as exc:
            mylog.error(f"Failed to decode JSON data from {client_address}: {exc}; payload={decoded}")

    def _close_server(self):
        if self.tcp_socket:
            self.tcp_socket.close()
            self.tcp_socket = None
            mylog.debug("Server has been stopped.")

    def _close_client(self, client_conn=None):
        with self._client_lock:
            if client_conn is None:
                client_items = list(self._clients.items())
            else:
                client_state = self._clients.get(client_conn)
                client_items = [(client_conn, client_state)] if client_state else []

            for conn, client_state in client_items:
                try:
                    conn.close()
                finally:
                    client_address = client_state["address"]
                    mylog.debug(f"Closed connection to {client_address}")
                    self._clients.pop(conn, None)

            self._refresh_primary_client()
            self._emit_connection_status()

    def send(self, json_data):
        with self._client_lock:
            clients = [(conn, state["address"]) for conn, state in self._clients.items()]

        if not clients:
            mylog.warning("Skip sending WCS message because no active client connection is available.")
            return False

        message = self._create_message(json_data)
        payload_size = len(message) - LENGTH_FIELD_SIZE - 2
        sent_count = 0
        for client_conn, client_address in clients:
            with self._send_lock:
                try:
                    client_conn.sendall(message)
                    sent_count += 1
                    mylog.debug(f"Sent message to {client_address} payload_bytes={payload_size}")
                except Exception as exc:
                    if not self._stop_event.is_set():
                        mylog.error(f"Failed to send message to {client_address}: {exc}", exc_info=True)
                    self._close_client(client_conn)
        return sent_count > 0

    def _create_message(self, content):
        if isinstance(content, (dict, list)):
            data = json.dumps(content, ensure_ascii=False).encode("utf-8")
        else:
            data = str(content).encode("utf-8")
        total_length = len(STX) + LENGTH_FIELD_SIZE + len(data) + len(ETX)
        return STX + total_length.to_bytes(LENGTH_FIELD_SIZE, byteorder="big") + data + ETX

    def _send_heartbeat(self):
        while self.running and not self._stop_event.is_set():
            with self._client_lock:
                clients = [(conn, state["address"]) for conn, state in self._clients.items()]

            for client_conn, client_address in clients:
                try:
                    heartbeat_msg = self._create_message("heartbeat")
                    with self._send_lock:
                        client_conn.sendall(heartbeat_msg)
                except Exception as exc:
                    if not self._stop_event.is_set():
                        heartbeat_log.error(f"Failed to send heartbeat to {client_address}: {exc}", exc_info=True)
                    self._close_client(client_conn)
            time.sleep(self.heartbeat_interval)

    def _refresh_primary_client(self):
        if self._clients:
            self.client_conn, client_state = next(iter(self._clients.items()))
            self.client_address = client_state["address"]
        else:
            self.client_conn = None
            self.client_address = None

    def _emit_connection_status(self):
        status = "connected" if self._clients else "disconnected"
        if status == self._last_status:
            return
        self._last_status = status
        self.connection_status_signal.emit(status)
