import argparse
import posixpath
import socket
import socketserver
import threading
from pathlib import Path


class FTPHandler(socketserver.StreamRequestHandler):
    def setup(self):
        super().setup()
        self.cwd = "/"
        self.pending_user = None
        self.authenticated = False
        self.pasv_listener = None

    def finish(self):
        self._close_pasv_listener()
        super().finish()

    def handle(self):
        self._reply("220 Local FTP test server ready")
        while True:
            raw = self.rfile.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            parts = line.split(" ", 1)
            command = parts[0].upper()
            argument = parts[1] if len(parts) > 1 else ""
            if not self._dispatch(command, argument):
                break

    def _dispatch(self, command, argument):
        if command == "USER":
            return self._handle_user(argument)
        if command == "PASS":
            return self._handle_pass(argument)
        if command == "SYST":
            self._reply("215 UNIX Type: L8")
            return True
        if command == "FEAT":
            self._reply("211 no-features")
            return True
        if command == "OPTS":
            self._reply("200 OPTS ok")
            return True
        if command == "TYPE":
            self._reply("200 Type set")
            return True
        if command == "PWD":
            self._require_auth()
            self._reply(f'257 "{self.cwd}" is the current directory')
            return True
        if command == "CWD":
            self._require_auth()
            return self._handle_cwd(argument)
        if command == "MKD":
            self._require_auth()
            return self._handle_mkd(argument)
        if command == "PASV":
            self._require_auth()
            return self._handle_pasv()
        if command == "STOR":
            self._require_auth()
            return self._handle_stor(argument)
        if command == "NOOP":
            self._reply("200 NOOP ok")
            return True
        if command == "QUIT":
            self._reply("221 Bye")
            return False
        self._reply("502 Command not implemented")
        return True

    def _handle_user(self, username):
        if username != self.server.username:
            self.pending_user = None
            self._reply("530 Invalid username")
            return True
        self.pending_user = username
        self._reply("331 Password required")
        return True

    def _handle_pass(self, password):
        if self.pending_user != self.server.username or password != self.server.password:
            self.pending_user = None
            self.authenticated = False
            self._reply("530 Login or password incorrect!")
            return True
        self.authenticated = True
        self._reply("230 Login successful")
        return True

    def _handle_cwd(self, ftp_path):
        target = self._resolve_ftp_path(ftp_path)
        if not target.exists() or not target.is_dir():
            self._reply("550 Directory not found")
            return True
        self.cwd = self._normalize_ftp_path(ftp_path)
        self._reply("250 Directory changed")
        return True

    def _handle_mkd(self, ftp_path):
        target = self._resolve_ftp_path(ftp_path)
        target.mkdir(parents=True, exist_ok=True)
        self._reply(f'257 "{self._normalize_ftp_path(ftp_path)}" created')
        return True

    def _handle_pasv(self):
        self._close_pasv_listener()
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        self.pasv_listener = listener
        host, port = listener.getsockname()
        p1, p2 = divmod(port, 256)
        self._reply(f"227 Entering Passive Mode (127,0,0,1,{p1},{p2})")
        return True

    def _handle_stor(self, ftp_path):
        if self.pasv_listener is None:
            self._reply("425 Use PASV first")
            return True
        target = self._resolve_ftp_path(ftp_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._reply("150 Opening data connection")
        data_conn, _ = self.pasv_listener.accept()
        try:
            with data_conn, open(target, "wb") as file_obj:
                while True:
                    chunk = data_conn.recv(65536)
                    if not chunk:
                        break
                    file_obj.write(chunk)
        finally:
            self._close_pasv_listener()
        print(f"[FTP] stored {target}")
        self._reply("226 Transfer complete")
        return True

    def _require_auth(self):
        if not self.authenticated:
            raise ConnectionError("Client is not authenticated")

    def _resolve_ftp_path(self, ftp_path):
        normalized = self._normalize_ftp_path(ftp_path).lstrip("/")
        return (self.server.root / Path(normalized.replace("/", "\\"))).resolve()

    def _normalize_ftp_path(self, ftp_path):
        base = ftp_path if ftp_path.startswith("/") else posixpath.join(self.cwd, ftp_path)
        normalized = posixpath.normpath(base.replace("\\", "/"))
        if normalized in (".", ""):
            return "/"
        if not normalized.startswith("/"):
            normalized = "/" + normalized
        return normalized

    def _close_pasv_listener(self):
        if self.pasv_listener is not None:
            try:
                self.pasv_listener.close()
            finally:
                self.pasv_listener = None

    def _reply(self, message):
        self.wfile.write(f"{message}\r\n".encode("utf-8"))
        self.wfile.flush()


class ThreadedFTPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True

    def __init__(self, server_address, handler_class, root, username, password):
        super().__init__(server_address, handler_class)
        self.root = Path(root).resolve()
        self.username = username
        self.password = password


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2122)
    parser.add_argument("--root", required=True)
    parser.add_argument("--username", required=True)
    parser.add_argument("--password", required=True)
    args = parser.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    server = ThreadedFTPServer((args.host, args.port), FTPHandler, root, args.username, args.password)
    print(f"[FTP] listening on {args.host}:{args.port} root={root}")
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
