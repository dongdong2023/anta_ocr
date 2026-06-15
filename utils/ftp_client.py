import os
import posixpath
import shutil
import socket
import tempfile
import time
from ftplib import FTP

import paramiko

from utils.logger_util import get_sftp_logger


sftp_logger = get_sftp_logger()


class BaseFileTransferClient:
    def __init__(self, host, port, user, password, timeout=5):
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.timeout = timeout
        self.client = None

    def connect(self):
        raise NotImplementedError

    def close(self):
        raise NotImplementedError

    def is_connected(self):
        raise NotImplementedError

    def reconnect(self):
        self.close()
        return self.connect()

    def make_dirs(self, remote_dir):
        raise NotImplementedError

    def upload_file(self, local_path, remote_path, max_retries=3):
        raise NotImplementedError


class SFTPClient(BaseFileTransferClient):
    def __init__(self, host, port, user, password, timeout=5):
        super().__init__(host, port, user, password, timeout)
        self.transport = None
        self.sftp = None

    def connect(self):
        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
            self.transport = paramiko.Transport(sock)
            self.transport.connect(username=self.user, password=self.password)
            self.sftp = paramiko.SFTPClient.from_transport(self.transport)
            self.client = self.sftp
            sftp_logger.debug("[SFTP] connected")
            return True
        except Exception as exc:
            self.client = None
            self.sftp = None
            self.transport = None
            sftp_logger.error(f"[SFTP] connect failed: {exc}", exc_info=True)
            return False

    def close(self):
        try:
            if not self.sftp and not self.transport:
                self.client = None
                return
            if self.sftp:
                self.sftp.close()
            if self.transport:
                self.transport.close()
            self.client = None
            self.sftp = None
            self.transport = None
            sftp_logger.debug("[SFTP] connection closed")
        except Exception as exc:
            self.client = None
            self.sftp = None
            self.transport = None
            sftp_logger.debug(f"[SFTP] close failed: {exc}", exc_info=True)

    def is_connected(self):
        try:
            self.sftp.listdir(".")
            return True
        except Exception:
            return False

    def make_dirs(self, remote_dir):
        dirs_to_create = []
        current_dir = remote_dir

        while current_dir not in ("", "/"):
            try:
                self.sftp.stat(current_dir)
                break
            except FileNotFoundError:
                dirs_to_create.append(current_dir)
                current_dir = posixpath.dirname(current_dir)
            except Exception as exc:
                sftp_logger.error(f"[SFTP] failed to inspect remote dir {current_dir}: {exc}")
                break

        for directory in reversed(dirs_to_create):
            try:
                self.sftp.mkdir(directory)
                sftp_logger.debug(f"[SFTP] created remote dir: {directory}")
            except Exception as exc:
                sftp_logger.error(f"[SFTP] failed to create remote dir {directory}: {exc}")
                raise

    def upload_file(self, local_path, remote_path, max_retries=3):
        for attempt in range(max_retries):
            try:
                remote_dir = posixpath.dirname(remote_path)
                if remote_dir and remote_dir != ".":
                    self.make_dirs(remote_dir)

                self.sftp.put(local_path, remote_path)
                sftp_logger.debug(f"[SFTP] uploaded: {local_path} -> {remote_path}")
                return True
            except Exception as exc:
                sftp_logger.warning(f"[SFTP] upload retry {attempt + 1}/{max_retries} failed: {exc}")
                if attempt < max_retries - 1:
                    time.sleep(2)
                    if not self.is_connected():
                        self.reconnect()
        return False


class FTPClient(BaseFileTransferClient):
    def __init__(self, host, port=21, user="anonymous", password="", timeout=5, passive_mode=True):
        super().__init__(host, port, user, password, timeout)
        self.passive_mode = passive_mode
        self.ftp = None

    def connect(self):
        try:
            self.ftp = FTP()
            self.ftp.connect(self.host, self.port, timeout=self.timeout)
            self.ftp.login(self.user, self.password)
            self.ftp.set_pasv(bool(self.passive_mode))
            self.client = self.ftp
            sftp_logger.debug(f"[FTP] connected passive_mode={bool(self.passive_mode)}")
            return True
        except Exception as exc:
            self.client = None
            self.ftp = None
            sftp_logger.error(f"[FTP] connect failed: {exc}", exc_info=True)
            return False

    def close(self):
        try:
            if not self.ftp:
                self.client = None
                return
            if self.ftp:
                self.ftp.quit()
            self.client = None
            self.ftp = None
            sftp_logger.debug("[FTP] connection closed")
        except Exception as exc:
            self.client = None
            self.ftp = None
            sftp_logger.debug(f"[FTP] close failed: {exc}", exc_info=True)

    def is_connected(self):
        try:
            self.ftp.voidcmd("NOOP")
            return True
        except Exception:
            return False

    def make_dirs(self, remote_dir):
        dirs_to_create = []
        current_dir = remote_dir

        while current_dir not in ("", "/"):
            try:
                self.ftp.cwd(current_dir)
                break
            except Exception:
                dirs_to_create.append(current_dir)
                current_dir = posixpath.dirname(current_dir)

        self.ftp.cwd("/")
        current_working_dir = self.ftp.pwd()
        for directory in reversed(dirs_to_create):
            try:
                self.ftp.mkd(directory)
            except Exception:
                pass
        self.ftp.cwd(current_working_dir)

    def upload_file(self, local_path, remote_path, max_retries=3):
        sftp_logger.debug(f"[FTP] upload: {local_path} -> {remote_path}")
        if not os.path.exists(local_path):
            sftp_logger.warning(f"[FTP] local file does not exist: {local_path}")
            return False

        for retry in range(3):
            try:
                with open(local_path, "rb") as file_obj:
                    file_obj.read(1)
                break
            except Exception as exc:
                sftp_logger.warning(f"[FTP] local file not ready {retry + 1}/3: {exc}")
                time.sleep(0.3)
        else:
            sftp_logger.error(f"[FTP] local file remained unreadable: {local_path}")
            return False

        tmp_dir = os.path.join(tempfile.gettempdir(), "ftp_upload_cache")
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_file = os.path.join(tmp_dir, os.path.basename(local_path))
        try:
            shutil.copy2(local_path, tmp_file)
        except Exception as exc:
            sftp_logger.error(f"[FTP] failed to cache upload file: {exc}")
            return False

        for attempt in range(max_retries):
            try:
                with open(tmp_file, "rb") as local_file:
                    self.ftp.storbinary(f"STOR {remote_path}", local_file)
                sftp_logger.debug(f"[FTP] uploaded: {local_path} -> {remote_path}")
                os.remove(tmp_file)
                return True
            except Exception as exc:
                sftp_logger.warning(f"[FTP] upload retry {attempt + 1}/{max_retries} failed: {exc}")
                if attempt < max_retries - 1:
                    time.sleep(2)
                    if not self.is_connected():
                        self.reconnect()
                else:
                    sftp_logger.error(f"[FTP] upload failed permanently: {local_path}")

        if os.path.exists(tmp_file):
            os.remove(tmp_file)
        return False


class FileTransferClient:
    PROTOCOL_SFTP = "sftp"
    PROTOCOL_FTP = "ftp"

    def __init__(self, protocol, host, port=None, user=None, password=None, timeout=5, **kwargs):
        self.protocol = protocol.lower()
        if self.protocol == self.PROTOCOL_SFTP:
            self.client = SFTPClient(host, port, user, password, timeout)
        elif self.protocol == self.PROTOCOL_FTP:
            self.client = FTPClient(host, port, user, password, timeout, **kwargs)
        else:
            raise ValueError(f"Unsupported transfer protocol: {protocol}")

    def connect(self):
        return self.client.connect()

    def close(self):
        self.client.close()

    def is_connected(self):
        return self.client.is_connected()

    def reconnect(self):
        return self.client.reconnect()

    def upload_file(self, local_path, remote_path, max_retries=3):
        if not self.is_connected() and not self.reconnect():
            return False
        return self.client.upload_file(local_path, remote_path, max_retries)

    def upload_files(self, directory_path, remote_dir):
        if not os.path.isdir(directory_path):
            sftp_logger.error(f"[{self.protocol.upper()}] local directory does not exist: {directory_path}")
            return False

        if not self.is_connected() and not self.reconnect():
            return False

        success_count = 0
        failed_count = 0
        failed_files = []

        try:
            sftp_logger.debug(f"[{self.protocol.upper()}] upload directory: {directory_path} -> {remote_dir}")
            self.client.make_dirs(remote_dir)

            for root, _, files in os.walk(directory_path):
                for file_name in files:
                    local_path = os.path.join(root, file_name)
                    relative_path = os.path.relpath(local_path, directory_path)
                    remote_path = posixpath.join(remote_dir, relative_path.replace("\\", "/"))

                    if not os.path.exists(local_path):
                        sftp_logger.warning(f"[{self.protocol.upper()}] local file disappeared: {local_path}")
                        failed_count += 1
                        failed_files.append(local_path)
                        continue

                    if self.upload_file(local_path, remote_path):
                        success_count += 1
                    else:
                        failed_count += 1
                        failed_files.append(local_path)

            sftp_logger.debug(
                f"[{self.protocol.upper()}] upload finished: success={success_count}, failed={failed_count}"
            )
            if failed_files:
                sftp_logger.error(
                    f"[{self.protocol.upper()}] failed files (first 10): {failed_files[:10]}"
                )
            return success_count > 0 and failed_count == 0
        except Exception as exc:
            sftp_logger.error(f"[{self.protocol.upper()}] upload failed: {exc}", exc_info=True)
            return False
