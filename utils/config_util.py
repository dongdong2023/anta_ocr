# coding=utf-8

"""
Utility class for reading YAML configuration files.
"""

import threading
from pathlib import Path

from ruamel.yaml import YAML


_CONFIG_CACHE = None
_CACHE_LOCK = threading.RLock()


class YamlUtil:
    def __init__(self, default_path=None):
        if default_path is None:
            default_path = Path(__file__).resolve().parent.parent / "config.yaml"
        self.default_path = Path(default_path)
        self.yaml = YAML(typ="rt")

    def read_yaml(self, file_path=None):
        file_path = Path(file_path) if file_path else self.default_path
        if not file_path.exists():
            raise FileNotFoundError(f"The file {file_path} does not exist.")

        with open(file_path, "r", encoding="utf-8") as f:
            return self.yaml.load(f)


yaml_util = YamlUtil()


def load_config(file_path=None, force_reload=False):
    global _CONFIG_CACHE
    with _CACHE_LOCK:
        if force_reload or _CONFIG_CACHE is None:
            _CONFIG_CACHE = yaml_util.read_yaml(file_path)
        return _CONFIG_CACHE


def get_config():
    return load_config()
