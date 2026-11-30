import os
from pathlib import Path


def load_env(path=".env"):
    path = Path(path)
    if not path.exists():
        return
    for number, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or not key.strip().isidentifier():
            raise ValueError(f"Invalid env entry at {path}:{number}")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def setting(name, default):
    return type(default)(os.environ.get(name, default))
