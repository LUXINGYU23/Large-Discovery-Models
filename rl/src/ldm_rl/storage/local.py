import os
import shutil
import tempfile
from pathlib import Path

from .base import key_path


class LocalStorage:
    def __init__(self, data_root: Path):
        self.root = Path(data_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key):
        return self.root.joinpath(*key_path(key).parts)

    def exists(self, key):
        return self._path(key).is_file()

    def read_bytes(self, key):
        return self._path(key).read_bytes()

    def write_bytes(self, key, data):
        dest = self._path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=dest.parent, prefix=".write-")
        try:
            with os.fdopen(fd, "wb") as file:
                file.write(data)
            os.replace(name, dest)
        finally:
            Path(name).unlink(missing_ok=True)

    def list(self, prefix):
        key_path(prefix)
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*")
                      if p.is_file() and p.relative_to(self.root).as_posix().startswith(prefix))

    def put_tree(self, prefix, local_dir, plain=()):
        dest, source = self._path(prefix), Path(local_dir).resolve()
        if dest.resolve() == source:
            return
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(source, dest)

    def get_tree(self, prefix, local_dir):
        source, dest = self._path(prefix), Path(local_dir).resolve()
        if source.resolve() == dest:
            return
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(source, dest)

    def delete_tree(self, prefix):
        path = self._path(prefix)
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
