import os
import shutil
from pathlib import Path

from ldm_rl._util import atomic_write

from .base import key_path


def _copy_tree(src: Path, dst: Path) -> None:
    if src.resolve() == dst.resolve():
        return
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

class LocalStorage:
    def __init__(self, data_root: Path):
        self.root = Path(data_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
    _path = lambda self, key: self.root.joinpath(*key_path(key).parts)
    exists = lambda self, key: self._path(key).is_file()
    read_bytes = lambda self, key: self._path(key).read_bytes()
    write_bytes = lambda self, key, data: atomic_write(self._path(key), data)
    put_tree = lambda self, prefix, local_dir, plain=(): _copy_tree(Path(local_dir), self._path(prefix))
    get_tree = lambda self, prefix, local_dir: _copy_tree(self._path(prefix), Path(local_dir))
    def list(self, prefix):
        key_path(prefix)
        start = self.root / prefix.rsplit("/", 1)[0] if "/" in prefix else self.root
        if not start.exists():
            return []
        root_len = len(str(self.root)) + 1
        out = [rel for dp, _, fns in os.walk(start) for rd in ("" if len(dp) < root_len else dp[root_len:].replace(os.sep, "/") + "/",)
               for fn in fns for rel in (rd + fn,) if not prefix or rel.startswith(prefix)]
        out.sort()
        return out
    def delete_tree(self, prefix):
        if (path := self._path(prefix)).is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
