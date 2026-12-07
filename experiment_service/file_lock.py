"""Nonblocking process locks on Linux and Windows (the lock lives until close)."""
import os


def lock_file(handle):
    fd = handle if isinstance(handle, int) else handle.fileno()
    if os.name == "nt":
        import msvcrt
        position = os.lseek(fd, 0, os.SEEK_CUR)
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise BlockingIOError("file is locked") from exc
        finally:
            os.lseek(fd, position, os.SEEK_SET)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def unlock_file(handle):
    fd = handle if isinstance(handle, int) else handle.fileno()
    if os.name == "nt":
        import msvcrt
        position = os.lseek(fd, 0, os.SEEK_CUR)
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        finally:
            os.lseek(fd, position, os.SEEK_SET)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)
