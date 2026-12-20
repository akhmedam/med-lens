"""Local publication and path checks for private request and model artifacts."""

import os
from pathlib import Path
import stat
import tempfile


def is_link(path):
    """Include dangling symlinks and Windows junctions on Python 3.11."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return (stat.S_ISLNK(info.st_mode) or
            bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT))


def publish_new(temporary, destination):
    """Publish a closed, synced sibling file without ever replacing a winner.

    The caller owns cleanup of the temporary name on success or failure.
    """
    if Path(temporary).absolute().parent != Path(destination).absolute().parent:
        raise ValueError("Publication requires a temporary file in the destination directory")
    if os.name == "nt":
        # Windows rename refuses an existing target. POSIX rename replaces it.
        os.rename(temporary, destination)
    else:
        os.link(temporary, destination)


def publish_bytes(path, body):
    """Readers see either a complete file or a miss, including after a crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        publish_new(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
