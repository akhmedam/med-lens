"""Use real directory redirects without requiring Windows symlink privileges."""

import os


def directory_link(link, target):
    if os.name == 'nt':
        import _winapi
        missing = not target.exists()
        if missing:
            target.mkdir()
        try:
            _winapi.CreateJunction(str(target), str(link))
        finally:
            if missing:
                target.rmdir()
    else:
        link.symlink_to(target, target_is_directory=True)
