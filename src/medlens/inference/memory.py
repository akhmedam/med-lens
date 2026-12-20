"""Peak resident memory for a single process, always in bytes."""

import sys


def peak_rss_bytes():
    """Exclude child processes and separate accelerator allocation counters."""
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset

    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024
