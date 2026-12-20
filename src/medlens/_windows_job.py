"""Windows ownership boundary for one request, including native descendants.

The supervisor holds the only long-lived handle. The isolated interpreter joins
the job before loading site packages or worker code. This also covers virtual
environments whose python.exe is a launcher, not the actual interpreter.
"""

import ctypes as ct
from ctypes import wintypes as wt
import secrets
import subprocess
import sys
import time


_KILL_ON_JOB_CLOSE = 0x2000
_ASSIGN_PROCESS = 0x0001
_BASIC_ACCOUNTING = 1
_EXTENDED_LIMITS = 9


class _BasicLimits(ct.Structure):
    _fields_ = [
        ("process_time", ct.c_int64), ("job_time", ct.c_int64), ("flags", wt.DWORD),
        ("min_working_set", ct.c_size_t), ("max_working_set", ct.c_size_t),
        ("process_limit", wt.DWORD), ("affinity", ct.c_size_t),
        ("priority", wt.DWORD), ("scheduling", wt.DWORD),
    ]


class _ExtendedLimits(ct.Structure):
    _fields_ = [("basic", _BasicLimits), ("io_counters", ct.c_uint64 * 6),
                ("memory_limits_and_peaks", ct.c_size_t * 4)]


class _Accounting(ct.Structure):
    _fields_ = [("times", ct.c_int64 * 4), ("page_faults", wt.DWORD),
                ("total", wt.DWORD), ("active", wt.DWORD), ("terminated", wt.DWORD)]


_kernel = ct.WinDLL("kernel32", use_last_error=True)


def _function(name, result, *arguments):
    function = getattr(_kernel, name)
    function.restype = result
    function.argtypes = arguments
    return function


_create = _function("CreateJobObjectW", wt.HANDLE, wt.LPVOID, wt.LPCWSTR)
_open = _function("OpenJobObjectW", wt.HANDLE, wt.DWORD, wt.BOOL, wt.LPCWSTR)
_set = _function("SetInformationJobObject", wt.BOOL, wt.HANDLE, ct.c_int, wt.LPVOID, wt.DWORD)
_query = _function("QueryInformationJobObject", wt.BOOL, wt.HANDLE, ct.c_int, wt.LPVOID,
                   wt.DWORD, wt.LPDWORD)
_current = _function("GetCurrentProcess", wt.HANDLE)
_assign = _function("AssignProcessToJobObject", wt.BOOL, wt.HANDLE, wt.HANDLE)
_terminate = _function("TerminateJobObject", wt.BOOL, wt.HANDLE, wt.UINT)
_close = _function("CloseHandle", wt.BOOL, wt.HANDLE)


def _checked(result):
    if not result:
        raise ct.WinError(ct.get_last_error())
    return result


class RequestJob:
    def __init__(self):
        self.name = "Local\\MedLens-" + secrets.token_hex(24)
        ct.set_last_error(0)
        self.handle = _checked(_create(None, self.name))
        try:
            if ct.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
                raise FileExistsError("Request job already exists")
            limits = _ExtendedLimits()
            limits.basic.flags = _KILL_ON_JOB_CLOSE
            _checked(_set(self.handle, _EXTENDED_LIMITS, ct.byref(limits), ct.sizeof(limits)))
        except BaseException:
            self.close()
            raise

    def close(self):
        _checked(_close(self.handle))

    def active_count(self):
        info = _Accounting()
        _checked(_query(self.handle, _BASIC_ACCOUNTING, ct.byref(info), ct.sizeof(info), None))
        return info.active

    def cleanup(self, process, deadline, *, forced):
        started = time.monotonic()
        reaped = absent = False
        try:
            # Check even after normal exit. A native child can survive its parent.
            while True:
                reaped = process.poll() is not None
                absent = self.active_count() == 0
                if reaped and absent:
                    break
                if not absent:
                    forced = True
                    _checked(_terminate(self.handle, 1))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.01, remaining))
        except OSError:
            # Closing the job still triggers termination, but cannot prove it.
            absent = False
        finally:
            self.close()
        if process.poll() is None:
            # A launcher stuck before job assignment cannot run the worker now.
            absent = False
            try:
                process.kill()
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except (OSError, subprocess.TimeoutExpired):
                pass
        reaped = process.poll() is not None
        return {"confirmed": reaped and absent, "worker_pid": process.pid,
                "ownership": "windows-job", "worker_reaped": reaped, "group_absent": absent,
                "forced": forced, "cleanup_seconds": time.monotonic() - started}


def _run():
    handle = _checked(_open(_ASSIGN_PROCESS, False, sys.argv[1]))
    try:
        _checked(_assign(handle, _current()))
    finally:
        _checked(_close(handle))
    # -I -S keeps .pth hooks and all application code behind the ownership gate.
    import runpy
    import site
    sys.argv = sys.argv[2:]
    site.main()
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    _run()
