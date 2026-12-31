"""Measure macOS memory pressure including anonymous Metal pages."""

import ctypes as c
import os
import sys
from functools import lru_cache


@lru_cache(maxsize=1)
def _host():
    lib = c.CDLL(None)
    return lib, lib.mach_host_self(), os.sysconf("SC_PAGE_SIZE")


def vm_stats(*, include_files=True):
    """Bytes of free + file-backed pages, compressor footprint, cumulative swapout bytes."""
    if sys.platform != "darwin":
        return None
    try:
        lib, host, size = _host()
        # mach/vm_statistics.h, vm_statistics64 version 1. Later versions append fields.
        words = (c.c_uint32 * 128)()
        count = c.c_uint32(len(words))
        if lib.host_statistics64(host, 4, c.byref(words), c.byref(count)) or count.value < 36:
            return None
        # The free count already includes speculative read-ahead pages.
        free = max(0, words[0] - words[23]) + (words[34] if include_files else 0)
        return free * size, words[32] * size, (words[30] + (words[31] << 32)) * size
    except (OSError, ValueError, AttributeError):
        return None


def disk_read_bytes():
    """Process-wide physical reads including mapped files, in bytes."""
    try:
        lib = c.CDLL("/usr/lib/libproc.dylib")
        info = (c.c_uint64 * 20)()  # sys/resource.h, rusage_info_v2
        if not lib.proc_pid_rusage(os.getpid(), 2, c.byref(info)):
            return int(info[18])
    except (OSError, AttributeError):
        pass
    return None
