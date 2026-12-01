"""High-resolution, system-wide clock for local arm IPC and control only.

Windows Python 3.10/3.11 monotonic() uses 15.625 ms GetTickCount64 ticks
on this machine. perf_counter() uses QPC and is system-wide on supported
Python >=3.10. Never compare these values with the UI/audio monotonic clock.
https://docs.python.org/3.10/library/time.html#time.perf_counter
"""
import sys
import time

CLOCK_ID='system_perf_counter/v1'
if sys.version_info < (3,10):
    raise RuntimeError('Arm clock requires Python 3.10 or newer')
_info=time.get_clock_info('perf_counter')
if not _info.monotonic or _info.adjustable or _info.resolution>.001:
    raise RuntimeError('A monotonic high-resolution arm clock is required')

now=time.perf_counter


def details():
    return {'id':CLOCK_ID,'implementation':_info.implementation,'resolution_seconds':_info.resolution}
