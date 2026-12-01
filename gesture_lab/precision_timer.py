"""Process-local Windows high-resolution waitable timer; no global timer change.

Primary API specifications:
https://learn.microsoft.com/windows/win32/api/synchapi/nf-synchapi-createwaitabletimerexw
https://learn.microsoft.com/windows/win32/api/synchapi/nf-synchapi-setwaitabletimer
This improves scheduling granularity; it does not make Windows real-time.
"""
import ctypes
from ctypes import wintypes
import math
import sys
import time


class PrecisionSleeper:
    def __init__(self):
        self.handle=None;self.kernel=None
        self.kind='os_sleep'
        if sys.platform=='win32':
            kernel=ctypes.WinDLL('kernel32',use_last_error=True)
            kernel.CreateWaitableTimerExW.argtypes=[ctypes.c_void_p,wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD]
            kernel.CreateWaitableTimerExW.restype=wintypes.HANDLE
            kernel.SetWaitableTimer.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_longlong),wintypes.LONG,
                ctypes.c_void_p,ctypes.c_void_p,wintypes.BOOL]
            kernel.SetWaitableTimer.restype=wintypes.BOOL
            kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
            kernel.WaitForSingleObject.restype=wintypes.DWORD
            kernel.CloseHandle.argtypes=[wintypes.HANDLE];kernel.CloseHandle.restype=wintypes.BOOL
            # AUTO_RESET | HIGH_RESOLUTION, SYNCHRONIZE | TIMER_MODIFY_STATE.
            handle=kernel.CreateWaitableTimerExW(None,None,0x2,0x100002)
            if not handle:raise ctypes.WinError(ctypes.get_last_error())
            self.kernel,self.handle,self.kind=kernel,handle,'windows_high_resolution_waitable_timer'

    def sleep(self,seconds):
        if type(seconds) not in (int,float) or not math.isfinite(seconds) or not 0<seconds<=.1:
            raise ValueError('Controller wait must be finite and in (0,.1] seconds')
        if self.kernel is None:
            time.sleep(seconds);return
        if self.handle is None:raise RuntimeError('Timer is closed')
        due=ctypes.c_longlong(-max(1,math.ceil(seconds*10_000_000)))
        if not self.kernel.SetWaitableTimer(self.handle,ctypes.byref(due),0,None,None,False):
            raise ctypes.WinError(ctypes.get_last_error())
        if self.kernel.WaitForSingleObject(self.handle,200)!=0:
            raise RuntimeError('High-resolution controller timer failed or timed out')

    def close(self):
        if self.handle is not None:self.kernel.CloseHandle(self.handle);self.handle=None

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
