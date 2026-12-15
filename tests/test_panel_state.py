import ctypes
import uuid
from ctypes import wintypes

from bot import winio


def test_control_panel_mutex_detection(monkeypatch):
    name = "Local\\MapleAuto.Test." + uuid.uuid4().hex
    monkeypatch.setattr(winio, "PANEL_MUTEX_NAME", name)
    assert winio.control_panel_open() is False

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [
        ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR
    ]
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.CreateMutexW(None, False, name)
    assert handle
    try:
        assert winio.control_panel_open() is True
    finally:
        kernel32.CloseHandle(handle)
    assert winio.control_panel_open() is False
