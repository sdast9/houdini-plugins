"""Optional foreground activity for one interactive macOS frame cook."""

import functools


@functools.lru_cache(maxsize=1)
def _mac_activity_api():
    """Bind only when requested. Houdini on macOS does not bundle PyObjC."""
    import ctypes as ct

    # Each objc_msgSend call must use the exact argument and return types,
    # including on arm64. Keep only the bindings, never an activity token.
    lib = ct.CDLL("/usr/lib/libobjc.A.dylib")
    ptr = ct.c_void_p

    def bind(symbol, result, *args):
        return ct.CFUNCTYPE(result, *args)((symbol, lib))

    get_class = bind("objc_getClass", ptr, ct.c_char_p)
    selector = bind("sel_registerName", ptr, ct.c_char_p)
    get = bind("objc_msgSend", ptr, ptr, ptr)
    string = bind("objc_msgSend", ptr, ptr, ptr, ct.c_char_p)
    has = bind("objc_msgSend", ct.c_bool, ptr, ptr, ptr)
    low_power = bind("objc_msgSend", ct.c_bool, ptr, ptr)
    thermal = bind("objc_msgSend", ct.c_long, ptr, ptr)
    begin = bind("objc_msgSend", ptr, ptr, ptr, ct.c_uint64, ptr)
    end = bind("objc_msgSend", None, ptr, ptr, ptr)
    retain = bind("objc_retain", ptr, ptr)
    release = bind("objc_release", None, ptr)
    info = get(get_class(b"NSProcessInfo"), selector(b"processInfo"))
    ns_string = get_class(b"NSString")
    start_sel = selector(b"beginActivityWithOptions:reason:")
    end_sel = selector(b"endActivity:")
    low_sel = selector(b"isLowPowerModeEnabled")
    thermal_sel = selector(b"thermalState")
    if not info or not ns_string or not all(
            has(info, selector(b"respondsToSelector:"), sel)
            for sel in (start_sel, end_sel, low_sel, thermal_sel)):
        return None

    def start():
        if low_power(info, low_sel) or thermal(info, thermal_sel) >= 2:
            return None
        # NSActivityUserInitiatedAllowingIdleSystemSleep in NSProcessInfo.h.
        # Neither system nor display sleep is inhibited.
        options = 0x00FFFFFF & ~(1 << 20)
        reason = string(ns_string, selector(b"stringWithUTF8String:"), b"Read PVD playback frame")
        token = retain(begin(info, start_sel, options, reason)) if reason else None
        if not token:
            return None

        def finish():
            try:
                end(info, end_sel, token)
            finally:
                release(token)
        return finish

    return start


def _begin_playback_frame(asset):
    """Do not request activity for scrubbing, headless reads, live runs or workers."""
    if (sys.platform != "darwin" or threading.current_thread() is not threading.main_thread()
            or not hou.isUIAvailable() or not asset.evalParm("sustain_playback")
            or asset.evalParm("follow_running") or not asset.isDisplayFlagSet()
            or not hou.playbar.isPlaying()):
        return None
    try:
        start = _mac_activity_api()
        return start() if start else None
    except (OSError, AttributeError, TypeError, ValueError):
        # Playback must work even when the host cannot load the optional API.
        return None
