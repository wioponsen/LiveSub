"""全局快捷键管理。

Windows 上使用 Win32 ``RegisterHotKey`` / ``UnregisterHotKey``，并安装 Qt
原生事件过滤器接收 ``WM_HOTKEY``，因此即使 LocalLiveSub 窗口在后台、失焦或最小化到
托盘，快捷键也能触发（真正的系统级全局热键）。

非 Windows 平台（开发/测试环境）退化为 Qt 应用级 ``QShortcut``（仅当 LocalLiveSub
窗口或其后代有焦点时生效），保证接口与行为一致、单元测试可运行。

动作标识（action）与设置键（``config.DEFAULT_SETTINGS``）的对应关系：

    toggle_run       开始/停止            hotkey_toggle_run
    toggle_record    开始录音/结束录音    hotkey_toggle_record
    toggle_overlay   显示字幕条          hotkey_toggle_overlay
    toggle_translate 实时翻译            hotkey_toggle_translate

默认全部为空字符串（未设置），只有用户主动在「快捷键设置」里设置后才会生效。
"""
from __future__ import annotations

import logging
import sys

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, Qt
from PySide6.QtGui import QKeySequence, QShortcut

if sys.platform == "win32":  # noqa: SIM108 - 仅 Windows 用于 Win32 API
    import ctypes
    from ctypes import wintypes

log = logging.getLogger(__name__)

# ---- 动作定义 -------------------------------------------------------------
ACTIONS: list[tuple[str, str, str]] = [
    # (action_id, 设置键, 界面显示名)
    ("toggle_run", "hotkey_toggle_run", "开始 / 停止"),
    ("toggle_record", "hotkey_toggle_record", "开始录音 / 结束录音"),
    ("toggle_overlay", "hotkey_toggle_overlay", "显示字幕条"),
    ("toggle_translate", "hotkey_toggle_translate", "实时翻译"),
]
ACTION_IDS: list[str] = [a[0] for a in ACTIONS]

# 推荐快捷键方案（「快捷键设置」里的「推荐快捷键」按钮一键填充）
RECOMMENDED_HOTKEYS: dict[str, str] = {
    "toggle_run": "Ctrl+Alt+S",
    "toggle_record": "Ctrl+Alt+R",
    "toggle_translate": "Ctrl+Alt+T",
    "toggle_overlay": "Ctrl+Alt+O",
}


def parse_hotkey(text: str | None) -> QKeySequence | None:
    """把设置里的快捷键字符串解析为单组合键的 QKeySequence；空/非法返回 None。"""
    s = (text or "").strip()
    if not s:
        return None
    ks = QKeySequence.fromString(s, QKeySequence.PortableText)
    if ks.count() == 0:
        return None
    first = ks[0]
    key_val = int(first.key().value) if hasattr(first.key(), "value") else int(first.key())
    if key_val == 0 or key_val == int(Qt.Key_unknown.value):
        return None
    return QKeySequence(first)


def normalize_hotkey(text: str | None) -> str:
    """规范化快捷键字符串（用于比较去重、写入设置）；空/非法返回 ""。"""
    ks = parse_hotkey(text)
    return ks.toString(QKeySequence.PortableText) if ks is not None else ""


def is_hotkey_valid(text: str | None) -> bool:
    """是否是可注册的快捷键：至少包含一个修饰键或功能键（F1–F24）/媒体键。

    纯字母、数字、空格等单键 ``RegisterHotKey`` 也能注册，但会吞掉全局输入、
    容易误触，对用户不友好，因此要求带修饰键或功能键。
    """
    ks = parse_hotkey(text)
    if ks is None:
        return False
    first = ks[0]
    mods = int(first.keyboardModifiers().value)
    mod_mask = int(
        (Qt.ControlModifier | Qt.ShiftModifier | Qt.AltModifier | Qt.MetaModifier).value
    )
    if mods & mod_mask:
        return True
    key = int(first.key().value) if hasattr(first.key(), "value") else int(first.key())
    if 0x01000030 <= key <= 0x01000053:      # F1–F35
        return True
    if 0x01000072 <= key <= 0x0100009F:      # 音量/媒体/播放控制键
        return True
    return False


# ---- Windows Win32 定义 ----------------------------------------------------
WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
ERROR_HOTKEY_ALREADY_REGISTERED = 1409

# Qt::Key -> Windows 虚拟键码（VK）对照（仅覆盖可被 RegisterHotKey 注册的键）
_QT_TO_VK: dict[int, int] = {
    int(Qt.Key_A.value) + i: 0x41 + i for i in range(26)  # A–Z
}
_QT_TO_VK.update({int(Qt.Key_0.value) + i: 0x30 + i for i in range(10)})  # 0–9
_QT_TO_VK.update({int(Qt.Key_F1.value) + i: 0x70 + i for i in range(24)})  # F1–F24
_QT_TO_VK.update({
    int(Qt.Key_Space.value): 0x20,
    int(Qt.Key_Tab.value): 0x09,
    int(Qt.Key_Return.value): 0x0D,
    int(Qt.Key_Enter.value): 0x0D,
    int(Qt.Key_Escape.value): 0x1B,
    int(Qt.Key_Insert.value): 0x2D,
    int(Qt.Key_Delete.value): 0x2E,
    int(Qt.Key_Home.value): 0x24,
    int(Qt.Key_End.value): 0x23,
    int(Qt.Key_PageUp.value): 0x21,
    int(Qt.Key_PageDown.value): 0x22,
    int(Qt.Key_Left.value): 0x25,
    int(Qt.Key_Up.value): 0x26,
    int(Qt.Key_Right.value): 0x27,
    int(Qt.Key_Down.value): 0x28,
    int(Qt.Key_Print.value): 0x2C,
    int(Qt.Key_ScrollLock.value): 0x91,
    int(Qt.Key_Pause.value): 0x13,
    int(Qt.Key_Comma.value): 0xBC,
    int(Qt.Key_Period.value): 0xBE,
    int(Qt.Key_Slash.value): 0xBF,
    int(Qt.Key_Semicolon.value): 0xBA,
    int(Qt.Key_Apostrophe.value): 0xDE,
    int(Qt.Key_BracketLeft.value): 0xDB,
    int(Qt.Key_BracketRight.value): 0xDD,
    int(Qt.Key_Backslash.value): 0xDC,
    int(Qt.Key_Minus.value): 0xBD,
    int(Qt.Key_Equal.value): 0xBB,
    int(Qt.Key_QuoteLeft.value): 0xC0,
    int(Qt.Key_NumLock.value): 0x90,
    int(Qt.Key_MediaPlay.value): 0xB3,
    int(Qt.Key_MediaStop.value): 0xB2,
    int(Qt.Key_MediaNext.value): 0xB0,
    int(Qt.Key_MediaPrevious.value): 0xB1,
    int(Qt.Key_VolumeUp.value): 0xAF,
    int(Qt.Key_VolumeDown.value): 0xAE,
    int(Qt.Key_VolumeMute.value): 0xAD,
})


def key_sequence_to_vk(ks: QKeySequence) -> tuple[int, int] | None:
    """QKeySequence（单组合键）→ (fsModifiers, vk)；不支持返回 None。"""
    if ks is None or ks.count() == 0:
        return None
    first = ks[0]
    key_obj = first.key()
    key = int(key_obj.value) if hasattr(key_obj, "value") else int(key_obj)
    vk = _QT_TO_VK.get(key)
    if vk is None and 0x20 < key < 0x7F:
        # 兼容部分 Qt 版本中字母/数字为普通 ASCII 的枚举值
        ch = chr(key).upper()
        if "A" <= ch <= "Z" or "0" <= ch <= "9":
            vk = ord(ch)
    if vk is None:
        return None
    mods = int(first.keyboardModifiers().value)
    fs = 0
    if mods & int(Qt.AltModifier.value):
        fs |= MOD_ALT
    if mods & int(Qt.ControlModifier.value):
        fs |= MOD_CONTROL
    if mods & int(Qt.ShiftModifier.value):
        fs |= MOD_SHIFT
    if mods & int(Qt.MetaModifier.value):
        fs |= MOD_WIN
    return fs, vk


# ---- Win32 原生事件过滤器 ---------------------------------------------------
if sys.platform == "win32":
    class _MSG(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("message", wintypes.UINT),
            ("wParam", wintypes.WPARAM),
            ("lParam", wintypes.LPARAM),
            ("time", wintypes.DWORD),
            ("pt_x", wintypes.LONG),
            ("pt_y", wintypes.LONG),
        ]


class _HotkeyNativeFilter(QAbstractNativeEventFilter):
    """接收 Windows ``WM_HOTKEY`` 的 Qt 原生事件过滤器。"""

    def __init__(self, manager: "HotkeyManager") -> None:
        super().__init__()
        self._manager = manager

    def nativeEventFilter(self, eventType, message):  # noqa: N802
        try:
            et = bytes(eventType) if not isinstance(eventType, bytes) else eventType
            if et in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
                msg = ctypes.cast(int(message), ctypes.POINTER(_MSG)).contents
                if msg.message == WM_HOTKEY:
                    self._manager._dispatch_id(int(msg.wParam))
                    return True, 0
        except Exception:
            pass
        return False, 0


class HotkeyManager(QObject):
    """全局快捷键注册/分发管理器。

    - ``apply(mapping)``：mapping 为 {action_id: "Ctrl+Alt+S"}；先注销全部旧热键，
      再逐个注册新热键；返回 {action_id: 失败原因}（成功的不在字典里）。
    - ``clear()``：注销全部。
    - 回调通过 ``add_callback(action_id, fn)`` 注册，触发时调用 ``fn()``。
    - ``native=True`` 强制走 Win32 路径（测试用）；``native=False`` 强制走
      Qt QShortcut 回退路径。
    """

    def __init__(self, parent: QObject | None = None, *, native: bool | None = None) -> None:
        super().__init__(parent)
        self._callbacks: dict[str, list] = {}
        self._registered: dict[int, str] = {}             # 热键 id -> action_id
        self._by_action: dict[str, tuple[str, int]] = {}  # action_id -> (normalized, id)
        self._next_id = 1
        self._shortcuts: list[QShortcut] = []
        self._filter = None
        self._app = None
        self._user32 = None
        self._is_windows = (sys.platform == "win32") if native is None else bool(native)
        if self._is_windows:
            try:
                from PySide6.QtWidgets import QApplication

                # 用 WinDLL 实例，便于用 use_last_error 保存错误码
                self._user32 = ctypes.WinDLL("user32", use_last_error=True)  # type: ignore[attr-defined]
                self._user32.RegisterHotKey.argtypes = [
                    wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT
                ]
                self._user32.RegisterHotKey.restype = wintypes.BOOL
                self._user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
                self._user32.UnregisterHotKey.restype = wintypes.BOOL
                self._app = QApplication.instance()
                if self._app is not None:
                    self._filter = _HotkeyNativeFilter(self)
                    self._app.installNativeEventFilter(self._filter)
            except Exception as exc:  # pragma: no cover - 仅 Windows 运行
                log.warning("初始化全局热键失败，退化为应用内快捷键：%s", exc)
                self._is_windows = False
                self._user32 = None
                # 回退前先清掉可能已安装的过滤器
                self._filter = None

    # ---- 回调 ---------------------------------------------------------------
    def add_callback(self, action_id: str, fn) -> None:
        self._callbacks.setdefault(action_id, []).append(fn)

    def _dispatch_id(self, hotkey_id: int) -> None:
        action_id = self._registered.get(hotkey_id)
        if action_id is not None:
            self.trigger(action_id)

    def trigger(self, action_id: str) -> None:
        for fn in list(self._callbacks.get(action_id, [])):
            try:
                fn()
            except Exception as exc:  # pragma: no cover - 防御
                log.exception("快捷键回调 %s 出错：%s", action_id, exc)

    # ---- 注册/注销 -----------------------------------------------------------
    def apply(self, mapping: dict[str, str]) -> dict[str, str]:
        """按 mapping 重新注册全部热键；返回 {action_id: 失败原因}。"""
        self.clear()
        errors: dict[str, str] = {}
        used: dict[str, str] = {}
        names = {aid: name for aid, _, name in ACTIONS}
        for action_id in ACTION_IDS:
            text = normalize_hotkey(mapping.get(action_id, ""))
            if not text:
                continue
            if text in used:
                errors[action_id] = f"与「{names.get(used[text], used[text])}」重复"
                continue
            if not is_hotkey_valid(text):
                errors[action_id] = "需要包含修饰键（Ctrl/Alt/Shift/Win）或功能键（F1–F24）"
                continue
            used[text] = action_id
            err = self._register_one(action_id, text)
            if err:
                errors[action_id] = err
        return errors

    def _register_one(self, action_id: str, text: str) -> str | None:
        if self._is_windows:
            ks = parse_hotkey(text)
            parsed = key_sequence_to_vk(ks) if ks is not None else None
            if parsed is None:
                return "不支持该按键组合"
            fs, vk = parsed
            hk_id = self._next_id
            self._next_id += 1
            ok = self._user32.RegisterHotKey(None, hk_id, fs | MOD_NOREPEAT, vk)
            if not ok:
                # 用 use_last_error=True 的 WinDLL，错误码通过 ctypes.get_last_error() 读取
                try:
                    err = int(ctypes.get_last_error())  # type: ignore[attr-defined]
                except Exception:
                    err = 0
                if err == ERROR_HOTKEY_ALREADY_REGISTERED:
                    return "该快捷键已被其他程序占用"
                return f"注册失败（错误码 {err}）"
            self._registered[hk_id] = action_id
            self._by_action[action_id] = (text, hk_id)
            return None
        # ---- 非 Windows：Qt 应用级 QShortcut ----
        try:
            from PySide6.QtWidgets import QApplication

            app = QApplication.instance()
            if app is None:
                return "无法注册（Qt 应用未初始化）"
            sc = QShortcut(QKeySequence(text), app)
            sc.setContext(Qt.ApplicationShortcut)
            sc.activated.connect(lambda aid=action_id: self.trigger(aid))
            self._shortcuts.append(sc)
            self._by_action[action_id] = (text, -1)
            return None
        except Exception as exc:
            return f"注册失败：{exc}"

    def clear(self) -> None:
        if self._is_windows and self._user32 is not None:
            for hk_id in list(self._registered.keys()):
                try:
                    self._user32.UnregisterHotKey(None, hk_id)
                except Exception:
                    pass
        for sc in self._shortcuts:
            try:
                sc.setEnabled(False)
                sc.deleteLater()
            except Exception:
                pass
        self._shortcuts.clear()
        self._registered.clear()
        self._by_action.clear()

    def shutdown(self) -> None:
        self.clear()
        if self._filter is not None and self._app is not None:
            try:
                self._app.removeNativeEventFilter(self._filter)
            except Exception:
                pass
            self._filter = None

    # ---- 查询 ---------------------------------------------------------------
    def active(self) -> dict[str, str]:
        """当前已生效的 {action_id: 规范化快捷键}。"""
        return {aid: seq for aid, (seq, _) in self._by_action.items()}

    def is_native(self) -> bool:
        return self._is_windows
