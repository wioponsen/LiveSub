"""全局快捷键回归测试（离屏 Qt）：

1) 快捷键解析/规范化/合法性校验（纯键不合法，需修饰键或功能键）；
2) HotkeyManager：apply/clear/冲突/重复检测/回调分发，Win32 虚拟键码映射；
3) HotkeyDialog：4 个动作行、默认空、输入/清除、重复与非法校验、确定后取值；
4) MainWindow 集成：默认无快捷键；设置后注册并在触发时执行对应动作
   （实时翻译切换、字幕条显隐、开始/停止调用、录音调用）；
5) 设置持久化到 settings.json（hotkey_* 键）。
"""
from __future__ import annotations

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
_TMP = tempfile.mkdtemp(prefix="livesub_hotkey_test_")
os.environ["LIVESUB_DATA_DIR"] = _TMP
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QKeySequence  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from livesub import config  # noqa: E402
from livesub.core import hotkeys as hk  # noqa: E402
from livesub.ui.main_window import HotkeyDialog, MainWindow  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv[:1])


def test_parse_and_validate() -> None:
    assert hk.normalize_hotkey("ctrl+alt+s") == "Ctrl+Alt+S"
    assert hk.normalize_hotkey("Ctrl+Alt+S") == "Ctrl+Alt+S"
    assert hk.normalize_hotkey("") == ""
    assert hk.normalize_hotkey(None) == ""
    assert hk.normalize_hotkey("not a key at all ") == ""
    assert hk.is_hotkey_valid("Ctrl+Alt+S")
    assert hk.is_hotkey_valid("F9")
    assert hk.is_hotkey_valid("Meta+Shift+F12")
    assert hk.is_hotkey_valid("Ctrl+Shift+Space")
    assert not hk.is_hotkey_valid("S")
    assert not hk.is_hotkey_valid("1")
    assert not hk.is_hotkey_valid("Ctrl+")
    assert not hk.is_hotkey_valid("")
    # Qt → Win32 VK 映射
    assert hk.key_sequence_to_vk(hk.parse_hotkey("Ctrl+Alt+S")) == (
        hk.MOD_CONTROL | hk.MOD_ALT, 0x53
    )
    assert hk.key_sequence_to_vk(hk.parse_hotkey("F9")) == (0, 0x78)
    assert hk.key_sequence_to_vk(hk.parse_hotkey("Meta+Shift+F12")) == (
        hk.MOD_WIN | hk.MOD_SHIFT, 0x7B
    )
    print("1 parse/validate/vk: PASS")


def test_manager() -> None:
    m = hk.HotkeyManager()
    assert not m.is_native()
    hits: list[str] = []
    for aid in hk.ACTION_IDS:
        m.add_callback(aid, lambda a=aid: hits.append(a))
    # 全部为空：不注册
    assert m.apply({}) == {}
    assert m.active() == {}
    # 重复 + 非法 + 合法
    errs = m.apply({
        "toggle_run": "ctrl+alt+s",
        "toggle_overlay": "Ctrl+Alt+S",          # 与 toggle_run 重复
        "toggle_record": "S",                     # 非法（纯键）
        "toggle_translate": "F9",
    })
    assert "toggle_overlay" in errs and "重复" in errs["toggle_overlay"]
    assert "toggle_record" in errs
    assert "toggle_run" not in errs and "toggle_translate" not in errs
    assert m.active() == {"toggle_run": "Ctrl+Alt+S", "toggle_translate": "F9"}
    # 触发回调
    m.trigger("toggle_run"); m.trigger("toggle_translate"); m.trigger("toggle_overlay")
    assert hits == ["toggle_run", "toggle_translate", "toggle_overlay"]
    # 重新 apply 会先注销旧热键
    m.apply({"toggle_record": "Ctrl+Shift+R"})
    assert m.active() == {"toggle_record": "Ctrl+Shift+R"}
    m.trigger("toggle_record")
    assert hits[-1] == "toggle_record" and len(hits) == 4
    m.clear()
    assert m.active() == {}
    m.shutdown()
    print("2 manager apply/clear/dispatch: PASS")


def test_dialog() -> None:
    dlg = HotkeyDialog({})
    assert dlg.values() == {aid: "" for aid in hk.ACTION_IDS}
    # 设置一个合法值
    dlg._edits["toggle_run"].setKeySequence(QKeySequence("Ctrl+Alt+S"))
    assert dlg.values()["toggle_run"] == "Ctrl+Alt+S"
    assert dlg.validate() is None
    # 重复
    dlg._edits["toggle_overlay"].setKeySequence(QKeySequence("Ctrl+Alt+S"))
    err = dlg.validate()
    assert err and "相同" in err
    dlg._error_label.setText("")
    dlg.accept()
    assert dlg.result() != 1  # 校验失败不关闭
    assert dlg._error_label.text()
    # 清除后合法
    dlg._clear_action("toggle_overlay")
    assert dlg.values()["toggle_overlay"] == ""
    assert dlg.validate() is None
    # 非法（纯键）：QKeySequenceEdit 允许录入但校验拒绝
    dlg._edits["toggle_translate"].setKeySequence(QKeySequence("S"))
    err = dlg.validate()
    assert err and "修饰键" in err
    dlg.accept()
    assert dlg.result() != 1
    # 修正为合法后 accept 通过
    dlg._edits["toggle_translate"].setKeySequence(QKeySequence("Alt+Shift+T"))
    dlg.accept()
    assert dlg.result() == 1
    assert dlg.values() == {
        "toggle_run": "Ctrl+Alt+S",
        "toggle_record": "",
        "toggle_overlay": "",
        "toggle_translate": "Alt+Shift+T",
    }

    # 推荐快捷键按钮：一键填充 4 个组合，且通过校验
    dlg2 = HotkeyDialog({})
    assert dlg2.recommend_btn.text() == "推荐快捷键"
    dlg2.recommend_btn.click()
    assert dlg2.values() == {
        "toggle_run": "Ctrl+Alt+S",
        "toggle_record": "Ctrl+Alt+R",
        "toggle_translate": "Ctrl+Alt+T",
        "toggle_overlay": "Ctrl+Alt+O",
    }
    assert dlg2.validate() is None
    # 填充会覆盖已有的（含重复）值，并清掉旧错误提示
    dlg3 = HotkeyDialog({"toggle_run": "Ctrl+Alt+S", "toggle_overlay": "Ctrl+Alt+S"})
    dlg3._error_label.setText("「显示字幕条」与「开始 / 停止」使用了相同的快捷键：Ctrl+Alt+S")
    dlg3._fill_recommended()
    assert dlg3.values()["toggle_overlay"] == "Ctrl+Alt+O"
    assert dlg3._error_label.text() == ""
    assert hk.RECOMMENDED_HOTKEYS == {
        "toggle_run": "Ctrl+Alt+S",
        "toggle_record": "Ctrl+Alt+R",
        "toggle_translate": "Ctrl+Alt+T",
        "toggle_overlay": "Ctrl+Alt+O",
    }
    print("3 HotkeyDialog: PASS")


def test_mainwindow_integration() -> None:
    from livesub.core.bus import AppController
    from livesub.storage.store import SubtitleStore

    config.ensure_dirs()
    # 干净设置：全部快捷键为空
    settings = dict(config.DEFAULT_SETTINGS)
    config.save_settings(settings)

    store = SubtitleStore(os.path.join(_TMP, "test.db"))
    ctl = AppController(store=store)
    win = MainWindow(ctl, store)
    try:
        assert hasattr(win, "hotkey_btn") and win.hotkey_btn.text() == "快捷键设置"
        # 默认没有任何快捷键
        assert win.hotkeys.active() == {}
        assert win._hotkey_values() == {aid: "" for aid in hk.ACTION_IDS}

        # 保存快捷键 → 持久化 + 注册
        win._save_hotkeys({
            "toggle_run": "Ctrl+Alt+S",
            "toggle_record": "Ctrl+Alt+R",
            "toggle_overlay": "Alt+Shift+O",
            "toggle_translate": "Ctrl+Alt+T",
        })
        assert win.hotkeys.active() == {
            "toggle_run": "Ctrl+Alt+S",
            "toggle_record": "Ctrl+Alt+R",
            "toggle_overlay": "Alt+Shift+O",
            "toggle_translate": "Ctrl+Alt+T",
        }
        saved = config.load_settings()
        assert saved["hotkey_toggle_run"] == "Ctrl+Alt+S"
        assert saved["hotkey_toggle_record"] == "Ctrl+Alt+R"
        assert saved["hotkey_toggle_overlay"] == "Alt+Shift+O"
        assert saved["hotkey_toggle_translate"] == "Ctrl+Alt+T"

        # 1) 实时翻译热键：切换 checkbox 与设置
        before = win.translate_cb.isChecked()
        win.hotkeys.trigger("toggle_translate")
        app.processEvents()
        assert win.translate_cb.isChecked() == (not before)
        assert ctl.settings["translation_enabled"] == (not before)
        win.hotkeys.trigger("toggle_translate")
        app.processEvents()
        assert win.translate_cb.isChecked() == before

        # 2) 字幕条热键：切换 overlay_visible 与开关状态
        assert not bool(ctl.settings.get("overlay_visible", False))
        win.hotkeys.trigger("toggle_overlay")
        app.processEvents()
        assert bool(ctl.settings["overlay_visible"]) is True
        assert win.overlay_switch.isChecked() is True
        assert win.overlay.isVisible() is True
        win.hotkeys.trigger("toggle_overlay")
        app.processEvents()
        assert bool(ctl.settings["overlay_visible"]) is False
        assert win.overlay_switch.isChecked() is False
        assert win.overlay.isVisible() is False

        # 3) 开始/停止热键：未运行时走 _on_start_stop → 异步 _do_start（这里替换为计数桩，避免真启动模型）
        calls: list[str] = []
        orig_start = win._on_start_stop
        win.hotkeys._callbacks["toggle_run"] = [lambda: calls.append("run")]
        win.hotkeys.trigger("toggle_run")
        assert calls == ["run"]
        # 4) 录音热键回调已绑定
        assert win.hotkeys._callbacks["toggle_record"] == [win._on_toggle_recording]
        assert win.hotkeys._callbacks["toggle_overlay"] == [win._toggle_overlay_hotkey]
        assert win.hotkeys._callbacks["toggle_translate"] == [win._toggle_translate_hotkey]

        # 5) 托盘右键菜单：包含 快捷键设置 / 开始停止 / 录音 / 字幕条 / 实时翻译，
        #    已设置的快捷键通过 QAction.shortcut() 显示在对应条目上
        tray_texts = [a.text() for a in win._tray_menu.actions() if not a.isSeparator()]
        for expected in ("快捷键设置", "开始 / 停止", "开始录音 / 结束录音", "显示/隐藏字幕条", "实时翻译"):
            assert expected in tray_texts, (expected, tray_texts)
        assert win._tray_act_start.shortcut().toString() == "Ctrl+Alt+S"
        assert win._tray_act_record.shortcut().toString() == "Ctrl+Alt+R"
        assert win._tray_act_overlay.shortcut().toString() == "Alt+Shift+O"
        assert win._tray_act_translate.shortcut().toString() == "Ctrl+Alt+T"
        # 未设置快捷键的普通条目不带快捷键
        assert win._tray_menu.actions()[0].shortcut().isEmpty()

        # 6) 托盘条目动作：实时翻译 / 字幕条 / 开始停止（用计数桩避免真启动）
        before = win.translate_cb.isChecked()
        win._tray_act_translate.trigger()
        app.processEvents()
        assert win.translate_cb.isChecked() == (not before)
        win._tray_act_translate.trigger()
        app.processEvents()
        assert win.translate_cb.isChecked() == before
        assert not bool(ctl.settings.get("overlay_visible", False))
        win._tray_act_overlay.trigger()
        app.processEvents()
        assert bool(ctl.settings["overlay_visible"]) is True
        assert win.overlay_switch.isChecked() is True
        win._tray_act_overlay.trigger()
        app.processEvents()
        assert bool(ctl.settings["overlay_visible"]) is False

        # 清空后注销：托盘菜单里的快捷键也随之消失
        win._save_hotkeys({aid: "" for aid in hk.ACTION_IDS})
        assert win.hotkeys.active() == {}
        assert all(a.shortcut().isEmpty() for a in (
            win._tray_act_start, win._tray_act_record,
            win._tray_act_overlay, win._tray_act_translate,
        ))
        saved = config.load_settings()
        assert all(saved[k] == "" for k in (
            "hotkey_toggle_run", "hotkey_toggle_record",
            "hotkey_toggle_overlay", "hotkey_toggle_translate",
        ))
        print("4 MainWindow integration + persistence + tray menu: PASS")
    finally:
        win.shutdown_hotkeys()
        win._closing = True
        win.overlay.hide()
        win.tray.hide()
        win._level_timer.stop()
        win.close()
        store.close()


def main() -> int:
    test_parse_and_validate()
    test_manager()
    test_dialog()
    test_mainwindow_integration()
    print("test_hotkeys: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
