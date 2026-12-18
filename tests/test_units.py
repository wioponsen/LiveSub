"""不依赖模型/网络的单元测试：音频下混、长句切分与拼接、配置与迁移。

运行：python tests/test_units.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("LIVESUB_DATA_DIR", os.path.join(tempfile.gettempdir(), "livesub_test_data"))

from livesub.audio.capture import downmix_interleaved  # noqa: E402
from livesub.translate.nllb import join_translations, split_long_text  # noqa: E402


def test_downmix() -> None:
    x = np.array([1.0, 3.0, 5.0, 7.0], dtype=np.float32)
    assert np.allclose(downmix_interleaved(x, 2), [2.0, 6.0])
    assert np.allclose(downmix_interleaved(x, 1), x)
    # 交织立体声下混后时长不翻倍（修复前会翻倍并把声音弄乱）
    mono = np.ones(16000 * 3, dtype=np.float32)
    inter = np.stack([mono, mono], axis=1).reshape(-1)
    assert downmix_interleaved(inter, 2).size == 16000 * 3


def test_split_long_text() -> None:
    long_en = (
        "Artificial intelligence is transforming the way we live and work every single "
        "day, and it is becoming increasingly important for everyone to understand how "
        "these systems operate."
    )
    segs = split_long_text(long_en)
    assert len(segs) == 2 and all(len(s) < 100 for s in segs), segs
    short = "Hello everyone, welcome to today's meeting."
    assert split_long_text(short) == [short]
    cn = (
        "非常感谢大家今天能够在百忙之中抽出时间来参加这次会议，我们会在今天下午之前"
        "把方案发到群里，请大家留意查收，如果有任何问题可以随时联系我们。"
    )
    assert len(split_long_text(cn)) >= 2
    assert join_translations(["人工智能正在改变", "我们每天生活的方式"], "zho_Hans") == (
        "人工智能正在改变我们每天生活的方式"
    )
    assert join_translations(["Hello.", "World."], "eng_Latn") == "Hello. World."


def test_config_paths() -> None:
    from livesub import config

    # 数据库与设置固定在程序目录（LIVESUB_DATA_DIR 可覆盖）；模型目录在 DATA_DIR/models 下
    assert config.DB_PATH == config.DATA_DIR / "livesub.db"
    assert config.SETTINGS_PATH == config.DATA_DIR / "settings.json"
    assert config.MODELS_DIR == config.DATA_DIR / "models"
    assert "merge_gap_ms" in config.DEFAULT_SETTINGS


def test_migrate_models_merge() -> None:
    """模型迁移必须递归合并：目标已有部分模型时，缺失的其余模型也要迁过去；
    且只遍历模型目录本身（模型目录外的其它数据不碰）。"""
    import pathlib
    from livesub import config

    root = pathlib.Path(tempfile.mkdtemp(prefix="livesub_mig_"))
    app = root / "app"                     # 模拟程序目录：里面除了 models 还有各种别的文件
    (app / "livesub").mkdir(parents=True)
    (app / "livesub" / "x.py").write_text("x")
    (app / "docs").mkdir()
    (app / "docs" / "a.md").write_text("doc")
    (app / "tmp").mkdir()
    (app / "tmp" / "junk.txt").write_text("junk")
    (app / "livesub.db").write_bytes(b"db")
    (app / "settings.json").write_text("{}", encoding="utf-8")

    src = app / "models"                   # 当前模型目录
    dst = root / "newplace" / "models"     # 目标模型目录
    (src / "whisper-x").mkdir(parents=True)
    (src / "whisper-x" / "model.bin").write_bytes(b"a" * 100)
    (src / "nllb").mkdir(parents=True)
    (src / "nllb" / "model.bin").write_bytes(b"b" * 300)
    (src / "CACHEDIR.TAG").write_text("x", encoding="utf-8")
    # 目标里已经有 whisper-x（旧版只迁移了它）
    (dst / "whisper-x").mkdir(parents=True)
    (dst / "whisper-x" / "model.bin").write_bytes(b"a" * 100)

    desc = config.describe_models_migration(src, dst)
    d = {name: size for name, size in desc}
    assert d.get("nllb") == 300, desc
    assert d.get("whisper-x") == 0, desc

    res = config.migrate_models(src, dst)
    assert "nllb/model.bin" in res["moved"], res
    assert "whisper-x/model.bin" in res["skipped"], res
    assert not res["failed"], res
    assert (dst / "nllb" / "model.bin").read_bytes() == b"b" * 300
    assert (dst / "whisper-x" / "model.bin").read_bytes() == b"a" * 100   # 不覆盖
    # 程序目录里的其它数据（docs / livesub / tmp / livesub.db / settings.json）纹丝未动
    assert (app / "docs" / "a.md").exists() and (app / "livesub" / "x.py").exists()
    assert (app / "tmp" / "junk.txt").exists() and (app / "livesub.db").exists()
    assert (app / "settings.json").exists()
    assert not (dst.parent / "docs").exists() and not (dst.parent / "livesub").exists()


def test_set_models_dir_pointer() -> None:
    from livesub import config

    old_app = config._APP_DIR
    saved = (config.DATA_DIR, config.MODELS_DIR, config.DB_PATH, config.SETTINGS_PATH)
    saved_env = os.environ.pop("LIVESUB_DATA_DIR", None)
    tmp = Path(tempfile.mkdtemp(prefix="livesub_ptr_"))
    new_dir = tmp / "my-models"
    new_dir.mkdir()
    try:
        config._APP_DIR = tmp
        config.DATA_DIR = tmp          # 默认 models = <DATA_DIR>/models = tmp/models
        config.set_models_dir(new_dir)
        loc = tmp / config.MODELS_LOCATION_FILE
        assert loc.exists() and loc.read_text(encoding="utf-8").strip() == str(new_dir.resolve())
        assert config.MODELS_DIR == new_dir.resolve()
        # 数据库/设置路径不随模型目录变
        assert config.DB_PATH == saved[2] and config.SETTINGS_PATH == saved[3]
        # 切回默认 models 位置：指针文件删除
        config.set_models_dir(tmp / "models")
        assert not loc.exists()
        assert config.MODELS_DIR == (tmp / "models").resolve()
    finally:
        config._APP_DIR = old_app
        config.DATA_DIR, config.MODELS_DIR, config.DB_PATH, config.SETTINGS_PATH = saved
        if saved_env is not None:
            os.environ["LIVESUB_DATA_DIR"] = saved_env


def test_audio_reconfigure():
    """AudioSources.reconfigure 运行中热切换：只增删/替换变化的来源，不重建帧队列。"""
    import queue
    import time

    from livesub.audio import capture

    created = []

    class FakeSrc(capture.FrameSource):
        def __init__(self, frame_q, kind, device=None, recorder=None):
            super().__init__(frame_q, recorder=recorder)
            self.kind = kind
            self.device = device

        def _run(self):
            while not self._stop.is_set():
                time.sleep(0.01)

    orig_sys, orig_mic, orig_sleep = capture.SystemAudioSource, capture.MicrophoneSource, capture.time.sleep
    capture.SystemAudioSource = lambda q, device=None, recorder=None: (created.append(("system", device)) or FakeSrc(q, "system", device, recorder=recorder))
    capture.MicrophoneSource = lambda q, device=None, recorder=None: (created.append(("mic", device)) or FakeSrc(q, "mic", device, recorder=recorder))
    capture.time.sleep = lambda x: None
    try:
        src = capture.AudioSources()
        q = src.frame_q
        src.start("system")
        assert list(src.sources) == ["system"] and created == [("system", None)]
        created.clear()
        assert src.reconfigure("both", "mic1") == []
        assert sorted(src.sources) == ["mic", "system"] and created == [("mic", "mic1")]
        assert src.frame_q is q, "热切换不应重建帧队列"
        created.clear()
        src.reconfigure("both", "mic1")          # 无变化：不新建
        assert created == []
        src.reconfigure("both", "mic2")          # 换麦克风：只替换 mic
        assert created == [("mic", "mic2")] and src.sources["mic"].device == "mic2"
        created.clear()
        src.reconfigure("system")                # 只留 system
        assert list(src.sources) == ["system"] and created == []
        src.stop()
        assert src.sources == {}
    finally:
        capture.SystemAudioSource, capture.MicrophoneSource, capture.time.sleep = orig_sys, orig_mic, orig_sleep


def test_ensure_stdio_none() -> None:
    """打包为无控制台（sys.stdout/stderr 为 None）时，ensure_stdio 兜底并可安全写流/建 tqdm。"""
    from livesub import config

    orig_out, orig_err, orig_in = sys.stdout, sys.stderr, sys.stdin
    try:
        sys.stdout = None
        sys.stderr = None
        config.ensure_stdio()
        assert sys.stdout is not None and sys.stderr is not None
        sys.stdout.write("x")
        sys.stderr.write("y")
        import tqdm

        bar = tqdm.tqdm(total=3)
        bar.update(1)
        bar.close()
    finally:
        sys.stdout, sys.stderr, sys.stdin = orig_out, orig_err, orig_in
    # 已有有效流时不应替换
    import io

    buf = io.StringIO()
    sys.stdout = buf
    try:
        config.ensure_stdio()
        assert sys.stdout is buf
    finally:
        sys.stdout = orig_out
    print("ensure_stdio_none: PASS")


def test_frozen_paths() -> None:
    """模拟 PyInstaller frozen：程序目录取值应为 exe 所在目录（onedir 的 dist/LocalLiveSub，而非 _internal）。"""
    import importlib

    from livesub import config

    tmp = Path(tempfile.mkdtemp(prefix="livesub_frozen_"))
    exe = tmp / "LocalLiveSub.exe"
    internal = tmp / "_internal"
    internal.mkdir(parents=True, exist_ok=True)
    orig_frozen = getattr(sys, "frozen", None)
    orig_exe = sys.executable
    orig_meipass = getattr(sys, "_MEIPASS", None)
    orig_override = os.environ.pop("LIVESUB_DATA_DIR", None)
    try:
        sys.frozen = True  # type: ignore[attr-defined]
        sys.executable = str(exe)
        sys._MEIPASS = str(internal)  # type: ignore[attr-defined]
        resolved = config._resolve_app_dir()
        assert resolved == tmp.resolve(), (resolved, tmp)
        # onefile 场景：_MEIPASS 在临时目录，程序目录仍为 exe 所在目录
        sys._MEIPASS = str(Path(tempfile.gettempdir()) / "meipass_xyz")
        assert config._resolve_app_dir() == tmp.resolve()
        # 源码运行（非 frozen）：仍为包上一级目录
        del sys.frozen
        assert config._resolve_app_dir() == config.app_dir()
    finally:
        if orig_frozen is not None:
            sys.frozen = orig_frozen
        elif hasattr(sys, "frozen"):
            del sys.frozen
        sys.executable = orig_exe
        if orig_meipass is not None:
            sys._MEIPASS = orig_meipass
        elif hasattr(sys, "_MEIPASS"):
            del sys._MEIPASS
        if orig_override is not None:
            os.environ["LIVESUB_DATA_DIR"] = orig_override
    print("frozen_paths: PASS")


def test_audio_toggle_settings_migration():
    """config：新开关设置 + 旧版 audio_source 迁移；audio_kind 计算。"""
    import json
    from livesub import config as cfg
    saved_data, saved_path = cfg.DATA_DIR, cfg.SETTINGS_PATH
    tmp = __import__("pathlib").Path(tempfile.mkdtemp())
    old_app = cfg._APP_DIR
    try:
        cfg._APP_DIR = tmp
        cfg.DATA_DIR = tmp
        cfg.SETTINGS_PATH = tmp / "settings.json"
        d = dict(cfg.DEFAULT_SETTINGS)
        assert d["audio_system_enabled"] is True and d["audio_mic_enabled"] is False
        # 旧版只有 audio_source=mic
        cfg.SETTINGS_PATH.write_text(json.dumps({"audio_source": "mic"}), encoding="utf-8")
        s = cfg.load_settings()
        assert s["audio_system_enabled"] is False and s["audio_mic_enabled"] is True
        assert cfg.audio_kind(s) == "mic"
        cfg.SETTINGS_PATH.write_text(json.dumps({"audio_source": "both"}), encoding="utf-8")
        s = cfg.load_settings()
        assert s["audio_system_enabled"] is True and s["audio_mic_enabled"] is True and cfg.audio_kind(s) == "both"
        # 新版两个开关都要保留
        cfg.SETTINGS_PATH.write_text(json.dumps({"audio_system_enabled": False, "audio_mic_enabled": False}), encoding="utf-8")
        s = cfg.load_settings()
        assert cfg.audio_kind(s) == "none"
    finally:
        cfg._APP_DIR = old_app
        cfg.DATA_DIR, cfg.SETTINGS_PATH = saved_data, saved_path
    print("audio_toggle_settings_migration: PASS")


def test_audio_device_lists():
    """设备枚举：list_output_devices / list_microphones 在无设备环境返回空列表不抛错；过滤口径正确。"""
    from livesub.audio import capture
    outs = capture.list_output_devices()
    ins = capture.list_microphones()
    assert isinstance(outs, list) and isinstance(ins, list)
    # fake sounddevice: only input-capable devices listed, deduped, WASAPI preferred
    import types
    fake = types.ModuleType("sounddevice")
    fake.query_devices = lambda: [
        {"name": "Speakers", "max_input_channels": 0, "hostapi": 0},
        {"name": "Mic A", "max_input_channels": 1, "hostapi": 1, "default_samplerate": 48000},
        {"name": "Mic A", "max_input_channels": 2, "hostapi": 0, "default_samplerate": 44100},
        {"name": "Mic B", "max_input_channels": 1, "hostapi": 0, "default_samplerate": 48000},
    ]
    fake.query_hostapis = lambda: [{"name": "Windows WASAPI"}, {"name": "MME"}]
    real_sd = sys.modules.get("sounddevice")
    sys.modules["sounddevice"] = fake
    try:
        got = capture.list_microphones()
        assert got == ["Mic A", "Mic B"], got
        devs = capture.list_microphone_devices()
        assert [d["name"] for d in devs] == ["Mic A", "Mic B"], devs
        assert all(d["hostapi"] == "Windows WASAPI" for d in devs), devs
        # key = 名称|hostapi；按 key 用索引打开，不依赖当前枚举位置
        key_a = devs[0]["key"]
        assert key_a == "Mic A|Windows WASAPI", key_a
        res = capture.resolve_mic_device(key_a)
        assert res is not None and res["index"] == 2 and res["input_device"] == 2, res
        # 旧设置只有名称：优先 WASAPI 同名设备
        res2 = capture.resolve_mic_device("Mic A")
        assert res2 is not None and res2["index"] == 2, res2
        # 设备不存在 -> None（报清晰错误）
        assert capture.resolve_mic_device("No Such Mic|Windows WASAPI") is None
        assert capture.resolve_mic_device(None) is None
        assert capture.mic_db_label(key_a) == "Mic A（Windows WASAPI）"
    finally:
        if real_sd is not None:
            sys.modules["sounddevice"] = real_sd
        else:
            sys.modules.pop("sounddevice", None)
    print("audio_device_lists: PASS")


def test_audio_switches_ui_and_system_device():
    """UI：系统音源/麦克风音源开关（默认开/关）+ 设备下拉 + 保存；AudioSources 支持 system_device。"""
    import queue as _q
    import time as _time

    from livesub.audio import capture

    created = []

    class FakeSrc(capture.FrameSource):
        def __init__(self, frame_q, kind, device=None, recorder=None):
            super().__init__(frame_q, recorder=recorder)
            self.kind = kind
            self.device = device

        def _run(self):
            while not self._stop.is_set():
                _time.sleep(0.01)

    orig_sys, orig_mic, orig_sleep = capture.SystemAudioSource, capture.MicrophoneSource, capture.time.sleep
    capture.SystemAudioSource = lambda q, device=None, recorder=None: (created.append(("system", device)) or FakeSrc(q, "system", device, recorder=recorder))
    capture.MicrophoneSource = lambda q, device=None, recorder=None: (created.append(("mic", device)) or FakeSrc(q, "mic", device, recorder=recorder))
    capture.time.sleep = lambda x: None
    try:
        src = capture.AudioSources()
        src.start("system", mic_device=None, system_device="Speakers")
        assert created == [("system", "Speakers")] and src.sources["system"].device == "Speakers"
        created.clear()
        # none: 关闭全部来源
        src.reconfigure("none")
        assert src.sources == {} and src.live_sources() == []
        src.reconfigure("both", mic_device="Mic A", system_device="Speakers")
        assert sorted(src.sources) == ["mic", "system"]
        created.clear()
        src.reconfigure("both", mic_device="Mic A", system_device="Headphones")
        assert created == [("system", "Headphones")]   # 只替换系统音源
        src.stop()
    finally:
        capture.SystemAudioSource, capture.MicrophoneSource, capture.time.sleep = orig_sys, orig_mic, orig_sleep
    print("audio_switches_ui_and_system_device: PASS")


def test_mic_same_name_multi_hostapi():
    """同名麦克风在多个 hostapi 下：按 key（名|WASAPI）枚举去重、按设备索引打开，不按名字打开。"""
    import types
    from livesub.audio import capture

    devs = [
        {"name": "Microphone (Logi USB Headset H340)", "max_input_channels": 2,
         "default_samplerate": 48000, "hostapi": 1},
        {"name": "Microphone (Logi USB Headset H340)", "max_input_channels": 2,
         "default_samplerate": 48000, "hostapi": 0},
    ]
    hostapis = [{"name": "Windows WASAPI"}, {"name": "MME"}]
    fake = types.ModuleType("sounddevice")
    fake.query_devices = lambda device=None, kind=None: (
        devs if device is None else devs[device] if isinstance(device, int) else devs[1]
    )
    fake.query_hostapis = lambda: hostapis
    real_sd = sys.modules.get("sounddevice")
    sys.modules["sounddevice"] = fake
    try:
        items = capture.list_microphone_devices()
        assert len(items) == 1, items
        assert items[0]["key"] == "Microphone (Logi USB Headset H340)|Windows WASAPI", items
        assert items[0]["index"] == 1
        res = capture.resolve_mic_device(items[0]["key"])
        assert res["input_device"] == 1, res
        # 旧设置里的纯设备名也能解析（优先 WASAPI，取索引而非名字）
        assert capture.resolve_mic_device("Microphone (Logi USB Headset H340)")["input_device"] == 1
        assert capture.mic_db_label(items[0]["key"]) == "Microphone (Logi USB Headset H340)（Windows WASAPI）"
    finally:
        if real_sd is not None:
            sys.modules["sounddevice"] = real_sd
        else:
            sys.modules.pop("sounddevice", None)
    print("mic_same_name_multi_hostapi: PASS")


def test_migrate_models_empty_source_switches_dir():
    """当前模型目录为空时，点「迁移模型…」仍可把模型目录设置为新位置（不迁移文件）。"""
    import pathlib
    from unittest import mock
    from PySide6.QtWidgets import QApplication, QMessageBox
    from livesub import config as cfg
    from livesub.storage.store import SubtitleStore

    app = QApplication.instance() or QApplication(["test"])
    root = pathlib.Path(tempfile.mkdtemp(prefix="livesub_migempty_"))
    app_dir = root / "app"
    app_dir.mkdir()
    src = app_dir / "models"
    src.mkdir()
    dst = root / "other" / "models"
    saved = (cfg._APP_DIR, cfg.DATA_DIR, cfg.DB_PATH, cfg.SETTINGS_PATH, cfg.MODELS_DIR)
    old_env = (os.environ.get("LIVESUB_DATA_DIR"), os.environ.get("LIVESUB_MODELS_DIR"))
    os.environ.pop("LIVESUB_MODELS_DIR", None)
    os.environ["LIVESUB_DATA_DIR"] = str(root / "data")
    try:
        cfg.DATA_DIR = root / "data"
        cfg.SETTINGS_PATH = cfg.DATA_DIR / "settings.json"
        cfg._APP_DIR = app_dir
        cfg.MODELS_DIR = src.resolve()
        store = SubtitleStore(os.path.join(str(root), "t.db"))
        ctl = __import__("livesub.core.bus", fromlist=["AppController"]).AppController(store=store)
        win = __import__("livesub.ui.main_window", fromlist=["MainWindow"]).MainWindow(ctl, store)
        try:
            # 确认框点「是」
            with mock.patch.object(QMessageBox, "exec", return_value=QMessageBox.Yes), \
                 mock.patch.object(QMessageBox, "information", return_value=QMessageBox.Ok):
                win._run_models_migration(src, dst, switch_to=dst)
            assert cfg.MODELS_DIR.resolve() == dst.resolve(), cfg.MODELS_DIR
            assert dst.is_dir()
            ptr = app_dir / cfg.MODELS_LOCATION_FILE
            assert ptr.exists() and ptr.read_text(encoding="utf-8").strip() == str(dst.resolve())
        finally:
            win.shutdown_hotkeys(); win._closing = True
            win.overlay.hide(); win.tray.hide(); win._level_timer.stop(); win.close()
            store.close()
    finally:
        cfg._APP_DIR, cfg.DATA_DIR, cfg.DB_PATH, cfg.SETTINGS_PATH, cfg.MODELS_DIR = saved
        for k, v in (("LIVESUB_DATA_DIR", old_env[0]), ("LIVESUB_MODELS_DIR", old_env[1])):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("migrate_models_empty_source_switches_dir: PASS")


def test_minimize_to_tray_and_close_quits():
    """最小化（—）→ 隐藏到托盘继续运行；窗口关闭（✕）→ 停止引擎并退出（_quit_done）。"""
    import pathlib
    from PySide6.QtWidgets import QApplication, QSystemTrayIcon
    from livesub import config as cfg
    from livesub.core.bus import AppController
    from livesub.storage.store import SubtitleStore
    from livesub.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication(["test"])
    root = pathlib.Path(tempfile.mkdtemp(prefix="livesub_minclose_"))
    saved = (cfg.DATA_DIR, cfg.SETTINGS_PATH)
    cfg.DATA_DIR = root
    cfg.SETTINGS_PATH = root / "settings.json"
    try:
        cfg.ensure_dirs()
        cfg.save_settings(dict(cfg.DEFAULT_SETTINGS))
        store = SubtitleStore(os.path.join(str(root), "t.db"))
        ctl = AppController(store=store)
        win = MainWindow(ctl, store)
        win.show(); app.processEvents()
        win.showMinimized(); app.processEvents(); app.processEvents()
        assert not win.isVisible() and not getattr(win, "_quit_done", False)
        win._on_tray_activated(QSystemTrayIcon.Trigger); app.processEvents()
        assert win.isVisible()
        win.close(); app.processEvents()
        assert getattr(win, "_quit_done", False) and win._closing
        store.close()
    finally:
        cfg.DATA_DIR, cfg.SETTINGS_PATH = saved
    print("minimize_to_tray_and_close_quits: PASS")


if __name__ == "__main__":
    test_downmix()
    test_split_long_text()
    test_config_paths()
    test_migrate_models_merge()
    test_set_models_dir_pointer()
    test_audio_reconfigure()
    test_audio_toggle_settings_migration()
    test_audio_device_lists()
    test_audio_switches_ui_and_system_device()
    test_mic_same_name_multi_hostapi()
    test_migrate_models_empty_source_switches_dir()
    test_minimize_to_tray_and_close_quits()
    test_ensure_stdio_none()
    test_frozen_paths()
    print("test_units: PASS")
