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
    capture.SystemAudioSource = lambda q, recorder=None: (created.append(("system", None)) or FakeSrc(q, "system", recorder=recorder))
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
    """模拟 PyInstaller frozen：程序目录取值应为 exe 所在目录（onedir 的 dist/LiveSub，而非 _internal）。"""
    import importlib

    from livesub import config

    tmp = Path(tempfile.mkdtemp(prefix="livesub_frozen_"))
    exe = tmp / "LiveSub.exe"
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


if __name__ == "__main__":
    test_downmix()
    test_split_long_text()
    test_config_paths()
    test_migrate_models_merge()
    test_set_models_dir_pointer()
    test_audio_reconfigure()
    test_ensure_stdio_none()
    test_frozen_paths()
    print("test_units: PASS")
