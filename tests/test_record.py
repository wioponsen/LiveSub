"""录音记录回归测试（离线，不依赖声卡/模型）：
- AudioRecorder 按来源写 WAV、时钟对齐时间轴（并发两路文件等长）、晚出现的来源补前导静音；
- merge_to_mono 生成混音文件；
- config.record_dir() 默认 <DATA_DIR>/record。
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("LIVESUB_DATA_DIR", os.path.join(tempfile.gettempdir(), "livesub_test_data"))

import numpy as np  # noqa: E402

from livesub import config  # noqa: E402
from livesub.core.recorder import AudioRecorder, merge_to_mono, new_session_dir  # noqa: E402


def _read(path):
    wf = wave.open(str(path), "rb")
    params = wf.getparams()
    a = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
    wf.close()
    return params, a


def test_recorder_basic():
    d = tempfile.mkdtemp()
    sd = new_session_dir(d, 1)
    r = AudioRecorder(d, sd)
    for _ in range(10):
        r.feed("system", np.full(480, 0.1, dtype=np.float32))
        time.sleep(0.03)
    for _ in range(10):
        r.feed("mic", np.full(480, 0.2, dtype=np.float32))
        time.sleep(0.03)
    info = r.stop()
    assert info["files"] == ["audio_mic.wav", "audio_system.wav"], info
    lens = {}
    for f in info["files"]:
        params, a = _read(sd / f)
        assert params.nchannels == 1 and params.sampwidth == 2 and params.framerate == 16000
        lens[f] = a.size
        # 晚出现的 mic 前面应为静音，之后才有数据
        if f == "audio_mic.wav":
            assert int(np.argmax(np.abs(a) > 100)) > 1000, "mic should start later with leading silence"
        else:
            assert int(np.argmax(np.abs(a) > 100)) < 1000
    assert lens["audio_mic.wav"] == lens["audio_system.wav"], lens
    assert info["seconds"] >= 0.5, info
    print("1 recorder basic + clock alignment: PASS")


def test_recorder_concurrent_sources():
    """两路同时采集：时间轴不叠加，两文件等长且约等于真实时长。"""
    d = tempfile.mkdtemp()
    sd = new_session_dir(d, 2)
    r = AudioRecorder(d, sd)
    for _ in range(100):
        r.feed("system", np.full(480, 0.1, dtype=np.float32))
        r.feed("mic", np.full(480, 0.2, dtype=np.float32))
        time.sleep(0.03)
    info = r.stop()
    assert len(info["files"]) == 2
    n0 = _read(sd / "audio_system.wav")[1].size
    n1 = _read(sd / "audio_mic.wav")[1].size
    assert n0 == n1, (n0, n1)
    assert 2.5 <= n0 / 16000 <= 4.0, n0 / 16000   # ~3s，不是 6s
    print("2 recorder concurrent sources timebase: PASS")


def test_merge_to_mono():
    d = tempfile.mkdtemp()
    sd = new_session_dir(d, 3)
    r = AudioRecorder(d, sd)
    for _ in range(100):
        r.feed("system", np.full(480, 0.1, dtype=np.float32))
        r.feed("mic", np.full(480, 0.1, dtype=np.float32))
        time.sleep(0.01)
    info = r.stop()
    srcs = [sd / f for f in info["files"]]
    dst = merge_to_mono(srcs, sd / "audio_mix.wav")
    assert dst.exists()
    params, a = _read(dst)
    n_src = _read(srcs[0])[1].size
    assert a.size == n_src, (a.size, n_src)
    # 混音峰值约为两路之和（各 0.1 -> ~0.2 ≈ 6553）
    assert abs(int(np.abs(a).max()) - 6553) < 300, int(np.abs(a).max())
    print("3 merge_to_mono: PASS")


def test_record_dir_default():
    assert config.record_dir().name == "record"
    print("4 record_dir default: PASS")


if __name__ == "__main__":
    test_recorder_basic()
    test_recorder_concurrent_sources()
    test_merge_to_mono()
    test_record_dir_default()
    print("test_record: PASS")
