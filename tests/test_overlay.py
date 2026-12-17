"""悬浮字幕条回归测试（离屏 Qt）：

- 拖动不透明度不应移动字幕条；
- 锁定（默认）时点击穿透、拖不动，且不显示操作栏；
- 解锁后可拖动（位置写入设置）、显示顶部操作栏（字号/颜色/锁定/关闭）；
- 原文颜色与译文颜色分开设置，互不影响；
- 字幕内容变长时以底边为锚点向上生长，不透明度/颜色变化不移动位置。
"""
from __future__ import annotations

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("LIVESUB_DATA_DIR", os.path.join(tempfile.gettempdir(), "livesub_test_data"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt, QPointF  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from livesub.core.models import SubtitleSegment  # noqa: E402
from livesub.ui.overlay import OverlayBar  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv[:1])

BASE = {
    "overlay_font_size": 26, "overlay_opacity": 0.72, "overlay_lines": 2,
    "overlay_show_source": True, "overlay_locked": True,
    "overlay_source_color": "#A9BAC4", "overlay_text_color": "#FFFFFF",
    "overlay_width_ratio": 0.86, "overlay_pos_x": None, "overlay_pos_y": None,
}


def _mouse(kind, x, y, local=None):
    lp = QPointF(*(local if local else (x, y)))
    return QMouseEvent(kind, lp, QPointF(float(x), float(y)), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)


def main() -> int:
    # ---- 1. 不透明度不影响位置 ----
    o = OverlayBar(dict(BASE))
    o.show(); app.processEvents()
    o.push_final(SubtitleSegment(text="Hello world", translation="你好世界", language="en",
                                 source="system", is_final=True, seg_id=1))
    app.processEvents()
    g0 = o.geometry().getRect()
    for op in (0.95, 0.4, 0.2, 0.72):
        o.apply_settings({**o.settings, "overlay_opacity": op})
        app.processEvents()
        assert o.geometry().getRect() == g0, (op, o.geometry().getRect(), g0)
    print("1 opacity does not move: PASS")

    # ---- 2. 内容变长底边固定 ----
    bottom0 = g0[1] + g0[3]
    o.push_final(SubtitleSegment(text="The weather is really nice today, let us go for a walk.",
                                 translation="今天天气真的很好，我们出去散步吧。", language="en",
                                 source="system", is_final=True, seg_id=2))
    app.processEvents()
    g1 = o.geometry().getRect()
    assert g1[1] + g1[3] == bottom0 and g1[3] > g0[3], (g1, bottom0)
    print("2 bottom anchored growth: PASS")

    # ---- 3. 锁定状态：拖不动、无操作栏 ----
    assert o._locked and not o._toolbar.isVisible()
    before = o.geometry().getRect()
    o.mousePressEvent(_mouse(QMouseEvent.MouseButtonPress, before[0] + 10, before[1] + 10))
    o.mouseMoveEvent(_mouse(QMouseEvent.MouseMove, before[0] + 110, before[1] + 110))
    o.mouseReleaseEvent(_mouse(QMouseEvent.MouseButtonRelease, 0, 0))
    app.processEvents()
    assert o.geometry().getRect() == before
    assert o.settings.get("overlay_pos_x") is None
    print("3 locked = no drag, no toolbar: PASS")

    # ---- 4. 解锁：工具栏可见，可拖动并保存位置 ----
    o.apply_settings({**o.settings, "overlay_locked": False})
    app.processEvents()
    assert not o._locked and o._toolbar.isVisible()
    assert o.isVisible()
    g2 = o.geometry().getRect()
    o.mousePressEvent(_mouse(QMouseEvent.MouseButtonPress, g2[0] + 30, g2[1] + g2[3] - 12))
    o.mouseMoveEvent(_mouse(QMouseEvent.MouseMove, g2[0] + 80, g2[1] + g2[3] - 50))
    o.mouseReleaseEvent(_mouse(QMouseEvent.MouseButtonRelease, 0, 0))
    app.processEvents()
    assert o.geometry().getRect() != g2
    assert o.settings.get("overlay_pos_x") == int(o.x())
    assert o.settings.get("overlay_pos_y") == int(o.y())
    print("4 unlock = drag + toolbar + save pos: PASS")

    # ---- 5. 工具栏：字号 / 颜色 / 锁定 ----
    changes = []
    o.settings_changed.connect(changes.append)
    f0 = o.settings["overlay_font_size"]
    o._step_font(2)
    assert o.settings["overlay_font_size"] == f0 + 2
    o._pick_color("overlay_source_color", "#FFD966")
    o._pick_color("overlay_text_color", "#8AD7FF")
    assert o.settings["overlay_source_color"] == "#FFD966"
    assert o.settings["overlay_text_color"] == "#8AD7FF"
    qss = o.styleSheet()
    assert "#FFD966" in qss and "#8AD7FF" in qss
    g3 = o.geometry().getRect()
    o.apply_settings({**o.settings, "overlay_source_color": "#A8E06C"})
    app.processEvents()
    assert o.geometry().getRect() == g3, "color change must not move overlay"
    o._lock()
    assert o._locked and not o._toolbar.isVisible()
    print("5 toolbar actions: PASS")

    # ---- 6. 流式 partial：原文立即显示，译文单独一行 ----
    o.apply_settings({**o.settings, "overlay_locked": True})
    app.processEvents()
    o.clear()
    o.push_partial(SubtitleSegment(text="hello there", translation="", language="en",
                                   source="system", is_final=False, extra={"utt_id": 7}))
    app.processEvents()
    assert o._partial_label.text() == "hello there" and o._partial_label.isVisible()
    assert not o._partial_tr_label.isVisible(), "translation candidate should wait on its own line"
    assert o._partial_label.text() != ""
    o.push_partial(SubtitleSegment(text="hello there", translation="你好", language="en",
                                   source="system", is_final=False, extra={"utt_id": 7}))
    app.processEvents()
    assert o._partial_label.text() == "hello there"
    assert o._partial_tr_label.text() == "你好" and o._partial_tr_label.isVisible()
    # 新句子清掉上一句译文候选
    o.push_partial(SubtitleSegment(text="next line", translation="", language="en",
                                   source="system", is_final=False, extra={"utt_id": 8}))
    app.processEvents()
    assert o._partial_label.text() == "next line" and not o._partial_tr_label.isVisible()
    # final 清空两行
    o.push_final(SubtitleSegment(text="next line", translation="", language="en",
                                 source="system", is_final=True, seg_id=99, extra={"utt_id": 8}))
    app.processEvents()
    assert not o._partial_label.isVisible() and not o._partial_tr_label.isVisible()
    print("6 partial source/translation split: PASS")

    # ---- 7. 原文开关热生效（历史行已有数据时切换） ----
    o.apply_settings({**o.settings, "overlay_show_source": True})
    app.processEvents()
    o.clear()
    o.push_final(SubtitleSegment(text="hello", translation="你好", language="en",
                                 source="system", is_final=True, seg_id=101))
    app.processEvents()
    assert o._lined[-1][0].isVisible() and o._lined[-1][0].text() == "hello"
    o.apply_settings({**o.settings, "overlay_show_source": False})
    app.processEvents()
    assert not o._lined[-1][0].isVisible() and o._lined[-1][1].text() == "你好"
    o.apply_settings({**o.settings, "overlay_show_source": True})
    app.processEvents()
    assert o._lined[-1][0].isVisible() and o._lined[-1][0].text() == "hello"
    print("7 show_source hot toggle: PASS")

    o.close()
    print("test_overlay: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
