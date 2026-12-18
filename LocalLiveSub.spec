# -*- mode: python ; coding: utf-8 -*-
"""LocalLiveSub PyInstaller 打包配置（onedir，单目录）。

用法（在项目根目录、已激活含依赖的 venv）：
    pip install pyinstaller
    pyinstaller LocalLiveSub.spec --noconfirm

产物：dist/LocalLiveSub/LocalLiveSub.exe（+ _internal/）。
程序目录约定：livesub.db / settings.json / models / record / huggingface_mirrors.txt
都在 exe 同级目录（dist/LocalLiveSub/ 下），不会落在 _internal 里。
"""
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

_ICON = os.path.join(SPECPATH, 'livesub', 'assets', 'icon.ico')

datas = [
    ('livesub', 'livesub'),                 # 代码 + assets 图标
    ('huggingface_mirrors.txt', '.'),       # 镜像配置模板
]
datas += collect_data_files('silero_vad')   # silero_vad/data/silero_vad.onnx（VAD 模型）

hiddenimports = collect_submodules('silero_vad')

a = Analysis(
    ['run.py'],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['torch', 'torchaudio', 'torchvision', 'transformers', 'sklearn', 'scipy',
              'matplotlib', 'pandas', 'IPython', 'jupyter', 'tkinter', 'PyQt5', 'PyQt6'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='LocalLiveSub',
    version='version_info.txt',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=_ICON,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='LocalLiveSub',
)
