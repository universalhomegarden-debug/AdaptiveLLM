# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec: AdaptiveLLM desktop (onedir)."""
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

datas = [
    ("assets/icon.ico", "assets"),
    ("assets/logo.png", "assets"),
    ("assets/orb", "assets/orb"),
    ("README.md", "."),
]
datas += collect_data_files(
    "transformers",
    includes=["**/*.json", "**/*.txt", "**/*.jinja", "**/*.model"],
)

hiddenimports = (
    collect_submodules("peft")
    + collect_submodules("ddgs")
    + [
        "transformers.models.llama.modeling_llama",
        "transformers.models.llama.configuration_llama",
        "transformers.models.llama.tokenization_llama",
        "transformers.models.llama.tokenization_llama_fast",
        "tkinter",
        "tkinter.ttk",
    ]
)

binaries = []

# packages that load data files (or compiled helpers) at runtime
for package in ("kernels", "tokenizers", "huggingface_hub", "safetensors",
                "spellchecker"):
    pkg_datas, pkg_binaries, pkg_hidden = collect_all(package)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

a = Analysis(
    ["desktop.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tests", "pytest", "matplotlib", "IPython", "pandas"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AdaptiveLLM",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    icon="assets/icon.ico",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="AdaptiveLLM",
)
