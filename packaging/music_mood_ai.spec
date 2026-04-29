# Build: uv run pyinstaller packaging/music_mood_ai.spec
# pylint: disable=undefined-variable
block_cipher = None

a = Analysis(
    ["../src/music_mood_ai/__main__.py"],
    pathex=["../src"],
    binaries=[],
    datas=[
        ("../config.toml", "."),
    ],
    hiddenimports=[
        "music_mood_ai.perception.face_worker",
        "music_mood_ai.perception.voice_worker",
        "music_mood_ai.decision.decision_worker",
        "music_mood_ai.spotify.spotify_worker",
        "mediapipe",
        "soundcard",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="music-mood-ai",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    target_arch=None,
)
coll = COLLECT(
    exe, a.binaries, a.zipfiles, a.datas,
    strip=False, upx=False, upx_exclude=[],
    name="music-mood-ai",
)
