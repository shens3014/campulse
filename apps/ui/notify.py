"""macOS notification via osascript (no extra deps)."""

from __future__ import annotations

import subprocess


def notify(title: str, message: str, *, sound: bool = False) -> None:
    title_e = title.replace('"', '\\"')
    msg_e = message.replace('"', '\\"')
    script = f'display notification "{msg_e}" with title "{title_e}"'
    if sound:
        script += ' sound name "Glass"'
    try:
        subprocess.run(
            ["osascript", "-e", script],
            check=False,
            capture_output=True,
            timeout=5,
        )
    except Exception:
        pass
