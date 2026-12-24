from __future__ import annotations

import tempfile
from typing import IO


def prompt_stdin(prompt: str) -> IO[str]:
    """Return an open file holding `prompt`, to hand a headless CLI as stdin.

    Linux caps a *single* argv element at MAX_ARG_STRLEN (128 KiB). The
    flattened history of a tool-using request passes that as soon as a few
    tool results are in it, and spawning the CLI then fails with E2BIG
    ("Argument list too long"). Every headless CLI (`opencode run`,
    `codex exec`, `pi --print`) reads its prompt from stdin when no prompt
    argument is given, so the prompt never has to touch argv.
    """
    # The caller owns the handle and closes it after spawning the CLI.
    handle = tempfile.TemporaryFile(  # noqa: SIM115
        mode="w+", encoding="utf-8", errors="replace"
    )
    handle.write(prompt)
    handle.seek(0)
    return handle
