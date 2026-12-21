"""Deterministic process-kill points for crash-recovery tests. INERT unless explicitly armed.

A crash point delivers a REAL SIGKILL to the current process: no `finally`, no `atexit`, no SQLite
close, no flush. Arming needs BOTH `CB_TEST_FIXTURES=1` and `CB_CRASH_AT=<point name>`, so production
runs can never trigger one by accident.

Points: `book.tx_open` (writes done, transaction still open), `book.after_commit` (durable, no reply
yet), `artifact.tmp_written` (temp file complete, not yet published), `artifact.renamed` (published,
index row not yet written).
"""

from __future__ import annotations

import os
import signal


def hit(name: str) -> None:
    if os.environ.get("CB_TEST_FIXTURES") == "1" and os.environ.get("CB_CRASH_AT") == name:
        os.kill(os.getpid(), signal.SIGKILL)
