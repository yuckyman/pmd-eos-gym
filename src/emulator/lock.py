"""Single-instance lock so only ONE emulator-driving process runs at a time.

Any process that owns the emulator must acquire the lock first; a second
process is refused. The lock is a pidfile: if the held pid is alive, the
lock is held; if stale (dead pid or missing), we take it.

Use:
    from emulator.lock import agent_lock
    with agent_lock():
        ... drive the emulator ...
"""

from __future__ import annotations

import os
from pathlib import Path

LOCK_PATH = os.environ.get(
    "PMD_AGENT_LOCK",
    str(Path(__file__).resolve().parent.parent.parent / "tests" / "rl" / "agent.lock"),
)


class LockHeld(RuntimeError):
    pass


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False
    except PermissionError:
        return True  # exists, owned by someone else


def acquire() -> None:
    Path(LOCK_PATH).parent.mkdir(parents=True, exist_ok=True)
    if os.path.exists(LOCK_PATH):
        try:
            pid = int(Path(LOCK_PATH).read_text().strip())
        except ValueError:
            pid = 0
        if pid and _pid_alive(pid):
            raise LockHeld(
                f"another emulator process is running (pid {pid}, lock {LOCK_PATH}); "
                "only one RL agent may run at a time — stop it first or tail it with "
                "`pmd_watch --follow`"
            )
    Path(LOCK_PATH).write_text(str(os.getpid()))
    os.chmod(LOCK_PATH, 0o644)


def release() -> None:
    try:
        if Path(LOCK_PATH).exists() and Path(LOCK_PATH).read_text().strip() == str(os.getpid()):
            Path(LOCK_PATH).unlink()
    except (OSError, ValueError):
        pass


class agent_lock:
    def __enter__(self):
        acquire()
        return self

    def __exit__(self, *exc):
        release()
        return False
