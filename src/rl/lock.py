"""Single-instance emulator lock.

Canonical module: ``emulator.lock``. This shim keeps older imports working.
"""

from emulator.lock import LockHeld, acquire, agent_lock, release  # noqa: F401
