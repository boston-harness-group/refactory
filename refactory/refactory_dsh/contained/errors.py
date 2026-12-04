"""One error type for contained runs that cannot proceed.

Raised when preconditions are not met; the message names the cause
and, where possible, the fix command.
"""

from __future__ import annotations


class ContainedError(RuntimeError):
    """A contained run cannot proceed; the message names the cause and, where possible, the fix."""
