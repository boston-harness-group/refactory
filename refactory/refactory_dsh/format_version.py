"""Schema version check shared by on-disk format readers."""
from __future__ import annotations


def check_schema_version(data: dict, *, current: int, origin: str) -> None:
    """Refuse a file whose ``schema_version`` is newer than ``current``.

    A missing field is treated as 1 (every pre-versioned file keeps working).
    A version *equal to or older than* ``current`` is accepted silently.
    A version *newer* than ``current`` tells the caller to upgrade.
    """
    version = data.get("schema_version", 1)
    if not isinstance(version, int) or isinstance(version, bool) or version > current:
        raise ValueError(
            f"{origin}: schema_version {version!r} is not supported "
            f"(this refactory reads up to version {current}); "
            f"written by a newer refactory; upgrade"
        )
