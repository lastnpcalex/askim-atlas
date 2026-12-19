"""Allow ``python -m askim_atlas`` as an alias of ``askim-atlas``."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
