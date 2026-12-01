"""Allow invoking the CLI via `python -m nodecode`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
