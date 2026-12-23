"""Start PyAbel Studio with ``pyabel-studio`` or ``python -m PyAbel_GUIs``."""

from importlib.util import find_spec
import sys


def main() -> int:
    """Check what pip cannot guarantee, then open the application."""
    if find_spec("_tkinter") is None:
        print(
            "PyAbel Studio needs Tkinter, which this Python does not include.\n"
            "  python.org installers: already included\n"
            "  Homebrew:              brew install python-tk\n"
            "  Debian or Ubuntu:      sudo apt install python3-tk",
            file=sys.stderr,
        )
        return 1
    if find_spec("abel") is None:
        print(
            "PyAbel is not installed in this Python. From the folder that "
            "contains pyproject.toml, run:\n"
            "  python -m pip install .",
            file=sys.stderr,
        )
        return 1

    from .PyAbel_Application import main as run_application

    return run_application()


if __name__ == "__main__":
    raise SystemExit(main())
