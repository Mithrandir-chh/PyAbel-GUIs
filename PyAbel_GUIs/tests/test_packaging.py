from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]


def test_every_build_uses_the_same_pyabel_version():
    files = [
        ROOT / "pyproject.toml",
        *(ROOT / "PyAbel_GUIs/packaging").glob("*/requirements-build.txt"),
        ROOT / "PyAbel_GUIs/packaging/macos-legacy32/build_legacy32_app.sh",
    ]
    pins = {
        str(path.relative_to(ROOT)): re.findall(
            r"\bPyAbel==([\w.]+)", path.read_text(encoding="utf-8")
        )
        for path in files
    }
    # The legacy build compiles PyAbel in its script, not from its requirements.
    pins = {name: found for name, found in pins.items() if found}
    assert len(pins) == 4, pins
    assert len({version for found in pins.values() for version in found}) == 1, pins
