# PyAbel Studio

A graphical interface for [PyAbel](https://github.com/PyAbel/PyAbel), the Python
package for forward and inverse Abel transforms. Load or generate an image,
center and circularize it, run an inverse Abel transform, and analyze the speed
and angular distributions, all in one window.

**This is an unofficial project.** It is not made or endorsed by the PyAbel
team. All Abel transforms are computed by PyAbel, which is installed
automatically from its official release and is not part of this repository.

## Install

You need Python 3.12 or 3.13. You do not need to install PyAbel first. These
commands put everything in its own folder, so nothing else on your computer
changes.

**macOS or Linux**

```bash
python3 -m venv ~/pyabel-studio
~/pyabel-studio/bin/pip install https://github.com/Mithrandir-chh/PyAbel-GUIs/archive/refs/heads/main.zip
~/pyabel-studio/bin/pyabel-studio
```

**Windows (PowerShell)**

```powershell
py -m venv $HOME\pyabel-studio
& $HOME\pyabel-studio\Scripts\pip install https://github.com/Mithrandir-chh/PyAbel-GUIs/archive/refs/heads/main.zip
& $HOME\pyabel-studio\Scripts\pyabel-studio
```

The last line starts the program; it is the only one you need next time. To
uninstall, delete the `pyabel-studio` folder.

If it reports that Tkinter is missing, follow the instructions it prints.

Python 3.11 also works, but PyAbel has no ready-made package for it, so the
`direct` method runs without its faster compiled version. Versions after 3.13
have not been tested.

## Standalone application

PyAbel Studio can also be built as an application that needs no Python at all,
for Macs with Apple silicon and for 64-bit Windows. Finished builds, when
published, are on the
[Releases page](https://github.com/Mithrandir-chh/PyAbel-GUIs/releases). To
build one yourself, see [packaging](PyAbel_GUIs/packaging/README.md).

macOS blocks the downloaded application the first time, because it is not
notarized by Apple. If you trust where you got it, open System Settings, go to
Privacy & Security, and press **Open Anyway** next to its name.

## Transform methods

`basex`, `daun`, `direct`, `hansenlaw`, `linbasex`, `onion_bordas`,
`onion_peeling`, `rbasex`, `three_point` and `two_point`. They are described in
the [PyAbel documentation](https://pyabel.readthedocs.io/en/latest/transform_methods.html).
`nestorolsen` appears as well once the installed PyAbel includes it; version
0.9.1 does not.

## Guide

The [usage instructions](PyAbel_GUIs/Usage%20Instructions%20Feb.7,%202025.pdf)
explain the analysis step by step. They date from February 2025, so newer
features are missing; those are listed in the [changelog](CHANGELOG.rst).

## Development

From a copy of this repository, in a virtual environment:

```bash
pip install -e ".[test]"
python -m pytest PyAbel_GUIs/tests
```

The PyAbel version is pinned so that an update cannot change results unnoticed.
To move to a new one, change it in `pyproject.toml` and in each
`PyAbel_GUIs/packaging/*/requirements-build.txt`, then rerun the tests.

## Credits and license

Please cite PyAbel in work that uses its transforms; its
[README](https://github.com/PyAbel/PyAbel#citation) explains how. PyAbel is
© The PyAbel Team, under the MIT license. This project is also distributed under
the [MIT license](LICENSE.txt).
