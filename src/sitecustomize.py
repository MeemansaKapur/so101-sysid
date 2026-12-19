"""Workaround for macOS: Python >= 3.12.x skips .pth files carrying the UF_HIDDEN flag, and some
macOS setups (e.g. cloud-synced Desktop folders) keep re-setting that flag on files in .venv.
That silently breaks editable installs and wheels that rely on .pth hooks (pinocchio's cmeel).
Loaded automatically when ``src`` is on PYTHONPATH (all scripts/Makefile targets set it)."""
import os
import site
import sys

for _sp in site.getsitepackages():
    if not os.path.isdir(_sp):
        continue
    for _f in sorted(os.listdir(_sp)):
        if not _f.endswith(".pth"):
            continue
        try:
            st = os.stat(os.path.join(_sp, _f))
            if not (getattr(st, "st_flags", 0) & 0x8000):  # UF_HIDDEN; visible files were handled by site
                continue
            for _line in open(os.path.join(_sp, _f)):
                _line = _line.strip()
                if not _line or _line.startswith("#"):
                    continue
                if _line.startswith(("import ", "import\t")):
                    exec(_line)
                else:
                    _p = os.path.join(_sp, _line)
                    if os.path.isdir(_p) and _p not in sys.path:
                        sys.path.append(_p)
        except Exception:
            pass
