r"""
list_project.py  -  put in  src/        READ-ONLY: only prints a listing, deletes nothing.

Run (from C:\CAPSTONE_PROJECT):    python src\list_project.py
It prints every folder with its size and lists the files inside it (big folders are summarised), skips the
virtual environments, and saves the same text to outputs\project_listing.txt . Send me that text.
"""
import os
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
SKIP = {"venv", "venv_privacy", "dp_venv", ".venv", "env", ".git", "__pycache__"}
lines = []
def out(s=""):
    print(s); lines.append(s)
def mb(b): return f"{b / 1024 ** 2:9.1f} MB"

def folder_stats(p):
    n = tot = 0
    for d, dirs, files in os.walk(p):
        dirs[:] = [x for x in dirs if x not in SKIP]
        for f in files:
            n += 1
            try: tot += (Path(d) / f).stat().st_size
            except OSError: pass
    return n, tot

out(f"PROJECT: {ROOT}\n")
out("TOP LEVEL")
for e in sorted(ROOT.iterdir()):
    if e.name in SKIP:
        out(f"  {e.name:34s} [virtual environment / cache: not listed]"); continue
    if e.is_file():
        out(f"  {e.name:34s} {mb(e.stat().st_size)}")
    else:
        n, t = folder_stats(e); out(f"  {e.name + chr(92):34s} {mb(t)}   {n} files")

out("\nDETAIL (folders with 30 files or fewer are listed in full; bigger ones are summarised)")
for d, dirs, files in os.walk(ROOT):
    dirs[:] = sorted(x for x in dirs if x not in SKIP)
    rel = Path(d).relative_to(ROOT)
    if rel == Path("."):
        continue
    files = sorted(files)
    tot = sum((Path(d) / f).stat().st_size for f in files if (Path(d) / f).exists())
    out(f"\n[{rel}]  {len(files)} files here, {mb(tot)}")
    if len(files) <= 30:
        for f in files:
            out(f"    {f:60s} {mb((Path(d) / f).stat().st_size)}")
    else:
        ext = Counter(Path(f).suffix.lower() or "(none)" for f in files)
        out("    types: " + ", ".join(f"{k} x{v}" for k, v in ext.most_common(8)))
        for f in sorted(files, key=lambda f: -(Path(d) / f).stat().st_size)[:5]:
            out(f"    largest: {f:50s} {mb((Path(d) / f).stat().st_size)}")

(ROOT / "outputs").mkdir(exist_ok=True)
(ROOT / "outputs" / "project_listing.txt").write_text("\n".join(lines), encoding="utf-8")
print("\nsaved outputs\\project_listing.txt")