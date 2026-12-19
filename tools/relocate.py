"""Point the code at this checkout.

The experiments ran in a container where the project lived at /root/sate, and the scripts
use that absolute path. The code is kept exactly as it ran (the compute-version hash in
evirest/provenance.py covers it), so instead of editing paths by hand, run:

    python tools/relocate.py            # rewrite /root/sate -> this repository's path
    python tools/relocate.py --undo     # restore /root/sate

Only *.py and *.sh files under evirest/, scripts/, tools/ and paper/ are touched.
"""
import argparse
import pathlib

OLD = "/root/sate"
HERE = pathlib.Path(__file__).resolve().parents[1]
NEW = HERE.as_posix()

ap = argparse.ArgumentParser()
ap.add_argument("--undo", action="store_true", help="restore the original /root/sate paths")
a = ap.parse_args()
src, dst = (NEW, OLD) if a.undo else (OLD, NEW)

n = 0
for sub in ("evirest", "scripts", "tools", "paper"):
    for p in (HERE / sub).rglob("*"):
        if p.suffix not in (".py", ".sh") or p.name == "relocate.py":
            continue
        t = p.read_text(encoding="utf-8")
        if src in t:
            p.write_text(t.replace(src, dst), encoding="utf-8", newline="\n")
            n += 1
print(f"rewrote {n} files: {src} -> {dst}")
