"""Result provenance: content hashes of the code and checkpoints behind every stored artifact.

code_version = hash of the computational modules of the package (analysis-only modules excluded); every training
run and evaluation dump records it with per-file hashes, so a table can be traced to one code version.
"""
import glob, hashlib, json, os, platform, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sha(path, n=12):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def code_files():
    fs = sorted(glob.glob(os.path.join(ROOT, "evirest", "**", "*.py"), recursive=True))
    return [f for f in fs if "__pycache__" not in f]


# analysis-only modules: changing them cannot change any trained head or stored dump
NON_COMPUTE = ("evirest/evaluation/", "evirest/provenance.py")


def compute_version(files):
    """Hash over the computational modules (data, models, evidence, pipeline, config, baselines) only."""
    comp = {k: v for k, v in files.items() if not k.startswith(NON_COMPUTE)}
    return hashlib.sha256(json.dumps(comp, sort_keys=True).encode()).hexdigest()[:12]


def code_version():
    """(computational code version, per-file hashes of all evirest/**/*.py). Scripts are hashed per artifact."""
    files = {os.path.relpath(f, ROOT): _sha(f) for f in code_files()}
    return compute_version(files), files


def record(out_dir, tag, script, args, checkpoints=()):
    """Write runs/<run>/provenance_<tag>.json: code version, script hash, args, checkpoint hashes, env."""
    import torch
    ver, files = code_version()
    rec = dict(tag=tag, time=time.strftime("%Y-%m-%d %H:%M:%S"), code_version=ver, code_files=files,
               script=os.path.relpath(script, ROOT), script_sha=_sha(script), argv=sys.argv, args=args,
               checkpoints={os.path.relpath(c, ROOT): _sha(c) for c in checkpoints if os.path.exists(c)},
               env={k: v for k, v in os.environ.items() if k.startswith("EVIREST_")},
               torch=torch.__version__, python=platform.python_version(), host=platform.node())
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"provenance_{tag}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    return ver


# ---------------------------------------------------------------- analysis-output lineage (review round 3)
def file_sha(path, n=16):
    """Full-content sha256 (first n hex), cached next to the file in <path>.sha256 keyed by size and mtime."""
    st = os.stat(path)
    key = f"{st.st_size}:{st.st_mtime_ns}"
    cache = path + ".sha256"
    try:
        k, h = open(cache).read().split()
        if k == key:
            return h[:n]
    except (OSError, ValueError):
        pass
    h = _sha(path, 64)
    try:
        with open(cache, "w") as f:
            f.write(f"{key} {h}")
    except OSError:
        pass
    return h[:n]


def analysis_version():
    """Hash of the analysis-only package modules (evirest/evaluation, provenance.py)."""
    files = {os.path.relpath(f, ROOT): _sha(f) for f in code_files()}
    ana = {k: v for k, v in files.items() if k.startswith(NON_COMPUTE)}
    return hashlib.sha256(json.dumps(ana, sort_keys=True).encode()).hexdigest()[:12], ana


BIG_DATA = 1 << 30  # inputs under data/ larger than this are identified by size + mtime (no content hash)


def _input_record(path, opened_stat=None):
    rel = os.path.relpath(path, ROOT)
    st = os.stat(path)
    big = rel.startswith("data" + os.sep) and st.st_size > BIG_DATA
    rec = dict(path=rel, sha=None if big else file_sha(path), size=st.st_size, mtime_ns=st.st_mtime_ns)
    if opened_stat is not None:  # identity when first opened vs at exit
        rec["changed_during_run"] = (st.st_size, st.st_mtime_ns) != tuple(opened_stat)
    d, b = os.path.split(path)
    if b.startswith("dump_") and b.endswith(".npz"):  # dumps carry their own provenance record
        pr = os.path.join(d, "provenance_" + b[5:-4] + ".json")
        if os.path.exists(pr):
            p = json.load(open(pr))
            rec.update(code_version=p.get("code_version"), producer=p.get("script"), producer_sha=p.get("script_sha"))
    elif os.path.exists(path + ".prov.json"):
        p = json.load(open(path + ".prov.json"))
        rec.update(code_version=p.get("compute_version"), producer=p.get("script"), producer_sha=p.get("script_sha"))
    return rec


_TRACK = None


def track():
    """Call once at the start of an analysis script. Every file the process opens through Python's open() under runs/,
    paper/ and data/ is recorded (size and mtime at first open); at exit each written output gets a sidecar
    <output>.prov.json with the script hash, argv, analysis- and compute-code versions, the exit status, and the content
    hashes (data/ files > 1 GB: size + mtime), producers and changed-during-run flags of every input read. Reads that
    bypass Python's open() (native libraries, worker processes) are not seen."""
    global _TRACK
    if _TRACK is not None:
        return
    import atexit, builtins, io, sys as _sys
    _TRACK = dict(read={}, write=set(), argv=list(_sys.argv), script=os.path.abspath(_sys.argv[0]),
                  t0=time.strftime("%Y-%m-%d %H:%M:%S"), status="ok")
    roots = tuple(os.path.join(ROOT, r) + os.sep for r in ("runs", "paper", "data"))
    hook = _sys.excepthook

    def excepthook(t, v, tb):  # an uncaught exception marks every sidecar of this process as failed
        _TRACK["status"] = f"error: {t.__name__}"
        hook(t, v, tb)
    _sys.excepthook = excepthook
    orig = builtins.open

    def topen(file, mode="r", *args, **kw):
        try:
            p = os.path.abspath(os.fspath(file))
            if p.startswith(roots) and not p.endswith((".sha256", ".prov.json")):
                if any(c in mode for c in "wax+"):
                    _TRACK["write"].add(p)
                elif p not in _TRACK["read"] and os.path.isfile(p):
                    st = os.stat(p)
                    _TRACK["read"][p] = (st.st_size, st.st_mtime_ns)
        except TypeError:
            pass
        return orig(file, mode, *args, **kw)
    builtins.open = topen
    io.open = topen

    def finish():
        builtins.open, io.open = orig, orig
        outs = sorted(p for p in _TRACK["write"] if os.path.exists(p))
        ins = sorted(p for p in set(_TRACK["read"]) - _TRACK["write"] if os.path.isfile(p))
        if not outs:
            return
        cver, _ = code_version()
        aver, afiles = analysis_version()
        rec = dict(script=os.path.relpath(_TRACK["script"], ROOT), script_sha=_sha(_TRACK["script"]), argv=_TRACK["argv"],
                   started=_TRACK["t0"], finished=time.strftime("%Y-%m-%d %H:%M:%S"), status=_TRACK["status"],
                   compute_version=cver,
                   analysis_version=aver, analysis_files=afiles,
                   env={k: v for k, v in os.environ.items() if k.startswith("EVIREST_")},
                   inputs=[_input_record(p, _TRACK["read"][p]) for p in ins])
        for p in outs:
            with orig(p + ".prov.json", "w") as f:
                json.dump(dict(output=os.path.relpath(p, ROOT), output_sha=file_sha(p), **rec), f, indent=1)
    atexit.register(finish)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "hash":  # pre-compute content hashes (cached) of the given files
        for f in sys.argv[2:]:
            print(file_sha(f), f, flush=True)
    else:
        print(code_version()[0])
