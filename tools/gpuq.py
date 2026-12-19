#!/usr/bin/env python3
"""Minimal file-based job queue for a shared multi-GPU box.

  gpuq.py submit NAME [--gpu-mem MB] [--cpu] [--after a,b] [--prio N] -- CMD ...
  gpuq.py runner            # run inside tmux; launches jobs when resources allow
  gpuq.py status

Jobs are detached (own session) and write their exit code to queue/rc/NAME.rc, so
they survive runner restarts and SSH disconnects. A GPU job is placed on the GPU
with the most free memory once that free memory exceeds its request (+ headroom).
"""
import json, os, subprocess, sys, time, shlex, glob, signal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = os.path.join(ROOT, "queue")
D = {k: os.path.join(Q, k) for k in ["pending", "running", "done", "failed", "logs", "rc"]}
HEADROOM_MB = 3000
MAX_PER_GPU = 3
MAX_CPU_JOBS = 12


def gpu_free():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    res = []
    for line in out.strip().splitlines():
        i, used, tot, util = [int(x) for x in line.split(",")]
        res.append(dict(index=i, free=tot - used, util=util))
    return res


def load(path):
    with open(path) as f:
        return json.load(f)


def save(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def submit(args):
    name = args[0]
    opts, cmd = args[1:args.index("--")], args[args.index("--") + 1:]
    job = dict(name=name, gpu_mem=0, cpu=False, after=[], prio=0, cmd=cmd, cwd=os.getcwd(),
               submitted=time.time())
    i = 0
    while i < len(opts):
        o = opts[i]
        if o == "--gpu-mem":
            job["gpu_mem"] = int(opts[i + 1]); i += 2
        elif o == "--cpu":
            job["cpu"] = True; i += 1
        elif o == "--after":
            job["after"] = [a for a in opts[i + 1].split(",") if a]; i += 2
        elif o == "--prio":
            job["prio"] = int(opts[i + 1]); i += 2
        else:
            raise SystemExit(f"unknown option {o}")
    for k in ["pending", "running"]:
        if os.path.exists(os.path.join(D[k], name + ".json")):
            raise SystemExit(f"job {name} already {k}")
    for k in ["done", "failed"]:
        p = os.path.join(D[k], name + ".json")
        if os.path.exists(p):
            os.remove(p)
    rc = os.path.join(D["rc"], name + ".rc")
    if os.path.exists(rc):
        os.remove(rc)
    save(job, os.path.join(D["pending"], name + ".json"))
    print(f"submitted {name}")


def alive(job):
    """True if the job's wrapper process still exists (and is this job, guarding PID reuse)."""
    pid = job.get("pid")
    if pid is None:
        return False
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return job["name"].encode() in f.read()
    except OSError:
        return False


def launch(job, gpu):
    log = os.path.join(D["logs"], job["name"] + ".log")
    rc = os.path.join(D["rc"], job["name"] + ".rc")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = ROOT + ":" + env.get("PYTHONPATH", "")
    # bound BLAS/OpenMP threads: one per CPU job (many run concurrently), a few for GPU jobs' host-side math
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env.setdefault(k, "1" if gpu is None else "4")
    inner = " ".join(shlex.quote(c) for c in job["cmd"])
    if gpu is None:  # CPU analyses yield to GPU-job data loaders
        inner = f"nice -n 15 {inner}"
    wrapped = f"{inner}; echo $? > {shlex.quote(rc)}"
    with open(log, "a") as lf:
        lf.write(f"=== {time.ctime()} launch gpu={gpu} cmd={inner}\n")
        lf.flush()
        p = subprocess.Popen(["bash", "-c", wrapped], cwd=job["cwd"], env=env, stdout=lf,
                             stderr=subprocess.STDOUT, start_new_session=True)
    job.update(pid=p.pid, gpu=gpu, started=time.time())
    return job


def runner():
    print("gpuq runner started", time.ctime(), flush=True)
    last_launch = {}
    while True:
        # reap
        for p in glob.glob(os.path.join(D["running"], "*.json")):
            job = load(p)
            rc = os.path.join(D["rc"], job["name"] + ".rc")
            if not os.path.exists(rc) and not alive(job):
                # process vanished without an exit code (external kill): requeue; jobs auto-resume
                job["lost"] = job.get("lost", 0) + 1
                for k in ("pid", "gpu", "started"):
                    job.pop(k, None)
                dest = "pending" if job["lost"] <= 30 else "failed"
                if dest == "failed":
                    job["rc"] = -998
                save(job, os.path.join(D[dest], job["name"] + ".json"))
                os.remove(p)
                print(f"{time.ctime()} {job['name']} lost -> {dest} (lost count {job['lost']})", flush=True)
                continue
            if os.path.exists(rc):
                try:
                    code = int(open(rc).read().strip() or "1")
                except ValueError:
                    code = 1
                job.update(rc=code, finished=time.time())
                dest = "done" if code == 0 else "failed"
                save(job, os.path.join(D[dest], job["name"] + ".json"))
                os.remove(p)
                print(f"{time.ctime()} {job['name']} -> {dest} (rc={code}, "
                      f"{(job['finished'] - job['started']) / 60:.1f} min)", flush=True)
        running = [load(p) for p in glob.glob(os.path.join(D["running"], "*.json"))]
        done = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(D["done"], "*.json"))}
        failed = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(D["failed"], "*.json"))}
        pend = sorted((load(p) for p in glob.glob(os.path.join(D["pending"], "*.json"))),
                      key=lambda j: (-j["prio"], j["submitted"]))
        gpus = None
        hz = os.path.join(Q, "hold.txt")
        hold = [h for h in (open(hz).read().split() if os.path.exists(hz) else []) if h]
        for job in pend:
            if any(job["name"].startswith(h) for h in hold):
                continue
            if any(a in failed for a in job["after"]):
                job["rc"] = -999
                save(job, os.path.join(D["failed"], job["name"] + ".json"))
                os.remove(os.path.join(D["pending"], job["name"] + ".json"))
                print(f"{time.ctime()} {job['name']} cancelled (dependency failed)", flush=True)
                continue
            if not all(a in done for a in job["after"]):
                continue
            if job["cpu"] or job["gpu_mem"] == 0:
                mz = os.path.join(Q, "max_cpu.txt")  # live override of the CPU-job cap
                cap = int(open(mz).read().strip()) if os.path.exists(mz) else MAX_CPU_JOBS
                if sum(1 for r in running if r.get("gpu") is None) >= cap:
                    continue
                gpu = None
            else:
                if gpus is None:
                    gpus = gpu_free()
                # memory freshly claimed by our just-launched jobs may not show yet
                cands = []
                pz = os.path.join(Q, "paused.txt")
                paused = set(open(pz).read().split()) if os.path.exists(pz) else set()
                for g in gpus:
                    ours = [r for r in running if r.get("gpu") == g["index"] and r["name"] not in paused]
                    recent = sum(r["gpu_mem"] for r in ours if time.time() - r["started"] < 90)
                    free = g["free"] - recent
                    if len(ours) < MAX_PER_GPU and free >= job["gpu_mem"] + HEADROOM_MB:
                        cands.append((free - 200 * g["util"], g["index"]))
                if not cands:
                    continue
                gpu = max(cands)[1]
            job = launch(job, gpu)
            save(job, os.path.join(D["running"], job["name"] + ".json"))
            os.remove(os.path.join(D["pending"], job["name"] + ".json"))
            running.append(job)
            print(f"{time.ctime()} launched {job['name']} on gpu={gpu} pid={job['pid']}", flush=True)
        time.sleep(20)


def status():
    for k in ["running", "pending", "failed", "done"]:
        jobs = sorted((load(p) for p in glob.glob(os.path.join(D[k], "*.json"))),
                      key=lambda j: j.get("started", j["submitted"]))
        if k == "done":
            jobs = jobs[-10:]
        print(f"[{k}] {len(jobs)}")
        for j in jobs:
            extra = ""
            if "started" in j:
                end = j.get("finished", time.time())
                extra = f" gpu={j.get('gpu')} {(end - j['started']) / 60:.1f}min"
            if "rc" in j:
                extra += f" rc={j['rc']}"
            if k == "pending" and j["after"]:
                extra += f" after={','.join(j['after'])}"
            print(f"  {j['name']}{extra}")
    print("GPUs:", gpu_free())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "submit":
        submit(sys.argv[2:])
    elif cmd == "runner":
        runner()
    elif cmd == "status":
        status()
    elif cmd == "kill":
        p = os.path.join(D["running"], sys.argv[2] + ".json")
        j = load(p)
        try:
            os.killpg(j["pid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
        rc = os.path.join(D["rc"], j["name"] + ".rc")
        if not os.path.exists(rc):
            open(rc, "w").write("143")
        print("killed", j["name"])
