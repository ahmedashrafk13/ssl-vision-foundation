"""Resumable experiment grid. Safe to re-run any number of times: finished runs are skipped
(pre-training: backbone.pt exists; fine-tunes: tag already in results/results.jsonl) and an
interrupted run resumes from its last saved epoch.

  python scripts/run_grid.py            # full grid (sized for one Colab T4, ~25-30 GPU hours total)
  python scripts/run_grid.py --smoke    # few-step end-to-end check of every stage (~5 min)
  python scripts/run_grid.py --shard 2/3  # this machine's third of the grid (several Colab accounts at once)

Sharding: every account runs the same notebook with its own SHARD secret (1/3, 2/3, 3/3). The grid is split into
fixed, cost-balanced shares (the split never changes as runs finish, so accounts never swap work), each account
appends to its own results/results.s<i>.jsonl (Drive has no safe concurrent append), and a running job leaves a
claim file in results/claims/ so no other session -- e.g. a leftover unsharded one -- trains the same run.
"""
import argparse, atexit, json, os, subprocess, sys, threading, time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from svf.results import load_results  # noqa: E402
PY = sys.executable
IMG = 96
LOGS = ROOT / "logs" / "grid"  # on Colab logs/ is a symlink into Drive, so these survive a disconnect
FAILED = []  # (name, exit code, log path, last lines)
STRICT = False  # smoke: stop at the first failure
SMOKE_STAGE_TIMEOUT = 20 * 60  # seconds


def done_tags():
    """Finished fine-tunes across every account (results.jsonl, results.local.jsonl, results.s<i>.jsonl);
    smoke rows and pre-fix detection rows do not count, so those runs are trained (again)."""
    return set(load_results(ROOT / "results"))


# ---------- running several Colab accounts at once ----------
CLAIMS = ROOT / "results" / "claims"
CLAIM_STALE = 20 * 60   # a claim not refreshed for 20 min belongs to a session that died
CLAIM_BEAT = 5 * 60
OWNER = "all"           # this session's name in claim files: its shard ("2/3"), so a restarted account resumes its own


def cost(j):
    """Rough relative GPU time of one job, only used to balance the shards (labelled train-set size x epochs)."""
    if j["kind"] == "pretrain":
        return 84_000 * j["ep"]  # unlabelled pool: ImageNet-100 subset 30k + CIFAR 50k + MVTec 4k
    n = {"cls": 50_000, "seg": 1_200, "det": 1_440}[j["task"]] * j["frac"]
    f = (2 if j["bb"] == "vit_tiny" else 1) * (0.4 if j["mode"] == "probe" else 1) * (1.5 if j.get("head") else 1)
    return n * j["ep"] * f


def split(units, n):
    """Longest-job-first onto the least-loaded shard. Deterministic, and computed from the FULL grid (finished
    runs included), so every account derives the same split no matter what has finished."""
    loads, out = [0.0] * n, [[] for _ in range(n)]
    for key, c in sorted(((k, c) for k, c in units.items()), key=lambda kc: (-kc[1], kc[0])):
        i = min(range(n), key=lambda i: (loads[i], i))
        loads[i] += c
        out[i].append(key)
    return [set(o) for o in out], loads


def claimed_elsewhere(tag):
    p = CLAIMS / f"{tag}.json"
    try:
        c = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    return c["owner"] if c["owner"] != OWNER and time.time() - c["t"] < CLAIM_STALE else None


def claim(tag):
    """Mark tag as being trained here, refreshed every few minutes until the returned release() is called."""
    CLAIMS.mkdir(parents=True, exist_ok=True)
    p, stop = CLAIMS / f"{tag}.json", threading.Event()

    def beat():
        while True:
            try:
                p.write_text(json.dumps({"owner": OWNER, "t": time.time()}))
            except OSError:
                pass
            if stop.wait(CLAIM_BEAT):
                return
    t = threading.Thread(target=beat, daemon=True)
    t.start()

    def release():
        stop.set()
        t.join()  # a heartbeat landing after the delete would leave a claim behind and block the run elsewhere
        p.unlink(missing_ok=True)
    return release


def run(cmd, name, retries=1):
    """Run one stage, teeing its output to logs/grid/<name>.log. A failed stage is retried once (it resumes
    from its last epoch, which clears transient Drive / CUDA hiccups); if it fails again it is recorded and
    the grid moves on to independent stages instead of throwing away the rest of the session."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{name}.log"
    for attempt in range(retries + 1):
        print("\n>>>", " ".join(cmd), f"(retry {attempt})" if attempt else "", flush=True)
        tail = deque(maxlen=40)
        t0 = time.monotonic()
        with log.open("a", encoding="utf-8", buffering=1) as f:
            f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} attempt {attempt + 1}: {' '.join(cmd)}\n")
            p = subprocess.Popen([PY, "-u", *cmd], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, errors="replace", bufsize=1)
            # smoke stages take seconds to a few minutes: one that runs 20 min is hung, so kill it and say so
            # instead of silently burning the Colab session (full-grid stages legitimately run for hours)
            watchdog = threading.Timer(SMOKE_STAGE_TIMEOUT, p.kill) if STRICT else None
            if watchdog:
                watchdog.start()
            for line in p.stdout:
                sys.stdout.write(line); f.write(line); tail.append(line)
            rc = p.wait()
            if watchdog:
                watchdog.cancel()
                if rc and time.monotonic() - t0 >= SMOKE_STAGE_TIMEOUT - 1:
                    tail.append(f"\n[run_grid] killed: stage exceeded the {SMOKE_STAGE_TIMEOUT // 60} min smoke limit (hung)\n")
        if rc == 0:
            return True
        print(f"\n!!! {name} FAILED (exit {rc}). Last lines:\n" + "".join(tail), flush=True)
        if STRICT:
            sys.exit(f"stage {name} failed; full log: {log}")
    FAILED.append((name, rc, log, "".join(list(tail)[-15:])))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", default="2")
    ap.add_argument("--only", default="", help="comma list of stages: pretrain,ablation,finetune,export,plots")
    ap.add_argument("--shard", default=os.environ.get("SVF_SHARD", ""),
                    help="i/N: run only share i of N (one per Colab account); empty or 'all' = everything")
    a = ap.parse_args()
    shard = None
    if a.shard.strip() and a.shard.strip().lower() != "all":
        try:
            i, n = (int(x) for x in a.shard.strip().split("/"))
            assert 1 <= i <= n
        except (ValueError, AssertionError):
            sys.exit(f"--shard / SHARD secret must look like 2/3 (this is share 2 of 3), got {a.shard!r}")
        shard = (i, n)
    global OWNER
    OWNER = f"{shard[0]}/{shard[1]}" if shard else "all"
    stages = set(a.only.split(",")) if a.only else {"pretrain", "ablation", "finetune", "export", "plots"}
    sm = a.smoke
    if sm:
        shard, OWNER = None, "smoke"
    # smoke rows go to their own files: a smoke session killed mid-way (Colab disconnect, SIGKILL) used to leave
    # its rows in results.jsonl, because the old snapshot/restore only ran at a clean exit
    os.environ["SVF_RESULTS"] = ("results/smoke.jsonl" if sm else
                                 f"results/results.s{shard[0]}.jsonl" if shard else "results/results.jsonl")
    os.environ["SVF_EXPORT"] = "results/smoke_export.jsonl" if sm else "results/export.jsonl"
    global STRICT
    STRICT = sm
    pre = ["--max-steps", "3", "--bs", "32"] if sm else []
    ft = ["--max-steps", "3", "--epochs", "1", "--bs", "8"] if sm else []  # small batch: smoke fits a 4 GB GPU
    W = ["--workers", a.workers]
    sfx = "_smoke" if sm else ""
    if sm:  # smoke runs stay local: never push to, or resume from, the Hugging Face Hub
        os.environ["HF_PUSH"], os.environ["HF_TOKEN"], os.environ["HF_REPO"] = "0", "", ""
    elif os.environ.get("HF_PUSH") == "1" and os.environ.get("HF_TOKEN"):
        print(f"Hugging Face backup: ON -> {os.environ.get('HF_REPO')}", flush=True)
    else:
        print("Hugging Face backup: OFF -- this Colab account has no HF_TOKEN secret (or Notebook access is off). "
              "Checkpoints still save to Drive.", flush=True)
    def restore():
        for f in ("results/smoke.jsonl", "results/smoke_export.jsonl"):
            (ROOT / f).unlink(missing_ok=True)
    if sm:
        restore()  # leftovers of an earlier killed smoke run
        atexit.register(restore)

    # ---------- the whole grid as one job list (execution order) ----------
    # 1) self-supervised pre-training (unlabelled ImageNet-100 subset + CIFAR + MVTec), 2) downstream: identical
    # heads per task, 4 backbones. Each job belongs to a "unit" that is never split across shards: a mask-ratio
    # ablation's pre-training and its probe share one, so the probe never waits on another account.
    SIM, MAE = f"simclr_resnet18_{IMG}{sfx}", f"mae_vit_tiny_{IMG}_m75{sfx}"
    pep = 1 if sm else 100
    plan = [(SIM, pep, ["--method", "simclr", "--backbone", "resnet18", "--epochs", str(pep), "--bs", "256"]),
            (MAE, pep, ["--method", "mae", "--backbone", "vit_tiny", "--epochs", str(pep), "--bs", "256"])]
    abl = [] if sm else [(f"mae_vit_tiny_{IMG}_m{int(m * 100)}_e30", 30,
                          ["--method", "mae", "--backbone", "vit_tiny", "--epochs", "30", "--bs", "256",
                           "--mask-ratio", str(m)]) for m in (0.5, 0.75, 0.9)]
    jobs = [dict(kind="pretrain", tag=tag, unit=tag, ep=ep, args=args)
            for tag, ep, args in plan * ("pretrain" in stages) + abl * ("ablation" in stages)]
    ft_jobs = []
    for tag, _, _ in abl * ("ablation" in stages):  # mask-ratio ablation: linear probe on CIFAR-10
        ft_jobs.append(dict(task="cls", mode="probe", bb="vit_tiny", ck=f"{tag}/backbone.pt", src=tag, frac=1.0,
                            ep=30, unit=tag))
    specs = [("resnet18", f"{SIM}/backbone.pt", SIM), ("vit_tiny", f"{MAE}/backbone.pt", MAE),
             ("sup_resnet18", None, "supervised"), ("resnet18", None, "scratch")]
    if "finetune" in stages:
        for bb, ck, src in specs:
            if src != "scratch":  # probing a random network is meaningless
                ft_jobs += [dict(task="cls", mode="probe", bb=bb, ck=ck, src=src, frac=1.0, ep=30),
                            dict(task="seg", mode="probe", bb=bb, ck=ck, src=src, frac=1.0, ep=40)]
            for frac in (0.01, 0.1, 1.0):  # data efficiency on CIFAR-10 (500 / 5k / 50k labels)
                ft_jobs.append(dict(task="cls", mode="full", bb=bb, ck=ck, src=src, frac=frac,
                                    ep={0.01: 100, 0.1: 40, 1.0: 15}[frac]))
            for frac in (0.1, 0.25, 1.0):  # data efficiency on MVTec defect segmentation
                ft_jobs.append(dict(task="seg", mode="full", bb=bb, ck=ck, src=src, frac=frac,
                                    ep={0.1: 120, 0.25: 80, 1.0: 40}[frac]))
            ft_jobs.append(dict(task="det", mode="full", bb=bb, ck=ck, src=src, frac=1.0, ep=60))
            if bb != "vit_tiny":  # DETR on every backbone, so one detection head is literally shared
                ft_jobs.append(dict(task="det", mode="full", bb=bb, ck=ck, src=src, frac=1.0, ep=100, head="detr"))
    for j in ft_jobs:
        head = j.get("head")
        j["kind"] = "finetune"
        j["tag"] = f"{j['task']}_{j['mode']}_{j['bb']}_{j['src']}" + (f"_{head}" if head else "") + f"_f{j['frac']}{sfx}"
        j.setdefault("unit", j["tag"])
    jobs += ft_jobs

    all_tags = {j["tag"] for j in jobs if j["kind"] == "finetune"}
    if shard:
        # the two main pre-trainings come first (every fine-tune needs them, and they are done before anyone shards)
        # so they stay with account 1 and out of the balancing: otherwise the share that "got" them is credited
        # with ~40% of the grid it will never actually spend
        main = {SIM, MAE}
        units = {}
        for j in jobs:
            if j["unit"] not in main:
                units[j["unit"]] = units.get(j["unit"], 0.0) + cost(j)
        shares, loads = split(units, shard[1])
        mine = shares[shard[0] - 1] | (main if shard[0] == 1 else set())
        print(f"SHARD {shard[0]}/{shard[1]}: {sum(j['unit'] in mine for j in jobs)} of {len(jobs)} runs, "
              f"~{100 * loads[shard[0] - 1] / sum(loads):.0f}% of the grid's GPU time "
              f"(results -> {os.environ['SVF_RESULTS']})", flush=True)
        jobs = [j for j in jobs if j["unit"] in mine]

    for j in jobs:
        tag = j["tag"]
        if j["kind"] == "pretrain":
            if (ROOT / "checkpoints" / tag / "backbone.pt").exists():
                print(f"skip pretrain {tag} (done)")
                continue
            cmd, name = ["scripts/pretrain.py", *j["args"], "--img", str(IMG), "--out", tag, "--save-every", "5",
                         *W, *pre], f"pretrain_{tag}"
        else:
            if tag in done_tags():  # re-read every time: other accounts finish runs while this one works
                print(f"skip {tag} (done)")
                continue
            if j["ck"] and not (ROOT / "checkpoints" / j["ck"]).exists():
                print(f"skip {tag} (waiting for pre-trained backbone {j['ck']})")
                continue
            cmd = ["scripts/finetune.py", "--task", j["task"], "--mode", j["mode"], "--backbone", j["bb"],
                   "--img", str(IMG), "--label-frac", str(j["frac"]), "--epochs", str(j["ep"]), "--tag", tag, *W]
            if j["ck"]:
                cmd += ["--ckpt", j["ck"]]
            if j.get("head"):
                cmd += ["--det-head", j["head"]]
            if j["task"] == "cls":
                # ViT-Tiny at patch 4 = 576 tokens: batch 64 keeps a full fine-tune well inside a 16 GB T4
                cmd += ["--bs", "64" if j["bb"] == "vit_tiny" and j["mode"] == "full" else "128",
                        "--lr", "3e-4" if j["mode"] == "full" else "1e-3"]
            else:
                cmd += ["--bs", "16"]
            cmd, name = cmd + ft, tag
        if sm:
            run(cmd, name)
            continue
        who = claimed_elsewhere(tag)
        if who:
            print(f"skip {tag} (being trained right now by session {who!r})")
            continue
        release = claim(tag)
        try:
            run(cmd, name)
        finally:
            release()

    # ---------- 3) deployment benchmark ----------
    if "export" in stages and (shard is None or shard[0] == 1):  # 3 quick runs: account 1 does them
        ex = ROOT / os.environ["SVF_EXPORT"]
        have = {json.loads(l)["backbone"] for l in ex.read_text().splitlines() if l.strip()} if ex.exists() else set()
        for bb, ck, src in specs[:3]:
            if bb not in have or sm:
                if ck and not (ROOT / "checkpoints" / ck).exists():
                    print(f"skip export {bb} (waiting for {ck})")
                    continue
                run(["scripts/export_bench.py", "--backbone", bb, "--img", str(IMG), *(["--ckpt", ck] if ck else [])],
                    f"export_{bb}{sfx}")

    if sm:
        print("\nSMOKE TEST PASSED")
        return
    if "plots" in stages and done_tags():
        run(["scripts/plot_results.py"], "plots", retries=0)  # partial tables are still useful mid-grid
    if FAILED:
        print("\n" + "=" * 70 + f"\n{len(FAILED)} stage(s) FAILED twice; everything else that could run has run.")
        for name, rc, log, tail in FAILED:
            print(f"\n--- {name} (exit {rc}) full log: {log}\n{tail}")
        print("Run all again to retry them (they resume from their last saved epoch).")
        sys.exit(1)
    if shard:
        left = sorted(j for j in all_tags if j not in done_tags())
        print(f"\nSHARD {shard[0]}/{shard[1]} COMPLETE." + (
            f" {len(left)} run(s) still going or waiting on other accounts, e.g. {', '.join(left[:5])}" if left
            else " Every account is done: GRID COMPLETE"))
        return
    print("\nGRID COMPLETE")


if __name__ == "__main__":
    main()
