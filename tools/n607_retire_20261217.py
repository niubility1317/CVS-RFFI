"""One-time N607 cleanup. Run from the project root, with the dated evidence directory."""
from pathlib import Path
import hashlib
import json
import os
import re
import stat
import sys
import zipfile

ROOT = Path("/home/szu2070436088/2510044040/CV-SincNet")
AUDIT = ROOT / "local_artifacts/cleanup_20261217"
RUNS = ["20261023-phase1-practical-residual-control-r03",
        "20261024-phase1-PAMF-REPL-completion-m201-r01",
        "20261027-phase1-pamf-paper-completion-m119-r03"]
CACHE = ROOT / "runs" / RUNS[0] / "augmentation_cache"
ZIP = AUDIT / "augmentation_metadata.zip"
CUTOFF = 1796083200  # 2026-12-01 UTC


def check(ok, detail):
    if not ok:
        raise RuntimeError(str(detail))


def info(p):
    s = p.lstat()
    check(p.is_relative_to(ROOT) and p.resolve() == p and stat.S_ISREG(s.st_mode)
          and s.st_uid == os.getuid() and s.st_nlink == 1 and s.st_mtime < CUTOFF
          and s.st_dev == ROOT.stat().st_dev, p)
    return [s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_blocks * 512]


def idle(names):
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid != os.getuid() or int(proc.name) == os.getpid():
                continue
            cmd = (proc / "cmdline").read_bytes().decode(errors="replace")
            if not cmd:
                continue
            # Session services restrict /proc reads. All workloads still get full checks.
            if cmd.rstrip("\0") in ("/usr/lib/systemd/systemd\0--user", "(sd-pam)") or cmd.startswith("sshd: "):
                continue
            refs = [cmd, os.readlink(proc / "cwd")]
            for fd in (proc / "fd").iterdir():
                try:
                    refs.append(os.readlink(fd))
                except FileNotFoundError:
                    continue
            refs.append((proc / "maps").read_text(errors="replace"))
            for name in names:
                check(not any(name in ref for ref in refs), (proc, name))
        except (FileNotFoundError, ProcessLookupError):
            continue


def cache_plan():
    check((CACHE / "stop").is_file() and CACHE.resolve() == CACHE, CACHE)
    plan = {}
    for marker in sorted(CACHE.glob("*/*/complete.json")):
        d = marker.parent
        key = d.parent.name + "__" + d.name
        check(re.fullmatch(r"[\w-]+__stage[12]-epoch\d+-p\d+", key), key)
        request = CACHE / "requests" / (key + ".json")
        done = request.with_suffix(".done")
        files = [request, done, marker, d / "scene.npy", d / "ids.npy", d / "x.npy"]
        check(set(d.iterdir()) == set(files[2:]), d)
        for f in files:
            plan[str(f.relative_to(CACHE))] = info(f)
        meta = json.loads(marker.read_bytes())
        r = json.loads(request.read_bytes())
        check(meta["status"] == "L_AUGMENTATION_READY" and meta["request"] == r
              and r["protocol_id"] == d.parent.name and r["cache_root"] == str(CACHE)
              and meta["target_reads"] == 0 and done.read_text().strip() == "ready", marker)
        src = Path(r["source_cache"])
        for f in [src / "L_s_x.npy", src / "L_s_metadata.npz", Path(r["source_contract"])]:
            check(f.is_file() and f.resolve().is_relative_to(ROOT), f)
    check(len(plan) == 3811 * 6, len(plan))
    return plan


def weights():
    for run in RUNS:
        for p in sorted((ROOT / "runs" / run / "F").glob("*/source/segment50/final_ssdg.pth")):
            keep = p.parents[1] / p.name
            if not keep.is_file() or p.samefile(keep):
                continue
            a, b = info(p), info(keep)
            status = json.loads((keep.parent / "complete.json").read_bytes())
            if status["status"] != "SOURCE_FROZEN" or a[1] != b[1]:
                continue
            if (p.stat().st_mode, p.stat().st_gid) != (keep.stat().st_mode, keep.stat().st_gid):
                continue
            data = p.read_bytes()
            if data == keep.read_bytes():
                yield [str(p.relative_to(ROOT)), str(keep.relative_to(ROOT)), a, b,
                       hashlib.sha256(data).hexdigest()]


def process(kind, action):
    dest = AUDIT / (kind + ".json")
    if action == "plan":
        plan = cache_plan() if kind == "cache" else list(weights())
        with dest.open("x") as out:
            json.dump(plan, out)
        print(kind, len(plan))
        return
    plan = json.loads(dest.read_bytes())
    if action == "verify":
        if kind == "cache":
            with zipfile.ZipFile(ZIP) as z:
                check(z.testzip() is None, ZIP)
                check(set(z.namelist()) == {n for n in plan if not n.endswith("/x.npy")}, ZIP)
            check(all(not os.path.lexists(CACHE / n) for n in plan), CACHE)
            check((CACHE / "stop").exists(), CACHE)
            print("zip_bytes", ZIP.stat().st_blocks * 512)
        elif kind == "weights":
            for p, k, a, b, sha in plan:
                check(Path(p).samefile(k) and Path(k).stat().st_ino == b[0]
                      and hashlib.sha256(Path(k).read_bytes()).hexdigest() == sha, p)
        else:
            check(all(not os.path.lexists(row["name"]) for row in plan), dest)
        print("VERIFIED", kind, len(plan))
        return
    check(action == "apply", action)
    with (AUDIT / (kind + ".events")).open("x", buffering=1) as log:
        if kind == "cache":
            idle(RUNS)
            check(cache_plan() == plan, CACHE)
            with zipfile.ZipFile(ZIP, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
                for n in plan:
                    if not n.endswith("/x.npy"):
                        z.write(CACHE / n, n)
            with zipfile.ZipFile(ZIP) as z:
                for n in plan:
                    if not n.endswith("/x.npy"):
                        check(z.read(n) == (CACHE / n).read_bytes(), n)
            idle(RUNS)
            for n, s in plan.items():
                p = CACHE / n
                check(info(p) == s, p)
                p.unlink()
                print(n, file=log)
                if p.name == "x.npy":
                    p.parent.rmdir()
        elif kind == "weights":
            idle(RUNS)
            for n, k, a, b, sha in plan:
                p, keep = ROOT / n, ROOT / k
                check(info(p) == a and info(keep) == b and p.name == keep.name == "final_ssdg.pth"
                      and p.parent.name == "segment50" and keep.parent == p.parents[1]
                      and p.relative_to(ROOT).parts[1] in RUNS, p)
                tmp = p.with_suffix(".link-20261217")
                os.link(keep, tmp)
                os.replace(tmp, p)
                print(n, file=log)
        else:
            idle([row["name"] for row in plan])
            for row in plan:
                n = row["name"]
                check(re.fullmatch(r"pamf_[\w-]+\.tar", n) and row["sha"] == row["local_sha"]
                      and re.fullmatch("[a-f0-9]{64}", row["sha"]), n)
                p = ROOT / n
                check(info(p) == row["stat"], p)
                p.unlink()
                print(n, file=log)
    print("APPLIED", kind, len(plan))


if __name__ == "__main__":
    check(Path.cwd() == ROOT == ROOT.resolve() and AUDIT.resolve() == AUDIT, ROOT)
    kind, action = sys.argv[1:]
    check(kind in ("weights", "cache", "tar") and not (kind == "tar" and action == "plan"), kind)
    process(kind, action)
