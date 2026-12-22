"""Archive source metrics after each frozen STAR prediction is independently scored."""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

from .star_b_iq8192_e200_delivery import ROWS, watch_score, SEEDS
from .star_sg100 import RUNS as SG100
from .star_sgfix import row_seed

QUIET = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
SSH = Path("C:/Program Files/Git/usr/bin/ssh.exe")
REMOTE = PurePosixPath("/home/szu2070436088/2510044040/CV-SincNet/runs")
SEED = 2026092702


def remote_text(ssh_config, path):
    command = [str(SSH), "-F", str(ssh_config), "-T", "-o", "BatchMode=yes",
               "-o", "ConnectTimeout=10", "N607", "cat " + shlex.quote(str(path))]
    last = None
    for attempt in range(3):
        try:
            return subprocess.check_output(command, timeout=30, **QUIET).decode("utf-8")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            last = error
            if attempt < 2:
                time.sleep(30)
    raise RuntimeError(f"Cannot retrieve source artifact: {path}") from last


def check_results(source, score, epochs, run_id):
    seed = SEEDS.get(run_id, row_seed(run_id))
    budget, warmup = (100, 40) if run_id in SG100 else (200, 80)
    if (source.get("status") != "SOURCE_FROZEN" or source.get("seed") != seed
            or source.get("epoch") != budget or source.get("target_reads")
            or source.get("U_truth_reads")):
        raise ValueError("Expected a source-only STAR model at the scheduled final epoch")
    if (score.get("status") != "SCORED_COMPLETE" or score.get("run_id") != run_id
            or score.get("seed") != seed or not score.get("truth_last")
            or score.get("n") != 30000):
        raise ValueError("Expected the same independently scored 30000-packet row")
    if [row["epoch"] for row in epochs] != list(range(1, budget + 1)):
        raise ValueError("The complete STAR source log is required")
    active = [row for row in epochs if row["epoch"] > warmup]
    if run_id in SG100 and (sum(row["U_seen"] for row in active) != 336000
                            or score.get("six") is None or len(score.get("views", {})) != 7):
        raise ValueError("Expected all 60 PL epochs and all seven views")
    return {
        "active_pl_accepted": sum(row["U_accepted"] for row in active),
        "active_pl_exposed": sum(row["U_seen"] for row in active),
    }


def finish(root, repo, ssh_config, run_id):
    seed = SEEDS.get(run_id, row_seed(run_id))
    artifact = root / "local_artifacts" / run_id / "readout"
    score = json.loads((artifact / f"scores-star_b-{seed}.json").read_text(encoding="utf-8"))
    folder = REMOTE / run_id / "F" / f"star_b-{seed}"
    source_text = remote_text(ssh_config, folder / "complete.json")
    epochs_text = remote_text(ssh_config, folder / "epochs.jsonl")
    source = json.loads(source_text)
    epochs = [json.loads(line) for line in epochs_text.splitlines() if line.strip()]
    active = check_results(source, score, epochs, run_id)
    for name, content in (("source-complete.json", source_text), ("epochs-source.jsonl", epochs_text)):
        path = artifact / name
        if not path.exists():
            path.write_text(content, encoding="utf-8")
    result = dict(run_id=run_id, seed=seed, source=source, target=score, **active)
    result_file = artifact / "final-analysis.json"
    if not result_file.exists():
        result_file.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    relative = Path("automation_reports/CV-SincNet") / run_id
    report = root / relative / "report.md"
    mirror = repo / relative / "report.md"
    original = report.read_text(encoding="utf-8")
    events = root / relative / "events.jsonl"
    mirror_events = repo / relative / "events.jsonl"
    old_events = events.read_text(encoding="utf-8")
    if mirror_events.read_text(encoding="utf-8") != old_events:
        raise RuntimeError("Event mirror changed independently; saved final-analysis.json")
    if "## 自动评分完成" in original:
        return
    if mirror.read_text(encoding="utf-8") != original:
        raise RuntimeError("Report mirror changed independently; saved final-analysis.json")
    train, validation = source["train"], source["validation"]
    note = (
        "\n## 自动评分完成\n\n"
        f"{source['epoch']} 轮训练完成，源训练 {train['correct']}/{train['n']}（{train['accuracy']:.2%}），"
        f"源验证 {validation['correct']}/{validation['n']}（{validation['accuracy']:.2%}）。"
        f"冻结 15 个目标接收机的 30000 条 clean 预测后独立评分："
        f"{score['correct']}/{score['n']}（{score['accuracy']:.2%}），"
        f"Macro-F1 {score['macro_f1']:.2%}。"
        f"PL 启用后接受/曝光 {active['active_pl_accepted']}/{active['active_pl_exposed']}。"
        "结果为单种子；目标基准此前已暴露。\n"
    )
    if "six" in score:
        note += (f"\n六景等权平均准确率 {score['six']:.2%}，Macro-F1 {score['six_f1']:.2%}。"
                 "全部 105 份预测冻结后评分。\n\n| 场景 | 正确数 | 准确率 | Macro-F1 |\n"
                 "| --- | ---: | ---: | ---: |\n")
        for view, row in score["views"].items():
            note += f"| {view} | {row['correct']} | {row['accuracy']:.2%} | {row['macro_f1']:.2%} |\n"
    report.write_text(original + note, encoding="utf-8")
    marker = str(result_file)
    record = [sys.executable, str(root / "tools/experiment_registry.py"), "record", run_id,
              "--status", "ANALYZED", "--evidence", marker,
              "--note", "Source metrics and independent truth-last target score archived."]
    proc = subprocess.run(record, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **QUIET)
    if proc.returncode:
        print(f"INDEX_UPDATE_NONBLOCKING {run_id}: {proc.stdout.decode(errors='replace')}", flush=True)
    # Only copy and commit our own report and event files if they have not
    # acquired unrelated working-tree changes while training was running.
    if (mirror.read_text(encoding="utf-8") != original
            or mirror_events.read_text(encoding="utf-8") != old_events):
        raise RuntimeError("Report or events changed during completion; local result retained")
    mirror.write_text(report.read_text(encoding="utf-8"), encoding="utf-8")
    (repo / relative / "events.jsonl").write_text(events.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"STAR_RESULT_ARCHIVED {run_id} {score['accuracy']:.6f}", flush=True)
    staged = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repo, **QUIET)
    if staged.returncode:
        print("GIT_DELIVERY_PENDING: another staged change exists", flush=True)
        return
    paths = [str(relative / "report.md"), str(relative / "events.jsonl")]
    subprocess.run(["git", "add", "-f", "--", *paths], cwd=repo, check=True, **QUIET)
    subprocess.run(["git", "commit", "--only", "-m", "Record completed STAR comparison", "--", *paths],
                   cwd=repo, check=True, **QUIET)
    subprocess.run(["git", "push"], cwd=repo, check=True, **QUIET)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, **QUIET).decode().strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=repo, **QUIET).decode().strip()
    try:
        remote = subprocess.check_output(
            ["git", "ls-remote", "--heads", "origin", f"refs/heads/{branch}"],
            cwd=repo, timeout=30, **QUIET).decode().split()[0]
        print(f"GIT_REMOTE_{'VERIFIED' if remote == head else 'FAILED'} {head}", flush=True)
    except (subprocess.SubprocessError, IndexError) as error:
        print(f"GIT_REMOTE_UNKNOWN {head}: {error!r}", flush=True)


def summarize_aligned(root):
    from statistics import mean, stdev
    from .star_b_iq8192_compact import ALIGNED
    rows = []
    for rid, seed in sorted({**SEEDS, ALIGNED: SEED}.items()):
        path = root / "local_artifacts" / rid / "readout" / "final-analysis.json"
        if not path.is_file():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        source, target = data["source"], data["target"]
        if (data["run_id"] != rid or target["run_id"] != rid or source["seed"] != seed
                or target["seed"] != seed or source["epoch"] != 200 or target["n"] != 30000
                or not target["truth_last"] or target["status"] != "SCORED_COMPLETE"
                or data["active_pl_exposed"] != 672000):
            raise ValueError("Unexpected STAR validation row")
        rows.append(dict(seed=seed, run_id=rid, reused=rid == ALIGNED,
                         train=source["train"]["accuracy"], validation=source["validation"]["accuracy"],
                         clean=target["accuracy"], macro_f1=target["macro_f1"], seconds=source["seconds"],
                         active_pl=data["active_pl_accepted"] / data["active_pl_exposed"]))
    metrics = {}
    for key in ("train", "validation", "clean", "macro_f1", "seconds", "active_pl"):
        values = [row[key] for row in rows]
        metrics[key] = dict(mean=mean(values), sample_sd=stdev(values))
    output = root / "local_artifacts" / ALIGNED / "readout" / "three-seed-validation.json"
    if not output.exists():
        with output.open("x", encoding="utf-8") as stream:
            json.dump(dict(rows=rows, metrics=metrics), stream, indent=2)
    print("STAR_THREE_SEEDS", output, metrics["clean"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--ssh-config", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=ROWS, default=["dense", "pool128"])
    parser.add_argument("--dataset", type=Path, help="If supplied, own scoring after prediction freezes")
    args = parser.parse_args()
    pending = {ROWS[v][0]: v for v in args.variants}
    if args.dataset and not (args.dataset / "multiple_receiver_test.zip").is_file():
        raise FileNotFoundError("Independent scoring archive missing")
    print("STAR_WAITING", list(pending), flush=True)
    while pending:
        for run_id, variant in list(pending.items()):
            artifact = args.root / "local_artifacts" / run_id / "readout"
            if not (artifact / "summary.json").is_file():
                if args.dataset is None:
                    scorer_log = artifact.parent / "scorer.log"
                    if scorer_log.exists() and "Traceback (most recent call last)" in scorer_log.read_text(encoding="utf-8"):
                        print(f"STAR_SCORER_FAILED {run_id}; inspect scorer.log", flush=True)
                        del pending[run_id]
                    continue
                submit = artifact.parent / "release/submit.json"
                if not submit.is_file():
                    continue
                try:
                    state = json.loads(remote_text(args.ssh_config, REMOTE / run_id / "state.json"))
                except (RuntimeError, json.JSONDecodeError) as exc:
                    print(f"STAR_STATE_UNAVAILABLE {run_id} {exc!r}", flush=True)
                    continue
                if state["status"] == "FAILED":
                    print(f"STAR_WORKER_FAILED {run_id} {state}", flush=True)
                    del pending[run_id]
                    continue
                if state["status"] != "PREDICTIONS_FROZEN":
                    continue
                try:
                    watch_score(submit, args.ssh_config, args.dataset, artifact, variant)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                    print(f"STAR_TRANSFER_RETRY {run_id} {exc!r}", flush=True)
                    continue
                except Exception as exc:
                    print(f"STAR_SCORER_FAILED {run_id} {exc!r}", flush=True)
                    del pending[run_id]
                    continue
            try:
                finish(args.root, args.repo, args.ssh_config, run_id)
            except Exception as error:
                print(f"STAR_ARCHIVE_FAILED {run_id}: {error!r}", flush=True)
            del pending[run_id]
        if pending:
            time.sleep(60)
    if any(ROWS[v][0] in SEEDS for v in args.variants):
        summarize_aligned(args.root)


if __name__ == "__main__":
    main()
