"""Fixed-cohort post-scoring only. Same registered names, no model calls.

Read already completed predictions and the scorer's private truth on N607.
Print only aggregate counts, never identities, observations or individual rows.
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path("runs")
RUN = ROOT / "20261229-phase2-osr-aligned-wisig-s2026092701-r128"
LOCKED = ROOT / "20261229-phase2-osr-aligned-wisig-s2026092701-r129"
REFERENCE = ROOT / "20261226-phase2-osr-continual-wisig-s2026092701-r02"
STAGES = (6, 11, 16, 26)


def metrics(y, names, scores):
    old, unknown = y < 6, y >= 26
    # 48 records per device in both cohorts. The macro means equal pooled means.
    pos, neg = scores[old], scores[unknown]
    dif = pos[:, None] - neg
    ok = (y == names) & old
    return dict(auc=float(np.mean((dif > 0) + .5*(dif == 0))),
                accepted=int(sum(pos >= 0)), accepted_correct=int(sum(ok & (scores >= 0))),
                correct=int(sum(ok)), false_positive=int(sum(neg >= 0)))


def changes(y, prev_name, curr_name, prev_score, middle_score, curr_score, p):
    out = {}
    for label, mask in [("old",y < 6), ("unknown",y >= 26)]:
        for k, m in [("boundary", mask), ("same_group", mask & (curr_name < p)),
                     ("addition", mask & (curr_name >= p))]:
            a, b = (prev_score, middle_score) if k == "boundary" else (middle_score, curr_score)
            out[f"{label}_{k}_opened"] = int(sum(m & (a < 0) & (b >= 0)))
            out[f"{label}_{k}_closed"] = int(sum(m & (a >= 0) & (b < 0)))
        assert sum(out[f"{label}_{k}_opened"]-out[f"{label}_{k}_closed"]
                   for k in ("boundary","same_group","addition")) == (
                       sum(mask & (curr_score >= 0)) - sum(mask & (prev_score >= 0)))
    out["old_correct_to_new"] = int(sum((y<6) & (prev_name==y) & (curr_name>=p)))
    out["old_wrong_to_correct"] = int(sum((y<6) & (prev_name!=y) & (curr_name==y)))
    out["old_correct_to_old_wrong"] = int(sum((y<6) & (prev_name==y) & (curr_name!=y) & (curr_name<p)))
    return out


def lock_effect(frames, n, y, j):
    """Attribute the cost of a nested intersection to the earliest rejecting prefix."""
    curr, table, _, arms = frames[n]
    arm = arms[j]
    raw = {"locked_gain":"local_gain", "locked_plane":"plane_margin", "locked_paired":"paired"}
    if arm not in raw:
        return {}
    ix = arms.index(raw[arm])
    rows = np.arange(len(y))
    first = np.zeros(len(y),int)
    reopens = comparisons = 0
    for k in STAGES:
        if k > n:
            break
        past = frames[k][1]
        available = rows[curr < k]
        reject = available[past[available,curr[available],ix] < 0]
        first[reject[first[reject]==0]] = k
        if k < n:
            reopens += int(((past[:,:,j] < 0) & (table[:,:k,j] >= 0)).sum())
            comparisons += len(y)*k
            assert np.all(table[:,:k,j] <= past[:,:,j])
    assert np.array_equal(first == 0, table[rows,curr,j] >= 0)
    extra = (first>0) & (table[rows,curr,ix]>=0)
    result = dict(earlier_claim_comparisons=comparisons, reopens=reopens)
    for group,mask in [("correct",y==curr),("wrong",(y<n)&(y!=curr)),("unknown",y>=n),
                       ("permanent",y>=26)]:
        for k in STAGES:
            result[f"blocked_{group}_at_{k}"] = int(sum(mask & extra & (first==k)))
    return result


def main(run=RUN):
    read = lambda p: json.loads(p.read_text(encoding="utf8"))
    status = read(run/"summary/status.json")
    assert status["complete"] and status["queries"] == 1728 and status["predictions"] == 4
    frames = {}
    ids = None
    for n in STAGES:
        with np.load(run/f"osr/choices-{n}.npz",allow_pickle=False) as t, \
             np.load(run/f"osr/pred-{n}.npz",allow_pickle=False) as a:
            if ids is None:
                ids = a["ids"]
            assert np.array_equal(ids,a["ids"]) and np.array_equal(ids,t["ids"])
            assert all(np.array_equal(a[k],t[k]) for k in ("names","arms","split"))
            assert len(a["names"]) == n and len(np.unique(ids)) == 1728
            idx, p, all_scores = np.arange(len(ids)), a["y"], t["scores"]
            assert np.all((p>=0) & (p<n)) and np.isfinite(all_scores).all()
            assert np.array_equal(all_scores[idx,p],a["score"])
            frames[n] = p, all_scores, a["names"].tolist(), a["arms"].tolist()
    truth = read(REFERENCE/"private/truth.json")
    labels = {r["id"]:r["y"] for r in truth["queries"]}
    assert len(labels) == len(ids) and set(labels) == set(ids)
    y = np.array([labels[k] for k in ids])
    assert np.array_equal(np.bincount(y), np.full(36,48))
    for n, (curr, table, names, arms) in frames.items():
        assert names == truth["roster"][:n] and arms == frames[6][3]
        for j, arm in enumerate(arms):
            end = table[idx,curr,j]
            for p in sorted({6,STAGES[max(0,STAGES.index(n)-1)]}):
                prior, prev, _, _ = frames[p]
                start, mid = prev[idx,prior,j], table[idx,prior,j]
                row = dict(arm=arm, prior=p, n=n)
                for k, labels_, s in (("start",prior,start),("boundary",prior,mid),("end",curr,end)):
                    row.update({k+"_"+key:v for key,v in metrics(y,labels_,s).items()})
                row.update(changes(y,prior,curr,start,mid,end,p))
                if run == LOCKED:
                    row.update(lock_effect(frames,n,y,j))
                assert row["end_correct"]-row["start_correct"] == (
                    row["old_wrong_to_correct"]-row["old_correct_to_new"]-row["old_correct_to_old_wrong"])
                yield row


if __name__ == "__main__":
    assert sys.argv[1:] in ([],["r129"])
    print(json.dumps(list(main(LOCKED if sys.argv[1:] else RUN)),allow_nan=False))
