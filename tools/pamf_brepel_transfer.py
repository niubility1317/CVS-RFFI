"""Join frozen summaries only. No IQ, trial parameters, training or threshold fitting."""
from collections import Counter
from statistics import mean

from pamf_brepel_effects import contrasts


def collect_ground(studies):
    source = {}
    for n, part in studies.items():
        assert len(part) == 11
        for q in part:
            model = q["model"]
            fields = {k: float(v) for k, v in q.items()
                      if k.startswith(("ground_", "native_", "sim_")) or k in ("clean", "six")}
            if model in source:
                assert all(abs(v - source[model][k]) < 1e-7 for k, v in fields.items())
                continue
            source[model] = dict(fields, study="control" if model in ("E50", "pOwn54", "brepel") else f"R{n}")
    assert len(source) == 3 + 8 * len(studies)
    return source


def native_summary(stats, source):
    result = {}
    for q in stats:
        if q["arm"] != "R148":
            continue
        rid = q["run"]
        name = "E50" if rid == 305 else q["id"]
        if name not in source:
            continue
        f = source[name]
        assert int(q["networks"]) == 1 and all(abs(float(q[k])-f[k]) < 1e-7 for k in ("clean", "six"))
        result[rid] = dict(run=rid, model=name, **f, **{"real_" + k: float(q[k]) for k in
            ("R", "A", "H", "auc", "oscr", "mean_H", "transition", "future_R", "permanent_R", "denied", "wrong")})
    assert len(result) == len(source)
    return result


def change_table(summary):
    for study, context, effect, pairs in contrasts():
        if context != "average" or not all(i in summary and j in summary for i, j in pairs):
            continue
        result = dict(study=study, effect=effect, count=len(pairs),
                      comparisons=" ".join(f"{i}-{j}" for i, j in pairs))
        for k in ("ground_S", "ground_R", "ground_A", "ground_loss", "ground_oscr", "native_scatter",
                  "sim_R", "sim_A", "sim_oscr", "real_R", "real_A", "real_H", "real_mean_H", "real_transition"):
            changes = [summary[i][k]-summary[j][k] for i, j in pairs]
            result["delta_" + k] = mean(changes)
            result["positive_" + k] = sum(v > 1e-7 for v in changes)
        yield result


def error_routes(summary, devices):
    totals = Counter()
    for q in summary:
        group = [x for x in devices if (x["run"], x["arm"]) == (q["run"], q["arm"])]
        assert len(group) == 30 and len(set(x["tx"] for x in group)) == 30
        known = [k for k in group[0] if k[0].isdigit()]
        assert len(known) == 6 and all(sum(int(x[k]) for k in known) == int(x["false"]) for x in group)
        for registered in known:
            counts = [int(t[registered]) for t in group]
            total = sum(counts)
            totals[q["arm"], q["run"]] += total
            yield dict(run=q["run"], arm=q["arm"], model=q["id"], registered=registered,
                       false=total, pct_of_false=100*total/int(q["false"]),
                       affected_radios=sum(v > 0 for v in counts),
                       future=sum(int(x[registered]) for x in group if x["role"] == "future"),
                       permanent=sum(int(x[registered]) for x in group if x["role"] != "future"))
        assert totals[q["arm"], q["run"]] == int(q["false"])
