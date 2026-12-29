"""Summarize the paired, synthetic, equally weighted replication units."""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t
from virtual_fields import AXES, DOMAINS, REPEATS, SEED


def read(draws):
    with draws.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    cells = {}
    for row in rows:
        key = (row.pop("domain"), row.pop("axis"), int(row.pop("n")), int(row.pop("seed")))
        assert key not in cells
        cells[key] = {k: float(v) for k, v in row.items()}
        r = cells[key]
        assert all(np.isfinite(list(r.values())))
        assert 0 <= r["A"] <= r["C"] <= 1 and abs(r["B"]-r["A"]-r["loss"]) < 1e-11
        assert all(0 <= r[k] <= 1 for k in ("auc", "twin_auc", "R", "B", "H"))
    assert len(rows) == len(AXES)*len(DOMAINS)*REPEATS*4
    for (d, a, n, s), obs in cells.items():
        assert all(obs[k] == cells[d,a,6,s][k] for k in ("twin_auc", "orientation"))
    return cells


def stats(values):
    r = np.array(values)
    half = t.ppf(.975, REPEATS-1)*r.std(ddof=1)/np.sqrt(REPEATS)
    return dict(mean=r.mean(), lo=r.mean()-half, hi=r.mean()+half)


def aggregate(cells):
    def get(d, a, n, k):
        return np.array([cells[d,a,n,i+SEED][k] for i in range(REPEATS)])

    values, diffs = [], []
    for d in DOMAINS:
        for n in (6,11,16,26):
            for k in next(iter(cells.values())):
                if k in ("orientation", "twin_auc") and n != 6:
                    continue
                common = dict(domain=d, n="all" if k in ("orientation", "twin_auc") else n, metric=k)
                for a in AXES:
                    values.append(dict(**common, axis=a, **stats(get(d,a,n,k))))
                for a, b in (("mirror","linear"), ("cubic","fifth_residual"), ("memory","cubic"),
                             ("blend","mirror"), ("mirror","null"), ("linear","null")):
                    diffs.append(dict(**common, left=a, right=b, **stats(get(d,a,n,k)-get(d,b,n,k))))
    for a in AXES:
        for d, e in ((DOMAINS[1],DOMAINS[0]), (DOMAINS[2],DOMAINS[1])):
            diffs.append(dict(domain=a,n="all",metric="twin_auc",left=d,right=e,
                              **stats(get(d,a,6,"twin_auc")-get(e,a,6,"twin_auc"))))
    return values, diffs


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for name, rows in zip(("summary", "differences"), aggregate(read(root/"draws.csv"))):
        with (root/(name+".csv")).open("x", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(name, len(rows))
