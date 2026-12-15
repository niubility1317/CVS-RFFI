"""Truth-side evaluation of a fixed panel using already frozen, already scored full rows."""
from pathlib import Path
import numpy as np
import bindings as b
from panel import PANEL, panel_indices
from score import validate, load, summarize


def replay(side, root, rows, archive=None):
    folders = [Path(root)/name/side/arm for name,arm in rows]
    for folder,(name,arm) in zip(folders,rows):
        if (not (folder/"metrics.json").is_file() or b.read(folder/"complete.json")["truth_read"]
                or b.read(folder/"metrics.json")["arm"]!=arm):
            raise ValueError(f"Missing completed full row {folder}")
    first,labels,strata = load(folders[0],side,rows[0][1],archive)
    if side=="lora":
        from experiments.pamf_lora_main.data import TARGET
        groups = dict.fromkeys(TARGET,2000)
    else:
        groups = b.SPLITS
    idx = panel_indices(side,groups)
    y = labels[idx]
    rx = strata["rx"][idx]
    coverage = {r:np.bincount(y[rx==r].astype(int),minlength=b.CLASSES[side]).tolist()
                for r in np.unique(rx).tolist()}
    result = dict(panel=PANEL,n=len(y),coverage=coverage,rows={})
    expected_ids = None
    for folder,(name,arm) in zip(folders,rows):
        block,ids = validate(folder,side,arm,groups)
        if expected_ids is None:
            expected_ids = ids
        if any(not np.array_equal(ids[k],expected_ids[k]) for k in ids):
            raise ValueError("Physical IDs differ across archived rows")
        full = b.read(folder/"metrics.json")["summary"]
        row = {}
        selected = block[:,idx]
        for j,view in enumerate((*b.VIEWS,"six")):
            sl = slice(j,j+1) if j<len(b.VIEWS) else slice(1,None)
            record = summarize(selected[sl],y,["raw","restored"],b.CLASSES[side])
            for m,mode in enumerate(("raw","restored")):
                if int((block[sl,:,m]==labels).sum())!=full[view][mode]["correct"]:
                    raise ValueError("Archived labels or scores differ")
            row[view]=[record["raw"]["correct"],record["restored"]["correct"],
                       record["restored"]["fix"],record["restored"]["harm"]]
        result["rows"][name[-3:]+"-"+arm]=row
    return result
