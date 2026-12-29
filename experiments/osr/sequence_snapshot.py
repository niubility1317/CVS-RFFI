"""Load R129 with just the matching current R127 bank and the R129 rules."""
from pathlib import Path

import numpy as np
from experiments.osr import aligned_plane as parent
from experiments.osr.aligned_sequence import Sequence, SPACE
from experiments.pamf_phase2_practical.io import require


def prefixes(current):
    """Earlier registered planes share the current bank's immutable support storage."""
    gate = current.gate
    for i, n in enumerate(gate.counts, 1):
        counts = gate.counts[:i]
        allowed = {str(t) for t in counts}
        params = {k:v for k,v in gate.params.items()
                  if k == "table" or k.rsplit("_",1)[-1] in allowed}
        part = parent.Planes(gate.x[:n], counts, gate.cuts[:i], gate.audit[:i], params)
        yield parent.Membership(current.names[:n], current.ids[:5*n], part)


def load_snapshot(rules_path, current_bank_path):
    """Restore all earlier enrollment decisions as views of this prefix's support.

    Use two files for the SAME stage. No other or later stage file is needed.
    """
    current = parent.Membership.load(current_bank_path)
    gate = current.gate
    seq = Sequence()
    with np.load(rules_path, allow_pickle=False) as f:
        require(str(f["space"]) == SPACE and tuple(f["names"]) == current.names
                and tuple(f["ids"]) == current.ids and np.array_equal(f["sizes"], gate.counts)
                and len(gate.counts) > 0 and gate.counts[-1] == len(current.names),
                "Calibration and enrollment snapshots must refer to the same prefix")
        for model, rule in zip(prefixes(current), f["rules"], strict=True):
            seq._append(model, rule)
    return seq


def check_saved_banks(rule_dir, bank_dir):
    """No-query equivalence check on the already enrolled support, no new fitting."""
    rows = []
    previous_bytes = 0
    for n in (6,11,16,26):
        rules, bank = rule_dir/f"state-{n}.npz", bank_dir/f"state-{n}.npz"
        direct = Sequence.load(rules, bank_dir)
        compact = load_snapshot(rules, bank)
        assert len(compact.names) == n
        for (left, u), (right, v) in zip(direct.stages,compact.stages,strict=True):
            assert left.names == right.names and left.ids == right.ids
            assert np.array_equal(u,v)
            for field in ("x","cuts","counts","audit"):
                assert np.array_equal(getattr(left.gate,field),getattr(right.gate,field))
            assert left.gate.params.keys() == right.gate.params.keys()
            assert all(np.array_equal(val,right.gate.params[k]) for k,val in left.gate.params.items())
            assert np.shares_memory(right.gate.x,compact.stages[-1][0].gate.x)
        checked = 0
        for i in (0,n-1):
            feature = direct.stages[-1][0].gate.x[i,0]
            for name in (direct.names[0],direct.names[-1]):
                a = direct.verify_claim(feature,name,space=parent.SPACE)
                b = compact.verify_claim(feature,name,space=parent.SPACE)
                if a != b:
                    raise ValueError("Decisions differ after prefix reconstruction")
                checked += 1
        previous_bytes += bank.stat().st_size
        rows.append(dict(n=n, full_bytes=previous_bytes+rules.stat().st_size,
                        snapshot_bytes=bank.stat().st_size+rules.stat().st_size,
                        support_claim_checks=checked, matching_prefixes=len(direct.stages)))
    return rows


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(check_saved_banks(Path(sys.argv[1]), Path(sys.argv[2]))))
