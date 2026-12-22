"""Independent local scorer for a completely frozen seven-view STAR row."""
from pathlib import PurePosixPath
from statistics import mean
import zipfile

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from .data import CLASSES, TARGET, VIEWS, label_ids, packet_indices, recording
from .full_packet_data import LIMIT
from .ra_author_pl_delivery import receive_row, _ssh_program
from .scoring import macro_f1
from .star_sgfix import RUN, row_seed, declaration


def frozen_matrix(path, run_id=RUN):
    if read(path / "complete.json") != declaration(run_id):
        raise ValueError("Incomplete STAR prediction declaration")
    predictions = []
    for view in VIEWS:
        receivers = []
        for rx in TARGET:
            a = np.load(path / f"{rx}__{view}__direct.npy", allow_pickle=False)
            if a.shape != (LIMIT,) or a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= len(CLASSES):
                raise ValueError("Malformed STAR prediction vector")
            receivers.append(a)
        predictions.append(np.stack(receivers))
    return np.stack(predictions)


def collect(submit, ssh_config, dataset, output, *, run_id=RUN):
    folder = PurePosixPath(read(submit)["run_root"])
    if not folder.is_absolute() or folder.parent.name != "runs" or folder.name != run_id:
        raise ValueError("Wrong STAR run")
    output.mkdir(parents=True, exist_ok=True)
    conn = [_ssh_program(), "-F", str(ssh_config), "-T", "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=10", "N607"]
    seed = row_seed(run_id)
    row = f"star_b-{seed}"
    # Called only after the controller reports PREDICTIONS_FROZEN.
    pred = frozen_matrix(receive_row(conn, folder, output, row), run_id)
    labels = []
    with zipfile.ZipFile(dataset / "multiple_receiver_test.zip") as archive:
        for i, rx in enumerate(TARGET):
            with recording(archive, f"{rx}_test.h5", output) as h:
                labels.append(label_ids(h, LIMIT)[packet_indices(LIMIT, i)])
    y = np.stack(labels).astype(np.int64)
    views = {}
    for view, p in zip(VIEWS, pred):
        ok = p == y
        views[view] = dict(n=y.size, correct=int(ok.sum()), accuracy=float(ok.mean()),
                           macro_f1=macro_f1(y.ravel(), p.ravel()),
                           by_rx=dict(zip(TARGET, ok.mean(1).tolist())),
                           by_tx={str(tx): float(ok[y == i].mean()) for i, tx in enumerate(CLASSES)})
    score = dict(status="SCORED_COMPLETE", run_id=run_id, seed=seed, variant="star_b",
                 truth_last=True, **views["clean"], views=views,
                 six=mean(views[v]["accuracy"] for v in VIEWS[1:]),
                 six_f1=mean(views[v]["macro_f1"] for v in VIEWS[1:]))
    write(output / f"scores-{row}.json", score)
    write(output / "summary.json", score)
