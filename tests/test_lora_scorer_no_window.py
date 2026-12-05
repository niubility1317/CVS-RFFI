import json
import os
from pathlib import PurePosixPath
import subprocess

import pytest

from experiments.pamf_lora_main import native_iq_delivery, ra_author_pl_delivery


@pytest.mark.skipif(os.name != "nt", reason="Windows process-window behavior")
def test_prediction_retrieval_starts_ssh_without_a_window(monkeypatch, tmp_path):
    class Observed(Exception):
        pass

    def check(command, **kwargs):
        assert kwargs.get("creationflags", 0) & subprocess.CREATE_NO_WINDOW
        raise Observed

    monkeypatch.setattr(subprocess, "check_output", check)
    with pytest.raises(Observed):
        ra_author_pl_delivery.receive_row(["ssh"], PurePosixPath("/run"), tmp_path, "sdg-2026092702")


@pytest.mark.skipif(os.name != "nt", reason="Windows process-window behavior")
@pytest.mark.parametrize("delivery", ["native", "author"])
def test_scorer_poll_starts_ssh_without_a_window(monkeypatch, tmp_path, delivery):
    class Observed(Exception):
        pass

    def check(command, **kwargs):
        assert kwargs.get("creationflags", 0) & subprocess.CREATE_NO_WINDOW
        raise Observed

    monkeypatch.setattr(subprocess, "check_output", check)
    run = native_iq_delivery.RUN if delivery == "native" else ra_author_pl_delivery.RUN
    submit = tmp_path / "submit.json"
    submit.write_text(json.dumps({"run_root": f"/project/runs/{run}"}), encoding="utf-8")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "multiple_receiver_test.zip").touch()
    with pytest.raises(Observed):
        if delivery == "native":
            native_iq_delivery.watch_score(submit, tmp_path / "ssh-config", dataset, tmp_path / "output")
        else:
            ra_author_pl_delivery.watch_score(submit, tmp_path / "ssh-config", dataset, tmp_path / "output")
