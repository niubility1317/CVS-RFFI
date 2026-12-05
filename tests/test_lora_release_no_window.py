"""Local publishing must keep all child commands windowless on Windows."""
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path
from unittest import mock

from experiments.pamf_lora_main import publish


def test_release_commit_passes_windowless_options():
    with mock.patch.object(publish, "_quiet_child_options", return_value={"creationflags": 42}), \
         mock.patch.object(publish.subprocess, "check_output", side_effect=[b"abc\n", b"branch\n", b"abc refs/heads/branch\n"]) as git:
        assert publish.release_commit(Path("repo")) == "abc"
    assert all(call.kwargs["creationflags"] == 42 for call in git.call_args_list)


def test_release_passes_windowless_options_to_archive_and_transfer(tmp_path):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as tar:
        data = b"pass\n"
        info = tarfile.TarInfo("experiments/test.py")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    runtime = {"run_id": "test", "code_commit": "abc", "project": "/tmp/project", "python": "/tmp/python"}
    reply = subprocess.CompletedProcess([], 0, stdout=json.dumps({"status": "test"}).encode(), stderr=b"")
    with mock.patch.object(publish, "_quiet_child_options", return_value={"creationflags": 42}), \
         mock.patch.object(publish, "_transfer_program", side_effect=lambda x: "quiet-" + x), \
         mock.patch.object(publish.subprocess, "check_output", return_value=stream.getvalue()) as archive, \
         mock.patch.object(publish.subprocess, "run", side_effect=[reply, reply]) as calls:
        publish.release(tmp_path, tmp_path / "out", runtime, tmp_path / "ssh_config")
    assert archive.call_args.kwargs["creationflags"] == 42
    assert [call.args[0][0] for call in calls.call_args_list] == ["quiet-scp", "quiet-ssh"]
    assert all(call.kwargs["creationflags"] == 42 for call in calls.call_args_list)


def test_actual_window_and_ssh_helpers():
    options = publish._quiet_child_options()
    program = publish._transfer_program("ssh")
    if os.name == "nt":
        assert options["creationflags"] == subprocess.CREATE_NO_WINDOW
        assert Path(program).is_file()
    else:
        assert options == {}
        assert program == "ssh"
