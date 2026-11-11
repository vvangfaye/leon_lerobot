import csv
import io
import json
import subprocess
import sys
import zipfile
from types import SimpleNamespace

import followup_queue
import pytest
import run_sco_followup
from comparison.remaining_perf import benchmark_g05_saver
from prepare_followup_assets import repack_wheel
from prepare_followup_plan import entrypoint


def test_queue_does_not_treat_observation_failure_as_absence(monkeypatch):
    monkeypatch.setattr(
        followup_queue, "cli", lambda _: SimpleNamespace(returncode=1, stdout="", stderr="network error")
    )
    with pytest.raises(RuntimeError, match="verify"):
        followup_queue.describe("job")
    monkeypatch.setattr(
        followup_queue,
        "cli",
        lambda _: SimpleNamespace(returncode=1, stdout="", stderr="TrainingJobNotFound"),
    )
    assert followup_queue.describe("job") is None


def test_cancelled_queue_cannot_submit_or_query_jobs(tmp_path, monkeypatch):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"models": []}))
    (tmp_path / "cancelled.json").write_text(json.dumps({"requested_by": "user"}))
    monkeypatch.setattr(sys, "argv", ["followup_queue", "--plan", str(plan)])

    def forbidden(*_args, **_kwargs):
        raise AssertionError("A cancelled queue must not contact the job service")

    monkeypatch.setattr(followup_queue, "cli", forbidden)
    with pytest.raises(RuntimeError, match="cancelled by the user"):
        followup_queue.main()


def test_reserved_audit_ignores_spot_and_handles_empty_cli(monkeypatch):
    def cli(args):
        if "--state=RUNNING" not in args:
            return subprocess.CompletedProcess(args, 69, "", "No jobs found")
        values = [
            {
                "name": name,
                "state": "RUNNING",
                "scheduling": {"quota_type": quota},
                "roles": [{"resource_spec": [{"requests": {"nvidia.com/gpu": "4"}, "replicas": 1}]}],
            }
            for name, quota in [("owned", "RESERVED"), ("other", "SPOT")]
        ]
        return subprocess.CompletedProcess(args, 0, json.dumps(values), "")

    monkeypatch.setattr(followup_queue, "cli", cli)
    assert followup_queue.allocations() == [{"name": "owned", "gpus": 4, "state": "RUNNING"}]


def test_followup_requires_actual_predecessor_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(run_sco_followup, "ROOT", tmp_path)
    path = tmp_path / "runs/xiaomi_sco_effective8_100k/runtime_status.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"state": "training", "optimizer_step": 47875, "target_step": 47875}))
    with pytest.raises(ValueError, match="finish"):
        run_sco_followup.predecessor_ready("g05")
    path.write_text(json.dumps({"state": "complete", "optimizer_step": 47875, "target_step": 47875}))
    run_sco_followup.predecessor_ready("g05")


def test_repacked_runtime_keeps_bytes_and_valid_record(tmp_path):
    module = tmp_path / "example"
    module.mkdir()
    (module / "binary.so").write_bytes(b"native-unchanged")
    metadata = tmp_path / "example-1.0.dist-info"
    metadata.mkdir()
    (metadata / "WHEEL").write_text(
        "Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: cp310-cp310-linux_x86_64\n"
    )
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: example\nVersion: 1.0\n")
    item = {
        "name": "example",
        "version": "1.0",
        "path": str(metadata),
        "wheel": (metadata / "WHEEL").read_text(),
        "files": ["example/binary.so", "example-1.0.dist-info/WHEEL", "example-1.0.dist-info/METADATA"],
    }
    wheel = repack_wheel(item, tmp_path)
    with zipfile.ZipFile(wheel) as archive:
        assert archive.read("example/binary.so") == b"native-unchanged"
        rows = list(csv.reader(io.StringIO(archive.read("example-1.0.dist-info/RECORD").decode())))
        binary = next(row for row in rows if row[0] == "example/binary.so")
        assert binary[1].startswith("sha256=") and int(binary[2]) == len(b"native-unchanged")


def test_bounded_entrypoint_and_benchmark_saver_do_not_create_weights(tmp_path):
    value = entrypoint("g05", {"run_sco_followup.py": "print('safe')"})
    assert "108000" in value and len(value.encode()) < 125000
    with pytest.raises(ValueError):
        entrypoint("unrequested", {})
    path = benchmark_g05_saver(tmp_path, step=80)
    assert not path.exists() and not list(tmp_path.iterdir())


@pytest.mark.parametrize("rank", [0, 1])
def test_completed_cosmos_resume_exports_on_one_rank_only(tmp_path, monkeypatch, rank):
    import torch
    from comparison import checkpointing, cosmos_checkpoint, native_worker

    output = tmp_path / "train"
    output.mkdir()
    checkpoint = output / "iter_000000080"
    checkpoint.mkdir()
    exports = []
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(native_worker, "enter_upstream", lambda *_: None)
    monkeypatch.setattr(native_worker, "resume_step", lambda *_: 80)
    monkeypatch.setattr(native_worker, "record_training_result", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(checkpointing, "resolve_cosmos_resume", lambda _: checkpoint)

    def export(source, destination):
        exports.append(destination)
        return destination

    monkeypatch.setattr(cosmos_checkpoint, "export_trained_checkpoint", export)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "native_worker",
            "--model",
            "cosmos",
            "--operation",
            "train",
            "--upstream",
            str(tmp_path),
            "--bundle",
            str(tmp_path),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
            "--resume",
            str(checkpoint),
            "--steps",
            "80",
        ],
    )
    native_worker.main()
    assert exports == ([output / "model.pt"] if rank == 0 else [])


@pytest.mark.parametrize(
    ("initial_state", "g05_state", "expected"),
    [
        ("FAILED", "SUCCEEDED", []),
        ("SUCCEEDED", "FAILED", ["g05-job"]),
        ("SUCCEEDED", "SUCCEEDED", ["g05-job", "cosmos-job"]),
    ],
)
def test_queue_submits_in_order_and_stops_on_failure(
    tmp_path, monkeypatch, initial_state, g05_state, expected
):
    plan = {
        "predecessor": {"name": "xiaomi-job", "uid": "xiaomi-uid"},
        "staging": {"name": "assets-job", "uid": "assets-uid"},
        "template": "test-template",
        "remote_root": "/unused",
        "models": [
            {"model": model, "name": f"{model}-job", "command": "unused"} for model in ["g05", "cosmos"]
        ],
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    jobs = {
        "xiaomi-job": {**plan["predecessor"], "state": initial_state},
        "assets-job": {**plan["staging"], "state": "SUCCEEDED"},
    }
    submitted = []

    def cli(args):
        assert args[0] == "copy"
        name = next(arg.removeprefix("--name=") for arg in args if arg.startswith("--name="))
        submitted.append(name)
        jobs[name] = {
            "name": name,
            "uid": name + "-uid",
            "state": g05_state if name == "g05-job" else "SUCCEEDED",
        }
        return subprocess.CompletedProcess(args, 0, "submitted", "")

    monkeypatch.setattr(followup_queue, "cli", cli)
    monkeypatch.setattr(followup_queue, "describe", jobs.get)
    monkeypatch.setattr(followup_queue, "allocations", lambda: [])
    monkeypatch.setattr(sys, "argv", ["followup_queue", "--plan", str(path)])
    if initial_state == g05_state == "SUCCEEDED":
        followup_queue.main()
        assert json.loads((tmp_path / "status.json").read_text())["state"] == "complete"
    else:
        with pytest.raises(RuntimeError):
            followup_queue.main()
        assert json.loads((tmp_path / "status.json").read_text())["state"] == "needs_attention"
    assert submitted == expected
