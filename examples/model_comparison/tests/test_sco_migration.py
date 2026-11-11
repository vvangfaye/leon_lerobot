import hashlib
import io
import json
import tarfile
from collections import namedtuple
from types import SimpleNamespace

import continue_sco_migration
import migrate_xiaomi
import pytest
import sco_stage_xiaomi
import train_sco_xiaomi
from comparison.checkpointing import adapt_xiaomi_data_resume
from sco_stage_xiaomi import unpack


def test_job_lookup_does_not_treat_a_control_failure_as_a_missing_job(monkeypatch):
    monkeypatch.setattr(
        continue_sco_migration, "rpc", lambda *a: {"returncode": 70, "error": "trainingJobNotFound"}
    )
    assert continue_sco_migration.job("example") is None
    monkeypatch.setattr(
        continue_sco_migration, "rpc", lambda *a: {"returncode": 70, "error": "temporary connection failure"}
    )
    with pytest.raises(RuntimeError, match="verify the job state"):
        continue_sco_migration.job("example")


def test_topology_change_resets_data_cursor_but_keeps_training_state():
    weights, optimizer, scheduler = object(), object(), object()
    old = {"world_size": 1, "batch_per_gpu": 1, "gradient_accumulation": 8}
    new = {"world_size": 4, "batch_per_gpu": 1, "gradient_accumulation": 2}
    checkpoint = {
        "global_step": 30000,
        "state_dict": weights,
        "optimizer_states": optimizer,
        "lr_schedulers": scheduler,
        "nero_training_topology": old,
        "loops": {
            "fit_loop": {
                "state_dict": {"combined_loader": [{"cursor": 240000}]},
                "epoch_loop.batch_progress": {
                    "current": {"ready": 240000, "completed": 239999},
                    "total": {"ready": 240000},
                    "is_last_batch": False,
                },
                "epoch_loop.state_dict": {"_batches_that_stepped": 29999},
            }
        },
    }
    assert adapt_xiaomi_data_resume(checkpoint, new)
    assert checkpoint["state_dict"] is weights
    assert checkpoint["optimizer_states"] is optimizer
    assert checkpoint["lr_schedulers"] is scheduler
    assert checkpoint["global_step"] == 30000
    fit = checkpoint["loops"]["fit_loop"]
    assert "combined_loader" not in fit["state_dict"]
    assert fit["epoch_loop.batch_progress"]["current"] == {"ready": 0, "completed": 0}
    assert fit["epoch_loop.batch_progress"]["total"] == {"ready": 240000}
    assert fit["epoch_loop.state_dict"]["_batches_that_stepped"] == 30000


def test_same_topology_keeps_exact_dataloader_cursor():
    topology = {"world_size": 4, "batch_per_gpu": 1, "gradient_accumulation": 2}
    checkpoint = {"nero_training_topology": topology, "loops": {"cursor": 123}}
    assert not adapt_xiaomi_data_resume(checkpoint, topology)
    assert checkpoint["loops"] == {"cursor": 123}


def test_stateful_resume_keeps_optimizer_steps_when_new_loader_is_shorter(tmp_path):
    torch = pytest.importorskip("torch")
    lightning = pytest.importorskip("lightning")
    loaders = pytest.importorskip("torchdata.stateful_dataloader")
    from comparison.xr_callbacks import ResumeStateAudit

    class Data(lightning.LightningDataModule):
        def __init__(self, size):
            super().__init__()
            self.batch_size = 1
            self.train_set = torch.utils.data.TensorDataset(torch.ones(size, 1))

        def train_dataloader(self):
            return loaders.StatefulDataLoader(self.train_set, batch_size=1, num_workers=0)

    class Model(lightning.LightningModule):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def training_step(self, batch, batch_idx):
            return {"loss": (self.weight * batch[0]).square().mean()}

        def configure_optimizers(self):
            optimizer = torch.optim.AdamW(self.parameters(), lr=0.001)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0),
                    "interval": "step",
                },
            }

    options = {
        "accelerator": "cpu",
        "devices": 1,
        "logger": False,
        "enable_checkpointing": False,
        "enable_progress_bar": False,
        "enable_model_summary": False,
        "num_sanity_val_steps": 0,
    }
    old = lightning.Trainer(max_steps=4, accumulate_grad_batches=8, **options)
    old.fit(Model(), datamodule=Data(128))
    checkpoint = tmp_path / "old.ckpt"
    old.save_checkpoint(checkpoint)
    saved = torch.load(checkpoint, weights_only=False)
    saved["nero_training_topology"] = {"world_size": 1, "batch_per_gpu": 1, "gradient_accumulation": 8}
    torch.save(saved, checkpoint)
    audit = ResumeStateAudit(tmp_path, 4)
    new = lightning.Trainer(max_steps=6, accumulate_grad_batches=2, callbacks=[audit], **options)
    new.fit(Model(), datamodule=Data(8), ckpt_path=checkpoint)
    assert new.global_step == 6
    assert {int(state["step"]) for state in new.optimizers[0].state.values()} == {6}
    assert new.lr_scheduler_configs[0].scheduler.last_epoch == 6
    assert json.loads((tmp_path / "resume_rank_0.json").read_text())["data_order_restarted"]


def test_remote_status_accepts_indented_json_among_terminal_prompts(monkeypatch):
    monkeypatch.setattr(
        continue_sco_migration,
        "execute",
        lambda *a: {"exit_code": 0, "output": '\x1b[?2004hroot>\r\n{\n  "step": 30200\n}\r\nroot>'},
    )
    assert continue_sco_migration.remote_json("job", "worker", "print_status") == {"step": 30200}


def test_resumed_checkpoint_does_not_save_again_before_an_update(tmp_path, monkeypatch):
    callbacks = pytest.importorskip("lightning.pytorch.callbacks")
    from comparison.xr_callbacks import RetainingModelCheckpoint

    calls = []
    monkeypatch.setattr(callbacks.ModelCheckpoint, "on_train_start", lambda *a: None)
    monkeypatch.setattr(callbacks.ModelCheckpoint, "on_train_batch_end", lambda *a: calls.append(True))
    checkpoint = RetainingModelCheckpoint(dirpath=tmp_path, monitor="step", every_n_train_steps=500)
    trainer = SimpleNamespace(global_step=30000, is_global_zero=False)
    checkpoint.on_train_start(trainer, None)
    checkpoint.on_train_batch_end(trainer, None, None, None, 0)
    assert not calls
    trainer.global_step += 1
    checkpoint.on_train_batch_end(trainer, None, None, None, 1)
    assert calls == [True]


def test_archive_preserves_relative_files(tmp_path):
    path = tmp_path / "bundle.tar"
    with tarfile.open(path, "w") as archive:
        member = tarfile.TarInfo("data/episode.json")
        member.size = 2
        archive.addfile(member, io.BytesIO(b"{}"))
    destination = tmp_path / "out"
    unpack(path, destination)
    assert (destination / "data/episode.json").read_bytes() == b"{}"


@pytest.mark.parametrize("name,symlink", [("../escape", False), ("/absolute", False), ("link", True)])
def test_archive_rejects_escape_and_links(tmp_path, name, symlink):
    path = tmp_path / "bundle.tar"
    with tarfile.open(path, "w") as archive:
        member = tarfile.TarInfo(name)
        if symlink:
            member.type = tarfile.SYMTYPE
            member.linkname = "../escape"
        archive.addfile(member)
    with pytest.raises(ValueError, match="Unsafe"):
        unpack(path, tmp_path / "out")
    assert not (tmp_path / "escape").exists()


def test_runtime_progress_preserves_optimizer_updates_and_skips_partial_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(train_sco_xiaomi, "RUN", tmp_path)
    metrics = tmp_path / "metrics/version_0/metrics.csv"
    metrics.parent.mkdir(parents=True)
    metrics.write_text("step,train/loss\n7020,0.5\n7021,incompl")
    assert train_sco_xiaomi.latest_metric() == {"optimizer_step": 7021, "loss": 0.5}


def test_all_four_ranks_must_restore_and_advance(tmp_path, monkeypatch):
    monkeypatch.setattr(train_sco_xiaomi, "RUN", tmp_path)
    for rank in range(4):
        assert train_sco_xiaomi.rank_audit(7000) == {"all_resume_verified": False}
        (tmp_path / f"resume_rank_{rank}.json").write_text(
            json.dumps(
                {
                    "rank": rank,
                    "world_size": 4,
                    "resume_step": 7000,
                    "optimizer_state_steps": [7000],
                    "scheduler_steps": [7000],
                    "effective_batch": 8,
                    "optimizer_step": 7020 + rank,
                }
            )
        )
    result = train_sco_xiaomi.rank_audit(7000)
    assert result["all_resume_verified"] is True and result["audited_optimizer_step"] == 7020
    assert len(result["rank_reports"]) == 4
    assert train_sco_xiaomi.rank_audit(7000, "a-new-run") == {"all_resume_verified": False}
    with pytest.raises(ValueError, match="restore"):
        train_sco_xiaomi.rank_audit(8000)


def test_download_resumes_partial_bytes_and_checks_whole_digest(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint"
    path.with_suffix(".partial").write_bytes(b"first")
    requests = []

    class Response(io.BytesIO):
        status = 206
        headers = {"Content-Range": "bytes 5-8/9"}

    def open_url(request, **kwargs):
        requests.append(request)
        return Response(b"last")

    monkeypatch.setattr(sco_stage_xiaomi.urllib.request, "urlopen", open_url)
    sco_stage_xiaomi.checked_download(
        "https://example.test", path, hashlib.sha256(b"firstlast").hexdigest(), 9
    )
    assert requests[0].get_header("Range") == "bytes=5-"
    assert path.read_bytes() == b"firstlast"
    assert not path.with_suffix(".partial").exists()


def test_download_restarts_if_server_ignores_range(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint"
    path.with_suffix(".partial").write_bytes(b"partial")

    class Response(io.BytesIO):
        status = 200

    monkeypatch.setattr(sco_stage_xiaomi.urllib.request, "urlopen", lambda *a, **k: Response(b"complete"))
    sco_stage_xiaomi.checked_download(
        "https://example.test", path, hashlib.sha256(b"complete").hexdigest(), 8
    )
    assert path.read_bytes() == b"complete"


def test_verified_download_is_reused_without_network(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint"
    path.write_bytes(b"verified")
    monkeypatch.setattr(sco_stage_xiaomi.urllib.request, "urlopen", lambda *a, **k: pytest.fail("network"))
    sco_stage_xiaomi.checked_download(
        "https://example.test", path, hashlib.sha256(b"verified").hexdigest(), 8
    )


def test_download_rejects_corrupt_resumed_bytes(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint"
    path.with_suffix(".partial").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA256"):
        sco_stage_xiaomi.checked_download("https://example.test", path, hashlib.sha256(b"yes").hexdigest(), 3)
    assert not path.exists()


def test_parallel_ranges_resume_prefix_and_reuse_completed_parts(tmp_path, monkeypatch):
    body = b"0123456789abcdef"
    path = tmp_path / "checkpoint.partial"
    path.write_bytes(body[:3])
    parts = tmp_path / "checkpoint.partial.ranges"
    parts.mkdir()
    (parts / "000000000004-000000000007.part").write_bytes(body[4:8])
    requests = []

    class Response(io.BytesIO):
        status = 206

        def __init__(self, start, end):
            super().__init__(body[start : end + 1])
            self.headers = {"Content-Range": f"bytes {start}-{end}/{len(body)}"}

    def open_url(request, **kwargs):
        bounds = request.get_header("Range").removeprefix("bytes=")
        start, end = map(int, bounds.split("-"))
        requests.append((start, end))
        return Response(start, end)

    monkeypatch.setattr(sco_stage_xiaomi.urllib.request, "urlopen", open_url)
    sco_stage_xiaomi.download_ranges("https://example.test", path, len(body), part_size=4, workers=2)
    assert path.read_bytes() == body
    assert set(requests) == {(3, 3), (8, 11), (12, 15)}


@pytest.mark.parametrize("server_etag", ["verified-bundle", "changed-bundle"])
def test_refresh_checkpoint_reuses_only_unchanged_bundle(tmp_path, monkeypatch, server_etag):
    root, queue, output = (tmp_path / name for name in ("root", "queue", "upload"))
    queue.mkdir()
    root.mkdir()
    checkpoint = root / "step-000030000.ckpt"
    checkpoint.write_bytes(b"full-checkpoint")
    (queue / "status.json").write_text(json.dumps({"jobs": [{"output": str(root)}]}))
    prefix = "run/migration_30000/"
    bundle = {
        "key": "run/migration_7000/xiaomi_bundle.tar",
        "sha256": "verified-sha",
        "etag": "verified-bundle",
        "source_identity": {"bytes": 100},
    }
    previous = tmp_path / "old-manifest.json"
    previous.write_text(json.dumps({"source_root": str(root), "objects": [bundle]}))
    uploaded = []

    class Client:
        def __init__(self, host, signing_prefix):
            assert signing_prefix == "run/"

        def upload(self, source, key, state_path, **kwargs):
            uploaded.append(key)
            return {
                "key": key,
                "sha256": "checkpoint-sha",
                "etag": "checkpoint-etag",
                "source_identity": {"bytes": source.stat().st_size},
            }

        def request(self, method, key):
            assert method == "HEAD" and key == bundle["key"]
            return type("Response", (), {"headers": {"Content-Length": "100", "ETag": server_etag}})()

        def require(self, response, statuses):
            pass

        def close(self):
            pass

    monkeypatch.setattr(migrate_xiaomi, "AossClient", Client)
    monkeypatch.setattr(
        "sys.argv",
        [
            "migrate_xiaomi.py",
            "--root",
            str(root),
            "--queue",
            str(queue),
            "--output",
            str(output),
            "--prefix",
            prefix,
            "--checkpoint",
            str(checkpoint),
            "--reuse-bundle-manifest",
            str(previous),
        ],
    )
    if server_etag != bundle["etag"]:
        with pytest.raises(ValueError, match="bundle changed"):
            migrate_xiaomi.main()
        return
    migrate_xiaomi.main()
    manifest = json.loads((output / "migration_manifest.json").read_text())
    assert manifest["checkpoint_step"] == 30000
    assert manifest["objects"][1] == bundle
    assert not any(key.endswith(".tar") for key in uploaded)


def test_existing_file_finalization_revalidates_and_relocates_without_download(tmp_path, monkeypatch):
    root = tmp_path / "cluster"
    root.mkdir()
    checkpoint = root / "imported_checkpoint/step-000007000.ckpt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"complete-test-checkpoint")
    archive_path = root / "xiaomi_bundle.tar"
    entries = {
        "data/xiaomi/train/episode_000000.json": json.dumps(
            {"observations": {"ego": [{"path": "/source/data/lerobot/train/videos/test.mp4"}]}}
        ).encode(),
        "data/lerobot/train/videos/test.mp4": b"test-video",
        "weights/qwen3-vl-processor/config.json": b"{}",
    }
    with tarfile.open(archive_path, "w") as archive:
        for name, data in entries.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    manifest = {
        "source_root": "/source",
        "checkpoint_step": 7000,
        "objects": [
            {
                "key": path.name,
                "destination": str(path.relative_to(root)),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "existing": True,
            }
            for path in [checkpoint, archive_path]
        ],
    }
    monkeypatch.setattr(sco_stage_xiaomi, "ROOT", root)
    monkeypatch.setattr(sco_stage_xiaomi, "STAGE", root / "migration")
    usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(sco_stage_xiaomi.shutil, "disk_usage", lambda _: usage(1 << 40, 0, 1 << 40))
    monkeypatch.setattr(sco_stage_xiaomi, "install_environment", lambda failures: None)
    monkeypatch.setattr(sco_stage_xiaomi.signal, "alarm", lambda seconds: None)
    monkeypatch.setattr(sco_stage_xiaomi.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        sco_stage_xiaomi, "checked_download", lambda *args: pytest.fail("must reuse verified local files")
    )
    sco_stage_xiaomi.main(manifest)
    status = json.loads((root / "migration/stage_status.json").read_text())
    assert status["stage"] == "ready" and status["checkpoint_step"] == 7000
    episode = json.loads((root / "data/xiaomi/train/episode_000000.json").read_text())
    assert episode["observations"]["ego"][0]["path"] == str(root / "data/lerobot/train/videos/test.mp4")
    assert not (root / "migration/download_manifest.fifo").exists()
    checkpoint.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA256"):
        sco_stage_xiaomi.main(manifest)
