from __future__ import annotations

import json
import os
import shutil
import subprocess
from types import SimpleNamespace
from pathlib import Path

import pytest

from collection.kit.effect_gate import evaluate
from collection.kit.adapters.compose_adapter import (PUMBA_IMAGE, netem_qdisc_active,
                                                      pumba_fault_args, pumba_wrapper_command,
                                                      locked_stress_image_id, verify_netem_qdisc)
from collection.kit.label_seal import scorer_decrypt, seal_label
from collection.kit.manifest_chain import (append_chain, archive_case, create_case_manifest,
                                           verify_chain)
from collection.kit.pilot_runner import make_plan
from collection.kit.scorer import score_case
from collection.kit.window_detector import sliding_alerts


def test_plan_is_seeded_and_onsets_are_bounded():
    ids = [f"case-{i}" for i in range(12)]
    a = make_plan(71, ids)
    assert a == make_plan(71, ids)
    assert len(a) == 12
    assert sum(x["fault"] == "SHAM" for x in a) == 2
    assert all(180 <= x["onset_seconds"] <= 360 for x in a)


def test_pumba_wrapper_pins_linux_runtime_and_host_cgroup():
    cmd = pumba_wrapper_command("dev-fault", ["stress", "--inject-cgroup"])
    assert PUMBA_IMAGE in cmd
    assert "--privileged" in cmd and "--cgroupns=host" in cmd
    assert "/var/run/docker.sock:/var/run/docker.sock" in cmd
    cpu = pumba_fault_args("CPU", 60, "target-id")
    delay = pumba_fault_args("DELAY", 60, "target-id")
    assert "--inject-cgroup" in cpu and "--cpu 1 --timeout 60s" in cpu[-2]
    assert "--pull-image=false" in cpu
    assert "netem" in delay and "--tc-image=" in delay[1] and "--time" in delay


def test_pumba_stress_injection_requires_locked_local_image(tmp_path: Path):
    lock = tmp_path / "IMAGES.lock"
    lock.write_text("logrca/pumba-stress:0.22.02-local=sha256:" + "a" * 64 + "\n", encoding="utf-8")
    assert locked_stress_image_id(lock) == "sha256:" + "a" * 64
    lock.write_text("logrca/pumba-stress:0.22.02-local=UNBUILT\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="must be recorded"):
        locked_stress_image_id(lock)


def test_netem_requires_qdisc_in_target_namespace(monkeypatch):
    calls = []
    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0,
                               stdout="qdisc netem 1: root refcnt 2 limit 1000 delay 120ms 10ms\n",
                               stderr="")
    monkeypatch.setattr("collection.kit.adapters.compose_adapter.subprocess.run", fake_run)
    result = verify_netem_qdisc("target-container", "DELAY")
    assert result["confirmed"]
    command = calls[0][0]
    assert "container:target-container" in command
    assert command[-4:] == ["qdisc", "show", "dev", "eth0"]
    assert netem_qdisc_active("qdisc noqueue 0: root", "DELAY") is False

    monkeypatch.setattr("collection.kit.adapters.compose_adapter.subprocess.run",
                        lambda *args, **kwargs: SimpleNamespace(
                            returncode=0, stdout="qdisc noqueue 0: root\n", stderr=""))
    assert not verify_netem_qdisc("target-container", "DELAY")["confirmed"]


def test_age_bootstrap_check_fails_early_when_missing(tmp_path: Path):
    git_bash = [Path(r"C:\Program Files\Git\bin\bash.exe"),
                Path(r"C:\Program Files\Git\usr\bin\bash.exe")]
    bash = next((str(path) for path in git_bash if path.is_file()), shutil.which("bash"))
    if not bash:
        pytest.skip("bash is required to exercise the POSIX bootstrap helper")
    helper = Path(__file__).parents[1] / "tools" / "require_age.sh"
    bootstrap = Path(__file__).parents[1] / "bootstrap_vast.sh"
    script = bootstrap.read_text(encoding="utf-8")
    assert script.index("ensure_age") < script.index("git clone")
    env = {"PATH": str(tmp_path), "LOGRCA_AGE_INSTALL": "disabled"}
    result = subprocess.run([bash, "-c", f"source '{helper.as_posix()}'; ensure_age"],
                            env=env, text=True, capture_output=True, check=False)
    assert result.returncode == 2
    assert "missing required command: age" in result.stderr


def test_netem_loss_requires_qdisc_loss_rule(monkeypatch):
    monkeypatch.setattr("collection.kit.adapters.compose_adapter.subprocess.run",
                        lambda *args, **kwargs: SimpleNamespace(
                            returncode=0,
                            stdout="qdisc netem 1: root refcnt 2 limit 1000 loss 5%\n",
                            stderr=""))
    assert verify_netem_qdisc("target-container", "LOSS")["confirmed"]
    assert not netem_qdisc_active("qdisc netem 1: root delay 120ms", "LOSS")


def test_effect_gates_reject_missing_dose_and_accept_thresholds():
    assert not evaluate("CPU", {}, {})["valid"]
    assert evaluate("CPU", {"cpu_cores": [0.1]}, {"cpu_cores": [1.0]})["valid"]
    assert evaluate("DISK", {"disk_write_bytes_per_second": [0]},
                    {"disk_write_bytes_per_second": [2 * 1024 * 1024]})["valid"]
    assert evaluate("DELAY", {"span_latency_ms": [100, 150, 200]},
                    {"span_latency_ms": [250, 300, 350]})["valid"]
    assert not evaluate("DELAY", {"span_latency_ms": [100, 150, 200]},
                        {"span_latency_ms": [101, 151, 201]})["valid"]
    assert evaluate("LOSS", {"span_latency_ms": [10, 20, 30]},
                    {"span_latency_ms": [20, 30, 50], "netem_confirmed": True})["valid"]
    assert not evaluate("LOSS", {"span_latency_ms": [10, 20, 30]},
                        {"span_latency_ms": [10, 20, 30], "netem_confirmed": True})["valid"]
    assert not evaluate("SHAM", {}, {})["valid"]
    assert evaluate("SHAM", {"span_latency_ms": [20]}, {"span_latency_ms": [25]})["valid"]


def test_sliding_detector_does_not_require_onset():
    samples = [(float(t), 1.0 if t < 200 else 30.0) for t in range(0, 500, 5)]
    alerts = sliding_alerts(samples)
    assert alerts
    assert alerts[0]["window_end"] >= 200


def test_archive_chain_detects_one_byte_tamper(tmp_path: Path):
    root = tmp_path / "campaign"
    case = root / "cases" / "dev-case-01"
    case.mkdir(parents=True)
    (case / "metrics.csv").write_text("time,cpu\n0,1\n", encoding="utf-8")
    archive = archive_case(case, root, "dev-case-01")
    manifest = create_case_manifest(case, "dev-case-01", None, {"cpu": 1.0}, True)
    append_chain(root, manifest, archive)
    assert verify_chain(root)["ok"]
    tampered = root / "tampered.zip"
    shutil.copyfile(archive, tampered)
    raw = bytearray(tampered.read_bytes())
    raw[-10] ^= 1
    tampered.write_bytes(raw)
    archive.unlink()
    tampered.replace(archive)
    with pytest.raises(ValueError, match="archive SHA-256 mismatch"):
        verify_chain(root)


def test_age_seal_and_scorer_hash_gate(tmp_path: Path):
    age = Path(os.environ.get("LOGRCA_AGE_EXECUTABLE", shutil.which("age") or ""))
    age_keygen = Path(os.environ.get("LOGRCA_AGE_KEYGEN", shutil.which("age-keygen") or ""))
    if not age.is_file() or not age_keygen.is_file():
        pytest.skip("pinned age CLI is unavailable")
    secret = tmp_path / "dev-only.agekey"
    subprocess.run([str(age_keygen), "-o", str(secret)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    recipient = subprocess.run([str(age_keygen), "-y", str(secret)], check=True,
                               capture_output=True, text=True).stdout.strip()
    sealed = tmp_path / "labels" / "dev-case.age"
    label = {"case_id": "dev-case", "fault": "CPU"}
    info = seal_label(label, sealed, recipient, str(age))
    assert info["ciphertext_sha256"]
    decoded = scorer_decrypt(sealed, info["ciphertext_sha256"], secret,
                             tmp_path / "audit.jsonl", str(age))
    assert decoded == label
    sealed.write_bytes(sealed.read_bytes() + b"x")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        scorer_decrypt(sealed, info["ciphertext_sha256"], secret,
                       tmp_path / "audit.jsonl", str(age))


def test_scorer_records_prediction_hash_before_decrypt(tmp_path: Path, monkeypatch):
    import collection.kit.scorer as scorer

    prediction_path = tmp_path / "prediction.json"
    prediction_path.write_text(json.dumps({"ranking": [{"service": "search"}], "alert": False}), encoding="utf-8")
    label_path = tmp_path / "label.age"
    label_path.write_bytes(b"DEV ciphertext placeholder")
    expected = "0" * 64
    output_path = tmp_path / "score.json"

    def decrypt(*args, **kwargs):
        record = json.loads((tmp_path / "score.json.prediction-hash.json").read_text(encoding="utf-8"))
        assert record["prediction_sha256"]
        return {"case_id": "dev-01", "fault": "SHAM", "service": "search"}

    monkeypatch.setattr(scorer, "scorer_decrypt", decrypt)
    result = score_case(prediction_path, label_path, expected, tmp_path / "key", tmp_path / "audit",
                        output_path)
    assert result["target_service_rank"] == 1
    assert result["sham_alert"] is False
