import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_train_and_estimate_select_matching_session_features(tmp_path, version):
    def run(script, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), *args],
            capture_output=True, text=True,
        )

    for i in range(5):
        session = tmp_path / "subjects" / "demo" / f"session_{i}"
        session.mkdir(parents=True)
        (session / "meta.json").write_text(json.dumps({"cuff": {"sbp": 110+i, "dbp": 70+i}}))
        v1 = {"sqi": 0.8, "hr_bpm": 70+i}
        v2 = {"sqi": 0.95, "hr_bpm": 65+i, "artifact_ratio": 0.1}
        (session / "features.json").write_text(json.dumps(v1))
        (session / "features_v2.json").write_text(json.dumps(v2))

    train = run("train_bp_model.py", "--subject", "demo", "--features", version,
                "--data-root", tmp_path, "--models-root", tmp_path)
    assert train.returncode == 0, train.stderr
    output = tmp_path / "prediction.json"
    args = ["--session", session, "--model-file", tmp_path / "demo.json", "--json-out", output]
    estimate = run("estimate_bp.py", *args)
    assert estimate.returncode == 0, estimate.stderr
    assert json.loads(output.read_text())["features"] == (v2 if version == "v2" else v1)
    if version == "v2":
        (session / "features_v2.json").unlink()
        missing = run("estimate_bp.py", *args)
        assert missing.returncode == 2
        assert "regate_bp_sessions.py" in missing.stderr
