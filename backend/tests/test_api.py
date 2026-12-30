import time

import pytest
from fastapi.testclient import TestClient

from eeg_cluster.config import BANDS, CHANNELS, PROJECT_ROOT


@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app) as c:  # startup trains the default model into the temporary artifacts folder
        yield c


def test_health(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["active_model"]


def test_overview_and_eda(client):
    o = client.get("/api/overview").json()
    assert o["overview"]["n_trials"] == 260
    assert client.get("/api/eda/pca").status_code == 200
    assert client.get("/api/eda/nope").status_code == 404


def test_trials_have_out_of_fold_predictions(client):
    t = client.get("/api/trials", params={"subject": 1}).json()["trials"]
    assert len(t) == 20 and all(x["oof_pred"] in (1, 2, 3, 4) for x in t)


def test_predict_file_flags_training_trials(client):
    with open(PROJECT_ROOT / "samples" / "example_long_format.csv", "rb") as f:
        r = client.post("/api/predict", files={"file": ("example_long_format.csv", f, "text/csv")})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["n_trials"] == 20 and j["scored"]["n"] == 20
    assert any("training data" in w for w in j["warnings"])


def test_predict_json(client):
    bands = {ch: {b: 1.0 + i for i, b in enumerate(BANDS)} for ch in CHANNELS}
    r = client.post("/api/predict/json", json={"trials": [{"trial_id": "t1", "bands": bands, "cluster": 2}]})
    assert r.status_code == 200, r.text
    p = r.json()["predictions"][0]
    assert p["pred"] in (1, 2, 3, 4) and abs(sum(p["proba"].values()) - 1) < 1e-3


def test_predict_rejects_bad_upload(client):
    r = client.post("/api/predict", files={"file": ("bad.csv", b"a,b\n1,2\n", "text/csv")})
    assert r.status_code == 422


def test_train_job_activate_delete(client):
    r = client.post("/api/train", json={"model_key": "lda", "feature_set": "relative", "schemes": ["loso"]})
    assert r.status_code == 202
    job_id = r.json()["id"]
    for _ in range(240):
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "failed"):
            break
        time.sleep(0.5)
    assert j["status"] == "done", j
    new_id = j["result"]["model_id"]
    assert 0 <= j["result"]["evaluation"]["loso"]["accuracy"] <= 1
    previous = client.get("/api/models").json()["active"]
    assert client.post(f"/api/models/{new_id}/activate").status_code == 200
    assert client.get("/api/health").json()["active_model"] == new_id
    assert client.delete(f"/api/models/{new_id}").status_code == 409   # cannot delete the active model
    client.post(f"/api/models/{previous}/activate")
    assert client.delete(f"/api/models/{new_id}").status_code == 200
