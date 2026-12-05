import pickle

import pandas as pd

from ats_analyzer import evaluate


def _setup(monkeypatch):
    calls = []
    monkeypatch.setattr(evaluate, "_resources", lambda: (object(), object(), object()))

    def fake_run_models(resume, job, **kwargs):
        calls.append((resume, job))
        return f"{resume}|{job}"

    monkeypatch.setattr(evaluate, "run_models", fake_run_models)
    return calls


def _pairs(n=5):
    return pd.DataFrame({"resume": [f"r{i}" for i in range(n)], "job": [f"j{i}" for i in range(n)]})


def test_resumes_from_partial(tmp_path, monkeypatch):
    calls = _setup(monkeypatch)
    cache = tmp_path / "cache" / "test_5_0.pkl"
    partial = cache.with_name("test_5_0.partial.pkl")
    partial.parent.mkdir(parents=True)
    partial.write_bytes(pickle.dumps(["r0|j0", "r1|j1"]))

    raws = evaluate.compute_raws(_pairs(), cache)

    assert calls == [("r2", "j2"), ("r3", "j3"), ("r4", "j4")]
    assert raws == [f"r{i}|j{i}" for i in range(5)]
    assert pickle.loads(cache.read_bytes()) == raws


def test_partial_removed_after_final_cache(tmp_path, monkeypatch):
    _setup(monkeypatch)
    monkeypatch.setattr(evaluate, "CHECKPOINT_EVERY", 2)
    cache = tmp_path / "cache" / "test_5_0.pkl"
    partial = cache.with_name("test_5_0.partial.pkl")
    partial.parent.mkdir(parents=True)
    partial.write_bytes(pickle.dumps(["r0|j0"]))

    evaluate.compute_raws(_pairs(), cache)

    assert cache.exists()
    assert not partial.exists()


def test_writes_partial_at_interval(tmp_path, monkeypatch):
    _setup(monkeypatch)
    monkeypatch.setattr(evaluate, "CHECKPOINT_EVERY", 2)
    cache = tmp_path / "test_3_0.pkl"
    seen = []
    real_replace = evaluate.os.replace

    def spy(src, dst):
        real_replace(src, dst)
        seen.append(pickle.loads(dst.read_bytes()))

    monkeypatch.setattr(evaluate.os, "replace", spy)
    evaluate.compute_raws(_pairs(3), cache)

    assert seen == [["r0|j0", "r1|j1"]]
    assert not cache.with_name("test_3_0.partial.pkl").exists()


def test_models_not_loaded_when_partial_complete(tmp_path, monkeypatch):
    calls = _setup(monkeypatch)

    def boom():
        raise AssertionError("models should not load")

    monkeypatch.setattr(evaluate, "_resources", boom)
    cache = tmp_path / "test_3_0.pkl"
    cache.with_name("test_3_0.partial.pkl").write_bytes(pickle.dumps(["r0|j0", "r1|j1", "r2|j2"]))

    raws = evaluate.compute_raws(_pairs(3), cache)

    assert calls == []
    assert raws == ["r0|j0", "r1|j1", "r2|j2"]
