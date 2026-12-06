"""R1 dead ends found in testing: CoACD that never ends, and NaN measurements that broke the app's JSON."""
import trimesh

from i23d.stage import StageError
from i23d.stages.collision import CollisionParams, _decompose


def test_coacd_in_a_child_process(tmp_path):
    parts = _decompose(trimesh.creation.annulus(0.3, 0.5, 0.4), CollisionParams(), 8, tmp_path)
    assert 2 <= len(parts) <= 8 and all(p.volume > 0 for p in parts)
    assert not list(tmp_path.glob("coacd_*"))  # its exchange files are removed


def test_coacd_over_its_time_cap_is_a_stage_error(tmp_path):
    try:
        _decompose(trimesh.creation.annulus(0.3, 0.5, 0.4), CollisionParams(timeout_s=0.5), 8, tmp_path)
    except StageError as e:
        assert "didn't finish in 0.5 s" in str(e)
    else:
        raise AssertionError("expected a time-out")


def test_nan_metrics_become_not_measured():
    """A NaN or infinite measurement (a degenerate mesh) is None, so results stay valid JSON (R1: the app's
    result page failed to load on one)."""
    import json

    import numpy as np

    from i23d.stage import StageResult

    r = StageResult(metrics={"a": float("nan"), "b": np.float32(1.5), "c": np.float64("inf"), "d": 3},
                    data={"x": {"y": [1.0, float("-inf")]}})
    assert r.metrics == {"a": None, "b": 1.5, "c": None, "d": 3} and r.data == {"x": {"y": [1.0, None]}}
    json.dumps(r.to_json(), allow_nan=False)
