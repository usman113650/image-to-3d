from i23d.cache import Cache, stage_key
from i23d.stage import StageResult, Warn


def test_key_changes_with_every_input():
    base = dict(stage_id="s", version=1, params={"a": 1}, job_inputs={"size": "1 m"}, upstream={"u": "k"})
    k = stage_key(**base)
    assert k == stage_key(**base)
    for change in [{"version": 2}, {"params": {"a": 2}}, {"job_inputs": {"size": "2 m"}}, {"upstream": {"u": "j"}},
                   {"stage_id": "t"}]:
        assert stage_key(**{**base, **change}) != k
    assert stage_key(**{**base, "params": {"b": 2, "a": 1}}) == stage_key(**{**base, "params": {"a": 1, "b": 2}})


def test_commit_and_load(tmp_path):
    c = Cache(tmp_path)
    tmp = c.new_temp_dir("s")
    (tmp / "f.txt").write_text("x")
    r = StageResult(files={"f": "f.txt"}, data={"d": 1}, metrics={"m": 2}, warnings=[Warn("c", "msg", "fix")])
    c.commit("s", "k" * 64, tmp, r)
    assert c.load("s", "k" * 64) == r
    assert c.load("s", "j" * 64) is None
    (c.dir_for("s", "k" * 64) / "f.txt").unlink()  # a missing file makes the entry invalid
    assert c.load("s", "k" * 64) is None
    assert not list((tmp_path / "s").glob(".tmp-*"))
