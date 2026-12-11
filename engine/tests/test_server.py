"""The app server (M8): projects, a run through the worker's events, results and saving."""
import json
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from i23d.server import Project, Settings, create_app, job_for, quad_edges  # noqa: E402


def upload(views_paths):
    files = [("files", (p.name, p.read_bytes(), "image/png")) for p in views_paths]
    names = [p.stem.split("_")[1] for p in views_paths]
    return files, names


@pytest.fixture
def client(tmp_path):
    app = create_app(tmp_path / "home", ui_dir=None, in_process=True)
    with TestClient(app) as c:
        yield c


def make(client, views, name="chair"):
    files, names = upload(views)
    r = client.post("/api/projects", files=files, data={"views": names, "name": name})
    assert r.status_code == 200, r.text
    return r.json()


def wait(client, pid, timeout=120):
    t = time.time()
    while time.time() - t < timeout:
        p = client.get(f"/api/projects/{pid}").json()
        if p["run"] and p["run"]["status"] != "running":
            return p
        time.sleep(0.2)
    raise TimeoutError


def test_project_is_stored_with_images_named_by_view(client, views):
    p = make(client, views)
    assert p["images"] == {"front": "front.png", "right": "right.png", "back": "back.png", "left": "left.png"}
    assert p["id"].startswith("chair-")
    assert [q["id"] for q in client.get("/api/projects").json()] == [p["id"]]
    img = client.get(f"/api/projects/{p['id']}/file/inputs/front.png")
    assert img.status_code == 200 and img.content == views[0].read_bytes()


@pytest.mark.parametrize("names,needle", [
    (["front", "front"], "its own view"),
    (["back", "left"], "front"),
    (["front", "top"], "its own view"),
])
def test_bad_views_are_refused(client, views, names, needle):
    files, _ = upload(views[:2])
    r = client.post("/api/projects", files=files, data={"views": names})
    assert r.status_code == 400 and needle in r.json()["detail"]
    assert client.get("/api/projects").json() == []  # nothing half-made is left


def test_size_words_are_read(client):
    assert client.get("/api/size", params={"text": "about 90 cm tall"}).json() == {
        "ok": True, "metres": 0.9, "axis": "y", "describe": "0.9 m tall"}
    assert client.get("/api/size", params={"text": "90"}).json()["ok"] is False


def test_run_needs_a_size(client, views):
    p = make(client, views)
    r = client.post(f"/api/projects/{p['id']}/run", json={})
    assert r.status_code == 400 and "how big" in r.json()["detail"]


def test_run_streams_events_and_stores_the_result(client, views):
    p = make(client, views)
    s = Settings(generator="placeholder", kind="organic", platform="mobile").model_dump()
    assert client.patch(f"/api/projects/{p['id']}", json={"size": "50 cm tall", "settings": s}).status_code == 200
    assert client.post(f"/api/projects/{p['id']}/run", json={"stop_after": "scale"}).status_code == 200
    done = wait(client, p["id"])
    assert done["run"]["status"] == "done", done["run"]
    body = client.get(f"/api/projects/{p['id']}/events").text
    events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: {\"")]
    assert [e["type"] for e in events][0] == "job_start" and events[-1]["type"] == "job_done"
    assert [e["stage"] for e in events if e["type"] == "stage_done"] == ["ingest", "prepare", "generate", "scale"]
    assert "event: end" in body
    res = client.get(f"/api/projects/{p['id']}/result").json()
    assert res["stages"]["scale"]["metrics"]["height_m"] == pytest.approx(0.5, abs=1e-3)
    assert res["model"] is None  # stopped before export
    # a stage's files are served, nothing outside its folder is
    url = res["stages"]["generate"]["files"]["mesh"]
    assert client.get(url).status_code == 200
    assert client.get(f"/api/projects/{p['id']}/file/generate/..%2F..%2Fproject.json").status_code == 404
    assert client.get("/api/projects/..%2F..%2Fetc/file/inputs/x").status_code == 404


def test_settings_become_stage_params(tmp_path):
    p = Project(id="x", name="x", created=0, images={"front": "front.png", "back": "back.png"}, size="1 m tall",
                settings=Settings(platform="hero", kind="organic", preset="metal", formats=["obj"],
                                  params={"generate": {"seed": 3}}))
    j = job_for(p, tmp_path)
    assert j.params["retopo"] == {"platform": "hero", "kind": "organic"}
    assert j.params["materials"] == {"preset": "metal"}
    assert j.params["generate"] == {"seed": 3, "model": "auto"}
    assert "export" not in j.params
    assert j.formats == ["glb", "obj"]  # the viewer needs the .glb
    assert [q.name for q in j.images] == ["front.png", "back.png"]


def test_old_projects_with_lod_and_collision_switches_still_load():
    p = Project.model_validate_json('{"id": "x", "name": "x", "created": 0, "settings": {"lods": false, "collision": true}}')
    assert p.settings.platform == "pc"


def test_quad_edges_are_unique_and_keep_quads(tmp_path):
    f = tmp_path / "q.obj"
    f.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 2 0 0\nv 2 1 0\nf 1 2 3 4\nf 2/1 5/1 6/1 3/1\n")
    q = quad_edges(f)
    assert q["quads"] == 2 and q["tris"] == 0
    assert len(q["edges"]) // 2 == 7  # 8 sides, one shared
    assert len(q["positions"]) == 18


def test_save_copies_only_the_chosen_formats(client, views, tmp_path):
    p = make(client, views)
    root = tmp_path / "home" / "projects" / p["id"] / "out"
    root.mkdir(parents=True)
    names = ["asset.glb", "asset.fbx", "asset.obj", "asset.mtl", "asset_basecolor.png"]
    for n in names:
        (root / n).write_bytes(b"x")
    (root / "report.json").write_text(json.dumps({"stages": {}, "files": [str(root / n) for n in names]}))
    dest = tmp_path / "exports" / "chair"
    r = client.post(f"/api/projects/{p['id']}/save", json={"folder": str(dest), "formats": ["obj"]})
    assert r.status_code == 200, r.text
    assert sorted(x.name for x in dest.iterdir()) == ["asset.mtl", "asset.obj", "asset_basecolor.png"]
    assert client.post(f"/api/projects/{p['id']}/save", json={"folder": "relative/dir"}).status_code == 400


def test_shape_preview_is_served_before_the_report(client, views, tmp_path):
    """The Generate page shows the scaled shape as soon as that stage is done, before the run writes its report."""
    p = make(client, views)
    s = Settings(generator="placeholder").model_dump()
    client.patch(f"/api/projects/{p['id']}", json={"size": "50 cm tall", "settings": s})
    client.post(f"/api/projects/{p['id']}/run", json={"stop_after": "scale"})
    assert wait(client, p["id"])["run"]["status"] == "done"
    (tmp_path / "home" / "projects" / p["id"] / "out" / "report.json").unlink()  # as mid-run: no report yet
    r = client.get(f"/api/projects/{p['id']}/file/scale/scaled.glb")
    assert r.status_code == 200 and r.content[:4] == b"glTF"
    assert client.get(f"/api/projects/{p['id']}/file/retopo/quads.obj").status_code == 404
