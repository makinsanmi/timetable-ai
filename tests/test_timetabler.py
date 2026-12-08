"""Run: pytest -q  (the full solve takes ~20 s)."""
import pytest

from timetabler.agents.pipeline import Agents, run_pipeline
from timetabler.evaluation import kpis, verify
from timetabler.ingest import load_docx
from timetabler.knowledge import build_index
from timetabler.memory import LongTermMemory
from timetabler.model import Assignment, Scenario
from timetabler.solver import solve


@pytest.fixture(scope="module")
def ds():
    return load_docx()


@pytest.fixture(scope="module")
def solved(ds):
    return solve(ds, Scenario(time_limit_s=20))


def test_ingest_counts(ds):
    assert len(ds.sessions) == 77
    assert [r.name for r in ds.rooms] == ["N424", "N523", "N525", "N527", "N528", "N530", "N533"]
    assert {r.capacity for r in ds.rooms} == {24, 30, 50, 60, 116}
    codes = {i.code for i in ds.issues}
    assert {"OVERSIZE_SESSION", "SLOT_TABLE_TYPO", "NO_PUBLISHED_SLOT"} <= codes


def test_solution_satisfies_hard_constraints(ds, solved):
    assert solved.status in ("OPTIMAL", "FEASIBLE")
    assert len(solved.assignments) == 77
    assert verify(ds, solved.assignments) == []


def test_oversize_cohort_gets_combined_rooms(ds, solved):
    a = next(a for a in solved.assignments if a.session_id == "CM2003-LEC1")
    assert len(a.rooms) >= 2
    assert sum(ds.room(r).capacity for r in a.rooms) >= 167


def test_verifier_catches_clash(ds, solved):
    a = [Assignment(**x.__dict__) for x in solved.assignments]
    # put two sessions of the same group at the same time
    x = next(s for s in a if s.session_id == "CM1014-LEC1")
    y = next(s for s in a if s.session_id == "CM1015-LEC1")
    y.day, y.start = x.day, x.start
    codes = {v["code"] for v in verify(ds, a)}
    assert "GROUP_CLASH" in codes


def test_staff_unavailability_respected(ds):
    block = {"MZ": [[0, h] for h in range(9, 17)]}
    sc = Scenario(staff_unavailable=block, time_limit_s=15)
    r = solve(ds, sc)
    assert r.assignments
    assert verify(ds, r.assignments, sc) == []
    assert not any(a.day == 0 and "MZ" in ds.session(a.session_id).staff for a in r.assignments)


def test_closing_n533_is_infeasible(ds):
    # without N533 no combination of up to three rooms seats CM2003's 167 students
    r = solve(ds, Scenario(room_closed={"N533": []}, time_limit_s=10))
    assert r.status == "INFEASIBLE" and "CM2003" in r.message


def test_pipeline_and_learning(ds, tmp_path):
    mem = LongTermMemory(tmp_path / "m.db")
    st = run_pipeline(ds, mem, Scenario(time_limit_s=10))
    assert st["summary"]["violations"] == 0
    assert [t["node"] for t in st["trace"]][0] == "coordinator"
    assert mem.latest_run()["id"] == st["summary"]["run_id"]
    mem.add_feedback(st["summary"]["run_id"], 2, ["lunch"], "no lunch break")
    changes = Agents(ds, mem).learn_from_feedback()
    assert changes and changes[0]["weight"] == "lunch_clash" and changes[0]["to"] > changes[0]["from"]


def test_retrieval_ranks_entity_chunk_first(ds, solved):
    idx = build_index(ds, solved.assignments)
    assert idx.search("where does MZ teach")[0]["id"] == "staff:MZ"
    assert idx.search("CM2003 lecture")[0]["id"] == "module:CM2003"


def test_kpis_shape(ds, solved):
    k = kpis(ds, solved.assignments)
    assert k["sessions_scheduled"] == 77 and 0 < k["room_hour_utilisation"] < 1
