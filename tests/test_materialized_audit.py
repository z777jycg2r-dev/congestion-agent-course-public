from unittest.mock import patch
import pytest
from engine import evidence_scope as scope
from engine.road_state import Window
from engine.turn_plan import RoadPlan


@pytest.fixture(scope="module")
def parent():
    data = Window(hours=(6,14)).calculate()
    data["road_context"] = dict(hours=[6,14],names=[r["name"] for r in data["ranking"]])
    data["items"]=data["ranking"][:2]
    return data


@pytest.mark.parametrize("offset", [0, 2, 5, 6])
def test_single_pair_view_matches_source_and_skips_requery(parent, offset):
    from datetime import date
    day=parent["previous_dates"][offset]
    names=[r["name"] for r in parent["ranking"] if
           any(x["previous_date"]==day for x in r["daily"])][:2]
    assert names
    request=RoadPlan(mode="follow",operation="audit", names=names,
                     include_dates=[date.fromisoformat(day)])
    with patch.object(scope,"_paired_hours", side_effect=AssertionError("unexpected recalculation")):
        data,answer=scope.audit(parent,request,"en")
    with patch.object(scope,"_project_days",return_value=None):
        fresh,again=scope.audit(parent,request,"en")
    assert data["origin"]=="snapshot" and fresh["origin"]=="measurement"
    assert answer==again and data["calendar"]==fresh["calendar"]
    for read,actual in zip(data["items"], fresh["items"]):
        assert read["sensors"]==actual["sensors"]
        assert read["previous"]==pytest.approx(actual["previous"])
        assert read["drop"]==pytest.approx(actual["drop"])
        assert read["pairs"]==actual["pairs"]


def test_changed_window_requires_fresh_measurement(parent):
    changed=RoadPlan(mode="follow",operation="audit",hours=(6,8), ranks=[1],
                     include_dates=parent["current_dates"][:1])
    data,_=scope.audit(parent,changed,"zh")
    assert data["origin"]=="measurement" and data["scope"]["hours"]==[6,8]


def test_reuse_requires_same_evidence_revision(parent):
    req=RoadPlan(mode="follow",operation="audit",ranks=[1],include_dates=parent["current_dates"][:1])
    with pytest.raises(ValueError,match="revision"):
        scope.audit(dict(parent,road_revision="superseded"),req,"en")


def test_earlier_rank_and_window_are_resolved_together(parent):
    from engine import road_state
    other=Window(hours=(16,19)).calculate()
    previous=dict(schema=road_state.VERSION, hours=[16,19],names=[r["name"] for r in other["ranking"]])
    req=RoadPlan(mode="follow",operation="audit",ranks=[1],reference="original",
                 include_dates=parent["current_dates"][:1])
    data,_=scope.audit(dict(parent,road_history=[previous]),req,"en")
    assert data["origin"]=="measurement" and data["scope"]["hours"]==[16,19]
    assert data["items"][0]["name"]==previous["names"][0]
    with pytest.raises(ValueError,match="missing historical"):
        scope.audit(parent,req,"en")


def test_filtered_snapshot_reuses_empty_cell():
    w=Window(hours=(1,2))
    data=w.calculate()
    w=Window(hours=(1,2),exclude_dates=tuple(data["current_dates"][-1:]))
    data=w.calculate()
    row,day=next((row,day) for row in data["ranking"]+data["other_roads"]
                 for day,ids in row["daily_sites"].items() if not ids)
    data["road_context"]=dict(w.fields(),names=[row["name"]])
    req=RoadPlan(mode="follow",operation="audit",ranks=[1],include_dates=[day])
    with patch.object(scope,"_paired_hours", side_effect=AssertionError("unexpected recalculation")):
        out,_=scope.audit(data,req,"en")
    assert out["origin"]=="snapshot"
    assert out["items"][0]["days_total"]==0 and out["items"][0]["drop"] is None
