"""Assertions spanning model proposals, bound observations and visible replies."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from engine import sample_evidence as samples
from engine import road_answer, road_delivery


def sample():
    return samples.apply(None, samples.Edit(operation="project", duration="6 minutes",
        count="28", target="an hour"), "28 cars in 6 minutes, estimate for an hour")


@pytest.mark.parametrize("op", ["interpret","restate","project"])
@pytest.mark.parametrize("new_count", ["47","0","166"])
def test_proposal_cannot_ignore_new_evidence(op, new_count):
    user = f"We counted {new_count} vehicles. Recalculate."
    client = Mock()
    client.chat_json.side_effect = [{"operation":op}, {"operation":"project","count":new_count}]
    state = dict(lang="en", agent=SimpleNamespace(llm=client), question=user, validated={},
                 previous_reply={"sample":sample().model_dump()})
    out = samples.execute(state)["output"]
    assert client.chat_json.call_count == 2
    frame = out["result"]["sample"]
    assert frame["count"]["value"] == int(new_count)
    assert frame["duration"]["value"]==6 and frame["target"]["turn"]==1
    assert int(out["result"]["derived"]["estimate"]) == int(new_count)*10
    assert not out["actions"]


def test_unresolved_does_not_commit_or_treat_layout_as_count():
    previous=sample()
    with pytest.raises(ValueError):
        samples.checked_update(previous,samples.Edit(operation="restate"),"Actually 46 cars.")
    with pytest.raises(ValueError):
        samples.checked_update(previous,samples.Edit(operation="project",count="46",
            excluded={"46":"unrelated"}),"46 vehicles")
    answer=samples.checked_update(previous,samples.Edit(operation="restate",
        excluded={"2":"layout"}), "Please format it in 2 lines")
    assert answer.count == previous.count


def test_proportions_retain_two_decimals():
    stats = road_answer._stats(dict(previous=4, current=5, drop=-1,
        pairs=13, expected_pairs=17, coverage=13/17))
    assert road_answer._numeric_claims("76.47%", stats) is None
    assert road_answer._numeric_claims("76.48%", stats)


def test_single_interval_observations_do_not_depend_on_direction():
    row=dict(name="Region", previous=7,current=9,rank=2,drop=-2,hourly=[{}],
             peak=dict(hour=1,drop=-2,days_down=2,days_total=5),coverage=1,pairs=5,expected_pairs=5)
    result=dict(items=[row],road_context={},previous_start="a",previous_end="b",current_start="c",current_end="d")
    _,grid=road_delivery.grid(result, ["road","comparable_days","slower_days","peak_time"], "en")
    assert grid==[["Region","5","2","—"]]
