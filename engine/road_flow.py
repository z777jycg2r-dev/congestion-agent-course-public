"""One short-lived state machine per turn, persisted as validated slots."""

from transitions import Machine
from engine.speed_metrics import Metric, SpeedPlan


class RoadFlow:
    def __init__(self, choices, metric, road=None, day=None):
        self.choices = tuple(choices)
        self.metric = metric
        self.road = None
        self.day = None
        Machine(
            model=self,
            states=["choose", "date", "ready"],
            initial="choose",
            auto_transitions=False,
            transitions=[
                {
                    "trigger": "select",
                    "source": "*",
                    "dest": "ready",
                    "conditions": "has_day",
                },
                {"trigger": "select", "source": "*", "dest": "date"},
                {"trigger": "supply_date", "source": "choose", "dest": "choose"},
                {
                    "trigger": "supply_date",
                    "source": ["date", "ready"],
                    "dest": "ready",
                },
                {
                    "trigger": "retry",
                    "source": "ready",
                    "dest": "date",
                    "before": "clear_day",
                },
            ],
        )
        if day:
            self.set_date(day)
        if road:
            self.pick(road)

    def has_day(self):
        return bool(self.day)

    def clear_day(self):
        self.day = None

    def pick(self, road):
        if road not in self.choices:
            raise ValueError("Road not in offered choices")
        self.road = road
        self.select()

    def set_date(self, day):
        self.day = day
        self.supply_date()

    def snapshot(self):
        draft = dict(choices=list(self.choices), road=self.road, phase=self.state)
        if self.day:
            draft["date"] = self.day
        if self.metric == Metric.PROFILE:
            draft["metric"] = "hourly"
        return draft

    def plan(self):
        if not self.is_ready():
            raise ValueError("Missing road or date")
        return SpeedPlan(self.metric, self.day, road=self.road)
