"""Which data do Home, Insights and Model results show?

* Your database, when it holds at least MIN_KNOWN customers whose real outcome is known
  (yes or no). You import a CSV with a y column (like bank.csv) or enter the outcome yourself.
* Otherwise the original bank.csv, so these pages are never empty.
"""
from functools import cached_property

from . import metrics, records

MIN_KNOWN = 100
DATABASE = "My database"
ORIGINAL = "Original bank.csv"


class DataSource:
    def __init__(self, service, label, frame, using_database, note=""):
        self.service = service
        self.label = label                      # text shown on the pages
        self.frame = frame                      # the customers (details + y) behind the numbers
        self.using_database = using_database
        self.note = note                        # why bank.csv is shown, when it is

    @cached_property
    def summary(self):
        return metrics.dataset_summary(self.frame if self.using_database else None)

    @cached_property
    def evaluation(self):
        if self.using_database:
            return metrics.evaluate_frame(self.service, self.frame)
        return metrics.test_evaluation(self.service)

    def cost_benefit(self, call_cost=None, profit=None):
        args = {k: v for k, v in (("call_cost", call_cost), ("profit", profit)) if v is not None}
        return metrics.cost_benefit(self.service, ev=self.evaluation, **args)


def choose(service, use_database=True):
    """Pick the data for the analysis pages."""
    if use_database:
        frame = records.labeled_frame()
        if len(frame) >= MIN_KNOWN:
            return DataSource(service, f"{DATABASE} ({len(frame):,} customers with a known outcome)", frame, True)
        if len(frame) > 0:
            note = (f"Your database has {len(frame)} customers with a known outcome. At least {MIN_KNOWN} are "
                    "needed to use it here, so the original bank.csv is shown.")
            return DataSource(service, ORIGINAL, None, False, note)
    return DataSource(service, ORIGINAL, None, False)
