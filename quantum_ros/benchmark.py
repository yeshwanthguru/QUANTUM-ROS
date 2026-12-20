"""CSV log of planning decisions, so every run can be compared against classical baselines."""

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional, Union


@dataclass(frozen=True)
class Record:
    time_s: float
    mode: str
    lookahead: int
    plan_source: str
    plan_cost: float
    greedy_cost: float
    optimum_cost: Optional[float]
    latency_s: float
    stall_s: float


class BenchmarkLog:
    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self._rows = []

    def add(self, record: Record) -> None:
        self._rows.append(record)

    def write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        names = [f.name for f in fields(Record)]
        with self.path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=names)
            writer.writeheader()
            for row in self._rows:
                writer.writerow(asdict(row))

    @property
    def rows(self):
        return list(self._rows)
