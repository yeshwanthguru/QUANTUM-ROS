import csv

from quantum_ros.benchmark import BenchmarkLog, Record


def test_writes_header_and_rows(tmp_path):
    log = BenchmarkLog(tmp_path / "run.csv")
    log.add(Record(0.0, "async", 4, "greedy", 10.0, 10.0, 4.0, 10.0, 0.0))
    log.add(Record(1.0, "skip", 0, "greedy", 10.0, 10.0, None, 10.0, 0.0))
    log.write()

    with (tmp_path / "run.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["mode"] == "async"
    assert rows[1]["optimum_cost"] == ""
