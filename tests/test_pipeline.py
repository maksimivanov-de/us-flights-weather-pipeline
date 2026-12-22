"""Run the public notebook locally on the bundled CSV files without saving outputs."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager


ROOT = Path(__file__).resolve().parents[1]
CHECKS = """
assert mode == "local"
assert flights_rejected_all.count() == 1
assert weather_rejected_all.count() == 1
assert flights_parquet.count() == 30
assert weather_parquet.count() == 24
assert baseline[target_date] == (10, 4)
assert after_first[target_date] == (10, 3)
assert after_first == after_second == after_failure
assert len(after_failure) == 3
assert all(after_failure[d] == baseline[d] for d in dates[1:])

published = spark.read.parquet(flights_weather_path)
assert published.count() == 30
assert published.filter("NOT has_weather").count() == 6
assert published.filter("has_weather AND min_temp IS NULL").count() == 4
published.createOrReplaceTempView("flights_weather")
atl = spark.sql(airports_query).first()
assert (atl.Origin, atl.total_departures, atl.peak_date) == ("ATL", 9, start_date)
rows = {r.temperature_group: r for r in spark.sql(weather_query).collect()}
assert rows["Ниже среднего"].delayed_departures == 2
assert rows["Среднее и выше"].delayed_departures == 0
assert rows["Неизвестно"].known_delays == 2
assert rows["Неизвестно"].delayed_departures == 2
routes = {(r.Origin, r.Dest): r for r in spark.sql(routes_query).collect()}
assert routes["ATL", "BOS"].known_delays == 5
assert routes["BOS", "ATL"].known_delays == 5
assert rows["Неизвестно"].days == 1
assert routes["ATL", "BOS"].delayed_departures == 3
assert routes["ATL", "BOS"].delay_pct == 60
assert published.filter("Origin = 'ANC' AND station = 'PANC'").count() == 3
assert published.filter("Origin = 'SFO' AND has_weather").count() == 0
assert published.filter("Origin = 'SFO' AND DepDelayMinutes IS NULL").count() == 3
assert published.filter("Origin = 'RDM' AND DepDelayMinutes = 5").count() == 1
spark.stop()
"""


def main():
    """Force an isolated local run even when the shell has S3 configuration."""
    doc = nbformat.read(ROOT / "notebooks" / "us_flights_weather.ipynb", as_version=4)
    nbformat.validate(doc)
    for cell in doc.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    doc.cells.append(nbformat.v4.new_code_cell(CHECKS))
    with TemporaryDirectory(prefix="flights-test-") as temp:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("AWS_", "S3_", "PREFECT_"))}
        env.update(PIPELINE_MODE="local", PREFECT_HOME=temp, PREFECT_SERVER_ANALYTICS_ENABLED="false")
        kernels = KernelSpecManager()
        spec = kernels.get_kernel_spec("python3")
        if Path(spec.argv[0]).is_absolute() and Path(spec.argv[0]).parent != Path(sys.executable).parent:
            raise RuntimeError("Use the python3 kernel from the active virtual environment")
        client = NotebookClient(doc, kernel_name="python3", timeout=300, allow_errors=False)
        client.execute(cwd=str(ROOT / "notebooks"), env=env)
    print("OK: validation, Parquet, Spark SQL, correction, repeat, missing CSV")


if __name__ == "__main__":
    main()
