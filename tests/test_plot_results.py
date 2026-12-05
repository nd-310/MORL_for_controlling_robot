import csv

from final_eval.plot_results import create_report
from final_eval.schema import FINAL_CSV_COLUMNS


def _write_front(path, algorithm, seed, environment, offset):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FINAL_CSV_COLUMNS)
        writer.writeheader()
        points = ((1 + offset, 3), (2 + offset, 2), (3 + offset, 1))
        for index, point in enumerate(points):
            writer.writerow(
                {
                    "algorithm": algorithm,
                    "training_seed": seed,
                    "environment": environment,
                    "candidate_id": f"candidate_{index}",
                    "weight_1": index / 2,
                    "weight_2": 1 - index / 2,
                    "objective_1": point[0],
                    "objective_2": point[1],
                    "evaluation_episodes": 10,
                }
            )


def test_create_native_report_writes_plot_and_summary_table(tmp_path):
    input_dir = tmp_path / "result"
    input_dir.mkdir()
    _write_front(input_dir / "capql_0_test.csv", "capql", 0, "test-env", 0.0)
    _write_front(input_dir / "pgmorl_0_test.csv", "pgmorl", 0, "test-env", 0.2)

    pareto_path, table_csv_path, table_image_path = create_report(
        input_dir,
        allow_partial=True,
        weight_count=5,
    )

    assert pareto_path.stat().st_size > 0
    assert table_image_path.stat().st_size > 0
    with table_csv_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert set(rows[0]) == {"environment", "algorithm", "HV ↑", "EUM ↑", "Sparsity ↓"}
    assert "±" in rows[0]["HV ↑"]
