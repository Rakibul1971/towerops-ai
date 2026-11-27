"""Run the full TowerOps AI pipeline: generate -> etl -> billing -> ml -> exports."""
import time

from src import billing, etl, exports, generate_data, ml

STEPS = [
    ("1/5 generate synthetic data", generate_data.main),
    ("2/5 ETL into SQLite warehouse", etl.main),
    ("3/5 billing engine", billing.main),
    ("4/5 ML models", ml.main),
    ("5/5 Power BI exports", exports.main),
]


def main() -> None:
    """Execute every step in order and print a status line for each."""
    start = time.time()
    for label, fn in STEPS:
        t0 = time.time()
        print(f"\n=== {label} ===")
        fn()
        print(f"--- OK ({time.time() - t0:.1f}s)")
    print(f"\nPipeline finished in {time.time() - start:.1f}s. Outputs are in ./outputs")


if __name__ == "__main__":
    main()
