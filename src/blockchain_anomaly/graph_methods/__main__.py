"""Generate compact method research outputs; never accesses real datasets."""

import csv
from pathlib import Path

from .catalog import catalog, feasibility
from .examples import numerical_examples
from .plots import write_diagrams


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    output = Path("results/graph_methods")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "method_catalog.csv", catalog())
    write_csv(output / "method_feasibility.csv", feasibility())
    write_csv(output / "numerical_examples.csv", numerical_examples())
    write_diagrams(output)


if __name__ == "__main__":
    main()
