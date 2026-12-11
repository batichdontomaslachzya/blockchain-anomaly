"""Generate publication figures without training models or changing datasets."""
import argparse
from pathlib import Path
from .render import Publication
from .schemes import schemes
from . import classification, other


def run(root, out):
    root, out = Path(root), Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    p = Publication(root,out)
    checks = p.table("cohort_checks")
    if not checks.exact_match.all():
        raise ValueError("Frozen cohort comparison failed")
    schemes(p)
    classification.charts(p)
    other.charts(p)
    p.finish(checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/publication"))
    args = parser.parse_args()
    run(args.root,args.output)


if __name__ == "__main__":
    main()
