"""Run the offline simulation pilot; never overwrite existing artifacts."""
import argparse
import json
from pathlib import Path

from .configuration import Config
from .experiment import pilot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Optional JSON Config overrides")
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37])
    parser.add_argument("--wallets", type=int)
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--pools", type=int)
    parser.add_argument("--transactions", type=int)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--reports", type=Path, default=Path("results/simulation"))
    parser.add_argument("--no-repeat", action="store_true", help="Skip full reproducibility replay")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    for key in ("wallets", "tokens", "pools", "transactions"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = value
    pilot(Config(**settings), args.seeds, args.output, args.reports, repeat=not args.no_repeat)


if __name__ == "__main__":
    main()
