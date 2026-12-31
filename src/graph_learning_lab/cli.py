"""Terminal entry point for the lab."""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .data import edge_csv
from .diffusion import pagerank
from .links import local_scores
from .study import run


def inspect_csv(path, top):
    names, a = edge_csv(path)
    rank = pagerank(a)
    print(f"{len(names)} nodes, {int(a.sum() / 2)} unique undirected edges")
    print("Top nodes by PageRank")
    for i in np.argsort(-rank, kind="stable")[:top]:
        print(f"  {names[i]}  {rank[i]:.5f}  degree {int(a[i].sum())}")
    scores = local_scores(a)["adamic_adar"]
    i, j = np.nonzero(np.triu((a == 0) & (scores > 0), 1))
    print(f"Unlinked pairs with a common neighbor ({len(i)} candidates)")
    for k in np.argsort(-scores[i, j], kind="stable")[:top]:
        print(f"  {names[i[k]]}  +  {names[j[k]]}  Adamic-Adar {scores[i[k], j[k]]:.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    study = commands.add_parser("run", help="Train models and write a benchmark folder")
    study.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help="Distinct seeds, default 7 19 41 or just 7 for quick",
    )
    study.add_argument("--out", type=Path, help="New directory, default runs/<timestamp>")
    study.add_argument("--quick", action="store_true", help="Reduced budgets for a smoke test")
    audit = commands.add_parser("audit-links", help="Compare frozen scores on matched nonedges")
    audit.add_argument(
        "--seeds", nargs="+", type=int, help="Default 101 through 120, or 101 102 for quick"
    )
    audit.add_argument(
        "--repeats", type=int, help="Candidate draws per graph, default 20 or 2 for quick"
    )
    audit.add_argument("--out", type=Path, help="New directory, default runs/audit-<timestamp>")
    audit.add_argument("--quick", action="store_true", help="Use shorter training budgets")
    inspect = commands.add_parser(
        "inspect", help="Rank nodes and candidate links in a source,target CSV"
    )
    inspect.add_argument("path", type=Path)
    inspect.add_argument("--top", type=int, default=5)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    try:
        if args.command == "run":
            path = args.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            seeds = args.seeds or ([7] if args.quick else [7, 19, 41])
            rows = run(path, seeds, args.quick)
            print(f"Wrote {len(rows)} metrics to {path}")
        elif args.command == "audit-links":
            from .audit import run as audit_links

            path = args.out or Path("runs") / datetime.now().strftime("audit-%Y%m%d-%H%M%S-%f")
            audit_links(path, args.seeds, args.repeats, args.quick)
            print(f"Wrote link audit to {path / 'report.md'}")
        else:
            if args.top < 1:
                parser.error("--top must be positive")
            inspect_csv(args.path, args.top)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
