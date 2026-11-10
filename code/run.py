#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from baseline import GROUPS, generate as baseline_generate
from baseline import prepare as baseline_prepare
from baseline import score as baseline_score
from data import build_amharic, prepare, run_nllb
from score import nearest_table, run_score, summarize
from smoke import run_smoke
from steps import run_generate, run_judge, run_oracle, run_retrieve, run_rules
from wiki import build_wiki


def main() -> None:
    parser = argparse.ArgumentParser(description="Memory MT experiments.")
    parser.add_argument(
        "command",
        choices=[
            "wiki",
            "baseline-prepare",
            "baseline-generate",
            "baseline-score",
            "smoke",
            "prepare",
            "nllb",
            "amh",
            "judge",
            "rules",
            "retrieve",
            "generate",
            "oracle",
            "score",
            "summarize",
            "nearest",
        ],
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--nshards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default="qwen")
    parser.add_argument("--group", choices=sorted(GROUPS))
    args = parser.parse_args()
    command = args.command
    if command == "wiki":
        build_wiki()
    elif command == "baseline-prepare":
        baseline_prepare()
    elif command == "baseline-generate":
        if not args.group:
            raise SystemExit("--group is required")
        baseline_generate(args.group, args.limit)
    elif command == "baseline-score":
        baseline_score()
    elif command == "smoke":
        run_smoke(args.model)
    elif command == "prepare":
        prepare()
    elif command == "nllb":
        run_nllb(args.shard, args.nshards, args.limit)
    elif command == "amh":
        build_amharic()
    elif command == "judge":
        run_judge(args.shard, args.nshards, args.limit)
    elif command == "rules":
        run_rules(args.shard, args.nshards, args.limit)
    elif command == "retrieve":
        run_retrieve()
    elif command == "generate":
        run_generate(args.shard, args.nshards, args.model, args.limit)
    elif command == "oracle":
        run_oracle(args.shard, args.nshards)
    elif command == "score":
        run_score(args.shard, args.nshards)
    elif command == "summarize":
        summarize()
    elif command == "nearest":
        nearest_table()


if __name__ == "__main__":
    main()
