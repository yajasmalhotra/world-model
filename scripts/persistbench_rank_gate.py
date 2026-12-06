from __future__ import annotations

import argparse
import json
from math import ceil, isfinite
from pathlib import Path


def permanence_rank_gate(board, score=None):
    if board["score_unit"] not in {"percent", "percentage"}:
        raise ValueError("Expected percentage scores")
    if not board["metrics"] or board["metrics"][0].casefold() != "permanence":
        raise ValueError("Unexpected leaderboard order")
    rows = board["models"]
    if len({row["entry_id"] for row in rows}) != len(rows) or not rows:
        raise ValueError("Need a nonempty leaderboard with unique entries")
    values = sorted([float(row["all"][0]["invisible"]) for row in rows], reverse=True)
    if not all(isfinite(x) and 0 <= x <= 100 for x in values):
        raise ValueError("Invalid aggregate scores")
    if not all(r["all"][0]["valid_cases"]["invisible"] == 2000 for r in rows):
        raise ValueError("Incomplete incumbent coverage")
    count_to_beat = ceil(.9 * len(values))
    boundary = values[len(values)-count_to_beat]
    result = {"incumbents": len(values), "must_strictly_beat": count_to_beat,
              "score_to_exceed": boundary, "leader": values[0]}
    if score is not None:
        if not isfinite(score) or not 0 <= score <= 100:
            raise ValueError("Invalid candidate percentage")
        beat = sum(score > x for x in values)
        result.update(incumbents_beaten=beat, percentile=100*beat/len(values),
                      passes=beat >= count_to_beat)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the current PersistBench public score bar.")
    parser.add_argument("board_json",type=Path)
    parser.add_argument("--candidate",type=float,help="Comparable official score in percent only")
    args = parser.parse_args()
    print(json.dumps(permanence_rank_gate(json.loads(args.board_json.read_text()),args.candidate),indent=2))
