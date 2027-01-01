"""合并 v2 HPO 各分片结果并生成汇总表。"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_hpo import write_summary

SHARDS = ["a", "b", "c", "d"]
N_SPLITS = 10


def main():
    merged, seen = [], set()
    for shard in SHARDS:
        path = HERE / f"hpo_v2_{shard}.jsonl"
        if not path.exists():
            print(f"WARNING: missing shard {path.name}")
            continue
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            record = json.loads(line)
            if "error" in record:
                continue
            key = (record["arm"], record["split_seed"])
            if key in seen:
                continue
            seen.add(key)
            merged.append(record)

    with open(HERE / "hpo_v2_results.jsonl", "w", encoding="utf-8") as handle:
        for record in merged:
            handle.write(json.dumps(record) + "\n")
    print(f"merged records: {len(merged)}", flush=True)
    write_summary(merged, [], HERE / "hpo_v2_summary.csv", N_SPLITS)
    print("MERGE FINISHED", flush=True)


if __name__ == "__main__":
    main()
