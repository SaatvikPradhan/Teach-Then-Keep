"""Roadmap t17: how fast does the type judge label rollouts when served (scripts/measure/judge_server.sh), as the novelty reward
inside RL would call it? Sends N correct Stage 1 solutions (base Math-1.5B on MATH train) at a given concurrency and
reports solutions/s, latency, and agreement with the offline labels from 07_type_judge.py (same prompt and model,
so they should match almost always).

    python src/mindset/judge_bench.py --url http://localhost:8417/v1 --n 1000 --concurrency 256"""
import argparse
import asyncio
import glob
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT, ROOT, read_jsonl  # noqa: E402
from judge import parse_type, type_messages  # noqa: E402


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8417/v1")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--concurrency", type=int, default=256)
    args = ap.parse_args()
    from openai import AsyncOpenAI

    types = json.loads((ROOT / "data" / "types" / "types.json").read_text())["types"]
    ids = {t["id"] for t in types}
    rows = [r for f in sorted(glob.glob(str(OUT / "stage1" / "types_train-s*.jsonl"))) for r in read_jsonl(f)]
    random.Random(0).shuffle(rows)
    rows = rows[: args.n]
    client = AsyncOpenAI(base_url=args.url, api_key="none", timeout=600)
    sem = asyncio.Semaphore(args.concurrency)
    lat = []

    async def one(r):
        async with sem:
            t = time.time()
            out = await client.chat.completions.create(model="judge", messages=type_messages(types, r["problem"], r["response"]),
                                                       temperature=0.0, max_tokens=80)
            lat.append(time.time() - t)
            return parse_type(out.choices[0].message.content, ids)[0]

    t0 = time.time()
    labels = await asyncio.gather(*(one(r) for r in rows))
    dt = time.time() - t0
    agree = sum(a == r["type"] for a, r in zip(labels, rows))
    lat.sort()
    lines = [f"{len(rows)} solutions in {dt:.0f}s = {len(rows) / dt:.2f} solutions/s on one GPU (concurrency {args.concurrency})",
             f"latency median {lat[len(lat) // 2]:.1f}s, p90 {lat[int(0.9 * len(lat))]:.1f}s",
             f"same type as the offline label: {agree}/{len(rows)} ({agree / len(rows):.1%})"]
    (OUT / "stage2" / "judge_bench.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    asyncio.run(main())
