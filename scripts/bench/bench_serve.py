#!/usr/bin/env python3
"""Streaming speed client for an OpenAI-compatible chat server: vLLM, SGLang or Dromos.

Decode runs: N concurrent streams, one per unique ~128-token prompt, greedy (temperature 0),
max_tokens 256, ignore_eos, enable_thinking false. All N streams are sent at once.
Prefill run: one stream, a unique ~4096-token prompt, 16 tokens generated.

Each configuration runs one warm-up round and then the measured rounds; the report gives medians.
Per round: TTFT p50 and p90 over the streams, per-stream decode rate (tokens after the first over the
time from the first to the last token), aggregate output tokens per second (all output tokens over the
time from the first request sent to the last token received), and the tokens each stream returned.

    python bench_serve.py --url http://127.0.0.1:8011 --model-dir <model folder> --label vllm-nvfp4 \
        --out result.json --streams 1,8,32 --rounds 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path

import aiohttp
from tokenizers import Tokenizer

WORDS = (
    "river stone window garden paper engine market silver winter forest morning letter bridge candle "
    "harbor pencil orbit meadow kettle lantern compass thunder velvet copper marble ribbon anchor "
    "signal basket canyon feather glacier hammer island jacket ladder mirror needle orchard pepper "
    "quarry rocket saddle timber umbrella valley wagon yarn zephyr acorn beacon cinder dune ember "
    "fjord geyser harvest ivory jasmine kelp lilac mosaic nectar oasis prism quill raven sapphire "
    "tundra urchin vessel willow xylem yonder ziggurat amber brook cobble delta estuary flint gale "
    "hollow inlet juniper knoll lagoon meridian nimbus ochre plateau quartz ridge summit thistle "
    "upland vista wetland atlas breeze crater drift eclipse fern grove haze isthmus jetty kiln lever "
    "mesa nook outpost pier ravine spire trail upwind vale weir yard zenith"
).split()


def make_text(tokenizer: Tokenizer, total_tokens: int, overhead: int, rng: random.Random, nonce: str) -> str:
    """Random words until the whole prompt is about total_tokens (chat template overhead included)."""
    target = total_tokens - overhead
    head = f"Reference {nonce}: "
    tail = " Continue the text above as a story, without stopping."
    words: list[str] = []

    def count() -> int:
        return len(tokenizer.encode(head + " ".join(words) + tail, add_special_tokens=False).ids)

    while True:
        deficit = target - count()
        if deficit <= 0:
            break
        # about 1.3 tokens a word, so half the deficit in words never overshoots by much
        words.extend(rng.choice(WORDS) for _ in range(max(1, deficit // 2)))
    return head + " ".join(words) + tail


def percentile(values: list[float], q: float) -> float:
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]


async def one_stream(session, url, model, prompt, max_tokens, t_start):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    first = last = None
    chunks = 0
    usage_tokens = None
    prompt_tokens = None
    finish = None
    async with session.post(url + "/v1/chat/completions", json=body) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage_tokens = obj["usage"]["completion_tokens"]
                prompt_tokens = obj["usage"]["prompt_tokens"]
            for choice in obj.get("choices", []):
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                if choice.get("delta", {}).get("content"):
                    now = time.perf_counter()
                    first = first if first is not None else now
                    last = now
                    chunks += 1
    tokens = usage_tokens if usage_tokens is not None else chunks
    return {
        "tokens": tokens,
        "tokens_by_chunks": chunks,
        "prompt_tokens": prompt_tokens,
        "finish": finish,
        "ttft_s": (first - t_start) if first is not None else None,
        "decode_tok_s": ((tokens - 1) / (last - first)) if (first is not None and tokens > 1 and last > first) else None,
        "last": last,
    }


async def calibrate(session, url, model, tokenizer) -> int:
    """Chat-template tokens around the user text: prompt tokens of 'a' minus the tokens of 'a'."""
    body = {"model": model, "messages": [{"role": "user", "content": "a"}], "max_tokens": 1,
            "temperature": 0, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
    async with session.post(url + "/v1/chat/completions", json=body) as resp:
        resp.raise_for_status()
        prompt_tokens = (await resp.json())["usage"]["prompt_tokens"]
    return prompt_tokens - len(tokenizer.encode("a", add_special_tokens=False).ids)


async def decode_round(url, model, tokenizer, streams, rng, max_tokens, prompt_tokens, overhead, tag):
    prompts = [make_text(tokenizer, prompt_tokens, overhead, rng, f"{tag}-s{i}-{rng.random():.12f}")
               for i in range(streams)]
    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        t_start = time.perf_counter()
        results = await asyncio.gather(*(one_stream(session, url, model, p, max_tokens, t_start) for p in prompts))
    t_end = max(r["last"] for r in results if r["last"] is not None)
    total = sum(r["tokens"] for r in results)
    ttfts = [r["ttft_s"] for r in results]
    decodes = [r["decode_tok_s"] for r in results if r["decode_tok_s"] is not None]
    return {
        "streams": streams,
        "aggregate_tok_s": total / (t_end - t_start),
        "wall_s": t_end - t_start,
        "output_tokens_total": total,
        "tokens_per_stream": [r["tokens"] for r in results],
        "prompt_tokens_per_stream": [r["prompt_tokens"] for r in results],
        "finish_reasons": sorted({str(r["finish"]) for r in results}),
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p90_s": percentile(ttfts, 90),
        "decode_tok_s_per_stream_median": statistics.median(decodes) if decodes else None,
        "decode_tok_s_per_stream_mean": statistics.fmean(decodes) if decodes else None,
    }


async def prefill_round(url, model, tokenizer, rng, prompt_tokens, overhead, gen_tokens, tag):
    prompt = make_text(tokenizer, prompt_tokens, overhead, rng, f"{tag}-prefill-{rng.random():.12f}")
    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        t_start = time.perf_counter()
        result = await one_stream(session, url, model, prompt, gen_tokens, t_start)
    return {"ttft_s": result["ttft_s"], "prompt_tokens": result["prompt_tokens"],
            "tokens": result["tokens"], "finish": result["finish"]}


def median_of(rounds, key):
    values = [r[key] for r in rounds if r.get(key) is not None]
    return statistics.median(values) if values else None


async def main_async(args):
    base = args.url.rstrip("/")
    async with aiohttp.ClientSession() as session:
        async with session.get(base + "/v1/models") as resp:
            resp.raise_for_status()
            model = (await resp.json())["data"][0]["id"]
    tokenizer = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))
    rng = random.Random(args.seed)
    async with aiohttp.ClientSession() as session:
        overhead = await calibrate(session, base, model, tokenizer)
    report = {"chat_template_overhead_tokens": overhead,"label": args.label, "url": base, "model": model, "max_tokens": args.max_tokens,
              "prompt_tokens_target": args.prompt_tokens, "rounds": args.rounds, "warmup": args.warmup,
              "decode": {}, "prefill": None}

    for streams in args.streams:
        measured = []
        for r in range(args.warmup + args.rounds):
            result = await decode_round(base, model, tokenizer, streams, rng, args.max_tokens,
                                        args.prompt_tokens, overhead, f"{args.label}-n{streams}-r{r}")
            result["warmup"] = r < args.warmup
            print(f"[{args.label}] streams={streams} round={r} warmup={result['warmup']} "
                  f"agg={result['aggregate_tok_s']:.1f} tok/s ttft_p50={result['ttft_p50_s']:.2f}s "
                  f"tokens={min(result['tokens_per_stream'])}..{max(result['tokens_per_stream'])} "
                  f"finish={result['finish_reasons']}", flush=True)
            if not result["warmup"]:
                measured.append(result)
        report["decode"][str(streams)] = {
            "rounds": measured,
            "median": {k: median_of(measured, k) for k in
                       ("aggregate_tok_s", "ttft_p50_s", "ttft_p90_s",
                        "decode_tok_s_per_stream_median", "wall_s")},
            "tokens_per_stream_min": min(min(m["tokens_per_stream"]) for m in measured),
            "tokens_per_stream_max": max(max(m["tokens_per_stream"]) for m in measured),
        }

    prefill = []
    prefill_error = None
    try:
        for r in range(args.warmup + args.rounds):
            result = await prefill_round(base, model, tokenizer, rng, args.prefill_tokens, overhead, 16,
                                         f"{args.label}-r{r}")
            result["warmup"] = r < args.warmup
            print(f"[{args.label}] prefill round={r} warmup={result['warmup']} ttft={result['ttft_s']:.2f}s "
                  f"prompt_tokens={result['prompt_tokens']} tokens={result['tokens']}", flush=True)
            prefill.append(result)
    except Exception as exc:  # a server that cannot prefill 4K tokens is a result, not a crash of the run
        prefill_error = f"{type(exc).__name__}: {exc}"
        print(f"[{args.label}] prefill FAILED: {prefill_error}", flush=True)
    measured = [p for p in prefill if not p["warmup"]]
    report["prefill"] = {
        "prompt_tokens_target": args.prefill_tokens,
        "rounds": measured,
        "error": prefill_error,
        "median_ttft_s": statistics.median(p["ttft_s"] for p in measured) if measured else None,
        "prompt_tokens": measured[0]["prompt_tokens"] if measured else None,
        "tokens": measured[0]["tokens"] if measured else None,
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"[{args.label}] wrote {args.out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--model-dir", required=True, help="folder with tokenizer.json, for prompt lengths")
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--streams", default="1,8,32")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--prompt-tokens", type=int, default=128)
    p.add_argument("--prefill-tokens", type=int, default=4096)
    p.add_argument("--seed", type=int, default=20261129)
    args = p.parse_args()
    args.streams = [int(x) for x in args.streams.split(",")]
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
