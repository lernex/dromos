#!/usr/bin/env python3
"""Score a slice of RealWorldQA through a running Dromos server (dromos serve), images sent as data URLs.

    dromos serve MODEL --port 8000 &
    tools/m17_vision_eval.py 'REALWORLDQA_DIR/data/test-*.parquet' --server http://127.0.0.1:8000 \
        --n 200 --seed 0 --concurrency 24 --out results.jsonl

The dataset is xai-org/RealworldQA (765 questions, one image each, WEBP). Each question already ends with how to
answer ("Please answer directly with only the letter of the correct option..."), so it is sent as it is, after its
image, in one user message; the model thinks (Metis-1.7's default; --think off answers directly) and the reply's
content is scored. Sampling is the folder's (generation_config.json) unless --temperature is given; --temperature 0
decodes greedily. Its images are
decoded by PIL and sent as PNG, the same pixels training read: Dromos decodes PNG exactly as PIL does. An answer is
right when the reply, with an "Answer:" prefix, surrounding brackets and trailing punctuation taken off, equals the
reference answer ignoring case, or when the reference is an option letter and the reply starts with that letter
followed by a period, a bracket or a space. Needs pyarrow and Pillow. Prints the accuracy and writes one line per
question.

A thinking reply that samples its end of turn inside its reasoning has no content to score. Dromos closes the reasoning
there so the reply goes on to its answer (engine/runtime/think_close.h); the summary counts those replies, and
--close-reasoning off asks for the replies as the model wrote them. Use --concurrency 1 to compare two runs reply for
reply: a batched step's arithmetic depends on what shares it, so which replies end that way changes between runs
(or serve with --batch-invariant).
"""

import argparse
import base64
import concurrent.futures
import glob
import io
import json
import random
import re
import sys
import time
import urllib.request

import pyarrow.parquet as pq
from PIL import Image


def load(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        rows.extend(pq.read_table(f).to_pylist())
    return rows


def png_data_url(image_bytes):
    img = Image.open(io.BytesIO(image_bytes))
    img.load()
    out = io.BytesIO()
    img.save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def normalize(text):
    t = text.strip()
    t = re.sub(r"^(the\s+)?(final\s+)?answer\s*(is)?\s*[:：]?\s*", "", t, flags=re.I)
    t = t.strip().strip("*").strip()
    t = re.sub(r"^[\(\[](.*)[\)\]]$", r"\1", t)
    return t.rstrip(".。!").strip().lower()


def correct(reply, answer):
    r, a = normalize(reply), answer.strip().lower()
    if r == a:
        return True
    return len(a) == 1 and a.isalpha() and re.match(re.escape(a) + r"([\.\)\s:]|$)", r) is not None


def ask(server, model, row, max_tokens, timeout, think, temperature, close_reasoning=True):
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": think},
        **({} if temperature is None else {"temperature": temperature}),
        **({} if close_reasoning else {"close_reasoning": False}),
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": png_data_url(row["image"]["bytes"])}},
            {"type": "text", "text": row["question"]},
        ]}],
    }
    req = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.load(r)
    choice = out["choices"][0]
    return {"content": choice["message"].get("content") or "",
            "reasoning": choice["message"].get("reasoning_content") or "", "finish_reason": choice["finish_reason"],
            "closed_by_engine": bool(choice.get("reasoning_closed_by_engine")),
            "prompt_tokens": out["usage"]["prompt_tokens"], "completion_tokens": out["usage"]["completion_tokens"],
            "seconds": time.time() - t}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parquet", help="glob of the dataset's parquet files")
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--model", help="the served model's name (default: the server's only model)")
    ap.add_argument("--n", type=int, default=200, help="questions, drawn at random with --seed (0: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--first", type=int, help="the first N questions instead of a random draw")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--think", choices=["on", "off"], default="on")
    ap.add_argument("--close-reasoning", choices=["on", "off"], default="on",
                    help="off: replies that end inside their reasoning stay as the model wrote them")
    ap.add_argument("--temperature", type=float, help="default: the folder's sampling (0: greedy)")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--out", help="JSON lines, one per question")
    a = ap.parse_args()

    rows = load(a.parquet)
    idx = list(range(len(rows)))
    if a.first:
        idx = idx[:a.first]
    elif a.n and a.n < len(rows):
        idx = sorted(random.Random(a.seed).sample(idx, a.n))
    model = a.model
    if not model:
        with urllib.request.urlopen(a.server.rstrip("/") + "/v1/models") as r:
            model = json.load(r)["data"][0]["id"]

    results, t0 = [], time.time()
    with concurrent.futures.ThreadPoolExecutor(a.concurrency) as pool:
        futures = {pool.submit(ask, a.server, model, rows[i], a.max_tokens, a.timeout, a.think == "on", a.temperature,
                               a.close_reasoning == "on"): i for i in idx}
        for k, f in enumerate(concurrent.futures.as_completed(futures), 1):
            i = futures[f]
            try:
                r = f.result()
                r["error"] = None
            except Exception as e:  # noqa: BLE001 (a failed request is scored wrong and reported)
                r = {"content": "", "reasoning": "", "finish_reason": "error", "closed_by_engine": False,
                     "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0, "error": str(e)}
            r.update({"index": i, "answer": rows[i]["answer"], "correct": correct(r["content"], rows[i]["answer"])})
            results.append(r)
            if k % 20 == 0 or k == len(idx):
                right = sum(x["correct"] for x in results)
                print("%4d/%d  accuracy %.2f%%  (%.0f s)" % (k, len(idx), 100.0 * right / k, time.time() - t0),
                      flush=True)
    results.sort(key=lambda x: x["index"])
    right = sum(x["correct"] for x in results)
    errors = sum(x["error"] is not None for x in results)
    truncated = sum(x["finish_reason"] == "length" for x in results)
    tokens = [x["completion_tokens"] for x in results if x["error"] is None]
    print("RealWorldQA, think %s, %d questions: %.2f%% (%d right), %d errors, %d hit max_tokens, %.0f tokens a reply on average"
          % (a.think, len(results), 100.0 * right / len(results), right, errors, truncated, sum(tokens) / max(1, len(tokens))))
    closed = [x for x in results if x["closed_by_engine"]]
    unclosed = [x for x in results if x["error"] is None and x["finish_reason"] == "stop" and not x["content"].strip()
                and x["reasoning"].strip()]
    print("reasoning the engine closed: %d (%d of them right); replies that ended inside their reasoning: %d"
          % (len(closed), sum(x["correct"] for x in closed), len(unclosed)))
    if a.out:
        with open(a.out, "w") as f:
            for x in results:
                f.write(json.dumps(x) + "\n")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
