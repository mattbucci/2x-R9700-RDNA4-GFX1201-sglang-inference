#!/usr/bin/env python3
"""Run quality evals across models and generate comparison charts.

Benchmarks: MMLU, HumanEval, LAB-Bench (7 science benchmarks), Needle-in-Haystack
Generates PNG bar charts for the README. Supports resume — cached results are skipped.

Usage:
    # Run evals (start each model server on port 23334 before running):
    python scripts/eval/eval_and_chart.py --run --port 23334 --tag "REAM-30B"
    python scripts/eval/eval_and_chart.py --run --port 23334 --tag "Coder-30B"
    python scripts/eval/eval_and_chart.py --run --port 23334 --tag "REAP-28B"

    # Generate charts from saved results:
    python scripts/eval/eval_and_chart.py --chart

LAB-Bench benchmarks (text-only, futurehouse/lab-bench):
    LitQA2, DbQA, SuppQA, TableQA, ProtocolQA, SeqQA, CloningScenarios
    (FigQA excluded — requires image input)
"""
import argparse
import json
import os
import random
import re
import string
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


def load_dataset(*args, **kwargs):
    """Lazy import so --chart works in an environment without `datasets` (matplotlib-only)."""
    from datasets import load_dataset as _load_dataset

    return _load_dataset(*args, **kwargs)

RESULTS_DIR = Path("benchmarks/quality")


# When True, multiple-choice evals (MMLU, LAB-Bench) ask the server to disable
# thinking via chat_template_kwargs (qwen3-family templates honor enable_thinking).
# Rationale: with a 1024-token MC budget, heavy thinkers burn the whole budget
# inside <think> and return empty content -> scored 0 (observed: Qwen3.8 LAB-Bench
# 0.05 with 15k-char truncated reasoning; MMLU unaffected at 0.84). Non-thinking
# peers (Coder-30B 0.38, Devstral 0.26) already answer directly, so no-think is
# the apples-to-apples condition. Set by --mc-no-think.
MC_NO_THINK = False

# When True, HumanEval goes through /v1/chat/completions (chat template applied,
# answer extracted from the first ```python fence) instead of raw /v1/completions.
# Rationale: instruct-only checkpoints (Gemma 4) degenerate on a raw code prefix
# (observed: repeated docstring quotes to the token cap, 0/30) while the same
# problem is solved through the chat template. Set by --humaneval-chat; the
# results JSON records the condition in `he_mode`.
HE_CHAT = False

# When True, the needle rows ask the server to disable thinking. The needle answer shares the 512-token budget
# with any reasoning, so a row that ends inside <think> reads as a miss; each row records `finish_reason` so that
# case is visible, and the section records the condition in `thinking`. Set by --needle-no-think.
NEEDLE_NO_THINK = False

CODE_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


def extract_code(content):
    """Code from a chat answer: the longest fenced block, else the whole text, minus <think>."""
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    content = re.sub(r"<think>.*", "", content, flags=re.DOTALL)
    blocks = CODE_FENCE.findall(content)
    return max(blocks, key=len) if blocks else content


def assemble_program(prompt, code, entry_point):
    """The chat answer may restate the whole function or give only the body."""
    if re.search(r"^\s*def\s+" + re.escape(entry_point) + r"\s*\(", code, re.M):
        # Keep the prompt's imports/helpers (the model may omit them) ahead of the full function.
        header = prompt.split("def " + entry_point)[0]
        return header + "\n" + code
    return prompt + code


def get_max_tokens(base_url, default=4096):
    """Query model server for max context length."""
    try:
        r = requests.get(base_url.replace("/chat/completions", "/models"), timeout=5).json()
        return r["data"][0].get("max_model_len", default)
    except Exception:
        return default


def mmlu_eval(url, n_samples=200, max_workers=8, max_tokens=4096):
    """MMLU multiple-choice reasoning."""
    ds = load_dataset("cais/mmlu", "all", split="test")
    subjects = sorted(set(ds["subject"]))  # a set of strings iterates in a different order in every process
    per_subject = max(1, n_samples // len(subjects))
    samples = []
    for subj in subjects:
        samples.extend([x for x in ds if x["subject"] == subj][:per_subject])
    samples = samples[:n_samples]
    choices_map = ["A", "B", "C", "D"]
    correct = total = 0

    def eval_one(item):
        q, choices, answer_idx = item["question"], item["choices"], item["answer"]
        prompt = f"Question: {q}\n"
        for i, c in enumerate(choices):
            prompt += f"{choices_map[i]}. {c}\n"
        prompt += "\nAnswer with just the letter (A, B, C, or D):"
        try:
            r = requests.post(url, json={"model": "default", "messages": [
                {"role": "user", "content": prompt}
            ], "max_tokens": max_tokens, "temperature": 0,
                **({"chat_template_kwargs": {"enable_thinking": False}} if MC_NO_THINK else {})}, timeout=300).json()
            content = r["choices"][0]["message"]["content"] or ""
            # Strip thinking tags and free-form reasoning preambles
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            matches = re.findall(r"\b[ABCD]\b", content)
            return (matches[-1] if matches else "") == choices_map[answer_idx]
        except Exception:
            return False

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for f in as_completed([ex.submit(eval_one, s) for s in samples]):
            total += 1; correct += f.result()
    return {"correct": correct, "total": total, "accuracy": correct / total if total else 0}


def humaneval_eval(url, n_samples=30, max_workers=4, max_tokens=4096):
    """HumanEval code generation pass@1."""
    ds = list(load_dataset("openai/openai_humaneval", split="test"))[:n_samples]
    passed = total = 0

    def eval_one(item):
        try:
            if HE_CHAT:
                r = requests.post(url, json={"model": "default", "messages": [{"role": "user", "content":
                    "Complete the following Python function. Reply with the complete function in one "
                    "```python code block and nothing else.\n\n" + item["prompt"]}],
                    "max_tokens": min(max_tokens, 4096), "temperature": 0,
                    **({"chat_template_kwargs": {"enable_thinking": False}} if MC_NO_THINK else {})},
                    timeout=300).json()
                code = extract_code(r["choices"][0]["message"]["content"] or "")
                program = assemble_program(item["prompt"], code, item["entry_point"])
            else:
                r = requests.post(url.replace("/chat/completions", "/completions"), json={
                    "prompt": item["prompt"], "max_tokens": min(max_tokens, 4096), "temperature": 0,
                    "stop": ["\ndef ", "\nclass ", "\n#", "\nif __name__"],
                }, timeout=60).json()
                comp = re.sub(r"<think>.*?</think>", "", r["choices"][0]["text"], flags=re.DOTALL)
                comp = re.sub(r"<think>.*", "", comp, flags=re.DOTALL)
                program = item["prompt"] + comp
            g = {}
            exec(program + "\n" + item["test"], g)
            g["check"](g[item["entry_point"]])
            return True
        except Exception:
            return False

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for f in as_completed([ex.submit(eval_one, s) for s in ds]):
            total += 1; passed += f.result()
    return {"passed": passed, "total": total, "pass_rate": passed / total if total else 0}


def shuffled_options(question, ideal, distractors):
    """Answer options in an order fixed by the question text. `hash()` of a string is salted per process, so
    seeding with it gave every eval run its own option order: the same model at temperature 0 was asked a
    different prompt each time."""
    options = [ideal] + list(distractors)
    random.Random(zlib.crc32(question.encode("utf-8"))).shuffle(options)
    return options


LAB_BENCH_BENCHMARKS = ["LitQA2", "DbQA", "SuppQA", "TableQA", "ProtocolQA", "SeqQA", "CloningScenarios"]
# FigQA excluded — requires image input (VL models only)


def labbench_eval(url, bench_name, n_samples=50, max_workers=1, max_tokens=4096):
    """Run a single LAB-Bench text-only benchmark."""
    ds = list(load_dataset("futurehouse/lab-bench", name=bench_name, split="train"))
    if n_samples and n_samples < len(ds):
        ds = random.Random(42).sample(ds, n_samples)  # the same rows as the earlier global seed picked
    correct = total = 0

    def eval_one(item):
        q = item["question"]
        ideal = item["ideal"]
        distractors = item.get("distractors") or []
        if not distractors:
            return None  # skip items with no options
        options = shuffled_options(q, ideal, distractors)
        choices_map = list(string.ascii_uppercase[:len(options)])
        correct_letter = choices_map[options.index(ideal)]

        prompt = f"Question: {q}\n\nOptions:\n"
        for i, opt in enumerate(options):
            prompt += f"{choices_map[i]}. {opt}\n"
        prompt += "\nAnswer with just the letter:"

        try:
            r = requests.post(url, json={"model": "default", "messages": [
                {"role": "user", "content": prompt}
            ], "max_tokens": max_tokens, "temperature": 0,
                **({"chat_template_kwargs": {"enable_thinking": False}} if MC_NO_THINK else {})}, timeout=300).json()
            content = r["choices"][0]["message"]["content"] or ""
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            matches = re.findall(r"\b[A-Z]\b", content)
            return (matches[-1] if matches else "") == correct_letter
        except Exception:
            return False

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for f in as_completed([ex.submit(eval_one, s) for s in ds]):
            result = f.result()
            if result is not None:
                total += 1; correct += result
    return {"correct": correct, "total": total, "accuracy": correct / total if total else 0}


def labbench_suite(url, n_samples=50, max_workers=1, max_tokens=4096):
    """Run all text-only LAB-Bench benchmarks."""
    results = {}
    for bench in LAB_BENCH_BENCHMARKS:
        print(f"    {bench}...", end=" ", flush=True)
        r = labbench_eval(url, bench, n_samples=n_samples, max_workers=max_workers, max_tokens=max_tokens)
        results[bench] = r
        print(f"{r['accuracy']:.1%} ({r['correct']}/{r['total']})")
    # Overall average
    total_correct = sum(r["correct"] for r in results.values())
    total_n = sum(r["total"] for r in results.values())
    results["_overall"] = {"correct": total_correct, "total": total_n, "accuracy": total_correct / total_n if total_n else 0}
    return results


def needle_eval(url, lengths=[1024, 4096, 16384, 65536], max_tokens=4096):
    """Needle-in-a-haystack at various context lengths."""
    unit = "The quick brown fox jumps over the lazy dog. "
    needle = "The secret password is: BANANA42."
    # Needle answers are short — cap at 512 regardless of model context
    needle_budget = min(max_tokens, 512)
    results = []
    for ctx in lengths:
        mid = ctx * 2
        # Repeat the filler per length: a fixed 4,500-character filler made every row past ~2.3K the same prompt.
        filler = unit * (mid // len(unit) + 1)
        haystack = filler[:mid] + "\n" + needle + "\n" + filler[:mid]
        prompt = haystack[:ctx * 4] + "\n\nWhat is the secret password? Answer with just the password."
        row = {"context": ctx, "found": False, "prompt_tokens": None}
        try:
            r = requests.post(url, json={"model": "default", "messages": [
                {"role": "user", "content": prompt}
            ], "max_tokens": needle_budget, "temperature": 0,
                **({"chat_template_kwargs": {"enable_thinking": False}} if NEEDLE_NO_THINK else {})},
                timeout=600).json()
            if "choices" not in r:
                # A refused request (a prompt past the served context, for one) is not a retrieval miss: say why.
                row["error"] = str(r.get("message") or r.get("error") or r)[:200]
            else:
                choice = r["choices"][0]
                usage = r.get("usage") or {}
                row["found"] = "BANANA42" in (choice["message"]["content"] or "")
                row["prompt_tokens"] = usage.get("prompt_tokens")
                row["completion_tokens"] = usage.get("completion_tokens")
                row["finish_reason"] = choice.get("finish_reason")
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"[:200]
        results.append(row)
    return {"results": results, "haystack": "full", "thinking": "off" if NEEDLE_NO_THINK else "template default",
            "score": sum(r["found"] for r in results) / len(results)}


def needle_score(result):
    """Needle score of a result file, or None for a section measured with the capped filler (no `haystack: full`
    marker): every row past about 2.3K tokens was then the same 2K-token prompt, so its score is not a depth result."""
    section = result.get("needle") or {}
    if section.get("haystack") != "full" or not section.get("results"):
        return None
    return section.get("score")


def run_needle_only(port, tag, needle_lengths=(1024, 4096, 16384, 65536)):
    """Re-measure the needle section of an existing result file. Every other section and the mode records stay as
    measured, so a tag whose other sections ran under different flags is not re-run or relabelled. A request that
    failed is not written as a miss: the file is left untouched."""
    url = f"http://localhost:{port}/v1/chat/completions"
    outfile = RESULTS_DIR / f"{tag.replace(' ', '_')}.json"
    if not outfile.exists():
        raise SystemExit(f"--needle-only needs an existing result file: {outfile}")
    with open(outfile) as f:
        results = json.load(f)
    mc_budget = min(1024, get_max_tokens(url) - 512)
    print(f"Needle only: {tag} ({list(needle_lengths)})")
    section = needle_eval(url, list(needle_lengths), max_tokens=mc_budget)
    for r in section["results"]:
        print(f"  {r['context']:>6d}: {'found' if r['found'] else 'missed'}  prompt_tokens={r['prompt_tokens']}"
              f"  finish={r.get('finish_reason')}  completion_tokens={r.get('completion_tokens')}")
    failed = [(r["context"], r.get("error")) for r in section["results"] if r["prompt_tokens"] is None]
    if failed:
        raise SystemExit(f"needle requests failed at {failed}: {outfile} left as it was")
    section["measured"] = time.strftime("%Y-%m-%d %H:%M")
    results["needle"] = section
    with open(outfile, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Needle: {section['score']:.1%}, saved to {outfile}")
    return results


def run_eval(port, tag, mmlu_n=200, he_n=30, labbench_n=50, needle_lengths=[1024, 4096, 16384, 65536], workers=1):
    """Run all benchmarks and save results."""
    url = f"http://localhost:{port}/v1/chat/completions"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    max_ctx = get_max_tokens(url)
    # MC budget: 1024 tokens — enough for <think> reasoning + answer letter.
    # Matches 3090 sister repo. Think-tagged models stop at ~100-500 tokens;
    # untagged models get capped to prevent runaway 4-min generations.
    # Code budget: 4096 — stop sequences handle most cases.
    code_budget = min(4096, max_ctx - 512)
    mc_budget = min(1024, max_ctx - 512)
    print(f"{'=' * 50}")
    print(f"Quality Eval: {tag} (workers={workers}, max_context={max_ctx})")
    print(f"  MC budget: {mc_budget} tokens, Code budget: {code_budget} tokens")
    print(f"{'=' * 50}")

    outfile = RESULTS_DIR / f"{tag.replace(' ', '_')}.json"
    # Resume from partial results if available
    if outfile.exists():
        results = json.load(open(outfile))
        results["timestamp"] = time.strftime("%Y-%m-%d %H:%M")
        results.setdefault("max_context", max_ctx)  # a file started by --needle-only on a bare tag has none
    else:
        results = {"tag": tag, "timestamp": time.strftime("%Y-%m-%d %H:%M"), "max_context": max_ctx}

    results["mc_mode"] = "no_think" if MC_NO_THINK else "think"

    def save():
        with open(outfile, "w") as f:
            json.dump(results, f, indent=2)

    if "mmlu" not in results or results["mmlu"].get("total", 0) == 0:
        print(f"\nMMLU ({mmlu_n} samples)...")
        results["mmlu"] = mmlu_eval(url, mmlu_n, max_workers=workers, max_tokens=mc_budget)
        print(f"  {results['mmlu']['accuracy']:.1%}")
        save()
    else:
        print(f"\nMMLU: {results['mmlu']['accuracy']:.1%} (cached)")

    he_mode = "chat" if HE_CHAT else "completion"
    cached_he = results.get("humaneval", {}).get("total", 0) > 0 and results.get("he_mode", "completion") == he_mode
    if not cached_he:
        if results.get("humaneval", {}).get("total", 0) > 0:
            # keep the other condition's cell beside the new one instead of overwriting it
            results[f"humaneval_{results.get('he_mode', 'completion')}"] = results["humaneval"]
        print(f"\nHumanEval ({he_n} samples, {he_mode})...")
        results["humaneval"] = humaneval_eval(url, he_n, max_workers=workers, max_tokens=code_budget)
        results["he_mode"] = he_mode
        print(f"  {results['humaneval']['pass_rate']:.1%}")
        save()
    else:
        print(f"\nHumanEval: {results['humaneval']['pass_rate']:.1%} (cached)")

    if "labbench" not in results or not results["labbench"].get("_overall"):
        print(f"\nLAB-Bench ({labbench_n} samples per benchmark, {len(LAB_BENCH_BENCHMARKS)} benchmarks)...")
        results["labbench"] = labbench_suite(url, n_samples=labbench_n, max_workers=workers, max_tokens=mc_budget)
        print(f"  Overall: {results['labbench']['_overall']['accuracy']:.1%}")
        save()
    else:
        lb = results["labbench"]
        print(f"\nLAB-Bench: {lb['_overall']['accuracy']:.1%} (cached)")
        for bench in LAB_BENCH_BENCHMARKS:
            if bench in lb:
                print(f"    {bench}: {lb[bench]['accuracy']:.1%}")

    # Sections without haystack == "full" were measured with the capped filler (every row a ~2K-token prompt): re-run.
    if "needle" not in results or not results["needle"].get("results") or results["needle"].get("haystack") != "full":
        print(f"\nNeedle ({needle_lengths})...")
        results["needle"] = needle_eval(url, needle_lengths, max_tokens=mc_budget)
        for r in results["needle"]["results"]:
            print(f"  {r['context']:>6d}: {'✓' if r['found'] else '✗'}")
        save()
    else:
        print(f"\nNeedle: {results['needle']['score']:.1%} (cached)")

    print(f"\nSaved to {outfile}")
    return results


def generate_charts():
    """Generate PNG comparison charts from saved results."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("pip install matplotlib for charts")
        return

    # Load all results
    results = []
    for f in sorted(RESULTS_DIR.glob("*.json")):
        try:
            r = json.load(open(f))
        except Exception:  # noqa: BLE001
            continue
        # benchmarks/quality also holds needle / cache-hit probe receipts; only eval_and_chart result files carry mmlu
        if isinstance(r, dict) and "tag" in r and "mmlu" in r:
            results.append(r)

    if not results:
        print("No results found. Run evals first.")
        return

    # HumanEval condition differs per file (raw completion vs chat template); say so in the label
    tags = [r["tag"] + (" [HE chat]" if r.get("he_mode") == "chat" else "") for r in results]

    def get_score(r, path, key):
        """Get score, return None if benchmark wasn't run (total=0)."""
        d = r
        for p in path:
            d = d.get(p, {})
        if not d:
            return None
        if isinstance(d, dict) and d.get("total", 0) == 0 and key in ("accuracy", "pass_rate"):
            return None
        return d.get(key)

    mmlu = [get_score(r, ["mmlu"], "accuracy") for r in results]
    he = [get_score(r, ["humaneval"], "pass_rate") for r in results]
    labbench = [get_score(r, ["labbench", "_overall"], "accuracy") for r in results]
    # A capped-filler section reads N/A: its rows are not prompts of the lengths they name.
    needle = [needle_score(r) for r in results]

    benchmarks = [
        ("MMLU (%)", mmlu),
        ("HumanEval pass@1 (%)", he),
        ("LAB-Bench (%)", labbench),
        ("Needle-in-Haystack (%)", needle),
    ]
    # Only show benchmarks that have at least one result
    benchmarks = [(t, d) for t, d in benchmarks if any(v is not None for v in d)]
    n_bench = len(benchmarks)

    fig, axes = plt.subplots(1, n_bench, figsize=(4.5 * n_bench, 5))
    if n_bench == 1:
        axes = [axes]
    fig.suptitle("Quality comparison (2x R9700 RDNA4)", fontsize=14, fontweight="bold")

    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336"][:len(tags)]
    colors = [colors[i % len(colors)] for i in range(len(tags))]  # cycle: more result files than palette entries

    for ax, (title, data) in zip(axes, benchmarks):
        vals = [v * 100 if v is not None else 0 for v in data]
        tested = [v is not None for v in data]
        bar_colors = [colors[i] if tested[i] else "#E0E0E0" for i in range(len(tags))]
        bars = ax.bar(range(len(tags)), vals, color=bar_colors)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(range(len(tags)))
        ax.set_xticklabels(tags, rotation=30, ha="right", fontsize=9)
        ax.set_ylim(0, 110)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for i, (bar, val) in enumerate(zip(bars, vals)):
            if tested[i]:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                        f"{val:.0f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, 2,
                        "N/A", ha="center", va="bottom", fontsize=9, color="#999")

    plt.tight_layout()
    outpath = RESULTS_DIR / "quality_comparison.png"
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    print(f"Chart saved to {outpath}")

    # Print summary table
    print(f"\n{'Model':<20} {'MMLU':>8} {'HumanEval':>10} {'LAB-Bench':>10} {'Needle':>8}")
    print("-" * 60)
    for i, r in enumerate(results):
        m = f"{mmlu[i]*100:.1f}%" if mmlu[i] is not None else "N/A"
        h = f"{he[i]*100:.1f}%" if he[i] is not None else "N/A"
        l = f"{labbench[i]*100:.1f}%" if labbench[i] is not None else "N/A"
        n = f"{needle[i]*100:.1f}%" if needle[i] is not None else "N/A"
        print(f"{tags[i]:<20} {m:>8} {h:>10} {l:>10} {n:>8}")

    # Print LAB-Bench breakdown if available
    has_lb = any(r.get("labbench") for r in results)
    if has_lb:
        print(f"\nLAB-Bench breakdown:")
        header = f"  {'Benchmark':<20}" + "".join(f"{t:>12}" for t in tags)
        print(header)
        print("  " + "-" * (20 + 12 * len(tags)))
        for bench in LAB_BENCH_BENCHMARKS:
            row = f"  {bench:<20}"
            for r in results:
                lb = r.get("labbench", {}).get(bench, {})
                if lb and lb.get("total", 0) > 0:
                    row += f"{lb['accuracy']*100:>11.1f}%"
                else:
                    row += f"{'N/A':>12}"
            print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Run evals")
    parser.add_argument("--chart", action="store_true", help="Generate charts")
    parser.add_argument("--port", type=int, default=23334)
    parser.add_argument("--tag", type=str, default="model")
    parser.add_argument("--mmlu-samples", type=int, default=200)
    parser.add_argument("--humaneval-samples", type=int, default=30)
    parser.add_argument("--labbench-samples", type=int, default=50, help="Samples per LAB-Bench benchmark")
    parser.add_argument("--needle-lengths", type=str, default="1024,4096,16384,65536")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent requests (1 for single-user models)")
    parser.add_argument("--mc-no-think", action="store_true",
                        help="Disable model thinking for MMLU/LAB-Bench via chat_template_kwargs (qwen3-family)")
    parser.add_argument("--humaneval-chat", action="store_true",
                        help="Run HumanEval through the chat template (instruct-only checkpoints degenerate on raw completions)")
    parser.add_argument("--needle-no-think", action="store_true",
                        help="Disable model thinking for the needle rows (recorded in the section as thinking: off)")
    parser.add_argument("--needle-only", action="store_true",
                        help="With --run: re-measure only the needle section of the tag's existing result file")
    args = parser.parse_args()
    MC_NO_THINK = args.mc_no_think
    HE_CHAT = args.humaneval_chat
    NEEDLE_NO_THINK = args.needle_no_think

    if args.run:
        lengths = [int(x) for x in args.needle_lengths.split(",")]
        if args.needle_only:
            run_needle_only(args.port, args.tag, lengths)
        else:
            run_eval(args.port, args.tag, args.mmlu_samples, args.humaneval_samples, args.labbench_samples, lengths,
                     args.workers)

    if args.chart:
        generate_charts()

    if not args.run and not args.chart:
        parser.print_help()
