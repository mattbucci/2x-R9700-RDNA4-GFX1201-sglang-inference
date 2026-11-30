#!/usr/bin/env python3
"""Campaign A/B + re-bench decode driver: N runs per context, median across runs.

Reuses measure_decode_curve's exact stream_tpot/build_prompt (completion-token-
counted decode TPOT, actual input tokens, counts reasoning_content) but repeats
each context `--runs` times and reports median/min/max so A/B points are
reverse-confirmable.

--out           writes the raw per-run JSON (all runs preserved) to a scratch path.
--results-json  merges the medians into benchmarks/<slug>/results.json in the exact
                schema generate_charts.py reads (context_sweep: context/input_len/
                tpot_ms/tok_per_sec), preserving other keys.

Used by fleet_rebench.sh for the Phase-0 fleet re-bench and for per-model A/Bs.
"""
import argparse, json, os, sys, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_decode_curve as mdc  # noqa: E402
import requests  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--contexts", required=True, help="comma list of approx input tokens")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--maxtok", type=int, default=80)
    ap.add_argument("--think-off", action="store_true")
    ap.add_argument("--ignore-eos", action="store_true",
                    help="decode exactly --maxtok steps in every arm. Required for "
                         "kernel A/Bs whose change perturbs decode numerics and moves "
                         "the EOS point (e.g. num_kv_splits), which otherwise makes "
                         "arms decode different lengths and compare different work. "
                         "Kernel isolation only -- not a user-facing rate.")
    ap.add_argument("--sampling", default="",
                    help="key=value,... request fields replacing temperature 0, e.g. "
                         "temperature=1.0,top_p=0.95,top_k=20,seed=7. The text then differs "
                         "between runs and arms, so pair it with --ignore-eos.")
    ap.add_argument("--reasoning-effort", default="",
                    help="request field for templates that read it (Inkling 2: none decodes answer rows only)")
    ap.add_argument("--label", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--results-json", default="",
                    help="merge medians into this results.json (generate_charts schema)")
    a = ap.parse_args()

    base = f"http://localhost:{a.port}"
    model = requests.get(base + "/v1/models", timeout=30).json()["data"][0]["id"]
    requests.post(base + "/v1/chat/completions", timeout=120,
                  json={"model": model, "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 8, "temperature": 0})

    sampling = {}
    for item in filter(None, a.sampling.split(",")):
        key, value = item.split("=", 1)
        sampling[key.strip()] = float(value) if "." in value else int(value)
    if a.reasoning_effort:
        sampling["reasoning_effort"] = a.reasoning_effort
    ctxs = [int(c) for c in a.contexts.split(",") if c.strip()]
    rows = []
    for c in ctxs:
        prompt = mdc.build_prompt(c)
        tpss, tpots, pts, cts, ttfts, sample = [], [], [], [], [], ""
        vcs, decs, shas, pcs, gaps = [], [], [], [], []
        for r in range(a.runs):
            det = {}
            ms, tps, pt, ct, s, ttft = mdc.stream_tpot(
                base, model, prompt, a.maxtok, a.think_off, a.ignore_eos, sampling or None, det
            )
            tpss.append(tps); tpots.append(ms); pts.append(pt or c); cts.append(ct); sample = s
            vcs.append(det.get("spec_verify_ct"))
            decs.append(round(det["decode_s"], 4) if det.get("decode_s") is not None else None)
            shas.append((det.get("text_sha256") or "")[:12])
            pcs.append(det.get("pieces"))
            gaps.append(round(det["median_gap_ms"], 2) if det.get("median_gap_ms") is not None else None)
            if ttft is not None:
                ttfts.append(ttft)
            print(
                f"  ctx~{c} run{r+1}: pt={pt} ct={ct} verify={vcs[-1]} "
                f"{tps:.2f} tok/s ({ms:.1f}ms)",
                flush=True,
            )
        median_tpot = statistics.median(tpots)
        # Keep the published pair mathematically consistent even for an even
        # run count, where median(1 / TPOT) != 1 / median(TPOT).
        med = 1000.0 / median_tpot if median_tpot else 0.0
        row = {"context": c, "input_len": int(statistics.median(pts)),
               "runs_tps": [round(x, 2) for x in tpss], "median_tps": round(med, 3),
               "min_tps": round(min(tpss), 3), "max_tps": round(max(tpss), 3),
               "runs_completion_tokens": cts,
               # Speculative servers: verify cycles per run (None without a drafter), the first-event-to-finish
               # decode interval the rate is taken over, and a digest of the full text, so a cell splits into
               # cycle time and tokens per cycle and two runs of one token count can be told apart.
               "runs_verify_ct": vcs, "runs_decode_s": decs, "runs_text_sha": shas,
               # Non-empty text events per run and the median gap between them (one event per scheduler step:
               # the cycle time of a speculative server, the token time without a drafter).
               "runs_pieces": pcs, "runs_median_gap_ms": gaps,
               "median_tpot_ms": round(median_tpot, 2), "sample": sample,
               # warm-cache first-token time (the prompt is re-sent per run, so runs 2+ hit the radix cache)
               "median_ttft_ms": round(statistics.median(ttfts), 1) if ttfts else None}
        rows.append(row)
        print(f"  ctx~{c}: MEDIAN {med:.3f} tok/s  input_len~{row['input_len']}  "
              f"[{row['min_tps']:.2f}..{row['max_tps']:.2f}]  sample={sample!r}", flush=True)

    result = {"label": a.label, "tag": a.tag, "note": a.note, "port": a.port,
              "maxtok": a.maxtok, "runs": a.runs, "sampling": sampling or None,
              "ignore_eos": a.ignore_eos, "points": rows}
    print("JSON " + json.dumps(result), flush=True)

    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(result, open(a.out, "w"), indent=2)
        print("wrote raw " + a.out, flush=True)

    if a.results_json:
        rj = {}
        if os.path.exists(a.results_json):
            try:
                rj = json.load(open(a.results_json))
            except Exception:
                rj = {}
        if a.label:
            rj["model"] = a.label
        rj.setdefault("model", a.label)
        rj["engine"] = rj.get("engine", "SGLang")
        rj["hardware"] = rj.get("hardware", "2x R9700 TP=2")
        rj["method"] = (
            f"completion-token-counted streaming TPOT median "
            f"(decode_ab, {a.runs}-run)"
        )
        if a.tag:
            rj["timestamp"] = a.tag
        if a.note:
            rj["note"] = a.note
        rj["output_tokens"] = a.maxtok
        # shared docs-check schema (results-fields.json): actual_input_tokens duplicates input_len (the field the charts
        # read), ttft_ms is the median first-token time of the streamed runs (warm cache after run 1; null if not seen).
        rj["context_sweep"] = [
            {"context": r["context"], "input_len": r["input_len"], "actual_input_tokens": r["input_len"],
             "tpot_ms": r["median_tpot_ms"], "tok_per_sec": r["median_tps"], "ttft_ms": r["median_ttft_ms"]}
            for r in rows]
        # generate_charts.py needs a throughput_sweep. Keep a real multi-
        # concurrency sweep (bench_all_unified) untouched, but refresh the
        # single c=1 point this script synthesizes -- setdefault alone left the
        # qwen38 c=1 point at the pre-graph 16.7 tok/s after the 22.5 re-sweep.
        ts = rj.get("throughput_sweep")
        if not ts or (len(ts) == 1 and ts[0].get("concurrency") == 1):
            rj["throughput_sweep"] = [
                {"concurrency": 1, "throughput": rows[0]["median_tps"],
                 "tpot_ms": rows[0]["median_tpot_ms"], "ttft_ms": 0}]
        os.makedirs(os.path.dirname(a.results_json), exist_ok=True)
        json.dump(rj, open(a.results_json, "w"), indent=2)
        print("wrote results.json " + a.results_json, flush=True)


if __name__ == "__main__":
    main()
