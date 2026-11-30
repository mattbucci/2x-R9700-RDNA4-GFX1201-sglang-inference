#!/usr/bin/env python3
"""Paired answer-quality probe for a decoding change: ARC-Challenge (test, 1,172 questions) and HumanEval (164)
through the chat endpoint, greedy, with and without reasoning. One receipt per server boot; `compare` pairs two
receipts question by question (McNemar counts, and the answer label's log-probability on the rows without reasoning).

    loopcd_quality_probe.py collect --port 23334 --label on-r1 --data DIR --out on-r1.json
    loopcd_quality_probe.py score on-r1.json --data DIR     # HumanEval programs, each in a bwrap sandbox
    loopcd_quality_probe.py compare off-r1.json on-r1.json [--out summary.json]

DIR holds arc_challenge_test.json ({id, question, labels, texts, answer}) and humaneval_test.json ({id, prompt,
entry_point, test}). Requests run `--workers` at a time, and batched greedy streams are not reproducible between two
boots of one server, so read an arm difference beside a same-arm pair of boots (`compare off-r1.json off-r2.json`).
"""
import argparse, json, math, os, re, resource, subprocess, sys, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

EFFORTS = ("none", "default")
ARC_ASK = "Answer with the label of the correct option only."
HE_ASK = ("Complete the following Python function. Reply with the complete function in one ```python code block and "
          "nothing else.\n\n")
CODE_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


def chat(url, body, timeout=3600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def arc_prompt(q):
    return "\n".join([q["question"], "", *(f"{l}. {t}" for l, t in zip(q["labels"], q["texts"])), "", ARC_ASK])


def label_of(token, labels):
    t = token.strip().strip("*.():`\"'")
    return t if t in labels else None


def parse_label(content, labels):
    m = re.search(r"(?<![A-Za-z0-9])([%s])(?![A-Za-z0-9])" % "".join(labels), content)
    return m.group(1) if m else None


def answer_logprob(tokens, labels, answer):
    """Log-probability of the answer label at the first generated token that is a label (its top list, the
    spellings of one label summed); None when the answer is outside the list."""
    for entry in tokens:
        if label_of(entry.get("token", ""), labels) is None:
            continue
        lps = [t["logprob"] for t in entry.get("top_logprobs") or [] if label_of(t.get("token", ""), labels) == answer]
        if not lps:
            return None
        top = max(lps)
        return top + math.log(sum(math.exp(lp - top) for lp in lps))
    return None


def request(url, content, effort, max_tokens, logprobs):
    body = {"model": "x", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0}
    if effort != "default":
        body["reasoning_effort"] = effort
    if logprobs:
        body.update(logprobs=True, top_logprobs=10)
    r = chat(url, body)
    choice = r["choices"][0]
    message = choice["message"]
    row = {"content": message.get("content") or "", "reasoning_chars": len(message.get("reasoning_content") or ""),
           "tokens": r["usage"]["completion_tokens"], "finish": choice["finish_reason"]}
    return row, (choice.get("logprobs") or {}).get("content") or []


def arc_one(url, q, effort, max_tokens):
    row, tokens = request(url, arc_prompt(q), effort, max_tokens, effort == "none")
    pick = parse_label(row["content"], q["labels"])
    row.update(id=q["id"], pick=pick, correct=pick == q["answer"], content=row["content"][:160])
    if effort == "none":
        row["answer_logprob"] = answer_logprob(tokens, q["labels"], q["answer"])
    return row


def he_one(url, item, effort, max_tokens):
    row, _ = request(url, HE_ASK + item["prompt"], effort, max_tokens, False)
    row["id"] = item["id"]
    return row


def collect(a):
    url = f"http://127.0.0.1:{a.port}/v1/chat/completions"
    arc = json.load(open(os.path.join(a.data, "arc_challenge_test.json")))[: a.limit or None]
    he = json.load(open(os.path.join(a.data, "humaneval_test.json")))[: a.limit or None]
    out = {"label": a.label, "workers": a.workers, "temperature": 0, "sections": {}, "seconds": {}, "tokens": {}}
    jobs = [(f"arc/{e}", arc_one, arc, e, 16 if e == "none" else a.max_tokens) for e in a.efforts.split(",")]
    jobs += [(f"humaneval/{e}", he_one, he, e, a.max_tokens) for e in a.efforts.split(",")]
    for name, fn, items, effort, max_tokens in jobs:
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            rows = list(ex.map(lambda item: fn(url, item, effort, max_tokens), items))
        out["sections"][name] = rows
        out["seconds"][name] = round(time.time() - t0, 1)
        out["tokens"][name] = sum(r["tokens"] for r in rows)
        line = f"{a.label} {name}: {len(rows)} rows, {out['tokens'][name]} tokens, {out['seconds'][name]} s"
        if name.startswith("arc/"):
            line += f", correct {sum(r['correct'] for r in rows)}, no label {sum(r['pick'] is None for r in rows)}"
        line += f", length finishes {sum(r['finish'] == 'length' for r in rows)}, reasoning chars {sum(r['reasoning_chars'] for r in rows)}"
        print(line, flush=True)
    json.dump(out, open(a.out + ".tmp", "w"))
    os.replace(a.out + ".tmp", a.out)


def extract_code(content):
    blocks = CODE_FENCE.findall(content)
    return max(blocks, key=len) if blocks else content


def assemble_program(prompt, code, entry_point):
    """The chat answer may restate the whole function or give only the body."""
    if re.search(r"^\s*def\s+" + re.escape(entry_point) + r"\s*\(", code, re.M):
        return prompt.split("def " + entry_point)[0] + "\n" + code
    return prompt + code


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))


def sandboxed(program, timeout):
    """Run a generated program with no network, a read-only /usr and an empty /tmp. (passed, last error line)."""
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "prog.py"), "w") as f:
            f.write(program)
        cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--setenv", "PATH", "/usr/bin",
               "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib", "/lib64",
               "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
               "--ro-bind", d, "/work", "--chdir", "/tmp", "/usr/bin/python3", "-I", "/work/prog.py"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, preexec_fn=limits)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        return p.returncode == 0, (p.stderr.strip().splitlines() or [""])[-1][:200]


def run_item(item, content, timeout):
    program = assemble_program(item["prompt"], extract_code(content), item["entry_point"])
    return sandboxed(program + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n", timeout)


def score(a):
    items = {i["id"]: i for i in json.load(open(os.path.join(a.data, "humaneval_test.json")))}
    for path in a.files:
        receipt = json.load(open(path))
        for name, rows in receipt["sections"].items():
            if not name.startswith("humaneval/"):
                continue
            with ThreadPoolExecutor(a.workers) as ex:
                got = list(ex.map(lambda r: run_item(items[r["id"]], r["content"], a.timeout), rows))
            for r, (ok, err) in zip(rows, got):
                r["correct"], r["error"] = ok, err
            print(f"{receipt['label']} {name}: passed {sum(r['correct'] for r in rows)} of {len(rows)}", flush=True)
        json.dump(receipt, open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)


def mcnemar(b, c):
    """Exact two-sided p of b against c discordant pairs."""
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def pair(x, y):
    assert [r["id"] for r in x] == [r["id"] for r in y]
    if any("correct" not in r for r in x + y):
        return {"rows": len(x), "scored": False}
    only_x = sum(p["correct"] and not q["correct"] for p, q in zip(x, y))
    only_y = sum(q["correct"] and not p["correct"] for p, q in zip(x, y))
    out = {"rows": len(x), "correct": [sum(r["correct"] for r in x), sum(r["correct"] for r in y)],
           "percent": [round(100 * sum(r["correct"] for r in rows) / len(rows), 2) for rows in (x, y)],
           "only_first": only_x, "only_second": only_y, "mcnemar_p": round(mcnemar(only_x, only_y), 4),
           "same_text": sum(p["content"] == q["content"] for p, q in zip(x, y)),
           "tokens": [sum(r["tokens"] for r in x), sum(r["tokens"] for r in y)],
           "length_finishes": [sum(r["finish"] == "length" for r in rows) for rows in (x, y)]}
    if "pick" in x[0]:
        out["same_pick"] = sum(p["pick"] == q["pick"] for p, q in zip(x, y))
    lps = [(p["answer_logprob"], q["answer_logprob"]) for p, q in zip(x, y)
           if p.get("answer_logprob") is not None and q.get("answer_logprob") is not None]
    if lps:
        d = [v - u for u, v in lps]
        mean = sum(d) / len(d)
        sd = math.sqrt(sum((v - mean) ** 2 for v in d) / max(len(d) - 1, 1))
        out["answer_logprob"] = {"pairs": len(lps), "mean": [round(sum(u for u, _ in lps) / len(lps), 4), round(sum(v for _, v in lps) / len(lps), 4)],
                                 "mean_difference": round(mean, 4), "standard_error": round(sd / math.sqrt(len(d)), 4),
                                 "identical": sum(u == v for u, v in lps)}
    return out


def compare(a):
    x, y = (json.load(open(f)) for f in a.files)
    out = {"first": x["label"], "second": y["label"], "sections": {n: pair(x["sections"][n], y["sections"][n])
                                                                    for n in x["sections"] if n in y["sections"]}}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--port", type=int, default=23334)
    c.add_argument("--label", required=True)
    c.add_argument("--data", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--efforts", default=",".join(EFFORTS))
    c.add_argument("--workers", type=int, default=32)
    c.add_argument("--max-tokens", type=int, default=4096)
    c.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+")
    s.add_argument("--data", required=True)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--timeout", type=float, default=30)
    p = sub.add_parser("compare")
    p.add_argument("files", nargs=2)
    p.add_argument("--out", default="")
    a = ap.parse_args()
    {"collect": collect, "score": score, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
