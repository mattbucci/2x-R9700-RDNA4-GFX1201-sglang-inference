#!/usr/bin/env python3
"""Drop binary-file stubs from a prediction patch.

    patch_clean.py <predictions.jsonl> <out.jsonl>     cleaned copy, one line per changed row on stdout

`git diff` without `--binary` writes a binary file as a "Binary files a/x and b/x differ" stub. No tool can apply a
stub, and in the Docker scorer the damage goes past that file: strict `git apply` rejects the patch, `git apply
--reject` then applies every text hunk and still exits non-zero, and the last fallback, `patch --batch`, finds those
hunks already applied and reverses them ("Reversed (or previously applied) patch detected! Assuming -R"). The row is
reported as applied and is tested without the session's source change.

A stub is always a whole `diff --git` section, and neither that header nor the stub line can occur inside a hunk
(hunk lines start with a space, +, - or backslash), so the sections are split on the header and the text sections
are kept byte for byte."""
import json, re, sys

_SECTION = re.compile(r"^diff --git ", re.M)
_STUB = re.compile(r"^Binary files (.*) and (.*) differ$", re.M)


def strip_binary_stubs(patch: str) -> tuple[str, list[str]]:
    """Return (patch without binary-stub sections, paths of the dropped files)."""
    if not patch or "Binary files " not in patch:
        return patch, []
    starts = [m.start() for m in _SECTION.finditer(patch)]
    if not starts:
        return patch, []
    kept, dropped = [patch[:starts[0]]], []
    for a, b in zip(starts, starts[1:] + [len(patch)]):
        section = patch[a:b]
        m = _STUB.search(section)
        if m:
            old, new = m.group(1), m.group(2)
            path = new if new != "/dev/null" else old
            dropped.append(path[2:] if path[:2] in ("a/", "b/") else path)
        else:
            kept.append(section)
    return "".join(kept), dropped


def clean_capture(raw: bytes) -> tuple[str, dict[str, list[str]]]:
    """Captured `git diff` bytes -> (prediction text, {"binary": [...], "undecodable": [...]}).

    A file git takes for text (no NUL in its first 8 KB) can still hold bytes that are not UTF-8: Sphinx's
    objects.inv is an ASCII header over a zlib stream. Its hunk cannot be carried in predictions.jsonl, and a
    hunk that cannot apply costs the row its other hunks the same way a binary stub does, so that section
    is dropped as well. Sections are split on the bytes, before any decoding."""
    parts = re.split(rb"(?m)^(?=diff --git )", raw)
    kept, undecodable = [], []
    for part in parts:
        try:
            kept.append(part.decode("utf-8"))
        except UnicodeDecodeError:
            m = re.match(rb"diff --git a/(.*?) b/", part)
            undecodable.append(m.group(1).decode("utf-8", errors="replace") if m else "?")
    text, binary = strip_binary_stubs("".join(kept))
    dropped = {k: v for k, v in (("binary", binary), ("undecodable", undecodable)) if v}
    return text, dropped


def clean_predictions(src: str, dst: str) -> dict[str, list[str]]:
    """Write `src` to `dst` with every model_patch cleaned; return {instance_id: dropped paths}."""
    changed = {}
    with open(src) as f, open(dst, "w") as g:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            clean, dropped = strip_binary_stubs(row.get("model_patch") or "")
            if dropped:
                row["model_patch"] = clean
                changed[row["instance_id"]] = dropped
            g.write(json.dumps(row) + "\n")
    return changed


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    for iid, paths in clean_predictions(sys.argv[1], sys.argv[2]).items():
        print(f"{iid}: dropped {len(paths)} binary file(s): {', '.join(paths[:4])}{' ...' if len(paths) > 4 else ''}")
