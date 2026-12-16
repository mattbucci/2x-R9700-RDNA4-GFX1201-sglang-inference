#!/usr/bin/env python3
"""needle_score.py <receipt.json>...: cells found / total per receipt; exit 0 only when every cell of every receipt
was found (a missing or unreadable receipt counts as a miss)."""
import json, sys

ok = True
for path in sys.argv[1:]:
    try:
        rows = json.load(open(path))["results"]
    except (OSError, ValueError, KeyError) as e:
        print(f"{path}: no receipt ({type(e).__name__})"); ok = False; continue
    found = sum(bool(r.get("found")) for r in rows)
    ok = ok and bool(rows) and found == len(rows)
    cells = " ".join(f"{r.get('actual_prompt_tokens')}@{r.get('depth')}:{'ok' if r.get('found') else 'MISS'}/{r.get('completion_tokens')}t/{r.get('seconds')}s" for r in rows)
    print(f"found {found}/{len(rows)}  {cells}")
sys.exit(0 if ok else 1)
