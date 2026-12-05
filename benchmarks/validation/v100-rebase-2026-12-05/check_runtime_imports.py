"""Import every `from sglang.srt.utils[...] import X` name used by the given files, in the v1.0.0 env."""
import ast, importlib, sys
need = {}
for f in sys.argv[1:]:
    try: t = ast.parse(open(f).read())
    except Exception: continue
    for n in ast.walk(t):
        if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("sglang") and n.level == 0:
            for a in n.names:
                if a.name != "*": need.setdefault((n.module, a.name), []).append(f"{f}:{n.lineno}")
bad = 0
mods = {}
for (m, name), where in sorted(need.items()):
    try:
        mod = mods.get(m) or importlib.import_module(m); mods[m] = mod
    except Exception as e:
        print(f"IMPORT-FAIL {m}: {type(e).__name__}: {str(e)[:120]}  <- {where[0]}"); mods[m] = None; bad += 1; continue
    if mod is None: continue
    if not hasattr(mod, name):
        try: importlib.import_module(f"{m}.{name}")
        except Exception:
            print(f"MISSING {m}.{name}  <- {', '.join(where[:3])}"); bad += 1
print("bad", bad)
