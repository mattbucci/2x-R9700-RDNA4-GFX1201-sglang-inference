"""For each given .py file, check every `from sglang... import name` resolves to a top-level name
(def/class/assign/import/__all__) in the target module file or package __init__. Prints misses."""
import ast, os, sys
ROOT = '/data/sgl-v100-rebase/python'
_cache = {}
def names_of(mod):
    if mod in _cache: return _cache[mod]
    base = os.path.join(ROOT, *mod.split('.'))
    path = base + '.py' if os.path.exists(base + '.py') else os.path.join(base, '__init__.py')
    if not os.path.exists(path):
        if os.path.isdir(base):
            _cache[mod] = ({f[:-3] for f in os.listdir(base) if f.endswith('.py')} | {d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))}, False); return _cache[mod]
        _cache[mod] = None; return None
    try: tree = ast.parse(open(path).read())
    except SyntaxError: _cache[mod] = None; return None
    out = set(); star = False; lazy = False
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): out.add(n.name)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                for e in ast.walk(t):
                    if isinstance(e, ast.Name): out.add(e.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                if a.name == '*': star = True
                out.add((a.asname or a.name).split('.')[0])
        elif isinstance(n, ast.FunctionDef) and n.name == '__getattr__': lazy = True
    if any(isinstance(n, ast.FunctionDef) and n.name == '__getattr__' for n in tree.body): lazy = True
    if os.path.isdir(base):
        out |= {f[:-3] for f in os.listdir(base) if f.endswith('.py')} | {d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))}
    _cache[mod] = (out, star or lazy); return _cache[mod]
for f in sys.argv[1:]:
    if not f.endswith('.py') or not os.path.exists(f): continue
    try: tree = ast.parse(open(f).read())
    except SyntaxError as e: print(f'SYNTAX {f}: {e}'); continue
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith('sglang') and n.level == 0:
            r = names_of(n.module)
            if r is None: print(f'{f}:{n.lineno}: module {n.module} not found'); continue
            names, loose = r
            if loose: continue
            for a in n.names:
                if a.name != '*' and a.name not in names:
                    print(f'{f}:{n.lineno}: {n.module} has no {a.name}')
