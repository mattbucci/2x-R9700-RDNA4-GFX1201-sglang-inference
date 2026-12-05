"""resolve.py FILE CHOICES: replace each conflict block in FILE, in order, by o(urs=HEAD), t(heirs=patch), b(oth: ours then theirs), n(one).
CHOICES is a string like 'oto' or a single letter applied to all blocks."""
import re, sys
path, choices = sys.argv[1], sys.argv[2]
src = open(path).read().split('\n')
out, i, k = [], 0, 0
blocks = sum(1 for l in src if l.startswith('<<<<<<< '))
if len(choices) == 1: choices = choices * blocks
assert len(choices) == blocks, f"{blocks} blocks, {len(choices)} choices"
while i < len(src):
    l = src[i]
    if l.startswith('<<<<<<< '):
        ours, theirs, base, cur = [], [], [], 'o'
        i += 1
        while not src[i].startswith('>>>>>>> '):
            if src[i].startswith('||||||| '): cur = 'base'
            elif src[i] == '=======': cur = 't'
            else: {'o': ours, 't': theirs, 'base': base}[cur].append(src[i])
            i += 1
        c = choices[k]; k += 1
        out += {'o': ours, 't': theirs, 'b': ours + theirs, 'n': []}[c]
    else:
        out.append(l)
    i += 1
open(path, 'w').write('\n'.join(out))
print(f"{path}: resolved {k} blocks")
