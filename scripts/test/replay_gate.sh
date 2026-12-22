#!/usr/bin/env bash
# Replay gate: the numeric patch series, applied to the pristine tag commit, must reproduce the
# serving tree on every path it represents.
#
#   bash scripts/test/replay_gate.sh
#   LIVE=/path/to/tree W=/path/to/scratch bash scripts/test/replay_gate.sh
#
# W is a scratch git worktree of the serving repository. This script resets and cleans it
# (git reset --hard, git clean -fdx), so it refuses a W that is the serving tree or that is not a
# linked worktree. It creates W when it does not exist.
set -u
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
LIVE=${LIVE:-/data/sgl-v101}
W=${W:-${LIVE%/}-replay}
BASE=${BASE:-48602b700b00aab999a28a1925c8012bec4c604a}   # peeled commit of the v1.0.1 tag
GITDIR=${GITDIR:-$LIVE}                                   # repository that holds BASE

[ -d "$LIVE" ] || { echo "FATAL: serving tree not found: $LIVE"; exit 2; }
if [ ! -e "$W" ]; then
  git -C "$GITDIR" worktree add -q --detach "$W" "$BASE" || { echo "FATAL: cannot create replay worktree $W"; exit 2; }
fi
[ "$(realpath "$W")" != "$(realpath "$LIVE")" ] || { echo "FATAL: the replay tree is the serving tree: $W"; exit 2; }
[ -f "$W/.git" ] || { echo "FATAL: $W is not a linked git worktree; refusing to reset it"; exit 2; }

git -C "$W" reset -q --hard "$BASE" && git -C "$W" clean -qfdx || { echo "FATAL: cannot reset $W to $BASE"; exit 2; }
n=0; fail=0
for p in $(ls "$REPO"/patches/[0-9][0-9][0-9]-*.patch | sort); do
  n=$((n+1))
  git -C "$W" apply --check "$p" 2>/dev/null && git -C "$W" apply --index "$p" 2>/dev/null || { echo "APPLY FAIL: $p"; fail=$((fail+1)); }
done
echo "patches=$n apply_failures=$fail"
echo "--- byte/mode equivalence (every represented path)"
bad=0; cnt=0
while IFS= read -r -d '' f; do
  cnt=$((cnt+1))
  if [ -L "$W/$f" ]; then
    [ "$(readlink "$W/$f")" = "$(readlink "$LIVE/$f" 2>/dev/null)" ] || { echo "SYMLINK DIFF: $f"; bad=$((bad+1)); }
  elif [ -e "$W/$f" ]; then
    [ -e "$LIVE/$f" ] || { echo "MISSING in live: $f"; bad=$((bad+1)); continue; }
    cmp -s "$W/$f" "$LIVE/$f" || { echo "CONTENT DIFF: $f"; bad=$((bad+1)); }
    [ "$(stat -c %a "$W/$f")" = "$(stat -c %a "$LIVE/$f")" ] || { echo "MODE DIFF: $f"; bad=$((bad+1)); }
  else
    [ -e "$LIVE/$f" ] && { echo "SHOULD BE DELETED in live: $f"; bad=$((bad+1)); }
  fi
done < <(git -C "$W" diff --cached --name-only -z)
echo "paths=$cnt mismatches=$bad"
echo "--- git diff --check"
chk=$(git -C "$W" diff --cached --check | wc -l); [ "$chk" = 0 ] && echo "diff --check clean" || git -C "$W" diff --cached --check | head -n 20
echo "--- second apply must be rejected"
ok2=0
for p in $(ls "$REPO"/patches/[0-9][0-9][0-9]-*.patch | sort); do
  git -C "$W" apply --check "$p" >/dev/null 2>&1 && { echo "SECOND APPLY ACCEPTED: $p"; ok2=$((ok2+1)); }
done
echo "second_apply_accepted=$ok2"
[ "$n" -gt 0 ] && [ "$fail" = 0 ] && [ "$bad" = 0 ] && [ "$chk" = 0 ] && [ "$ok2" = 0 ] && { echo "REPLAY GATE PASS"; exit 0; }
echo "REPLAY GATE FAIL"; exit 1
