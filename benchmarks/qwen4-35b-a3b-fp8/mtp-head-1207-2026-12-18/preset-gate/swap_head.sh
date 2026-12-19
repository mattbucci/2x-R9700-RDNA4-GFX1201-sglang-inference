#!/usr/bin/env bash
# Issue 78: bring the served Qwen4 FP8 copy to the release's Dec 7 MTP head (commit aeea6b31, shards 31 to 33; only
# mtp.* tensors differ, every main-model tensor is byte-identical).
# 1. Refuses if a server answers on a listed port, a process holds a shard, a link elsewhere points at a served shard,
#    or the sha256 prefixes are not the first head (served copy) and the Dec 7 head (A/B copy).
# 2. Makes $FIRST, linking every other file of the served copy, and moves the three first-head shards into it, so the
#    old head stays bootable as MODEL=$FIRST. Nothing is deleted.
# 3. Hard-links the three verified Dec 7 shards from the A/B copy into the served copy (no extra disk).
# 4. Re-checks the hashes, inodes and that both directories resolve every entry.
# Usage: swap_head.sh [models dir]. SWAP_NO_SHA=1 skips the hash checks and SWAP_PORTS="" the port check (stub dry run).
set -u
M=${1:-/data/models}; BASE=$M/Qwen4-35B-A3B-FP8; NEW=$M/Qwen4-35B-A3B-mtp1207-FP8; FIRST=$M/Qwen4-35B-A3B-FP8-mtp-first
SH=(model-00031-of-00033.safetensors model-00032-of-00033.safetensors model-00033-of-00033.safetensors)
OLD_IDS=(6385e3652e9c88b2 7ad456cde15e2595 bce1b59b7063c104)
NEW_IDS=(24af2a2940a18bda 3673dc5c3af753b8 59865f32c67e822c)
die(){ echo "SWAP REFUSED: $*"; exit 1; }
hashes(){ # dir old|new
  local d=$1 i h want
  [ "${SWAP_NO_SHA:-0}" = 1 ] && { echo "  (hash check skipped: $d)"; return 0; }
  for i in 0 1 2; do
    h=$(/usr/bin/sha256sum "$d/${SH[$i]}" | cut -c1-16)
    if [ "$2" = old ]; then want=${OLD_IDS[$i]}; else want=${NEW_IDS[$i]}; fi
    [ "$h" = "$want" ] || { echo "  $d/${SH[$i]}: $h, want $want"; return 1; }
    echo "  $d/${SH[$i]}: $h ($2 head)"
  done
}
[ -d "$BASE" ] && [ -d "$NEW" ] || die "missing $BASE or $NEW"
[ -e "$FIRST" ] && die "$FIRST exists already"
for p in ${SWAP_PORTS-23334 30000 30001}; do
  c=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/health)
  [ "$c" = 000 ] || die "a server answers on port $p ($c)"
done
for s in "${SH[@]}"; do
  [ -f "$BASE/$s" ] && [ ! -L "$BASE/$s" ] || die "$BASE/$s is not a regular file"
  [ -f "$NEW/$s" ] && [ ! -L "$NEW/$s" ] || die "$NEW/$s is not a regular file"
  fuser -s "$BASE/$s" 2>/dev/null && die "a process holds $BASE/$s"
done
links=$(find "$M" -maxdepth 2 -type l -lname "*/Qwen4-35B-A3B-FP8/model-0003[123]-of-00033.safetensors" 2>/dev/null)
[ -z "$links" ] || die "links point at the served shards: $links"
echo "before:"; hashes "$BASE" old || die "served copy is not the first head"
hashes "$NEW" new || die "A/B copy is not the Dec 7 head"
mkdir "$FIRST" || die "mkdir $FIRST"
for e in $(ls -A "$BASE"); do
  case " ${SH[*]} " in *" $e "*) continue ;; esac
  ln -s "$BASE/$e" "$FIRST/$e" || die "link $e"
done
for s in "${SH[@]}"; do mv "$BASE/$s" "$FIRST/$s" || die "move $s (check $BASE and $FIRST by hand)"; done
for s in "${SH[@]}"; do
  if ! ln "$NEW/$s" "$BASE/$s"; then
    for t in "${SH[@]}"; do mv -f "$FIRST/$t" "$BASE/$t"; done
    die "hard link $s failed; first-head shards moved back"
  fi
done
echo "after:"; hashes "$BASE" new || die "served copy does not read as the Dec 7 head after the swap"
hashes "$FIRST" old || die "$FIRST does not read as the first head"
for s in "${SH[@]}"; do
  [ "$(stat -c %i "$BASE/$s")" = "$(stat -c %i "$NEW/$s")" ] || die "inode of $s differs from the A/B copy"
done
nb=$(ls -A "$BASE" | wc -l); nf=$(ls -A "$FIRST" | wc -l); rf=$(find -L "$FIRST" -maxdepth 1 -mindepth 1 | wc -l)
[ "$nb" = "$nf" ] && [ "$nf" = "$rf" ] || die "entry counts: served $nb, first $nf, first resolving $rf"
echo "SWAP DONE: $BASE carries the Dec 7 head ($nb entries); first head kept at $FIRST"
