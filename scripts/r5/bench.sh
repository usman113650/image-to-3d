#!/bin/sh
# R5 speed bench: the fixed 6-object subset, one worker per set (as the app keeps one open).
#   sh scripts/r5/bench.sh <name> [<seed run> [stages]]
# Without a seed the cache starts empty. With one, the seed run's cached results of the given stages (default
# ingest..retopo, which take ~2 min an object and don't change here) are copied in, so only the later stages run.
# Results: D:/i23d_out/r5/<name>/{reg,ai}; table in out/r5/<name>/table.md (against the baseline).
set -e
N=${1:?name}
PY=C:/i23d/venv/Scripts/python.exe
O=D:/i23d_out/r5/$N
rm -rf "$O/cache"   # this bench's own scratch cache only
mkdir -p "$O/cache"
if [ -n "$2" ]; then
  for s in ${3:-ingest prepare generate scale retopo}; do cp -r "D:/i23d_out/r5/$2/cache/$s" "$O/cache/"; done
fi
I23D_SET=regression $PY scripts/bulk/run.py --method B_few_photos --assets school_chair,armchair,drill,bust --out $O/reg --cache $O/cache
I23D_SET=ai $PY scripts/bulk/run.py --method AI_multi --assets rocking_chair,apple --out $O/ai --cache $O/cache
$PY scripts/r5/table.py $O out/r5/$N --before D:/i23d_out/r5/baseline
