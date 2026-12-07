#!/usr/bin/env bash
# Live progress of the tokenize stage: shards done per language, rate, CPU temperature. Usage: scripts/watch-progress.sh [seconds]
cd "$(dirname "$0")/.." || exit 1
while true; do
  clear
  date +%T
  for l in go rust typescript python; do
    done_=$(ls data/shards/$l/*.stats.json 2>/dev/null | wc -l)
    total=$(ls data/packed/$l/pack-*.parquet 2>/dev/null | wc -l)
    printf '%-11s %4d/%-4d\n' "$l" "$done_" "$total"
  done
  last=$(ls -t data/shards/*/*.stats.json 2>/dev/null | head -1)
  [ -n "$last" ] && echo "last shard finished: $(date -r "$last" +%T)"
  sensors 2>/dev/null | grep -i tctl
  echo "shards in last 5 min: $(find data/shards -name '*.stats.json' -mmin -5 | wc -l)"
  sleep "${1:-10}"
done
