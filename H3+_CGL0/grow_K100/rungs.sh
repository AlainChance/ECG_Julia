#!/bin/bash
# rungs.sh - keeps a copy of every basis the growth run writes (inout_cur.txt after each Julia launch) in rungs/, for the rung-lambda
# record of the chain: rungs/<n>_<stage>_K<K>_c<cycle>.txt, named from the last row of results.csv. Read-only on the run's files.
G="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$G/rungs"; last=""
cp -p "$G/../grow_K40/inout_K40.txt" "$G/rungs/000_start_K40_c0.txt" 2>/dev/null
while pgrep -f 'grow_K100/run.sh' > /dev/null || [ -z "$last" ]; do
  r=$(tail -1 "$G/results.csv" 2>/dev/null)
  if [ -n "$r" ] && [ "$r" != "$last" ] && [ "${r%%,*}" != stage ]; then
    IFS=, read st K cy E s rc <<< "$r"; n=$(($(ls "$G/rungs" | wc -l)))
    sleep 2; cp -p "$G/inout_cur.txt" "$G/rungs/$(printf %03d $n)_${st}_K${K}_c${cy}.txt"; last="$r"
  fi
  sleep 5
done
echo "$(date '+%F %T') rungs watcher ended" >> "$G/rungs/watcher.log"
