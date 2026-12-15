#!/bin/bash
# run.sh - guarded growth of the H3+ CGL0 basis from K=40 to 100 with solver I, then a deep stage at the size reached.
# Start: the K=40 basis of ../grow_K40 (inout_K40.txt, E = -1.2982128016512102). Configurations: h3_cfg.py (the guarded D3+
# growth settings: enl_draw_lambda_min_floor and opt_lambda_min_floor 1e-4, min_state_weight 1e-12).
# Stages: a CHECK of the start basis; for K = 50, 60, ..., 100 a BASIS_ENL of functions K-9..K, one action per function (seed 1414+k), then
# OPT_CYCLEs of all functions, one per Julia launch, stopped at the first cycle that gains less than 1 mHa (at most 30). If a
# BASIS_ENL stops short (no draw passes the guards, exit code 43), the growth stops at the size reached. Then a deep stage at the
# final size: OPT_CYCLEs stopped at the first cycle that gains less than the larger of 1e-8 |E| and the gain rate of the last
# growth step times the cycle's time (at most 600); an OPT_CYCLE that accepts no step (exit code 43) ends its stage. Then a CHECK
# of the final basis in final_check/. The engine writes the basis after every cycle, so a stop keeps every cycle's result.
# A stage or cycle with a row in results.csv is skipped, so rerunning resumes. A file STOP pauses between launches. Any energy at
# or below TargetEnergy + 1e-6 stops the run. Times: run clock (does not advance while the machine is suspended). 4 Julia threads.
# Launch detached from this folder: setsid nohup bash run.sh > /dev/null 2>&1 < /dev/null &
rclock() { python3 -c 'import time; print(int(time.clock_gettime(time.CLOCK_MONOTONIC_RAW)))'; }
set -u
cd "$(dirname "$0")"; F="$(pwd)"
JL=${JL:-julia}   # the Julia executable (set JL to use another)
export JULIA_PROJECT="$(cd ../../ECG_Julia && pwd)" OPENBLAS_NUM_THREADS=1
CSV=results.csv; LOG=run.log
[ -f "$CSV" ] || printf 'stage,K,cycle,E,seconds,exit\n' > "$CSV"
[ -f inout_cur.txt ] || cp -p ../grow_K40/inout_K40.txt inout_cur.txt
say() { echo "$(date '+%F %T') $*" >> $LOG; }
stop() { [ -f STOP ] && { say "STOP file: pausing"; exit 0; }; return 0; }
size() { awk '/BASIS_SIZE/{print $2; exit}' inout_cur.txt; }
has() { grep -q "^$1,$2,$3," "$CSV"; }
row() { grep "^$1,$2,$3," "$CSV" | tail -1 | cut -d, -f"$4"; }
fl() { python3 -c "import sys; print(float(sys.argv[1].replace('D','E')))" "$1"; }
# run <stage> <K> <cycle> <cfg args...>: one Julia launch on inout_cur.txt; on success inout_cur.txt holds the new basis
run() {
  local st=$1 K=$2 cy=$3; shift 3
  python3 h3_cfg.py "$@"
  cp -p inout_cur.txt inout.txt; rm -f inout_1.txt
  local t0=$(rclock)
  "$JL" -t 4 -e 'include(joinpath(ENV["JULIA_PROJECT"], "src", "ECG_Julia.jl")); using .ECG_Julia; r = ECG_Julia.run_ecg("."); println("\nRUN_ECG_RETURNED ", r)' >> "stage_${st}_K${K}.out" 2>&1
  RC=$?; local t1=$(rclock)
  if [ ! -s inout_1.txt ] || { [ $RC -ne 0 ] && [ $RC -ne 43 ]; }; then say "$st K=$K cycle $cy: exit $RC, no inout_1.txt or an error: stopping"; exit 1; fi
  cp -p inout_1.txt inout_cur.txt
  E=$(fl "$(awk '/CURRENT_ENERGY/{print $2; exit}' inout_cur.txt)")
  python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > -1.40 + 1e-6 else 1)" "$E" || { say "$st K=$K: E = $E at the TargetEnergy floor: stopping"; exit 1; }
  echo "$st,$K,$cy,$E,$((t1-t0)),$RC" >> "$CSV"; say "$st K=$K cycle $cy: E = $E, exit $RC, $((t1-t0)) s"
}
say "start (ECG.jl md5 $(md5sum < ../../ECG_Julia/ECG.jl | cut -c1-12))"
if ! has check 40 0; then
  run check 40 0 check 40
  python3 -c "import sys; sys.exit(0 if abs(float(sys.argv[1]) - (-1.2982128016512102)) < 1e-9 else 1)" "$E" || { say "start CHECK gave $E, not -1.2982128016512102: stopping"; exit 1; }
fi
stop
# cycles <stage> <K> <max> <threshold formula>: one OPT_CYCLE per launch until a cycle gains less than the threshold
cycles() {
  local st=$1 K=$2 max=$3 rate=$4 n Eprev Ecur thr
  for n in $(seq 1 $max); do
    if has $st $K $n; then [ "$(row $st $K $n 6)" = 43 ] && return 0; continue; fi
    Eprev=$(fl "$(awk '/CURRENT_ENERGY/{print $2; exit}' inout_cur.txt)")
    run $st $K $n opt $K
    stop
    [ $RC -eq 43 ] && { say "$st K=$K cycle $n accepted no step: stage ends"; return 0; }
    thr=$(python3 -c "import sys; E=float(sys.argv[1]); r=float(sys.argv[2]); t=float(sys.argv[3]); print(1e-3 if r < 0 else max(1e-8*abs(E), r*t))" "$E" "$rate" "$(row $st $K $n 5)")
    if python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) - float(sys.argv[2]) < float(sys.argv[3]) else 1)" "$Eprev" "$E" "$thr"; then
      say "$st K=$K cycle $n gained less than $thr Ha: stage ends"; return 0; fi
  done
}
Kend=40; Kprev=40
for K in 50 60 70 80 90 100; do
  if ! has enl $K 0; then
    k=$(size); run enl $K 0 enl $k $((K-9)) $K; stop
  fi
  Kr=$(size)
  cycles grow $K 30 -1
  Kend=$Kr
  if [ "$Kr" -lt "$K" ]; then say "BASIS_ENL to $K stopped at $Kr functions: growth ends"; break; fi
  Kprev=$K
done
# gain rate of the last growth step: (E of the previous grow stage - E of the last) / (seconds of its BASIS_ENL and cycles)
RATE=$(python3 - "$CSV" <<'PY'
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))
ks = sorted({int(x["K"]) for x in r if x["stage"] == "enl"})
last = ks[-1]; prev = ks[-2] if len(ks) > 1 else 40
def endE(K): rows = [x for x in r if x["K"] == str(K) and x["stage"] in ("grow", "enl", "check")]; return float(rows[-1]["E"])
dE = endE(prev) - endE(last)
dt = sum(float(x["seconds"]) for x in r if x["K"] == str(last) and x["stage"] in ("enl", "grow"))
print("%.6e" % max(dE / dt, 0.0))
PY
)
say "deep stage at K=$(size): gain-rate term $RATE Ha/s"
cycles deep "$(size)" 600 "$RATE"
if [ ! -f final_check/inout_1.txt ]; then
  rm -rf final_check; mkdir final_check
  cp -p inout_cur.txt final_check/inout.txt; cp -p Mass.txt PseudoCharge.txt Y*.txt final_check/
  ( cd final_check && python3 ../h3_cfg.py check "$(awk '/BASIS_SIZE/{print $2; exit}' inout.txt)" &&
    "$JL" -t 4 -e 'include(joinpath(ENV["JULIA_PROJECT"], "src", "ECG_Julia.jl")); using .ECG_Julia; r = ECG_Julia.run_ecg("."); println("\nRUN_ECG_RETURNED ", r)' > run.out 2>&1 )
  say "final_check: E = $(awk '/CURRENT_ENERGY/{print $2; exit}' final_check/inout_1.txt)"
fi
say "done"
