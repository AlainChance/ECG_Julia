#!/bin/bash
# project_checks.sh [threads] — CHECKs of fixed bases under the tree's own Julia environment (--project=<tree>/ECG_Julia).
# Each case is the CHECK folder of an example; it runs in a fresh copy under ${SCRATCH:-~/scratch}/ecg_v1_project_checks/
# <stamp>/<case>/ (the tree is only read), with the files its configuration copies (setup.copy) at the same relative
# places, and passes when its energy is within 1e-9 Ha of the energy the tree records for that basis (the last digits
# depend on the number of threads). The summary is appended to tools/project_checks.log.
#   threads   Julia threads (default 8)
# Another machine: run tools/env_check.sh, which installs the Julia packages first and then runs this script.
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -u
R=$ECG_TREE; P=$JULIA_PROJECT; T=${1:-8}
case "$T" in ''|*[!0-9]*) echo "project_checks: threads must be a number (got '$T')"; exit 2 ;; esac
W=${SCRATCH:-$HOME/scratch}/ecg_v1_project_checks/$(date +%Y%m%d_%H%M%S); mkdir -p "$W" || exit 1
LOG=$R/tools/project_checks.log
export ECG_ROOT=$P
# label | case folder (relative to the tree root) | reference E (the CHECK of the basis recorded in the tree)
CASES="N_K8|N_Pvec_check/K8|-54.061633771438807
N_K32|N_Pvec_check/K32|-54.447102264642524
D3plus_K178|D3+_CGL0/K178|-1.3179967997505881
H3plus_K100|H3+_CGL0/grow_K100/final_check|-1.3076332756471971"
INPUTS="ecg_config.json inout.txt NonlinParam.txt Mass.txt PseudoCharge.txt YCoeff.txt YHYCoeff.txt YHYMatr.txt YMatr.txt"
say() { echo "$*" | tee -a "$W/summary.txt"; }
say "project_checks $(date '+%F %T') tree $(basename "$R") threads $T julia $("$JL" --version 2>/dev/null | awk '{print $3}')"
say "Manifest md5 $(md5sum < "$P/Manifest.toml" | cut -c1-32)"
fail=0
while IFS='|' read -r lab src ref; do
  S=$R/$src; M=$W/$lab; d=$M/$src
  [ -f "$S/ecg_config.json" ] || { say "$lab  MISSING $src/ecg_config.json"; fail=1; continue; }
  mkdir -p "$d"
  for f in $INPUTS; do [ -f "$S/$f" ] && cp -p "$S/$f" "$d/"; done
  # the sources of setup.copy, at the same place relative to the case folder as in the tree
  srcs=$("$JL" --project="$P" --startup-file=no -e 'using JSON
    c = JSON.parsefile(ARGS[1])
    for x in get(get(c, "setup", Dict()), "copy", [])
        println(x isa AbstractDict ? x["from"] : x)
    end' "$S/ecg_config.json" 2>&1) || { say "$lab  could not read setup.copy of $src/ecg_config.json: $srcs"; fail=1; continue; }
  ok=1
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    t=$(realpath -m "$d/$f"); s=$(realpath -m "$S/$f")
    case "$t" in "$M"/*) ;; *) say "$lab  setup.copy reads outside the case copy: $f"; ok=0; continue ;; esac
    [ -f "$s" ] || { say "$lab  MISSING $f (setup.copy of $src)"; ok=0; continue; }
    mkdir -p "$(dirname "$t")" && cp -p "$s" "$t"
  done <<< "$srcs"
  [ $ok = 1 ] || { fail=1; continue; }
  t0=$(date +%s)
  (cd "$d" && OPENBLAS_NUM_THREADS=1 "$JL" --project="$P" --startup-file=no -t "$T" -e 'println("active project: ", Base.active_project())
    include(ENV["ECG_ROOT"]*"/src/ECG_Julia.jl"); using .ECG_Julia; ECG_Julia.run_ecg(".")' > run.out 2>&1); x=$?
  E=$(awk '/^ *CURRENT_ENERGY/ {gsub(/[dD]/, "E", $2); print $2; exit}' "$d/inout_1.txt" 2>/dev/null)
  ap=$(grep -a -m1 'active project' "$d/run.out" | sed 's/active project: //')
  if [ "$x" != 0 ] || [ -z "$E" ]; then say "$lab  FAILED (exit $x)  see ${d/#$HOME/\~}/run.out"; fail=1; continue; fi
  v=$(awk -v e="$E" -v r="$ref" 'BEGIN { d = e - r; a = d < 0 ? -d : d; printf "%+.3e %s", d, (a <= 1e-9 ? "PASS" : "FAIL") }')
  case "$v" in *FAIL) fail=1 ;; esac
  say "$(printf '%-12s E %-22s ref %-22s dE %s  %4ss' "$lab" "$E" "$ref" "$v" $(( $(date +%s) - t0 )))"
  [ "$ap" = "$P/Project.toml" ] || { say "  active project was '$ap', not the tree's ECG_Julia/Project.toml"; fail=1; }
done <<< "$CASES"
say "== $( [ $fail = 0 ] && echo 'ALL PASS' || echo 'SOME FAILED' ) -- work folders ${W/#$HOME/\~}"
cat "$W/summary.txt" >> "$LOG"; echo >> "$LOG"
exit $fail
