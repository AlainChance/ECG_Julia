#!/bin/bash
# env_check.sh [threads] [--instantiate-only | --dry-run] -- checks that this machine runs this tree as the tree records.
#   1. tools: the julia of tools/env.sh is the version ECG_Julia/Manifest.toml was resolved with (another minor version
#      fails, another patch version warns); jupyter with a julia-1.12 kernel (only the notebooks need it: a warning, not a
#      failure);
#   2. Pkg.instantiate() of the tree's own Julia environment (ECG_Julia/Project.toml + Manifest.toml);
#   3. tools/project_checks.sh <threads>: CHECKs of fixed bases against the energies the tree records, |dE| <= 1e-9 Ha;
#   4. in every case folder of those CHECKs: the CHECK printed its residual table, and the residual max|(H - eS)v| of the
#      lowest root is at most 1e-8.
#
#   threads              Julia threads of step 3 (default 8)
#   --instantiate-only   steps 1 and 2 only
#   --dry-run            step 1, then print what would run
#
# Work folders and log: ${SCRATCH:-~/scratch}/ecg_env_check/<tree>_<stamp>/ (env_check.log). The tree is only read, except
# that project_checks.sh appends its summary to tools/project_checks.log. Exit 0 only if every step passed.
# Cost at 8 threads: seconds for step 2 when the packages are present (it downloads what is missing), a few minutes for
# step 3. To keep it running with the terminal closed:
#   nohup bash tools/env_check.sh 8 > /dev/null 2>&1 &   then read the log.
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -u
T=8; MODE=full
for a in "$@"; do
  case "$a" in
    --instantiate-only) MODE=instantiate ;;
    --dry-run) MODE=dry ;;
    ''|*[!0-9]*) echo "env_check: unknown argument '$a'   (threads | --instantiate-only | --dry-run)"; exit 2 ;;
    *) T=$a ;;
  esac
done
R=$ECG_TREE; TREE=$(basename "$R")
WD=${SCRATCH:-$HOME/scratch}/ecg_env_check/${TREE}_$(date +%Y%m%d_%H%M%S); mkdir -p "$WD" || exit 1
LOG=$WD/env_check.log
say() { echo "$*" | tee -a "$LOG"; }
fail=0; declare -a SUMMARY

# 4. the residual table of the CHECK in every case folder under a project_checks work folder
check_residuals() {   # check_residuals <work folder>
  local W=$1 bad=0 n=0 f name r
  while IFS= read -r f; do
    n=$((n+1)); name=${f#$W/}; name=${name%/run.out}
    r=$(awk '/maximum\(\.abs\(\(H - e\*S\)\*v\)\)/ {t = 1; next} t && NF {if ($1 == 1) print $3; exit}' "$f")
    if [ -z "$r" ]; then say "    $name: CHECK residual table MISSING"; bad=1; continue; fi
    if awk -v r="$r" 'BEGIN { exit !(r + 0 <= 1e-8) }'; then say "    $name: residual of the lowest root $r -- OK"
    else say "    $name: residual of the lowest root $r -- above 1e-8"; bad=1; fi
  done < <(find "$W" -name run.out | sort)
  [ $n -gt 0 ] || { say "    no case folder found in ${W/#$HOME/\~}"; bad=1; }
  return $bad
}

say "env_check $(date '+%F %T') tree $TREE mode $MODE threads $T"
for f in tools/env.sh tools/project_checks.sh ECG_Julia/Project.toml ECG_Julia/Manifest.toml ECG_Julia/src/ECG_Julia.jl; do
  [ -f "$R/$f" ] || { say "MISSING: $f -- the tree is incomplete"; exit 1; }
done

# 1. tools
JV=$("$JL" --version 2>/dev/null | awk '{print $3}')
MV=$(awk -F'"' '/^julia_version/ {print $2; exit}' "$R/ECG_Julia/Manifest.toml")
if [ -z "$JV" ]; then say "  julia: NOT FOUND (set JL or put julia on PATH)"; r1="julia MISSING"; fail=1
elif [ "$JV" = "$MV" ]; then say "  julia $JV (= Manifest)"; r1="julia $JV"
elif [ "${JV%.*}" = "${MV%.*}" ]; then say "  julia $JV, Manifest resolved with $MV -- WARNING (patch version differs)"; r1="julia $JV (warning)"
else say "  julia $JV, Manifest resolved with $MV -- FAIL (install Julia ${MV%.*})"; r1="julia $JV FAILED"; fail=1; fi
if [ -n "$JUPYTER" ] && "$JUPYTER" kernelspec list 2>/dev/null | grep -q '^ *julia-1\.12 '; then say "  jupyter: julia-1.12 kernel present"
else say "  jupyter with a julia-1.12 kernel: not found -- WARNING (the notebooks need it; the checks do not)"; fi
say "  Manifest md5 $(md5sum < "$R/ECG_Julia/Manifest.toml" | cut -c1-32)"
SUMMARY+=("tools: $r1")

if [ "$MODE" = dry ]; then
  say "  would run: julia --project=<tree>/ECG_Julia -e 'using Pkg; Pkg.instantiate()'"
  say "  would run: bash tools/project_checks.sh $T, then the residual test of its case folders, in ${WD/#$HOME/\~}"
  SUMMARY+=("dry run")
elif [ $fail = 0 ]; then
  # 2. Julia packages
  t0=$(date +%s)
  if "$JL" --project="$R/ECG_Julia" --startup-file=no -e 'using Pkg; Pkg.instantiate(); println("instantiate OK")' >> "$LOG" 2>&1; then
    r2="instantiate OK ($(( $(date +%s) - t0 )) s)"
  else r2="instantiate FAILED (see ${LOG/#$HOME/\~})"; fail=1; fi
  say "  $r2"; SUMMARY+=("$r2")
  if [ "$MODE" = full ] && [ $fail = 0 ]; then
    # 3. CHECKs of fixed bases (their work folders inside this check's folder)
    t0=$(date +%s); PCO=$WD/project_checks.out
    SCRATCH=$WD bash "$R/tools/project_checks.sh" "$T" > "$PCO" 2>&1; rc=$?
    cat "$PCO" >> "$LOG"
    if [ $rc = 0 ]; then r3="project checks ALL PASS ($(( $(date +%s) - t0 )) s)"; else r3="project checks FAILED (exit $rc)"; fail=1; fi
    say "  $r3"; SUMMARY+=("$r3")
    # 4. CHECK residuals
    W=$(ls -d "$WD"/ecg_v1_project_checks/*/ 2>/dev/null | tail -1); W=${W%/}
    say "  CHECK residuals (${W/#$HOME/\~}):"
    if [ -n "$W" ] && check_residuals "$W"; then SUMMARY+=("CHECK residuals OK"); else SUMMARY+=("CHECK residuals FAILED"); fail=1; fi
  fi
fi

say ""; say "######## summary ($TREE)"
for s in "${SUMMARY[@]}"; do say "  $s"; done
if [ "$MODE" = dry ]; then verdict="DRY RUN, NOTHING CHECKED"
elif [ $fail = 0 ]; then verdict="ENVIRONMENT CHECK PASSED$( [ "$MODE" = instantiate ] && echo ' (instantiate only, no CHECK run)')"
else verdict="ENVIRONMENT CHECK FAILED"; fi
say "== $verdict -- log ${LOG/#$HOME/\~}"
exit $fail
