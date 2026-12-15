# env.sh — the tree root and the tool paths of the scripts in tools/, sourced at the top of each of them:
#   ECG_TREE       the tree root (the folder holding tools/ and ECG_Julia/), always taken from this file's own location,
#                  so the tree keeps working when it is moved or renamed.
#   JULIA_PROJECT  $ECG_TREE/ECG_Julia, the tree's own Julia environment (Project.toml + Manifest.toml).
#   JL             julia (an exported value wins; else juliaup's launcher, else the first julia on PATH).
#   JUPYTER        jupyter (an exported value wins; else the first jupyter on PATH, else miniconda's).
# First use on a machine, from the tree root: julia --project=ECG_Julia -e 'using Pkg; Pkg.instantiate()',
# or bash tools/env_check.sh, which does it and then checks the installation.
_ecgv1_first() { for c in "$@"; do [ -n "$c" ] && [ -x "$c" ] && { echo "$c"; return; }; done; }
JL=${JL:-$(_ecgv1_first "$HOME/.juliaup/bin/julia" "$(command -v julia)")}
JUPYTER=${JUPYTER:-$(_ecgv1_first "$(command -v jupyter)" "$HOME/miniconda3/bin/jupyter")}
ECG_TREE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
JULIA_PROJECT=$ECG_TREE/ECG_Julia
export JL JUPYTER ECG_TREE JULIA_PROJECT
