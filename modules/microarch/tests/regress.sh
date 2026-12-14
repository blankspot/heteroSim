#!/bin/bash
set -euo pipefail
B="${1:-./heterosim_cpu}"
if [[ $# -gt 0 ]]; then shift; fi
X=("$@")
X_STR="${X[*]:-}"
WS="1 9 60 138"
[[ "$X_STR" == *mi300x* || "$X_STR" == *mi325x* || "$X_STR" == *mi350x* || "$X_STR" == *mi355x* ]] && WS="1 37 265"

# Capture all deterministic simulation metrics (cycles, insts, L1/L2/IC/HBM, TLB, Inst Mix, Stalls, OC/SQC, CFG/Trace)
# while filtering out window/batch counts and wall-clock host timing.
run_sig(){
  local be_args=(--backend cpu)
  if [[ "$X_STR" == *"--backend"* ]]; then be_args=(); fi
  "$B" "${be_args[@]}" "${X[@]}" "$@" | awk '
    /^  sim cycles / { sub(/ \| windows .*/, ""); print; next }
    /^  (insts |L1 hit |UTCL1:|UTCL2:|\[Roofline|\[Inst Mix|\[Stalls|\[OperandCollector|\[SQC\/sL1|\[CFG\/Trace)/ { print }
  '
}

check_block() {
  local label="$1"; shift
  echo "== $label ($X_STR)"
  local first=""
  for val in "$@"; do
    echo "$val" | head -n 1
    if [[ -z "$first" ]]; then first="$val"
    elif [[ "$val" != "$first" ]]; then
      echo "FAIL: mismatch in $label:" >&2
      diff -u <(printf '%s\n' "$first") <(printf '%s\n' "$val") >&2 || true
      exit 1
    fi
  done
}

sym_vals=()
for w in $WS; do sym_vals+=("$(run_sig --window "$w")"); done
check_block "sym" "${sym_vals[@]}"

full_vals=()
for w in 5 ${WS##* }; do full_vals+=("$(run_sig --sym 0 --window "$w")"); done
for t in 1 4; do full_vals+=("$(run_sig --sym 0 --threads "$t")"); done
check_block "full" "${full_vals[@]}"
