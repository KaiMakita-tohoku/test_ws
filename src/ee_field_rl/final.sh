#!/bin/bash
# OPEN_RESERVED=yes bash ee_field_rl/final.sh [LOGDIR]   (from src/): the one evaluation on the reserved starts (final.py). The same command goes on after a stop: parts that are there are kept.
cd "$(dirname "$0")/.."; P="/home/makita/test_ws/env/isaaclab_venv/bin/python -W ignore -m ee_field_rl.final"; L=${1:-ee_field_rl/cache/final_logs}; C=ee_field_rl/cache; mkdir -p "$L"
[ "$OPEN_RESERVED" = yes ] || { echo "needs the user's approval: OPEN_RESERVED=yes"; exit 2; }
step() { # name, file that proves it, command ..   (as next.sh)
  local n=$1 f=$2; shift 2
  [ -e "$f" ] && { echo "$(date +%T) $n: done before"; return 0; }
  nvidia-smi > /dev/null 2>&1 || { echo "$(date +%T) STOPPED before $n: GPU not usable"; exit 4; }
  local t=$SECONDS r
  for try in 1 2 3; do "$@" > "$L/$n.log" 2>&1; r=$?; [ $r -eq 3 ] || break; echo "$(date +%T) $n: self check of the simulator failed, once more"; done
  grep -q "forcing CPU simulation" "$L/$n.log" && { rm -f "$f"; echo "$(date +%T) STOPPED $n: the simulator ran on the CPU"; exit 4; }
  [ -e "$f" ] || { echo "$(date +%T) FAILED $n (code $r)"; tail -n 6 "$L/$n.log"; exit 1; }
  echo "$(date +%T) $n $((SECONDS - t)) s"
}
step starts $C/final_starts.pt $P starts
step plans $C/final_plans_7.pt $P plans
for i in 0 1 2 3 4 5 6 7; do step phys_$i $C/final_phys_$i.pt $P phys $i; done
step table ee_field_rl/results/final_result.json $P table
echo "$(date +%T) ALL DONE"
