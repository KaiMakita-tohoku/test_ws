#!/bin/bash
# The whole main training: bash main5.sh LOGDIR. Nothing else may use the GPU. Part by part; stops when a step fails or a rule for stopping is met (exit code 3 of judge).
cd "$(dirname "$0")"; P=/home/makita/test_ws/env/isaaclab_venv/bin/python; L=$1/main; END=(25 49 73 97)
for g in 0 1 2 3; do
  u=${END[$g]}
  $P main5.py starts $g > ${L}_starts_$g.log 2>&1; [ -f cache/main_starts_$g.pt ] || { echo "FAILED starts $g"; exit 1; }
  $P main5.py train $g > ${L}_train_$g.log 2>&1; [ -f cache/main_u$u.pt ] || { echo "FAILED train $g"; exit 1; }
  $P main5.py cands $u > ${L}_cands_$u.log 2>&1 || { echo "FAILED cands $u"; exit 1; }
  $P candidates.py phys M${u}_mode M${u}_E1 M${u}_draw > ${L}_phys_$u.log 2>&1; [ -f cache/phys_M${u}_draw.pt ] || { echo "FAILED phys $u"; exit 1; }
  $P candidates.py solve M${u}_mode M${u}_E1 > ${L}_solve_$u.log 2>&1 || { echo "FAILED solve $u"; exit 1; }
  $P main5.py judge $u > ${L}_judge_$u.log 2>&1; r=$?; grep EVAL ${L}_judge_$u.log
  [ $r -eq 3 ] && { echo "STOPPED BY A RULE at $u"; exit 0; }
  [ $r -ne 0 ] && { echo "FAILED judge $u"; exit 1; }
done
echo "ALL PARTS DONE"
