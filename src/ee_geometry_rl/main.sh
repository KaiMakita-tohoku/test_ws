#!/bin/bash
# bash ee_geometry_rl/main.sh RUN LOGDIR [SPLINE=cut ..]   (from src/): 25 updates, evaluation, stop rule, 24 more, evaluation. Nothing else may use the GPU.
cd "$(dirname "$0")/.."; P=/home/makita/test_ws/env/isaaclab_venv/bin/python; R=$1; L=$2/$R; shift 2
for g in 0 1; do
  u=$([ $g -eq 0 ] && echo 25 || echo 49)
  $P -m ee_geometry_rl.train main $R $g $([ $g -eq 0 ] && echo "$@") > ${L}_train_$g.log 2>&1; [ -f ee_geometry_rl/cache/${R}_u$u.pt ] || { echo "FAILED train $g"; tail -n 3 ${L}_train_$g.log; exit 1; }
  $P -m ee_geometry_rl.evaluate cands $R $u > ${L}_cands_$u.log 2>&1 || { echo "FAILED cands $u"; exit 1; }
  (cd ee_motion && $P candidates.py phys G_${R}_$u > ${L}_phys_$u.log 2>&1; [ -f cache/phys_G_${R}_$u.pt ] && $P candidates.py solve G_${R}_$u > ${L}_solve_$u.log 2>&1) || { echo "FAILED physics or search $u"; exit 1; }
  $P -m ee_geometry_rl.evaluate judge $R $u > ${L}_judge_$u.log 2>&1; r=$?; grep -E "EVAL|MINUS|STOP" ${L}_judge_$u.log
  [ $r -eq 3 ] && { echo "STOPPED BY A RULE at $u"; exit 0; }
  [ $r -ne 0 ] && { echo "FAILED judge $u"; tail -n 3 ${L}_judge_$u.log; exit 1; }
  if [ $g -eq 0 ]; then
    $P -m ee_geometry_rl.evaluate decide $R $u > ${L}_decide_$u.log 2>&1; r=$?; grep DECIDE ${L}_decide_$u.log
    [ $r -eq 4 ] && { echo "WAITS FOR A REPORT at $u"; exit 0; }
    [ $r -ne 0 ] && { echo "FAILED decide"; tail -n 3 ${L}_decide_$u.log; exit 1; }
  fi
done
echo "ALL DONE"
