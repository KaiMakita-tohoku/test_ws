#!/bin/bash
# bash ee_geometry_rl/main3.sh RUN LOGDIR SPLINE=cut PITCH=1   (from src/): 25 updates, standard test with the whole robot (B-F, against g2), rules (only written down), END. PARTS="0 1" goes on to 49 by the rules. Only with the user's approval; nothing else may use the GPU.
cd "$(dirname "$0")/.."; P="/home/makita/test_ws/env/isaaclab_venv/bin/python -W ignore"; R=$1; L=$2/$R; shift 2
for g in ${PARTS:-0}; do
  u=$([ $g -eq 0 ] && echo 25 || echo 49); N=G_${R}_$u
  $P -m ee_geometry_rl.train main $R $g $([ $g -eq 0 ] && echo "$@") > ${L}_train_$g.log 2>&1; [ -f ee_geometry_rl/cache/${R}_u$u.pt ] || { echo "FAILED train $g"; tail -n 3 ${L}_train_$g.log; exit 1; }
  $P -m ee_geometry_rl.evaluate cands $R $u > ${L}_cands_$u.log 2>&1 || { echo "FAILED cands $u"; exit 1; }
  (cd ee_motion && $P candidates.py phys $N > ${L}_phys_$u.log 2>&1); [ -f ee_motion/cache/phys_$N.pt ] || { echo "FAILED physics $u"; exit 1; }
  $P -m ee_whole_body.standard search $N > ${L}_search_$u.log 2>&1 || { echo "FAILED search $u"; exit 1; }
  $P -m ee_whole_body.standard follow $N > ${L}_follow_$u.log 2>&1; [ -f ee_whole_body/cache/bf_track_$N.pt ] || { echo "FAILED follow $u"; exit 1; }
  $P -m ee_whole_body.standard report $N G_g2_25 > ${L}_report_$u.log 2>&1 || { echo "FAILED report $u"; exit 1; }
  $P -m ee_whole_body.standard decide $N G_g2_25 > ${L}_decide_$u.log 2>&1; r=$?; grep DECIDE ${L}_decide_$u.log
  [ $r -eq 3 ] && { echo "STOPPED BY A RULE at $u"; exit 0; }
  [ $r -ne 0 ] && { echo "FAILED decide $u"; exit 1; }
done
echo "ALL DONE"
