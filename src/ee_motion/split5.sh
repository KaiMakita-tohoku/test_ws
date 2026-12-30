#!/bin/bash
# bash split5.sh LOGDIR : training with 3 / 3 / 2 motions of the kinds, 49 updates, two evaluations, then the policy before it made to use the other kinds. Nothing else may use the GPU.
cd "$(dirname "$0")"; P=/home/makita/test_ws/env/isaaclab_venv/bin/python; R=${SPLIT_RUN:-split}; L=$1/$R; case $R in split) X=K;; each) X=L;; flow) X=F;; lack) X=B;; weight) X=W;; esac; END=(25 49)
run() { # name, sets run in PhysX, sets searched
  $P candidates.py phys $2 > ${L}_phys_$1.log 2>&1; for q in $2; do [ -f cache/phys_$q.pt ] || { echo "FAILED phys $q"; exit 1; }; done
  $P candidates.py solve $3 > ${L}_solve_$1.log 2>&1 || { echo "FAILED solve $1"; exit 1; }
}
case $R in lack|weight) PARTS=0;; *) PARTS="0 1";; esac
for g in $PARTS; do
  u=${END[$g]}; K=$X$u
  $P split5.py train $g > ${L}_train_$g.log 2>&1; [ -f cache/${R}_u$u.pt ] || { echo "FAILED train $g"; exit 1; }
  $P split5.py cands $u > ${L}_cands_$u.log 2>&1 || { echo "FAILED cands $u"; exit 1; }
  run $u "${K}_mode ${K}_E1 ${K}_split ${K}_k0 ${K}_k1 ${K}_k2 ${K}_draw" "${K}_mode ${K}_E1 ${K}_split ${K}_k0 ${K}_k1 ${K}_k2$([ "$PARTS" = 0 ] && echo " ${K}_draw")"
  $P split5.py judge $u > ${L}_judge_$u.log 2>&1; r=$?; grep EVAL ${L}_judge_$u.log
  [ $r -eq 3 ] && { echo "STOPPED BY A RULE at $u"; exit 0; }
  [ $r -ne 0 ] && { echo "FAILED judge $u"; exit 1; }
done
[ $R != split ] && { echo "ALL PARTS DONE"; exit 0; }
$P split5.py old 49 > ${L}_old.log 2>&1 || { echo "FAILED old"; exit 1; }
run old "O49_split O49_k1 O49_k2" "O49_split O49_k1 O49_k2"
echo "ALL PARTS DONE"
