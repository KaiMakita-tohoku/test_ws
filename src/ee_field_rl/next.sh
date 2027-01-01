#!/bin/bash
# bash ee_field_rl/next.sh RUN LOGDIR [V3,V4]   (from src/): 25 updates of V3 and V4 together, then the gripper alone on the 128 starts at E0, E1, E2, E3, and V0, V1 of f1 at E3, one table. No search with the whole robot.
# SETS="n1:V4:25:E0 ..": what goes into the table, if not V0, V1 of f1 and the variants of this run.
# ONLY with the user's approval; nothing else may use the GPU. The same command goes on after a stop.
cd "$(dirname "$0")/.."; P="/home/makita/test_ws/env/isaaclab_venv/bin/python -W ignore"; R=$1; L=$2; V=${3:-V3,V4}; U=25; E=E0,E1,E2,E3; mkdir -p "$L"; C=ee_field_rl/cache
[ -n "$APPROVED" ] || { echo "a training needs the user's approval: APPROVED=1"; exit 2; }
step() { # name, file that proves it, command ..
  local n=$1 f=$2; shift 2
  [ -e "$f" ] && { echo "$(date +%T) $n: done before"; return 0; }
  # PhysX falls back to the CPU without stopping when the driver cannot be used (2027-01-01: the driver was updated by the system between two runs)
  nvidia-smi > /dev/null 2>&1 || { echo "$(date +%T) STOPPED before $n: nvidia-smi does not work, GPU not usable"; exit 4; }
  local t=$SECONDS r
  for try in 1 2 3; do "$@" > "$L/$n.log" 2>&1; r=$?; [ $r -eq 3 ] || break; echo "$(date +%T) $n: self check of the simulator failed, once more"; done
  grep -q "forcing CPU simulation" "$L/$n.log" && { echo "$(date +%T) STOPPED $n: the simulator ran on the CPU, its results must not be used"; exit 4; }
  [ -e "$f" ] || { echo "$(date +%T) FAILED $n (code $r)"; tail -n 4 "$L/$n.log"; exit 1; }
  echo "$(date +%T) $n $((SECONDS - t)) s"
}
last=${V##*,}
step train $C/${R}_${U}_trained bash -c "$P -m ee_field_rl.train main $R $V $U && $P -m ee_field_rl.train finished $R $V $U && touch $C/${R}_${U}_trained"
step cands $C/cand_${R}_${last}_${U}_E3.pt $P -m ee_field_rl.place cands $R $U $V $E
step phys $C/phys_${R}_${last}_${U}_E3.pt $P -m ee_field_rl.place phys $R $U $V $E
step cands_f1 $C/cand_f1_V1_25_E3.pt $P -m ee_field_rl.place cands f1 25 V0,V1 E3
step phys_f1 $C/phys_f1_V1_25_E3.pt $P -m ee_field_rl.place phys f1 25 V0,V1 E3
[ -n "$SETS" ] && S="$SETS" || { S=""; for e in ${E//,/ }; do S="$S f1:V0:25:$e f1:V1:25:$e"; for v in ${V//,/ }; do S="$S $R:$v:$U:$e"; done; done; }
step score ee_field_rl/results/score_$R.json $P -m ee_field_rl.score $R $S
echo "$(date +%T) ALL DONE"
