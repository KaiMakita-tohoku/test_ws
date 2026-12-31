#!/bin/bash
# bash ee_field_rl/main.sh RUN LOGDIR [V0,V1]   (from src/): 25 updates of the variants together, then for each the test with the whole robot (B-F, 128 starts of g2), report, films. ONLY with the user's approval; nothing else may use the GPU.
# The same command goes on after a stop: finished updates and finished steps are not repeated. UNTIL=25. FROM_MODEL=0 and FEW=16 only for trying the chain with an untrained throw-away model.
cd "$(dirname "$0")/.."; P="/home/makita/test_ws/env/isaaclab_venv/bin/python -W ignore"; R=$1; L=$2; V=${3:-V0,V1}; U=${UNTIL:-25}; mkdir -p "$L"
W=ee_whole_body/cache; M=ee_motion/cache
step() { # name, file that proves it, command ..
  local n=$1 f=$2; shift 2
  [ -e "$f" ] && { echo "$(date +%T) $n: done before"; return 0; }
  local t=$SECONDS
  for try in 1 2 3; do "$@" > "$L/$n.log" 2>&1; local r=$?; [ $r -eq 3 ] || break; echo "$(date +%T) $n: self check of the simulator failed, once more"; done
  [ -e "$f" ] || { echo "$(date +%T) FAILED $n (code $r)"; tail -n 4 "$L/$n.log"; exit 1; }
  echo "$(date +%T) $n $((SECONDS - t)) s"
}
if [ -z "$FROM_MODEL" ]; then 
  # training is done when EVERY variant has all updates, its checkpoint and its log (train.finished writes the file only then)
  step train "ee_field_rl/cache/${R}_${U}_trained" bash -c "$P -m ee_field_rl.train main $R $V $U && $P -m ee_field_rl.train finished $R $V $U && touch ee_field_rl/cache/${R}_${U}_trained"; fi
A=""
for v in ${V//,/ }; do
  m=${R}_$v; N=G_${m}_$U; A="$A $N"
  step cands_$v $M/cand_$N.pt $P -m ee_field_rl.evaluate cands $m $U
  step phys_$v $M/phys_$N.pt $P -m ee_field_rl.evaluate phys $m $U
  step search_$v $W/bf_$N.pt $P -m ee_field_rl.whole search $N $FEW
  step follow_$v $W/bf_track_$N.pt $P -m ee_field_rl.whole follow $N
done
set -- $A
rm -f ee_field_rl/results/whole_$1.json
step report ee_field_rl/results/whole_$1.json $P -m ee_field_rl.whole report $A
[ -z "$FEW" ] && step films ee_field_rl/results/videos/$1.json $P -m ee_field_rl.film_after $A
echo "$(date +%T) ALL DONE"
