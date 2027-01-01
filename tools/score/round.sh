#!/bin/sh
# Fetch finished models from Modal and score them on the private recordings, on this computer. Public speech runs on Modal: cloud/interviews.py.
# usage: sh tools/score/round.sh NAME...   (NAME as in run2/out/NAME.tzf.gz)
export PYTHONUTF8=1 MSYS_NO_PATHCONV=1
PY=.venv/Scripts/python.exe
for n in "$@"; do [ -f models/$n.tzf.gz ] || modal volume get tinyasr-smoke run2/out/$n.tzf.gz models/$n.tzf.gz > /dev/null 2>&1 || echo "$n: not there"; done
for n in "$@"; do for s in recordings everyday everyday2 noisy; do
  $PY tools/score/evaluate.py --model models/$n.tzf.gz --name $n --only $s --workers 10 > exp/eval/$n-$s.txt 2>&1 || tail -2 exp/eval/$n-$s.txt
done; echo "$n done $(date +%T)"; done
