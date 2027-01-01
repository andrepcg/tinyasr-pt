#!/bin/bash
# Score finished models everywhere: private recordings here, public speech on Modal; then the table and the rules against the original.
# usage: bash tools/score/compare.sh NAME...    (NAME as in run2/out/NAME.tzf.gz on the volume)
export MODAL_IMAGE_BUILDER_VERSION=2025.06 PYTHONUTF8=1 MSYS_NO_PATHCONV=1
P=".venv/Scripts/python.exe -X utf8"; T=exp/eval/compare-$(date +%H%M%S)
M=published=base/models/en-es-it-pt.tzf.gz; for n in "$@"; do M=$M,$n=run2/out/$n.tzf.gz; done
modal run cloud/interviews.py --parliament --models $M > $T-cloud.txt 2>&1 &
sh tools/score/round.sh "$@" > $T-here.txt 2>&1 & wait
grep -a "wrong words\|FAILED" $T-cloud.txt | cut -c1-200
for n in "$@"; do $P tools/score/evaluate.py --model models/$n.tzf.gz --name $n --only parliament --ready > exp/eval/$n-parl.txt 2>&1 || tail -2 exp/eval/$n-parl.txt; done
$P tools/score/table.py "$@" --sets recordings,everyday,everyday2,noisy,parliament | sed "s/'total': //; s/'wrong_unit'/unit/; s/   */ /g"
for n in "$@"; do $P tools/score/gate.py $n published > exp/eval/$n-gate.txt 2>&1; echo "== $n"; grep "^[A-Z1-9]\|ROSE\|best seen" exp/eval/$n-gate.txt | cut -c1-150; done
