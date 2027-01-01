@echo off
rem CONFIG, MIX and DEV may be set beforehand to other files.
rem train-local.bat NAME END_STEP COOLDOWN MAX_DURATION [more run.py arguments, such as --resume]
setlocal
set H=%~dp0
if not defined CONFIG set CONFIG=%H%run.json
if not defined MIX set MIX=%H%lists\mix.json
if not defined DEV set DEV=%H%lists\falardev.jsonl.gz
set B=%H%data\base\checkpoints\float32\en-es-it-pt
"%H%venv\Scripts\python.exe" "%H%train\run.py" --icefall-root "%H%src\icefall" --config "%CONFIG%" --exp-dir "%H%exp\%1" --init "%B%\model.safetensors" --tok-dir "%B%\tokenizer" --mix "%MIX%" --dev "%DEV%" --langs en,es,it,pt --start-step 1000 --end-step %2 --cooldown %3 --max-duration %4 --save-every 250 --lr-scale 0.07 %5 %6 %7 %8
