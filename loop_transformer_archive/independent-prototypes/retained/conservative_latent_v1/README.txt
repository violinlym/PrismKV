Frozen research prototype. Copy these files into an experiment directory containing model/ (Ouro revision in MANIFEST), then run with the existing .venv-gpu environment.
CUDA_VISIBLE_DEVICES=0 .venv-gpu/bin/python run_conservative_pilot.py --all-tasks --worker 0 --workers 8
Repeat workers 1..7 on corresponding GPUs. Existing outputs are skipped.
Pilot scores and all generation outputs are retained here. Evaluation uses the parent score_code_pilot.py, code_targets.json, and EvalPlus 0.3.1 in a network-isolated unshare environment.
