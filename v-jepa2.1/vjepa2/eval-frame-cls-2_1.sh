#!/bin/bash
#SBATCH -N 1            # number of nodes
#SBATCH -c 8            # number of cores
#SBATCH --mem=64G       # amount of memory
#SBATCH -G a100:1       # GPU
#SBATCH -t 0-08:00:00     # time in d-hh:mm:ss
#SBATCH -p general      # partition
#SBATCH -q grp_twu02       # QOS
#SBATCH -o logs-iugc/slurm.%j.out # file to save job's STDOUT (%j = JobId)
#SBATCH -e logs-iugc/slurm.%j.err # file to save job's STDERR (%j = JobId)
#SBATCH --mail-type=ALL # Send an e-mail when a job starts, stops, or fails
#SBATCH --export=NONE   # Purge the job-submitting shell environment

# Frozen-encoder frame classification (standard plane vs non-standard plane)
# of V-JEPA 2.1 checkpoints, with the probe of jepa/eval_frame_cls.py.
#
# Usage (from the vjepa2/ directory):
#   sbatch eval-frame-cls-2_1.sh <name>=<checkpoint> [<name>=<checkpoint> ...]
#   sbatch eval-frame-cls-2_1.sh 2.1-random-init=none     # untrained-encoder baseline
#   sbatch eval-frame-cls-2_1.sh <name>=<checkpoint>@<key>  # weights under another key
#   sbatch eval-frame-cls-2_1.sh <specs...> -- --frame_step 4  # extra eval_frame_cls.py options
#
# Released V-JEPA 2.1 ViT-L, no IUGC training:
#   sbatch eval-frame-cls-2_1.sh 2.1-released=/scratch/frafsani/V-Jepa/pretrained/vjepa2_1_vitl_dist_vitG_384.pt@ema_encoder
#
# Example:
#   sbatch eval-frame-cls-2_1.sh 2.1-ppo-e300=logs-iugc/vitl16-ppo/latest.pth.tar
#
# Each run writes eval-cls/<name>/{results.json,predictions_val.csv,predictions_test.csv}
# and its log to eval-cls/<name>.log; eval-cls/summary_all.txt lists these
# next to the V-JEPA results in jepa/eval-cls/.

module load mamba/latest

# -- psutil (needed by src/utils/monitoring.py) is installed outside the training environment
export PYTHONPATH=/scratch/frafsani/V-Jepa/v21_pydeps
# -- ignore ~/.local: its torch 2.14 shadows the environment's torch 2.12 and its
# triton kernels cannot be compiled here (no Python.h in vjepa_env)
export PYTHONNOUSERSITE=1

PYTHON=/scratch/frafsani/V-Jepa/vjepa_env/bin/python

mkdir -p eval-cls

# -- specs before "--", eval_frame_cls.py options after it
SPECS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do SPECS+=("$1"); shift; done
[ "$1" = "--" ] && shift
EXTRA=("$@")

for spec in "${SPECS[@]}"; do
    name="${spec%%=*}"
    ckpt="${spec#*=}"
    key=target_encoder
    if [ "${ckpt#*@}" != "$ckpt" ]; then key="${ckpt##*@}"; ckpt="${ckpt%@*}"; fi
    if [ "$ckpt" = "none" ]; then
        $PYTHON eval_frame_cls_2_1.py --random_init --out_dir "eval-cls/$name" "${EXTRA[@]}" > "eval-cls/$name.log" 2>&1
    else
        $PYTHON eval_frame_cls_2_1.py --checkpoint "$ckpt" --checkpoint_key "$key" --out_dir "eval-cls/$name" "${EXTRA[@]}" > "eval-cls/$name.log" 2>&1
    fi
    echo "$name finished with exit code $?"
done

# -- summary table: V-JEPA (jepa/eval-cls) and V-JEPA 2.1 (eval-cls) runs
$PYTHON - <<'PY' > eval-cls/summary_all.txt
import glob, json
keys = ['acc', 'balanced_acc', 'f1', 'auroc']
print(f"{'model':<22}{'epoch':>6}  " + '  '.join(f'val_{k:<13}' for k in keys) + '  ' + '  '.join(f'test_{k:<12}' for k in keys))
for prefix, root in (('v1/', '/scratch/frafsani/V-Jepa/jepa/eval-cls'), ('v2.1/', 'eval-cls')):
    for path in sorted(glob.glob(f'{root}/*/results.json')):
        r = json.load(open(path))
        name = prefix + path.split('/')[-2]
        print(f"{name:<22}{str(r['pretrain_epoch']):>6}  "
              + '  '.join(f"{r['val'][k]:<17.4f}" for k in keys) + '  '
              + '  '.join(f"{r['test'][k]:<17.4f}" for k in keys))
PY
cat eval-cls/summary_all.txt
