"""
Single-GPU launcher for V-JEPA 2.1 pretraining (used by pre-train-iugc.sh).

app/main.py always starts torch.distributed on port 37129, so a second job
on the same node fails ("address already in use") and then crashes when the
trainer wraps the model in DistributedDataParallel. This launcher picks the
port from the Slurm job id (or $IUGC_MASTER_PORT) and runs app/main.py's
process_main in this process, so the exit code is the training's.

Usage (from the vjepa2/ directory):
  python iugc/launch.py --fname configs/train_2_1/iugc/vitl16_baseline.yaml
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.utils.distributed as distributed  # noqa: E402

port = int(os.environ.get('IUGC_MASTER_PORT', 20000 + int(os.environ.get('SLURM_JOB_ID', '0')) % 20000))
distributed.init_distributed.__defaults__ = (port, (None, None))

from app.main import process_main  # noqa: E402

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--fname', type=str, required=True, help='config file')
    args = parser.parse_args()
    print(f'torch.distributed port: {port}', flush=True)
    process_main(rank=0, fname=args.fname, world_size=1, devices=['cuda:0'])
