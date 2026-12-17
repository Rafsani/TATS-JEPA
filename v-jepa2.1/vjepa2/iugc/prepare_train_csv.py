"""
Write the IUGC training list in the format the V-JEPA 2.1 loader reads.

The V-JEPA (1) runs read
  dataset/DatasetV3/train-.../train/updated_jepa.csv     "<video path>,<label>"
The 2.1 VideoDataset reads "<video path> <label>" (space separated) and does
not resolve missing paths. Standard-plane videos are listed as '<name>.avi'
but stored as '<name>__<name>.avi', so every path is resolved here (same rule
as jepa/eval_frame_cls.py) and the list is written as

  iugc/train_paths.csv                                   "<video path> <label>"

Usage (from the vjepa2/ directory):
  python iugc/prepare_train_csv.py
"""

import argparse
import os

DATA_ROOT = '/scratch/frafsani/V-Jepa/dataset/DatasetV3'


def resolve_video_path(path):
    if os.path.exists(path):
        return path
    folder, name = os.path.split(path)
    stem, ext = os.path.splitext(name)
    doubled = os.path.join(folder, f'{stem}__{stem}{ext}')
    if os.path.exists(doubled):
        return doubled
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', type=str,
                   default=f'{DATA_ROOT}/train-20251119T060603Z-1-001/train/updated_jepa.csv')
    p.add_argument('--dst', type=str, default=os.path.join(os.path.dirname(__file__), 'train_paths.csv'))
    args = p.parse_args()

    rows, missing = [], []
    with open(args.src, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            video, label = line.rsplit(',', 1)
            resolved = resolve_video_path(video)
            if resolved is None:
                missing.append(video)
                continue
            if ' ' in resolved:
                raise ValueError(f'space in path, the 2.1 loader would split it: {resolved}')
            rows.append(f'{resolved} {int(label)}')

    with open(args.dst, 'w', encoding='utf-8') as f:
        f.write('\n'.join(rows) + '\n')
    print(f'wrote {len(rows)} videos to {args.dst} ({len(missing)} missing)')
    for m in missing:
        print(f'  missing: {m}')


if __name__ == '__main__':
    main()
