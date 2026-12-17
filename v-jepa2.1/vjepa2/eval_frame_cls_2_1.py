"""
Frozen-encoder frame classification probe for V-JEPA 2.1 checkpoints.

Runs the probe of jepa/eval_frame_cls.py unchanged (same 16-frame windows,
per-slice mean pooling, linear probe, weight-decay / epoch selection on
validation, val / test metrics), so the numbers are directly comparable with
jepa/eval-cls/*. Only the encoder is different: the V-JEPA 2.1 ViT (RoPE,
modality embedding), whose eval-mode output is the last layer after its
final norm, [B, 8 * 14 * 14, 1024] as for V-JEPA.

Usage (from the vjepa2/ directory):
  python eval_frame_cls_2_1.py --checkpoint logs-iugc/vitl16-ppo/latest.pth.tar --out_dir eval-cls/2.1-ppo-e300
  python eval_frame_cls_2_1.py --random_init --out_dir eval-cls/2.1-random-init
All other options: see jepa/eval_frame_cls.py.
"""

import importlib.util

import torch

import app.vjepa_2_1.models.vision_transformer as vit_2_1

JEPA_EVAL = '/scratch/frafsani/V-Jepa/jepa/eval_frame_cls.py'

_spec = importlib.util.spec_from_file_location('jepa_eval_frame_cls', JEPA_EVAL)
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


def load_encoder(args, device):
    # -- architecture flags of configs/train_2_1/iugc/vitl16_*.yaml
    encoder = vit_2_1.__dict__[args.model_name](
        img_size=args.crop_size,
        patch_size=16,
        num_frames=probe.NUM_FRAMES,
        tubelet_size=probe.TUBELET,
        uniform_power=True,
        use_sdpa=True,
        use_rope=True,
        interpolate_rope=True,
        modality_embedding=True,
        img_temporal_dim_size=None,
        n_registers=0,
        has_cls_first=False,
    )
    epoch = None
    if not args.random_init:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        epoch = checkpoint.get('epoch')
        state = checkpoint[args.checkpoint_key]
        state = {k.replace('module.', '').replace('backbone.', ''): v for k, v in state.items()}
        # -- the released checkpoint also has the image-input patch embedding, unused for video
        state = {k: v for k, v in state.items() if not k.startswith('patch_embed_img.')}
        msg = encoder.load_state_dict(state, strict=True)
        print(f'Loaded {args.checkpoint_key} from {args.checkpoint} (epoch {epoch}): {msg}')
        del checkpoint
    else:
        print('Using a randomly initialised V-JEPA 2.1 encoder (baseline)')
    encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False
    return encoder, epoch


probe.load_encoder = load_encoder

if __name__ == '__main__':
    probe.main()
