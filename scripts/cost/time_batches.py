"""Wall-clock per batch of the report's methods exactly as their accuracy runs compute them (GPU; no labels): CUDA-synchronised
time per batch of 64 on six cells of the primary test images (heldout4; 2,000 images each, the order of the accuracy runs), the first two batches of each cell
dropped. Every forward-only arm is an arm of scripts/episodic/run_forward_only.py and each batch runs through its forward_batch,
the function the accuracy runs call: statistics in float64, the maps' eigendecomposition refreshed on every batch, the spectral
gate where the arm has one, and for the cascade the extra branches only on the images above the entropy threshold. 'eta+neo' and
'sar+neo' are ETA and SAR as scripts/episodic/run_gradient_host.py runs them (host_batch: forward, entropy backward and update,
fresh weights per cell), followed by NEO on the recorded head input, which the accuracy runs apply when scoring
(score_gradient_host.py: the running mean of the head inputs, batch included, subtracted before the classifier). With --repeats R
every arm is timed R times per cell, the order of the arms reversed on every second pass, and the batches of all passes are
pooled, so that a busy spell of the shared GPU does not land on one arm. Logits are saved, so score_timing.py scores every arm
and the logits can be compared with those of the accuracy runs. Writes <out-dir>/timing_<split>_<model><tag>.json.

    python scripts/cost/time_batches.py --repeats 3 --stats stats/vitb_blocks.pt --tag _tables \\
        --imagenet-val $IMAGENET_VAL --imagenet-c $IMAGENET_C --out-dir runs
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.episodic.run_forward_only import ARMS as FORWARD_ARMS, forward_batch, rule_arm  # noqa: E402
from scripts.episodic.run_gradient_host import host_batch  # noqa: E402
from tokalign import data, hosts, models  # noqa: E402
from tokalign.aligner import BATCH, Aligner, Running, load_source, set_fp32  # noqa: E402

CELLS = ['gaussian_noise-5', 'defocus_blur-3', 'snow-5', 'contrast-5', 'pixelate-3', 'jpeg_compression-5']
HOST_ARMS = {'eta+neo': hosts.ETA, 'sar+neo': hosts.SAR}
# every row with a time in Table 1 and tab:others (other TTA methods): NEO, TokAlign alone, the main path gated (Table 1, tab:others) and ungated, the
# calibrated cascade with branches 4 and 11, each branch alone, the random-image control, ETA with NEO and SAR with NEO
TABLE_ARMS = ['neo', 'tok', 'tok+place_b6', 'pair_gated', 'rule_t6_b4b11_gated', 'rule_t6_b4_gated', 'rule_t6_b11_gated',
              'rule_t6_b4b11_random_gated', 'eta+neo', 'sar+neo']


def arm_config(name):
    """The accuracy runs' configuration of a forward-only arm (None for a host arm)."""
    if name in HOST_ARMS:
        return None
    return FORWARD_ARMS[name] if name in FORWARD_ARMS else rule_arm(name)


def neo_on_head_input(model, run, h):
    """NEO on the head input recorded during a host's forward, as score_gradient_host.py applies it to the accuracy runs."""
    run.update(h)
    return model.head(model.pre_logits((h.double() - run.mean()).float()))


def gpu_processes():
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True, timeout=30).stdout
        return len([line for line in out.splitlines() if line.strip()])
    except (OSError, subprocess.SubprocessError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true', help='one cell, 320 images')
    ap.add_argument('--model', choices=['vitb', 'vits'], default='vitb')
    ap.add_argument('--arms', nargs='*', default=TABLE_ARMS)
    ap.add_argument('--tag', default='')
    ap.add_argument('--stats', required=True)
    ap.add_argument('--imagenet-val', required=True)
    ap.add_argument('--imagenet-c', required=True)
    ap.add_argument('--cache-dir', default=None)
    ap.add_argument('--out-dir', default='runs')
    ap.add_argument('--repeats', type=int, default=1, help='passes over the arms per cell (the order reversed on every second pass), batches pooled')
    ap.add_argument('--split', choices=['design', 'heldout4'], default='heldout4', help='the images of the six cells (the report times the primary test images)')
    args = ap.parse_args()
    cfgs = {a: arm_config(a) for a in args.arms}
    set_fp32(); torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    dev = torch.device('cuda')
    cells, n_eval = (CELLS[:1], 320) if args.smoke else (CELLS, 2000)
    src = load_source(args.stats, dev)
    index = data.ImageNetIndex(args.imagenet_val)
    idx = data.split_indices(args.split)[:n_eval]
    out_dir, store = Path(args.out_dir), Path(args.out_dir) / 'logits'
    store.mkdir(parents=True, exist_ok=True)
    import timm
    rec = {'batch': BATCH, 'n_eval': n_eval, 'repeats': args.repeats, 'split': args.split, 'stats': args.stats, 'arms': cfgs,
           'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'timm': timm.__version__, 'python': platform.python_version(),
           'started': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'other_gpu_processes': {}, 'runs': {}}
    name = f'timing_{args.split}_{args.model}{args.tag}{"_smoke" if args.smoke else ""}'
    sync = torch.cuda.synchronize
    for cell in cells:
        imgs = data.load_images(index, cell, idx, args.imagenet_c, args.cache_dir)
        rec['other_gpu_processes'][cell] = gpu_processes()
        pooled = {}
        for rep in range(args.repeats):
            for arm in (args.arms if rep % 2 == 0 else args.arms[::-1]):
                cfg = cfgs[arm]
                model = models.build(args.model).to(dev)
                if cfg is None:                                          # ETA or SAR (fresh weights), NEO on the recorded head input
                    tap, run, host, al = models.HeadInput(model), Running(model.embed_dim, dev), HOST_ARMS[arm](model, BATCH), None
                else:
                    tap, run, host, al = None, None, None, Aligner(model, src, cfg, dev)
                logits = np.zeros((n_eval, 1000), np.float16); times = []
                for s in range(0, n_eval, BATCH):
                    x = models.to_input(imgs[s:s + BATCH], dev); sync(); t0 = time.perf_counter()
                    if host is None:
                        out = forward_batch(al, model, x, cfg)
                    else:
                        tap.h = None
                        host_batch(host, None, None, x)
                        with torch.no_grad():
                            out = neo_on_head_input(model, run, tap.h)
                    sync(); times.append(time.perf_counter() - t0)
                    if not torch.isfinite(out).all():
                        raise FloatingPointError(f'non-finite logits: {arm} {cell}')
                    logits[s:s + BATCH] = out.half().cpu().numpy()
                if al is not None:
                    al.remove()
                if tap is not None:
                    tap.remove()
                path = store / f'{name}_{arm}_{cell}.npz'; np.savez(path, index=idx, logits=logits)
                pooled.setdefault(arm, []).extend(np.array(times[2:]) * 1000)
                ms = np.array(pooled[arm]); k = len(ms) // (rep + 1)
                rec['runs'].setdefault(arm, {})[cell] = {'path': str(path.resolve()), 'ms_per_batch_mean': float(ms.mean()), 'ms_per_batch_median': float(np.median(ms)),
                                                         'passes': rep + 1, 'ms_per_pass': [float(np.mean(ms[i * k:(i + 1) * k])) for i in range(rep + 1)],
                                                         **({'routed_fraction': float(np.mean(al.exit_log))} if al is not None and al.exit else {})}
                print(f'{cell}/{arm} pass {rep + 1}: {np.mean(np.array(times[2:]) * 1000):.1f} ms/batch', flush=True)
                del model, host
                torch.cuda.empty_cache()
        (out_dir / f'{name}.json').write_text(json.dumps(rec, indent=1) + '\n')
    rec['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    (out_dir / f'{name}.json').write_text(json.dumps(rec, indent=1) + '\n')


if __name__ == '__main__':
    main()
