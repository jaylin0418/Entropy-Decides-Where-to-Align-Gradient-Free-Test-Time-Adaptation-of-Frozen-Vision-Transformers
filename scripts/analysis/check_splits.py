"""Writes the split manifests and checks the data splits against the run records (CPU; no model, labels only to compare).

ImageNet-C and ImageNet-C-bar are made from ImageNet validation images and keep each file's name, so an image ID is the
validation file name (ILSVRC2012_val_XXXXXXXX). ImageNet-R and ImageNet-Sketch have their own images, identified by their path
inside the dataset. The script
  1. writes data/splits/imagenet_val.csv (ID, wnid, split) for every ImageNet split the report uses and
     data/splits/imagenet_r.csv, data/splits/imagenet_sketch.csv (path, wnid, cell, split) for the natural datasets,
  2. counts the distinct IDs per split and the overlap of every pair of splits,
  3. reads the image IDs every run saved next to its predictions (the 'index' array of each logits file, the 'labels' array of a
     natural cell) and checks that each cell of a run used exactly its split's IDs in the same order,
  4. checks that every ImageNet-C and ImageNet-C-bar file of the dev and primary test IDs exists under the validation file's name,
  5. checks on a sample that a corrupted file is a version of the validation image of the same name: among the sampled IDs, the
     clean image most correlated with each corrupted file (grayscale, 56 x 56) is the one with its name,
  6. recomputes the pixel-patch mean and covariance of the 3,000 source images from their IDs and compares them with the saved
     source statistics (and with the same statistics of the dev images, which must differ).
Writes results/scores/split_check.json, which scripts/make_paper_numbers.py reads.

    python scripts/analysis/check_splits.py --imagenet-val $IMAGENET_VAL --imagenet-c $IMAGENET_C --imagenet-c-bar $IMAGENET_C_BAR \\
        --imagenet-r $IMAGENET_R --imagenet-sketch $IMAGENET_SKETCH --runs runs --stats stats/vitb_blocks.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tokalign import data, models  # noqa: E402
from tokalign.runner import BATCH  # noqa: E402
from tokalign.stages import Running, unfold  # noqa: E402

SPLITS = ('design', 'source', 'heldout', 'heldout2', 'heldout3', 'heldout4', 'pea_source', 'source_extended')
PRIMARY = ('design', 'source', 'heldout4')
PAIR_CELLS = {'inc': 'brightness-3', 'cbar': 'brownish_noise-3'}       # mild shifts, for the pairing check


def ids(split):
    return [data.val_name(int(i))[:-5] for i in data.split_indices(split)]


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def gray56(a):
    """uint8 (224, 224, 3) -> standardized grayscale 56 x 56 vector."""
    g = a.astype(np.float64).mean(2).reshape(56, 4, 56, 4).mean((1, 3)).ravel()
    return (g - g.mean()) / (g.std() + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--imagenet-val', required=True)
    ap.add_argument('--imagenet-c', required=True)
    ap.add_argument('--imagenet-c-bar', required=True)
    ap.add_argument('--imagenet-r', required=True)
    ap.add_argument('--imagenet-sketch', required=True)
    ap.add_argument('--runs', required=True, help='directory of the run manifests (their logits paths are read)')
    ap.add_argument('--stats', required=True, help='saved source statistics of ViT-B/16 (pixel-patch part checked)')
    ap.add_argument('--pair-sample', type=int, default=200)
    ap.add_argument('--out', default=str(ROOT / 'results' / 'scores' / 'split_check.json'))
    args = ap.parse_args()
    index = data.ImageNetIndex(args.imagenet_val)
    out = {}

    # 1-2: ImageNet manifest, counts and overlaps
    S = {s: ids(s) for s in SPLITS}
    rows = [(i, index.wnid_of[i + '.JPEG'], s) for s in SPLITS for i in S[s]]
    write_csv(ROOT / 'data' / 'splits' / 'imagenet_val.csv', ('image_id', 'wnid', 'split'), rows)
    out['imagenet'] = {'n': {s: len(set(S[s])) for s in SPLITS},
                       'overlap': {f'{a}&{b}': len(set(S[a]) & set(S[b])) for a, b in combinations(SPLITS, 2)}}
    natural = {}
    for name, root in (('r', args.imagenet_r), ('sketch', args.imagenet_sketch)):
        nx = data.NaturalIndex(root, index, name)
        rows, cells = [], {}
        for split in ('design', 'heldout'):
            for cell in nx.cells(split):
                files = nx.files[nx.cell_slice(cell)]
                cells[cell] = [str(f.relative_to(nx.root)) for f in files]
                rows += [(p, p.split('/')[0], cell, 'dev' if split == 'design' else 'test') for p in cells[cell]]
        write_csv(ROOT / 'data' / 'splits' / f'imagenet_{name}.csv', ('path', 'wnid', 'cell', 'split'), rows)
        dev = {p for c, ps in cells.items() if '-d' in c for p in ps}; test = {p for c, ps in cells.items() if '-h' in c for p in ps}
        natural[name] = {'nx': nx, 'cells': cells}
        out[name] = {'total_images': len(nx.files), 'classes': len(nx.class_labels), 'dev': len(dev), 'test': len(test),
                     'dev&test': len(dev & test), 'cells': {c: len(ps) for c, ps in cells.items()}}

    # 3: the IDs every run used, from the arrays saved with its predictions
    want = {s: data.split_indices(s) for s in SPLITS + ('design_extended',)}
    runs, bad, missing = {}, [], []
    for man in sorted(Path(args.runs).glob('*.json')):
        try:
            rec = json.loads(man.read_text())
        except json.JSONDecodeError:
            continue
        if 'runs' not in rec or man.stem.endswith('_smoke') or not isinstance(rec['runs'], dict):
            continue
        m = re.match(r'^[a-z_]+?_(design_extended|design|heldout\d?)_', man.stem)
        split, model, ds = rec.get('split') or (m.group(1) if m else None), rec.get('model', 'vitb'), rec.get('dataset', 'inc')
        r = runs.setdefault(man.stem, {'split': split, 'model': model, 'dataset': ds, 'cells': {}, 'files': 0})
        for arm, cells in rec['runs'].items():
            if not isinstance(cells, dict):
                continue
            for cell, c in cells.items():
                if not isinstance(c, dict) or 'path' not in c:
                    continue
                p = Path(c['path'])
                if not p.exists():
                    missing.append(str(p)); continue
                z = np.load(p)
                kind = ('natural' if data.is_natural_cell(cell) else 'cbar' if cell in data.CBAR_CELLS else 'clean' if cell == 'clean'
                        else 'inc' if cell in data.CELLS else None)
                if kind is None:                                   # streams and other records that are not one cell
                    continue
                r['files'] += 1
                if kind == 'natural':
                    nm = cell.rsplit('-', 1)[0]
                    ok = nm in natural and np.array_equal(z['labels'], natural[nm]['nx'].labels_of(cell))
                    r['cells'].setdefault(kind, set()).add(cell)
                else:
                    sp = (rec.get('clean_split') or split) if kind == 'clean' else split
                    sp = sp if sp in want else None
                    ix = z['index']
                    ok = sp is not None and np.array_equal(ix, want[sp][:len(ix)]) and len(ix) == rec.get('n_eval', len(ix))
                    r['cells'].setdefault(kind, set()).add(cell)
                if not ok:
                    bad.append(f'{man.stem}/{arm}/{cell}')
    out['runs'] = {'manifests': len(runs), 'logits_files': sum(r['files'] for r in runs.values()), 'mismatches': bad, 'missing_files': len(missing),
                   'by_split': {}}
    for name, r in runs.items():
        key = f"{r['split']}|{r['model']}|{r['dataset']}"
        b = out['runs']['by_split'].setdefault(key, {'manifests': 0, 'files': 0, 'inc_cells': set(), 'cbar_cells': set(), 'natural_cells': set(), 'clean': False})
        b['manifests'] += 1; b['files'] += r['files']
        b['inc_cells'] |= r['cells'].get('inc', set()); b['cbar_cells'] |= r['cells'].get('cbar', set()); b['natural_cells'] |= r['cells'].get('natural', set())
        b['clean'] = b['clean'] or bool(r['cells'].get('clean'))
    for b in out['runs']['by_split'].values():
        for k in ('inc_cells', 'cbar_cells', 'natural_cells'):
            b[k] = len(b[k])

    # 4: every corrupted file of the dev and primary test IDs exists under the validation file's name
    out['files'] = {}
    for bench, root, cells in (('inc', args.imagenet_c, data.CELLS), ('cbar', args.imagenet_c_bar, data.CBAR_CELLS)):
        for split in ('design', 'heldout4'):
            n = absent = 0
            for cell in cells:
                corr, sev = cell.rsplit('-', 1)
                for i in S[split]:
                    n += 1; absent += not (Path(root) / corr / sev / index.wnid_of[i + '.JPEG'] / (i + '.JPEG')).exists()
            out['files'][f'{bench}|{split}'] = {'versions': n, 'absent': absent}

    # 5: a corrupted file is a version of the validation image of the same name (retrieval among the sampled IDs)
    rng = np.random.default_rng(0)
    out['pairing'] = {}
    for split in ('design', 'heldout4'):
        pick = np.sort(rng.choice(want[split], args.pair_sample, replace=False))
        clean = np.stack([gray56(a) for a in data.load_cell(index, 'clean', pick, clean_resize=256)])
        for bench, root in (('inc', args.imagenet_c), ('cbar', args.imagenet_c_bar)):
            cor = np.stack([gray56(a) for a in data.load_cell(index, PAIR_CELLS[bench], pick, root)])
            sim = cor @ clean.T / clean.shape[1]
            out['pairing'][f'{bench}|{split}'] = {'cell': PAIR_CELLS[bench], 'sample': len(pick), 'top1_same_id': float((sim.argmax(1) == np.arange(len(pick))).mean()),
                                                  'corr_same_id_mean': float(np.diag(sim).mean()), 'corr_other_id_mean': float((sim.sum() - np.trace(sim)) / (sim.size - len(pick)))}

    # 6: the pixel-patch statistics of the source IDs reproduce the saved ones (the dev IDs do not)
    saved = torch.load(args.stats, map_location='cpu', weights_only=False)
    def tok_stats(split):
        imgs = data.load_cell(index, 'clean', data.split_indices(split)[:3000], clean_resize=models.clean_resize('vitb'))
        run = Running(768, torch.device('cpu'))
        for s in range(0, len(imgs), BATCH):
            run.update(unfold(models.to_input(imgs[s:s + BATCH], torch.device('cpu'))))
        return run.mean(), run.cov()
    out['source_stats'] = {}
    for split in ('source', 'design'):
        mu, cov = tok_stats(split)
        out['source_stats'][split] = {'max_abs_diff_mean': float((mu - saved['tok_mu'].double()).abs().max()), 'max_abs_diff_cov': float((cov - saved['tok_cov'].double()).abs().max())}
    out['source_stats']['saved_n_images'] = int(saved['n_images'])
    out['source_stats']['cov_scale'] = float(saved['tok_cov'].abs().max())

    Path(args.out).write_text(json.dumps(out, indent=1, default=sorted) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'runs'}, indent=1, default=sorted)[:4000])
    print('runs:', {k: v for k, v in out['runs'].items() if k != 'by_split'})


if __name__ == '__main__':
    main()
