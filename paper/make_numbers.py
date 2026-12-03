"""Writes paper/numbers.tex: every result number printed in the course report (paper/report/report.tex) as a macro \\pn{<key>}, formatted from results/paper_numbers.json. Differences, ranges and
counts are computed here from the stored values; the format of each number is the one the report prints. Hyper-
parameters, data sizes and numbers quoted from other papers stay literal in the .tex files (see
results/number_inventory.csv for the source of every number).
Usage: python3 paper/make_numbers.py
"""
import json
import sys
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
J = json.loads((ROOT / 'results' / 'paper_numbers.json').read_text())
OUT = Path(__file__).resolve().parent / 'numbers.tex'
CORR = ('gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur', 'snow',
        'frost', 'fog', 'brightness', 'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression')
N = {}


def v(path):
    x = J
    for k in path.split('/'):
        x = x[k]
    return x


def fmt(x, spec):
    """Python format spec; 'up' + spec rounds half up on the shortest decimal form of x (how a value read off a table
    by hand is rounded)."""
    if spec.startswith('up'):
        q = Decimal(1).scaleb(-int(spec[-2]))
        return str(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))
    m = re.fullmatch(r'(\+?)\.(\d)f', spec)
    if m and isinstance(x, (int, float)) and np.isfinite(x):   # half up on the exact value: scores are means of multiples of 0.05, so ties are common
        d = Decimal(format(x, '.9f')).quantize(Decimal(1).scaleb(-int(m.group(2))), rounding=ROUND_HALF_UP)
        d = d.copy_abs() if d == 0 else d                          # no negative zero
        s = ('+' if m.group(1) and d >= 0 else '') + str(d)
    else:
        s = format(x, spec)
    return re.sub(r'^[+-](0(\.0+)?)$', r'\1', s)   # a zero prints without a sign


def put(key, x, spec='.2f'):
    assert key not in N, key
    N[key] = fmt(x, spec)


def r1(x):
    return float(f'{x:.1f}')


VITB_GMACS = 17.56   # multiply-accumulates of one ViT-B/16 forward pass at 224 px, in G (counted once with fvcore; a constant of the architecture)


def build():
    """Fills N with every printed number (key -> text)."""
    N.clear()
    # ---------------- Table: TokAlign on five hosts (design cells)
    H4 = {'neo': 'two_site/held4_vitb', 'eta': 'two_site/held4_vitb', 'sar': 'extra/sar_held4', 'foa': 'extra/foa_held4', 'pea': 'extra/pea_held4', 'peaviews': 'extra/pea_held4'}
    hosts = {  # key: (alone, with TokAlign, clean alone, clean with), on the 30 cells and the clean cell of the fourth held-out set
        h: (f'{H4[h]}/episodic/{a}', f'{H4[h]}/episodic/{t}', f'{H4[h]}/clean/{a}', f'{H4[h]}/clean/{t}')
        for h, a, t in (('neo', 'neo', 'tok'), ('eta', 'eta+neo', 'tok+eta+neo'), ('sar', 'sar+neo', 'tok+sar+neo'), ('foa', 'foa', 'tok+foa'),
                        ('pea', 'pea', 'tok+pea'), ('peaviews', 'pea_aug', 'tok+pea_aug'))}
    gain = {h: v(p[1]) - v(p[0]) for h, p in hosts.items()}
    cdelta = {h: v(p[3]) - v(p[2]) for h, p in hosts.items()}
    for h, p in hosts.items():
        put(f'u.{h}.alone', v(p[0])); put(f'u.{h}.tok', v(p[1])); put(f'u.{h}.gain', gain[h], '+.2f'); put(f'u.{h}.clean', cdelta[h], '+.2f')
    put('u.peaviews.gain.abs', gain['peaviews'])
    put('u.main', v('exit/held4/inc/episodic/pair_gated'))   # the gated main path of Table 1, which on ImageNet-C equals the ungated one
    assert abs(v('exit/held4/inc/episodic/pair_gated') - v('two_site/held4_vitb/episodic/tok+place_b6')) < 1e-9, 'B.2: on ImageNet-C the gate opens on every batch'
    casc = v('rule/held4/inc/episodic/rule_t6_b4b11_gated')
    assert casc > max([v(p[0]) for p in hosts.values()] + [v('two_site/held4_vitb/episodic/tok+place_b6')]), 'tab:others bold and Results: the cascade is the best alone, above ETA, SAR, PEA and FOA'
    assert max(hosts, key=lambda h: v(hosts[h][1])) == 'eta', 'tab:others bolds ETA with NEO and TokAlign in the + TokAlign column'
    noviews = ('neo', 'eta', 'sar', 'foa', 'pea')
    put('u.range.lo', min(gain[h] for h in noviews), '+.2f'); put('u.range.hi', max(gain[h] for h in noviews), '+.2f')
    put('u.cleanmax', max(abs(c) for c in cdelta.values()))

    # ---------------- cost: the MACs of one ViT-B/16 forward pass
    put('cost.gmacs', VITB_GMACS)
    from compute_cost import MAP
    put('cost.mainpath.pct', 100 * 2 * MAP, '.1f')                       # the main path's two maps, in percent of a forward pass

    # ---------------- ablations
    ab = v('design_vitb/ablation')
    for k in ('src50', 'src300', 'src3000', 'stack_lam0', 'stack_lam0.3', 'stack_n0x16', 'stack_headn0x4', 'tok_only_nohead'):
        put(f'abl.{k}', ab[k])
    src = v('source/raw_design_vitb')
    put('abl.source', src); put('abl.lam0.cost', ab['src3000'] - ab['stack_lam0'])

    # ---------------- baselines (FOA, PEA)
    put('foa.2k', v('design_vitb/foa_2k/foa'), '.1f'); put('foa.2k.neo', v('design_vitb/foa_refs_2k/spa1/neo'), '.1f'); put('foa.6k', v('design_vitb/foa_6k/foa'), '.1f')
    for k, p in (('pea.3k', 'pea_3k/pea'), ('pea.20k', 'pea_20k/pea'), ('pea.3k.views', 'pea_3k/pea_aug'), ('pea.20k.views', 'pea_20k/pea_aug'), ('pea.clean', 'pea_clean_20k/pea')):
        put(k, v(f'design_vitb/{p}'), '.1f')
    put('pea.source', src, '.1f'); put('pea.source.clean', v('source/raw_design_vitb_clean'), '.1f')

    # ---------------- directions that did not work: multi-block mean alignment
    put('blk.all', v('block_alignment/mean_30/mb_all_all')); put('blk.neo', v('block_alignment/mean_30/neo'))
    put('blk.late.gain', v('block_alignment/mean_30/mb_all_late') - v('block_alignment/mean_30/neo'))

    two_site()
    hier()
    robust()
    extra()
    early_exit()
    rule()
    models_datasets()
    splits()
    across()
    # one-decimal, unsigned copies of three held-out gains that the main text quotes next to one-decimal gains
    for key in ('sar.ts.h.neo.gain.px', 'cb.h.gain.twosite', 'cb.h.twosite.over.best'):
        N[key + '1'] = fmt(float(N[key]), '.1f')
    return N


SITES = ('pixel',) + tuple(f'b{k}' for k in range(1, 13))
GROUPS = {'noise': ('gaussian_noise', 'shot_noise', 'impulse_noise'), 'blur': ('defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur'),
          'weather': ('snow', 'frost', 'fog', 'brightness'), 'digital': ('contrast', 'elastic_transform', 'pixelate', 'jpeg_compression')}
CBAR_NAMES = {'blue_noise_sample': 'blue noise', 'brownish_noise': 'brownish noise', 'caustic_refraction': 'caustic refraction',
              'checkerboard_cutout': 'checkerboard cutout', 'cocentric_sine_waves': 'concentric sine waves', 'inverse_sparkles': 'inverse sparkles',
              'perlin_noise': 'Perlin noise', 'plasma_noise': 'plasma noise', 'single_frequency_greyscale': 'single-frequency greyscale',
              'sparkles': 'sparkles'}
NAMES = {'gaussian_noise': 'Gaussian noise', 'shot_noise': 'shot noise', 'impulse_noise': 'impulse noise', 'defocus_blur': 'defocus blur',
         'glass_blur': 'glass blur', 'motion_blur': 'motion blur', 'zoom_blur': 'zoom blur', 'snow': 'snow', 'frost': 'frost', 'fog': 'fog',
         'brightness': 'brightness', 'contrast': 'contrast', 'elastic_transform': 'elastic transform', 'pixelate': 'pixelate',
         'jpeg_compression': 'JPEG'}


def site_name(s):
    return 'the pixels' if s == 'pixel' else f'block {s[1:]}'


def join_names(cos):
    n = [NAMES.get(c, c) for c in cos]
    return n[0] if len(n) == 1 else ', '.join(n[:-1]) + ' and ' + n[-1]


def spearman(x, y):
    rx, ry = (np.argsort(np.argsort(v)) for v in (np.asarray(x), np.asarray(y)))
    return float(np.corrcoef(rx, ry)[0, 1])


def two_site():
    """The where-to-align study: depth sweep, drift by depth, main-path dev run and site selection, heldout3 results."""
    T = v('two_site')
    cells = [c for c in T['design_vitb']['per_cell']['neo'] if c != 'clean']
    fam_gain = lambda per_cell, base, co: np.mean([per_cell[f'{co}-{s}'] - base[f'{co}-{s}'] for s in (3, 5)])
    # ---- depth sweep (design cells): mean gain at every site, early / mid blocks, the best site per corruption
    for host, base in (('frozen', 'neo_per_cell'), ('eta', 'eta_neo_per_cell')):
        g = T['sweep_vitb'][f'{host}_gain']
        for s in SITES:
            put(f'ts.sw.{host}.{s}', g[s], '+.1f')
        early, mid = [g[f'b{k}'] for k in (1, 2, 3)], [g[f'b{k}'] for k in (4, 5, 6, 7, 8)]
        put(f'ts.sw.{host}.early.lo', min(early), '.1f'); put(f'ts.sw.{host}.early.hi', max(early), '.1f')
        put(f'ts.sw.{host}.mid.lo', min(mid), '+.1f'); put(f'ts.sw.{host}.mid.hi', max(mid), '+.1f')
        best = max((s for s in SITES if s != 'pixel'), key=g.get)
        put(f'ts.sw.{host}.best.site', site_name(best), 's'); put(f'ts.sw.{host}.best', g[best], '+.1f')
        put(f'ts.sw.{host}.best.vs.b6', g[best] - g['b6'], '.1f')
    sw = T['sweep_vitb']
    best_site = {co: max(SITES, key=lambda s: fam_gain(sw['frozen_per_cell'][s], sw['neo_per_cell'], co)) for co in CORR}
    pixel_best = [co for co in CORR if best_site[co] == 'pixel']
    mid_best = [co for co in CORR if best_site[co] in ('b4', 'b5', 'b6', 'b7', 'b8')]
    put('ts.sw.pixelbest.n', len(pixel_best), 'd'); put('ts.sw.pixelbest.names', join_names(pixel_best), 's')
    put('ts.sw.midbest.n', len(mid_best), 'd')
    put('ts.sw.pixelbest.nonnoise.names', join_names([co for co in pixel_best if co not in GROUPS['noise']]), 's')
    early_best = [co for co in CORR if best_site[co] in ('b1', 'b2', 'b3')]
    put('ts.sw.earlybest.n', len(early_best), 'd')
    b6_neg = [co for co in CORR if fam_gain(sw['frozen_per_cell']['b6'], sw['neo_per_cell'], co) < 0]
    put('ts.sw.b6neg.n', len(b6_neg), 'd'); put('ts.sw.b6neg.names', join_names(b6_neg) if b6_neg else 'none', 's')
    # ---- drift by depth (design cells): z of the spectral drift over the first k batches, pixel against block 6
    dr = T['drift_vitb']; put('ts.dr.k', dr['k_batches'], 'd')
    zco = lambda co, s: np.mean([dr['z_spec_first_k'][f'{co}-{sev}'][s] for sev in (3, 5)])
    for grp, cos in (('pixelbest', pixel_best), ('midbest', mid_best)):
        for s in ('pixel', 'b6'):
            put(f'ts.dr.{grp}.{s}', np.mean([zco(co, s) for co in cos]) if cos else float('nan'), '.0f')
    dz = [zco(co, 'b6') - zco(co, 'pixel') for co in CORR]
    dg = [fam_gain(sw['frozen_per_cell']['b6'], sw['neo_per_cell'], co) - fam_gain(sw['frozen_per_cell']['pixel'], sw['neo_per_cell'], co) for co in CORR]
    put('ts.dr.spearman', spearman(dz, dg), '+.2f')
    put('ts.dr.pixelmax.n', sum(zco(co, 'pixel') >= max(zco(co, s) for s in SITES) for co in CORR), 'd')   # the pixels are the placement of the largest drift
    put('ts.dr.b6max.names', join_names([co for co in CORR if zco(co, 'b6') > zco(co, 'pixel')]) or 'none', 's')
    put('ts.dr.agree.n', sum((a > 0) == (b > 0) for a, b in zip(dz, dg)), 'd')
    zat = lambda co, s: np.mean([dr['z_spec_first_k_after_tok'][f'{co}-{sev}'][s] for sev in (3, 5)])
    put('ts.dr.aftertok.b6.min', min(zat(co, 'b6') for co in CORR), '.0f')
    for co in CORR:
        put(f'ts.dr.{co}.pixel', zco(co, 'pixel'), '.0f'); put(f'ts.dr.{co}.b6', zco(co, 'b6'), '.0f')
        put(f'ts.dr.{co}.best', site_name(best_site[co]).replace('the pixels', 'pixels'), 's')
    # ---- main-path dev run and site selection (design cells)
    d, sel = T['design_vitb'], T['selection_vitb']
    DA = {'neo': 'neo', 'tok': 'tok', 'hc': 'headcov', 'stack': 'tok+headcov', 'b6': 'place_b6', 'twosite': 'tok+place_b6', 'stack2': 'tok+place_b6+headcov'}
    for k, a in DA.items():
        put(f'ts.d.{k}', d['episodic'][a]); put(f'ts.d.clean.{k}', d['clean'][a] - d['clean']['neo'], '+.2f')
        if k != 'neo':
            put(f'ts.d.gain.{k}', d['episodic'][a] - d['episodic']['neo'], '+.2f')
    put('ts.d.twosite.x.tok', (d['episodic']['tok+place_b6'] - d['episodic']['neo']) / (d['episodic']['tok'] - d['episodic']['neo']), '.1f')
    put('ts.d.twosite.over.tok', d['episodic']['tok+place_b6'] - d['episodic']['tok'], '+.2f')
    for k, r in (('oracle2', 'oracle_pixel_or_b6'), ('oracleany', 'oracle_any_site'), ('drift2', 'select_pixel_or_b6_by_drift'), ('driftany', 'select_site_of_largest_drift')):
        put(f'ts.sel.{k}', sel['mean_30_cells'][r]); put(f'ts.sel.{k}.gain', sel['gain_over_neo'][r], '+.2f')
    put('ts.sel.twosite.over.oracle2', sel['mean_30_cells']['two_site'] - sel['mean_30_cells']['oracle_pixel_or_b6'], '+.2f')
    put('ts.sel.drift2.pixel.n', sel['site_counts']['select_pixel_or_b6_by_drift'].get('pixel', 0), 'd')
    put('ts.sel.drift2.b6.n', sel['site_counts']['select_pixel_or_b6_by_drift'].get('b6', 0), 'd')
    put('ts.sel.driftany.sites.n', len(sel['site_counts']['select_site_of_largest_drift']), 'd')
    assert sel['k_batches'] == 5, 'C.2: the drift rules read the first 5 batches of a cell'
    # ---- the primary test images (heldout4), both backbones
    HA = {**DA, 'eta': 'eta', 'etaneo': 'eta+neo', 'etaneotok': 'tok+eta+neo', 'etaneob6': 'eta+place_b6+neo', 'etaneotwosite': 'tok+eta+place_b6+neo'}
    CO = {'neo': 'neo', 'stack': 'stack_gated', 'stack2': 'twosite_gated', 'etaneo': 'eta+neo', 'etaneotok': 'tok+eta_gated+neo', 'etaneotwosite': 'twosite+eta_gated+neo'}
    for b, blk in (('hb', 'held4_vitb'), ('hs', 'held4_vits')):
        H = T[blk]; ep, cl = H['episodic'], H['clean']
        for k, a in HA.items():
            if a in ep:
                put(f'ts.{b}.ep.{k}', ep[a]); put(f'ts.{b}.cl.{k}', cl[a])
        for k in ('tok', 'b6', 'twosite'):
            put(f'ts.{b}.gain.{k}', ep[HA[k]] - ep['neo'], '+.2f')
        put(f'ts.{b}.gain.twosite.over.tok', ep['tok+place_b6'] - ep['tok'], '.1f')
        put(f'ts.{b}.twosite.x.tok', (ep['tok+place_b6'] - ep['neo']) / (ep['tok'] - ep['neo']), '.1f')
        put(f'ts.{b}.gain.etab6', ep['eta+place_b6+neo'] - ep['eta+neo'], '.1f')
        put(f'ts.{b}.gain.etatok', ep['tok+eta+neo'] - ep['eta+neo'], '.1f')
        put(f'ts.{b}.gain.etatwosite', ep['tok+eta+place_b6+neo'] - ep['tok+eta+neo'], '.1f')
        put(f'ts.{b}.gain.etatwosite.over.etaneo', ep['tok+eta+place_b6+neo'] - ep['eta+neo'], '+.2f')
        put(f'ts.{b}.clean.twosite', cl['tok+place_b6'] - cl['neo'], '+.2f')
        put(f'ts.{b}.clean.b6', cl['place_b6'] - cl['neo'], '+.2f')
        pc = H['per_cell_episodic']; hc = [c for c in pc['neo'] if c != 'clean']
        put(f'ts.{b}.oracle2', float(np.mean([max(pc['tok'][c], pc['place_b6'][c]) for c in hc])))
        put(f'ts.{b}.twosite.over.oracle2', ep['tok+place_b6'] - float(np.mean([max(pc['tok'][c], pc['place_b6'][c]) for c in hc])), '+.2f')
    H = T['held3_vitb']; co = H['streams']
    for k, a in CO.items():
        put(f'ts.hb.co.{k}', co[a]['cont']); put(f'ts.hb.cr.{k}', co[a]['cleanret_clean'])
    put('ts.hb.co.gain.stack2', co['twosite_gated']['cont'] - co['neo']['cont'], '.1f')
    put('ts.hb.co.gain.stack', co['stack_gated']['cont'] - co['neo']['cont'], '.1f')
    put('ts.hb.co.gain.stack2.over.stack', co['twosite_gated']['cont'] - co['stack_gated']['cont'], '.1f')
    put('ts.hb.co.gain.etatwosite', co['twosite+eta_gated+neo']['cont'] - co['tok+eta_gated+neo']['cont'], '.1f')
    put('ts.hb.co.gain.etatok', co['tok+eta_gated+neo']['cont'] - co['eta+neo']['cont'], '.1f')
    put('ts.hb.co.stack2.vs.etaneo', co['twosite_gated']['cont'] - co['eta+neo']['cont'], '+.1f')
    put('ts.hb.cr.stack2.vs.neo', co['twosite_gated']['cleanret_clean'] - co['neo']['cleanret_clean'], '+.2f')
    gate = H['gate_cleanret']['twosite_gated']
    put('ts.hb.gate.clean.batches', round(max(g for k, g in gate.items() if k.startswith('clean@')) * 32), 'd')
    put('ts.hb.gate.corr.min', min(g for k, g in gate.items() if not k.startswith('clean@')), '.2f')
    seg = H['cont5_seg']
    put('ts.hb.c5.stack2.wins', sum(seg['twosite_gated'][k] > seg['stack_gated'][k] for k in seg['neo']), 'd')
    put('ts.hb.c5.etatwosite.wins', sum(seg['twosite+eta_gated+neo'][k] > seg['tok+eta_gated+neo'][k] for k in seg['neo']), 'd')
    # held-out against design (the frozen arms)
    put('ts.held.vs.design.max', max(abs(H['episodic'][a] - d['episodic'][a]) for a in DA.values()), '.1f')
    # ---- the same arms on the two other held-out slices: per-slice values and the mean and range over the three slices
    SL = {'h1': T['slices_vitb']['heldout'], 'h2': T['slices_vitb']['heldout2']}
    for sl, Hs in SL.items():
        for k, a in HA.items():
            put(f'ts.sl.{sl}.ep.{k}', Hs['episodic'][a]); put(f'ts.sl.{sl}.cl.{k}', Hs['clean'][a])
    three = [SL['h1'], SL['h2'], T['held3_vitb'], T['held4_vitb']]                       # all four held-out sets (the stability check of E.4)
    GAINS = {'twosite': ('tok+place_b6', 'neo'), 'tok': ('tok', 'neo'), 'b6': ('place_b6', 'neo'), 'stack2': ('tok+place_b6+headcov', 'neo'),
             'stack2.over.stack': ('tok+place_b6+headcov', 'tok+headcov'), 'twosite.over.tok': ('tok+place_b6', 'tok'),
             'etatwosite': ('tok+eta+place_b6+neo', 'tok+eta+neo'), 'etatok': ('tok+eta+neo', 'eta+neo'), 'etab6': ('eta+place_b6+neo', 'eta+neo'),
             'etatwosite.over.etaneo': ('tok+eta+place_b6+neo', 'eta+neo')}
    for g, (a, b) in GAINS.items():
        if not all(a in Hs['episodic'] and b in Hs['episodic'] for Hs in three):
            continue
        vals = [Hs['episodic'][a] - Hs['episodic'][b] for Hs in three]
        put(f'ts.sl.gain.{g}.mean', np.mean(vals), '+.2f'); put(f'ts.sl.gain.{g}.lo', min(vals), '+.2f'); put(f'ts.sl.gain.{g}.hi', max(vals), '+.2f')
        put(f'ts.sl.gain.{g}.min', min(vals), '.1f')
    for k, a in (('twosite', 'tok+place_b6'), ('etatwosite', 'tok+eta+place_b6+neo')):
        base = 'eta+neo' if k.startswith('eta') else 'neo'
        vals = [Hs['clean'][a] - Hs['clean'][base] for Hs in three]
        put(f'ts.sl.clean.{k}.lo', min(vals), '+.2f'); put(f'ts.sl.clean.{k}.hi', max(vals), '+.2f')
    put('ts.sl.n', len(three), 'd')
    put('ts.sl.ep.twosite.lo', min(Hs['episodic']['tok+place_b6'] for Hs in three)); put('ts.sl.ep.twosite.hi', max(Hs['episodic']['tok+place_b6'] for Hs in three))
    # ---- per corruption on the primary test images (ViT-B/16, mean of severities 3 and 5)
    H = T['held4_vitb']
    FC = {'neo': ('per_cell_episodic', 'neo'), 'tok': ('per_cell_episodic', 'tok'), 'b6': ('per_cell_episodic', 'place_b6'),
          'twosite': ('per_cell_episodic', 'tok+place_b6'), 'etaneo': ('per_cell_eta', 'eta+neo'), 'etaneotwosite': ('per_cell_eta', 'tok+eta+place_b6+neo')}
    f3 = lambda blk, a, co: np.mean([H[blk][a][f'{co}-{s}'] for s in (3, 5)])
    for c in CORR:
        for k, (blk, a) in FC.items():
            put(f'ts.fam.{c}.{k}', f3(blk, a, c), '.1f')
    for k, (blk, a) in FC.items():
        put(f'ts.fam.mean.{k}', H['episodic'][a])
    gains = {k: {c: f3('per_cell_episodic', HA[k], c) - f3('per_cell_episodic', 'neo', c) for c in CORR} for k in ('tok', 'b6', 'twosite')}
    for k in gains:
        for c in CORR:
            put(f'ts.gainfam.{c}.{k}', gains[k][c], '+.1f')
    for grp, cos in GROUPS.items():
        for k in gains:
            put(f'ts.grp.{grp}.{k}', np.mean([gains[k][c] for c in cos]), '+.1f')
    put('ts.fam.twosite.wins', sum(gains['twosite'][c] >= max(gains['tok'][c], gains['b6'][c]) for c in CORR), 'd')
    hb6neg = [c for c in CORR if gains['b6'][c] < 0]
    put('ts.fam.b6neg.n', len(hb6neg), 'd'); put('ts.fam.b6neg.names', join_names(hb6neg) if hb6neg else 'none', 's')
    htokneg = [c for c in CORR if gains['tok'][c] < 0]
    put('ts.fam.tokneg.n', len(htokneg), 'd'); put('ts.fam.tokneg.names', join_names(htokneg) if htokneg else 'none', 's')
    best_h = max(CORR, key=lambda c: gains['twosite'][c]); worst_h = min(CORR, key=lambda c: gains['twosite'][c])
    put('ts.fam.twosite.best.name', NAMES[best_h], 's'); put('ts.fam.twosite.best', gains['twosite'][best_h], '+.1f')
    put('ts.fam.twosite.worst.name', NAMES[worst_h], 's'); put('ts.fam.twosite.worst', gains['twosite'][worst_h], '+.1f')


def hier():
    """What to align at a site: the two-level map and its one-part variants on the design cells, against the pooled arms of
    the main-path dev run, and the decomposition of the token statistics at the pixels and at block 6."""
    H, T = v('hier'), v('two_site')
    ep, cl, pc = H['design_vitb']['episodic'], H['design_vitb']['clean'], H['design_vitb']['per_cell']
    pep, pcl, ppc = T['design_vitb']['episodic'], T['design_vitb']['clean'], T['design_vitb']['per_cell']
    HA = {'hierb6': 'hier_b6', 'withinb6': 'within_b6', 'betweenb6': 'between_b6', 'hierpx': 'hier_px', 'hierpair': 'hier_px+hier_b6',
          'tokhierb6': 'tok+hier_b6', 'n0x4': 'hier_b6_n0x4', 'n0d4': 'hier_b6_n0d4'}
    PA = {'neo': 'neo', 'tok': 'tok', 'b6': 'place_b6', 'twosite': 'tok+place_b6'}
    cell = {**{k: pc[a] for k, a in HA.items()}, **{k: ppc[a] for k, a in PA.items()}}
    mean = {**{k: ep[a] for k, a in HA.items()}, **{k: pep[a] for k, a in PA.items()}}
    clean = {**{k: cl[a] for k, a in HA.items()}, **{k: pcl[a] for k, a in PA.items()}}
    for k in HA:
        put(f'hi.d.{k}', mean[k]); put(f'hi.d.gain.{k}', mean[k] - mean['neo'], '+.2f'); put(f'hi.d.clean.{k}', clean[k] - clean['neo'], '+.2f')
    for k, base in (('hierb6', 'b6'), ('withinb6', 'b6'), ('betweenb6', 'b6'), ('hierpx', 'tok'), ('hierpair', 'twosite'), ('tokhierb6', 'twosite'),
                    ('n0x4', 'hierb6'), ('n0d4', 'hierb6'), ('hierb6', 'withinb6')):
        put(f'hi.d.{k}.vs.{base}', mean[k] - mean[base], '+.2f')
    put('hi.d.hierb6.vs.b6.abs', abs(mean['hierb6'] - mean['b6']), '.2f')                      # the size of the gap, unsigned
    # per corruption (mean of severities 3 and 5) and per family: gains over NEO, and the two-level arm against its pooled arm
    g = lambda k, co: np.mean([cell[k][f'{co}-{s}'] - cell['neo'][f'{co}-{s}'] for s in (3, 5)])
    for k in ('hierb6', 'withinb6', 'betweenb6', 'hierpx', 'hierpair', 'b6', 'tok', 'twosite'):
        for grp, cos in GROUPS.items():
            put(f'hi.grp.{grp}.{k}', np.mean([g(k, co) for co in cos]), '+.1f')
    for k, base in (('hierb6', 'b6'), ('hierpx', 'tok'), ('hierpair', 'twosite')):
        d = {co: g(k, co) - g(base, co) for co in CORR}
        for co in CORR:
            put(f'hi.corr.{co}.{k}', d[co], '+.1f')
        best, worst = max(CORR, key=d.get), min(CORR, key=d.get)
        put(f'hi.corr.{k}.best.name', NAMES[best], 's'); put(f'hi.corr.{k}.best', d[best], '+.1f')
        put(f'hi.corr.{k}.worst.name', NAMES[worst], 's'); put(f'hi.corr.{k}.worst', d[worst], '+.1f')
        put(f'hi.corr.{k}.wins', sum(x > 0 for x in d.values()), 'd')
    # the decomposition: log ratio of the within-image and between-image trace to the source, mean of severities 3 and 5
    M = H['decomp_vitb']['mean']
    lr = lambda site, part, co: np.mean([M[f'{co}-{s}'][site][f'{part}_logtrace'] for s in (3, 5)])
    for site, tag in (('pixel', 'px'), ('b6', 'b6')):
        for part in ('within', 'between'):
            vals = {co: lr(site, part, co) for co in CORR}
            for co in CORR:
                put(f'hi.dec.{tag}.{part}.{co}', vals[co], '+.2f')
            for grp, cos in GROUPS.items():
                put(f'hi.dec.{tag}.{part}.{grp}', np.mean([vals[co] for co in cos]), '+.2f')
            put(f'hi.dec.{tag}.{part}.min', min(vals.values()), '+.2f'); put(f'hi.dec.{tag}.{part}.max', max(vals.values()), '+.2f')
            put(f'hi.dec.{tag}.{part}.shrink.lo', 100 * (1 - np.exp(max(vals.values()))), '.0f')     # per cent of the source trace lost
            put(f'hi.dec.{tag}.{part}.shrink.hi', 100 * (1 - np.exp(min(vals.values()))), '.0f')
            put(f'hi.dec.{tag}.{part}.neg.n', sum(x < 0 for x in vals.values()), 'd')
        sh = {co: np.mean([M[f'{co}-{s}'][site]['shift'] for s in (3, 5)]) for co in CORR}
        for co in CORR:
            put(f'hi.dec.{tag}.shift.{co}', sh[co], '.2f')
    put('hi.dec.px.within.noise.x', np.exp(lr('pixel', 'within', 'gaussian_noise')), '.2f')
    put('hi.dec.px.within.contrast.x', 1 / np.exp(np.mean([lr('pixel', 'within', co) for co in ('contrast',)])), '.0f')
    moved = [co for co in CORR if np.mean([M[f'{co}-{s}']['pixel']['shift'] for s in (3, 5)]) > 0.5]
    put('hi.dec.px.shift.names', join_names(moved) if moved else 'none', 's'); put('hi.dec.px.shift.n', len(moved), 'd')


def robust():
    """Is the pair tuned to the corruptions it was chosen on, and would one gate per site help: leave-one-family-out and
    leave-one-corruption-out choice of the block site from the design sweep, the per-cell oracles of a gate per site, and a
    label-free rule that switches block 6 off when the pixel within-image part inflates (all design cells, ViT-B/16 with NEO)."""
    T, H = v('two_site'), v('hier')
    sw, pc, dec = T['sweep_vitb'], T['design_vitb']['per_cell'], H['decomp_vitb']['mean']
    cells = [c for c in pc['neo'] if c != 'clean']
    blocks = [s for s in SITES if s != 'pixel']
    gain = lambda s, cs: np.mean([sw['frozen_per_cell'][s][c] - sw['neo_per_cell'][c] for c in cs])
    of = lambda cos: [c for c in cells if c.rsplit('-', 1)[0] in cos]
    # ---- leave one family out: choose the block on the other three families, then look at the family left out
    chosen = {}
    for grp, cos in GROUPS.items():
        train, test = [c for c in cells if c not in of(cos)], of(cos)
        chosen[grp] = max(blocks, key=lambda s: gain(s, train))
        best = max(blocks, key=lambda s: gain(s, test))
        put(f'rb.loo.{grp}.site', site_name(chosen[grp]), 's'); put(f'rb.loo.{grp}.b6', gain('b6', test), '+.1f')
        put(f'rb.loo.{grp}.best.site', site_name(best), 's'); put(f'rb.loo.{grp}.best', gain(best, test), '+.1f')
        put(f'rb.loo.{grp}.best.vs.b6', gain(best, test) - gain('b6', test), '.1f')
    put('rb.loo.fam.b6.n', sum(s == 'b6' for s in chosen.values()), 'd'); put('rb.loo.fam.n', len(GROUPS), 'd')
    # ---- leave one corruption out
    loo = {co: max(blocks, key=lambda s: gain(s, [c for c in cells if c.rsplit('-', 1)[0] != co])) for co in CORR}
    put('rb.loo.corr.b6.n', sum(s == 'b6' for s in loo.values()), 'd'); put('rb.loo.corr.n', len(CORR), 'd')
    # ---- a gate per site: per-cell oracles against the fixed pair, and the cells where block 6 hurts with the pixel map in front
    pair = np.mean([pc['tok+place_b6'][c] for c in cells])
    orc = lambda arms: np.mean([max(pc[a][c] for a in arms) for c in cells]) - pair
    put('rb.gate.oracle.b6', orc(('tok', 'tok+place_b6')), '+.2f'); put('rb.gate.oracle.px', orc(('place_b6', 'tok+place_b6')), '+.2f')
    put('rb.gate.oracle.both', orc(('neo', 'tok', 'place_b6', 'tok+place_b6')), '+.2f')
    hurt = sorted((c for c in cells if pc['tok+place_b6'][c] < pc['tok'][c]), key=lambda c: pc['tok+place_b6'][c] - pc['tok'][c])
    cell_name = lambda c: f"{NAMES[c.rsplit('-', 1)[0]]} {c.rsplit('-', 1)[1]}"
    put('rb.gate.b6hurts.n', len(hurt), 'd'); put('rb.gate.b6hurts.names', join_names([cell_name(c) for c in hurt]), 's')
    put('rb.gate.b6hurts.worst', pc['tok+place_b6'][hurt[0]] - pc['tok'][hurt[0]], '+.2f'); put('rb.gate.b6hurts.worst.name', cell_name(hurt[0]), 's')
    # ---- a label-free rule: block 6 off when the pixel within-image part is inflated (noise), threshold chosen on the design cells
    within = lambda c: dec[c]['pixel']['within_logtrace']
    rule = lambda t: np.mean([pc['tok'][c] if within(c) > t else pc['tok+place_b6'][c] for c in cells]) - pair
    thr = max((0.0, 0.03, 0.05, 0.08, 0.10, 0.15), key=rule)
    put('rb.gate.rule.thr', thr, '.2f'); put('rb.gate.rule.gain', rule(thr), '+.2f')
    put('rb.gate.rule.off.n', sum(within(c) > thr for c in cells), 'd')


def extra():
    """The main path with the head map inside SAR."""
    # the two sites inside SAR (design cells, then the fourth held-out set): without and with NEO at the head, as the SAR rows of the host table
    H = v('extra/sar_held4')
    for d, pc, pre in ((v('design_vitb'), v('extra/sar_design/per_cell'), 'sar.ts.'), (H, H['per_cell'], 'sar.ts.h.')):
        for k, suf in ((pre, ''), (pre + 'neo.', '+neo')):
            al, px, b6, two = f'sar{suf}', f'tok+sar{suf}', f'sar+place_b6{suf}', f'tok+sar+place_b6{suf}'
            for n, a in (('alone', al), ('px', px), ('b6', b6), ('twosite', two)):
                put(k + n, d['episodic'][a]); put(k + 'clean.' + n, d['clean'][a] - d['clean'][al], '+.2f')
            put(k + 'gain.px', d['episodic'][two] - d['episodic'][px], '+.2f'); put(k + 'gain.alone', d['episodic'][two] - d['episodic'][al], '+.2f')
            put(k + 'gain.b6', d['episodic'][b6] - d['episodic'][al], '+.2f'); put(k + 'gain.tok', d['episodic'][px] - d['episodic'][al], '+.2f')
            for grp, cos in GROUPS.items():
                put(k + f'fam.{grp}', np.mean([pc[two][f'{co}-{s}'] - pc[px][f'{co}-{s}'] for co in cos for s in (3, 5)]), '+.1f')

    assert float(N['sar.ts.h.neo.gain.alone']) > 0, 'the main text says the main path also helps SAR'
    # ImageNet-C-bar (ten corruptions never seen when the sites were chosen): design and heldout3, four forward-only arms
    CB = v('extra/cbar')
    corrs = sorted({c.rsplit('-', 1)[0] for c in CB['design']['cells'] if c != 'clean'}, key=CBAR_NAMES.__getitem__)
    put('cb.n.corr', len(corrs), 'd'); put('cb.n.cells', CB['design']['n_cells'], 'd')
    A = {'neo': 'neo', 'tok': 'tok', 'b6': 'place_b6', 'twosite': 'tok+place_b6'}
    for s, S in (('d', 'design'), ('h', 'held3')):
        ep, cl, pc = CB[S]['episodic'], CB[S]['clean'], CB[S]['per_cell']
        for k, a in A.items():
            put(f'cb.{s}.{k}', ep[a]); put(f'cb.{s}.clean.{k}', cl[a] - cl['neo'], '+.2f')
            if k != 'neo':
                put(f'cb.{s}.gain.{k}', ep[a] - ep['neo'], '+.2f')
        put(f'cb.{s}.twosite.over.best', ep['tok+place_b6'] - max(ep['tok'], ep['place_b6']), '+.2f')
        m = {co: {k: np.mean([pc[a][f'{co}-{sev}'] for sev in (3, 5)]) for k, a in A.items()} for co in corrs}
        for co in corrs:
            for k in A:
                put(f'cb.{s}.{co}.{k}', m[co][k])
        names = lambda cos: join_names([CBAR_NAMES[c] for c in cos]) if cos else 'none'
        loses = [co for co in corrs if m[co]['twosite'] < max(m[co]['tok'], m[co]['b6'])]
        neg = [co for co in corrs if m[co]['twosite'] < m[co]['neo']]
        best = lambda co: max(('tok', 'b6', 'twosite'), key=lambda k: m[co][k])
        put(f'cb.{s}.loses.n', len(loses), 'd'); put(f'cb.{s}.neg.n', len(neg), 'd'); put(f'cb.{s}.neg.names', names(neg), 's')
        put(f'cb.{s}.pxonly.names', names([co for co in corrs if best(co) == 'tok']), 's')
        put(f'cb.{s}.b6only.names', names([co for co in corrs if best(co) == 'b6']), 's')
        put(f'cb.{s}.pairbest.n', sum(best(co) == 'twosite' for co in corrs), 'd')


def early_exit():
    """Adaptive site choice per image: the early-exit arms on the design split and on heldout4 (both benchmarks), the pixel-plus-
    one-block design arms, and the timing run. Prefix ex."""
    E = v('exit'); TS = v('two_site'); CB = v('extra/cbar')
    A = {'neo': 'neo', 'tok': 'tok', 'b6': 'place_b6', 'pair': 'tok+place_b6', 'stack2': 'tok+place_b6+headcov', 'pairg': 'pair_gated',
         'b9': 'exit_b9', 'b5b9': 'exit_b5b9', 'b9g': 'exit_b9_gated', 'b5b9g': 'exit_b5b9_gated'}
    # design: the early-exit arms against the pair and NEO of the design runs of the same benchmark
    for bench, ref in (('inc', TS['design_vitb']), ('cb', CB['design'])):
        d = E['design']['inc' if bench == 'inc' else 'cbar']; pair, neo = ref['episodic']['tok+place_b6'], ref['episodic']['neo']
        put(f'ex.d.{bench}.pair', pair); put(f'ex.d.{bench}.neo', neo)
        for k in ('b9', 'b5b9', 'b5b9g', 'pairg'):
            a = A[k]; put(f'ex.d.{bench}.{k}', d['episodic'][a]); put(f'ex.d.{bench}.gain.{k}', d['episodic'][a] - pair, '+.2f')
            put(f'ex.d.{bench}.clean.{k}', d['clean'][a] - ref['clean']['neo'], '+.2f')
            if a in d.get('routed_mean', {}):
                put(f'ex.d.{bench}.routed.{k}', 100 * d['routed_mean'][a], '.0f')
        # the pixel site plus one block, every block (design): the best block and its mean, the per-cell oracle over the 13 arms
        blk = E['blocks']['inc' if bench == 'inc' else 'cbar']; cells = blk['cells']
        arms = {('px' if kk == 0 else f'b{kk}'): (ref['per_cell']['tok'] if kk == 0 else (ref['per_cell']['tok+place_b6'] if kk == 6 else blk['per_cell'][f'tok+place_b{kk}'])) for kk in range(13)}
        means = {n: float(np.mean([pc[c] for c in cells])) for n, pc in arms.items()}
        best = max(means, key=means.get); put(f'ex.d.{bench}.blocks.best', best.replace('b', 'block ').replace('px', 'the pixels alone'), 's'); put(f'ex.d.{bench}.blocks.best.mean', means[best])
        put(f'ex.d.{bench}.blocks.oracle', float(np.mean([max(pc[c] for pc in arms.values()) for c in cells])))
        put(f'ex.d.{bench}.blocks.oracle.gain', float(np.mean([max(pc[c] for pc in arms.values()) for c in cells])) - pair, '+.2f')
        for n, mval in means.items():
            put(f'ex.d.{bench}.blocks.{n}', mval)
    # heldout4, scored once: every arm, gains against the pair and NEO, one clean cell
    for bench in ('inc', 'cb'):
        h = E['held4']['inc' if bench == 'inc' else 'cbar']; ep, cl = h['episodic'], h['clean']
        for k, a in A.items():
            if a not in ep:
                continue
            put(f'ex.h.{bench}.{k}', ep[a]); put(f'ex.h.{bench}.gain.{k}', ep[a] - ep['tok+place_b6'], '+.2f'); put(f'ex.h.{bench}.gainneo.{k}', ep[a] - ep['neo'], '+.2f')
            put(f'ex.h.{bench}.gaing.{k}', ep[a] - ep['pair_gated'], '+.2f')                       # against the gated main path, the reference of the calibrated cascade's table
            if a in h.get('routed_mean', {}):
                put(f'ex.h.{bench}.routed.{k}', 100 * h['routed_mean'][a], '.0f')
        put(f'ex.h.{bench}.n', h['n_cells'], 'd')
    h = E['held4']['inc']
    for k, a in A.items():
        if a in h['clean']:
            put(f'ex.h.clean.{k}', h['clean'][a]); put(f'ex.h.clean.vsneo.{k}', h['clean'][a] - h['clean']['neo'], '+.2f')
    # per corruption on heldout4 (ImageNet-C, mean of severities 3 and 5): the method against the pair, and the routed fraction
    pc = h['per_cell']
    f3 = lambda a, co: np.mean([pc[a][f'{co}-{s}'] for s in (3, 5)])
    wins = 0
    for co in CORR:
        for k in ('neo', 'pair', 'b9g', 'b5b9g'):
            put(f'ex.h.fam.{co}.{k}', f3(A[k], co), '.1f')
        put(f'ex.h.fam.{co}.gain', f3(A['b5b9g'], co) - f3(A['pair'], co), '+.1f')
        put(f'ex.h.fam.{co}.routed', 100 * np.mean([h['routed'][A['b5b9g']][f'{co}-{s}'] for s in (3, 5)]), '.0f')
        wins += f3(A['b5b9g'], co) >= f3(A['pair'], co)
    put('ex.h.fam.wins', wins, 'd')
    neg = [co for co in CORR if f3(A['b5b9g'], co) < f3(A['pair'], co)]
    put('ex.h.fam.neg.n', len(neg), 'd'); put('ex.h.fam.neg.names', join_names(neg) if neg else 'none', 's')
    hc = E['held4']['cbar']['per_cell']; cb_cells = E['held4']['cbar']['cells']
    put('ex.h.cb.loses.n', sum(hc[A['b5b9g']][c] < hc[A['pair']][c] for c in cb_cells), 'd')
    cbc = sorted({c.rsplit('-', 1)[0] for c in cb_cells})
    f3c = lambda a, co: np.mean([hc[a][f'{co}-{sv}'] for sv in (3, 5)])
    lose = [co for co in cbc if f3c(A['b5b9g'], co) < f3c(A['pair'], co)]
    put('ex.h.cb.loses.corr.n', len(lose), 'd'); put('ex.h.cb.corr.n', len(cbc), 'd')
    put('ex.theta', 1.5, '.1f')
    # the cost of a set of extra branches in forward passes of the pair, from the blocks each branch runs at the routed share of
    # ImageNet-C (a branch at block k<6 runs blocks k+1..12, a branch at k>6 blocks 7..12, the pixel-only branch blocks 7..12)
    SCi, SCb = E['site_choice']['inc'], E['site_choice']['cbar']; f_r = SCi['controls']['routed_fraction']
    nblk = lambda a: 6 if a == 'px' else (12 - int(a[4:]) if int(a[4:]) < 6 else 6)
    pcost = lambda k: 1 + f_r * sum(nblk(a) for a in k.split('|')) / 12
    meang = {k: (SCi['second_opinions']['pairs'][k] + SCb['second_opinions']['pairs'][k]) / 2 for k in SCi['second_opinions']['pairs']}
    for lim, tag in ((1.40, 'lim'), (9.0, 'all')):
        best = max((k for k in meang if pcost(k) <= lim), key=meang.get)
        put(f'sc.so.best.{tag}', ' and '.join(x.replace('px+b', 'blocks ' if False else 'block ') for x in best.split('|')), 's')
        put(f'sc.so.best.{tag}.mean', meang[best], '+.2f'); put(f'sc.so.best.{tag}.cost', pcost(best), '.2f')
    put('sc.so.b5b9.mean', meang['px+b5|px+b9'], '+.2f'); put('sc.so.b5b9.cost', pcost('px+b5|px+b9'), '.2f'); put('sc.so.costlim', 1.40, '.1f')
    # the gated early-exit arms on the four ImageNet-C held-out slices (pair of each slice from its own run) and the two ImageNet-C-bar slices
    SLB = {'heldout': TS['slices_vitb']['heldout'], 'heldout2': TS['slices_vitb']['heldout2'], 'heldout3': TS['held3_vitb'], 'heldout4': E['held4']['inc']}
    SLE = {**E['slices'], 'heldout4': E['held4']['inc']}
    for k, a in (('b9g', 'exit_b9_gated'), ('b5b9g', 'exit_b5b9_gated'), ('pairg', 'pair_gated')):
        g = {sl: SLE[sl]['episodic'][a] - SLB[sl]['episodic']['tok+place_b6'] for sl in SLB}
        cl = {sl: SLE[sl]['clean'][a] - SLB[sl]['clean']['neo'] for sl in SLB}
        for sl in SLB:
            put(f'ex.sl.{sl}.{k}', SLE[sl]['episodic'][a]); put(f'ex.sl.{sl}.gain.{k}', g[sl], '+.2f'); put(f'ex.sl.{sl}.clean.{k}', cl[sl], '+.2f')
        put(f'ex.sl.gain.{k}.lo', min(g.values()), '+.2f'); put(f'ex.sl.gain.{k}.hi', max(g.values()), '+.2f'); put(f'ex.sl.gain.{k}.mean', np.mean(list(g.values())), '+.2f')
        put(f'ex.sl.clean.{k}.lo', min(cl.values()), '+.2f'); put(f'ex.sl.clean.{k}.hi', max(cl.values()), '+.2f')
        if a in E['slices']['heldout3'].get('routed_mean', {}):
            put(f'ex.sl.routed.{k}.lo', 100 * min(SLE[sl]['routed_mean'][a] for sl in SLB), '.0f'); put(f'ex.sl.routed.{k}.hi', 100 * max(SLE[sl]['routed_mean'][a] for sl in SLB), '.0f')
    for sl in SLB:
        put(f'ex.sl.{sl}.pair', SLB[sl]['episodic']['tok+place_b6']); put(f'ex.sl.{sl}.neo', SLB[sl]['episodic']['neo'])
    cb3 = E['slices']['cbar_heldout3']; cbp = CB['held3']['episodic']['tok+place_b6']
    for k, a in (('b9g', 'exit_b9_gated'), ('b5b9g', 'exit_b5b9_gated'), ('pairg', 'pair_gated')):
        put(f'ex.sl.cb3.{k}', cb3['episodic'][a]); put(f'ex.sl.cb3.gain.{k}', cb3['episodic'][a] - cbp, '+.2f')
    put('ex.sl.cb3.pair', cbp); put('ex.sl.n', len(SLB), 'd')
    # equal-compute controls on heldout4 (scored once), against the pair and the method of the heldout4 files
    for bench, key in (('inc', 'inc'), ('cb', 'cbar')):
        c, h = E['controls'][key], E['held4'][key]; pair, meth = h['episodic']['tok+place_b6'], h['episodic']['exit_b5b9_gated']
        for k, a in (('random', 'exit_b5b9_random_gated'), ('equal', 'exit_b5b9_equal_gated'), ('full', 'mix_b5b9_gated')):
            put(f'ex.ctl.{bench}.{k}', c['episodic'][a]); put(f'ex.ctl.{bench}.{k}.gain', c['episodic'][a] - pair, '+.2f')
            put(f'ex.ctl.{bench}.{k}.gaing', c['episodic'][a] - h['episodic']['pair_gated'], '+.2f')   # against the gated main path
            put(f'ex.ctl.{bench}.{k}.vsmethod', c['episodic'][a] - meth, '+.2f'); put(f'ex.ctl.{bench}.{k}.clean', c['clean'][a] - h['clean']['neo'], '+.2f')
            put(f'ex.ctl.{bench}.{k}.routed', 100 * c['routed_mean'][a], '.0f')
            put(f'ex.ctl.{bench}.{k}.cleanabs', c['clean'][a])
    # ViT-S/16 with the ViT-B/16 sites and threshold: design and heldout3 (scored once; NEO and the pair of heldout3 from Table 2's run)
    V, VS3 = E['vits'], TS['held3_vits']
    for k, a in (('pair', 'tok+place_b6'), ('neo', 'neo'), ('pairg', 'pair_gated'), ('b9g', 'exit_b9_gated'), ('b5b9g', 'exit_b5b9_gated')):
        put(f'ex.vs.d.{k}', V['design']['episodic'][a])
    for k, a in (('pairg', 'pair_gated'), ('b9g', 'exit_b9_gated'), ('b5b9g', 'exit_b5b9_gated')):
        put(f'ex.vs.d.gain.{k}', V['design']['episodic'][a] - V['design']['episodic']['tok+place_b6'], '+.2f')
        put(f'ex.vs.h.{k}', V['held3']['episodic'][a]); put(f'ex.vs.h.gain.{k}', V['held3']['episodic'][a] - VS3['episodic']['tok+place_b6'], '+.2f')
        put(f'ex.vs.h.clean.{k}', V['held3']['clean'][a] - VS3['clean']['neo'], '+.2f')
    put('ex.vs.h.pair', VS3['episodic']['tok+place_b6']); put('ex.vs.h.neo', VS3['episodic']['neo'])
    put('ex.vs.h.routed.b5b9g', 100 * V['held3']['routed_mean']['exit_b5b9_gated'], '.0f'); put('ex.vs.d.routed.b5b9g', 100 * V['design']['routed_mean']['exit_b5b9_gated'], '.0f')
    # the cascade on streams (heldout4, scored once): continual cont5 and the clean segments of cleanret
    ST = E['streams']['table']
    for k, a in (('neo', 'neo'), ('pairg', 'pair_gated'), ('b5b9g', 'exit_b5b9_gated')):
        put(f'ex.st.cont.{k}', ST[a]['cont']); put(f'ex.st.cr.{k}', ST[a]['cleanret_clean'])
    put('ex.st.cont.gain', ST['exit_b5b9_gated']['cont'] - ST['pair_gated']['cont'], '+.2f')
    put('ex.st.cont.gainneo', ST['exit_b5b9_gated']['cont'] - ST['neo']['cont'], '+.2f')
    put('ex.st.cr.vsneo', ST['exit_b5b9_gated']['cleanret_clean'] - ST['neo']['cleanret_clean'], '+.2f')
    # which block per cell or per image, from the saved design logits (site_choice.py)
    for bench, key in (('inc', 'inc'), ('cb', 'cbar')):
        sc = E['site_choice'][key]
        put(f'sc.{bench}.oracle.gain', sc['oracle_gain'], '+.2f'); put(f'sc.{bench}.choice.gain', sc['per_cell_entropy_choice_gain'], '+.2f')
        put(f'sc.{bench}.choice.gainneo', sc['per_cell_entropy_choice'] - sc['fixed_mean']['neo'], '+.2f'); put(f'sc.{bench}.kwarmup', sc['k_warmup'], 'd')   # batches the per-cell choice reads
        put(f'sc.{bench}.choice', sc['per_cell_entropy_choice']); put(f'sc.{bench}.oracle', sc['oracle_per_cell'])
        for name, m in sc['per_image_mixtures'].items():
            put(f'sc.{bench}.mix.{name}.full', m['full'] - sc['pair'], '+.2f'); put(f'sc.{bench}.mix.{name}.exit', m['early_exit'] - sc['pair'], '+.2f')
            put(f'sc.{bench}.mix.{name}.routed', 100 * m['routed_fraction'], '.0f')
        so = sc['second_opinions']; ps = so['per_site']
        for a, st in ps.items():
            k = a.replace('px+', '')
            put(f'sc.{bench}.so.{k}.agree', st['agree_routed'], '.0f'); put(f'sc.{bench}.so.{k}.rescue', st['rescue_routed'], '.1f')
            put(f'sc.{bench}.so.{k}.harm', st['harm_routed'], '.1f'); put(f'sc.{bench}.so.{k}.gain', st['gain_routed_mixture'], '+.2f')
        put(f'sc.{bench}.so.trunk.routed', so['trunk_acc_routed'], '.0f'); put(f'sc.{bench}.so.trunk.kept', so['trunk_acc_kept'], '.0f')
        pr = so['pairs']
        for a, b in (('px+b5', 'px+b9'), ('px+b3', 'px+b9'), ('px+b4', 'px+b9'), ('px+b5', 'px+b7'), ('px+b8', 'px+b9')):
            put(f"sc.{bench}.so.pair.{a.replace('px+', '')}{b.replace('px+', '')}", pr[f'{a}|{b}'], '+.2f')
        best = max(pr, key=pr.get); put(f'sc.{bench}.so.pair.best', ' and '.join(x.replace('px+b', 'block ').replace('px', 'the pixels alone') for x in best.split('|')), 's')
        put(f'sc.{bench}.so.pair.best.gain', pr[best], '+.2f')
        shallow, deep = ('px', 'px+b1', 'px+b2', 'px+b3', 'px+b4', 'px+b5'), ('px+b7', 'px+b8', 'px+b9', 'px+b10', 'px+b11', 'px+b12')
        top10 = sorted(pr, key=pr.get, reverse=True)[:10]
        put(f'sc.{bench}.so.pair.top10.opposite', sum((a in shallow) != (b in shallow) and (a in deep or b in deep) for a, b in (x.split('|') for x in top10)), 'd')
        for k2, ov in so['rescue_overlap_on_trunk_errors'].items():
            a, b = k2.split('|'); kk = f"{a.replace('px+', '')}{b.replace('px+', '')}"
            put(f'sc.{bench}.so.ov.{kk}.either', ov['either'], '.0f'); put(f'sc.{bench}.so.ov.{kk}.both', ov['both'], '.1f')
        lf = sc['label_free']; nm = lambda k: ' and '.join(x.replace('px+b', 'block ') for x in k.split('|'))
        put(f'sc.{bench}.lf.trunk.pick', nm(lf['trunk_pick_by_entropy']), 's'); put(f'sc.{bench}.lf.trunk.best', nm(lf['trunk_best_by_accuracy']), 's')
        put(f'sc.{bench}.lf.trunk.rho', lf['trunk_spearman_confidence_accuracy'], '+.2f')
        put(f'sc.{bench}.lf.so.pick', nm(lf['second_opinion_pick_by_entropy']), 's'); put(f'sc.{bench}.lf.so.pick.gain', lf['second_opinion_pick_gain'], '+.2f')
        put(f'sc.{bench}.lf.so.best', nm(lf['second_opinion_best']), 's'); put(f'sc.{bench}.lf.so.best.gain', lf['second_opinion_best_gain'], '+.2f')
        put(f'sc.{bench}.lf.so.share', 100 * lf['second_opinion_pick_gain'] / lf['second_opinion_best_gain'], '.0f')
        put(f'sc.{bench}.lf.so.rho', lf['second_opinion_spearman_confidence_gain'], '+.2f'); put(f'sc.{bench}.lf.so.rho.disagree', lf['second_opinion_spearman_disagreement_gain'], '+.2f')
        ctl = sc['controls']
        for k in ('entropy_routing', 'entropy_routing_equal_weights', 'random_routing_same_fraction', 'most_confident_routed_same_fraction',
                  'full_mixture_every_image', 'entropy_routing_b9_only', 'entropy_routing_b5_only', 'oracle_routing_trunk_errors'):
            put(f'sc.{bench}.ctl.{k}', ctl[k] - sc['pair'], '+.2f')


def rule():
    """The rule-chosen cascade: held-out results that exist (gains against the pair, NEO and the labeled 5+9 stack of
    the same slice), the rule's picks and the sample-size analysis. Prefix rl."""
    R = v('rule'); E = v('exit')
    base = {'inc': E['held4']['inc'], 'cbar': E['held4']['cbar']}
    names = {'rule_t6_b4b11_gated': 'b4b11', 'rule_t6_b4_gated': 'b4', 'rule_t6_b11_gated': 'b11', 'rule_t7_b5b11_gated': 'own', 'tok+place_b7': 'pair7',
             'rule_t5_b3b7_gated': 'small', 'rule_t7_b5b9_gated': 'small', 'tok+place_b5': 'pair5',
             'rule_t6_b3b9_gated': 'b3b9', 'rule_t6_b1b12_gated': 'b1b12', 'rule_t6_b5b7_gated': 'b5b7'}   # the pairs run as controls after the review
    for key, f in R['held4'].items():
        if f is None:
            continue
        bench = key.split('_')[0]; b = base[bench]
        pair, neo, meth = b['episodic']['pair_gated'], b['episodic']['neo'], b['episodic']['exit_b5b9_gated']   # the gated main path, as the cascade is gated
        # the full-sample main path of the benchmark: block 6 on ImageNet-C, block 7 on ImageNet-C-bar (its own calibration), the one
        # reference of every row of the calibration-size table
        fullmain = {'inc': pair, 'cbar': R['held4']['cbar']['episodic']['tok+place_b7']}
        for arm, acc in f['episodic'].items():
            k = f'rl.h.{bench}.{names[arm]}'
            put(k, acc); put(k + '.gain', acc - pair, '+.2f'); put(k + '.gainneo', acc - neo, '+.2f'); put(k + '.vs59', acc - meth, '+.2f')
            put(k + '.gainfull', acc - fullmain[bench], '+.2f')
            put(k + '.clean', f['clean'][arm]); put(k + '.cleand', f['clean'][arm] - b['clean']['neo'], '+.2f')
            if arm in f['routed']:
                put(k + '.routed', 100 * f['routed'][arm], '.0f')
    # D.2: on the test images the calibrated pair gains as much as the labeled best pair 3, 9 on ImageNet-C and more on ImageNet-C-bar,
    # and more than the two ends, the neighbors and the labeled search's 5, 9 (gains over the gated main path, as printed)
    g = lambda b, k: float(N[f'rl.h.{b}.{k}.gain'])
    assert g('inc', 'b4b11') >= g('inc', 'b3b9') and g('cbar', 'b4b11') > g('cbar', 'b3b9'), 'D.2: blocks 4, 11 against 3, 9'
    for b, cb in (('inc', 'inc'), ('cbar', 'cb')):
        assert g(b, 'b4b11') > max(g(b, 'b1b12'), g(b, 'b5b7'), float(N[f'ex.h.{cb}.gaing.b5b9g'])), ('D.2: blocks 4, 11 against 1, 12, 5, 7 and 5, 9', b)
    # ViT-S/16: the rule's own sweep, picks and run on the primary test images (heldout4)
    if R['vits']['held4'] is not None:
        b = v('two_site')['held4_vits']                                 # NEO and the main path of ViT-S/16 on heldout4
        pair, neo = b['episodic']['tok+place_b6'], b['episodic']['neo']
        put('rl.vs.pair', pair); put('rl.vs.neo', neo)
        H4 = R['vits']['held4']
        for arm, tag in (('rule_t6_b4b11_gated', 'both'), ('rule_t6_b4_gated', 'lo'), ('rule_t6_b11_gated', 'hi')):
            acc = H4['episodic'][arm]; k = f'rl.vs.{tag}'
            put(k + '.arm', arm.replace('_', '\\_'), 's'); put(k, acc); put(k + '.gain', acc - pair, '+.2f'); put(k + '.gainneo', acc - neo, '+.2f')
            put(k + '.clean', H4['clean'][arm]); put(k + '.cleand', H4['clean'][arm] - b['clean']['neo'], '+.2f')
            put(k + '.routed', 100 * H4['routed'][arm], '.0f')
    if R['vits']['pick'] is not None:
        pk = R['vits']['pick']; put('rl.vs.pick.trunk', pk['trunk_pick_by_entropy'][4:], 's'); put('rl.vs.pick.lo', pk['second_opinion_pick_shallower'][4:], 's'); put('rl.vs.pick.hi', pk['second_opinion_pick_deeper'][4:], 's')
        put('rl.vs.pick.best', R['vits']['pick_t6']['trunk_best_by_accuracy'][4:], 's')
        put('rl.vs.theta65', pk['trunk_entropy_quantile']['0.65'])                                   # the quantile rule's threshold on ViT-S/16 (its run used 1.5 nat)
    # the other held-out image sets and the design split (gain over the pair of the same set), the random-routing control, streams, timing
    TSS = v('two_site')
    refs = {'heldout': TSS['slices_vitb']['heldout']['episodic'] if 'slices_vitb' in TSS and 'heldout' in TSS['slices_vitb'] else None,
            'heldout2': TSS['slices_vitb']['heldout2']['episodic'] if 'slices_vitb' in TSS and 'heldout2' in TSS['slices_vitb'] else None,
            'heldout3': TSS['held3_vitb']['episodic'], 'cbar_heldout3': v('extra/cbar')['held3']['episodic'],
            'design': TSS['design_vitb']['episodic'], 'cbar_design': v('extra/cbar')['design']['episodic'] if 'design' in v('extra/cbar') else None}
    gains = []
    for key, f in R['slices'].items():
        if f is None or refs.get(key) is None:
            continue
        ref = refs[key]; acc = f['episodic']['rule_t6_b4b11_gated']
        put(f'rl.sl.{key}.b4b11', acc); put(f'rl.sl.{key}.gain', acc - ref['tok+place_b6'], '+.2f'); put(f'rl.sl.{key}.gainneo', acc - ref['neo'], '+.2f')
        put(f'rl.sl.{key}.pair', ref['tok+place_b6']); put(f'rl.sl.{key}.neo', ref['neo'])
        if key in ('heldout', 'heldout2', 'heldout3'):
            gains.append(acc - ref['tok+place_b6'])
    inc4 = R['held4']['inc']['episodic']['rule_t6_b4b11_gated'] - base['inc']['episodic']['tok+place_b6']
    allg = gains + [inc4]
    put('rl.sl.gain.lo', min(allg), '+.2f'); put('rl.sl.gain.hi', max(allg), '+.2f'); put('rl.sl.gain.mean', sum(allg) / len(allg), '+.2f'); put('rl.sl.n', len(allg), 'd')
    for bench, f in R['random'].items():
        if f is None:
            continue
        b = base[bench]; acc = f['episodic']['rule_t6_b4b11_random_gated']
        put(f'rl.ctl.{bench}.random', acc); put(f'rl.ctl.{bench}.random.gain', acc - b['episodic']['pair_gated'], '+.2f'); put(f'rl.ctl.{bench}.random.routed', 100 * f['routed']['rule_t6_b4b11_random_gated'], '.0f')
        put(f'rl.ctl.{bench}.random.cleanabs', f['clean']['rule_t6_b4b11_random_gated'])
        put(f'rl.ctl.{bench}.random.cleand', f['clean']['rule_t6_b4b11_random_gated'] - b['clean']['neo'], '+.2f')
    for bench, f in R.get('views', {}).items():                       # the views control: the main path on a flip and a center crop of the same unsure images
        if f is None:
            continue
        b = base[bench]; acc = f['episodic']['rule_t6_views_gated']
        put(f'rl.ctl.{bench}.views', acc); put(f'rl.ctl.{bench}.views.gain', acc - b['episodic']['pair_gated'], '+.2f'); put(f'rl.ctl.{bench}.views.routed', 100 * f['routed']['rule_t6_views_gated'], '.0f')
        put(f'rl.ctl.{bench}.views.cleand', f['clean']['rule_t6_views_gated'] - b['clean']['neo'], '+.2f')
        casc = R['held4'][bench]['episodic']['rule_t6_b4b11_gated'] - b['episodic']['pair_gated']            # the share of the branch gain the views keep
        put(f'rl.ctl.{bench}.views.share', 100 * (acc - b['episodic']['pair_gated']) / casc, '.0f')
    if R['streams'] is not None:
        t = R['streams']['table']
        for a, key in (('neo', 'neo'), ('pair_gated', 'pairg'), ('exit_b5b9_gated', 'b5b9g'), ('rule_t6_b4b11_gated', 'b4b11')):
            put(f'rl.st.cont.{key}', t[a]['cont']); put(f'rl.st.cr.{key}', t[a]['cleanret_clean'])
        put('rl.st.cont.gain', t['rule_t6_b4b11_gated']['cont'] - t['pair_gated']['cont'], '+.2f'); put('rl.st.cont.gainneo', t['rule_t6_b4b11_gated']['cont'] - t['neo']['cont'], '+.2f')
        put('rl.st.cr.d', t['rule_t6_b4b11_gated']['cleanret_clean'] - t['neo']['cleanret_clean'], '+.2f')
    if R.get('streams_eta') is not None:                            # ETA and SAR (alone, with NEO applied to the recorded head input, and ETA with the main path inside) on the same streams
        te = R['streams_eta']['table']; t = R['streams']['table']
        for a, key in (('neo', 'neo2'), ('eta', 'eta'), ('eta+neo', 'etaneo'), ('sar', 'sar'), ('sar+neo', 'sarneo'), ('twosite+eta_gated', 'etamain'), ('twosite+eta_gated+neo', 'etamainneo')):
            if a in te:
                put(f'rl.st.cont.{key}', te[a]['cont']); put(f'rl.st.cr.{key}', te[a]['cleanret_clean'])
                put(f'rl.st.cont.{key}.vscascade', te[a]['cont'] - t['rule_t6_b4b11_gated']['cont'], '+.2f'); put(f'rl.st.cont.{key}.vsneo', te[a]['cont'] - te['neo']['cont'], '+.2f')
                put(f'rl.st.cont.cascade.vs.{key}', t['rule_t6_b4b11_gated']['cont'] - te[a]['cont'], '+.2f')
    # wall-clock per batch relative to NEO, every arm in the setting of its accuracy runs: our rows, ETA and SAR with NEO from one run
    # (time_batches.py), PEA and FOA from a second run with its own NEO reference (time_others.py). 'pair' is the gated main path of
    # Table 1 and of the comparison with other methods (tab:others)
    for a, key in (('neo', 'neo'), ('tok', 'tok'), ('pair_gated', 'pair'), ('rule_t6_b4b11_gated', 'b4b11'),
                   ('rule_t6_b4_gated', 'b4'), ('rule_t6_b11_gated', 'b11'), ('rule_t6_b4b11_random_gated', 'random'), ('eta+neo', 'eta'), ('sar+neo', 'sar')):
        t = (R['timing'] or {}).get(a)
        if t is None:
            put(f'rl.cost.{key}.ms', '--', 's'); put(f'rl.cost.{key}.x', '--', 's')
        else:
            put(f'rl.cost.{key}.ms', t['ms_per_batch'], '.0f'); put(f'rl.cost.{key}.x', t['x_neo'])
    # the orderings the text states (E.6, the scope paragraph and the limitations): per batch the cascade takes longer than ETA with NEO and
    # PEA without views, shorter than SAR with NEO, PEA with views and FOA (PEA and FOA from the second run, against its own NEO)
    T, TO = R['timing'], R['timing_others']
    assert T['eta+neo']['x_neo'] < T['rule_t6_b4b11_gated']['x_neo'] < T['sar+neo']['x_neo']
    assert TO['pea']['x_neo'] < T['rule_t6_b4b11_gated']['x_neo'] < min(TO['pea_aug']['x_neo'], TO['foa']['x_neo'])
    if R.get('timing_others'):
        put('rl.cost.others.neo.ms', R['timing_others']['neo']['ms_per_batch'], '.0f')   # the NEO reference of the PEA / FOA timing run
    for a, key in (('pea', 'pea'), ('pea_aug', 'peaviews'), ('foa', 'foa')):
        t = (R.get('timing_others') or {}).get(a)
        if t is None:
            put(f'rl.cost.{key}.ms', '--', 's'); put(f'rl.cost.{key}.x', '--', 's')
        else:
            put(f'rl.cost.{key}.ms', t['ms_per_batch'], '.0f'); put(f'rl.cost.{key}.x', t['x_neo'])
    # analytic compute per batch in forward passes (paper/compute_cost.py), with the unsure shares of the held-out runs
    from compute_cost import VITB_GMACS as GM, forward_passes
    u = R['held4']['inc']['routed']['rule_t6_b4b11_gated']; ua = R['held4']['inc_abl']['routed']
    u59 = float(np.mean([f for c, f in E['held4']['inc']['routed']['exit_b5b9_gated'].items() if c != 'clean']))
    for key, fp in forward_passes(u, ua['rule_t6_b4_gated'], ua['rule_t6_b11_gated'], R['random']['inc']['routed']['rule_t6_b4b11_random_gated'], u59).items():
        put(f'rl.macs.{key}', fp * GM, '.1f')
    # per corruption on heldout4 for the calibrated stack (mean of severities 3 and 5): ImageNet-C (rl.h.fam.*) and ImageNet-C-bar (rl.h.cfam.*)
    CBARC = ('blue_noise_sample', 'brownish_noise', 'caustic_refraction', 'checkerboard_cutout', 'cocentric_sine_waves', 'inverse_sparkles', 'perlin_noise', 'plasma_noise', 'single_frequency_greyscale', 'sparkles')
    for bench, corrs, pre in (('inc', CORR, 'rl.h.fam'), ('cbar', CBARC, 'rl.h.cfam')):
        f = R['held4'][bench]
        if f is None:
            continue
        pc, bpc = f['per_cell']['rule_t6_b4b11_gated'], base[bench]['per_cell']; mp = bpc.get('pair_gated', bpc['tok+place_b6'])   # the gated main path, as in Table 1
        g3 = lambda d, co: np.mean([d[f'{co}-{s}'] for s in (3, 5)])
        wins, gr = 0, {}
        for co in corrs:
            put(f'{pre}.{co}.neo', g3(bpc['neo'], co), '.1f'); put(f'{pre}.{co}.pair', g3(mp, co), '.1f'); put(f'{pre}.{co}.stack', g3(pc, co), '.1f')
            gr[co] = (g3(pc, co) - g3(mp, co), 100 * np.mean([f['routed_per_cell']['rule_t6_b4b11_gated'][f'{co}-{s}'] for s in (3, 5)]))
            put(f'{pre}.{co}.gain', gr[co][0], '+.1f'); put(f'{pre}.{co}.routed', gr[co][1], '.0f')
            wins += g3(pc, co) - g3(mp, co) > 0.005                             # a gain that prints above +0.0
        if bench == 'inc':
            rest = [c for c in corrs if c != 'glass_blur']
            assert max(gr, key=lambda c: gr[c][1]) == 'glass_blur' and spearmanr([gr[c][0] for c in rest], [gr[c][1] for c in rest])[0] > 0.6, \
                ('E.1: the branches tend to add more on the corruptions with more unsure images, glass blur (the most unsure) excepted', gr)
            assert [c for c in corrs if gr[c][0] <= 0] == ['elastic_transform'], ('Results: a gain on every ImageNet-C corruption but elastic transform', gr)
        put(f'{pre}.wins', wins, 'd'); put(f'{pre}.n', len(corrs), 'd')
    put('rl.h.cbar.gate.diff', base['cbar']['episodic']['pair_gated'] - base['cbar']['episodic']['tok+place_b6'], '+.2f')   # what the gate adds to the block-6 main path on C-bar
    assert base['cbar']['episodic']['pair_gated'] > base['cbar']['episodic']['tok+place_b6'], 'B.2 step 4: on C-bar the gated main path is above the ungated one'
    for b in ('inc', 'cbar'):                                       # D.2 and Figure S5b: one extra branch on the unsure images of the dev cells
        ps = v('exit')['site_choice'][b]['second_opinions']['per_site']
        top = sorted(ps, key=lambda a: ps[a]['gain_routed_mixture'])[-3:]
        assert sorted(top) == ['px+b10', 'px+b11', 'px+b9'] and all(45 <= ps[a]['agree_routed'] <= 55 for a in top), \
            ('D.2: one branch gains most after blocks 9 to 11, which agree with the main path on about half of the unsure images', b, top)
    put('rl.pick.cbar_t7.theta65', R['picks']['cbar_t7']['trunk_entropy_quantile']['0.65'])   # the C-bar quantile with block 7 as the main block
    put('rl.pick.cbar_t7.so.rho', R['picks']['cbar_t7']['second_opinion_spearman_confidence_gain'], '+.2f'); put('rl.pick.cbar_t7.so.rho.disagree', R['picks']['cbar_t7']['second_opinion_spearman_disagreement_gain'], '+.2f')
    put('rl.ss.inc.theta65', R['picks']['inc']['trunk_entropy_quantile']['0.65']); put('rl.ss.cbar.theta65', R['picks']['cbar_t6']['trunk_entropy_quantile']['0.65'])
    # the picks on the design images
    for key, pk in R['picks'].items():
        put(f'rl.pick.{key}.trunk', pk['trunk_pick_by_entropy'][4:], 's'); put(f'rl.pick.{key}.lo', pk['second_opinion_pick_shallower'][4:], 's'); put(f'rl.pick.{key}.hi', pk['second_opinion_pick_deeper'][4:], 's')
        put(f'rl.pick.{key}.gain', pk['second_opinion_pick_pair_gain'], '+.2f'); put(f'rl.pick.{key}.best.gain', pk['second_opinion_best_gain'], '+.2f')
        put(f'rl.pick.{key}.best', pk['second_opinion_best'].replace('px+b', '').replace('|', ' and '), 's')
        put(f'rl.pick.{key}.share', 100 * pk['second_opinion_pick_pair_gain'] / pk['second_opinion_best_gain'], '.0f')
    # how many unlabeled images the rule needs
    small_ns = {}
    # the sample-size file measures every gain against the block-6 main path of the dev predictions; on ImageNet-C-bar the full-sample
    # main block is 7, so its gains are moved to that reference (the accuracy of block 7 minus block 6 on the same predictions)
    A = R['picks']['cbar_t7']['trunk_accuracy']; shift = {'inc': 0.0, 'cbar': A['px+b7'] - A['px+b6']}
    put('rl.ss.cbar.ref.shift', shift['cbar'], '+.2f')
    for bench, ss in R['sample_size'].items():
        put(f'rl.ss.{bench}.full.gain', ss['full_rule']['gain_over_pair'] - shift[bench], '+.2f')
        for n, d in ss['pooled_first_n_per_cell'].items():
            put(f'rl.ss.{bench}.n{n}.cfg', f"{d['trunk'][4:]}/{d['shallower'][4:]},{d['deeper'][4:]}", 's'); put(f'rl.ss.{bench}.n{n}.gain', d['gain_over_pair'] - shift[bench], '+.2f')
        for K, d in ss['per_cell_first_k_batches'].items():
            put(f'rl.ss.{bench}.k{K}.gain', d['gain_over_pair'] - shift[bench], '+.2f'); put(f'rl.ss.{bench}.k{K}.n', d['images_per_cell'], 'd')
        first = [n for n, d in ss['pooled_first_n_per_cell'].items() if d['same_as_full']]
        assert first and all(d['same_as_full'] for m, d in ss['pooled_first_n_per_cell'].items() if int(m) >= int(first[0])), 'D.3: the full-sample picks from n images per cell up'
        put(f'rl.ss.{bench}.n.same', int(first[0]), ',d')
        # the small-sample calibration run held out (the arms rule_t5_b3b7_gated and rule_t7_b5b9_gated of the held4 small runs, 'small' in rule()):
        # the n per cell whose pooled pick is that configuration, and its gain on the saved predictions
        pooled = ss['pooled_first_n_per_cell']; ns = sorted(pooled, key=int); cfg = lambda d: '{}/{},{}'.format(*(x[4:] for x in (d['trunk'], d['shallower'], d['deeper'])))
        small = {'inc': '5/3,7', 'cbar': '7/5,9'}[bench]; same = [n for n in ns if cfg(pooled[n]) == small]
        put(f'rl.ss.{bench}.small.cfg', small, 's'); put(f'rl.ss.{bench}.small.gain', pooled[same[-1]]['gain_over_pair'] - shift[bench], '+.2f')
        put(f'rl.ss.{bench}.small.ns', (', '.join(same[:-1]) + ' and ' + same[-1]) if len(same) > 1 else same[0], 's')
        small_ns[bench] = set(same)
    put('rl.ss.small.n', max(small_ns['inc'] & small_ns['cbar'], key=int), 's')   # the largest n per cell that gives both held-out small picks
    # one calibration per shift from 192 images, held out (addendum 5), against the full-sample calibration on the same cells
    full = {'inc': (R['held4']['inc']['episodic']['rule_t6_b4b11_gated'], R['held4']['inc']['episodic']['tok+place_b6'] if 'tok+place_b6' in R['held4']['inc']['episodic'] else E['held4']['inc']['episodic']['pair_gated']),
            'cbar': (R['held4']['cbar']['episodic']['rule_t7_b5b11_gated'], R['held4']['cbar']['episodic']['tok+place_b7'])}
    for bench in ('inc', 'cbar'):
        for K in ('k1', 'k3', 'k10'):
            f = R.get('fewshot', {}).get(bench, {}).get(K)
            if f is None:
                for sub in ('stack', 'base', 'neo', 'gain', 'gainneo', 'vsfull', 'vsfullbase', 'm5'):
                    put(f'rl.fs.{bench}.{K}.{sub}', '--', 's')
                continue
            put(f'rl.fs.{bench}.{K}.stack', f['stack']); put(f'rl.fs.{bench}.{K}.base', f['base']); put(f'rl.fs.{bench}.{K}.neo', f['neo'])
            put(f'rl.fs.{bench}.{K}.gain', f['stack'] - f['base'], '+.2f'); put(f'rl.fs.{bench}.{K}.gainneo', f['stack'] - f['neo'], '+.2f')
            put(f'rl.fs.{bench}.{K}.vsfull', f['stack'] - full[bench][0], '+.2f'); put(f'rl.fs.{bench}.{K}.vsfullbase', f['stack'] - full[bench][1], '+.2f')
            put(f'rl.fs.{bench}.{K}.vsfullbase.base', f['base'] - full[bench][1], '+.2f')     # the per-shift main path against the full-sample main path
            put(f'rl.fs.{bench}.{K}.m5', 'holds' if abs(f['stack'] - full[bench][0]) <= 0.5 and f['stack'] > full[bench][1] else 'fails', 's')
    # Results and D.3: from 320 images per cell the held-out gain mostly stays, one calibration per cell from 3 batches gains more than the
    # full-sample cascade on both benchmarks, by less than its per-cell main block adds, and keeps about three fifths of the branch gain on C-bar
    G = lambda k: float(N[k])
    for b, own in (('inc', 'rl.h.inc.b4b11.gainfull'), ('cbar', 'rl.h.cbar.own.gainfull')):
        assert 0 < G(f'rl.h.{b}.small.gainfull') <= G(own) and G(f'rl.fs.{b}.k3.vsfullbase') > G(own), ('Table 2 claims', b)
        assert 0 < G(f'rl.fs.{b}.k3.vsfull') < G(f'rl.fs.{b}.k3.vsfullbase.base'), ('D.3: the margin comes from the per-cell main block', b)
    assert 0.5 < G('rl.fs.cbar.k3.gain') / G('rl.h.cbar.own.gainfull') < 0.7, 'D.3: about three fifths of the branch gain kept on C-bar'
    p192 = R.get('pooled192_cbar')
    if p192 is not None:
        put('rl.ss.cbar.p192.held', p192['episodic']['rule_t7_b5b8_gated']); put('rl.ss.cbar.p192.held.gain', p192['episodic']['rule_t7_b5b8_gated'] - full['cbar'][1], '+.2f')
    else:
        put('rl.ss.cbar.p192.held.gain', '--', 's')
    # checks from the saved logits (scripts/analysis/review_checks.py): intervals of the held-out gains, the correlation without the
    # first three blocks, the threshold, the pick among every pair, the entropy a pick saves against TokAlign alone. Prefix rc.
    rc = R.get('review')
    if rc is not None:
        put('rc.bootstrap', rc['bootstrap_draws'], ',d')
        for key, r in rc['pairs'].items():
            put(f'rc.{key}.gain', r['gain'], '+.2f'); put(f'rc.{key}.ci.lo', r['ci_images'][0], '+.2f'); put(f'rc.{key}.ci.hi', r['ci_images'][1], '+.2f')
            put(f'rc.{key}.cic.lo', r['ci_cells'][0], '+.2f'); put(f'rc.{key}.cic.hi', r['ci_cells'][1], '+.2f'); put(f'rc.{key}.n', r['n_cells'], 'd')
            put(f'rc.{key}.rho', r['rho_all'], '+.2f'); put(f'rc.{key}.rho4', r['rho_from_b4'], '+.2f'); put(f'rc.{key}.saved', r['entropy_saved_vs_px'], '.2f')
            put(f'rc.{key}.gap', r['gap'], '+.2f'); put(f'rc.{key}.pick', r['pick'][4:] if r['pick'] != 'px' else 'px', 's'); put(f'rc.{key}.above', r['cells_above'], 'd')
            put(f'rc.{key}.ci.zero', 'yes' if r['ci_images'][0] <= 0 <= r['ci_images'][1] else 'no', 's')
        corr = [k for k in rc['pairs'] if k.endswith('_inc') or k.endswith('_cbar')]; nat = [k for k in rc['pairs'] if k not in corr]
        put('rc.corr.rho4.min', min(rc['pairs'][k]['rho_from_b4'] for k in corr), '+.2f'); put('rc.corr.rho4.max', max(rc['pairs'][k]['rho_from_b4'] for k in corr), '+.2f')
        put('rc.nat.rho4.min', min(rc['pairs'][k]['rho_from_b4'] for k in nat), '+.2f'); put('rc.nat.rho4.max', max(rc['pairs'][k]['rho_from_b4'] for k in nat), '+.2f')
        put('rc.corr.ci.zero.n', sum(rc['pairs'][k]['ci_images'][0] <= 0 for k in corr), 'd'); put('rc.corr.n', len(corr), 'd'); put('rc.nat.n', len(nat), 'd')
        put('rc.corr.cic.zero.n', sum(rc['pairs'][k]['ci_cells'][0] <= 0 for k in corr), 'd')
        gap = {k: rc['pairs'][k]['gap'] for k in rc['pairs']}; aug = ('vitb_r', 'vitb_sketch', 'vits_r', 'vits_sketch')
        assert len(corr) == 8 and all(gap[k] > -0.5 for k in corr), ('Intro: the entropy pick within 0.5 points of the best candidate on all 8 corruption pairs', gap)
        assert sum(gap[k] == 0 for k in aug) == 1 and sum(gap[k] < -0.5 for k in aug) == 3, ('abstract, C.3, F, G: the pick is the most accurate in one of four AugReg pairs, more than half a point below in three', gap)
        assert gap['deits_sketch'] < -0.5 and -0.5 < gap['deitb_sketch'] < 0 and gap['deitb_r'] == 0, ('C.3: DeiT-S/16 misses on Sketch, DeiT-B/16 within half a point', gap)
        pname = {'vitb': 'ViT-B/16', 'vits': 'ViT-S/16', 'deitb': 'DeiT-B/16', 'deits': 'DeiT-S/16'}; dname = {'inc': 'ImageNet-C', 'cbar': r'ImageNet-$\overline{\text{C}}$'}
        listed = lambda xs: ', '.join(xs[:-1]) + ' and ' + xs[-1] if len(xs) > 1 else xs[0]
        zc = [k for k in corr if rc['pairs'][k]['ci_cells'][0] <= 0]                           # grouped by shift: 'ViT-S/16, DeiT-B/16 and DeiT-S/16 on ...'
        assert zc == ['vits_cbar', 'deitb_cbar', 'deits_cbar'], zc     # E.5 explains these three (adjacent branches on ViT-S/16 and DeiT-B/16)
        put('rc.corr.cic.zero.names', ' and '.join(listed([pname[k.split('_')[0]] for k in zc if k.endswith('_' + d)]) + f' on {dname[d]}'
                                                   for d in ('inc', 'cbar') if any(k.endswith('_' + d) for k in zc)), 's')
        # app:ci says: over images every corruption pair is above zero, the lowest bound on DeiT-B/16 x C-bar, and of the natural pairs only
        # ViT-B/16 x Sketch includes zero
        assert all(rc['pairs'][k]['ci_images'][0] > 0 for k in corr) and min(corr, key=lambda k: rc['pairs'][k]['ci_images'][0]) == 'deitb_cbar'
        assert [k for k in nat if rc['pairs'][k]['ci_images'][0] <= 0] == ['vitb_sketch']
        half = lambda k: (rc['pairs'][k]['ci_images'][1] - rc['pairs'][k]['ci_images'][0]) / 2
        put('rc.corr.half.max', max(half(k) for k in corr), '.2f'); put('rc.nat.half.max', max(half(k) for k in nat), '.2f'); put('rc.nat.half.min', min(half(k) for k in nat), '.2f')
        put('rc.corr.saved.min', min(rc['pairs'][k]['entropy_saved_vs_px'] for k in corr), '.2f'); put('rc.corr.saved.max', max(rc['pairs'][k]['entropy_saved_vs_px'] for k in corr), '.2f')
        miss = [k for k in nat if rc['pairs'][k]['gap'] < -0.2]; hit = [k for k in nat if k not in miss]   # a miss: more than 0.2 points from the best block (Fig S3)
        sv = [f"{rc['pairs'][k]['entropy_saved_vs_px']:.2f}" for k in miss]; put('rc.nat.miss.saved', ', '.join(sv[:-1]) + ' and ' + sv[-1] if len(sv) > 1 else sv[0], 's'); put('rc.nat.hit.saved.min', min(rc['pairs'][k]['entropy_saved_vs_px'] for k in hit), '.2f')
        put('rc.nat.hit.saved.max', max(rc['pairs'][k]['entropy_saved_vs_px'] for k in hit), '.2f'); put('rc.nat.miss.n', len(miss), 'd')
        for b, r in rc['table1'].items():
            put(f'rc.t1.{b}.gain', r['gain'], '+.2f'); put(f'rc.t1.{b}.ci.lo', r['ci_images'][0], '+.2f'); put(f'rc.t1.{b}.ci.hi', r['ci_images'][1], '+.2f')
            put(f'rc.t1.{b}.cic.lo', r['ci_cells'][0], '+.2f'); put(f'rc.t1.{b}.cic.hi', r['ci_cells'][1], '+.2f'); put(f'rc.t1.{b}.above', r['cells_above'], 'd')
            put(f'rc.t1.{b}.changed', r['changed'], '.1f'); put(f'rc.t1.{b}.fixed', r['fixed'], '.1f'); put(f'rc.t1.{b}.broken', r['broken'], '.1f')
            put(f'rc.t1.{b}.half', (r['ci_images'][1] - r['ci_images'][0]) / 2, '.2f'); put(f'rc.t1.{b}.halfc', (r['ci_cells'][1] - r['ci_cells'][0]) / 2, '.2f')
        for q, r in rc['theta'].items():
            tag = q.replace('.', '').replace('nat', '')
            put(f'rc.theta.q{tag}.theta', r['theta'], '.2f'); put(f'rc.theta.q{tag}.gain', r['gain'], '+.2f'); put(f'rc.theta.q{tag}.unsure', r['unsure'], '.0f')
        put('rc.theta.below.maxdiff', max(abs(rc['theta'][q]['gain'] - rc['theta']['0.65']['gain']) for q in ('0.0', '0.3', '0.4', '0.5', '0.6')), '.2f')   # Section 3.4
        pd = rc['pairs_dev']
        put('rc.pairs.n', pd['n'], 'd'); put('rc.pairs.pick.gain', pd['pick_gain'], '+.2f'); put('rc.pairs.pick.rank', pd['pick_rank'], 'd'); put('rc.pairs.best', pd['best'].replace('|', ' and '), 's')
        put('rc.pairs.best.gain', pd['best_gain'], '+.2f'); put('rc.pairs.mean', pd['mean'], '+.2f'); put('rc.pairs.median', pd['median'], '+.2f'); put('rc.pairs.worst', pd['worst'].replace('|', ' and '), 's')
        put('rc.pairs.worst.gain', pd['worst_gain'], '+.2f'); put('rc.pairs.noadj.mean', pd['mean_no_adjacent'], '+.2f'); put('rc.pairs.noadj.n', pd['n_no_adjacent'], 'd')
        put('rc.pairs.adj57', pd['adjacent_5_7'], '+.2f'); put('rc.pairs.ends112', pd['ends_1_12'], '+.2f')


def models_datasets():
    """More models and natural shifts: per pair the calibration picks, the signal check, the held-out gains against NEO and the base
    path, the ablations and the ETA comparison. Prefix ca.<model>_<dataset>."""
    CA = v('ca')
    for key, p in CA.items():
        if key.startswith('_') or not isinstance(p, dict) or 'calib' not in p:
            continue
        c = p['calib']; k = f'ca.{key}'
        put(k + '.trunk', c['trunk'], 'd'); put(k + '.lo', c['shallower'], 'd'); put(k + '.hi', c['deeper'], 'd'); put(k + '.theta', c['theta'])
        sig = p['signal']; best = sig['trunk_best_by_accuracy']; acc = sig['trunk_accuracy']
        put(k + '.best', best[4:] if best.startswith('px+b') else 'none', 's'); put(k + '.rho', sig['trunk_spearman_confidence_accuracy'], '+.2f')
        put(k + '.pick.acc', acc[sig['trunk_pick_by_entropy']]); put(k + '.best.acc', acc[best]); put(k + '.pick.gap', acc[sig['trunk_pick_by_entropy']] - acc[best], '+.2f')
        sw = p['sweep']['episodic']; put(k + '.d.neo', sw['neo']); put(k + '.d.px', sw['tok']); put(k + '.best.gainneo', acc[best] - sw['neo'], '+.2f')
        put(k + '.so.gain', p['second_opinions']['second_opinion_pick_pair_gain'], '+.2f'); put(k + '.so.best.gain', p['second_opinions']['second_opinion_best_gain'], '+.2f')
        if 'held' in p:
            h = p['held']['episodic']; T = c['trunk']; base = h[f'tok+place_b{T}']; stack = h[c['arm']]
            put(k + '.h.neo', h['neo']); put(k + '.h.px', h['tok']); put(k + '.h.base', base); put(k + '.h.base.gainneo', base - h['neo'], '+.2f')
            put(k + '.h.stack', stack); put(k + '.h.stack.gain', stack - base, '+.2f'); put(k + '.h.stack.gainneo', stack - h['neo'], '+.2f'); put(k + '.h.stack.gainpx', stack - h['tok'], '+.2f')
            put(k + '.h.stack.clean', p['held']['clean'][c['arm']]); put(k + '.h.stack.cleand', p['held']['clean'][c['arm']] - p['held']['clean']['neo'], '+.2f')
            put(k + '.h.stack.routed', 100 * p['held']['routed'][c['arm']], '.0f')
            put(k + '.h.lo.gain', h[f"rule_t{T}_b{c['shallower']}_gated"] - base, '+.2f'); put(k + '.h.hi.gain', h[f"rule_t{T}_b{c['deeper']}_gated"] - base, '+.2f')
            put(k + '.h.m2', 'holds' if stack - base >= 0.5 and p['held']['clean'][c['arm']] - p['held']['clean']['neo'] >= -0.2 else 'fails', 's')
        if 'eta' in p:
            e = p['eta']['episodic']; T = c['trunk']
            put(k + '.eta.neo', e['eta+neo']); put(k + '.eta.ours', e[f'tok+eta+place_b{T}+neo']); put(k + '.eta.ours.gain', e[f'tok+eta+place_b{T}+neo'] - e['eta+neo'], '+.2f')
            es = CA.get('etastack', {}).get(key)             # ETA with the whole calibrated stack inside, same held-out cells
            if es is not None:
                put(k + '.eta.stack', es['episodic'][f"tok+eta+rule_t{T}_b{c['shallower']}b{c['deeper']}+neo"])
            else:
                put(k + '.eta.stack', '--', 's')
            if 'held' in p:
                put(k + '.h.stack.vseta', p['held']['episodic'][c['arm']] - e['eta+neo'], '+.2f')
    # where one map gains most over the 16 model-shift pairs (the dev sweeps behind fig:signalgrid): the most accurate of the 13
    # candidates is LayerAlign after one of blocks 4 to 8 (mid-depth) on most pairs, TokAlign alone or a later block on the rest
    lfe, lfv = v('exit/site_choice'), v('rule/vits')
    sig = {'vitb_inc': lfe['inc']['label_free'], 'vitb_cbar': lfe['cbar']['label_free'], 'vits_inc': lfv['pick_t6'],
           **{k: p['signal'] for k, p in CA.items() if isinstance(p, dict) and 'signal' in p}}
    best = {k: x['trunk_best_by_accuracy'] for k, x in sig.items()}
    mid = [k for k, b in best.items() if b.startswith('px+b') and 4 <= int(b[4:]) <= 8]
    assert len(best) == 16 and sorted(set(best) - set(mid)) == ['deits_sketch', 'vitb_r', 'vitb_sketch', 'vits_r', 'vits_sketch'], best
    put('sig.pairs.n', len(best), 'd'); put('sig.mid.n', len(mid), 'd')
    assert best['vitb_r'] == best['vits_r'] == 'px' and best['vitb_sketch'] == best['vits_sketch'] == 'px+b11' and best['deits_sketch'] == 'px+b9'   # the exceptions C.3 names



def splits():
    """The images of every benchmark (scripts/analysis/check_splits.py, Table tab:data): distinct originals per split, the versions
    scored, the overlaps of source, dev and test (all zero), the IDs every run used, the pairing check of the ImageNet-C and
    ImageNet-C-bar files with their validation originals, and the source statistics recomputed from their IDs."""
    S = v('splits'); n, ov = S['imagenet']['n'], S['imagenet']['overlap']
    assert all(ov[k] == 0 for k in ('design&heldout4', 'design&source', 'source&heldout4', 'design&pea_source', 'heldout4&pea_source'))
    assert not S['runs']['mismatches'] and S['runs']['missing_files'] == 0
    put('sp.src', n['source'], ',d'); put('sp.dev', n['design'], ',d'); put('sp.test', n['heldout4'], ',d')
    # the only other images: three earlier held-out sets (the stability table alone) and PEA's own source images, disjoint from the three
    for x in ('heldout', 'heldout2', 'heldout3', 'pea_source'):
        assert all(ov.get(f'{a}&{b}', ov.get(f'{b}&{a}')) == 0 for a, b in ((x, 'design'), (x, 'source'), (x, 'heldout4')))
    assert n['heldout'] == n['heldout2'] == n['heldout3']
    put('sp.stab.size', n['heldout'], ',d'); put('sp.pea.src', n['pea_source'], ',d')
    for b, cells in (('inc', 15), ('cbar', 10)):
        f = S['files']
        assert f[f'{b}|design']['absent'] == f[f'{b}|heldout4']['absent'] == 0
        assert f[f'{b}|heldout4']['versions'] == n['heldout4'] * cells * 2 and f[f'{b}|design']['versions'] == n['design'] * cells * 2
        put(f'sp.{b}.corr', cells, 'd'); put(f'sp.{b}.test.ver', f[f'{b}|heldout4']['versions'], ',d'); put(f'sp.{b}.dev.ver', f[f'{b}|design']['versions'], ',d')
    for d in ('r', 'sketch'):
        x = S[d]; assert x['dev&test'] == 0
        put(f'sp.{d}.total', x['total_images'], ',d'); put(f'sp.{d}.dev', x['dev'], ',d'); put(f'sp.{d}.test', x['test'], ',d'); put(f'sp.{d}.classes', x['classes'], ',d')
    pr = S['pairing'].values()
    assert all(x['top1_same_id'] == 1.0 for x in pr)
    put('sp.pair.sample', min(x['sample'] for x in pr), 'd')
    put('sp.pair.corr.same', min(x['corr_same_id_mean'] for x in pr), '.2f'); put('sp.pair.corr.other', max(x['corr_other_id_mean'] for x in pr), '.2f')
    put('sp.runs.files', S['runs']['logits_files'], ',d'); put('sp.runs.manifests', S['runs']['manifests'], 'd')
    st = S['source_stats']
    assert max(st['source'].values()) < 1e-6 < 1e-3 < min(st['design'].values())   # the source IDs reproduce the saved statistics, the dev IDs do not


def across():
    """One row per model-dataset pair for the cross-model table, all on the same held-out images: the calibration picks, the
    signal's rank correlation, and the gains over NEO of the main path, the calibrated stack, ETA (+NEO) and ETA with the base
    path's alignment inside. Prefix ax.<pair>."""
    R, E, CA, TS = v('rule'), v('exit'), v('ca'), v('two_site')
    ES = CA.get('etastack', {})
    gains, ets_margin, ets_clean, vs_eta, ets_vseta = {}, {}, {}, {}, {}   # per row: branch gain, ETA+cascade over ETA+main path, its clean cell against ETA, cascade over ETA, ETA+cascade over ETA
    def row(key, trunk, lo, hi, rho, neo, base, stack, eta=None, etaours=None, clean=None, eta_clean=None):
        put(f'ax.{key}.pick', f'{trunk}/{lo},{hi}', 's'); put(f'ax.{key}.rho', rho, '+.2f')
        put(f'ax.{key}.base', base - neo, '+.2f'); put(f'ax.{key}.stack', stack - neo, '+.2f'); put(f'ax.{key}.stack.vsbase', stack - base, '+.2f'); gains[key] = stack - base
        put(f'ax.{key}.eta', eta - neo if eta is not None else float('nan'), '+.2f') if eta is not None else put(f'ax.{key}.eta', '--', 's')
        if eta is not None:
            vs_eta[key] = stack - eta
        put(f'ax.{key}.etaours', etaours - neo, '+.2f') if etaours is not None else put(f'ax.{key}.etaours', '--', 's')
        if clean is not None:
            put(f'ax.{key}.clean', clean, '+.2f')
        es = ES.get(key)                                   # ETA with the calibrated stack inside, same cells
        if es is not None:
            arm = f'tok+eta+rule_t{trunk}_b{lo}b{hi}+neo'
            put(f'ax.{key}.etastack', es['episodic'][arm] - neo, '+.2f'); put(f'ax.{key}.etastack.vsetaours', es['episodic'][arm] - etaours, '+.2f') if etaours is not None else None
            if etaours is not None:
                ets_margin[key] = es['episodic'][arm] - etaours
            if eta is not None:
                ets_vseta[key] = es['episodic'][arm] - eta
            put(f'ax.{key}.etastack.abs', es['episodic'][arm]); put(f'ax.{key}.etastack.routed', 100 * es['routed'].get(arm, float('nan')), '.0f')
            if eta_clean is not None:                      # the clean cell against ETA with NEO on the same split (claim M4)
                put(f'ax.{key}.etastack.cleand', es['clean'][arm] - eta_clean, '+.2f'); put(f'ax.{key}.etastack.cleand.abs', abs(es['clean'][arm] - eta_clean), '.2f'); ets_clean[key] = es['clean'][arm] - eta_clean
                put(f'ax.{key}.m4', 'holds' if es['episodic'][arm] - etaours >= 0.5 and es['clean'][arm] - eta_clean >= -0.2 else 'fails', 's')
        else:
            put(f'ax.{key}.etastack', '--', 's')
    def blank(key):
        for sub in ('pick', 'rho', 'base', 'stack', 'eta', 'etaours', 'etastack'):
            put(f'ax.{key}.{sub}', '--', 's')
    # ViT-B/16 and ViT-S/16 on ImageNet-C: the primary test images (heldout4); the calibration from the ImageNet-C dev images
    b = TS['held4_vitb']['episodic']; lfb = E['site_choice']['inc']['label_free']
    row('vitb_inc', 6, 4, 11, lfb['trunk_spearman_confidence_accuracy'], b['neo'], b['tok+place_b6'], R['held4']['inc']['episodic']['rule_t6_b4b11_gated'], b['eta+neo'], b['tok+eta+place_b6+neo'],
        eta_clean=TS['held4_vitb']['clean']['eta+neo'])
    s = TS['held4_vits']['episodic']; lfs = R['vits']['pick_t6']
    row('vits_inc', 6, 4, 11, lfs['trunk_spearman_confidence_accuracy'], s['neo'], s['tok+place_b6'], R['vits']['held4']['episodic']['rule_t6_b4b11_gated'], s['eta+neo'], s['tok+eta+place_b6+neo'],
        eta_clean=TS['held4_vits']['clean']['eta+neo'])
    # ViT-B/16 on ImageNet-C-bar: heldout4, its own calibration (trunk 7) and the main path of that trunk
    c = R['held4']['cbar']['episodic']; cb = E['held4']['cbar']['episodic']; lfc = E['site_choice']['cbar']['label_free']
    ec = CA.get('eta_vitb_cbar', {}).get('episodic')
    row('vitb_cbar', 7, 5, 11, lfc['trunk_spearman_confidence_accuracy'], cb['neo'], c['tok+place_b7'], c['rule_t7_b5b11_gated'],
        ec['eta+neo'] if ec else None, ec['tok+eta+place_b7+neo'] if ec else None, eta_clean=CA['eta_vitb_cbar']['clean']['eta+neo'] if ec else None)
    for key in ('vits_cbar', 'deitb_cbar'):                 # the grid's cells that have not been run yet render as '--'
        if key not in CA or 'held' not in CA[key]:
            blank(key)
    # block 1 among the 13 placements on the eight corruption pairs (Section C.3): least accurate everywhere, how often least confident
    corr_lf = [lfb, lfs, lfc] + [CA[k]['signal'] for k in ('vits_cbar', 'deitb_inc', 'deitb_cbar', 'deits_inc', 'deits_cbar')]
    arms = ['px'] + [f'px+b{k}' for k in range(1, 13)]
    acc_rank = [sorted(arms, key=lf['trunk_accuracy'].get).index('px+b1') + 1 for lf in corr_lf]
    ent_rank = [sorted(arms, key=lf['trunk_mean_entropy'].get, reverse=True).index('px+b1') + 1 for lf in corr_lf]
    put('sg.corr.b1.leastacc.n', sum(r == 1 for r in acc_rank), 'd'); put('sg.corr.b1.leastconf.n', sum(r == 1 for r in ent_rank), 'd')
    put('sg.corr.b1.conf.rank.max', max(ent_rank), 'd'); put('sg.corr.n', len(corr_lf), 'd')
    assert len(corr_lf) == 8 and all(r == 1 for r in acc_rank), ('Results: block 1 is the least accurate candidate on all 8 corruption pairs', acc_rank)
    # the pairs of the models-datasets plan
    for key, p in CA.items():
        if key.startswith('_') or not isinstance(p, dict) or 'held' not in p:
            continue
        cfg, h, sig = p['calib'], p['held']['episodic'], p['signal']; T = cfg['trunk']
        eta = p['eta']['episodic'] if 'eta' in p else None
        row(key, T, cfg['shallower'], cfg['deeper'], sig['trunk_spearman_confidence_accuracy'], h['neo'], h[f'tok+place_b{T}'], h[cfg['arm']],
            eta['eta+neo'] if eta else None, eta[f'tok+eta+place_b{T}+neo'] if eta else None, p['held']['clean'][cfg['arm']] - p['held']['clean']['neo'],
            eta_clean=p['eta']['clean']['eta+neo'] if eta else None)
    # ImageNet-C-bar: the gated cascade against the ungated main path of Table 3. A cell where no image is routed is one where the
    # gate never opens (the cascade is then NEO); the branch gain without those cells, and the largest loss on them (prefix gs.)
    gopen, gloss = {}, []
    def gate_split(key, casc, main, routed):
        cells = [c for c in casc if c != 'clean']; shut = [c for c in cells if routed[c] == 0]
        gopen[key] = float(np.mean([casc[c] - main[c] for c in cells if c not in shut])); gloss.extend(main[c] - casc[c] for c in shut)
        put(f'gs.{key}.gain.open', gopen[key], '+.2f'); put(f'gs.{key}.shut.n', len(shut), 'd')
    r4, e4 = R['held4']['cbar']['per_cell'], E['held4']['cbar']['per_cell']
    gate_split('vitb_cbar', r4['rule_t7_b5b11_gated'], r4['tok+place_b7'], R['held4']['cbar']['routed_per_cell']['rule_t7_b5b11_gated'])
    for key in ('vits_cbar', 'deitb_cbar', 'deits_cbar'):
        p = CA[key]; pc = p['held']['per_cell']; T = p['calib']['trunk']
        gate_split(key, pc[p['calib']['arm']], pc[f'tok+place_b{T}'], p['held']['routed_per_cell'][p['calib']['arm']])
    put('gs.maxloss', max(gloss), '.2f')
    for sev in (3, 5):                                              # what the gate costs the block-6 main path of Table 1 on caustic refraction
        c = f'caustic_refraction-{sev}'; put(f'gs.vitb_b6.caustic{sev}', e4['tok+place_b6'][c] - e4['pair_gated'][c], '.2f')
        c = f'checkerboard_cutout-{sev}'; put(f'gs.vitb_b6.checker{sev}', e4['pair_gated'][c] - e4['tok+place_b6'][c], '.2f')
        assert e4['pair_gated'][c] > e4['tok+place_b6'][c] and e4['pair_gated'][f'caustic_refraction-{sev}'] < e4['tok+place_b6'][f'caustic_refraction-{sev}'], \
            'H: the shut gate costs on caustic refraction and gains on checkerboard cutout'
    adj = [gains['deitb_inc'], gopen['vits_cbar'], gopen['deitb_cbar']]; non = [gains['vitb_inc'], gains['vits_inc'], gopen['vitb_cbar']]   # Table 3's six corruption rows, gate-open cells
    # E.4: the bounds over the sixteen model-shift pairs (Tables 3 and S2 and DeiT-S/16 on the corruptions), computed, and the pairs the text names asserted
    P16 = ['vitb_inc', 'vits_inc', 'vitb_cbar', 'vits_cbar', 'deitb_inc', 'deitb_cbar', 'vitb_sketch', 'vits_sketch', 'deitb_sketch', 'vitb_r', 'vits_r', 'deitb_r', 'deits_r', 'deits_sketch',
           'deits_inc', 'deits_cbar']
    assert len(set(P16)) == 16 and all(k in ets_margin and k in ets_clean and k in ets_vseta for k in P16), 'E.4: every pair has its ETA runs'
    aug4 = P16[:4]; other = [k for k in P16 if k not in aug4]
    put('ets.aug4.cleand.absmax', max(abs(ets_clean[k]) for k in aug4), '.2f')
    lo, hi = min(ets_clean[k] for k in other), max(ets_clean[k] for k in other)
    put('ets.other.cleand.min', lo, '+.2f'); put('ets.other.cleand.max', hi, '+.2f')
    order = sorted(P16, key=ets_margin.get); put('ets.margin.min', ets_margin[order[0]], '+.2f'); put('ets.margin.n.pos', sum(ets_margin[k] > 0 for k in P16), 'd')
    assert order[0] == 'vitb_sketch', ('E.4 names the smallest margin', order[:2])
    # contribution 3: without a gradient the cascade is above ETA with NEO on every corruption pair of the cross-model table
    assert all(vs_eta[k] > 0 for k in ('vitb_inc', 'vits_inc', 'deitb_inc', 'vitb_cbar', 'vits_cbar', 'deitb_cbar')), ('contribution 3', vs_eta)
    six = [vs_eta[k] for k in ('vitb_inc', 'vits_inc', 'deitb_inc', 'vitb_cbar', 'vits_cbar', 'deitb_cbar')]
    put('ax.vseta.lo', min(six), '+.2f'); put('ax.vseta.hi', max(six), '+.2f')                  # Results: the margin over ETA with NEO on the six corruption pairs
    rho6 = {k: float(N[f'ax.{k}.rho']) for k in ('vitb_inc', 'vits_inc', 'deitb_inc', 'vitb_cbar', 'vits_cbar', 'deitb_cbar')}
    assert min(rho6, key=rho6.get) == 'deitb_cbar' and max(rho6, key=rho6.get) == 'deitb_inc', ('Results: the rho range of Table 3 is DeiT-B/16 C-bar to C', rho6)
    assert sum(ets_margin[k] > 0 for k in P16) == 16, ('E.4: the cascade inside ETA beats ETA with the main path inside on all sixteen pairs', ets_margin)
    below = [k for k in P16 if ets_vseta[k] <= 0]; put('ets.vseta.n.pos', len(P16) - len(below), 'd')
    assert below == ['vits_sketch'], ('contribution 3 and E.4: ETA with the cascade inside is above ETA with NEO on all pairs but ViT-S/16 on Sketch', ets_vseta)
    put('gs.adj.lo', min(adj), '+.2f'); put('gs.adj.hi', max(adj), '+.2f'); put('gs.non.lo', min(non), '+.2f'); put('gs.non.hi', max(non), '+.2f')
    assert max(adj) < min(non), ('D.2: on the six pairs of Table 3 the branches add less where one sits next to the main block', adj, non)
    dc = CA['deits_cbar']['calib']
    assert dc['shallower'] == dc['trunk'] + 1 and gopen['deits_cbar'] > min(non), ('D.2: DeiT-S/16 on C-bar, a branch next to the main block, is the exception', dc, gopen)
    # abstract and Results on the natural shifts: on the four AugReg pairs no block gains more on the dev images than on ViT-S/16 Sketch,
    # ETA is above the cascade and the cascade gains under a point over NEO or loses, and DeiT-B/16's cascade is above ETA on both shifts
    f = lambda k: float(N[k])
    aug_nat = ('vitb_r', 'vits_r', 'vitb_sketch', 'vits_sketch')
    assert max(aug_nat, key=lambda k: f(f'ca.{k}.best.gainneo')) == 'vits_sketch', 'Results: no AugReg block gains more than ViT-S/16 on Sketch'
    assert all(vs_eta[k] < 0 and f(f'ax.{k}.stack') < 1 for k in aug_nat), ('abstract and Results: little or a loss on the AugReg ViTs, ETA wins', vs_eta)
    assert f('ax.vits_sketch.stack') < 0 and all(vs_eta[k] > 0 for k in ('deitb_r', 'deitb_sketch')), 'Results: ViT-S/16 below NEO on Sketch, DeiT-B/16 above ETA'
    s5 = ('rl.h.inc.b4b11.cleand', 'rl.h.inc.b4.cleand', 'rl.h.inc.b11.cleand', 'rl.ctl.inc.random.cleand', 'rl.ctl.inc.views.cleand', 'rl.h.inc.b3b9.cleand',
          'rl.h.inc.b1b12.cleand', 'rl.h.inc.b5b7.cleand', 'ex.h.clean.vsneo.b5b9g', 'ex.ctl.inc.random.clean', 'ex.ctl.inc.equal.clean', 'ex.ctl.inc.full.clean')
    assert all(f(k) == 0 for k in s5), ('Table S5: every variant keeps the clean cell of NEO', {k: N[k] for k in s5})


def render(numbers):
    lines = ['% Generated by paper/make_numbers.py from results/paper_numbers.json; do not edit.',
             '\\providecommand{\\pn}[1]{\\ifcsname pn@#1\\endcsname\\csname pn@#1\\endcsname\\else\\errmessage{paper number #1 is not defined}\\fi}']
    minus = lambda t: ('\\ensuremath{-}' + t[1:]) if re.match(r'^-\d', t) else t   # a real minus sign in text and math mode
    lines += [f'\\expandafter\\def\\csname pn@{k}\\endcsname{{{minus(t)}}}' for k, t in numbers.items()]
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    build()
    OUT.write_text(render(N))
    print(f'{len(N)} numbers written to {OUT}')
