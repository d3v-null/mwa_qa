#!/usr/bin/env python
"""
Draw a step by step picture of what mwa_qa.tile_comb does, on synthetic data
(the one the unit tests use: a smooth sky, thermal noise and, on one tile, a
comb at n x 781.25 ns), calling the module's own functions so the picture
cannot drift from the filter.

    python scripts/plot_tile_comb_walkthrough.py docs/tile_comb_walkthrough.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from mwa_qa import tile_comb as tc  # noqa: E402
from mwa_qa.tests.test_tile_comb import (  # noqa: E402
    CHAN_HZ, COMB_TILE, F0, FakeUVfits)

GOOD, BAD, GREY, NULL = '#1b6ca8', '#c4402f', '#8a8f98', '#e0a030'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out', nargs='?', default='tile_comb_walkthrough.png')
    args = ap.parse_args()

    uvf = FakeUVfits(comb_tile=COMB_TILE, amp=0.1, noise=1.0, n_steps=24,
                     flagged_steps=(0,))
    found, _ = tc.steps_from_uvfits(uvf)
    steps, sums, counts, ant1, ant2, length = found
    pol = 0
    mean = [sums[k, :, :, pol] / np.maximum(counts[k, :, :, pol], 1)
            for k in range(2)]
    has = [(counts[k, :, :, pol] > 0).astype(np.float32) for k in range(2)]
    z = tc.baseline_scores(mean[0], mean[1], has[0], has[1], length, CHAN_HZ)
    cross = tc.cross_power(mean[0], mean[1], has[0], has[1], CHAN_HZ)
    scores = tc.tile_scores(z, ant1, ant2)

    # one baseline with the bad tile, one between two normal tiles
    bad_b = int(np.nonzero((ant1 == 3) & (ant2 == COMB_TILE))[0][0])
    ok_b = int(np.nonzero((ant1 == 3) & (ant2 == 5))[0][0])

    n_chan = mean[0].shape[1]
    freq = (F0 + CHAN_HZ * (np.arange(n_chan) + 0.5)) / 1e6
    period = n_chan * CHAN_HZ / tc.COARSE_HZ
    bin_ns = 1e9 / (n_chan * CHAN_HZ)
    delay = np.arange(cross.shape[1]) * bin_ns
    hw, gap, ref_n = tc.HALF_WIDTH, tc.HALF_WIDTH + 2, 4

    fig, ax = plt.subplots(3, 2, figsize=(13, 13), constrained_layout=True)

    # 1. the steps and the two means
    a = ax[0, 0]
    width = max(3, int(round(tc.COARSE_HZ / CHAN_HZ)) + 1)
    ev = mean[0][bad_b]
    smooth = tc._running_mean(ev, has[0][bad_b], width)
    a.plot(freq, ev.real, color=GREY, lw=0.8, label='even-step mean (real part)')
    a.plot(freq, smooth.real, color='k', lw=1.5,
           label='running mean over ~1 coarse channel (the smooth sky)')
    a.set_title('Steps 1-2: average even and odd time steps,\n'
                'then take out the smooth sky')
    a.set_xlabel('frequency (MHz)')
    a.set_ylabel('visibility (arb.)')
    a.legend(loc='upper right', fontsize=8)

    a = ax[0, 1]
    res = (ev - smooth) * has[0][bad_b]
    od = mean[1][bad_b]
    res_o = (od - tc._running_mean(od, has[1][bad_b], width)) \
        * has[1][bad_b]
    a.plot(freq, res.real, color=BAD, lw=0.8, label='even residual')
    a.plot(freq, res_o.real, color=GOOD, lw=0.8, alpha=0.8,
           label='odd residual')
    a.set_title('What is left: noise (different in each mean)\n'
                'plus any comb (identical in both)')
    a.set_xlabel('frequency (MHz)')
    a.set_ylabel('residual (arb.)')
    a.legend(loc='upper right', fontsize=8)

    # 2. cross power, baseline with the bad tile and a normal baseline
    for a, b, col, name in ((ax[1, 0], bad_b, BAD,
                             'baseline with bad tile'),
                            (ax[1, 1], ok_b, GOOD,
                             'normal baseline')):
        a.plot(delay, cross[b], color=col, lw=0.9)
        for n in range(1, 8):
            cen = n * period
            used = n in tc.COMB_ORDERS
            if cen + gap + ref_n + 1 >= len(delay):
                continue
            lo, hi = (cen - hw - 0.5) * bin_ns, (cen + hw + 0.5) * bin_ns
            a.axvspan(lo, hi, color=col if used else GREY,
                      alpha=0.25 if used else 0.12, lw=0)
            for s in (-1, 1):
                r0 = cen + s * (gap + (0 if s > 0 else ref_n)) + (0.5 if s > 0 else -0.5)
                a.axvspan(r0 * bin_ns, (r0 + ref_n) * bin_ns, color='k',
                          alpha=0.07, lw=0)
        m = 1
        while (m + 0.5) * period + gap + ref_n + 1 < len(delay):
            cen = (m + 0.5) * period
            if cen * bin_ns > 1500.0:
                a.axvspan((cen - hw - 0.5) * bin_ns,
                          (cen + hw + 0.5) * bin_ns, color=NULL, alpha=0.3,
                          lw=0)
            m += 1
        a.set_title('Step 3: cross power vs delay, ' + name
                    + ' (z_b = %.1f)' % z[b])
        a.set_xlabel('delay (ns)')
        a.set_ylabel('even x odd cross power')
        a.set_xlim(0, 6500)
        a.set_ylim(*(np.percentile(cross[b], [0.5, 100]) * [1.3, 1.1]))
        a.axhline(0, color='k', lw=0.4)
    ax[1, 0].text(0.99, 0.97,
                  'coloured bands: comb delays n x 781.25 ns\n'
                  'orange bands: half-way delays (the null)\n'
                  'grey strips: neighbouring bins subtracted',
                  transform=ax[1, 0].transAxes, ha='right', va='top',
                  fontsize=8)

    # 3. per baseline and per tile
    a = ax[2, 0]
    on_bad = (ant1 == COMB_TILE) | (ant2 == COMB_TILE)
    bins = np.linspace(np.nanmin(z), np.nanmax(z), 40)
    a.hist(z[~on_bad], bins=bins, color=GOOD, alpha=0.8,
           label='baselines of normal tiles (%d)' % (~on_bad).sum())
    a.hist(z[on_bad], bins=bins, color=BAD, alpha=0.8,
           label='baselines of the bad tile (%d)' % on_bad.sum())
    a.set_title('Step 3 for every baseline: z_b')
    a.set_xlabel('z_b (comb cross power in units of the null scatter)')
    a.set_ylabel('baselines')
    a.legend(fontsize=8)

    a = ax[2, 1]
    tiles = sorted(scores)
    med = [scores[t][0] for t in tiles]
    a.bar(tiles, med, color=[BAD if t == COMB_TILE else GOOD for t in tiles])
    a.axhline(tc.Z_THRESHOLD, color='k', ls='--', lw=1)
    a.text(tiles[0], tc.Z_THRESHOLD, ' listed above %.0f' % tc.Z_THRESHOLD,
           va='bottom', fontsize=8)
    a.set_title("Step 4: a tile's score is the median z_b over its baselines")
    a.set_xlabel('tile')
    a.set_ylabel('tile score')

    fig.suptitle('mwa_qa.tile_comb on synthetic data: smooth sky + noise on '
                 'every baseline, a comb at n x 781.25 ns on tile %d'
                 % COMB_TILE, fontsize=12)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print('wrote', args.out, 'z_b bad %.1f, normal %.2f; tile %d score %.1f, '
          'max other %.2f' % (z[bad_b], z[ok_b], COMB_TILE,
                              scores[COMB_TILE][0],
                              max(s[0] for t, s in scores.items()
                                  if t != COMB_TILE)))


if __name__ == '__main__':
    sys.exit(main())
