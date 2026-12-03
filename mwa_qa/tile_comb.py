"""
Find tiles that add a coarse-channel-periodic comb to their cross-correlations.

Symptom (EoR1, 2025-09-24, tiles HexS25 to HexS28): the delay spectrum of every
baseline that includes the tile has lines at n x 781.25 ns (n x 1 / 1.28 MHz),
beyond where the sky can be. In a power spectrum they are horizontal ridges at
multiples of 781 ns, flat in k_perp, and no calibration, flagging or gridding
step creates or removes them, so the tiles have to be found in the prep data.
The autocorrelations the rest of prepvis_metrics looks at do not show it.

The test, per polarisation:

1. use a few time steps that have data (the signal is steady, so the first few
   are enough).
2. for each baseline shorter than max_baseline_m, remove the smooth sky with a
   running mean over about one coarse channel and form the cross power of the
   mean of the even steps with the mean of the odd steps. Thermal noise is
   independent in the two means, so it does not bias the result; only
   something that repeats from step to step survives.
3. at each comb delay n x (1.28 MHz)^-1 (only those beyond the baseline's
   horizon) sum the cross power over +-half_width delay bins and subtract the
   neighbouring bins. The same sum at the delays half way between the lines
   gives the null scatter of that baseline, so the score z_b is in units of
   that scatter.
4. a tile's score is the median z_b over all baselines that include it. A tile
   that injects the comb raises all of its baselines; one bad partner raises
   only one of a good tile's baselines, which the median ignores.

On 13 observations from 12 nights normal tiles score 0.2 to 0.5; the four tiles
above scored 10 to 25.
"""
from collections import OrderedDict

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal.windows import blackmanharris

c = 299_792_458
COARSE_HZ = 1_280_000
COMB_ORDERS = (2, 3, 4, 5, 6)
# half width, in delay bins, of the window summed around each comb line. Lines
# sit a little before the multiple of 781.25 ns (about 20 ns on HexS25-28)
HALF_WIDTH = 3
# a comb line has to be this far beyond the baseline's horizon (ns)
MARGIN_NS = 300.0
MAX_BASELINE_M = 300.0
MIN_BASELINES = 20
# tile score above which a tile is listed, and the share of its baselines that
# must have a score above 2
Z_THRESHOLD = 3.0
MIN_FRAC = 0.5
# time steps used (even), and how many leading steps are looked through for
# ones with data
N_STEPS = 8
SCAN_STEPS = 60


def _running_mean(x, ok, width):
    """running mean along the last axis over the samples where ok"""
    num = uniform_filter1d(x * ok, width, axis=-1, mode='constant')
    den = uniform_filter1d(ok.astype(np.float32), width, axis=-1,
                           mode='constant')
    return num / np.maximum(den, 1e-6)


def baseline_scores(even, odd, ok_even, ok_odd, length_m, chan_hz,
                    orders=COMB_ORDERS, half_width=HALF_WIDTH,
                    margin_ns=MARGIN_NS):
    """
    z_b for each baseline: the comb cross power in units of the scatter at the
    delays between the lines.

    - even, odd : (nbl, nchan) complex means of the even and of the odd steps
    - ok_even, ok_odd : (nbl, nchan) 1 where the mean has data
    - length_m : (nbl,) baseline lengths
    """
    n_bl, n_chan = even.shape
    width = max(3, int(round(COARSE_HZ / chan_hz)) + 1)
    resid = [(v - _running_mean(v, ok, width)) * ok
             for v, ok in ((even, ok_even), (odd, ok_odd))]
    tap = blackmanharris(n_chan)
    f_even = np.fft.fft(resid[0] * tap, axis=1)
    f_odd = np.fft.fft(resid[1] * tap, axis=1)
    cross = (f_even * f_odd.conj()).real[:, :n_chan // 2]
    # comb spacing in delay bins, and the delay of one bin
    period = n_chan * chan_hz / COARSE_HZ
    bin_ns = 1e9 / (n_chan * chan_hz)
    horizon_ns = length_m / c * 1e9
    # reference bins stay clear of the neighbouring comb lines, half a period
    # away
    ref_gap = half_width + 2
    ref_n = 4
    top = n_chan // 2 - (ref_gap + ref_n + 2)

    def excess(centre):
        """window sum minus the same number of neighbouring bins"""
        cen = int(round(centre))
        win = cross[:, cen - half_width:cen + half_width + 1].sum(axis=1)
        ref = np.concatenate(
            [cross[:, cen - ref_gap - ref_n:cen - ref_gap],
             cross[:, cen + ref_gap + 1:cen + ref_gap + 1 + ref_n]], axis=1)
        return win - ref.mean(axis=1) * (2 * half_width + 1)

    comb = np.zeros(n_bl)
    used = np.zeros(n_bl)
    for n in orders:
        centre = n * period
        if centre > top or centre < half_width + ref_gap + ref_n + 1:
            continue
        allowed = n * bin_ns * period > horizon_ns + margin_ns
        comb += np.where(allowed, excess(centre), 0.0)
        used += allowed
    null = []
    m = 1
    while True:
        centre = (m + 0.5) * period
        if centre > top:
            break
        # beyond where the foreground tail matters for the shortest baselines
        if centre * bin_ns > 1500.0:
            null.append(excess(centre))
        m += 1
    if len(null) < 2:
        return np.full(n_bl, np.nan)
    scatter = np.stack(null, axis=1).std(axis=1, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        z = comb / (scatter * np.sqrt(np.maximum(used, 1)))
    z[(used == 0) | (scatter <= 0) | ~np.isfinite(z)] = np.nan
    return z


def tile_scores(z, ant1, ant2, min_baselines=MIN_BASELINES):
    """
    median z_b and the share of z_b above 2 over the baselines of each tile.
    Returns {antenna number: (median, share, number of baselines)}, with None
    for the first two where the tile has too few baselines to score.
    """
    out = OrderedDict()
    for tile in np.unique(np.concatenate([ant1, ant2])):
        vals = z[((ant1 == tile) | (ant2 == tile)) & np.isfinite(z)]
        if len(vals) >= min_baselines:
            out[int(tile)] = (float(np.median(vals)),
                              float(np.mean(vals > 2.0)), int(len(vals)))
        else:
            out[int(tile)] = (None, None, int(len(vals)))
    return out


def select_steps(valid_fraction, n_steps=N_STEPS):
    """
    The leading time steps worth using: those with data, in time order. A step
    is worth using if more than a fifth of it and more than half of the best
    step is unflagged. Returns an even number of them, at most n_steps.
    """
    fracs = np.asarray(valid_fraction, dtype=float)
    if len(fracs) == 0:
        return []
    good = [int(t) for t, f in enumerate(fracs)
            if f > 0.2 and f > 0.5 * fracs.max()]
    good = good[:n_steps - n_steps % 2]
    return good[:len(good) - len(good) % 2]


def find_comb_tiles(vis, ok, ant1, ant2, length_m, chan_hz,
                    max_baseline_m=MAX_BASELINE_M, orders=COMB_ORDERS,
                    half_width=HALF_WIDTH, margin_ns=MARGIN_NS,
                    min_baselines=MIN_BASELINES, z_threshold=Z_THRESHOLD,
                    min_frac=MIN_FRAC):
    """
    - vis : (nsteps, nbl, nchan, npol) complex, the steps to use, nsteps even
    - ok : same shape, True where the sample is unflagged
    - ant1, ant2 : (nbl,) antenna numbers of each baseline
    - length_m : (nbl,) baseline lengths in metres
    - chan_hz : fine channel width

    Returns {pol index: {antenna number: (score, share above 2, nbl)}}, and
    the antenna numbers listed for each pol, as a tuple.
    """
    sel = (ant1 != ant2) & (length_m < max_baseline_m)
    scores = {}
    listed = {}
    for pol in range(vis.shape[-1]):
        sums = []
        counts = []
        for parity in range(2):
            # step by step: indexing with a mask and an integer at once would
            # move the mask's axis to the front
            v = vis[parity::2][:, sel][..., pol]
            o = ok[parity::2][:, sel][..., pol]
            n = o.sum(axis=0)
            sums.append(np.where(o, v, 0).sum(axis=0) / np.maximum(n, 1))
            counts.append((n > 0).astype(np.float32))
        z = baseline_scores(sums[0], sums[1], counts[0], counts[1],
                            length_m[sel], chan_hz, orders, half_width,
                            margin_ns)
        scores[pol] = tile_scores(z, ant1[sel], ant2[sel], min_baselines)
        listed[pol] = sorted(
            t for t, (zt, frac, _) in scores[pol].items()
            if zt is not None and zt > z_threshold and frac > min_frac)
    return scores, listed


def steps_from_uvfits(uvf, n_steps=N_STEPS, scan=SCAN_STEPS, pols=(0, 1)):
    """
    Pick the steps to use from a read_uvfits.UVfits, which holds the whole data
    array in memory, so this reads nothing more.

    Returns ((steps, vis, ok, ant1, ant2, length_m), 'ok'), or (None, reason)
    if there are not enough steps with data. vis and ok are (nsteps, nbl,
    nchan, npol) over the baselines every chosen step has.
    """
    times = np.asarray(uvf.unique_times)
    scan = min(scan, len(times))
    n_rows = len(uvf.time_array)
    shape = (n_rows, uvf.Nchan, uvf.Npols)
    weights = np.asarray(uvf.weights_array).reshape(shape)
    rows = [np.nonzero(uvf.time_array == times[t])[0] for t in range(scan)]
    full = max(len(r) for r in rows)
    fracs = []
    for r in rows:
        # a step with far fewer baselines than the rest, such as the partial
        # last step of a truncated file, would cut down the baselines every
        # step has in common
        if len(r) < 0.9 * full:
            fracs.append(0.0)
            continue
        w = weights[r[::max(1, len(r) // 256)]]
        fracs.append(float(np.mean(w[..., list(pols)] > 0)))
    steps = select_steps(fracs, n_steps)
    if len(steps) < 4:
        return None, 'only %d time steps with data in the first %d' % (
            len(steps), scan)
    # baselines in common to the chosen steps, in a fixed order
    bl = np.asarray(uvf.baseline_array)
    common = None
    for t in steps:
        ids = bl[rows[t]]
        common = ids if common is None else np.intersect1d(common, ids)
    data = np.asarray(uvf.data_array).reshape(shape)
    vis = []
    ok = []
    for t in steps:
        order = np.argsort(bl[rows[t]])
        r = rows[t][order]
        r = r[np.isin(bl[r], common)]
        v = data[r][..., list(pols)]
        vis.append(v)
        ok.append((weights[r][..., list(pols)] > 0) & np.isfinite(v))
    first = rows[steps[0]]
    first = first[np.argsort(bl[first])]
    first = first[np.isin(bl[first], common)]
    ant1 = np.asarray(uvf.ant_1_array)[first]
    ant2 = np.asarray(uvf.ant_2_array)[first]
    length = np.linalg.norm(np.asarray(uvf.uvw_array)[first, :2], axis=1)
    return (steps, np.stack(vis), np.stack(ok), ant1, ant2, length), 'ok'
