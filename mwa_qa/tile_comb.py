"""
Find tiles that add a coarse-channel-periodic comb to their cross-correlations.

Symptom (EoR1, 2025-09-24, tiles HexS25 to HexS28): the delay spectrum of every
baseline that includes the tile has lines at n x 781.25 ns (n x 1 / 1.28 MHz),
beyond where the sky can be. In a power spectrum they are horizontal ridges at
multiples of 781 ns, flat in k_perp, and no calibration, flagging or gridding
step creates or removes them, so the tiles have to be found in the prep data.
The autocorrelations the rest of prepvis_metrics looks at do not show it.

The test, per polarisation:

1. use every time step that has data. The signal is steady, so more steps only
   average the noise down: a comb a tenth of the thermal noise per sample is
   found with 8 steps, one a fiftieth with all 58 of a two minute observation.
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

On 13 observations from 12 nights normal tiles score 0.2 to 0.5, whether 8 or
all steps are used; the four tiles above scored 10 to 33.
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
# most time steps to use (None: every one with data), and how many leading
# steps are looked through for ones with data (None: all)
N_STEPS = None
SCAN_STEPS = None


def _running_mean(x, ok, width):
    """running mean along the last axis over the samples where ok"""
    num = uniform_filter1d(x * ok, width, axis=-1, mode='constant')
    den = uniform_filter1d(ok.astype(np.float32), width, axis=-1,
                           mode='constant')
    return num / np.maximum(den, 1e-6)


def cross_power(even, odd, ok_even, ok_odd, chan_hz):
    """
    Cross power of the sky-subtracted even and odd means against delay, for
    delays from zero up to half the delay range: (nbl, nchan // 2) real.
    """
    n_chan = even.shape[1]
    width = max(3, int(round(COARSE_HZ / chan_hz)) + 1)
    resid = [(v - _running_mean(v, ok, width)) * ok
             for v, ok in ((even, ok_even), (odd, ok_odd))]
    tap = blackmanharris(n_chan)
    f_even = np.fft.fft(resid[0] * tap, axis=1)
    f_odd = np.fft.fft(resid[1] * tap, axis=1)
    return (f_even * f_odd.conj()).real[:, :n_chan // 2]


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
    cross = cross_power(even, odd, ok_even, ok_odd, chan_hz)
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
    The time steps worth using: those with data, in time order. A step is worth
    using if more than a fifth of it and more than half of the best step is
    unflagged. Returns an even number of them, at most n_steps (None: all).
    """
    fracs = np.asarray(valid_fraction, dtype=float)
    if len(fracs) == 0:
        return []
    good = [int(t) for t, f in enumerate(fracs)
            if f > 0.2 and f > 0.5 * fracs.max()]
    if n_steps is not None:
        good = good[:n_steps]
    return good[:len(good) - len(good) % 2]


def find_comb_tiles(sums, counts, ant1, ant2, length_m, chan_hz,
                    orders=COMB_ORDERS, half_width=HALF_WIDTH,
                    margin_ns=MARGIN_NS, min_baselines=MIN_BASELINES,
                    z_threshold=Z_THRESHOLD, min_frac=MIN_FRAC):
    """
    - sums : (2, nbl, nchan, npol) complex, the sum of the even steps and of
      the odd steps of the unflagged samples, over the baselines to test
    - counts : same shape, how many samples went into each sum
    - ant1, ant2 : (nbl,) antenna numbers of each baseline
    - length_m : (nbl,) baseline lengths in metres
    - chan_hz : fine channel width

    Returns ({pol index: {antenna number: (score, share above 2, nbl)}},
    {pol index: antenna numbers listed}).
    """
    scores = {}
    listed = {}
    for pol in range(sums.shape[-1]):
        means = [sums[k, :, :, pol] / np.maximum(counts[k, :, :, pol], 1)
                 for k in range(2)]
        has = [(counts[k, :, :, pol] > 0).astype(np.float32)
               for k in range(2)]
        z = baseline_scores(means[0], means[1], has[0], has[1], length_m,
                            chan_hz, orders, half_width, margin_ns)
        scores[pol] = tile_scores(z, ant1, ant2, min_baselines)
        listed[pol] = sorted(
            t for t, (zt, frac, _) in scores[pol].items()
            if zt is not None and zt > z_threshold and frac > min_frac)
    return scores, listed


def steps_from_uvfits(uvf, n_steps=N_STEPS, scan=SCAN_STEPS, pols=(0, 1),
                      max_baseline_m=MAX_BASELINE_M):
    """
    Sum the even and the odd time steps that have data, from a
    read_uvfits.UVfits, which holds the whole data array in memory, so this
    reads nothing more. One step at a time, so it needs no more memory than
    the sums.

    Returns ((steps, sums, counts, ant1, ant2, length_m), 'ok'), or
    (None, reason) if there are not enough steps with data. The arrays are
    for the cross-correlations shorter than max_baseline_m that every chosen
    step has, as find_comb_tiles takes them.
    """
    times = np.asarray(uvf.unique_times)
    if scan is not None:
        times = times[:scan]
    shape = (len(uvf.time_array), uvf.Nchan, uvf.Npols)
    weights = np.asarray(uvf.weights_array).reshape(shape)
    pols = list(pols)
    rows = [np.nonzero(uvf.time_array == t)[0] for t in times]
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
        fracs.append(float(np.mean(w[..., pols] > 0)))
    steps = select_steps(fracs, n_steps)
    if len(steps) < 4:
        return None, 'only %d time steps with data in %d' % (
            len(steps), len(times))
    # baselines in common to the chosen steps, in a fixed order
    bl = np.asarray(uvf.baseline_array)
    common = None
    for t in steps:
        ids = bl[rows[t]]
        common = ids if common is None else np.intersect1d(common, ids)

    def ordered(t):
        r = rows[t][np.argsort(bl[rows[t]])]
        return r[np.isin(bl[r], common)]

    first = ordered(steps[0])
    ant1 = np.asarray(uvf.ant_1_array)[first]
    ant2 = np.asarray(uvf.ant_2_array)[first]
    length = np.linalg.norm(np.asarray(uvf.uvw_array)[first, :2], axis=1)
    sel = (ant1 != ant2) & (length < max_baseline_m)
    data = np.asarray(uvf.data_array).reshape(shape)
    sums = np.zeros((2, int(sel.sum()), uvf.Nchan, len(pols)), np.complex64)
    counts = np.zeros(sums.shape, np.float32)
    for k, t in enumerate(steps):
        r = ordered(t)[sel]
        v = data[r][..., pols]
        o = (weights[r][..., pols] > 0) & np.isfinite(v)
        sums[k % 2] += np.where(o, v, 0)
        counts[k % 2] += o
    return (steps, sums, counts, ant1[sel], ant2[sel], length[sel]), 'ok'
