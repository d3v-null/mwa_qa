"""
Synthetic checks of tile_comb.py and of how PrepvisMetrics uses it. No data
files are needed: a stand-in for read_uvfits.UVfits holds an array in memory,
with a smooth sky, thermal noise and (optionally) a comb at n x 781.25 ns added
to every baseline of one tile.
"""
from collections import OrderedDict
import json
import os
import tempfile
import unittest

import numpy as np

from mwa_qa import json_utils as ju
from mwa_qa import tile_comb
from mwa_qa.prepvis_metrics import PrepvisMetrics

N_ANT = 24
N_CHAN = 768
CHAN_HZ = 40e3
F0 = 167.04e6
COMB_TILE = 9


class FakeUVfits(object):
    """the attributes of read_uvfits.UVfits that tile_comb and
    PrepvisMetrics._run_comb read"""

    def __init__(self, comb_tile=None, amp=0.0, noise=1.0, n_steps=12,
                 flagged_steps=(0,), seed=1):
        rng = np.random.default_rng(seed)
        a1, a2 = np.triu_indices(N_ANT)
        nbl = len(a1)
        freq = F0 + CHAN_HZ * (np.arange(N_CHAN) + 0.5)
        pos = rng.uniform(-40, 40, size=(N_ANT, 2))
        src = rng.uniform(-0.3, 0.3, size=(5, 2))
        flux = rng.uniform(5, 50, size=5)
        n_rows = nbl * n_steps
        data = np.zeros((n_rows, 1, 1, N_CHAN, 4), dtype=np.complex64)
        weights = np.zeros((n_rows, 1, 1, N_CHAN, 4), dtype=np.float32)
        b = pos[a2] - pos[a1]
        self.time_array = np.repeat(2460942.5 + np.arange(n_steps) * 2 / 86400,
                                    nbl)
        self.unique_times = np.unique(self.time_array)
        self.ant_1_array = np.tile(a1, n_steps)
        self.ant_2_array = np.tile(a2, n_steps)
        self.baseline_array = 256 * (self.ant_1_array + 1) \
            + self.ant_2_array + 1
        self.uvw_array = np.zeros((n_rows, 3))
        self.uvw_array[:, :2] = np.tile(b, (n_steps, 1))
        for t in range(n_steps):
            sl = slice(t * nbl, (t + 1) * nbl)
            for pol in range(2):
                vis = np.zeros((nbl, N_CHAN), complex)
                for s, f in zip(src, flux):
                    vis += f * np.exp(2j * np.pi * np.outer(
                        (b @ s) / 3e8, freq))
                vis += noise * (rng.standard_normal(vis.shape)
                                + 1j * rng.standard_normal(vis.shape))
                if comb_tile is not None:
                    hit = (a1 == comb_tile) | (a2 == comb_tile)
                    for n in (2, 3, 4):
                        vis[hit] += amp * np.exp(2j * np.pi * (freq - F0) * (
                            n * 781.25e-9 - 20e-9))
                data[sl, 0, 0, :, pol] = vis
                weights[sl, 0, 0, :, pol] = 0.0 if t in flagged_steps else 1.0
        self.data_array = data
        self.weights_array = weights
        self.Nchan = N_CHAN
        self.Npols = 4
        self.channel_width = CHAN_HZ


def prepvis_with(uvf, bad_ants=()):
    """a PrepvisMetrics that has only what _run_comb needs"""
    vis = PrepvisMetrics.__new__(PrepvisMetrics)
    vis.uvf = uvf
    vis.metrics = OrderedDict()
    vis.metrics['ANNUMBERS'] = np.arange(N_ANT)
    for p in ('XX', 'YY'):
        vis.metrics[p] = OrderedDict(BAD_ANTS=list(bad_ants))
    vis._flag_reasons = {'XX': {}, 'YY': {}}
    return vis


class TestSelectSteps(unittest.TestCase):
    def test_skips_flagged_steps(self):
        steps = tile_comb.select_steps([0, 0.9, 0.9, 0.05, 0.9, 0.9, 0.9, 0.9,
                                        0.9, 0.9, 0.9], n_steps=8)
        self.assertEqual(steps, [1, 2, 4, 5, 6, 7, 8, 9])

    def test_even_number(self):
        steps = tile_comb.select_steps([0, 0.9, 0.9, 0.9, 0.9, 0.9], n_steps=8)
        self.assertEqual(steps, [1, 2, 3, 4])

    def test_default_uses_every_step_with_data(self):
        steps = tile_comb.select_steps([0] + [0.9] * 20)
        self.assertEqual(steps, list(range(1, 21)))

    def test_nothing(self):
        self.assertEqual(tile_comb.select_steps([]), [])
        self.assertEqual(tile_comb.select_steps([0, 0, 0]), [])


class TestStepsFromUvfits(unittest.TestCase):
    def test_sums(self):
        found, status = tile_comb.steps_from_uvfits(FakeUVfits())
        self.assertEqual(status, 'ok')
        steps, sums, counts, ant1, ant2, length = found
        # 12 steps, the first flagged, and an even number of the rest
        self.assertEqual(steps, list(range(1, 11)))
        n_cross = N_ANT * (N_ANT - 1) // 2
        self.assertEqual(sums.shape, (2, n_cross, N_CHAN, 2))
        self.assertEqual(counts.shape, sums.shape)
        # 5 even and 5 odd steps, every sample unflagged
        self.assertTrue((counts == 5).all())
        self.assertTrue((ant1 != ant2).all())
        self.assertEqual(len(length), n_cross)

    def test_limit_on_steps(self):
        found, _ = tile_comb.steps_from_uvfits(FakeUVfits(), n_steps=4)
        self.assertEqual(found[0], [1, 2, 3, 4])
        self.assertTrue((found[2] == 2).all())

    def test_long_baselines_are_left_out(self):
        found, _ = tile_comb.steps_from_uvfits(FakeUVfits(),
                                               max_baseline_m=30.0)
        self.assertTrue((found[5] < 30.0).all())
        self.assertLess(len(found[5]), N_ANT * (N_ANT - 1) // 2)

    def test_not_enough_steps(self):
        found, status = tile_comb.steps_from_uvfits(
            FakeUVfits(flagged_steps=range(12)))
        self.assertIsNone(found)
        self.assertIn('only 0 time steps', status)


class TestFindCombTiles(unittest.TestCase):
    def run_comb(self, n_steps=None, **kwargs):
        found, _ = tile_comb.steps_from_uvfits(FakeUVfits(**kwargs),
                                               n_steps=n_steps)
        steps, sums, counts, ant1, ant2, length = found
        return tile_comb.find_comb_tiles(sums, counts, ant1, ant2, length,
                                         CHAN_HZ)

    def test_finds_the_tile(self):
        scores, listed = self.run_comb(comb_tile=COMB_TILE, amp=1.5)
        for pol in (0, 1):
            self.assertEqual(listed[pol], [COMB_TILE])
            others = [s[0] for t, s in scores[pol].items() if t != COMB_TILE]
            self.assertGreater(scores[pol][COMB_TILE][0], 3 * max(others))

    def test_weak_comb(self):
        # about a tenth of the noise per sample is still found
        _, listed = self.run_comb(comb_tile=COMB_TILE, amp=0.15)
        self.assertEqual(listed[0], [COMB_TILE])

    def test_more_steps_find_a_weaker_comb(self):
        # the same comb in the same noise: 4 steps cannot see it, every step can
        _, few = self.run_comb(n_steps=4, comb_tile=COMB_TILE, amp=0.09)
        _, many = self.run_comb(comb_tile=COMB_TILE, amp=0.09)
        self.assertEqual(few[0], [])
        self.assertEqual(many[0], [COMB_TILE])

    def test_clean_data_flags_nothing(self):
        scores, listed = self.run_comb()
        self.assertEqual(listed, {0: [], 1: []})
        self.assertLess(max(s[0] for s in scores[0].values()), 2.0)

    def test_a_good_tile_next_to_a_bad_one(self):
        # the partner of the bad tile has one affected baseline in 23
        scores, _ = self.run_comb(comb_tile=COMB_TILE, amp=1.5)
        self.assertLess(scores[0][COMB_TILE + 1][0], 2.0)

    def test_few_baselines_is_not_scored(self):
        scores = tile_comb.tile_scores(
            np.array([1.0, 2.0]), np.array([0, 0]), np.array([1, 2]))
        self.assertEqual(scores[0], (None, None, 2))


class TestRunComb(unittest.TestCase):
    def test_flags_the_tile_with_a_reason(self):
        vis = prepvis_with(FakeUVfits(comb_tile=COMB_TILE, amp=1.5),
                           bad_ants=[3])
        vis._run_comb(tile_comb.Z_THRESHOLD, tile_comb.MIN_FRAC)
        comb = vis.metrics['TILE_COMB']
        self.assertEqual(comb['STATUS'], 'ok')
        self.assertEqual(comb['COMB_ANTS'], [COMB_TILE])
        self.assertEqual(len(comb['TILES']), N_ANT)
        for p in ('XX', 'YY'):
            self.assertEqual(vis.metrics[p]['BAD_ANTS'], [3, COMB_TILE])
            reason, detail = vis._flag_reasons[p][COMB_TILE]
            self.assertEqual(reason, 'tile_comb')
            self.assertIn('baselines above 2', detail)
            self.assertGreater(comb['MAX_TILE_Z'][p], 10)

    def test_does_not_overwrite_an_earlier_reason(self):
        vis = prepvis_with(FakeUVfits(comb_tile=COMB_TILE, amp=1.5),
                           bad_ants=[COMB_TILE])
        vis._flag_reasons['XX'][COMB_TILE] = ('mod_zscore', 'x')
        vis._run_comb(tile_comb.Z_THRESHOLD, tile_comb.MIN_FRAC)
        self.assertEqual(vis._flag_reasons['XX'][COMB_TILE][0], 'mod_zscore')
        self.assertEqual(vis.metrics['XX']['BAD_ANTS'], [COMB_TILE])

    def test_clean_obs_changes_nothing(self):
        vis = prepvis_with(FakeUVfits(), bad_ants=[3])
        vis._run_comb(tile_comb.Z_THRESHOLD, tile_comb.MIN_FRAC)
        self.assertEqual(vis.metrics['TILE_COMB']['COMB_ANTS'], [])
        self.assertEqual(vis.metrics['XX']['BAD_ANTS'], [3])
        self.assertEqual(vis._flag_reasons, {'XX': {}, 'YY': {}})

    def test_no_data_says_why(self):
        vis = prepvis_with(FakeUVfits(flagged_steps=range(12)))
        vis._run_comb(tile_comb.Z_THRESHOLD, tile_comb.MIN_FRAC)
        self.assertIn('only 0 time steps', vis.metrics['TILE_COMB']['STATUS'])
        self.assertEqual(vis.metrics['TILE_COMB']['COMB_ANTS'], [])

    def test_an_error_does_not_stop_the_run(self):
        uvf = FakeUVfits()
        uvf.weights_array = None
        vis = prepvis_with(uvf)
        vis._run_comb(tile_comb.Z_THRESHOLD, tile_comb.MIN_FRAC)
        self.assertTrue(vis.metrics['TILE_COMB']['STATUS'].startswith('error'))

    def test_metrics_are_json(self):
        vis = prepvis_with(FakeUVfits(comb_tile=COMB_TILE, amp=1.5))
        vis._run_comb(tile_comb.Z_THRESHOLD, tile_comb.MIN_FRAC)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'metrics.json')
            ju.write_metrics(vis.metrics, path)
            with open(path) as f:
                back = json.load(f)
        self.assertEqual(back['TILE_COMB']['COMB_ANTS'], [COMB_TILE])


if __name__ == '__main__':
    unittest.main()
