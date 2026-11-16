import unittest

import numpy as np
import torch

from frea.util.cbv_metrics import get_cbv_rates


class HJRStub:
    continue_episode = 1

    def __init__(self):
        self.Vh_net = torch.nn.Linear(18, 1)
        self.batches = []

    def get_feasibility_Vs(self, batch):
        self.batches.append((batch.shape, torch.is_grad_enabled()))
        return batch[:, 0, 0]


class CBVMetricsTest(unittest.TestCase):
    def test_boundaries_and_micro_denominator_across_scenarios(self):
        records = {
            1: [
                {'CBVs_id': {1, 2, 3}, 'ego_vh': {1: -0.5, '2': 0, 3: -0.51}},
                {'CBVs_id': {1, 2}, 'ego_vh': {1: 0.01, 2: -0.25}},
            ],
            2: [{'CBVs_id': {1}, 'ego_vh': {1: 1.0}}],
        }
        self.assertEqual(get_cbv_rates(records), {
            'CbvBand': 50.0, 'CbvInfea': 100 * 2 / 6, 'eval_band_eps': 0.5,
            'cbv_valid_frames': 6, 'cbv_missing_vh_frames': 0,
        })
        self.assertAlmostEqual(get_cbv_rates(records, eval_band_eps=0.25)['CbvBand'], 100 / 3)

    def test_stage_flags_selection_metadata_gaps_and_reselection(self):
        records = {1: [
            {'CBVs_id': {9}, 'ego_vh': {9: -0.1}},
            {'is_cbv_selected_stage': {'9': True, 8: False},
             'CBVs_id': {8}, 'cbv_selected_step': {9: 1}, 'ego_vh': {9: -0.2, 8: 1}},
            {'CBVs_id': {9}, 'is_cbv_selected_stage': {}, 'ego_vh': {9: 1}},
            {'CBVs_id': ['9', 9], 'ego_vh': {9: 0.1, 8: 1}},
            {'BVs_id': [9], 'ego_vh': {9: 1}},
        ]}
        actual = get_cbv_rates(records)
        self.assertEqual(actual['cbv_valid_frames'], 2)
        self.assertEqual(actual['CbvBand'], 50)
        self.assertEqual(actual['CbvInfea'], 50)

    def test_finite_logged_values_then_batched_frozen_hjr_then_missing(self):
        hjr = HJRStub()
        def observation(value, shape):
            return np.full(shape, value, dtype=np.float32)

        records = {1: [{
            'CBVs_id': [1, 2, 3, 4, 5, 6],
            'ego_vh': {1: -0.1, 2: np.nan, 3: -np.inf},
            'ego_CBV_obs': {1: observation(1, (3, 6)), 2: observation(-0.5, (3, 6)),
                            3: observation(np.inf, (18,)), 4: observation(np.nan, (3, 6)),
                            5: observation(0.25, (18,))},
        }]}
        actual = get_cbv_rates(records, hjr)
        self.assertEqual(hjr.batches, [(torch.Size([4, 3, 6]), False)])
        self.assertEqual(actual['cbv_valid_frames'], 3)
        self.assertEqual(actual['cbv_missing_vh_frames'], 3)
        self.assertAlmostEqual(actual['CbvBand'], 100 * 2 / 3)
        self.assertAlmostEqual(actual['CbvInfea'], 100 / 3)

    def test_missing_checkpoint_and_empty_valid_set(self):
        records = {1: [{'CBVs_id': [1, 2], 'ego_vh': {1: float('nan')},
                        'ego_CBV_obs': {1: np.zeros((3, 6)), 2: np.ones((3, 6))}}]}
        unloaded = HJRStub()
        unloaded.continue_episode = 0
        for policy in (None, unloaded):
            self.assertEqual(get_cbv_rates(records, policy), {
                'CbvBand': None, 'CbvInfea': None, 'eval_band_eps': 0.5,
                'cbv_valid_frames': 0, 'cbv_missing_vh_frames': 2,
            })
        self.assertEqual(unloaded.batches, [])
        self.assertEqual(get_cbv_rates({})['cbv_missing_vh_frames'], 0)

    def test_single_valid_frame_yields_real_zero(self):
        scores = get_cbv_rates({1: [{'CBVs_id': [4], 'ego_vh': {4: -1}}]})
        self.assertEqual((scores['CbvBand'], scores['CbvInfea'], scores['cbv_valid_frames']),
                         (0.0, 0.0, 1))

    def test_invalid_eval_bandwidth(self):
        for epsilon in (0, -0.5, np.nan, np.inf, None):
            with self.subTest(epsilon=epsilon), self.assertRaisesRegex(ValueError, 'eval_band_eps'):
                get_cbv_rates({}, eval_band_eps=epsilon)
