import unittest

import numpy as np

from retrain_lstm import FEATURES, HORIZON, SEQUENCE_LEN, make_sequences


class SequenceTests(unittest.TestCase):
    def test_shape_and_rising_labels(self):
        n = SEQUENCE_LEN + HORIZON + 3
        close = np.arange(n, dtype=np.float32)
        features = np.repeat(close[:, None], len(FEATURES), axis=1)
        x, y = make_sequences(features, close)
        self.assertEqual(x.shape, (4, SEQUENCE_LEN, len(FEATURES)))
        np.testing.assert_array_equal(y, np.ones(4))
        np.testing.assert_array_equal(x[0], features[:SEQUENCE_LEN])

    def test_target_starts_at_last_observed_close(self):
        close = np.full(SEQUENCE_LEN + HORIZON + 1, 100.0)
        close[SEQUENCE_LEN - 1] = 10
        close[-1] = 90
        features = np.repeat(close[:, None], len(FEATURES), axis=1)
        _, y = make_sequences(features, close)
        np.testing.assert_array_equal(y, [1, 0])

    def test_short_partition_has_no_examples(self):
        close = np.zeros(SEQUENCE_LEN + HORIZON - 1)
        x, y = make_sequences(np.zeros((len(close), len(FEATURES))), close)
        self.assertEqual(x.shape, (0, SEQUENCE_LEN, len(FEATURES)))
        self.assertEqual(y.shape, (0,))
