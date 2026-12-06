import unittest
import numpy as np
from retrain_lstm import make_sequences, SEQUENCE_LEN, HORIZON, FEATURES


class SequenceTests(unittest.TestCase):
    def test_shape_and_rising_labels(self):
        n = SEQUENCE_LEN + HORIZON + 3
        close = np.arange(n, dtype=np.float32)
        features = np.repeat(close[:, None], len(FEATURES), axis=1)
        x, y = make_sequences(features, close)
        self.assertEqual(x.shape, (3, SEQUENCE_LEN, len(FEATURES)))
        np.testing.assert_array_equal(y, np.ones(3))
        np.testing.assert_array_equal(x[0], features[:SEQUENCE_LEN])

    def test_falling_labels(self):
        n = SEQUENCE_LEN + HORIZON + 3
        close = -np.arange(n, dtype=np.float32)
        features = np.repeat(close[:, None], len(FEATURES), axis=1)
        _, y = make_sequences(features, close)
        np.testing.assert_array_equal(y, np.zeros(3))


if __name__ == "__main__":
    unittest.main()
