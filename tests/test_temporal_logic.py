import unittest
import numpy as np

from temporal_logic import ema_update, stabilizer_step


class EMAUpdateTests(unittest.TestCase):
    def test_first_inference_initializes_from_current_probabilities(self):
        current = np.array([0.2, 0.8], dtype=np.float32)
        updated = ema_update(None, current, 0.65)
        np.testing.assert_allclose(updated, current, atol=1e-7)
        self.assertAlmostEqual(float(updated.sum()), 1.0, places=6)

    def test_subsequent_update_uses_standard_ema_formula(self):
        previous = np.array([0.2, 0.8], dtype=np.float32)
        current = np.array([0.6, 0.4], dtype=np.float32)
        updated = ema_update(previous, current, 0.65)
        np.testing.assert_allclose(updated, [0.46, 0.54], atol=1e-6)
        self.assertAlmostEqual(float(updated.sum()), 1.0, places=6)

    def test_alpha_one_returns_current_vector(self):
        previous = np.array([0.2, 0.8], dtype=np.float32)
        current = np.array([0.7, 0.3], dtype=np.float32)
        np.testing.assert_allclose(ema_update(previous, current, 1.0), current, atol=1e-7)

    def test_invalid_alpha_fails_loudly(self):
        with self.assertRaises(ValueError):
            ema_update(None, np.array([0.5, 0.5]), 1.1)


class StabilizerTests(unittest.TestCase):
    def test_first_label_is_accepted_immediately(self):
        self.assertEqual(stabilizer_step(None, None, 0, "neutral", 3, True), ("neutral", None, 0))

    def test_switch_requires_three_new_inference_events(self):
        state = ("neutral", None, 0)
        state = stabilizer_step(*state, "happy", 3, True)
        self.assertEqual(state, ("neutral", "happy", 1))
        state = stabilizer_step(*state, "happy", 3, True)
        self.assertEqual(state, ("neutral", "happy", 2))
        state = stabilizer_step(*state, "happy", 3, True)
        self.assertEqual(state, ("happy", None, 0))

    def test_carried_forward_frame_does_not_increment_counter(self):
        state = ("neutral", "happy", 1)
        repeated_frame_state = stabilizer_step(*state, "happy", 3, False)
        self.assertEqual(repeated_frame_state, state)
        state = stabilizer_step(*repeated_frame_state, "happy", 3, True)
        self.assertEqual(state, ("neutral", "happy", 2))

    def test_candidate_change_restarts_consecutive_count(self):
        state = ("neutral", "happy", 2)
        state = stabilizer_step(*state, "sad", 3, True)
        self.assertEqual(state, ("neutral", "sad", 1))

    def test_return_to_current_stable_label_resets_candidate(self):
        state = ("neutral", "happy", 2)
        state = stabilizer_step(*state, "neutral", 3, True)
        self.assertEqual(state, ("neutral", None, 0))

    def test_missing_candidate_does_not_update_state(self):
        state = ("neutral", "happy", 2)
        self.assertEqual(stabilizer_step(*state, "…", 3, True), state)


if __name__ == "__main__":
    unittest.main(verbosity=2)
