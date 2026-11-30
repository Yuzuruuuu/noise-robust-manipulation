import unittest
import numpy as np
from experiments.robotwin.scripts.i_statistics import paired_statistics


class IStatistics(unittest.TestCase):
    conditions = ['clean'] + [f'noise{n}' for n in range(8)]

    def test_joint_scene_resampling_and_sign(self):
        outcome = np.zeros((20, 9))
        outcome[:10] = 1  # Perfectly correlated conditions within each scene.
        data = {'I': outcome, 'H': np.zeros_like(outcome), 'B': outcome.copy()}
        result = paired_statistics(data, self.conditions)
        self.assertEqual(result['noise_macro']['I_minus_H']['pp'], 50)
        self.assertEqual(result['noise_macro']['I_minus_B']['paired_95_pp'], [0, 0])
        self.assertEqual(result['comparison'][1]['I_minus_H']['paired_95_pp'],
                         result['noise_macro']['I_minus_H']['paired_95_pp'])
        self.assertEqual(result, paired_statistics(data, self.conditions))

    def test_clean_not_in_noise_macro_and_failure_denominator(self):
        values = {name: np.zeros((20, 9)) for name in ('I', 'H', 'B')}
        values['I'][:, 0] = 1
        result = paired_statistics(values, self.conditions)
        self.assertEqual(result['noise_macro']['I'], 0)
        self.assertAlmostEqual(result['all_conditions_macro']['I'], 1/9)
        self.assertEqual(result['comparison'][1]['I']['successes'], 0)
        self.assertEqual(result['comparison'][1]['episodes_each'], 20)
        self.assertGreater(result['comparison'][1]['I']['wilson_95'][1], 0)

    def test_reject_missing_or_nonbinary(self):
        values = {name: np.zeros((20, 9)) for name in ('I', 'H', 'B')}
        values['H'][0, 0] = np.nan
        with self.assertRaises(ValueError): paired_statistics(values, self.conditions)
        values['H'] = np.zeros((19, 9))
        with self.assertRaises(ValueError): paired_statistics(values, self.conditions)
        del values['H']
        with self.assertRaises(ValueError): paired_statistics(values, self.conditions)


if __name__ == '__main__':
    unittest.main()
