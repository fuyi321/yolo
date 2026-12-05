import unittest
from select_calibration import sample

class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(image="/ds/train/{}_{}.jpg".format(gt,i), split="train", gt_ng=str(gt))
                     for gt in (0,1) for i in range(4)]
    def test_balanced_and_deterministic(self):
        a = sample(self.rows, 6, 0)
        self.assertEqual(a, sample(list(reversed(self.rows)), 6, 0))
        self.assertEqual(len(set(a)), 6)
        self.assertEqual(sum(path.rsplit("/",1)[1].startswith("1_") for path in a), 3)
    def test_reject_non_train(self):
        self.rows[0]["split"] = "test"
        with self.assertRaises(ValueError):
            sample(self.rows, 6)
    def test_no_resampling_to_make_up_shortfall(self):
        with self.assertRaises(ValueError):
            sample(self.rows, 10)
