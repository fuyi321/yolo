import unittest
from enterprise_thresholds import Example, counts, metrics, optimize

class EnterpriseTests(unittest.TestCase):
    def test_threshold_equality_and_wilson(self):
        c = counts([Example("a", True, (.25,)), Example("b", False, (.1,))], (.25,))
        self.assertEqual(c, (1, 0, 0, 1))
        m = metrics(c)
        self.assertEqual(m["NG_in_pred_OK"], 0)
        self.assertGreater(m["NG_in_pred_OK_hi"], 0)

    def test_empty_denominator_is_undefined(self):
        self.assertIsNone(metrics((1, 0, 1, 0))["NG_in_pred_OK"])

    def test_no_feasible_threshold(self):
        val = [Example("ng", True, (.3,)), Example("ok", False, (.3,))]
        methods = optimize(val, 1, .005, (.2, .4))
        self.assertFalse(methods["uniform"][1])

    def test_fit_val_only(self):
        val = [Example("val_ok", False, (.13, .1)), Example("val_ng", True, (.6, .3))]
        methods = optimize(val, 2, .005, (.1, .2, .5))
        best, ok = methods["per_class"]
        self.assertTrue(ok)
        self.assertEqual(counts(val, best), (1, 0, 0, 1))
        test = [Example("test_ok", False, (.9, .9)), Example("test_ng", True, (.01, .01))]
        self.assertEqual(counts(test, best), (0, 1, 1, 0))
