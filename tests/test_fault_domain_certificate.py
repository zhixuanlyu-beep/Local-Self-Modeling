import unittest

from local_self_modeling.fault_domain_certificate import FaultDomainModel, enumerate_small


class FaultDomainCertificateTests(unittest.TestCase):
    def test_fanout_does_not_provide_recovery(self):
        model = FaultDomainModel(((0,) * 4,), ((1,) * 4,),
                                 (frozenset(), frozenset({0, 1, 2}), frozenset({3})))
        self.assertEqual(model.capabilities(range(4)), (True, False))
        self.assertEqual(model.decide((1, 1, 1, 0)), "abstain")
        self.assertEqual(model.decide((1, 1, 1, 1)), "success")
        self.assertEqual(model.decide((0, 0, 0, 0)), "failure")
        self.assertEqual(model.minimum_margin(recover=False), 1)
        self.assertEqual(model.minimum_margin(recover=True), 0)

    def test_independent_domain_then_erasure(self):
        model = FaultDomainModel(((0,) * 5,), ((1,) * 5,),
                                 (frozenset(), frozenset({0, 1, 2}), frozenset({3}), frozenset({4})))
        self.assertEqual(model.capabilities(range(5)), (True, True))
        self.assertEqual(model.decide((1, 1, 1, 0, 0)), "failure")
        self.assertEqual(model.decide((1, 1, 1, 0, 1)), "success")
        self.assertEqual(model.decide((1, 1, 1, 0, None)), "abstain")
        self.assertEqual(model.capabilities(range(4)), (True, False))
        self.assertEqual(model.minimum_margin(recover=False), 2)
        self.assertEqual(model.minimum_margin(recover=True), 1)

    def test_distinct_proxies_and_healthy_overlap(self):
        model = FaultDomainModel(((0, 0, 0), (1, 1, 0)), ((1, 1, 0),),
                                 (frozenset(),))
        self.assertEqual(model.capabilities(range(3)), (False, False))
        self.assertEqual(model.decide((1, 1, 0)), "abstain")
        self.assertEqual(model.decide((0, 1, 1)), "abstain")
        self.assertEqual(model.decide((0, 0, 0)), "failure")

    def test_exhaustive_direct_oracle(self):
        self.assertEqual(enumerate_small(), {
            "visibility_family_checks": 1060, "certifies_without_recovering": 99,
            "heterogeneous_support_checks": 7200,
        })

    def test_rejects_invalid_model_and_tape(self):
        with self.assertRaises(ValueError):
            FaultDomainModel(((0,),), ((1,),), (frozenset({0}),))
        model = FaultDomainModel(((0,),), ((1,),), (frozenset(),))
        with self.assertRaises(ValueError):
            model.capabilities(range(2))
        with self.assertRaises(ValueError):
            model.decide((2,))
