import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/inductive"))
import mayer  # noqa: E402
import interface_mixture as joint  # noqa: E402
from importance_b2 import mixture  # noqa: E402
from thermo_data import assembly_counts, cluster_weights  # noqa: E402


class MayerTest(unittest.TestCase):
    def test_polymer_copies_not_ligands_determine_assembly_size(self):
        import gemmi
        from types import SimpleNamespace as Record

        st = Record(
            entities=[Record(entity_type=gemmi.EntityType.Polymer, subchains=["A"])],
            assemblies=[
                Record(generators=[Record(subchains=["A", "B"], operators=range(n))])
                for n in (1, 2)
            ],
        )
        self.assertEqual(assembly_counts(st), [1, 2])

    def test_duplicate_cluster_does_not_change_virial_or_junction_fit(self):
        rng = np.random.default_rng(17)
        counts = rng.integers(1, 5, size=(40, 3))
        cond = rng.normal(size=(2, 5))
        data = joint.rank_data((cond, np.array([0, 1]), np.array([1, -1]), counts[:2]))
        banks = [(c, counts, 500, counts[:2]) for c in cond]
        w = rng.normal(size=90) * 0.1
        features = np.zeros((3, 3, 10))
        features[:, :, 0] = 1
        examples = [
            mayer.wedge_moments(
                features,
                np.array([True, False, False]),
                np.ones(3),
                features[:, 0],
                np.ones(3) / 3,
                base,
            )
            for base in (1.0, 5.0)
        ]

        def objectives(ids):
            b = joint.bank_data([banks[i] for i in ids], groups=ids)
            return (
                joint.loss(w, data, np.full(2, 0.5), joint.mine_banks(w, b), True),
                mayer.wedge_loss(
                    np.zeros(10), [examples[i] for i in ids], cluster_weights(ids)
                ),
            )

        for original, repeated in zip(
            objectives([0, 1]), objectives([0, 0, 0, 1]), strict=True
        ):
            self.assertAlmostEqual(original[0], repeated[0])
            np.testing.assert_allclose(original[1], repeated[1], atol=1e-12)

    def test_joint_contacts_distinguish_partner_and_shared_atom(self):
        ids = np.array([0, 1])
        shell = np.zeros(2, dtype=int)
        opposite = joint.histogram(ids, ids, ids, ids[::-1], shell, 2)
        like = joint.histogram(ids, ids, ids, ids, shell, 2)
        self.assertFalse(np.array_equal(opposite, like))
        shared = joint.histogram(ids, ids * 0, ids, ids * 0, shell, 2)
        swapped = joint.histogram(ids * 0, ids, ids * 0, ids, shell, 2)
        np.testing.assert_array_equal(shared, swapped)
        self.assertEqual(shared[1::2].sum(), 2)
        self.assertEqual(opposite[1::2].sum(), 0)

    def test_neutral_background_and_tied_extent_control(self):
        counts = np.array([[1, 0], [1, 2], [2, 2], [12, 20]])
        x = joint.basis(counts)
        tied = joint.basis(counts, True)
        a = np.array([-0.9, 0.0, 2.0, -0.5, 3.0, 4.0])
        np.testing.assert_allclose(x @ a.repeat(2), tied @ a)
        np.testing.assert_allclose(1 + x @ a.repeat(2), [0.55, 1.0, 2.6, 1 + 128 / 33])

    def test_pooled_mixture_gradient_with_frozen_negatives(self):
        rng = np.random.default_rng(12)
        counts = rng.integers(1, 8, size=(50, 3))
        cond = rng.normal(size=(2, 5))
        data = joint.rank_data(
            (cond, np.array([0, 0, 1, 1]), np.array([1, -1, -1, 1]), counts[:4])
        )
        w = rng.normal(size=90) * 0.1
        banks = joint.mine_banks(
            w, joint.bank_data([(cond[0], counts, 400, counts[:2])])
        )

        def loss(v):
            return joint.loss(v, data, np.array([0.5, 0.5]), banks, True, 0.001)

        d = rng.normal(size=w.shape)
        numerical = (loss(w + 1e-6 * d)[0] - loss(w - 1e-6 * d)[0]) / 2e-6
        self.assertAlmostEqual(numerical, loss(w)[1] @ d)

    def test_mixed_stratum_uses_second_pool_and_hard_core(self):
        bank = dict(
            counts=np.array([[10, 1], [5, 2]]),
            pair_counts=np.array([[1, 1], [0, 2], [2, 0]]),
            triangle_indices=np.array([[-1, -1, -2], [-1, 1, -1], [0, 2, 1]]),
        )
        first, tensor = mayer.moments(bank)
        coeff = np.array([2.0, 3.0])
        b2, b3, grad = mayer.polynomial(first, tensor, coeff)
        self.assertAlmostEqual(b2, 0)
        self.assertAlmostEqual(b3, -4 / 3 * (2 * 0.4 * 6 + 0.04 * 5 * 4 * 6))
        for i, h in enumerate(np.eye(2) * 1e-5):
            plus, minus = [
                mayer.polynomial(first, tensor, coeff + d)[1] for d in (h, -h)
            ]
            self.assertAlmostEqual(grad[i], (plus - minus) / 2e-5)

    def test_closed_triangle_includes_all_three_centers(self):
        features = np.array(
            [[[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]]
        )
        _, _, base, linear, tensor = mayer.wedge_moments(
            features,
            np.array([True, False]),
            np.array([2.0, 3.0]),
            None,
            np.array([0.5, 0.5]),
            0.0,
        )
        u = np.array([1.5, 0.25])
        self.assertAlmostEqual(
            base + linear @ u + mayer.cubic(tensor, u)[0],
            2 * (1.5 * 0.25**2 - 1) + 3 * (0.25 - 1),
        )

    def test_overlapping_pose_caps_preserve_uniform_volume(self):
        # Duplicate centers must contribute twice to the mixture density.
        _, _, q = mixture(
            np.random.default_rng(1),
            50000,
            2.0,
            0.5,
            1.5,
            np.zeros((2, 3)),
            Rotation.identity(2),
            width=1.0,
            angle=2.0,
        )
        self.assertAlmostEqual(np.mean(1 / q) / (4 * np.pi * 8 / 3), 1.0, delta=0.02)
