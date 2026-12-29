import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/inductive"))
import mayer  # noqa: E402
import interface_mixture as joint  # noqa: E402
from importance_b2 import mixture  # noqa: E402
from generator_test import connectivity, diagnostic  # noqa: E402
from relax_lattice import neighbors, relax, strains  # noqa: E402
from relaxed_data import features  # noqa: E402
from relaxed_eval import compare  # noqa: E402
from seeded_mc import measure, pose  # noqa: E402
from thermo_data import (  # noqa: E402
    assembly_counts,
    auxiliary_entries,
    cluster_weights,
    recipe_weights,
)


class MayerTest(unittest.TestCase):
    def test_pinned_growth_requires_contact_and_registration(self):
        seed = dict(
            poses=[pose(np.zeros(3), np.eye(3))],
            edges=[],
            sites=[dict(**pose(np.array([3.8, 0, 0]), np.eye(3)), neighbors=[0])],
        )

        def observe(distance, angle):
            mobile = pose(
                np.array([distance, 0, 0]),
                Rotation.from_euler("z", angle, degrees=True).as_matrix(),
            )
            frame = dict(sweep=1, poses=seed["poses"] + [mobile])
            return measure(frame, seed, np.zeros((1, 3)), np.array([1.7]), True)

        self.assertEqual(observe(3.8, 10)["matches"], [(1, 0)])
        self.assertEqual(observe(3.8, 45)["attached"], 1)
        self.assertFalse(observe(3.8, 45)["matches"])
        self.assertFalse(observe(4.1, 0)["matches"])

    def test_released_contact_is_invariant_to_whole_seed_motion(self):
        x = np.array([3.8, 0.0, 0.0])
        seed = dict(
            poses=[pose(np.zeros(3), np.eye(3)), pose(x, np.eye(3))], edges=[(0, 1)]
        )
        r = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        frame = dict(sweep=10, poses=[pose(x, r), pose(x + r @ x, r)])
        self.assertEqual(
            measure(frame, seed, np.zeros((1, 3)), np.array([1.7]), False)["retained"],
            1,
        )
        frame["poses"][1] = pose(x + r @ x, np.eye(3))
        self.assertEqual(
            measure(frame, seed, np.zeros((1, 3)), np.array([1.7]), False)["retained"],
            0,
        )

    def test_relaxed_features_use_both_arms_and_reject_overlaps(self):
        import gemmi

        def crystal(side):
            return features(
                gemmi.find_spacegroup_by_name("P 1"),
                np.eye(3) * side,
                np.zeros(3),
                np.zeros((1, 3)),
                np.array([1.7]),
                [("ALA", 1, "CA")],
            )

        counts, angles, patches, ops = crystal(3.8)
        self.assertEqual(len(set(ops)), 6)
        self.assertEqual(patches.shape, (15, 8))
        self.assertEqual(np.count_nonzero(angles == 0), 3)
        np.testing.assert_array_equal(counts.sum(1), np.ones(6))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            crystal(3.3)
        with self.assertRaisesRegex(ValueError, "disconnected"):
            crystal(4.1)

    def test_extent_matching_excludes_unsupported_bins(self):
        native = np.array([[1, 0], [0, 16]])
        other = np.array([[1, 0], [0, 1], [0, 2]])
        metrics = compare(native, other, np.tile([1.0, 0.0], 6))
        self.assertAlmostEqual(metrics["supported"], 0.5)
        self.assertAlmostEqual(metrics["matched_auc"], 0.75)
        self.assertAlmostEqual(metrics["localization_volume"], 1 / 3)

    def test_strain_basis_preserves_space_group(self):
        import gemmi

        for name, gamma, dimension in [
            ("P 1", 90, 6),
            ("C 1 2 1", 90, 4),
            ("P 21 21 21", 90, 3),
            ("P 31", 120, 2),
            ("P 21 3", 90, 1),
        ]:
            group = gemmi.find_spacegroup_by_name(name)
            cell = np.array(gemmi.UnitCell(30, 30, 30, 90, 90, gamma).orth.mat)
            basis = strains(group, cell)
            self.assertEqual(len(basis), dimension)
            for op in group.operations():
                r = cell @ (np.array(op.rot) / op.DEN) @ np.linalg.inv(cell)
                np.testing.assert_allclose(basis @ r, r @ basis, atol=1e-12)

    def test_relax_preserves_connected_translations_without_clashes(self):
        import gemmi

        group = gemmi.find_spacegroup_by_name("P 1")
        cell = np.diag([3.8, 3.7, 3.7])
        x = np.array([[-0.3, 0.0, 0.0], [0.3, 0.0, 0.0]])
        radii = np.full(2, 1.7)

        def connected(ops):
            return connectivity(ops, 1)[1]

        y, relaxed, info = relax(group, cell, x, radii, connected)
        self.assertGreater(info["volume_ratio"], 1)
        np.testing.assert_allclose(np.linalg.norm(y[1] - y[0]), 0.6)
        edges = list(neighbors(group, relaxed, y.mean(0), y - y.mean(0), radii))
        self.assertTrue(connected([g for g, _, _ in edges]))
        self.assertGreater(min(gap.min() for _, _, gap in edges), 0)
        self.assertIsNone(relax(group, np.diag([3.8, 3.7, 8.0]), x, radii, connected))

    def test_screw_generators_and_missing_orbits(self):
        import gemmi

        ops = list(gemmi.find_spacegroup_by_name("P 21 21 21").operations())
        self.assertEqual(connectivity(ops[1:2], 4), (1, False))
        self.assertEqual(connectivity([ops[1].inverse(), ops[2]], 4), (3, True))
        translations = [gemmi.Op(s) for s in ("x+1,y,z", "x,y+1,z", "x,y,z+1")]
        self.assertEqual(connectivity(translations, 4), (3, False))
        self.assertEqual(connectivity(translations, 1), (3, True))

    def test_index_and_tied_connectivity_thresholds(self):
        import gemmi

        ops = [gemmi.Op(s) for s in ("x+2,y,z", "x,y+1,z", "x,y,z+1", "x+1,y,z")]
        self.assertEqual(connectivity(ops[:2], 1), (2, False))
        self.assertEqual(connectivity(ops[:3], 1), (3, False))
        result = diagnostic(ops, 1, {"ordered": [4, 3, 2, -1], "tied": [1] * 4})
        self.assertEqual(result["ordered"]["thresholds"], [4, 3, 2, -1])
        self.assertEqual(result["random"]["steps"], [1, 2 + 1 / 6, 3.5, 3.75])
        self.assertEqual(result["tied"]["steps"], result["random"]["steps"])
        self.assertEqual(diagnostic([], 1, {})["random"]["steps"], [None] * 4)

    def test_single_recipe_panel_excludes_test_families_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "data/v1/cif"
            cache.mkdir(parents=True)
            (root / "pdbforms").mkdir()
            rows = [
                dict(id=pid, protein=protein, c30=group, cls=cls, n_chain=1, res=1.8)
                for pid, protein, group, cls in [
                    ("A", "a", "train", "salt"),
                    ("B", "b", "test", "polymer"),
                    ("C", "b", "other", "salt"),
                    ("D", "d", "test", "polymer"),
                    ("E", "e", "other", "organic"),
                    ("F", "f", "train", "polymer"),
                ]
            ]
            for row in rows:
                (cache / f"{row['id']}.cif.gz").touch()
            (root / "pdbforms/table.json").write_text(json.dumps(rows))
            paired = {r["id"]: r for r in rows[:2]}
            self.assertEqual(set(auxiliary_entries(root, paired, {"test"})), {"F"})

    def test_single_recipe_does_not_reduce_structure_weight(self):
        weights = recipe_weights(["a", "a", "b"], np.array([2, 1, 1]))
        np.testing.assert_allclose(weights, [0.125, 0.125, 0.25, 0.5])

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

    def test_importance_mass_matches_replicated_contacts(self):
        counts = np.array([[1, 0], [0, 10], [2, 3]])
        multiplicity = np.array([3, 1, 2])
        cond = np.ones(5)
        repeated = counts.repeat(multiplicity, axis=0)
        for tied in (False, True):
            weighted, direct = joint.bank_data(
                [(cond, counts, 40, [], multiplicity * 2), (cond, repeated, 20, [])],
                extent_only=tied,
            )
            self.assertAlmostEqual(weighted[2], direct[2])
            np.testing.assert_allclose(weighted[4], direct[4])
            np.testing.assert_allclose(
                weighted[1].toarray(), joint.basis(counts, tied).toarray()
            )

    def test_pooled_mixture_gradient_with_frozen_negatives(self):
        rng = np.random.default_rng(12)
        counts = rng.integers(1, 8, size=(50, 3))
        cond = rng.normal(size=(2, 5))
        data = joint.rank_data(
            (cond, np.array([0, 0, 1, 1]), np.array([1, -1, -1, 1]), counts[:4])
        )
        w = rng.normal(size=90) * 0.1
        banks = joint.mine_banks(
            w,
            joint.bank_data(
                [(cond[0], counts, 400, counts[:2], rng.random(len(counts)))]
            ),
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
