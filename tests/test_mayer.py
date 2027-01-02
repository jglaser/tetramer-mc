import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/inductive"))
import mayer  # noqa: E402
import site_loss  # noqa: E402
import repeat_site  # noqa: E402
import quenched  # noqa: E402
import aeolotopic  # noqa: E402
from gp_order import network  # noqa: E402
from gp_tail import persistence  # noqa: E402
from packing_selection import fragment  # noqa: E402
import collective_selection as collective  # noqa: E402
import basin_competition as competition  # noqa: E402
import replica_entropy as replica  # noqa: E402
import reselection  # noqa: E402
import cycle_selection as cycles  # noqa: E402
import cycle_replication as replication  # noqa: E402
import contact_response as response  # noqa: E402
import phase_screen as phase  # noqa: E402
import phase_competition as competition_phase  # noqa: E402
import phase_free_energy as thermo  # noqa: E402
import field_exchange as exchange  # noqa: E402
import field_crossing as crossing  # noqa: E402
from solubility_screen import saturation  # noqa: E402
from solid_validation import integrate_low  # noqa: E402
import fragment_attachment as attachment  # noqa: E402
import phase_site  # noqa: E402
from crossing_summary import low_table  # noqa: E402
from thermal_selection import cells, free_energy, parameters, perturbations  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402
from nucleus_screen import registered_components  # noqa: E402
from field_assembly import complete_faces, extensions, seed_poses, terrace  # noqa: E402
from terrace_feed import refresh  # noqa: E402
import solvent_repeat  # noqa: E402
import loop_response  # noqa: E402
import joint_site  # noqa: E402
import negative_factorial as negatives  # noqa: E402
from factorial_eval import paired_summary  # noqa: E402
from virial import virials  # noqa: E402
from site_eval import contrasts  # noqa: E402
import interface_mixture as joint  # noqa: E402
from importance_b2 import mixture, well_moment  # noqa: E402
from generator_test import connectivity, diagnostic  # noqa: E402
from relax_lattice import neighbors, relax, strains  # noqa: E402
from relaxed_data import features  # noqa: E402
from relaxed_eval import compare  # noqa: E402
from seeded_mc import measure, pose  # noqa: E402
from site_free_energy import summarize  # noqa: E402
import stability_analysis as stability  # noqa: E402
from thermo_data import (  # noqa: E402
    assembly_counts,
    auxiliary_entries,
    cluster_weights,
    recipe_weights,
)


class MayerTest(unittest.TestCase):
    def test_layer_completion_and_restart_have_distinct_coordination(self):
        cell = dict(poses=[dict(position=[1, 2, 3], orientation=[1, 0, 0, 0])])
        xyz = np.array([p["position"] for p in attachment.lattice(cell)]) / [2, 4, 6]
        for n in attachment.SIZES:
            before = np.abs(xyz[: n - 1] - xyz[n - 1]).sum(1)
            after = np.abs(xyz[:n] - xyz[n]).sum(1)
            self.assertEqual((before == 1).sum(), min(3, int(np.log2(n))))
            self.assertEqual((after == 1).sum(), 1)

    def test_aggregate_control_avoids_removing_articulation_site(self):
        edges = [(0, 1), (1, 2), (2, 0), (0, 3), (0, 4)]
        self.assertIn(attachment.removable(5, edges), (1, 2))

    def test_resampled_site_uses_independent_block_masses(self):
        unit = 1 / (8 * 6.02214076e-10)
        rows = [{"K": k * unit} for k in (0.5, 0.5, 1.5, 1.5)]
        stats = phase_site.estimate(rows, True)
        self.assertAlmostEqual(stats["attachment"], 0)
        self.assertAlmostEqual(stats["peak_block"], 0.375)
        self.assertAlmostEqual(stats["half_gap"], np.log(3))
        self.assertNotIn("ess", stats)

    def test_attachment_averages_mass_before_log_and_flags_dominant_draw(self):
        blocks = [
            dict(K=k / attachment.RHO, ess=1, max_share=1, degree=3, samples=1)
            for k in (0.01, 0.01, 0.01, 7.97)
        ]
        result = attachment.estimate(blocks)
        self.assertAlmostEqual(result["gap"], -np.log(2))
        self.assertFalse(result["passes_screen"])

    def test_attachment_evidence_bound_includes_rejected_draws(self):
        for x in [np.array([0, 0, 3, 3.0]), np.array([0, 0, 1, 5.0])]:
            block = dict(
                K=x.mean() / attachment.RHO, samples=len(x), ess=x.sum() ** 2 / (x @ x)
            )
            bets = 10.0 ** np.arange(-6, -0.9, 0.5)
            exact = np.mean([np.prod(1 - b + b * x) for b in bets])
            bound = np.exp(attachment.log_e_lower([block]))
            if x[-1] == x[-2]:
                self.assertAlmostEqual(bound, exact)
            else:
                self.assertLess(bound, exact)

    def test_low_release_includes_zero_tail_and_preserves_drift(self):
        h = np.array([1.0, 2.0]) / crossing.LOW[:, None]
        expected = -(1 + np.log(crossing.LOW[-1] / crossing.LOW[0]))
        np.testing.assert_allclose(integrate_low(h), [expected, 2 * expected])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            integrate_low(h[:-1])

    def test_dilute_saturation_replaces_original_pressure_work(self):
        v, rho, delta = 2e5, 1e-9, 2
        g = np.log(rho) + (crossing.PRESSURE - rho) * v + 3 * delta
        result = saturation(g, v, delta, 4e6)
        self.assertAlmostEqual(result["rho"] / rho, 1)
        self.assertAlmostEqual(result["pair_load"], rho * 4e6 * np.exp(delta))
        with self.assertRaisesRegex(ValueError, "no dilute"):
            saturation(0, v, 0, 1)

    def test_pressure_changes_winner_and_invalidates_old_release(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "P").mkdir()
            rows = []
            for i, (volume, f) in enumerate([(4e6, -2), (1e6, -1)]):
                cell = dict(matrix=np.diag([volume, 1, 1]).tolist(), poses=[{}, {}])
                (out / "P" / f"cell-{i}.json").write_text(json.dumps(cell))
                rows.append(dict(pid="P", pack=i, ham="B1", g=[f], n=2))
            (out / "rank.jsonl").write_text("\n".join(map(json.dumps, rows)))
            self.assertAlmostEqual(
                crossing.solid_g(out, rows[1]), -1 + crossing.PRESSURE * 5e5
            )
            win = crossing.winners(SimpleNamespace(out=out))
            self.assertEqual(win["P", "B1"], 1)
            (out / "low.jsonl").write_text(json.dumps(rows[0]))
            with self.assertRaisesRegex(ValueError, "stale"):
                low_table(out, win)

    def test_bennett_two_state_free_energy(self):
        # State weights (1,1) become (1,3), so Z1/Z0=2.
        work = -np.log([1, 3])
        df, overlap = exchange.bar(work[[0, 0, 1, 1]], work[[0, 1, 1, 1]])
        self.assertAlmostEqual(df, -np.log(2))
        self.assertTrue(0 < overlap < 1)

    def test_exchange_arms_and_mixing_are_separate(self):
        x = np.zeros((12, 5, 7))
        x[:, :, 0] = np.arange(5)
        x[:, :, 2] = exchange.N * np.array([-2, -2, -2, 20, 20])
        x[:, :, 3] = exchange.N * np.array([10, 10, 3, 3, 3])
        report = exchange.summarize(x, 2)
        self.assertAlmostEqual(report["field1"]["bar"], -2)
        self.assertAlmostEqual(report["field2"]["bar"], 3)
        self.assertEqual(report["trips"], 0)
        x[5, 1, 0] = 0
        with self.assertRaises(ValueError):
            exchange.summarize(x, 2)

    def test_round_trip_requires_a_return(self):
        ids = np.array([[0, 1, 2], [1, 0, 2], [1, 2, 0], [1, 0, 2], [0, 1, 2]])
        self.assertEqual(exchange.trips(ids[:3]), 0)
        self.assertEqual(exchange.trips(ids), 1)
        self.assertEqual(exchange.trips(ids + 11), 1)

    def test_pinned_path_reverses_spring_sign_and_excludes_hold(self):
        schedule = exchange.pinned_schedule()
        frames = []
        for beta, k in zip(schedule["coupling"], schedule["springs"], strict=True):
            # Integral of H=1/(k+shift) is known in log spring coordinates.
            h = 1 / (k + thermo.SHIFT) if k else 1e6
            frames.append(dict(samples=[[h, 0, 0, 2 * beta]]))
        expected = 1 - np.log1p(thermo.KMAX / thermo.SHIFT)
        np.testing.assert_allclose(exchange.spring_paths(frames), [expected, expected])
        for frame in frames[len(frames) // 2 :]:
            frame["samples"][0][3] += 4
            frame["samples"][0][0] *= 2
        np.testing.assert_allclose(
            exchange.spring_paths(frames), [expected, 3 + 2 * expected]
        )

    def test_einstein_reference_integrates_normalized_rotations(self):
        from scipy.integrate import quad

        # At N=1 the sole position is free; only the orientation has a spring.
        scale = np.sqrt(thermo.KMAX) * thermo.LEVER
        rot = quad(
            lambda y: (
                2 * np.sin(y / (2 * scale)) ** 2 * np.exp(-(y**2) / 2) / (np.pi * scale)
            ),
            0,
            12,
            epsabs=1e-24,
        )[0]
        self.assertAlmostEqual(thermo.einstein(1, 40), -np.log(40 * rot))

    def test_pressure_reference_recovers_truncated_ideal_gas(self):
        from scipy.special import gammaincc

        p, lower = 0.4, 3
        z = gammaincc(np.arange(1, 7), p * lower) / p ** np.arange(6)
        self.assertAlmostEqual(
            thermo.hard_fluid(p, lower, z[2:] / z[1:-1]), -np.log(z[-1]) / 5
        )
        with self.assertRaises(ValueError):
            thermo.hard_fluid(p, lower, [0])

    def test_coupling_loop_excludes_endpoint_holds(self):
        nodes, weights = thermo.quadrature(4)
        energy = [0, *nodes**2, 9, 9, 9, *reversed(nodes**3), 0]
        frames = [dict(samples=[[e, 10, 1]], changes=0) for e in energy]
        up, down, loop, *_ = thermo.integrate(frames, weights)
        self.assertAlmostEqual(up, 1 / 3)
        self.assertAlmostEqual(down, 1 / 4)
        self.assertAlmostEqual(loop, 1 / 12)

    def test_energy_matched_contrast_pairs_before_estimating_uncertainty(self):
        seeds = [1, 2, 3]
        rows = []
        for seed in seeds:
            for start in ("slab", "aggregate"):
                for arm in (
                    "zero",
                    "1-1.0",
                    "2-1.0",
                    "match-1-1.0",
                    "match-2-1.0",
                    "equal-1-1.0",
                    "equal-2-1.0",
                    "equal-zero-1-1.0",
                    "equal-zero-2-1.0",
                ):
                    value = seed / 10
                    if arm == "1-1.0":
                        value += 0.25 if start == "slab" else 0.1
                    if arm == "equal-1-1.0":
                        value += 0.4
                    rows.append(
                        dict(start=start, seed=seed, arm=arm, retention=[1, value])
                    )
        stats = competition_phase.contrasts(rows, seeds)["1-1.0"]
        self.assertAlmostEqual(stats["within_start"]["mean"], 0.15)
        self.assertAlmostEqual(stats["equal_energy"]["mean"], -0.15)
        self.assertAlmostEqual(stats["equal_energy"]["half95"], 0)

    def test_widom_counts_failed_insertions_and_weights_by_volume(self):
        failed = dict(matrix=np.eye(3), poses=[{}], trials=2, costs=[])
        self.assertIsNone(phase.widom([failed])["mu"])
        success = dict(failed, matrix=np.diag([2, 2, 2]), costs=[np.log(2)])
        result = phase.widom([failed, success])
        self.assertAlmostEqual(result["mu"], np.log(2))
        self.assertAlmostEqual(result["ess"], 1)

    def test_repeated_contacts_across_tilted_boundary(self):
        h = np.array([[40, 8, 0], [0, 30, 0], [0, 0, 30]])
        cell = dict(matrix=h, inverse=np.linalg.inv(h))
        poses = [
            dict(position=x, orientation=[1, 0, 0, 0])
            for x in ([8, 25, 0], [0, 0, 0], [0, 5, 0])
        ]
        edges = [(0, 1), (1, 2)]
        self.assertEqual(network(poses, edges)["strict"]["largest"], 1)
        self.assertEqual(network(poses, edges, cell)["strict"]["largest"], 3)

    def test_calibrated_trace_matches_finite_difference_of_log_partition(self):
        # Two disjoint edges fluctuate together; the middle edge shares one site with each.
        particles = [[], [(0, 1, [0, 0, 1, 0]), (2, 3, [0, 0, 1, 0]), (1, 2, [1, 1])]]
        mu = np.array([0.5, 0.5])
        block = [(0.0, *response.moments(particles, mu))]
        mask = np.ones((response.L, response.L), dtype=bool)
        stats = response.response(*response.pool_moments([block]), mask, mu)

        def log_z(w):
            energy = (
                2 * np.dot(w, [3, 1]) / np.sqrt(10)
                + w[1]
                - 3 * np.log(np.exp(w).mean())
            )
            return np.logaddexp(0.0, energy)

        eps = 1e-3
        trace = (
            sum(log_z(d) + log_z(-d) - 2 * log_z(np.zeros(2)) for d in eps * np.eye(2))
            / eps**2
        )
        self.assertAlmostEqual(stats["net"], trace / (2 * replica.N), places=7)
        self.assertAlmostEqual(stats["within_repeat"], stats["within_disjoint"])
        self.assertGreater(stats["within_repeat"], 0)
        self.assertAlmostEqual(stats["other"], 0)
        z = np.array([[1.0, -1.0], [0.0, 0.0]])
        c = np.log(np.exp(z).mean(0))
        change = response.reweight([dict(log_z=0.0, incidence=particles)], z, {1.0: c})
        expected = (np.mean([log_z(w) for w in z.T]) - np.log(2)) / replica.N
        self.assertAlmostEqual(change[1.0]["change"], expected)

    def test_response_pools_blocks_before_measuring_between_basin_fluctuations(self):
        mu = np.zeros(2)
        empty = (0.0, *response.moments([[]], mu))
        occupied = (np.log(3), *response.moments([[(0, 1, [1, 1])]], mu))
        pooled = response.pool_moments([[empty], [occupied]])
        stats = response.response(*pooled, np.eye(response.L, dtype=bool), mu)
        self.assertAlmostEqual(stats["between"], 0)
        self.assertAlmostEqual(stats["within_same"], 0.75 * 0.25 / (2 * replica.N))

    def test_aligned_response_removes_permutation_noise_for_rigid_repeats(self):
        mu = np.zeros(1)
        frozen = [[(0, 1, [0, 0]), (2, 3, [0, 0])]]
        block = [(0.0, *response.moments(frozen, mu))]
        mask = np.ones((response.L, response.L), dtype=bool)
        stats = response.response(*response.pool_moments([block]), mask, mu)
        self.assertAlmostEqual(stats["variance"], 0)
        self.assertAlmostEqual(stats["aligned_repeat"], 0)
        self.assertAlmostEqual(stats["within_repeat"], 0)

    def test_cycle_replicates_do_not_overweight_frequently_sampled_proteins(self):
        summary = replication.combine([{"a": 2, "b": -1}, {"a": 4}])
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["mean"], 1)
        self.assertEqual(summary["se"], 2)
        self.assertNotIn("ci95", replication.combine([{"a": 2}, {"a": 4}]))

    def test_second_cycle_increment_uses_same_proteins_for_both_ranks(self):
        data = {
            "8": dict(
                ids=["a"],
                interaction=dict(by_protein=[[5]]),
                gain=dict(by_protein=[[0, 5]]),
            ),
            "9": dict(
                ids=["a"],
                interaction=dict(by_protein=[[2, 3]]),
                gain=dict(by_protein=[[0, 2, 3]]),
            ),
        }
        self.assertEqual(replication.endpoints(data)["second_increment"], {"a": 1})

    def test_induced_cycles_include_chords_and_exclude_disconnected_cuts(self):
        edges = [(i, i + 1) for i in range(8)] + [(0, 3), (4, 7)]
        cuts = list(cycles.connected_sets(edges, np.random.default_rng(14)))
        # Removing 3 or 4 disconnects the squares; removing 7 strands vertex 8.
        expected = [
            (len(edges) - sum(v in e for e in edges), sorted(set(range(9)) - {v}))
            for v in (0, 1, 2, 5, 6, 8)
        ]
        self.assertCountEqual(cuts, expected)
        self.assertEqual(cycles.loop_length(edges[:7] + [(0, 3)]), 4)

    def test_sibling_tree_must_break_the_cycle_and_stay_connected(self):
        poses = [pose(np.array([10 * i**2, 0, 0]), np.eye(3)) for i in range(9)]
        edges = [(i, i + 1) for i in range(7)] + [(4, 7)]
        self.assertIsNone(cycles.paired_tree(range(8), poses, edges))
        ids, _ = cycles.paired_tree(range(8), poses, edges + [(0, 8)])
        self.assertEqual(ids, [0, 1, 2, 3, 4, 6, 7, 8])

    def test_cycle_interaction_subtracts_generic_contact_and_tree_gains(self):
        z = np.zeros((1, 2, 2, 3, 3))
        z[:, 1, :, 1:] += 8
        z[:, :, 1, 1:] += 4
        z[:, 1, 1, 2] += 2
        result = cycles.contrast(z)
        np.testing.assert_allclose(result["gain"]["mean"], [0.5, 0.625])
        np.testing.assert_allclose(result["interaction"]["mean"], [0.125])

    def test_field_adapted_aggregate_discovery_reduces_crystal_advantage(self):
        z = np.zeros((1, 2, 3, reselection.SIZE))
        for field in (1, 2):
            z[:, 0, field, reselection.START + field :: 3] = np.log(4)
        contrast = reselection.discovery(z)["matched_minus_swapped"]
        self.assertAlmostEqual(contrast["mean"], np.log(4) / replica.N)
        gain = reselection.effects(z[..., reselection.START :])["gain"]
        self.assertAlmostEqual(gain["mean"], -np.log(2) / replica.N)
        control = reselection.source_control(z)
        self.assertAlmostEqual(control["matched"]["mean"], -np.log(2) / replica.N)
        self.assertAlmostEqual(control["swapped"]["mean"], 0)

    def test_reference_and_symmetric_replicas_have_different_high_overlap_costs(self):
        p = np.array([0.75, 0.25])
        stats = replica.replicas(1000 + np.log(p), np.eye(2))
        h = replica.N * replica.COUPLINGS
        expected = p[:, None] * np.exp(h)
        q = expected / (1 - p[:, None] + expected)
        np.testing.assert_allclose(stats["ref_q"], p @ q)
        np.testing.assert_allclose(stats["sym_q"], 5 * np.exp(h) / (3 + 5 * np.exp(h)))
        self.assertAlmostEqual(replica.N * stats["entropy"], -p @ np.log(p))
        self.assertAlmostEqual(replica.N * stats["renyi"], -np.log(5 / 8))
        self.assertAlmostEqual(stats["high_cost"], stats["entropy"])
        self.assertGreater(stats["entropy"], stats["renyi"])
        coarse = replica.replicas(np.log(p), np.array([[1.0, 0.75], [0.75, 1.0]]))
        self.assertAlmostEqual(coarse["high_cost"], 0.0)

    def test_quenched_entropy_is_not_entropy_of_a_mixture(self):
        # Two fields select opposite states of the aggregate, leaving the
        # crystal unchanged. Mixing the fields first would erase the effect.
        z = np.zeros((1, 2, 2, 2, 2))
        z[0, 0, :, 1] = [[100.0, 0.0], [0.0, 100.0]]
        stats = replica.evaluate(z, np.tile(np.eye(2), (1, 2, 1, 1)))
        np.testing.assert_allclose(
            replica.entropy_effect(stats).mean(axis=1), [[0.0, np.log(2) / replica.N]]
        )

    def test_overlap_rejects_relabelled_or_rigidly_transformed_duplicates(self):
        xyz = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [0.0, 50.0, 0.0]])
        rot = Rotation.random(3, random_state=44).as_matrix()
        left = [pose(x, r) for x, r in zip(xyz, rot, strict=True)]
        g = Rotation.random(random_state=18).as_matrix()
        right = [pose(g @ x + 4, g @ r) for x, r in zip(xyz, rot, strict=True)][::-1]
        f = replica.descriptors(left)
        self.assertEqual(replica.overlap(f, replica.descriptors(right)), 1)
        other = [pose(2 * x, r) for x, r in zip(xyz, rot, strict=True)]
        refs, meta = replica.library(enumerate([left, right, other]), 2)
        self.assertEqual(meta["labels"], [0, 2])
        self.assertLess(meta["q"][0][1], 1.0)
        self.assertEqual(len(refs), 2)

    def test_redistribution_separates_uniform_gain_from_switching_basins(self):
        z = np.log([[1.0, 1.0], [2.0, 2.0], [1.0, 3.0]])
        np.testing.assert_allclose(
            replica.redistribution(z),
            [0, 0, np.log(4 / 3) / (2 * replica.N)],
            atol=1e-14,
        )

    def test_contact_matched_lattice_cuts_are_connected(self):
        ref = fragment([30, 52, 40], Rotation.random(random_state=17).as_matrix())
        for count in (7, 8, 9, 12):
            cut = competition.crystal_cut(ref, 8, count if count != 12 else None)
            ids = [ref["poses"].index(p) for p in cut]
            edges = [(i, j) for i, j in ref["edges"] if i in ids and j in ids]
            self.assertEqual(len(edges), count)
            self.assertEqual(set(competition.connected_cut(edges, 8)), set(ids))
            self.assertIsNone(competition.connected_cut(edges + [(55, 56)], 9))

    def test_constant_field_gain_in_both_phases_does_not_imply_selectivity(self):
        crystal = np.array([[[1.0, 2.0, 3.0], [2.0, 4.0, 1.0], [1.0, 1.0, 5.0]]])
        aggregate = crystal - 0.8
        stats = competition.advantages(crystal - aggregate)
        self.assertAlmostEqual(stats["matched"][0], 0.8)
        self.assertAlmostEqual(stats["matched_minus_no_field"][0], 0)
        self.assertAlmostEqual(stats["matched_minus_swapped"][0], 0)

    def test_dimer_moves_release_a_frozen_clash_but_not_external_clashes(self):
        ref = dict(
            poses=[pose(np.array([x, 0, 0]), np.eye(3)) for x in (0, 3.8, 7.6)],
            edges=[[0, 1], [1, 2]],
        )
        model = parameters(
            dict(
                interface_weights=np.ones((6, 112)),
                interface_residual=np.zeros((6, 112)),
                interface_offset=-2,
            )
        )
        # Together, both partners can translate left. Only the right dimer
        # then encounters a third, frozen body on its left.
        t = np.array([[0, 0, 0], [-0.6, 0, 0]] * 2)
        single, joint = collective.dimers(
            ref,
            np.zeros((1, 3)),
            np.array([1.7]),
            np.array([2]),
            [model],
            (t, np.tile(np.eye(3), (4, 1, 1)), np.zeros(4)),
        )
        self.assertTrue(np.isinf(single[1, 0, 1]))
        np.testing.assert_allclose(joint[:, 0], [[-3, -3], [-2, np.inf]])
        score, _ = collective.cover(
            single[[0, 2]], joint[:1], np.zeros(2), np.array([1, 2, 1])
        )
        np.testing.assert_allclose(score, [-4])

    def test_field_swap_removes_additive_packing_and_model_effects(self):
        y = np.array([[[0.0, 1.0, 3.0], [2.0, 3.0, 5.0], [4.0, 5.0, 7.0]]])
        self.assertEqual(collective.contrasts(y)["matched_minus_swapped"][0], 0)
        y[0, 2, 2] += 1
        self.assertEqual(collective.contrasts(y)["matched_minus_swapped"][0], 0.5)

    def test_cell_free_energy_prefers_wide_basin_and_counts_hard_rejections(self):
        energy = np.array([[[-3.0], [-2.0]], *[[[np.inf], [-2.0]]] * 3])
        f, ess = free_energy(energy, np.zeros(4))
        np.testing.assert_allclose(f, [-3 + np.log(4), -2])
        np.testing.assert_allclose(ess[:, 0], [1, 4])
        self.assertLess(f[1], f[0])

    def test_cell_moves_change_contact_support_and_split_energy(self):
        ref = dict(poses=[pose(np.array([x, 0, 0]), np.eye(3)) for x in (0, 3.8)])
        model = parameters(
            dict(
                interface_weights=np.ones((6, 112)),
                interface_residual=np.zeros((6, 112)),
                interface_offset=-2,
                interface_field=[1.0],
            )
        )
        energy = cells(
            ref,
            np.zeros((1, 3)),
            np.array([1.7]),
            np.array([2]),
            [model],
            np.array([[0, 0, 0], [0.6, 0, 0]]),
            np.tile(np.eye(3), (2, 1, 1)),
        )
        np.testing.assert_allclose(energy[:, 0], [[-1.5, -1.5], [np.inf, 0]])

    def test_cell_mixture_integrates_uniform_volume(self):
        t, _, logw = perturbations(712, 12)
        weight = np.exp(logw)
        self.assertAlmostEqual(weight.mean(), 1, delta=0.002)
        self.assertAlmostEqual(
            (np.linalg.norm(t, axis=1) * weight).mean(), 0.75**2, delta=0.003
        )

    def test_selection_cut_counts_all_three_translation_classes(self):
        ref = fragment([30, 52, 40], Rotation.random(random_state=17).as_matrix())
        self.assertEqual(len(ref["poses"]), 32)
        basis = stability.templates(ref)[0][:3]
        x = stability.relative(ref["poses"], ref["edges"])[0]
        counts = np.isclose(abs(x @ np.linalg.inv(basis)), 1)
        np.testing.assert_array_equal(counts.sum(1), np.ones(len(x)))
        np.testing.assert_array_equal(counts.sum(0), [20, 20, 23])

    def test_tail_episode_restarts_after_a_gap_and_censors_last_frame(self):
        keys = [(10, 0, 1), (10, 1, 2), (20, 0, 1), (30, 1, 2)]
        x = np.zeros((4, 3))
        r = np.tile(np.eye(3).ravel(), (4, 1))
        stats = persistence(keys, x, r, np.array([True, False, False, True]), 30)
        self.assertAlmostEqual(stats["new_tail"], 2 / 3)
        self.assertEqual(stats["entry_weighted"], 0.75)
        self.assertEqual(stats["switching_gain"], -0.25)
        self.assertEqual(stats["tail"]["count"], 1)
        self.assertEqual(stats["other"]["present"], 0)
        self.assertEqual(stats["crossings"], 0)
        gained = persistence(keys, x, r, np.array([False, False, True, True]), 30)
        self.assertEqual(gained["close_crossings"], 1)

    def test_repeat_network_rejects_disconnected_dimers_and_counts_inverse(self):
        poses = [pose(np.array([x, 0, 0]), np.eye(3)) for x in (0, 30, 60, 90)]
        dimers = network(poses, [(0, 1), (3, 2)])
        self.assertTrue(dimers["strict"]["disconnected"])
        self.assertEqual(dimers["strict"]["edges"], [])
        chain = network(poses, [(0, 1), (2, 1), (2, 3)])
        self.assertEqual(chain["strict"]["largest"], 4)
        self.assertEqual(network(poses, [])["loose"]["largest"], 1)

    def test_self_inverse_contact_is_not_a_repeat(self):
        poses = [
            pose(np.zeros(3), np.eye(3)),
            pose(
                np.array([30, 0, 0]),
                Rotation.from_euler("z", 180, degrees=True).as_matrix(),
            ),
        ]
        self.assertEqual(network(poses, [(0, 1)])["strict"]["edges"], [])

    def test_dilute_matching_does_not_fit_validation_contacts(self):
        fit = np.array([True, True, False])
        base = -np.log([2.0, 3.0, 1.0])
        trial = -np.log([4.0, 6.0, 3.0])
        result = aeolotopic.calibrate(base, trial, fit)
        self.assertAlmostEqual(result["offset"], np.log(2))
        self.assertAlmostEqual(result["validation_ratio"], 1.5)

    def test_quenched_normalizes_before_averaging(self):
        result = quenched.predict(
            np.zeros(1),
            np.array([True]),
            np.array([[2.0]]),
            np.zeros(1),
            np.eye(1),
            np.array([[-1.0, 1.0]]),
        )
        self.assertAlmostEqual(result["quenched"], 0.5)
        self.assertAlmostEqual(result["annealed"], 1 / (1 + np.exp(-2)))

    def test_laplace_correlated_features(self):
        x = csr_matrix([[1.0, 2.0], [-1.0, -2.0]])
        mean, factor = quenched.laplace(x, np.zeros(2), np.ones(2))
        np.testing.assert_allclose(mean, 0)
        precision = np.eye(2) + 0.25 * (x.T @ x).toarray()
        np.testing.assert_allclose(factor @ factor.T, np.linalg.inv(precision))

    def test_repeat_balance_includes_empty_and_competitors(self):
        site = np.array([True, False]), np.log([0.25, 0.5]), np.array([2.0, 0.0])
        weight = repeat_site.calibrate([site], np.array(["a"]), 2.0)
        self.assertAlmostEqual(weight, np.log(2))
        self.assertAlmostEqual(repeat_site.evaluate(site, weight, 2.0)["native"], 0.5)

    def test_shuffles_keep_buried_atoms_and_exposure_groups(self):
        labels = np.arange(7)
        draws = negatives.permutations(
            labels,
            np.array([1.52, 1.7, 1.55, 1.55, 1.52, 1.8, 1.55]),
            np.array([0.0, 2.0, 4.0, 12.0, 14.0, 2.0, 32.0]),
            np.random.default_rng(33),
            32,
        )
        for idx in ([0], [1, 2], [3, 4], [5], [6]):
            np.testing.assert_array_equal(
                np.sort(draws[:, idx], axis=1), np.tile(idx, (32, 1))
            )
        self.assertTrue(np.any(draws[:, 1] == 2))

    def test_label_contrast_pairs_each_interface_only_with_its_shuffles(self):
        counts = np.array([[1, 0], [0, 1], [1, 0], [0, 3], [1, 2], [2, 1]])
        bank = (joint.basis(counts), 3)
        cond = np.array([1.0, -1.0, 0.5, 0.0, -0.2])
        rng = np.random.default_rng(66)
        w = rng.normal(size=60) * 0.1
        value, grad = negatives.shuffle_loss(w, bank, cond)
        s = np.log1p(bank[0] @ joint.coefficients(w, cond))
        self.assertAlmostEqual(
            value, np.logaddexp(0, s[[1, 2, 4, 5]] - s[[0, 0, 3, 3]]).mean()
        )
        h = rng.normal(size=60) * 1e-6
        self.assertAlmostEqual(
            grad @ (h / 1e-6),
            (
                negatives.shuffle_loss(w + h, bank, cond)[0]
                - negatives.shuffle_loss(w - h, bank, cond)[0]
            )
            / 2e-6,
        )

    def test_dynamic_negative_set_tracks_new_chemistry_without_mutating_control(self):
        counts = np.repeat([[1, 0], [0, 1]], 32, axis=0)
        cond = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        banks = joint.bank_data([(cond, counts, 100, counts[:1])])
        w = np.zeros(60)
        w[0] = 1
        frozen = joint.mine_banks(w, banks)
        rank = joint.rank_data(
            (cond[None, :], np.array([0, 0]), np.array([1, -1]), counts[[0, -1]])
        )
        data = dict(
            rank=rank,
            weights=np.ones(1),
            banks=frozen,
            settings=dict(fixed_pooling=0.0),
        )
        w[5] = 3
        dynamic = negatives.pair_loss(w, data, None, True)[0]
        static = negatives.pair_loss(w, data, None, False)[0]
        self.assertGreater(dynamic, static)
        np.testing.assert_array_equal(frozen[0][5][:, 1], 0.0)

    def test_factorial_effects_average_within_clusters(self):
        a = np.array([1.0, 1.0, 3.0])
        x = paired_summary(
            dict(A=a, B=2 * a, C=a + 1, D=2 * a + 1), np.array([0, 0, 1])
        )
        self.assertEqual(x["effects"]["dynamic"]["mean"], 2.0)
        self.assertEqual(x["effects"]["shuffle"]["mean"], 1.0)
        self.assertEqual(x["effects"]["interaction"]["mean"], 0.0)

    def test_joint_gradient_with_open_closed_and_excluded_triplets(self):
        rng = np.random.default_rng(89)
        counts = np.array([[1, 0], [0, 1], [2, 3]])
        indices = np.array(
            [
                [-1, -1, -1],
                [-1, -1, -2],
                [-1, -1, 0],
                [-1, 1, -1],
                [-1, 1, -2],
                [-1, 1, 2],
                [0, 1, -1],
                [0, 1, -2],
                [0, 1, 2],
            ]
        )
        strata = np.zeros((3, 3, 7))
        strata[:, :, 2] = np.where(
            indices[:, 2] < 0, (indices[:, 2] == -2) * 2, 1
        ).reshape(3, 3)
        strata[2, :, 4:] = rng.uniform(-1, 1, (3, 3))
        bank = dict(
            counts=np.array([[1, 1], [1, 1]]),
            pair_counts=counts,
            triangle_indices=indices,
            strata=strata,
            features=rng.uniform(-0.1, 0.1, (3, 3, 8)),
        )
        data = joint_site.triple_bank(bank, np.eye(16)[:2])
        cond = np.array([1.0, -1.0, 0.2, 0.0, 0.5])
        pair = np.zeros(60)
        pair[::5] = 0.8
        params = np.r_[np.linspace(1.2, 1.8, 8), np.full(8, 0.01)]
        g = mayer.wedge_coefficients(params)[0]
        a = joint.coefficients(pair, cond)
        energy = -np.log1p(joint.basis(counts) @ a)
        bank["energies"] = energy[:2]
        strata[:, :, [0, 1, 3]] = np.r_[energy, 0.0, 0.0][indices].reshape(3, 3, 3)
        b3 = joint_site.angular_loss(a, g, data)[-1]
        self.assertGreater(abs(b3), 1)
        self.assertAlmostEqual(b3, virials(bank, 0.0, np.inf, g[:8], g[8:], True)[-1])
        site = (
            np.array([True, False]),
            np.log([3.0, 2.0]),
            np.array([0, 1]),
            np.eye(16)[:2],
        )
        sample = (site, np.array([0, 0, 1]), joint.basis(counts), energy)
        np.testing.assert_allclose(site_loss.reweight(sample, a)[0][1], site[1])

        def objective(w, reference):
            return joint_site.objective(
                w[:60],
                w[60:],
                lambda p: (0.0, np.zeros_like(p)),
                [data],
                [1.0],
                [sample],
                [cond],
                (0.01, 0.7, 0.3),
                [reference],
            )

        w = np.r_[pair, params]
        fixed = np.exp(-strata[2, 1:, [0, 1, 3]].sum(axis=0))
        self.assertAlmostEqual(objective(w, None)[0], objective(w, fixed)[0])
        for ref in (None, fixed):
            _, grad = objective(w, ref)
            for direction in rng.normal(size=(4, len(w))):
                h = 1e-6 * direction
                numerical = (objective(w + h, ref)[0] - objective(w - h, ref)[0]) / 2e-6
                np.testing.assert_allclose(grad @ direction, numerical, rtol=1e-6)

    def test_split_specificity_ignores_density_and_shared_binding_gain(self):
        site = (
            np.array([True, False]),
            np.log([2.0, 6.0]),
            np.array([0, 1]),
            np.ones((2, 1)),
        )
        for density, g in [(1e-8, 0.0), (1.0, 2.0)]:
            loss, grad = site_loss.split_loss(np.array([g]), site, density, 0.0, 1.0)
            self.assertAlmostEqual(loss, np.log(4))
            np.testing.assert_allclose(grad, 0, atol=1e-14)

    def test_split_loss_has_separate_gradients_and_handles_missing_alternatives(self):
        site = (
            np.array([True, False, True]),
            np.log([2.0, 6.0, 1.0]),
            np.array([0, 1, 1]),
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
        )
        g = np.array([0.2, -0.1])

        def objective(v):
            return site_loss.split_loss(v, site, 0.25, 0.1, 0.3)

        loss, grad = objective(g)
        self.assertAlmostEqual(
            loss, 0.1 * np.log1p(4 / 3.4) + 0.3 * np.log1p(6 * 1.2 * 0.9 / 3.4)
        )
        for i, h in enumerate(np.eye(2) * 1e-6):
            self.assertAlmostEqual(
                grad[i], (objective(g + h)[0] - objective(g - h)[0]) / 2e-6
            )
        only = (np.array([True]), np.log([2.0]), np.array([0]), site[3][:1])
        loss, grad = site_loss.split_loss(g, only, 0.25, 0.1, 0.3)
        self.assertAlmostEqual(loss, 0.1 * np.log1p(4 / 2.4))
        np.testing.assert_allclose(grad, [-0.1 / (1.6 * 1.2), 0.0])

    def test_growth_contrast_pairs_blocks_before_cluster_averaging(self):
        def block(gain, selectivity):
            return dict(
                baseline=dict(loss=5.0, log_native_odds=-5.0, log_selectivity=0.0),
                fit=dict(
                    loss=5.0 - gain,
                    log_native_odds=-5.0 + gain,
                    log_selectivity=selectivity,
                ),
            )

        result = contrasts(
            {
                "a": dict(cluster="x", blocks=[block(1, 0.5), block(3, 1.5)]),
                "b": dict(cluster="x", blocks=[block(2, 1), block(2, None)]),
                "c": dict(cluster="y", blocks=[block(4, 1), block(4, 1)]),
            }
        )
        self.assertEqual(result["log_native_gain"]["mean"], 3)
        self.assertEqual(result["log_alternative_gain"]["mean"], 2)
        self.assertEqual(result["log_selectivity_gain"]["structures"], 2)

    def test_surface_cut_retains_two_neighbors_and_their_backing_layer(self):
        import gemmi

        info = dict(
            cell=np.eye(3) * 20,
            center=np.zeros(3),
            rotation=np.eye(3),
            operations=[
                "x+1,y,z",
                "x-1,y,z",
                "x,y+1,z",
                "x,y-1,z",
                "x,y,z+1",
                "x,y,z-1",
            ],
        )
        group = gemmi.find_spacegroup_by_name("P 1")
        bulk = site_loss.environment(info, group, 10)
        cut = site_loss.environment(info, group, 10, surface=True)
        self.assertEqual(cut[0], bulk[0])
        arms = [
            np.array(p["position"]) for p in cut if np.linalg.norm(p["position"]) == 20
        ]
        self.assertEqual(len(arms), 2)
        for arm in arms:
            self.assertIn((2 * arm).tolist(), [p["position"] for p in cut])
        info["operations"].reverse()
        self.assertEqual(
            sorted(p["position"] for p in cut),
            sorted(
                p["position"]
                for p in site_loss.environment(info, group, 10, surface=True)
            ),
        )

    def test_vacancy_alternative_and_two_native_wedges(self):
        site = (
            np.array([True, False]),
            np.log([2.0, 6.0]),
            np.array([0, 0]),
            np.array([[1.0, 0.0], [0.0, 1.0]]),
        )
        loss, grad, stats = site_loss.occupancy(np.array([1.0, 2.0]), site, 0.5)
        self.assertAlmostEqual(loss, -np.log(0.6))
        self.assertAlmostEqual(stats["empty"], 0.1)
        self.assertAlmostEqual(stats["alternative"], 0.3)
        self.assertAlmostEqual(stats["log_selectivity"], np.log(2))
        self.assertAlmostEqual(stats["alternative_ess"], 1)
        np.testing.assert_allclose(grad, [-0.4 / 2, -0.4 / 3])

    def test_no_alternative_draws_do_not_imply_perfect_selectivity(self):
        site = (
            np.array([True]),
            np.zeros(1),
            np.array([], dtype=int),
            np.empty((0, 2)),
        )
        _, _, stats = site_loss.occupancy(np.zeros(2), site, 1.0)
        self.assertIsNone(stats["log_selectivity"])
        self.assertEqual(stats["alternative_ess"], 0)

    def test_vacancy_gradient_through_mayer_constraints(self):
        x = np.eye(10)[:2]
        x[:, 3] = [-0.3, 0.5]
        site = (
            np.array([True, False, True]),
            np.log([2.0, 6.0, 1.0]),
            np.array([0, 1]),
            x,
        )
        example = (x, x.mean(0), 0.0, np.zeros(10), np.zeros((10,) * 3))

        def objective(w):
            return site_loss.combined(w, [example], [1.0], [site], 0.1, 0.5)

        w = np.linspace(-0.2, 0.3, 10)
        _, grad = objective(w)
        for i, h in enumerate(np.eye(10) * 1e-6):
            self.assertAlmostEqual(
                grad[i], (objective(w + h)[0] - objective(w - h)[0]) / 2e-6
            )

    def test_registered_edge_crossing_skew_periodic_boundary(self):
        matrix = np.array([[80.0, -40.0, 0.0], [0.0, 70.0, 0.0], [0.0, 0.0, 90.0]])
        cell = dict(matrix=matrix, inverse=np.linalg.inv(matrix))
        x = np.array([0.0, 3.8, 0.0])
        poses = [pose(np.zeros(3), np.eye(3)), pose(x + matrix[:, 1], np.eye(3))]
        edges = [[0, 1]]
        native = stability.relative(poses, edges, cell)
        np.testing.assert_allclose(native[0], [x], atol=1e-12)
        poses[1] = pose(x, np.eye(3))
        stats = stability.measure(
            poses, edges, dict(poses=poses, edges=edges), native, native, cell
        )
        self.assertEqual(stats["kept"], 1)
        self.assertEqual(stats["alternative"], 0)

    def test_nucleus_counts_recruits_but_not_unrelated_clusters(self):
        edges = [(0, 1), (1, 3), (4, 5), (5, 6), (6, 7)]
        self.assertEqual(registered_components(8, 3, edges), (4, 3, 1))
        self.assertEqual(registered_components(8, 3, []), (1, 1, 0))
        self.assertEqual(registered_components(8, 0, edges), (4, 0, 0))

    def test_terrace_pair_needs_two_anchors_and_a_mutual_contact(self):
        edges = [(1, 0), (3, 1), (0, 4), (5, 0), (4, 5), (6, 7)]
        self.assertEqual(extensions(3, edges), [])
        self.assertEqual(extensions(3, edges + [(4, 3)]), [(3, 4)])
        self.assertEqual(extensions(0, edges + [(4, 3)]), [])

    def test_completed_cube_face_requires_outward_bonds_and_closed_rim(self):
        cell = {"poses": [{"position": [5, 6, 7], "orientation": [1, 0, 0, 0]}]}
        poses = attachment.lattice(cell)[:12]
        axes = [(0, i) for i in (1, 2, 4)]
        library = stability.relative(poses, axes + [(j, i) for i, j in axes])
        xyz = np.array([p["position"] for p in poses]) / [10, 12, 14]
        edges = [
            (i, j)
            for i in range(12)
            for j in range(i)
            if np.linalg.norm(xyz[i] - xyz[j]) == 1
        ]
        self.assertEqual(complete_faces(poses, edges, library), [(8, 10, 11, 9)])
        self.assertEqual(complete_faces(poses, edges[:-1], library), [])
        xyz[8:, 0] = -1
        for p, x in zip(poses, xyz, strict=True):
            p["position"] = (x * [10, 12, 14]).tolist()
        self.assertEqual(complete_faces(poses, edges, library), [])

    def test_loop_gain_matches_direct_phase_integration(self):
        theta = 2 * np.pi * np.arange(256) / 256
        kernel = sum(
            np.exp(-0.5 * ((theta + 2 * np.pi * n) / 0.5) ** 2)
            for n in range(-3, 4)
        )
        kernel /= kernel.mean()
        closure = np.fft.ifft(np.fft.fft(kernel) ** 4).real / len(theta) ** 3
        for variance in (0.5, 1, 4):
            density = sum(
                np.exp(-0.5 * (theta + 2 * np.pi * n) ** 2 / variance)
                for n in range(-5, 6)
            )
            self.assertAlmostEqual(
                loop_response.gain(variance), np.average(np.log(closure), weights=density)
            )
        self.assertAlmostEqual(loop_response.gain(0), np.log(closure[0]))

    def test_loop_excludes_chords_and_reversed_copies(self):
        rim = [(2, 1), (3, 2), (0, 3), (0, 1)]
        self.assertEqual(list(loop_response.squares(rim)), [(0, 1, 2, 3)])
        self.assertEqual(list(loop_response.squares(rim + [(0, 2)])), [])

    def test_solvent_square_two_opposite_lens_pairs(self):
        x, r = np.zeros((1, 3)), np.ones(1)
        u, v = np.eye(3)[:2] * 1.6
        gaps, bounds = solvent_repeat.square(x, r, u, v, [1])
        gap = np.sqrt(2) * 1.6 - 2
        volume = 2 * np.pi * 0.2**2 * (1 - 0.2 / 3)
        np.testing.assert_allclose(gaps, gap)
        self.assertAlmostEqual(bounds[0], 2 * volume**2 * np.exp(-gap) / (8 * np.pi))
        with self.assertRaisesRegex(ValueError, "diagonal"):
            solvent_repeat.square(x, r, u / 2, v / 2, [1])

    def test_feed_preserves_connected_boundary_and_distant_monomers(self):
        poses = [
            pose(np.array([x, 0.0, 0.0]), np.eye(3))
            for x in (490, 530, 570, 800, 840, 940)
        ]
        after, ids = refresh(
            poses, [(0, 1), (1, 2), (3, 4)], 1851, 45, np.random.default_rng(1)
        )
        self.assertEqual(ids, [3, 4])
        for i in (0, 1, 2, 5):
            self.assertIs(after[i], poses[i])
        for i in ids:
            x = np.array(after[i]["position"])
            self.assertTrue(500 < np.linalg.norm(x) < 1806)
            for j, p in enumerate(after):
                if i != j:
                    self.assertGreater(np.linalg.norm(x - p["position"]), 94)

    def test_terrace_island_and_replacement(self):
        cell = {"poses": [{"position": [5, 6, 7], "orientation": [1, 0, 0, 0]}]}
        poses = attachment.lattice(cell)
        axes = [(0, i) for i in (1, 2, 4)]
        library = stability.relative(poses, axes + [(j, i) for i, j in axes])
        island = seed_poses(poses, 68)
        self.assertEqual(
            {tuple(p["position"]) for p in island[64:]},
            {(40, y, z) for y in (0, 12) for z in (0, 14)},
        )
        anchors = [i for i, p in enumerate(island[:64]) if p["position"][0] == 30]
        edges = [(anchors[0], 64), (65, anchors[1])]
        self.assertEqual(
            terrace(island, edges, library, 65), {"occupied": 2, "original": 1}
        )
        self.assertEqual(terrace(island, [], library, 65)["occupied"], 0)

    def test_large_cube_face_requires_interior_bonds(self):
        cell = {"poses": [{"position": [5, 6, 7], "orientation": [1, 0, 0, 0]}]}
        poses = attachment.lattice(cell)
        axes = [(0, i) for i in (1, 2, 4)]
        library = stability.relative(poses, axes + [(j, i) for i, j in axes])
        xyz = np.array([p["position"] for p in poses]) / [10, 12, 14]
        edges = [
            (i, j)
            for i in range(80)
            for j in range(i)
            if np.linalg.norm(xyz[i] - xyz[j]) == 1
        ]
        self.assertEqual(len(complete_faces(poses, edges, library, 64)), 1)
        edges.remove((70, 69))
        self.assertEqual(complete_faces(poses, edges, library, 64), [])

    def test_fragment_graph_separates_replacements_and_misregistered_edges(self):
        p = [pose(np.array([x, 0.0, 0.0]), np.eye(3)) for x in (0, 3.8, 7.6)]
        seed = dict(
            poses=p,
            edges=[[0, 1], [1, 2]],
            sites=[dict(**pose(np.array([-3.8, 0.0, 0.0]), np.eye(3)), neighbors=[0])],
        )
        frame = [p[0], p[1], pose(np.array([3.8, 3.8, 0.0]), np.eye(3)), p[2]]
        stats = stability.measure(
            frame,
            [[0, 1], [1, 2], [1, 3]],
            seed,
            stability.relative(p, seed["edges"]),
            stability.templates(seed),
        )
        self.assertEqual(stats["kept"], 1)
        self.assertEqual(stats["alternative"], 1)
        self.assertEqual(stats["largest"], 2)
        self.assertEqual(stats["degree"], [1, 1, 0])
        self.assertEqual(stability.graph(3, [])[1], 1)

    def test_site_free_energy_uses_mean_volume_and_ideal_reservoir(self):
        # At one molar, a volume of 1e27/N_A A^3 gives equal odds.
        volume = 1e27 / 6.02214076e23
        blocks = [dict(K=k * volume, ess=1, max_share=1) for k in (0.5, 1.5)]
        result = summarize(blocks, 1e6)
        self.assertAlmostEqual(result["detach_kt"], 0.0)
        self.assertAlmostEqual(result["max_share"], 0.75)
        self.assertAlmostEqual(summarize(blocks, 1e5)["detach_kt"], -np.log(10))

    def test_well_moment_includes_outer_shell_but_not_hard_overlaps(self):
        result = well_moment(
            np.array([0, 1, 2]),
            -np.log([10, 2, 3]),
            np.array([1.0, 1.0, 2.0]),
        )
        self.assertAlmostEqual(result["b2"], -1.0)
        self.assertAlmostEqual(result["max_share"], 0.5)

    def test_solution_contacts_are_not_seed_attachments(self):
        poses = [pose(np.array([x, 0.0, 0.0]), np.eye(3)) for x in (0, 3.8, 7.6, 11.4)]
        seed = dict(poses=poses[:2], edges=[(0, 1)])
        result = measure(
            dict(sweep=0, poses=poses),
            seed,
            np.zeros((1, 3)),
            np.array([1.7]),
            False,
            bulk=True,
        )
        self.assertEqual(result["solution_contacts"], 1)
        self.assertEqual(result["attached"], 1)
        self.assertEqual(result["retained"], 1)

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
