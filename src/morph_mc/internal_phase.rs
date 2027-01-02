//! One annealed angle per molecule and one frozen Gaussian label per atom.
use super::*;
use rand::SeedableRng;
use std::f64::consts::{PI, TAU};

pub(super) struct State {
    width: f64,
    field: Vec<f64>,
    angles: Vec<f64>,
    // For row i, theta_j - theta_i prefers shift_ij.
    links: Vec<Vec<(usize, f64)>>,
}

pub(super) struct Change {
    pub energy: f64,
    links: Vec<(usize, f64)>,
}

fn energy(delta: f64, width: f64) -> f64 {
    let d = (delta + PI).rem_euclid(TAU) - PI;
    // At width <= 1 the next omitted image is at least 5 pi away.
    let weight: f64 = [d, d - TAU, d + TAU, d - 2. * TAU, d + 2. * TAU]
        .into_iter()
        .map(|x| (-0.5 * (x / width).powi(2)).exp())
        .sum();
    -(weight * TAU.sqrt() / width).ln()
}

fn shift(field: &[f64], ids: &[usize]) -> f64 {
    let mut signed: Vec<_> = ids
        .chunks_exact(2)
        .flat_map(|ij| [(ij[0], -1), (ij[1], 1)])
        .collect();
    signed.sort_unstable_by_key(|p| p.0);
    let mut dot = 0.;
    let mut norm_sq = 0.;
    for group in signed.chunk_by(|a, b| a.0 == b.0) {
        let count = group.iter().map(|p| p.1).sum::<i32>() as f64;
        dot += field[group[0].0] * count;
        norm_sq += count * count;
    }
    dot / norm_sq.max(1.).sqrt()
}

impl State {
    pub(super) fn insertion_factor(
        &mut self,
        mc: &MorphMc,
        b: usize,
        p: Pose,
        rng: &mut StdRng,
    ) -> f64 {
        self.sweep(rng);
        let links = self.change(mc, b, p).links;
        if links.len() <= 1 {
            return 1.;
        }
        // Randomly shifted periodic quadrature integrates the incoming angle
        // against dtheta/(2 pi), leaving the parent's phase distribution intact.
        let offset = rng.random::<f64>();
        self.integrated_weight(&links, offset)
    }

    fn integrated_weight(&self, links: &[(usize, f64)], offset: f64) -> f64 {
        (0..32)
            .map(|k| (-self.local(TAU * (k as f64 + offset) / 32., links)).exp())
            .sum::<f64>()
            / 32.
    }

    fn offset(&self, mc: &MorphMc, p: Pose, q: Pose) -> Option<f64> {
        let dp = sub(q.position, p.position);
        if norm(dp) > 2. * mc.tree.bound + 4. {
            return None;
        }
        let rp = rotation(p.orientation);
        let inv = transpose(rotation(q.orientation));
        let mut active = Vec::new();
        mc.tree.active_atoms_in_frame(
            &matmul(inv, rp),
            &matvec(inv, scale(dp, -1.)),
            &matvec(transpose(rp), dp),
            4.,
            &mut active,
        );
        let mut ids = Vec::new();
        mc.chem.endpoint_with_incidence(
            &mc.centers,
            &mc.template_grid,
            &active,
            None,
            None,
            Some(&mut ids),
        )?;
        Some(shift(&self.field, &ids))
    }

    fn local(&self, theta: f64, links: &[(usize, f64)]) -> f64 {
        links
            .iter()
            .map(|&(j, phi)| energy(self.angles[j] - theta - phi, self.width))
            .sum()
    }

    pub(super) fn change(&self, mc: &MorphMc, b: usize, new: Pose) -> Change {
        self.change_except(mc, b, new, b)
    }

    fn change_except(&self, mc: &MorphMc, b: usize, new: Pose, skip: usize) -> Change {
        let links: Vec<_> = mc
            .body_grid
            .near(&new.position)
            .filter(|&j| j != b && j != skip)
            .filter_map(|j| self.offset(mc, new, mc.poses[j]).map(|phi| (j, phi)))
            .collect();
        let theta = self.angles[b];
        Change {
            energy: self.local(theta, &links) - self.local(theta, &self.links[b]),
            links,
        }
    }

    pub(super) fn pair_change(&self, mc: &MorphMc, moves: &[(usize, Pose)]) -> [Change; 2] {
        let [(a, p), (b, q)] = *moves else {
            unreachable!()
        };
        let first = self.change_except(mc, a, p, b);
        let mut second = self.change_except(mc, b, q, a);
        // The first commit removes the old mutual link. Only the second
        // installs its replacement, so charge each mutual energy once.
        if let Some(&link) = self.links[b].iter().find(|&&(i, _)| i == a) {
            second.energy += self.local(self.angles[b], &[link]);
        }
        if let Some(phi) = self.offset(mc, q, p) {
            second.energy += self.local(self.angles[b], &[(a, phi)]);
            second.links.push((a, phi));
        }
        [first, second]
    }

    pub(super) fn commit(&mut self, b: usize, change: Change) {
        for (j, _) in std::mem::take(&mut self.links[b]) {
            self.links[j].retain(|&(i, _)| i != b);
        }
        for &(j, phi) in &change.links {
            self.links[j].push((b, -phi));
        }
        self.links[b] = change.links;
    }

    fn sweep(&mut self, rng: &mut StdRng) {
        for (i, links) in self.links.iter().enumerate() {
            if links.is_empty() {
                self.angles[i] = rng.random::<f64>() * TAU;
                continue;
            }
            // Propose from a single neighbor's conditional. That link cancels
            // in the Hastings ratio for this fixed choice of neighbor.
            let (j, phi) = links[rng.random_range(0..links.len())];
            let noise: f64 = StandardNormal.sample(rng);
            let center = self.angles[j] - phi;
            let new = (center + self.width * noise).rem_euclid(TAU);
            let old = self.angles[i];
            let ratio = self.local(old, links) - self.local(new, links)
                + energy(center - new, self.width)
                - energy(center - old, self.width);
            if accept_log_ratio(ratio, rng) {
                self.angles[i] = new;
            }
        }
    }
}

impl MorphMc {
    pub fn enable_internal_phase(
        &mut self,
        field_seed: u64,
        width: f64,
        rng: &mut StdRng,
    ) -> Result<()> {
        ensure!(
            (0.25..=1.).contains(&width),
            "phase width must be in [0.25, 1] radians"
        );
        ensure!(
            !self.chem.endpoint_atoms.is_empty(),
            "internal phases require endpoint chemistry"
        );
        let mut labels = StdRng::seed_from_u64(field_seed);
        let mut state = State {
            width,
            field: (0..self.centers.len())
                .map(|_| StandardNormal.sample(&mut labels))
                .collect(),
            angles: self
                .poses
                .iter()
                .map(|_| rng.random::<f64>() * TAU)
                .collect(),
            links: vec![Vec::new(); self.poses.len()],
        };
        for (i, &p) in self.poses.iter().enumerate() {
            for j in 0..i {
                if let Some(phi) = state.offset(self, p, self.poses[j]) {
                    state.links[i].push((j, phi));
                    state.links[j].push((i, -phi));
                }
            }
        }
        for _ in 0..1000 {
            state.sweep(rng);
        }
        self.phase = Some(state);
        Ok(())
    }

    pub fn phase_sweep(&mut self, rng: &mut StdRng) {
        if let Some(state) = &mut self.phase {
            state.sweep(rng);
        }
    }

    pub fn phase_angles(&self) -> Option<&[f64]> {
        self.phase.as_ref().map(|s| s.angles.as_slice())
    }

    pub fn phase_energy(&self, recompute: bool) -> f64 {
        let Some(s) = &self.phase else { return 0. };
        if !recompute {
            return s
                .links
                .iter()
                .enumerate()
                .map(|(i, row)| s.local(s.angles[i], row))
                .sum::<f64>()
                / 2.;
        }
        let mut total = 0.;
        for (i, &p) in self.poses.iter().enumerate() {
            for j in 0..i {
                if let Some(phi) = s.offset(self, p, self.poses[j]) {
                    total += energy(s.angles[j] - s.angles[i] - phi, s.width);
                }
            }
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversed_incidence_and_pair_normalization() {
        let z = [0.5, -0.3, 0.8];
        let phi = shift(&z, &[0, 1, 0, 2, 1, 2]);
        assert!((phi - (z[2] - z[0]) / 2f64.sqrt()).abs() < 1e-12);
        assert_eq!(phi, -shift(&z, &[1, 0, 2, 0, 2, 1]));
        for w in [0.25, 0.5, 0.75, 1.] {
            let mean = (0..256)
                .map(|i| (-energy(i as f64 * TAU / 256. - phi, w)).exp())
                .sum::<f64>()
                / 256.;
            assert!((mean - 1.).abs() < 1e-12);
        }
    }

    #[test]
    fn phase_delta_tracks_broken_and_restored_contacts() {
        let shape = crate::geometry::Shape {
            name: "phase".into(),
            volume: 20.,
            atom_names: vec![
                ("LYS".into(), 1, "NZ".into()),
                ("ASP".into(), 2, "OD1".into()),
            ],
            atoms: [-3., 3.]
                .map(|x| crate::geometry::Atom {
                    center: [x, 0., 0.],
                    radius: 1.55,
                })
                .to_vec(),
        };
        let tree = SphereTree::new(shape).unwrap();
        let wall = Container::new(25., &tree).unwrap();
        let model = SolvationModel {
            probe: 1.4,
            pressure: 0.,
            coefficients: vec![[0.; 3]],
            atom_types: vec![0; 2],
            gauss_convention: crate::solvation::GaussConvention::PatchGaussBonnet,
        };
        let chem = serde_json::from_str(
            r#"{"weights":[0,0,0,0,0,0,0],"flags":[],"endpoint_weights":{"+":[1,2],"-":[-4,3]}}"#,
        )
        .unwrap();
        let pose = |x| Pose {
            position: [x, 0., 0.],
            orientation: [1., 0., 0., 0.],
        };
        let mut mc = MorphMc::new(
            tree,
            wall,
            model,
            SquareWell {
                epsilon: 0.,
                width: 0.,
            },
            vec![pose(-9.5), pose(0.), pose(9.5)],
            vec![false; 3],
        )
        .unwrap()
        .with_chemistry_model(chem)
        .unwrap();
        let mut rng = StdRng::seed_from_u64(23);
        mc.enable_internal_phase(1, 0.75, &mut rng).unwrap();
        assert_eq!(mc.phase.as_ref().unwrap().links[1].len(), 2);
        for p in [pose(13.), pose(9.5)] {
            let old = mc.phase_energy(false);
            let change = mc.phase.as_ref().unwrap().change(&mc, 2, p);
            let expected = old + change.energy;
            mc.phase.as_mut().unwrap().commit(2, change);
            mc.poses[2] = p;
            assert!((mc.phase_energy(true) - expected).abs() < 1e-10);
            mc.phase_sweep(&mut rng);
            assert!((mc.phase_energy(true) - mc.phase_energy(false)).abs() < 1e-10);
        }
    }

    #[test]
    fn two_neighbor_insertion_is_a_wrapped_convolution() {
        for width in [0.5, 0.75, 1.] {
            let state = State {
                width,
                field: vec![],
                angles: vec![0.4, 1.8],
                links: vec![],
            };
            let factor = state.integrated_weight(&[(0, -0.2), (1, 0.1)], 0.39);
            let exact = (-energy(1.1, width * 2f64.sqrt())).exp();
            assert!((factor - exact).abs() < 1e-10);
        }
    }

    #[test]
    fn annealed_square_matches_wrapped_normal_bridge() {
        let mut rng = StdRng::seed_from_u64(14);
        let mut state = State {
            width: 0.5,
            field: vec![],
            angles: vec![0.; 4],
            links: (0..4)
                .map(|i| vec![((i + 1) % 4, 0.), ((i + 3) % 4, 0.)])
                .collect(),
        };
        // The marginal of one edge is K_w(x) K_{sqrt(3) w}(x) / K_{2w}(0).
        let mut mean = 0.;
        for _ in 0..30000 {
            state.sweep(&mut rng);
            mean += (state.angles[1] - state.angles[0]).cos();
        }
        let mode = |n: i32| (-0.5 * (n as f64 * state.width).powi(2)).exp();
        let expected = (-20..=20)
            .map(|n| mode(n + 1) * mode(n).powi(3))
            .sum::<f64>()
            / (-20..=20).map(|n| mode(n).powi(4)).sum::<f64>();
        assert!((mean / 30000. - expected).abs() < 0.01);
    }
}
