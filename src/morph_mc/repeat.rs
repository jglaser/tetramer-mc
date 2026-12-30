use super::{
    DockSettings, MorphMc, PatchContact, Pose, quat_abs_dot, quat_conj, quat_mul, rel_pose,
};
use crate::math::{add, cayley, dot, matmul, quaternion, rotation, scale, sub};
use crate::{memory_core, physics_core};
use anyhow::{Result, ensure};
use rand::{RngExt, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};

fn paths<'a>(graph: &'a [Vec<usize>], fixed: &'a [bool]) -> impl Iterator<Item = [usize; 4]> + 'a {
    graph.iter().enumerate().flat_map(move |(b, row)| {
        row.iter().flat_map(move |&c| {
            row.iter().filter(move |&&a| a != c).flat_map(move |&a| {
                graph[c]
                    .iter()
                    .filter_map(move |&d| (d != a && d != b && !fixed[d]).then_some([a, b, c, d]))
            })
        })
    })
}

// Translation and shortest quaternion chord in units of the proposal widths.
// Limit the joint drift to one standard deviation, even for a distant target.
fn drift(x: Pose, target: Pose, d: &DockSettings) -> [f64; 6] {
    let t = scale(sub(target.position, x.position), 1. / d.sigma_translation);
    let [w, i, j, k] = quat_mul(target.orientation, quat_conj(x.orientation));
    let r = scale([i, j, k], 2. * w.signum() / d.sigma_rotation);
    let length = (dot(t, t) + dot(r, r)).sqrt().max(1.);
    [t[0], t[1], t[2], r[0], r[1], r[2]].map(|v| v / length)
}

// Compare both directions so reversing a path cannot change its energy.
fn score(a: Pose, b: Pose, c: Pose, d: Pose) -> f64 {
    let ab = quat_mul(quat_conj(a.orientation), b.orientation);
    let cd = quat_mul(quat_conj(c.orientation), d.orientation);
    let kernel = |c: Pose, d: Pose, q| {
        let u = sub(a.inverse(b.position), c.inverse(d.position));
        let v = sub(b.inverse(a.position), d.inverse(c.position));
        physics_core::repeat_kernel(
            dot(u, u),
            dot(v, v),
            quat_abs_dot(ab, q),
            15_f64.to_radians().powi(2),
        )
    };
    physics_core::repeat_score(kernel(c, d, cd), kernel(d, c, quat_conj(cd)))
}

fn neighbors(row: &[PatchContact]) -> impl Iterator<Item = usize> + '_ {
    row.iter()
        .enumerate()
        .filter_map(|(i, p)| (p.s > 0.).then_some(i))
}

impl MorphMc {
    /// Choose a labeled A-B-C-D path and nudge D toward a copy of AB on C.
    /// Reverse with the same path and direction, not a newly selected label.
    pub fn step_repeat_local(&mut self, rng: &mut StdRng, d: &DockSettings) -> Result<bool> {
        ensure!(
            self.chem.endpoint_repeat == 0.
                && self.contact_gap.is_some()
                && d.sigma_translation.is_finite()
                && d.sigma_translation > 0.
                && d.sigma_rotation.is_finite()
                && d.sigma_rotation > 0.,
            "local repeats require a contact library, positive widths and no repeat energy"
        );
        self.stats.dock_attempts += 1;
        self.stats.repeat_attempts += 1;
        let mut graph: Vec<Vec<usize>> = self
            .contact
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .filter_map(|(i, &hit)| hit.then_some(i))
                    .collect()
            })
            .collect();
        let count = paths(&graph, &self.fixed).count();
        if count == 0 {
            return Ok(false);
        }
        let [a, b, c, moving] = paths(&graph, &self.fixed)
            .nth(rng.random_range(0..count))
            .unwrap();
        self.stats.repeat_draws += 1;
        let g = if rng.random::<bool>() {
            rel_pose(self.poses[a], self.poses[b])
        } else {
            rel_pose(self.poses[b], self.poses[a])
        };
        let target = Pose {
            position: self.poses[c].apply(g.position),
            orientation: quat_mul(self.poses[c].orientation, g.orientation),
        };
        let old = self.poses[moving];
        let noise: [f64; 6] = std::array::from_fn(|_| StandardNormal.sample(rng));
        let mean = drift(old, target, d);
        let step: [f64; 6] = std::array::from_fn(|i| mean[i] + noise[i]);
        let t = scale([step[0], step[1], step[2]], d.sigma_translation);
        let r = scale([step[3], step[4], step[5]], 0.5 * d.sigma_rotation);
        let new = Pose {
            position: add(old.position, t),
            orientation: quaternion(matmul(cayley(r), rotation(old.orientation))),
        };
        self.finish_dock(rng, moving, new, true, |mc| {
            let mut contacts: Vec<_> = mc
                .body_grid
                .near(&new.position)
                .filter(|&i| i != moving && mc.in_contact(moving, new, i))
                .collect();
            if !contacts.contains(&c) {
                return None;
            }
            contacts.sort_unstable();
            let reverse_count = if contacts == graph[moving] {
                count
            } else {
                for i in std::mem::take(&mut graph[moving]) {
                    graph[i].retain(|&j| j != moving);
                }
                for &i in &contacts {
                    graph[i].push(moving);
                }
                graph[moving] = contacts;
                paths(&graph, &mc.fixed).count()
            };
            // Opposite left Cayley increments have equal Haar Jacobians.
            let back = drift(new, target, d);
            let reverse_sq = (0..6).map(|i| (-step[i] - back[i]).powi(2)).sum();
            let forward_sq = noise.iter().map(|v| v * v).sum();
            Some((
                memory_core::path_log(reverse_sq, reverse_count as f64),
                memory_core::path_log(forward_sq, count as f64),
            ))
        })
    }

    // Each directed spectator path A-B-C supplies both C(A^-1 B) and
    // C(B^-1 A). Keep multiplicities: they count in both draw and density.
    pub(super) fn repeat_centers(&self, moving: usize) -> Vec<(Pose, f64)> {
        let mut centers = Vec::new();
        for (b, row) in self.contact.iter().enumerate() {
            if b == moving {
                continue;
            }
            let neighbors: Vec<_> = row
                .iter()
                .enumerate()
                .filter_map(|(i, &hit)| (hit && i != moving).then_some(i))
                .collect();
            if neighbors.len() < 2 {
                continue;
            }
            for &a in &neighbors {
                let ab = rel_pose(self.poses[a], self.poses[b]);
                let ba = crate::math::invert_relative_pose(ab);
                for &c in &neighbors {
                    if c == a {
                        continue;
                    }
                    let anchor = self.poses[c];
                    for g in [ab, ba] {
                        let pose = Pose {
                            position: anchor.apply(g.position),
                            orientation: quat_mul(anchor.orientation, g.orientation),
                        };
                        centers.push((pose, 1.));
                    }
                }
            }
        }
        centers
    }

    pub(super) fn repeat_log_density(
        &self,
        x: Pose,
        d: &DockSettings,
        centers: &[(Pose, f64)],
    ) -> f64 {
        let volume = 4. / 3. * std::f64::consts::PI * self.wall.radius.powi(3);
        let uniform = if crate::math::norm(x.position) <= self.wall.radius {
            -volume.ln()
        } else {
            f64::NEG_INFINITY
        };
        if centers.is_empty() {
            return uniform;
        }
        let u = d.uniform_weight;
        Self::gaussian_log_mixture(
            d,
            centers,
            centers.len() as f64,
            u,
            uniform + u.ln(),
            1,
            std::iter::once(x),
        )
    }

    /// Log proposal density with respect to translation volume and normalized Haar measure.
    pub fn repeat_dock_log_density(&self, moving: usize, x: Pose, d: &DockSettings) -> f64 {
        self.repeat_log_density(x, d, &self.repeat_centers(moving))
    }

    pub(super) fn repeat_insertion(
        &self,
        i: usize,
        p: Pose,
        contacts: impl Iterator<Item = usize> + Clone,
    ) -> f64 {
        let x = &self.poses;
        let mut sum = 0.;
        for j in contacts.clone() {
            for k in neighbors(&self.patch[j]).filter(|&k| k != i) {
                // i-j-k-l (endpoint) or l-i-j-k (internal); each path once.
                for l in neighbors(&self.patch[k]).filter(|&l| l != i && l != j) {
                    sum += score(p, x[j], x[k], x[l]);
                }
                for l in contacts.clone().filter(|&l| l != j && l != k) {
                    sum += score(x[l], p, x[j], x[k]);
                }
            }
        }
        sum
    }
}

pub(super) fn matrix(mat: &[Vec<PatchContact>], vertices: &[usize], x: &[Pose]) -> f64 {
    // A cluster update includes moved bodies and their old and new neighbors.
    // Every affected path thus has at least one middle vertex in this set.
    let mut sum = 0.;
    for &j in vertices {
        for k in neighbors(&mat[j]) {
            if k < j && vertices.contains(&k) {
                continue;
            }
            for i in neighbors(&mat[j]).filter(|&i| i != k) {
                for l in neighbors(&mat[k]).filter(|&l| l != j && l != i) {
                    sum += score(x[i], x[j], x[k], x[l]);
                }
            }
        }
    }
    sum
}
