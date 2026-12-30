use super::{MorphMc, PatchContact, Pose, quat_abs_dot, quat_conj, quat_mul};
use crate::math::{dot, sub};

// Compare both directions so reversing a path cannot change its energy.
fn score(a: Pose, b: Pose, c: Pose, d: Pose) -> f64 {
    let ab = quat_mul(quat_conj(a.orientation), b.orientation);
    let cd = quat_mul(quat_conj(c.orientation), d.orientation);
    let kernel = |c: Pose, d: Pose, q| {
        let s = 1. - quat_abs_dot(ab, q).min(1.).powi(2);
        let u = sub(a.inverse(b.position), c.inverse(d.position));
        let v = sub(b.inverse(a.position), d.inverse(c.position));
        let r2 = (dot(u, u) + dot(v, v)) / 2.;
        (-0.5 * (r2 / 16. + 4. * s / 15_f64.to_radians().powi(2))).exp()
    };
    kernel(c, d, cd).max(kernel(d, c, quat_conj(cd)))
}

fn neighbors(row: &[PatchContact]) -> impl Iterator<Item = usize> + '_ {
    row.iter()
        .enumerate()
        .filter_map(|(i, p)| (p.s > 0.).then_some(i))
}

impl MorphMc {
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
