//! Fixed-cell bulk diagnostic for endpoint mixtures; no wall, solvent or memory.
use super::*;
use crate::math::{Mat3, dot};
use rand::SeedableRng;
use std::{fs, path::Path};

pub mod basin;
pub mod exchange;
pub mod phase;
pub mod thermo;

#[derive(Clone, serde::Deserialize)]
struct Cell {
    matrix: Mat3,
    inverse: Mat3,
    poses: Vec<Pose>,
    #[serde(default)]
    degree: usize,
}

#[derive(Clone)]
struct Link {
    other: usize,
    energy: f64,
    shift: [f64; 2],
    patch: PatchContact,
    reverse: PatchContact,
}

struct Bulk {
    cell: Cell,
    kernel: MorphMc,
    reach: f64,
    epsilon: f64,
    hard: bool,
}

impl Bulk {
    // All cell heights exceed twice the interaction reach, so any interacting
    // image is unique and lies within the central fractional parallelepiped.
    fn candidates(&self, b: usize, p: Pose) -> Option<Vec<(usize, Pose, Pose)>> {
        let mut candidates = Vec::new();
        for (j, &other) in self.cell.poses.iter().enumerate() {
            if j == b {
                continue;
            }
            let (a, mut c) = if b < j { (p, other) } else { (other, p) };
            let d = sub(c.position, a.position);
            let shift = matvec(
                self.cell.matrix,
                matvec(self.cell.inverse, d).map(f64::round),
            );
            let dx = sub(d, shift);
            if dot(dx, dx) > self.reach * self.reach {
                continue;
            }
            c.position = sub(c.position, shift);
            if self.kernel.tree.overlaps(&Placed::new(a), &Placed::new(c)) {
                return None;
            }
            candidates.push((j, a, c));
        }
        Some(candidates)
    }

    fn links(&self, b: usize, p: Pose) -> Option<Vec<Link>> {
        let mut links = Vec::new();
        for (j, a, c) in self.candidates(b, p)? {
            let (count, chem, left, right) = self.kernel.well_chem_and_patch_between(a, c);
            if count == 0 && left.s == 0. {
                continue;
            }
            let (patch, reverse) = if b < j { (left, right) } else { (right, left) };
            links.push(Link {
                other: j,
                shift: [0.; 2],
                energy: if self.hard {
                    0.
                } else {
                    chem - self.epsilon * count as f64
                },
                patch,
                reverse,
            });
        }
        Some(links)
    }

    fn wedges(&self, links: &[Link]) -> f64 {
        if self.hard {
            return 0.;
        }
        let mut e = 0.;
        for (i, a) in links.iter().enumerate() {
            if a.patch.s > 0. {
                for b in &links[..i] {
                    if b.patch.s > 0. {
                        e += self.kernel.chem.endpoint_angle(&a.patch, &b.patch);
                    }
                }
            }
        }
        e
    }

    fn affected(&self, b: usize, links: &[Link], graph: &[Vec<Link>]) -> f64 {
        let mut e = self.wedges(links);
        for edge in links {
            e += edge.energy;
            if !self.hard && edge.reverse.s > 0. {
                for neighbor in &graph[edge.other] {
                    if neighbor.other != b && neighbor.patch.s > 0. {
                        e += self
                            .kernel
                            .chem
                            .endpoint_angle(&edge.reverse, &neighbor.patch);
                    }
                }
            }
        }
        e
    }

    fn rebuild(&self) -> Result<(Vec<Vec<Link>>, f64)> {
        self.try_rebuild()
            .ok_or_else(|| anyhow::anyhow!("bulk overlap"))
    }

    fn try_rebuild(&self) -> Option<(Vec<Vec<Link>>, f64)> {
        let mut graph = Vec::new();
        let mut total = 0.;
        for (i, &p) in self.cell.poses.iter().enumerate() {
            let row = self.links(i, p)?;
            total += self.wedges(&row) + row.iter().map(|l| l.energy).sum::<f64>() / 2.;
            graph.push(row);
        }
        Some((graph, total))
    }
}

fn replace_links(graph: &mut [Vec<Link>], b: usize, next: Vec<Link>) {
    for link in std::mem::take(&mut graph[b]) {
        graph[link.other].retain(|l| l.other != b);
    }
    for link in &next {
        graph[link.other].push(Link {
            other: b,
            energy: link.energy,
            shift: link.shift,
            patch: link.reverse.clone(),
            reverse: link.patch.clone(),
        });
    }
    graph[b] = next;
}

pub fn run(dir: &Path, arm: &str, seed: u64, sweeps: usize) -> Result<()> {
    let cell: Cell = serde_json::from_slice(&fs::read(dir.join("cell.json"))?)?;
    let tree = SphereTree::new(serde_json::from_slice(&fs::read(dir.join("shape.json"))?)?)?;
    let chem: ChemistryModel = serde_json::from_slice(&fs::read(dir.join("endpoint.json"))?)?;
    ensure!(!chem.interface_weights.is_empty() && !chem.endpoint_wedge.is_empty());
    ensure!(
        chem.endpoint_repeat == 0.,
        "periodic probe does not include four-body paths"
    );
    ensure!(matches!(arm, "hard" | "ml" | "well") && !cell.poses.is_empty());
    let width: f64 = if arm == "well" { 6. } else { 0. };
    let reach = 2. * tree.bound + width.max(4_f64);
    for (i, row) in matmul(cell.inverse, cell.matrix).iter().enumerate() {
        ensure!(
            norm(sub(*row, crate::math::IDENTITY[i])) < 1e-9
                && 2. * reach * norm(cell.inverse[i]) < 1.
        );
    }
    let kernel =
        crystal_balance::build_with_width(&tree, &chem, 1000., vec![cell.poses[0]], width)?;
    let mut bulk = Bulk {
        cell,
        kernel,
        reach,
        hard: arm == "hard",
        epsilon: 0.0008125,
    };
    let mut rng = StdRng::seed_from_u64(seed);
    let (mut graph, mut energy) = bulk.rebuild()?;
    let n = graph.len();
    ensure!(
        graph
            .iter()
            .all(|row| row.iter().filter(|l| l.patch.s > 0.).count() == bulk.cell.degree)
    );
    let mut accepted = 0;
    for sweep in 0..=sweeps {
        if sweep % 10 == 0 || sweep == sweeps {
            let edges: Vec<_> = graph
                .iter()
                .enumerate()
                .flat_map(|(i, row)| {
                    row.iter()
                        .filter(move |l| l.other > i && l.patch.s > 0.)
                        .map(move |l| (i, l.other))
                })
                .collect();
            println!(
                "{}",
                serde_json::json!({"sweep":sweep,"poses":bulk.cell.poses,"edges":edges,
                "energy":energy,"accepted":accepted})
            );
        }
        if sweep == sweeps {
            break;
        }
        for _ in 0..n {
            let b = rng.random_range(0..n);
            let old = bulk.cell.poses[b];
            let (st, sr) = if rng.random::<bool>() {
                (0.1, 1_f64)
            } else {
                (0.5, 4_f64)
            };
            let mut gaussian =
                |s: f64| std::array::from_fn(|_| s * rng.sample::<f64, _>(StandardNormal));
            let new = Pose {
                position: add(old.position, gaussian(st)),
                orientation: quaternion(matmul(
                    cayley(gaussian(sr.to_radians() / 2.)),
                    rotation(old.orientation),
                )),
            };
            let Some(next) = bulk.links(b, new) else {
                continue;
            };
            let de = bulk.affected(b, &next, &graph) - bulk.affected(b, &graph[b], &graph);
            if !accept_log_ratio(-de, &mut rng) {
                continue;
            }
            replace_links(&mut graph, b, next);
            bulk.cell.poses[b] = new;
            energy += de;
            accepted += 1;
        }
    }
    let (_, fresh) = bulk.rebuild()?;
    ensure!(
        (fresh - energy).abs() < 1e-7,
        "periodic energy drift: {fresh} vs {energy}"
    );
    Ok(())
}
