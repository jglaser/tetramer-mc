//! Two linear alchemical paths sharing a B1 replica. Swap Hamiltonian labels,
//! never coordinates, so volume, hard constraints and the P1 anchor stay fixed.
use super::phase::{inverse, log_cell_ratio, random_pose, volume};
use super::thermo::{cube, spring};
use super::*;
use rand::seq::SliceRandom;

#[derive(serde::Deserialize)]
struct Schedule {
    pressure: Option<f64>,
    intervals: usize,
    preparation: usize,
    rounds: usize,
    stride: usize,
    anneal: bool,
}

struct Fields {
    weights: [Vec<f64>; 2],
    offset: [f64; 2],
}

fn row(b: &Bulk, fields: &Fields, i: usize, trial: Pose) -> Option<Vec<Link>> {
    let mc = &b.kernel;
    let mut out = Vec::new();
    let mut active = Vec::new();
    let mut ids = Vec::new();
    for (j, p, q) in b.candidates(i, trial)? {
        let r = matmul(transpose(rotation(q.orientation)), rotation(p.orientation));
        let t = q.inverse(p.position);
        let u = p.inverse(q.position);
        active.clear();
        mc.tree.active_atoms_in_frame(&r, &t, &u, 4., &mut active);
        if active.is_empty() {
            continue;
        }
        ids.clear();
        let Some((energy, patches)) = mc.chem.endpoint_with_incidence(
            &mc.centers,
            &mc.template_grid,
            &active,
            Some((&mc.body_normals, r)),
            None,
            Some(&mut ids),
        ) else {
            continue;
        };
        // Repeated atom labels on either molecule contribute to the same norm.
        let norm2: usize = ids
            .iter()
            .map(|a| ids.iter().filter(|b| *b == a).count())
            .sum();
        let shift = std::array::from_fn(|k| {
            fields.offset[k]
                - ids.iter().map(|&a| fields.weights[k][a]).sum::<f64>() / (norm2 as f64).sqrt()
        });
        let patch = |k: usize, u| PatchContact {
            s: 1.,
            u,
            interface: Some(Arc::new(patches[k])),
            ..Default::default()
        };
        let (left, right) = (patch(0, u), patch(1, t));
        let (patch, reverse) = if i < j { (left, right) } else { (right, left) };
        out.push(Link {
            other: j,
            energy,
            shift,
            patch,
            reverse,
        });
    }
    Some(out)
}

fn sums(links: &[Link]) -> [f64; 2] {
    std::array::from_fn(|k| links.iter().map(|l| l.shift[k]).sum())
}

fn rebuild(b: &Bulk, fields: &Fields) -> Option<(Vec<Vec<Link>>, [f64; 3])> {
    let mut graph = Vec::new();
    let mut total = [0.; 3];
    for (i, &p) in b.cell.poses.iter().enumerate() {
        let links = row(b, fields, i, p)?;
        total[0] += b.wedges(&links) + 0.5 * links.iter().map(|l| l.energy).sum::<f64>();
        for (k, v) in sums(&links).into_iter().enumerate() {
            total[k + 1] += 0.5 * v
        }
        graph.push(links);
    }
    Some((graph, total))
}

fn potential(e: [f64; 3], lambda: f64) -> f64 {
    e[0] + lambda.abs() * e[if lambda < 0. { 1 } else { 2 }]
}

fn swap_log_ratio(x: [f64; 3], y: [f64; 3], left: f64, right: f64) -> f64 {
    let delta = |e| potential(e, right) - potential(e, left);
    delta(y) - delta(x)
}

#[test]
fn swap_uses_old_energy_minus_new_energy() {
    let (x, y) = ([7., 2., -3.], [-4., -6., 5.]);
    for (left, right) in [(-0.5, 0.), (0., 0.5)] {
        let old = potential(x, left) + potential(y, right);
        let new = potential(y, left) + potential(x, right);
        assert_eq!(swap_log_ratio(x, y, left, right), old - new);
        assert_eq!(swap_log_ratio(y, x, left, right), new - old);
    }
}

struct Walker {
    bulk: Bulk,
    graph: Vec<Vec<Link>>,
    energy: [f64; 3],
    rng: StdRng,
    label: usize,
    changes: usize,
}

impl Walker {
    fn sweep(
        &mut self,
        fields: &Fields,
        centers: &[Pose],
        pressure: Option<f64>,
        lambda: f64,
        beta: f64,
    ) {
        let n = centers.len();
        let b = &mut self.bulk;
        let rng = &mut self.rng;
        let mut order: Vec<_> = (0..n).collect();
        order.shuffle(rng);
        for i in order {
            let old = b.cell.poses[i];
            let trial = if pressure.is_some() && rng.random_bool(0.2) {
                random_pose(b.cell.matrix, rng)
            } else {
                let d = [0.03, 0.1, 0.35, 1., 3.][rng.random_range(0..5)];
                let mut noise =
                    |a: f64| std::array::from_fn(|_| a * rng.sample::<f64, _>(StandardNormal));
                Pose {
                    position: if i == 0 && pressure.is_none() {
                        old.position
                    } else {
                        add(old.position, noise(d))
                    },
                    orientation: quaternion(matmul(
                        cayley(noise(d / 40.)),
                        rotation(old.orientation),
                    )),
                }
            };
            if pressure.is_none() && spring(trial, centers[i]).is_none() {
                continue;
            }
            let Some(next) = row(b, fields, i, trial) else {
                continue;
            };
            let u = b.affected(i, &next, &self.graph) - b.affected(i, &self.graph[i], &self.graph);
            let (a, c) = (sums(&next), sums(&self.graph[i]));
            let de = [u, a[0] - c[0], a[1] - c[1]];
            if accept_log_ratio(-beta * potential(de, lambda), rng) {
                b.cell.poses[i] = trial;
                replace_links(&mut self.graph, i, next);
                for (x, v) in self.energy.iter_mut().zip(de) {
                    *x += v
                }
            }
        }
        let Some(p) = pressure else { return };
        let v = volume(b.cell.matrix);
        let width: f64 = [0.0003, 0.003, 0.03, 0.25][rng.random_range(0..4)];
        let w = v * rng.random_range(-width..width).exp();
        if w <= (2. * b.reach).powi(3) {
            return;
        }
        let old = b.cell.clone();
        b.cell.matrix = cube(w);
        b.cell.inverse = inverse(b.cell.matrix);
        for pose in &mut b.cell.poses {
            pose.position = scale(pose.position, (w / v).cbrt());
        }
        if let Some((graph, e)) = rebuild(b, fields) {
            let de = potential(e, lambda) - potential(self.energy, lambda);
            if accept_log_ratio(log_cell_ratio(n, p, v, w, beta * de), rng) {
                self.graph = graph;
                self.energy = e;
                self.changes += 1;
                return;
            }
        }
        b.cell = old;
    }
}

pub fn run(dir: &Path, schedule: &Path, seed: u64) -> Result<()> {
    let s: Schedule = serde_json::from_slice(&fs::read(schedule)?)?;
    ensure!(s.intervals > 0 && s.rounds > 0 && s.stride > 0 && s.pressure.is_none_or(|p| p > 0.));
    let base = phase::load(dir, false)?;
    let centers = base.cell.poses.clone();
    let n = centers.len();
    let chem = &base.kernel.chem;
    ensure!(n > 0 && chem.interface_field.is_empty() && chem.endpoint_orientation.is_some());
    let mut endpoints: [ChemistryModel; 2] =
        serde_json::from_slice(&fs::read(dir.join("fields.json"))?)?;
    let reference: ChemistryModel = serde_json::from_slice(&fs::read(dir.join("endpoint.json"))?)?;
    let weights = endpoints
        .each_mut()
        .map(|e| std::mem::take(&mut e.interface_field));
    let offset = endpoints.each_mut().map(|e| {
        std::mem::replace(&mut e.interface_offset, chem.interface_offset) - chem.interface_offset
    });
    for endpoint in endpoints {
        ensure!(
            serde_json::to_value(endpoint)? == serde_json::to_value(&reference)?,
            "nonlinear endpoint mismatch"
        );
    }
    let fields = Fields { offset, weights };
    ensure!(
        fields
            .weights
            .iter()
            .all(|w| w.len() == base.kernel.centers.len())
    );
    let mut rng = StdRng::seed_from_u64(seed);
    let h = s.intervals;
    let lambda = |i: usize| (i as f64 - h as f64) / h as f64;
    let mut walkers = Vec::new();
    for label in 0..=2 * h {
        let mut b = phase::load(dir, false)?;
        let mut local = StdRng::seed_from_u64(rng.random());
        if let Some(p) = s.pressure {
            b.cell.poses.clear();
            let v = (2. * b.reach).powi(3) + (n + 1) as f64 / p + n as f64 * 400000.;
            b.cell.matrix = cube(v);
            b.cell.inverse = inverse(b.cell.matrix);
            for i in 0..n {
                let q = (0..10000)
                    .find_map(|_| {
                        let q = random_pose(b.cell.matrix, &mut local);
                        b.candidates(i, q).map(|_| q)
                    })
                    .ok_or_else(|| anyhow::anyhow!("fluid fill failed"))?;
                b.cell.poses.push(q);
            }
        }
        let (graph, energy) =
            rebuild(&b, &fields).ok_or_else(|| anyhow::anyhow!("initial overlap"))?;
        walkers.push(Walker {
            bulk: b,
            graph,
            energy,
            rng: local,
            label,
            changes: 0,
        });
    }
    let mut ids: Vec<_> = (0..walkers.len()).collect();
    for round in 0..s.rounds {
        std::thread::scope(|scope| {
            for w in &mut walkers {
                scope.spawn(|| {
                    let l = lambda(w.label);
                    if round == 0 {
                        for i in 0..s.preparation {
                            let beta = if s.anneal {
                                (2. * i as f64 / s.preparation as f64 - 1.).max(0.)
                            } else {
                                1.
                            };
                            w.sweep(
                                &fields,
                                &centers,
                                s.pressure,
                                if s.anneal { l } else { 0. },
                                beta,
                            );
                        }
                    }
                    w.changes = 0;
                    for _ in 0..s.stride {
                        w.sweep(&fields, &centers, s.pressure, l, 1.);
                    }
                });
            }
        });
        let data: Vec<_> = ids
            .iter()
            .map(|&id| {
                let w = &walkers[id];
                [
                    id as f64,
                    w.energy[0],
                    w.energy[1],
                    w.energy[2],
                    volume(w.bulk.cell.matrix) / n as f64,
                    w.graph.iter().map(Vec::len).sum::<usize>() as f64 / n as f64,
                    w.changes as f64,
                ]
            })
            .collect();
        println!("{}", serde_json::to_string(&data)?);
        for i in (round % 2..2 * h).step_by(2) {
            let (x, y) = (walkers[ids[i]].energy, walkers[ids[i + 1]].energy);
            if accept_log_ratio(swap_log_ratio(x, y, lambda(i), lambda(i + 1)), &mut rng) {
                ids.swap(i, i + 1);
                walkers[ids[i]].label = i;
                walkers[ids[i + 1]].label = i + 1;
            }
        }
    }
    // Verify the accumulated linear energies against the production kernel.
    for w in &mut walkers {
        for k in 0..3 {
            if k > 0 {
                w.bulk
                    .kernel
                    .chem
                    .interface_field
                    .clone_from(&fields.weights[k - 1]);
                w.bulk.kernel.chem.interface_offset = chem.interface_offset + fields.offset[k - 1];
            }
            let (_, fresh) = w.bulk.rebuild()?;
            let predicted = w.energy[0] + if k == 0 { 0. } else { w.energy[k] };
            ensure!(
                (fresh - predicted).abs() < 1e-7,
                "field energy drift {fresh} {predicted}"
            );
        }
    }
    Ok(())
}
