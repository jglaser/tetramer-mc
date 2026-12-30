//! Unrestrained periodic releases with a flexible bulk cell or a fixed slab box.
use super::*;
use crate::math::uniform_pose;

pub(super) fn volume(h: Mat3) -> f64 {
    h[0][0] * h[1][1] * h[2][2]
}

pub(super) fn inverse(h: Mat3) -> Mat3 {
    let [[a, b, c], [_, d, e], [_, _, f]] = h;
    [
        [1. / a, -b / (a * d), (b * e - c * d) / (a * d * f)],
        [0., 1. / d, -e / (d * f)],
        [0., 0., 1. / f],
    ]
}

pub(super) fn log_cell_ratio(n: usize, pressure: f64, v: f64, w: f64, de: f64) -> f64 {
    -de - pressure * (w - v) + (n + 1) as f64 * (w / v).ln()
}

pub(super) fn valid(h: Mat3, reach: f64) -> bool {
    let lengths = [h[0][0], h[1][1], h[2][2]];
    h[1][0] == 0.
        && h[2][0] == 0.
        && h[2][1] == 0.
        && lengths.iter().all(|&x| x.is_finite() && x > 0.)
        && (0..3).all(|i| (i + 1..3).all(|j| h[i][j].abs() <= h[i][i] * 0.5))
        && inverse(h).iter().all(|&r| 2. * reach * norm(r) < 1.)
}

pub(super) fn random_pose(h: Mat3, rng: &mut StdRng) -> Pose {
    let mut p = uniform_pose(rng, [1.; 3]);
    p.position = matvec(h, p.position);
    p
}

fn deform(
    bulk: &mut Bulk,
    graph: &mut Vec<Vec<Link>>,
    energy: &mut f64,
    pressure: f64,
    rng: &mut StdRng,
) -> bool {
    // Symmetric in log lengths and reduced tilts h_ij / h_ii.
    let mut h = bulk.cell.matrix;
    let i = rng.random_range(0..3);
    let width = [0.0005, 0.003, 0.025][rng.random_range(0..3)];
    let delta: f64 = rng.random_range(-width..width);
    if rng.random_bool(0.5) {
        h[i] = scale(h[i], delta.exp());
    } else {
        let (a, b) = [(0, 1), (0, 2), (1, 2)][i];
        h[a][b] += delta * h[a][a];
    }
    if !valid(h, bulk.reach) {
        return false;
    }
    let old = bulk.cell.clone();
    let map = matmul(h, old.inverse);
    bulk.cell.matrix = h;
    bulk.cell.inverse = inverse(h);
    for p in &mut bulk.cell.poses {
        p.position = matvec(map, p.position);
    }
    if let Some((new_graph, new_energy)) = bulk.try_rebuild() {
        let (v, w) = (volume(old.matrix), volume(h));
        // Flat dV, two log aspect ratios and three reduced tilts.
        let log_ratio = log_cell_ratio(graph.len(), pressure, v, w, new_energy - *energy);
        if accept_log_ratio(log_ratio, rng) {
            *energy = new_energy;
            *graph = new_graph;
            return true;
        }
    }
    bulk.cell = old;
    false
}

pub(super) fn load(dir: &Path, hard: bool) -> Result<Bulk> {
    let mut cell: Cell = serde_json::from_slice(&fs::read(dir.join("cell.json"))?)?;
    let tree = SphereTree::new(serde_json::from_slice(&fs::read(dir.join("shape.json"))?)?)?;
    let chem: ChemistryModel = serde_json::from_slice(&fs::read(dir.join("endpoint.json"))?)?;
    ensure!(
        !chem.interface_weights.is_empty()
            && !chem.endpoint_wedge.is_empty()
            && chem.endpoint_repeat == 0.
    );
    let reach = 2. * tree.bound + 4.;
    ensure!(
        valid(cell.matrix, reach),
        "invalid cell or insufficient minimum image height"
    );
    cell.inverse = inverse(cell.matrix);
    for p in &cell.poses {
        p.validate()?;
    }
    let origin = Pose {
        position: [0.; 3],
        orientation: [1., 0., 0., 0.],
    };
    let kernel = crystal_balance::build_with_width(&tree, &chem, 1000., vec![origin], 0.)?;
    Ok(Bulk {
        cell,
        kernel,
        reach,
        epsilon: 0.,
        hard,
    })
}

pub fn run(
    dir: &Path,
    seed: u64,
    sweeps: usize,
    pressure: Option<f64>,
    fill: usize,
    insertions: usize,
    hard: bool,
) -> Result<()> {
    ensure!(pressure.is_none_or(|p| p.is_finite() && p > 0.));
    let mut bulk = load(dir, hard)?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut probe = StdRng::seed_from_u64(seed ^ 0x749dfe25);
    for _ in 0..fill {
        let n = bulk.cell.poses.len();
        let p = (0..10000)
            .find_map(|_| {
                let p = random_pose(bulk.cell.matrix, &mut rng);
                bulk.links(n, p).map(|_| p)
            })
            .ok_or_else(|| anyhow::anyhow!("could not place molecule {n}"))?;
        bulk.cell.poses.push(p);
    }
    let (mut graph, mut energy) = bulk.rebuild()?;
    let n = graph.len();
    ensure!(n > 0);
    let (mut accepted, mut relocated, mut changes) = (0usize, 0usize, 0usize);
    for t in 0..=sweeps {
        if t % 25 == 0 || t == sweeps {
            let edges: Vec<_> = graph
                .iter()
                .enumerate()
                .flat_map(|(i, row)| {
                    row.iter()
                        .filter(move |l| l.other > i && l.patch.s > 0.)
                        .map(move |l| (i, l.other))
                })
                .collect();
            let mut costs = Vec::new();
            for _ in 0..insertions {
                let p = random_pose(bulk.cell.matrix, &mut probe);
                if let Some(next) = bulk.links(n, p) {
                    costs.push(bulk.affected(n, &next, &graph));
                }
            }
            println!(
                "{}",
                serde_json::json!({"sweep":t,"poses":bulk.cell.poses,"matrix":bulk.cell.matrix,
                "edges":edges,"energy":energy,"accepted":accepted,"relocated":relocated,
                "changes":changes,"trials":insertions,"costs":costs})
            );
        }
        if t == sweeps {
            break;
        }
        for _ in 0..n {
            let b = rng.random_range(0..n);
            let old = bulk.cell.poses[b];
            let jump = rng.random_bool(0.1);
            let new = if jump {
                random_pose(bulk.cell.matrix, &mut rng)
            } else {
                let (st, sr) = if rng.random::<bool>() {
                    (0.1, 1_f64)
                } else {
                    (0.5, 4_f64)
                };
                let mut gaussian =
                    |s: f64| std::array::from_fn(|_| s * rng.sample::<f64, _>(StandardNormal));
                Pose {
                    position: add(old.position, gaussian(st)),
                    orientation: quaternion(matmul(
                        cayley(gaussian(sr.to_radians() / 2.)),
                        rotation(old.orientation),
                    )),
                }
            };
            let Some(next) = bulk.links(b, new) else {
                continue;
            };
            let de = bulk.affected(b, &next, &graph) - bulk.affected(b, &graph[b], &graph);
            if accept_log_ratio(-de, &mut rng) {
                replace_links(&mut graph, b, next);
                bulk.cell.poses[b] = new;
                energy += de;
                accepted += 1;
                relocated += usize::from(jump);
            }
        }
        if let Some(p) = pressure {
            changes += usize::from(deform(&mut bulk, &mut graph, &mut energy, p, &mut rng));
        }
    }
    let (_, fresh) = bulk.rebuild()?;
    ensure!((fresh - energy).abs() < 1e-7, "periodic energy drift");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skew_cell_heights_and_fractional_round_trip() {
        let h = [[20., 9., -8.], [0., 20., 7.], [0., 0., 20.]];
        assert!(!valid(h, 9.));
        assert!(valid(h, 7.));
        let x = [0.9, -0.4, 1.2];
        assert!(norm(sub(matvec(inverse(h), matvec(h, x)), x)) < 1e-12);
    }

    #[test]
    fn log_volume_move_includes_measure_and_reverses() {
        let forward = log_cell_ratio(2, 0.1, 10., 20., -1.);
        assert!((forward.exp() - 8.).abs() < 1e-12);
        assert!((forward + log_cell_ratio(2, 0.1, 20., 10., 1.)).abs() < 1e-12);
    }
}
