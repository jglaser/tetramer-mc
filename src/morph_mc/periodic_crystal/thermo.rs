//! Absolute reference windows and reversible chemistry coupling for phase comparisons.
use super::phase::{inverse, log_cell_ratio, random_pose, volume};
use super::*;
use rand::seq::SliceRandom;

#[derive(serde::Deserialize)]
struct Schedule {
    burn: usize,
    samples: usize,
    // No pressure: one molecule's position is anchored in a periodic crystal.
    pressure: Option<f64>,
    count: Option<usize>,
    springs: Option<Vec<f64>>,
    coupling: Option<Vec<f64>>,
    insertions: Option<usize>,
    #[serde(default)]
    fine_volume: bool,
    #[serde(default)]
    cut_volume: bool,
    #[serde(default)]
    refresh: bool,
}

pub(super) fn cube(v: f64) -> Mat3 {
    let a = v.cbrt();
    [[a, 0., 0.], [0., a, 0.], [0., 0., a]]
}

// Squared displacement in A^2 with a 20 A angular lever arm.
pub(super) fn spring(p: Pose, center: Pose) -> Option<f64> {
    let dx = sub(p.position, center.position);
    let r2 = dot(dx, dx);
    let q: f64 = p
        .orientation
        .iter()
        .zip(center.orientation)
        .map(|(a, b)| a * b)
        .sum();
    let theta = 2. * q.abs().min(1.).acos();
    (r2 <= 9. && theta <= 10_f64.to_radians()).then_some(0.5 * (r2 + (20. * theta).powi(2)))
}

// Propose from exp(-k H) relative to translation and Haar measure. A rejected
// Gaussian draw is a self-loop, not a fallback to a different proposal.
fn spring_draw(center: Pose, anchor: bool, k: f64, rng: &mut StdRng) -> Option<Pose> {
    let mut noise = || std::array::from_fn(|_| rng.sample::<f64, _>(StandardNormal) / k.sqrt());
    let position = if anchor {
        center.position
    } else {
        add(center.position, noise())
    };
    let axis = scale(noise(), 1. / 20.);
    let half = 0.5 * dot(axis, axis).sqrt();
    if half > 5_f64.to_radians() {
        return None;
    }
    let sinc = if half == 0. { 1. } else { half.sin() / half };
    if rng.random::<f64>() >= sinc * sinc {
        return None;
    }
    let c = scale(axis, 0.5 * sinc / half.cos());
    Some(Pose {
        position,
        orientation: quaternion(matmul(cayley(c), rotation(center.orientation))),
    })
}

fn rebuild(b: &Bulk) -> Option<(Vec<Vec<Link>>, f64)> {
    if !b.hard {
        return b.try_rebuild();
    }
    for (i, &p) in b.cell.poses.iter().enumerate() {
        b.candidates(i, p)?;
    }
    Some((vec![vec![]; b.cell.poses.len()], 0.))
}

fn resize(
    b: &mut Bulk,
    graph: &mut Vec<Vec<Link>>,
    u: &mut f64,
    s: &Schedule,
    beta: f64,
    rng: &mut StdRng,
) {
    let v = volume(b.cell.matrix);
    let cut = s.cut_volume && rng.random_bool(0.5);
    let width: f64 = if cut {
        0.15
    } else if s.fine_volume {
        [0.0003, 0.003, 0.03, 0.25][rng.random_range(0..4)]
    } else if rng.random::<bool>() {
        0.03
    } else {
        0.25
    };
    let w = v * rng.random_range(-width..width).exp();
    if w <= (2. * b.reach).powi(3) {
        return;
    }
    let old = b.cell.clone();
    b.cell.matrix = cube(w);
    b.cell.inverse = inverse(b.cell.matrix);
    if cut {
        // Keep Cartesian offsets from a random fractional origin. The inverse
        // uses the same origin; reject if any offset would wrap in the new box.
        let origin: Vec3 = std::array::from_fn(|_| rng.random());
        let (l, next) = (old.matrix[0][0], b.cell.matrix[0][0]);
        for p in &mut b.cell.poses {
            let dx = sub(p.position, scale(origin, l)).map(|x| x - l * (x / l).round());
            if dx.iter().any(|x| x.abs() >= next / 2.) {
                b.cell = old;
                return;
            }
            p.position = add(scale(origin, next), dx);
        }
    } else {
        for p in &mut b.cell.poses {
            p.position = scale(p.position, (w / v).cbrt());
        }
    }
    if let Some((g, e)) = rebuild(b) {
        // A cut has unit Cartesian Jacobian. Both proposals are symmetric in log V.
        let scaled = if cut { 0 } else { graph.len() };
        if accept_log_ratio(
            log_cell_ratio(scaled, s.pressure.unwrap(), v, w, beta * (e - *u)),
            rng,
        ) {
            *graph = g;
            *u = e;
            return;
        }
    }
    b.cell = old;
}

pub fn run(dir: &Path, schedule: &Path, seed: u64) -> Result<()> {
    let s: Schedule = serde_json::from_slice(&fs::read(schedule)?)?;
    let hard = s.coupling.is_none();
    let mut b = phase::load(dir, hard)?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut probe = StdRng::seed_from_u64(seed ^ 0x5419abd);
    let crystal = s.pressure.is_none();
    ensure!(s.samples > 0 && (!hard || !crystal || s.springs.is_some()));
    ensure!(crystal || s.springs.is_none());
    ensure!(!s.refresh || s.springs.is_some());
    if let (Some(k), Some(beta)) = (&s.springs, &s.coupling) {
        ensure!(k.len() == beta.len() && k.iter().all(|x| *x >= 0.));
    }
    ensure!(s.insertions.is_some() == (hard && !crystal));
    let vmin = (2. * b.reach).powi(3);
    if let Some(p) = s.pressure {
        let n = s.count.unwrap_or_default();
        ensure!(p > 0. && n > 0);
        b.cell.poses.clear();
        b.cell.matrix = cube(vmin + (n + 1) as f64 / p + n as f64 * 400000.);
        b.cell.inverse = inverse(b.cell.matrix);
        for i in 0..n {
            let pose = (0..10000)
                .find_map(|_| {
                    let q = random_pose(b.cell.matrix, &mut rng);
                    b.candidates(i, q).map(|_| q)
                })
                .ok_or_else(|| anyhow::anyhow!("fluid placement failed"))?;
            b.cell.poses.push(pose);
        }
    }
    let centers = b.cell.poses.clone();
    let n = centers.len();
    ensure!(n > 0);
    let (mut graph, mut u) = rebuild(&b).ok_or_else(|| anyhow::anyhow!("reference overlap"))?;
    let mut order: Vec<_> = (0..n).collect();
    let path = s
        .coupling
        .as_deref()
        .or(s.springs.as_deref())
        .unwrap_or(&[0.]);
    ensure!(!path.is_empty());
    for (index, &value) in path.iter().enumerate() {
        ensure!(value >= 0. && (hard || value <= 1.));
        let k = s.springs.as_ref().map_or(0., |springs| springs[index]);
        let beta = if hard { 0. } else { value };
        let mut samples = Vec::new();
        let mut accepted = 0;
        let mut changes = 0;
        for step in 0..s.burn + s.samples {
            order.shuffle(&mut rng);
            for &i in &order {
                let old = b.cell.poses[i];
                let refresh = s.refresh && k >= 0.25 && rng.random_bool(0.5);
                let trial = if refresh {
                    let Some(q) = spring_draw(centers[i], i == 0, k, &mut rng) else {
                        continue;
                    };
                    q
                } else if !crystal && rng.random_bool(0.35) {
                    random_pose(b.cell.matrix, &mut rng)
                } else {
                    let width = if crystal { 1. / (1. + k).sqrt() } else { 3. };
                    let d = width * [0.05, 0.22, 0.85, 1.6][rng.random_range(0..4)];
                    let mut noise =
                        |a: f64| std::array::from_fn(|_| a * rng.sample::<f64, _>(StandardNormal));
                    Pose {
                        position: if crystal && i == 0 {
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
                let bias = if crystal {
                    let Some(h) = spring(trial, centers[i]) else {
                        continue;
                    };
                    if refresh {
                        0.
                    } else {
                        k * (h - spring(old, centers[i]).unwrap())
                    }
                } else {
                    0.
                };
                if hard {
                    if !accept_log_ratio(-bias, &mut rng) || b.candidates(i, trial).is_none() {
                        continue;
                    }
                } else {
                    let Some(next) = b.links(i, trial) else {
                        continue;
                    };
                    let de = b.affected(i, &next, &graph) - b.affected(i, &graph[i], &graph);
                    if !accept_log_ratio(-beta * de - bias, &mut rng) {
                        continue;
                    }
                    replace_links(&mut graph, i, next);
                    u += de;
                }
                b.cell.poses[i] = trial;
                accepted += 1;
            }
            if !crystal {
                let v = volume(b.cell.matrix);
                resize(&mut b, &mut graph, &mut u, &s, beta, &mut rng);
                changes += usize::from(v != volume(b.cell.matrix));
            }
            if step < s.burn {
                continue;
            }
            let v = volume(b.cell.matrix);
            let obs = if let Some(trials) = s.insertions {
                ensure!(trials > 0);
                let hits = (0..trials)
                    .filter(|_| {
                        b.candidates(n, random_pose(b.cell.matrix, &mut probe))
                            .is_some()
                    })
                    .count();
                v / (n + 1) as f64 * hits as f64 / trials as f64
            } else if s.springs.is_some() {
                b.cell
                    .poses
                    .iter()
                    .zip(&centers)
                    .map(|(&q, &c)| spring(q, c).unwrap())
                    .sum::<f64>()
                    / n as f64
            } else {
                u / n as f64
            };
            samples.push([
                obs,
                v / n as f64,
                graph.iter().map(Vec::len).sum::<usize>() as f64 / n as f64,
                u / n as f64,
            ]);
        }
        println!(
            "{}",
            serde_json::json!({"value":value,"spring":k,"n":n,"vmin":vmin,"samples":samples,
            "accepted":accepted,"changes":changes})
        );
    }
    let (_, fresh) = b.rebuild()?;
    ensure!((fresh - u).abs() < 1e-7, "energy drift");
    Ok(())
}
