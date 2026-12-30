//! Sequential Monte Carlo for a joint finite-fragment pose integral.
use super::*;
use rand::seq::SliceRandom;

const RADIUS: f64 = 0.75;
const ANGLE: f64 = 3_f64.to_radians();

// A pair of atoms can approach by at most twice the maximum displacement
// of one atom in its pose cap. Keep the candidate atoms of the lower index
// molecule in the same order as the production traversal.
fn candidates(mc: &MorphMc, centers: &[Pose]) -> Vec<Vec<Vec<usize>>> {
    let reach = 4. + 2. * RADIUS + 4. * mc.tree.bound * (ANGLE / 2.).sin();
    let mut ids = vec![vec![Vec::new(); centers.len()]; centers.len()];
    let mut atoms = Vec::new();
    for (i, &p) in centers.iter().enumerate() {
        for (j, &q) in centers.iter().enumerate().skip(i + 1) {
            let r = matmul(transpose(rotation(q.orientation)), rotation(p.orientation));
            mc.tree.active_atoms_in_frame(
                &r,
                &q.inverse(p.position),
                &p.inverse(q.position),
                reach,
                &mut atoms,
            );
            for &(k, y) in &atoms {
                if mc
                    .template_grid
                    .near_within(&y, reach)
                    .any(|l| norm(sub(y, mc.centers[l])) <= reach)
                {
                    ids[i][j].push(k);
                }
            }
        }
    }
    ids
}

fn links(
    mc: &MorphMc,
    ids: &[Vec<Vec<usize>>],
    poses: &[Pose],
    b: usize,
    trial: Pose,
) -> Option<Vec<Link>> {
    let mut out = Vec::new();
    for (j, &other) in poses.iter().enumerate() {
        let atoms = &ids[b.min(j)][b.max(j)];
        if atoms.is_empty() {
            continue;
        }
        let (p, q) = if b < j {
            (trial, other)
        } else {
            (other, trial)
        };
        if mc.tree.overlaps(&Placed::new(p), &Placed::new(q)) {
            return None;
        }
        let r = matmul(transpose(rotation(q.orientation)), rotation(p.orientation));
        let t = q.inverse(p.position);
        let active: Vec<_> = atoms
            .iter()
            .map(|&k| (k, add(matvec(r, mc.centers[k]), t)))
            .collect();
        if let Some((energy, patches)) = mc.chem.endpoint_contact(
            &mc.centers,
            &mc.template_grid,
            &active,
            Some((&mc.body_normals, r)),
        ) {
            let patch = |k: usize, u| PatchContact {
                s: 1.,
                u,
                interface: Some(Arc::new(patches[k])),
                ..Default::default()
            };
            let (a, c) = (patch(0, p.inverse(q.position)), patch(1, t));
            let (patch, reverse) = if b < j { (a, c) } else { (c, a) };
            out.push(Link {
                other: j,
                shift: [0.; 2],
                energy,
                patch,
                reverse,
            });
        }
    }
    Some(out)
}

#[derive(Clone, Default)]
struct Particle {
    poses: Vec<Pose>,
    graph: Vec<Vec<Link>>,
    energy: f64,
}

fn draw(center: Pose, rng: &mut StdRng) -> Pose {
    crystal_balance::draw_caps(rng, center, &[(RADIUS, ANGLE, 1.)], 1).0
}

// Systematic resampling. The mean incremental weight, not the weight of
// the survivors, multiplies the partition function estimate.
fn resample(pop: &mut Vec<Particle>, logw: &[f64], rng: &mut StdRng) -> Result<(f64, f64)> {
    let peak = logw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    ensure!(peak.is_finite(), "all basin particles lost");
    let w: Vec<_> = logw.iter().map(|x| (x - peak).exp()).collect();
    let sum: f64 = w.iter().sum();
    let ess = sum * sum / w.iter().map(|v| v * v).sum::<f64>();
    let stride = sum / pop.len() as f64;
    let offset = rng.random::<f64>();
    let mut j = 0;
    let mut cdf = w[0];
    *pop = (0..pop.len())
        .map(|i| {
            let target = (i as f64 + offset) * stride;
            while cdf <= target && j + 1 < w.len() {
                j += 1;
                cdf += w[j];
            }
            pop[j].clone()
        })
        .collect();
    Ok((peak + stride.ln(), ess))
}

pub fn run(dir: &Path, reference: &Path, seed: u64, particles: usize, steps: usize) -> Result<()> {
    run_with_incidence(dir, reference, seed, particles, steps, false)
}

fn incidence(mc: &MorphMc, state: &Particle) -> Result<Vec<(usize, usize, Vec<usize>)>> {
    let mut edges = Vec::new();
    let mut active = Vec::new();
    for (i, links) in state.graph.iter().enumerate() {
        for link in links.iter().filter(|link| link.other > i) {
            let j = link.other;
            let (p, q) = (state.poses[i], state.poses[j]);
            let r = matmul(transpose(rotation(q.orientation)), rotation(p.orientation));
            mc.tree.active_atoms_in_frame(
                &r,
                &q.inverse(p.position),
                &p.inverse(q.position),
                4.,
                &mut active,
            );
            let mut atoms = Vec::new();
            let (energy, _) = mc
                .chem
                .endpoint_with_incidence(
                    &mc.centers,
                    &mc.template_grid,
                    &active,
                    None,
                    None,
                    Some(&mut atoms),
                )
                .ok_or_else(|| anyhow::anyhow!("missing sampled contact"))?;
            ensure!(!atoms.is_empty() && (energy - link.energy).abs() < 1e-7);
            edges.push((i, j, atoms));
        }
    }
    Ok(edges)
}

pub fn run_with_incidence(
    dir: &Path,
    reference: &Path,
    seed: u64,
    particles: usize,
    steps: usize,
    emit_incidence: bool,
) -> Result<()> {
    let centers: Vec<Pose> = serde_json::from_slice(&fs::read(reference)?)?;
    let tree = SphereTree::new(serde_json::from_slice(&fs::read(dir.join("shape.json"))?)?)?;
    let chem: ChemistryModel = serde_json::from_slice(&fs::read(dir.join("endpoint.json"))?)?;
    ensure!(particles > 0 && steps > 0 && !centers.is_empty());
    ensure!(!chem.interface_weights.is_empty() && !chem.endpoint_wedge.is_empty());
    ensure!(chem.endpoint_repeat == 0.);
    ensure!(chem.endpoint_orientation.is_some() && tree.shape.atoms.iter().all(|a| a.radius <= 2.));
    for p in &centers {
        p.validate()?;
    }
    // Only the central image is used. Check the graph energy against the
    // ordinary nonperiodic production kernel before any perturbation.
    let kernel = crystal_balance::build_with_width(&tree, &chem, 1000., centers.clone(), 0.)?;
    let mut bulk = Bulk {
        cell: Cell {
            matrix: [[0.; 3]; 3],
            inverse: [[0.; 3]; 3],
            poses: centers.clone(),
            degree: 0,
        },
        kernel,
        reach: 2. * tree.bound + 4.,
        epsilon: 0.,
        hard: false,
    };
    let (_, initial) = bulk.rebuild()?;
    ensure!(
        (initial - bulk.kernel.chem_energy()).abs() < 1e-7,
        "reference energy mismatch"
    );
    let mut rng = StdRng::seed_from_u64(seed);
    let ids = candidates(&bulk.kernel, &centers);
    let mut pop = vec![Particle::default(); particles];
    let mut hard = 0.;
    let mut min_ess = particles as f64;
    // Insert one site at a time into the hard reference ensemble. Count
    // rejected insertions, including parents with no valid child.
    for (i, &center) in centers.iter().enumerate() {
        let mut logw = Vec::with_capacity(particles);
        for state in &mut pop {
            let mut valid = 0;
            let mut chosen = None;
            for _ in 0..4 {
                let p = draw(center, &mut rng);
                if let Some(links) = links(&bulk.kernel, &ids, &state.poses, i, p) {
                    valid += 1;
                    if rng.random_range(0..valid) == 0 {
                        chosen = Some((p, links));
                    }
                }
            }
            if let Some((p, links)) = chosen {
                state.poses.push(p);
                state.graph.push(Vec::new());
                state.energy += bulk.affected(i, &links, &state.graph);
                replace_links(&mut state.graph, i, links);
            }
            logw.push((valid as f64 / 4.).ln());
        }
        let (z, ess) = resample(&mut pop, &logw, &mut rng)?;
        hard += z;
        min_ess = min_ess.min(ess);
    }
    let mut log_z = hard;
    let mut accepted = 0;
    let mut order: Vec<_> = (0..centers.len()).collect();
    for k in 1..=steps {
        let beta = k as f64 / steps as f64;
        let logw: Vec<_> = pop.iter().map(|s| -s.energy / steps as f64).collect();
        let (z, ess) = resample(&mut pop, &logw, &mut rng)?;
        log_z += z;
        min_ess = min_ess.min(ess);
        for state in &mut pop {
            order.shuffle(&mut rng);
            for &i in &order {
                let p = draw(centers[i], &mut rng);
                let Some(next) = links(&bulk.kernel, &ids, &state.poses, i, p) else {
                    continue;
                };
                let de = bulk.affected(i, &next, &state.graph)
                    - bulk.affected(i, &state.graph[i], &state.graph);
                if accept_log_ratio(-beta * de, &mut rng) {
                    replace_links(&mut state.graph, i, next);
                    state.poses[i] = p;
                    state.energy += de;
                    accepted += 1;
                }
            }
        }
    }
    for state in &pop {
        bulk.cell.poses.clone_from(&state.poses);
        let (_, fresh) = bulk.rebuild()?;
        ensure!((fresh - state.energy).abs() < 1e-7, "basin energy drift");
    }
    let mut output = serde_json::json!({
        "initial":initial,"log_hard":hard,"log_z":log_z,"min_ess":min_ess,
        "acceptance":accepted as f64/(steps*particles*centers.len()) as f64,
        "mean_energy":pop.iter().map(|p|p.energy).sum::<f64>()/particles as f64
    });
    if emit_incidence {
        let samples = pop
            .iter()
            .map(|p| incidence(&bulk.kernel, p))
            .collect::<Result<Vec<_>>>()?;
        output["incidence"] = serde_json::json!(samples);
    }
    println!("{output}");
    Ok(())
}
