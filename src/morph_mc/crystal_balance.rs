//! Frozen crystal diagnostics for the B1 pilot.
use super::*;
use crate::solvation::GaussConvention;
use rand::SeedableRng;
use std::{f64::consts::PI, fs, io::BufRead, path::Path};

fn build(
    tree: &SphereTree,
    chem: &ChemistryModel,
    radius: f64,
    poses: Vec<Pose>,
) -> Result<MorphMc> {
    build_with_width(tree, chem, radius, poses, 0.)
}

pub(super) fn build_with_width(
    tree: &SphereTree,
    chem: &ChemistryModel,
    radius: f64,
    poses: Vec<Pose>,
    width: f64,
) -> Result<MorphMc> {
    let solv = SolvationModel {
        probe: 1.4,
        pressure: 0.,
        coefficients: vec![[0.; 3]],
        atom_types: vec![0; tree.shape.atoms.len()],
        gauss_convention: GaussConvention::PatchGaussBonnet,
    };
    let fixed = vec![false; poses.len()];
    MorphMc::new(
        tree.clone(),
        Container::new(radius, tree)?,
        solv,
        SquareWell { epsilon: 0., width },
        poses,
        fixed,
    )?
    .with_chemistry_model(chem.clone())
}

/// Crystal-only energy cost of removing each molecule, before relaxation.
pub fn fragment_properties(dir: &Path) -> Result<()> {
    let read = |name| fs::read(dir.join(name));
    let tree = SphereTree::new(serde_json::from_slice(&read("shape.json")?)?)?;
    let chem: ChemistryModel = serde_json::from_slice(&read("endpoint.json")?)?;
    let reference: serde_json::Value = serde_json::from_slice(&read("reference.json")?)?;
    let poses: Vec<Pose> = serde_json::from_value(reference["poses"].clone())?;
    let mc = build_with_width(&tree, &chem, 1000., poses, 6.)?;
    let mut costs = Vec::new();
    let mut counts = Vec::new();
    for (i, &p) in mc.poses.iter().enumerate() {
        let far = Pose {
            position: [500., 0., 0.],
            ..p
        };
        ensure!(mc.body_grid.near(&far.position).next().is_none());
        let delta = mc.single_body_well_and_chem_delta(i, p, far);
        costs.push(delta.dc_chem);
        counts.push(-delta.dp_well);
    }
    let volume = crate::morphometry::union_measures(&mc.centers, &mc.vdw)?.volume;
    println!(
        "{}",
        serde_json::json!({"chemistry":mc.chem_energy(),"volume":volume,
        "costs":costs,"well_counts":counts})
    );
    Ok(())
}

fn log_target(mc: &MorphMc) -> f64 {
    let m = mc.memory.as_ref().unwrap();
    let entries = mc.library(usize::MAX);
    let mut logp = -mc.recompute_chem() - m.s.total(entries.len());
    for &slot in &m.slots {
        let sum: f64 = entries.iter().map(|&g| m.s.kernel(slot, g)).sum();
        logp += (m.s.lambda_floor * m.s.floor(slot)
            + m.s.lambda_prior * m.s.prior_value(&m.prior, slot)
            + m.s.lambda * sum)
            .ln();
    }
    logp
}

// Direct sum over all anchors, without the spatial index or log-mixture code.
fn log_q(mc: &MorphMc, b: usize, p: Pose, d: &DockSettings) -> f64 {
    let m = mc.memory.as_ref().unwrap();
    let mut density = d.uniform_weight / (4. * PI / 3. * mc.wall.radius.powi(3));
    let weights: Vec<_> = m
        .slot_energies
        .iter()
        .map(|e| (-d.library_beta * e).clamp(-25., 25.).exp())
        .collect();
    let factor =
        (1. - d.uniform_weight) / ((mc.poses.len() - 1) as f64 * weights.iter().sum::<f64>());
    for (i, &anchor) in mc.poses.iter().enumerate() {
        if i == b {
            continue;
        }
        let x = rel_pose(anchor, p);
        for (&c, &w) in m.slots.iter().zip(&weights) {
            let dt = sub(x.position, c.position);
            let theta = 2. * quat_abs_dot(x.orientation, c.orientation).acos();
            if dock_supported(dt, theta, d.sigma_translation) {
                // At 2.5 degrees the rotation truncation mass rounds to 1.
                density += factor * w * m.s.kernel(x, c);
            }
        }
    }
    density.ln()
}

fn log_accept(mc: &MorphMc, b: usize, new: Pose, d: &DockSettings) -> f64 {
    let old = mc.poses[b];
    assert!(mc.hard_valid(b, new));
    let comps = mc.weighted_dock_components(b, d);
    let sum = comps.iter().map(|v| v.1).sum();
    let (log_old, log_new) = mc.dock_log_densities(b, new, d, &comps, sum, d.uniform_weight);
    let de = mc.single_body_well_and_chem_delta(b, old, new).dc_chem;
    memory_core::dock_log_ratio(0., 0., 0., de, mc.memory_delta(b, new).0, log_old, log_new).min(0.)
}

pub fn crystal_dock_flux(root: &Path) -> Result<()> {
    dock_flux(root, None)
}

pub fn dock_flux(root: &Path, replica: Option<usize>) -> Result<()> {
    let mut count = 0;
    for entry in fs::read_dir(root)? {
        let folder = entry?.path();
        if !folder.is_dir() {
            continue;
        }
        let dir = match replica {
            Some(i) => folder.join("repeat").join(i.to_string()),
            None => folder.join("released"),
        };
        let inputs = if replica.is_some() { &folder } else { &dir };
        let read = |name| fs::read(inputs.join(name));
        let cfg: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
        let seed = cfg["seed"].as_u64().unwrap();
        let radius = cfg["vessel_radius"].as_f64().unwrap();
        let tree = SphereTree::new(serde_json::from_slice(&read("shape.json")?)?)?;
        let chem: ChemistryModel = serde_json::from_slice(&read("endpoint.json")?)?;
        if let Some(i) = replica {
            ensure!(seed == i as u64 && chem.endpoint_repeat != 0.);
        }
        let line = std::io::BufReader::new(fs::File::open(dir.join("trajectory.jsonl"))?)
            .lines()
            .next()
            .unwrap()?;
        let frame: serde_json::Value = serde_json::from_str(&line)?;
        let poses: Vec<Pose> = serde_json::from_value(frame["poses"].clone())?;
        let state = |poses| build(&tree, &chem, radius, poses)?.with_contact_library(2.8);
        let d = DockSettings {
            memory_only: true,
            library_beta: 0.15,
            sigma_translation: 0.25,
            sigma_rotation: 2.5f64.to_radians(),
            uniform_weight: 0.5,
            ..Default::default()
        };
        let mc = state(poses.clone())?;
        let prior = mc.generate_surface_normal_prior(
            &mut StdRng::seed_from_u64(seed ^ 0x50fa_ce00),
            64,
            0.3,
        );
        let mc = mc.with_memory(
            MemorySettings {
                lambda_floor: 1.,
                lambda_prior: 16.,
                lambda: 0.125,
                death: 0.01,
                sigma_translation: d.sigma_translation,
                sigma_rotation: d.sigma_rotation,
                floor_sigma: 30.,
            },
            prior,
            &mut StdRng::seed_from_u64(seed),
        )?;
        ensure!(
            serde_json::to_value(mc.memory_slots())? == frame["memory"],
            "initial memory differs from B1 pilot in {dir:?}"
        );
        ensure!(poses.len() == 256 && !mc.memory_slots().unwrap().is_empty());
        let x = log_target(&mc);
        let mut worst = 0.0_f64;
        // Find one bath pose valid even before removing a seed molecule.
        // A fixed ray or orientation can be entirely blocked in a dense bath.
        let mut rng = StdRng::seed_from_u64(seed);
        let bath = if replica.is_some() {
            let candidate = (0..100_000).find_map(|_| {
                let mut p = crate::math::uniform_pose(&mut rng, [2. * radius; 3]);
                p.position = sub(p.position, [radius; 3]);
                (mc.hard_valid(usize::MAX, p)
                    && poses[..32].iter().all(|&q| !mc.in_contact_poses(p, q)))
                    .then_some(p)
            });
            Some(candidate.ok_or_else(|| anyhow::anyhow!("{dir:?}: no valid bath pose"))?)
        } else {
            None
        };
        for b in 0..32 {
            let mut moved = poses.clone();
            let old = poses[b];
            let new = bath
                .or_else(|| {
                    (1..100)
                        .map(|i| Pose {
                            position: [100. + i as f64, 80., 0.],
                            ..old
                        })
                        .find(|&p| mc.hard_valid(b, p))
                })
                .ok_or_else(|| anyhow::anyhow!("{dir:?}: no valid destination for body {b}"))?;
            moved[b] = new;
            let mut reverse = state(moved)?;
            reverse.memory = mc.memory.clone();
            reverse.recompute_memory();
            let forward = x + log_q(&mc, b, new, &d) + log_accept(&mc, b, new, &d);
            let backward = log_target(&reverse)
                + log_q(&reverse, b, old, &d)
                + log_accept(&reverse, b, old, &d);
            let error = (forward - backward).abs();
            ensure!(error < 1e-7, "{dir:?} body {b}: {forward} vs {backward}");
            worst = worst.max(error);
            count += 1;
        }
        println!("{dir:?}: max absolute log flux error {worst:e}");
    }
    ensure!(count > 0);
    Ok(())
}

fn axis(rng: &mut StdRng) -> Vec3 {
    let v = std::array::from_fn(|_| StandardNormal.sample(rng));
    scale(v, 1. / norm(v))
}

fn volume(r: f64, angle: f64) -> f64 {
    4. / 3. * r.powi(3) * (angle - angle.sin())
}

// Mixture of nested translation balls and Haar caps. The widest component
// covers the whole registration window; smaller ones resolve tight pockets.
fn draw(rng: &mut StdRng, center: Pose) -> (Pose, f64) {
    let caps = [
        (4., 25_f64.to_radians(), 9.),
        (1., 8_f64.to_radians(), 1.),
        (0.25, 2_f64.to_radians(), 1.),
        (0.05, 0.4_f64.to_radians(), 1.),
    ];
    draw_caps(rng, center, &caps, 12)
}

pub(super) fn draw_caps(
    rng: &mut StdRng,
    center: Pose,
    caps: &[(f64, f64, f64)],
    total: usize,
) -> (Pose, f64) {
    let mut index = rng.random_range(0..total);
    let &(radius, angle, _) = caps
        .iter()
        .find(|&&(_, _, weight)| {
            if index < weight as usize {
                return true;
            }
            index -= weight as usize;
            false
        })
        .unwrap();
    let r = radius * rng.random::<f64>().cbrt();
    let theta = loop {
        let t = angle * rng.random::<f64>();
        if rng.random::<f64>() * (1. - angle.cos()) < 1. - t.cos() {
            break t;
        }
    };
    let [x, y, z] = scale(axis(rng), (theta / 2.).sin());
    let pose = Pose {
        position: add(center.position, scale(axis(rng), r)),
        orientation: quat_mul(center.orientation, [(theta / 2.).cos(), x, y, z]),
    };
    let q = caps
        .iter()
        .filter(|&&(a, b, _)| r <= a && theta <= b)
        .map(|&(a, b, weight)| weight / volume(a, b))
        .sum::<f64>()
        / total as f64;
    (pose, q)
}

pub fn site_bank(dir: &Path, samples: usize, seed: u64, pair_basis: bool) -> Result<()> {
    let read = |name| fs::read(dir.join(name));
    let tree = SphereTree::new(serde_json::from_slice(&read("shape.json")?)?)?;
    let chem: ChemistryModel = serde_json::from_slice(&read("endpoint.json")?)?;
    let mut poses: Vec<Pose> = serde_json::from_slice(&read("poses.json")?)?;
    ensure!(
        samples > 0
            && poses.len() > 1
            && chem.endpoint_mayer_wedge
            && chem.endpoint_orientation.is_some()
    );
    let center = poses[0];
    let far = Pose {
        position: [500., 0., 0.],
        ..center
    };
    poses[0] = far;
    let mc = build(&tree, &chem, 1000., poses)?;
    ensure!(mc.body_grid.near(&far.position).all(|i| i == 0) && mc.hard_valid(0, center));
    let native = mc.single_body_well_and_chem_delta(0, far, center);
    let degree = native.new_pairs.len();
    let mut rng = StdRng::seed_from_u64(seed);
    let caps = [
        (4., PI, 3.),
        (4., 45_f64.to_radians(), 2.),
        (4., 25_f64.to_radians(), 2.),
        (1., 0.12, 1.),
        (0.2, 0.02, 1.),
        (0.03, 0.003, 1.),
        (0.003, 0.0003, 1.),
        (0.00015, 0.000015, 1.),
        (0.00001, 0.000001, 1.),
    ];
    let mut rows = Vec::new();
    let mut interfaces = Vec::new();
    let mut repeats = Vec::new();
    ensure!(!pair_basis || !mc.chem.interface_weights.is_empty());
    for _ in 0..samples {
        let (p, q) = draw_caps(&mut rng, center, &caps, 13);
        if !mc.hard_valid(0, p) {
            continue;
        }
        let delta = mc.single_body_well_and_chem_delta(0, far, p);
        if delta.new_pairs.is_empty() {
            continue;
        }
        let registered = quat_abs_dot(p.orientation, center.orientation)
            >= 12.5_f64.to_radians().cos()
            && delta
                .new_pairs
                .iter()
                .any(|pair| native.new_pairs.iter().any(|n| n.0 == pair.0));
        let mut wedges = Vec::new();
        let mut collect = |a: &PatchContact, b: &PatchContact| {
            let n = mc.chem.endpoint_wedge.len();
            let cos = crate::math::dot(a.u, b.u) / (norm(a.u) * norm(b.u));
            let bin = (physics_core::bin_position(cos, n as f64) as usize).min(n - 1);
            wedges.push((
                bin,
                a.interface
                    .as_ref()
                    .unwrap()
                    .features(b.interface.as_ref().unwrap()),
            ));
        };
        let mut pair = 0.;
        for (i, (c, _, e, a, b)) in delta.new_pairs.iter().enumerate() {
            pair += e;
            if pair_basis {
                let mut hist = vec![0; mc.chem.interface_weights[0].len()];
                mc.well_chem_and_patch_between_inner(p, mc.poses[*c], false, Some(&mut hist));
                interfaces.push((rows.len(), hist, *e));
            }
            for other in &delta.new_pairs[i + 1..] {
                collect(a, &other.3);
            }
            for arm in &mc.patch[*c] {
                if arm.s > 0. {
                    collect(b, arm);
                }
            }
        }
        if mc.chem.endpoint_repeat != 0. {
            repeats.push(mc.repeat_insertion(0, p, delta.new_pairs.iter().map(|x| x.0)));
        }
        rows.push((
            registered,
            -pair - (q * samples as f64).ln(),
            wedges,
            delta.dc_chem - pair,
        ));
    }
    println!(
        "{}",
        serde_json::json!({"degree":degree,"rows":rows,"interfaces":interfaces,"repeats":repeats})
    );
    Ok(())
}

pub fn site_integral(
    dir: &Path, b: usize, samples: usize, seed: u64, anneal: usize,
    phase_field_seed: Option<u64>, resample: bool,
) -> Result<()> {
    let read = |name| fs::read(dir.join(name));
    let tree = SphereTree::new(serde_json::from_slice(&read("shape.json")?)?)?;
    let chem: ChemistryModel = serde_json::from_slice(&read("endpoint.json")?)?;
    let reference: serde_json::Value = serde_json::from_slice(&read("reference.json")?)?;
    let mut poses: Vec<Pose> = serde_json::from_value(reference["poses"].clone())?;
    ensure!(b < poses.len() && samples > 0 && !chem.interface_weights.is_empty());
    let center = poses[b];
    let far = Pose {
        position: [500., 0., 0.],
        ..center
    };
    poses[b] = far;
    let mut mc = build(&tree, &chem, 1000., poses)?;
    ensure!(mc.body_grid.near(&far.position).all(|i| i == b));
    ensure!(mc.hard_valid(b, center));
    let mut phase_rng = StdRng::seed_from_u64(seed ^ 0x4a7d_98f2);
    let mut phases = Vec::new();
    if let Some(field) = phase_field_seed {
        for width in [0.5, 0.75, 1.] {
            mc.enable_internal_phase(field, width, &mut phase_rng)?;
            phases.push((width, mc.phase.take().unwrap(), 0., 0., 0_f64));
        }
    }
    let native = mc.single_body_well_and_chem_delta(b, far, center);
    let neighbors: Vec<_> = native.new_pairs.iter().map(|p| p.0).collect();
    ensure!(!neighbors.is_empty());
    let mut rng = StdRng::seed_from_u64(seed);
    let mut sum = 0.;
    let mut squares = 0.;
    let mut peak = 0_f64;
    let mut hits = 0;
    let mut geometric = 0.;
    let energy = |p: Pose| {
        if !mc.hard_valid(b, p) {
            return None;
        }
        let change = mc.single_body_well_and_chem_delta(b, far, p);
        change
            .new_pairs
            .iter()
            .any(|pair| neighbors.contains(&pair.0))
            .then_some(change.dc_chem)
    };
    let transition = |rng: &mut StdRng, p: &mut Pose, e: &mut f64, beta: f64| {
        let size = [0.06, 0.25, 0.8][rng.random_range(0..3)];
        let angle: f64 = size * 0.08;
        let [x, y, z] = scale(axis(rng), (angle / 2.).sin());
        let next = Pose {
            position: add(p.position, scale(axis(rng), size)),
            orientation: quat_mul(p.orientation, [(angle / 2.).cos(), x, y, z]),
        };
        if norm(sub(next.position, center.position)) <= 4.
            && quat_abs_dot(next.orientation, center.orientation) >= 12.5_f64.to_radians().cos()
            && let Some(en) = energy(next)
            && accept_log_ratio(beta * (*e - en), rng)
        {
            *p = next;
            *e = en;
        }
    };
    let mut record = |p, w: f64| {
        for (_, state, total, sq, max) in &mut phases {
            let weight = w * state.insertion_factor(&mc, b, p, &mut phase_rng);
            *total += weight;
            *sq += weight * weight;
            *max = max.max(weight);
        }
        sum += w;
        squares += w * w;
        peak = peak.max(w);
    };
    let mut particles = Vec::new();
    for _ in 0..samples {
        let (mut p, q) = draw(&mut rng, center);
        let Some(mut e) = energy(p) else { continue };
        geometric += 1. / q;
        hits += 1;
        if resample {
            particles.push((p, e, 1. / q));
            continue;
        }
        let mut log_w = 0.;
        for step in 1..=anneal {
            let beta = step as f64 / (anneal + 1) as f64;
            log_w -= e / (anneal + 1) as f64;
            transition(&mut rng, &mut p, &mut e, beta);
        }
        record(p, (log_w - e / (anneal + 1) as f64).exp() / q);
    }
    if resample {
        ensure!(!particles.is_empty() && anneal > 0);
        // Systematic resampling preserves total unnormalized mass, including
        // the initial 1/q correction. Invalid draws still count in samples.
        for step in 1..=anneal {
            let mut mass = 0.;
            for (_, e, w) in &mut particles {
                mass += *w * (-*e / anneal as f64).exp();
                *w = mass;
            }
            ensure!(mass.is_finite() && mass > 0.);
            let unit = mass / particles.len() as f64;
            let u = rng.random::<f64>();
            let mut i = 0;
            let mut next = Vec::with_capacity(particles.len());
            for k in 0..particles.len() {
                while i + 1 < particles.len() && particles[i].2 <= (k as f64 + u) * unit {
                    i += 1;
                }
                let (mut p, mut e, _) = particles[i];
                transition(&mut rng, &mut p, &mut e, step as f64 / anneal as f64);
                next.push((p, e, unit));
            }
            particles = next;
        }
        for (p, _, w) in particles {
            record(p, w);
        }
    }
    ensure!(sum.is_finite() && sum > 0.);
    let mut result = serde_json::json!({"site":b,"degree":neighbors.len(),"native":native.dc_chem,
        "seed":seed,"samples":samples,"anneal":anneal,"hits":hits,"K":sum/samples as f64,
        "volume":geometric/samples as f64,"ess":sum*sum/squares,"max_share":peak/sum});
    if let Some(field) = phase_field_seed {
        result["phase_field_seed"] = field.into();
        result["phases"] = phases.iter().map(|(width, _, total, sq, max)| {
            serde_json::json!({"width":width, "K":total / samples as f64,
                "ess":total * total / sq, "max_share":max / total})
        }).collect();
    }
    if resample {
        result["resampled"] = true.into();
        // Final particle weights do not capture common ancestry.
        for row in result["phases"].as_array_mut().into_iter().flatten() {
            row.as_object_mut().unwrap().remove("ess");
            row.as_object_mut().unwrap().remove("max_share");
        }
        result.as_object_mut().unwrap().remove("ess");
        result.as_object_mut().unwrap().remove("max_share");
    }
    println!("{result}");
    Ok(())
}
