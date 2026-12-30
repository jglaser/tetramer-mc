//! Stratified configurations for endpoint B2/B3 reweighting (tools/inductive/virial.py).
use anyhow::{Result, ensure};
use clap::Parser;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use serde_json::json;
use std::{fs, path::PathBuf};
use tetramer_mc::{
    geometry::{Placed, Shape, SphereTree},
    math::{Pose, Vec3, dot, matmul, matvec, norm, rotation, sub, transpose},
    morph_mc::{ChemistryModel, EndpointPatch, MorphMc, SquareWell, compute_body_normals},
    morphometry::BallGrid,
    solvation::{GaussConvention, SolvationModel},
    spherical::Container,
};

#[derive(Parser)]
struct Args {
    shape: PathBuf,
    model: PathBuf,
    #[arg(long)]
    seed: u64,
    #[arg(long)]
    samples: usize,
    #[arg(long)]
    triples: usize,
    #[arg(long)]
    orientation: bool,
    /// Emit contact counts in sorted endpoint type, then shell order.
    #[arg(long)]
    pair_basis: bool,
    /// Score externally proposed relative poses from stdin instead of sampling.
    #[arg(long)]
    score_poses: bool,
    /// Emit both monomer atom indices per atom pair, for contacting poses only.
    #[arg(long, requires = "score_poses")]
    incidence: bool,
    /// Append square-well atom counts for non-overlapping poses.
    #[arg(long, requires = "score_poses", conflicts_with = "pair_basis")]
    well_width: Option<f64>,
}

fn cosine(a: Vec3, b: Vec3) -> f64 {
    (dot(a, b) / (norm(a) * norm(b))).clamp(-1., 1.)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let shape: Shape = serde_json::from_slice(&fs::read(args.shape)?)?;
    let mut model: ChemistryModel = serde_json::from_slice(&fs::read(args.model)?)?;
    ensure!(model.endpoint_cap == 0. && model.endpoint_offset == 0.);
    model.prepare_endpoints(&shape)?;
    let mut basis = Vec::new();
    let mut pair_counts = Vec::new();
    let mut incidence = Vec::new();
    let mixture = args.pair_basis && !model.interface_weights.is_empty();
    if args.pair_basis && !mixture {
        // Probe the production kernel with unit coefficients, including both
        // endpoints of same-type contacts, without duplicating shell logic.
        for kind in model.endpoint_weights.keys() {
            for shell in 0..2 {
                let mut probe = model.clone();
                probe.endpoint_mayer = false;
                probe.endpoint_mayer_wedge = false;
                probe
                    .endpoint_weights
                    .values_mut()
                    .for_each(|w| *w = [0.; 2]);
                probe.endpoint_weights.get_mut(kind).unwrap()[shell] = 1.;
                probe.prepare_endpoints(&shape)?;
                basis.push(probe);
            }
        }
    }
    let xyz: Vec<_> = shape.atoms.iter().map(|a| a.center).collect();
    let normals = args.orientation.then(|| {
        compute_body_normals(
            &xyz,
            &shape.atoms.iter().map(|a| a.radius).collect::<Vec<_>>(),
        )
    });
    let grid = BallGrid::new(&xyz, 4.);
    let tree = SphereTree::new(shape)?;
    let radius = 2. * tree.bound + args.well_width.unwrap_or(0.).max(4.);
    let mut rng = StdRng::seed_from_u64(args.seed);
    let mut active = Vec::new();
    // Strata: excluded volume, contacting, outside the potential.
    let mut edge = |p: Pose, q: Pose| {
        if tree.overlaps(&Placed::new(p), &Placed::new(q)) {
            return (0usize, 0., None, -1i64);
        }
        let rp = rotation(p.orientation);
        let qt = transpose(rotation(q.orientation));
        let t = matvec(qt, sub(p.position, q.position));
        let u = matvec(transpose(rp), sub(q.position, p.position));
        let r = matmul(qt, rp);
        tree.active_atoms_in_frame(&r, &t, &u, 4., &mut active);
        let geometry = normals.as_deref().map(|n| (n, r));
        let mut hist = mixture.then(|| vec![0usize; model.interface_weights[0].len()]);
        let mut atoms = Vec::new();
        match model.endpoint_with_incidence(
            &xyz,
            &grid,
            &active,
            geometry,
            hist.as_deref_mut(),
            args.incidence.then_some(&mut atoms),
        ) {
            Some((e, patches)) => {
                if args.incidence {
                    incidence.push(atoms);
                }
                if let Some(row) = hist {
                    pair_counts.push(row);
                } else if args.pair_basis {
                    let row: Vec<_> = basis
                        .iter()
                        .map(|m| m.endpoint_energy(&xyz, &grid, &active).unwrap() as usize)
                        .collect();
                    pair_counts.push(row);
                }
                (
                    1,
                    e,
                    geometry.map(|_| Box::new(patches)),
                    pair_counts.len() as i64 - 1,
                )
            }
            None => (2, 0., None, -2),
        }
    };
    let origin = Pose {
        position: [0.; 3],
        orientation: [1., 0., 0., 0.],
    };
    if args.score_poses {
        let poses: Vec<Pose> = serde_json::from_reader(std::io::stdin().lock())?;
        let well = if let Some(width) = args.well_width {
            ensure!(width > 0. && width.is_finite());
            Some(MorphMc::new(
                tree.clone(),
                Container::new(1e6, &tree)?,
                SolvationModel {
                    probe: 1.4,
                    pressure: 0.,
                    coefficients: vec![[0.; 3]],
                    atom_types: vec![0; xyz.len()],
                    gauss_convention: GaussConvention::PatchGaussBonnet,
                },
                SquareWell { epsilon: 1., width },
                vec![origin],
                vec![true],
            )?)
        } else {
            None
        };
        let mut scores = Vec::with_capacity(poses.len());
        let mut counts = Vec::new();
        for p in poses {
            p.validate()?;
            let (kind, e, _, _) = edge(origin, p);
            scores.push((kind, e));
            if let Some(mc) = &well {
                counts.push(if kind == 0 {
                    0
                } else {
                    mc.well_pair_between(origin, p)
                });
            }
        }
        let mut output = json!({"radius": radius, "scores": scores});
        if args.incidence {
            output["incidence"] = json!(incidence);
        }
        if well.is_some() {
            output["well_counts"] = json!(counts);
        }
        if args.pair_basis {
            output["pair_counts"] = json!(pair_counts);
        }
        println!("{output}");
        return Ok(());
    }
    // Independent arms avoid spurious self-pairs in the product measure.
    let mut pools = [[vec![], vec![]], [vec![], vec![]]];
    for pool in &mut pools {
        for _ in 0..args.samples {
            let position = loop {
                let t = std::array::from_fn(|_| rng.random_range(-radius..radius));
                if norm(t) < radius {
                    break t;
                }
            };
            let q: [f64; 4] = std::array::from_fn(|_| StandardNormal.sample(&mut rng));
            let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
            let p = Pose {
                position,
                orientation: q.map(|v| v / n),
            };
            let (kind, e, patches, index) = edge(origin, p);
            if kind < 2 {
                pool[kind].push((p, e, patches, index));
            }
        }
        ensure!(pool.iter().all(|v| !v.is_empty()), "increase --samples");
    }
    let mut strata = Vec::new();
    let mut features = Vec::new();
    let mut indices = Vec::new();
    for (i, j) in [(0, 0), (0, 1), (1, 1)] {
        let a = &pools[0][i];
        let b = &pools[1][j];
        let mut rows = Vec::new();
        for _ in 0..args.triples {
            let (p, ep, ref pa, ip) = a[rng.random_range(0..a.len())];
            let (q, eq, ref pb, iq) = b[rng.random_range(0..b.len())];
            let (k, e, pq, ir) = edge(p, q);
            if args.pair_basis {
                indices.push([ip, iq, ir]);
            }
            if let (Some(pa), Some(pb)) = (pa, pb) {
                features.push(junctions(pa, pb, pq.as_deref()));
            }
            let (x, y) = (p.position, q.position);
            rows.push([
                ep,
                eq,
                k as f64,
                e,
                cosine(x, y),
                cosine(x, sub(x, y)),
                cosine(y, sub(y, x)),
            ]);
        }
        strata.push(rows);
    }
    let counts = pools.each_ref().map(|pool| [pool[0].len(), pool[1].len()]);
    let energies: Vec<_> = pools
        .iter()
        .flat_map(|pool| pool[1].iter().map(|r| r.1))
        .collect();
    let mut output =
        json!({"counts":counts, "energies":energies, "strata":strata, "features":features});
    if args.pair_basis {
        output["pair_counts"] = json!(pair_counts);
        output["triangle_indices"] = json!(indices);
    }
    println!("{output}");
    Ok(())
}

fn junctions(
    pa: &[EndpointPatch; 2],
    pb: &[EndpointPatch; 2],
    pq: Option<&[EndpointPatch; 2]>,
) -> [[f64; 8]; 3] {
    let mut f = [[0.; 8]; 3];
    f[0] = pa[0].features(&pb[0]);
    if let Some(pq) = pq {
        f[1] = pa[1].features(&pq[0]);
        f[2] = pb[1].features(&pq[1]);
    }
    f
}
