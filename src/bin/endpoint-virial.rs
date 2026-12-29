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
    morph_mc::{ChemistryModel, EndpointPatch, compute_body_normals},
    morphometry::BallGrid,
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
    let xyz: Vec<_> = shape.atoms.iter().map(|a| a.center).collect();
    let normals = args.orientation.then(|| {
        compute_body_normals(
            &xyz,
            &shape.atoms.iter().map(|a| a.radius).collect::<Vec<_>>(),
        )
    });
    let grid = BallGrid::new(&xyz, 4.);
    let tree = SphereTree::new(shape)?;
    let radius = 2. * tree.bound + 4.;
    let mut rng = StdRng::seed_from_u64(args.seed);
    let mut active = Vec::new();
    // Strata: excluded volume, contacting, outside the potential.
    let mut edge = |p: Pose, q: Pose| {
        if tree.overlaps(&Placed::new(p), &Placed::new(q)) {
            return (0usize, 0., None);
        }
        let rp = rotation(p.orientation);
        let qt = transpose(rotation(q.orientation));
        let t = matvec(qt, sub(p.position, q.position));
        let u = matvec(transpose(rp), sub(q.position, p.position));
        let r = matmul(qt, rp);
        tree.active_atoms_in_frame(&r, &t, &u, 4., &mut active);
        let geometry = normals.as_deref().map(|n| (n, r));
        match model.endpoint_contact(&xyz, &grid, &active, geometry) {
            Some((e, patches)) => (1, e, geometry.map(|_| Box::new(patches))),
            None => (2, 0., None),
        }
    };
    let origin = Pose {
        position: [0.; 3],
        orientation: [1., 0., 0., 0.],
    };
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
            let (kind, e, patches) = edge(origin, p);
            if kind < 2 {
                pool[kind].push((p, e, patches));
            }
        }
        ensure!(pool.iter().all(|v| !v.is_empty()), "increase --samples");
    }
    let mut strata = Vec::new();
    let mut features = Vec::new();
    for (i, j) in [(0, 0), (0, 1), (1, 1)] {
        let a = &pools[0][i];
        let b = &pools[1][j];
        let mut rows = Vec::new();
        for _ in 0..args.triples {
            let (p, ep, ref pa) = a[rng.random_range(0..a.len())];
            let (q, eq, ref pb) = b[rng.random_range(0..b.len())];
            let (k, e, pq) = edge(p, q);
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
    println!(
        "{}",
        json!({"counts":counts, "energies":energies, "strata":strata, "features":features})
    );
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
