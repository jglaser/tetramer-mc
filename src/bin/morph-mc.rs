//! Seeded growth with exact morphometric solvation plus a pairwise atom square well
//! (`tetramer_mc::morph_mc`). `calibrate` counts square-well pairs of environments
//! (neighbour poses relative to body 0); `run` samples a fixed seed plus free bodies.
#![recursion_limit = "256"]
use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use serde_json::{Value, json};
use std::{fs, io::Write, path::PathBuf, time::Instant};
use tetramer_mc::{
    geometry::{Placed, Shape, SphereTree},
    math::{Pose, cayley, matmul, matvec, norm, quaternion, sub, transpose},
    morph_mc::{
        ChargeGroup, ChemistryModel, ClusterSettings, DockSettings, LikeCharge, MemorySettings,
        MorphMc, MoveSettings, SquareWell,
    },
    solvation::{GaussConvention, SolvationModel},
    spherical::Container,
};

#[derive(Parser)]
#[command(version = env!("GIT_HASH"))]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

fn file_sha256(path: &std::path::Path) -> Option<String> {
    fs::read(path)
        .ok()
        .map(|bytes| tetramer_mc::simulation::hash_bytes(&bytes))
}

#[derive(Subcommand)]
enum Cmd {
    /// Square-well atom pairs between body 0 and each environment's neighbours.
    Calibrate {
        #[arg(long)]
        shape: PathBuf,
        #[arg(long)]
        environments: PathBuf,
        #[arg(long, default_value_t = 1.0)]
        width: f64,
    },
    /// Replica exchange in epsilon: one replica per well depth on a uniform ladder,
    /// neighbour swaps accepted with min(1, exp((eps_hi - eps_lo)(n_lo - n_hi))) where n is
    /// the replica's square-well pair count (the solvation term is the same in both).
    Rex {
        #[arg(long)]
        shape: PathBuf,
        #[arg(long)]
        seed_config: Option<PathBuf>,
        #[arg(long, default_value_t = 32)]
        seed_count: usize,
        #[arg(long)]
        free_bodies: usize,
        #[arg(long)]
        concentration_um: f64,
        #[arg(long)]
        eps_min: f64,
        #[arg(long)]
        eps_max: f64,
        #[arg(long)]
        replicas: usize,
        #[arg(long, default_value_t = 1.0)]
        width: f64,
        #[arg(long)]
        sweeps: usize,
        #[arg(long, default_value_t = 10)]
        swap_every: usize,
        /// Like-charge penalty (eps-independent, so swaps are unchanged); see `run`.
        #[arg(long)]
        charge_groups: Option<PathBuf>,
        #[arg(long, default_value_t = 0.)]
        like_charge_weight: f64,
        #[arg(long, default_value_t = 5.0)]
        like_charge_cutoff: f64,
        /// Optional SE(3)-invariant interface chemistry residual model JSON (eps-independent).
        #[arg(long)]
        chemistry_model: Option<PathBuf>,
        /// Optional salt type (`nacl`, `nano3`, `na2so4`, `so4`, `nh42so4`, `none`) configuring
        /// the Hofmeister ion-bridge channels and `hofmeister_weights` on `--chemistry-model`.
        #[arg(long)]
        salt_type: Option<String>,
        /// Optional bulk salt molarity (mol/L) used with `--salt-type`.
        #[arg(long)]
        salt_concentration_m: Option<f64>,
        /// Optional explicit 4-component ion concentrations `c_hal,c_chao,c_so4,c_na` in mol/L
        /// (overrides `--salt-type` / `--salt-concentration-m` when provided).
        #[arg(long, value_delimiter = ',')]
        salt_concs: Option<Vec<f64>>,
        /// Use zero-free-parameter Langmuir bridge weights `[1, 1, 1, 1, 1]` instead of the
        /// like-charge-screened link weights `[1.0, 2.25, 1.0, 1.0, 1.0]`.
        #[arg(long)]
        hofmeister_zero_param: bool,
        /// Probability per step of an FK-bonded rigid cluster move (`step_cluster`).
        #[arg(long, default_value_t = 0.)]
        cluster_probability: f64,
        /// Maximum cluster size `k_max` for FK rigid cluster moves (0 disables size cap).
        #[arg(long, default_value_t = 6)]
        cluster_max_size: usize,
        /// Inverse-temperature scale `beta_fk` for FK bond recruitment (`1.0` = exact cancellation, `0.0` = singleton ablation).
        #[arg(long, default_value_t = 1.0)]
        cluster_fk_beta: f64,
        /// Fraction of FK cluster moves that propose rigid cluster docking onto spectator anchors.
        #[arg(long, default_value_t = 0.5)]
        cluster_dock_probability: f64,
        /// Fraction of non-docking FK cluster moves that propose rigid uniform reinsertion.
        #[arg(long, default_value_t = 0.2)]
        cluster_reinsertion_probability: f64,
        /// Base COM translation step size (A) for local FK cluster diffusion.
        #[arg(long, default_value_t = 0.5)]
        cluster_translation: f64,
        /// Base COM rotation step size (degrees) for local FK cluster diffusion.
        #[arg(long, default_value_t = 10.0)]
        cluster_rotation_degrees: f64,
        /// Disable `|C|^-0.5` step-size scaling on local FK cluster diffusion (ablation).
        #[arg(long)]
        cluster_no_size_scaling: bool,
        /// Probability per step of a centered proper half-turn GCA move (`step_gca`).
        #[arg(long, default_value_t = 0.)]
        gca_probability: f64,
        /// Inverse-temperature scale `beta_fk` for half-turn GCA bond recruitment.
        #[arg(long, default_value_t = 1.0)]
        gca_fk_beta: f64,
        /// Probability per sweep of a rejection-free common-translation chord shift (`step_center_shift`).
        #[arg(long, default_value_t = 0.)]
        center_shift_probability: f64,
        /// Docking from the contact library (and memory) on this fraction of the steps; the
        /// docking and memory terms do not depend on eps, so swaps are unchanged.
        #[arg(long, default_value_t = 0.)]
        dock_probability: f64,
        #[arg(long, default_value_t = 2.8)]
        dock_library_gap: f64,
        /// Boltzmann inverse-temperature weight `beta` on spectator contact pair energies in the
        /// contact library (`w_ij = exp(-beta * E_pair(i, j))`; `0.0` = uniform contact library).
        #[arg(long, default_value_t = 0.)]
        dock_library_beta: f64,
        /// Number of monomer-only surface-normal-opposed contact poses to generate as a discovery
        /// prior (`0` = off). Uses only the monomer template and its smooth density-gradient normals.
        #[arg(long, default_value_t = 0)]
        surface_prior_samples: usize,
        /// Boltzmann inverse-temperature weight `beta` used to weight surface-normal-opposed prior
        /// poses by their monomer-monomer pair energy (`exp(-beta * E_pair)`).
        #[arg(long, default_value_t = 0.5)]
        surface_prior_beta: f64,
        #[arg(long, default_value_t = 0.15)]
        dock_sigma_translation: f64,
        #[arg(long, default_value_t = 1.0)]
        dock_sigma_rotation_degrees: f64,
        #[arg(long, default_value_t = 0.5)]
        dock_uniform_weight: f64,
        /// Poisson memory per replica (see `run`); > 0 switches it on (needs docking).
        #[arg(long, default_value_t = 0.)]
        memory_lambda_floor: f64,
        #[arg(long, default_value_t = 0.)]
        memory_lambda: f64,
        #[arg(long = "memory-lambda-N", visible_alias = "memory-lambda-n", default_value_t = 0.)]
        memory_lambda_n: f64,
        #[arg(long, default_value_t = 0.)]
        memory_lambda_prior: f64,
        #[arg(long)]
        memory_prior_model: Option<PathBuf>,
        #[arg(long, default_value_t = 0.005)]
        memory_death: f64,
        #[arg(long, default_value_t = 0.3)]
        memory_sigma_translation: f64,
        #[arg(long, default_value_t = 3.0)]
        memory_sigma_rotation_degrees: f64,
        #[arg(long, default_value_t = 20.0)]
        memory_floor_sigma: f64,
        #[arg(long, default_value_t = 1)]
        memory_refresh_per_sweep: usize,
        /// Propose docking moves from the Poisson memory slots only, omitting raw instantaneous
        /// contact library pairs (prevents Polya-urn self-copying of transient 1-bond contacts).
        #[arg(long)]
        memory_only: bool,
        #[arg(long, default_value_t = 500)]
        sample_every: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
    },
    Run {
        /// Enable annealed internal angles with these frozen atom labels.
        #[arg(long)]
        phase_field_seed: Option<u64>,
        /// Wrapped Gaussian width in radians (0.25 to 1, default 0.5).
        #[arg(long, requires = "phase_field_seed")]
        phase_width: Option<f64>,
        #[arg(long)]
        shape: PathBuf,
        /// Config whose `initial_poses` (first `seed_count`) form the fixed native seed.
        #[arg(long)]
        seed_config: Option<PathBuf>,
        #[arg(long, default_value_t = 32)]
        seed_count: usize,
        #[arg(long)]
        free_bodies: usize,
        /// Free-body concentration in micromolar over the vessel volume.
        #[arg(long)]
        concentration_um: f64,
        #[arg(long, default_value_t = 0.0)]
        epsilon: f64,
        #[arg(long, default_value_t = 0.0)]
        width: f64,
        /// Hard-sphere morphometric solvation on (default) or off (square well only).
        #[arg(long)]
        no_solvation: bool,
        /// Replace uniform single-body reinsertions with medium local moves.
        #[arg(long)]
        no_reinsertion: bool,
        /// JSON list of relative poses (B relative to A) for docking proposals.
        #[arg(long)]
        dock_components: Option<PathBuf>,
        /// Frozen learned relative-pose model (e.g. a blind contact map) for docking instead.
        #[arg(long)]
        dock_model: Option<PathBuf>,
        /// Probability that a step is a docking Metropolis-Hastings step.
        #[arg(long, default_value_t = 0.)]
        dock_probability: f64,
        #[arg(long, default_value_t = 0.25)]
        dock_sigma_translation: f64,
        #[arg(long, default_value_t = 2.0)]
        dock_sigma_rotation_degrees: f64,
        #[arg(long, default_value_t = 0.5)]
        dock_uniform_weight: f64,
        /// Dock from the current contact library (contacts between the other bodies) instead
        /// of a fixed component list or learned model.
        #[arg(long)]
        dock_library: bool,
        /// Fraction of single-body dock steps using local spectator repeats instead of library/memory.
        #[arg(long, default_value_t = 0.)]
        dock_repeat_fraction: f64,
        /// Use repeat-directed local moves within aggregates instead of global copies.
        #[arg(long)]
        dock_repeat_local: bool,
        /// Fraction of repeat attempts proposing two bodies jointly.
        #[arg(long, default_value_t = 0.)]
        dock_repeat_pair_fraction: f64,
        /// Atom-gap threshold of a library contact, A.
        #[arg(long, default_value_t = 2.8)]
        dock_library_gap: f64,
        /// Boltzmann inverse-temperature weight `beta` on spectator contact pair energies in the
        /// contact library (`w_ij = exp(-beta * E_pair(i, j))`; `0.0` = uniform contact library).
        #[arg(long, default_value_t = 0.)]
        dock_library_beta: f64,
        /// Number of monomer-only surface-normal-opposed contact poses to generate as a discovery
        /// prior (`0` = off). Uses only the monomer template and its smooth density-gradient normals.
        #[arg(long, default_value_t = 0)]
        surface_prior_samples: usize,
        /// Boltzmann inverse-temperature weight `beta` used to weight surface-normal-opposed prior
        /// poses by their monomer-monomer pair energy (`exp(-beta * E_pair)`).
        #[arg(long, default_value_t = 0.5)]
        surface_prior_beta: f64,
        #[arg(long, default_value_t = 0.)]
        memory_lambda: f64,
        /// Intensive Poisson memory contact intensity `lambda * N`: sets `lambda = memory_lambda_n / N_bodies`
        /// so the expected number of contact-derived memory slots `lambda * N_entries = memory_lambda_n * (N_entries / N)`
        /// is independent of system size `N` (e.g. `64.0` matches `--memory-lambda 0.25` at `N = 256`).
        #[arg(long = "memory-lambda-N", visible_alias = "memory-lambda-n", default_value_t = 0.)]
        memory_lambda_n: f64,
        /// Floor intensity (expected number of floor slots); > 0 switches memory on.
        #[arg(long, default_value_t = 0.)]
        memory_lambda_floor: f64,
        /// Prior intensity: expected number of slots drawn from the prior centres.
        #[arg(long, default_value_t = 0.)]
        memory_lambda_prior: f64,
        /// Frozen relative-pose model (e.g. a blind contact map) whose component centres form
        /// the memory prior.
        #[arg(long)]
        memory_prior_model: Option<PathBuf>,
        /// Death probability of each slot per refresh (memory lifetime ~ 1 / death refreshes).
        #[arg(long, default_value_t = 0.01)]
        memory_death: f64,
        #[arg(long, default_value_t = 0.3)]
        memory_sigma_translation: f64,
        #[arg(long, default_value_t = 3.0)]
        memory_sigma_rotation_degrees: f64,
        /// Translation sd of the floor density, A.
        #[arg(long, default_value_t = 20.0)]
        memory_floor_sigma: f64,
        /// Memory refreshes per sweep.
        #[arg(long, default_value_t = 1)]
        memory_refresh_per_sweep: usize,
        /// Propose docking moves from the Poisson memory slots only, omitting raw instantaneous
        /// contact library pairs (prevents Polya-urn self-copying of transient 1-bond contacts).
        #[arg(long)]
        memory_only: bool,
        /// JSON list of charged groups {atoms, sign, fraction} for the like-charge penalty.
        #[arg(long)]
        charge_groups: Option<PathBuf>,
        /// kT per pair of full like charges in contact (requires --charge-groups).
        #[arg(long, default_value_t = 0.)]
        like_charge_weight: f64,
        /// Closest atom-centre distance for a like-charge contact, A.
        #[arg(long, default_value_t = 5.0)]
        like_charge_cutoff: f64,
        /// Optional SE(3)-invariant interface chemistry residual model JSON.
        #[arg(long)]
        chemistry_model: Option<PathBuf>,
        /// Optional salt type (`nacl`, `nano3`, `na2so4`, `so4`, `nh42so4`, `none`) configuring
        /// the Hofmeister ion-bridge channels and `hofmeister_weights` on `--chemistry-model`.
        #[arg(long)]
        salt_type: Option<String>,
        /// Optional bulk salt molarity (mol/L) used with `--salt-type`.
        #[arg(long)]
        salt_concentration_m: Option<f64>,
        /// Optional explicit 4-component ion concentrations `c_hal,c_chao,c_so4,c_na` in mol/L
        /// (overrides `--salt-type` / `--salt-concentration-m` when provided).
        #[arg(long, value_delimiter = ',')]
        salt_concs: Option<Vec<f64>>,
        /// Use zero-free-parameter Langmuir bridge weights `[1, 1, 1, 1, 1]` instead of the
        /// like-charge-screened link weights `[1.0, 2.25, 1.0, 1.0, 1.0]`.
        #[arg(long)]
        hofmeister_zero_param: bool,
        /// Probability per step of an FK-bonded rigid cluster move (`step_cluster`).
        #[arg(long, default_value_t = 0.)]
        cluster_probability: f64,
        /// Maximum cluster size `k_max` for FK rigid cluster moves (0 disables size cap).
        #[arg(long, default_value_t = 6)]
        cluster_max_size: usize,
        /// Inverse-temperature scale `beta_fk` for FK bond recruitment (`1.0` = exact cancellation, `0.0` = singleton ablation).
        #[arg(long, default_value_t = 1.0)]
        cluster_fk_beta: f64,
        /// Fraction of FK cluster moves that propose rigid cluster docking onto spectator anchors.
        #[arg(long, default_value_t = 0.5)]
        cluster_dock_probability: f64,
        /// Fraction of non-docking FK cluster moves that propose rigid uniform reinsertion.
        #[arg(long, default_value_t = 0.2)]
        cluster_reinsertion_probability: f64,
        /// Base COM translation step size (A) for local FK cluster diffusion.
        #[arg(long, default_value_t = 0.5)]
        cluster_translation: f64,
        /// Base COM rotation step size (degrees) for local FK cluster diffusion.
        #[arg(long, default_value_t = 10.0)]
        cluster_rotation_degrees: f64,
        /// Disable `|C|^-0.5` step-size scaling on local FK cluster diffusion (ablation).
        #[arg(long)]
        cluster_no_size_scaling: bool,
        /// Probability per step of a centered proper half-turn GCA move (`step_gca`).
        #[arg(long, default_value_t = 0.)]
        gca_probability: f64,
        /// Inverse-temperature scale `beta_fk` for half-turn GCA bond recruitment.
        #[arg(long, default_value_t = 1.0)]
        gca_fk_beta: f64,
        /// Probability per sweep of a rejection-free common-translation chord shift (`step_center_shift`).
        #[arg(long, default_value_t = 0.)]
        center_shift_probability: f64,
        #[arg(long)]
        sweeps: usize,
        #[arg(long, default_value_t = 50)]
        sample_every: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
    },
}

/// Centres and weights of the (virtual, reciprocal-split) components of a frozen relative-pose
/// model, as a memory prior: t = anchor + mean[0..3], R = cayley(mean[3..6] / L) R_anchor;
/// an inverse branch carries half the component weight at the inverse pose.
fn prior_from_model(model: &PathBuf, shape: &PathBuf, radius: f64) -> Result<Vec<(Pose, f64)>> {
    let raw = fs::read(model)?;
    let sha = tetramer_mc::simulation::hash_bytes(&fs::read(shape)?);
    let frozen = tetramer_mc::proposal::FrozenRelativePoseProposal::from_json_str_open(
        std::str::from_utf8(&raw)?,
        [2. * radius; 3],
        0.1,
        &sha,
    )?;
    let l = frozen.angular_length();
    let reciprocal = frozen.reciprocal_components();
    let mut out = Vec::new();
    for (i, c) in frozen.component_parameters().iter().enumerate() {
        let t: [f64; 3] = std::array::from_fn(|k| c.anchor_position[k] + c.mean[k]);
        let r = matmul(cayley(std::array::from_fn(|k| c.mean[k + 3] / l)), c.anchor_rotation);
        let pose = Pose { position: t, orientation: quaternion(r) };
        if reciprocal[i] {
            out.push((pose, c.weight / 2.));
            let ri = transpose(r);
            out.push((
                Pose { position: matvec(ri, t).map(|x| -x), orientation: quaternion(ri) },
                c.weight / 2.,
            ));
        } else {
            out.push((pose, c.weight));
        }
    }
    Ok(out)
}

fn shape_tree(path: &PathBuf) -> Result<SphereTree> {
    SphereTree::new(serde_json::from_slice::<Shape>(&fs::read(path)?)?)
}

fn apply_salt_config(
    chem: &mut ChemistryModel,
    salt_type: &Option<String>,
    salt_concentration_m: Option<f64>,
    salt_concs: &Option<Vec<f64>>,
    hofmeister_zero_param: bool,
) -> Result<()> {
    let mut configured = false;
    if let Some(vec) = salt_concs {
        ensure!(
            vec.len() == 4 && vec.iter().all(|&c| c >= 0.0 && c.is_finite()),
            "--salt-concs expects 4 non-negative numbers: c_hal,c_chao,c_so4,c_na"
        );
        chem.salt_concs = [vec[0], vec[1], vec[2], vec[3]];
        configured = true;
    } else if let Some(st) = salt_type {
        let c = salt_concentration_m.unwrap_or(0.5);
        ensure!(c >= 0.0 && c.is_finite(), "--salt-concentration-m must be non-negative");
        let key = st.trim().to_ascii_lowercase();
        chem.salt_concs = match key.as_str() {
            "nacl" | "nabr" | "kcl" | "halide" => [c, 0.0, 0.0, c],
            "nano3" | "nascn" | "nai" | "chaotrope" => [0.0, c, 0.0, c],
            "na2so4" => [0.0, 0.0, c, 2.0 * c],
            "so4" | "nh42so4" | "mgso4" | "kosmotrope" => [0.0, 0.0, c, 0.0],
            "none" | "0" => [0.0; 4],
            other => anyhow::bail!(
                "unknown --salt-type '{other}' (expected nacl, nano3, na2so4, so4, nh42so4, or none)"
            ),
        };
        configured = true;
    } else if let Some(c) = salt_concentration_m {
        ensure!(c >= 0.0 && c.is_finite(), "--salt-concentration-m must be non-negative");
        // Scale existing non-zero salt channels or default to NaCl
        let sum: f64 = chem.salt_concs.iter().sum();
        if sum > 0.0 {
            let scale = c / chem.salt_concs.iter().cloned().fold(0.0f64, f64::max);
            for x in &mut chem.salt_concs {
                *x *= scale;
            }
        } else {
            chem.salt_concs = [c, 0.0, 0.0, c];
        }
        configured = true;
    }
    if configured && chem.hofmeister_weights.iter().all(|&w| w == 0.0) {
        chem.hofmeister_weights = if hofmeister_zero_param {
            [1.0, 1.0, 1.0, 1.0, 1.0]
        } else {
            [1.0, 2.25, 1.0, 1.0, 1.0]
        };
    } else if hofmeister_zero_param {
        chem.hofmeister_weights = [1.0, 1.0, 1.0, 1.0, 1.0];
    }
    Ok(())
}

fn hard_sphere(n: usize, on: bool) -> SolvationModel {
    SolvationModel {
        probe: 1.4,
        pressure: if on { 0.2090 } else { 0. },
        coefficients: vec![if on {
            [-0.1564, 0.1362, -0.0369]
        } else {
            [0.; 3]
        }],
        atom_types: vec![0; n],
        gauss_convention: GaussConvention::PatchGaussBonnet,
    }
}

/// Fixed native seed (first `seed_count` poses of the config, recentred) plus free bodies
/// placed uniformly without contact in a vessel sized for the free-body concentration.
fn start_state(
    tree: &SphereTree,
    seed_config: &Option<PathBuf>,
    seed_count: usize,
    free_bodies: usize,
    concentration_um: f64,
    seed: u64,
) -> Result<(Vec<Pose>, Vec<bool>, f64)> {
    ensure!(
        seed_count == 0 || seed_config.is_some(),
        "--seed-config is required when --seed-count > 0"
    );
    let cfg: Option<Value> = match seed_config {
        Some(f) => Some(serde_json::from_slice(&fs::read(f)?)?),
        None => None,
    };
    let mut seedp: Vec<Pose> = if seed_count > 0 {
        let c = cfg.as_ref().expect("seed_config present");
        let mut v: Vec<Pose> = serde_json::from_value(c["initial_poses"].clone())?;
        v.truncate(seed_count);
        if !v.is_empty() {
            let center: [f64; 3] = std::array::from_fn(|k| {
                v.iter().map(|p| p.position[k]).sum::<f64>() / v.len() as f64
            });
            for p in &mut v {
                p.position = sub(p.position, center);
            }
        }
        v
    } else {
        Vec::new()
    };
    let rho = concentration_um * 1e-6 * 6.02214076e23 / 1e27; // A^-3
    let volume = free_bodies as f64 / rho;
    let radius = (3. * volume / (4. * std::f64::consts::PI)).cbrt();
    let wall = Container::new(radius, tree)?;
    let mut rng = StdRng::seed_from_u64(seed ^ 0x5eed_5eed);
    let mut poses = seedp.clone();
    let mut placed: Vec<Placed> = poses.iter().map(|&p| Placed::new(p)).collect();
    // Optional free bodies at given poses (recentred seed frame), e.g. lattice sites.
    if let Some(v) = cfg.as_ref().and_then(|c| c.get("placed_free_poses")) {
        let given: Vec<Pose> = serde_json::from_value(v.clone())?;
        ensure!(
            given.len() <= free_bodies,
            "more placed free poses than free bodies"
        );
        for p in given {
            let pl = Placed::new(p);
            ensure!(wall.contains(p), "placed free pose outside the wall");
            ensure!(
                !placed.iter().any(|o| tree.overlaps(&pl, o)),
                "placed free pose overlaps"
            );
            poses.push(p);
            placed.push(pl);
        }
    }
    // Bounding spheres can jam for elongated monomers even in dilute solution.
    let gap = cfg
        .as_ref()
        .and_then(|v| v.get("initial_surface_gap"))
        .map(|v| v.as_f64().filter(|g| *g >= 0.).context("invalid initial_surface_gap"))
        .transpose()?;
    let mut attempts = 0;
    while poses.len() < seed_count + free_bodies {
        if gap.is_some() {
            attempts += 1;
            ensure!(attempts <= 1_000_000, "initial placement stalled at {} poses", poses.len());
        }
        let x: [f64; 3] = std::array::from_fn(|_| (2. * rng.random::<f64>() - 1.) * radius);
        let q: [f64; 4] = std::array::from_fn(|_| StandardNormal.sample(&mut rng));
        let qn = q.iter().map(|v| v * v).sum::<f64>().sqrt();
        let p = Pose {
            position: x,
            orientation: q.map(|v| v / qn),
        };
        if norm(x) > radius || !wall.contains(p) {
            continue;
        }
        if poses.iter().any(|&o| match gap {
            Some(g) => tree.within_gap(p, o, g),
            None => norm(sub(o.position, x)) < 2. * tree.bound + 4.,
        }) {
            continue;
        }
        let pl = Placed::new(p);
        if placed.iter().any(|o| tree.overlaps(&pl, o)) {
            continue;
        }
        poses.push(p);
        placed.push(pl);
    }
    let fixed = (0..poses.len()).map(|i| i < seed_count).collect();
    Ok((poses, fixed, radius))
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Calibrate {
            shape,
            environments,
            width,
        } => {
            let tree = shape_tree(&shape)?;
            let n = tree.shape.atoms.len();
            let envs: Vec<Value> = serde_json::from_slice(&fs::read(&environments)?)?;
            let identity = Pose {
                position: [0.; 3],
                orientation: [1., 0., 0., 0.],
            };
            let mut rows = Vec::new();
            for e in envs {
                let nb: Vec<Pose> = serde_json::from_value(e["poses"].clone())?;
                let mut poses = vec![identity];
                poses.extend(&nb);
                let wall = Container::new(1e6, &tree)?;
                let fixed = vec![true; poses.len()];
                let mc = MorphMc::new(
                    tree.clone(),
                    wall,
                    hard_sphere(n, false),
                    SquareWell { epsilon: 1., width },
                    poses,
                    fixed,
                )?;
                rows.push(json!({"label": e["label"], "pairs": mc.well_pairs(0, identity)}));
            }
            println!("{}", serde_json::to_string_pretty(&rows)?);
        }
        Cmd::Rex {
            shape,
            seed_config,
            seed_count,
            free_bodies,
            concentration_um,
            eps_min,
            eps_max,
            replicas,
            width,
            sweeps,
            swap_every,
            charge_groups,
            like_charge_weight,
            like_charge_cutoff,
            chemistry_model,
            salt_type,
            salt_concentration_m,
            salt_concs,
            hofmeister_zero_param,
            cluster_probability,
            cluster_max_size,
            cluster_fk_beta,
            cluster_dock_probability,
            cluster_reinsertion_probability,
            cluster_translation,
            cluster_rotation_degrees,
            cluster_no_size_scaling,
            gca_probability,
            gca_fk_beta,
            center_shift_probability,
            dock_probability,
            dock_library_gap,
            dock_library_beta,
            surface_prior_samples,
            surface_prior_beta,
            dock_sigma_translation,
            dock_sigma_rotation_degrees,
            dock_uniform_weight,
            memory_lambda_floor,
            memory_lambda,
            memory_lambda_n,
            memory_lambda_prior,
            memory_prior_model,
            memory_death,
            memory_sigma_translation,
            memory_sigma_rotation_degrees,
            memory_floor_sigma,
            memory_refresh_per_sweep,
            memory_only,
            sample_every,
            seed,
            out,
        } => {
            ensure!(
                replicas >= 2 && swap_every > 0 && sample_every % swap_every == 0,
                "invalid replica settings"
            );
            ensure!(
                like_charge_weight == 0. || charge_groups.is_some(),
                "--like-charge-weight needs --charge-groups"
            );
            let groups: Vec<ChargeGroup> = match &charge_groups {
                Some(f) => serde_json::from_slice(&fs::read(f)?)?,
                None => Vec::new(),
            };
            let mut chem: ChemistryModel = match &chemistry_model {
                Some(f) => serde_json::from_slice(&fs::read(f)?)?,
                None => ChemistryModel::default(),
            };
            apply_salt_config(
                &mut chem,
                &salt_type,
                salt_concentration_m,
                &salt_concs,
                hofmeister_zero_param,
            )?;
            fs::create_dir_all(&out)?;
            let tree = shape_tree(&shape)?;
            let n = tree.shape.atoms.len();
            let ladder: Vec<f64> = (0..replicas)
                .map(|k| eps_min + (eps_max - eps_min) * k as f64 / (replicas - 1) as f64)
                .collect();
            let mut mcs = Vec::new();
            let mut radius = 0.;
            let mut rngs: Vec<StdRng> = (0..replicas)
                .map(|k| StdRng::seed_from_u64(seed * 7919 + k as u64))
                .collect();
            ensure!(
                memory_lambda_floor == 0. || dock_probability > 0.,
                "rex memory needs docking (--dock-probability > 0)"
            );
            ensure!(
                !memory_only || memory_lambda_floor > 0.,
                "--memory-only requires --memory-lambda-floor > 0"
            );
            let mut dock_prior_components = Vec::new();
            let cs = ClusterSettings {
                max_size: cluster_max_size,
                fk_beta: cluster_fk_beta,
                dock_probability: cluster_dock_probability,
                reinsertion_probability: cluster_reinsertion_probability,
                translation: cluster_translation,
                rotation: cluster_rotation_degrees.to_radians(),
                size_scaling: !cluster_no_size_scaling,
            };
            for k in 0..replicas {
                let (poses, fixed, r) = start_state(
                    &tree,
                    &seed_config,
                    seed_count,
                    free_bodies,
                    concentration_um,
                    seed * 1000 + k as u64,
                )?;
                radius = r;
                let wall = Container::new(r, &tree)?;
                mcs.push(MorphMc::new(
                    tree.clone(),
                    wall,
                    hard_sphere(n, true),
                    SquareWell {
                        epsilon: ladder[k],
                        width,
                    },
                    poses,
                    fixed,
                )?
                .with_like_charge(LikeCharge {
                    weight: like_charge_weight,
                    cutoff: like_charge_cutoff,
                    groups: groups.clone(),
                })?
                .with_chemistry_model(chem.clone())?);
                if dock_probability > 0. || (cluster_probability > 0. && cluster_dock_probability > 0.) {
                    let mc = mcs.pop().expect("replica");
                    let mut mc = mc.with_contact_library(dock_library_gap)?;
                    let surf_prior = if surface_prior_samples > 0 {
                        let mut prng = StdRng::seed_from_u64(seed ^ 0x50fa_ce00);
                        mc.generate_surface_normal_prior(&mut prng, surface_prior_samples, surface_prior_beta)
                    } else {
                        Vec::new()
                    };
                    if k == 0 && memory_lambda_floor == 0. && !surf_prior.is_empty() {
                        dock_prior_components = surf_prior.iter().map(|&(p, _)| p).collect();
                    }
                    if memory_lambda_floor > 0. {
                        let mut prior = match &memory_prior_model {
                            Some(f) => prior_from_model(f, &shape, r)?,
                            None => Vec::new(),
                        };
                        prior.extend(surf_prior);
                        let eff_lambda_prior = if memory_lambda_prior > 0. {
                            memory_lambda_prior
                        } else if !prior.is_empty() {
                            2.0
                        } else {
                            0.0
                        };
                        ensure!(
                            !(memory_lambda > 0.0 && memory_lambda_n > 0.0),
                            "specify at most one of --memory-lambda and --memory-lambda-N"
                        );
                        let eff_memory_lambda = if memory_lambda_n > 0.0 {
                            memory_lambda_n / (mc.poses().len().max(1) as f64)
                        } else {
                            memory_lambda
                        };
                        mc = mc.with_memory(
                            MemorySettings {
                                lambda_floor: memory_lambda_floor,
                                lambda_prior: eff_lambda_prior,
                                lambda: eff_memory_lambda,
                                death: memory_death,
                                sigma_translation: memory_sigma_translation,
                                sigma_rotation: memory_sigma_rotation_degrees.to_radians(),
                                floor_sigma: memory_floor_sigma,
                            },
                            prior,
                            &mut rngs[k],
                        )?;
                    }
                    mcs.push(mc);
                }
            }
            let dock = DockSettings {
                learned: None,
                library: !memory_only,
                memory_only,
                library_beta: dock_library_beta,
                components: dock_prior_components,
                sigma_translation: dock_sigma_translation,
                sigma_rotation: dock_sigma_rotation_degrees.to_radians(),
                uniform_weight: dock_uniform_weight,
            };
            let mut master = StdRng::seed_from_u64(seed ^ 0xabcdef);
            // level -> replica holding it
            let mut holder: Vec<usize> = (0..replicas).collect();
            let mut swaps = vec![(0u64, 0u64); replicas - 1];
            let exe_sha = std::env::current_exe().ok().and_then(|p| file_sha256(&p));
            let shape_sha = file_sha256(&shape);
            let meta = json!({"git_hash": env!("GIT_HASH"),
                "git_dirty": env!("GIT_DIRTY") == "true",
                "executable_sha256": exe_sha,
                "shape_sha256": shape_sha,
                "shape": shape, "seed_config": seed_config, "seed_count": seed_count,
                "free_bodies": free_bodies, "concentration_um": concentration_um, "vessel_radius": radius,
                "ladder": ladder, "width": width, "sweeps": sweeps, "swap_every": swap_every,
                "sample_every": sample_every, "seed": seed, "charge_groups": charge_groups,
                "dock_probability": dock_probability, "dock_library_gap": dock_library_gap,
                "dock_sigma_translation": dock_sigma_translation,
                "dock_sigma_rotation_degrees": dock_sigma_rotation_degrees,
                "dock_uniform_weight": dock_uniform_weight, "memory_lambda_floor": memory_lambda_floor,
                "memory_lambda": memory_lambda, "memory_lambda_n": memory_lambda_n, "memory_lambda_prior": memory_lambda_prior,
                "memory_prior_model": memory_prior_model, "memory_death": memory_death,
                "memory_sigma_translation": memory_sigma_translation,
                "memory_sigma_rotation_degrees": memory_sigma_rotation_degrees,
                "memory_floor_sigma": memory_floor_sigma, "memory_refresh_per_sweep": memory_refresh_per_sweep,
                "memory_only": memory_only,
                "like_charge_weight": like_charge_weight, "like_charge_cutoff": like_charge_cutoff,
                "moves": "uniform free body; 0.5 tiny (0.1 A, 1 deg) / 0.45 medium (0.5 A, 4 deg) / 0.05 uniform reinsertion",
                "energy": "exact hard-sphere White Bear II morphometry (eta 0.383, R 1.4) + atom square well; exact hard cores and wall"});
            fs::write(
                out.join("config.json"),
                serde_json::to_string_pretty(&meta)?,
            )?;
            let mut trajs = Vec::new();
            for l in 0..replicas {
                let d = out.join(format!("level{l:02}"));
                fs::create_dir_all(&d)?;
                trajs.push(fs::File::create(d.join("trajectory.jsonl"))?);
            }
            let mut log = fs::File::create(out.join("progress.jsonl"))?;
            let t0 = Instant::now();
            let tiny = MoveSettings {
                translation: 0.1,
                rotation: 1f64.to_radians(),
                reinsertion_probability: 0.,
            };
            let medium = MoveSettings {
                translation: 0.5,
                rotation: 4f64.to_radians(),
                reinsertion_probability: 0.,
            };
            let reinsert = MoveSettings {
                translation: 0.,
                rotation: 0.,
                reinsertion_probability: 1.,
            };
            let mut sweep = 0;
            let mut parity = 0;
            loop {
                if sweep % sample_every == 0 {
                    for l in 0..replicas {
                        let r = holder[l];
                        writeln!(
                            trajs[l],
                            "{}",
                            json!({"sweep": sweep, "replica": r, "epsilon": ladder[l],
                            "pairs": mcs[r].pair_count(), "solvation": mcs[r].solvation_energy(),
                            "coordinate_wall_center": mcs[r].coordinate_wall_center(),
                            "poses": mcs[r].poses()})
                        )?;
                        trajs[l].flush()?;
                    }
                    writeln!(
                        log,
                        "{}",
                        json!({"sweep": sweep, "seconds": t0.elapsed().as_secs_f64(),
                        "holder": holder, "pairs": holder.iter().map(|&r| mcs[r].pair_count()).collect::<Vec<_>>(),
                        "swap_accepted": swaps.iter().map(|s| s.1).collect::<Vec<_>>(),
                        "swap_attempts": swaps.iter().map(|s| s.0).collect::<Vec<_>>()})
                    )?;
                    log.flush()?;
                }
                if sweep >= sweeps {
                    break;
                }
                let dock = &dock;
                let cs = &cs;
                std::thread::scope(|sc| -> Result<()> {
                    let handles: Vec<_> = mcs
                        .iter_mut()
                        .zip(rngs.iter_mut())
                        .map(|(mc, rng)| {
                            sc.spawn(move || -> Result<()> {
                                for _ in 0..swap_every * free_bodies {
                                    if gca_probability > 0. && rng.random::<f64>() < gca_probability {
                                        mc.step_gca(rng, gca_fk_beta)?;
                                        continue;
                                    }
                                    if cluster_probability > 0. && rng.random::<f64>() < cluster_probability {
                                        mc.step_cluster(rng, cs, Some(dock))?;
                                        continue;
                                    }
                                    if dock_probability > 0. && rng.random::<f64>() < dock_probability {
                                        mc.step_dock(rng, dock)?;
                                        continue;
                                    }
                                    let u = rng.random::<f64>();
                                    let mv = if u < 0.5 {
                                        tiny
                                    } else if u < 0.95 {
                                        medium
                                    } else {
                                        reinsert
                                    };
                                    mc.step(rng, mv)?;
                                }
                                for _ in 0..swap_every {
                                    if center_shift_probability > 0. && rng.random::<f64>() < center_shift_probability {
                                        mc.step_center_shift(rng)?;
                                    }
                                }
                                for _ in 0..swap_every * memory_refresh_per_sweep {
                                    mc.refresh_memory(rng);
                                }
                                mc.recompute_memory();
                                Ok(())
                            })
                        })
                        .collect();
                    for h in handles {
                        h.join()
                            .map_err(|_| anyhow::anyhow!("replica thread panicked"))??;
                    }
                    Ok(())
                })?;
                sweep += swap_every;
                for l in (parity..replicas - 1).step_by(2) {
                    let (a, b) = (holder[l], holder[l + 1]);
                    let x = (ladder[l + 1] - ladder[l])
                        * (mcs[a].pair_count() - mcs[b].pair_count()) as f64;
                    swaps[l].0 += 1;
                    if x >= 0. || master.random::<f64>() < x.exp() {
                        swaps[l].1 += 1;
                        holder.swap(l, l + 1);
                        mcs[a].set_epsilon(ladder[l + 1]);
                        mcs[b].set_epsilon(ladder[l]);
                    }
                }
                parity = 1 - parity;
            }
            let checks: Vec<Value> = mcs
                .iter()
                .map(|mc| {
                    let (sf, sw) = mc.recompute();
                    json!({"solvation_cached": mc.solvation_energy(), "solvation_recomputed": sf,
                    "well_cached": mc.well_energy(), "well_recomputed": sw,
                    "like_charge_cached": mc.like_energy(), "like_charge_recomputed": mc.recompute_like(),
                    "chemistry_cached": mc.chem_energy(), "chemistry_recomputed": mc.recompute_chem(),
                    "memory_sum_relative_error": mc.memory_sum_error()})
                })
                .collect();
            fs::write(
                out.join("final_check.json"),
                serde_json::to_string_pretty(&checks)?,
            )?;
        }
        Cmd::Run {
            phase_field_seed,
            phase_width,
            shape,
            seed_config,
            seed_count,
            free_bodies,
            concentration_um,
            epsilon,
            width,
            no_solvation,
            no_reinsertion,
            dock_components,
            dock_model,
            dock_probability,
            dock_sigma_translation,
            dock_sigma_rotation_degrees,
            dock_uniform_weight,
            dock_library,
            dock_repeat_fraction,
            dock_repeat_local,
            dock_repeat_pair_fraction,
            dock_library_gap,
            dock_library_beta,
            surface_prior_samples,
            surface_prior_beta,
            memory_lambda,
            memory_lambda_n,
            memory_lambda_floor,
            memory_lambda_prior,
            memory_prior_model,
            memory_death,
            memory_sigma_translation,
            memory_sigma_rotation_degrees,
            memory_floor_sigma,
            memory_refresh_per_sweep,
            memory_only,
            charge_groups,
            like_charge_weight,
            like_charge_cutoff,
            chemistry_model,
            salt_type,
            salt_concentration_m,
            salt_concs,
            hofmeister_zero_param,
            cluster_probability,
            cluster_max_size,
            cluster_fk_beta,
            cluster_dock_probability,
            cluster_reinsertion_probability,
            cluster_translation,
            cluster_rotation_degrees,
            cluster_no_size_scaling,
            gca_probability,
            gca_fk_beta,
            center_shift_probability,
            sweeps,
            sample_every,
            seed,
            out,
        } => {
            fs::create_dir_all(&out)?;
            let tree = shape_tree(&shape)?;
            let n = tree.shape.atoms.len();
            let (poses, fixed, radius) = start_state(
                &tree,
                &seed_config,
                seed_count,
                free_bodies,
                concentration_um,
                seed,
            )?;
            let wall = Container::new(radius, &tree)?;
            let model = hard_sphere(n, !no_solvation);
            let t0 = Instant::now();
            let mc = MorphMc::new(
                tree,
                wall,
                model,
                SquareWell { epsilon, width },
                poses,
                fixed,
            )?;
            ensure!(
                like_charge_weight == 0. || charge_groups.is_some(),
                "--like-charge-weight needs --charge-groups"
            );
            let groups: Vec<ChargeGroup> = match &charge_groups {
                Some(f) => serde_json::from_slice(&fs::read(f)?)?,
                None => Vec::new(),
            };
            let mut chem: ChemistryModel = match &chemistry_model {
                Some(f) => serde_json::from_slice(&fs::read(f)?)?,
                None => ChemistryModel::default(),
            };
            apply_salt_config(
                &mut chem,
                &salt_type,
                salt_concentration_m,
                &salt_concs,
                hofmeister_zero_param,
            )?;
            let salt_concs_effective = chem.salt_concs;
            let hofmeister_weights_effective = chem.hofmeister_weights;
            ensure!(
                (0.0..=1.0).contains(&dock_repeat_pair_fraction)
                    && (dock_repeat_pair_fraction == 0. || (dock_repeat_fraction > 0.
                        && free_bodies >= 2 && dock_uniform_weight > 0. && dock_uniform_weight < 1.
                        && dock_sigma_translation.is_finite() && dock_sigma_translation > 0.
                        && dock_sigma_rotation_degrees.is_finite() && dock_sigma_rotation_degrees > 0.)),
                "--dock-repeat-pair-fraction requires [0,1], positive repeat fraction and widths, two mobile bodies and uniform weight in (0,1)"
            );
            ensure!(
                !dock_repeat_local || (dock_repeat_fraction > 0.
                    && dock_sigma_translation.is_finite() && dock_sigma_translation > 0.
                    && dock_sigma_rotation_degrees.is_finite() && dock_sigma_rotation_degrees > 0.),
                "--dock-repeat-local requires positive --dock-repeat-fraction and dock widths"
            );
            ensure!(
                (0.0..=1.0).contains(&dock_repeat_fraction)
                    && (dock_repeat_fraction == 0.
                        || ((dock_library || memory_only) && dock_probability > 0.
                            && chem.endpoint_repeat == 0.)),
                "--dock-repeat-fraction requires [0,1], positive docking probability, \
                 --dock-library or --memory-only, and no endpoint_repeat energy"
            );
            let mut mc = mc
                .with_like_charge(LikeCharge {
                    weight: like_charge_weight,
                    cutoff: like_charge_cutoff,
                    groups,
                })?
                .with_chemistry_model(chem)?;
            if dock_library || memory_only || memory_lambda_floor > 0. {
                ensure!(
                    dock_model.is_none() && dock_components.is_none(),
                    "--dock-library / --memory-only excludes --dock-model and --dock-components"
                );
                mc = mc.with_contact_library(dock_library_gap)?;
            }
            let mut rng = StdRng::seed_from_u64(seed);
            let surf_prior = if surface_prior_samples > 0 {
                let mut prng = StdRng::seed_from_u64(seed ^ 0x50fa_ce00);
                mc.generate_surface_normal_prior(&mut prng, surface_prior_samples, surface_prior_beta)
            } else {
                Vec::new()
            };
            let eff_memory_lambda = if memory_lambda_n > 0.0 {
                memory_lambda_n / (mc.poses().len().max(1) as f64)
            } else {
                memory_lambda
            };
            if memory_lambda_floor > 0. {
                ensure!(
                    dock_library || memory_only,
                    "memory needs --dock-library or --memory-only"
                );
                ensure!(
                    !(memory_lambda > 0.0 && memory_lambda_n > 0.0),
                    "specify at most one of --memory-lambda and --memory-lambda-N"
                );
                let mut prior = match &memory_prior_model {
                    Some(f) => prior_from_model(f, &shape, radius)?,
                    None => Vec::new(),
                };
                prior.extend(surf_prior.iter().copied());
                let eff_lambda_prior = if memory_lambda_prior > 0. {
                    memory_lambda_prior
                } else if !prior.is_empty() {
                    2.0
                } else {
                    0.0
                };
                mc = mc.with_memory(
                    MemorySettings {
                        lambda_floor: memory_lambda_floor,
                        lambda_prior: eff_lambda_prior,
                        lambda: eff_memory_lambda,
                        death: memory_death,
                        sigma_translation: memory_sigma_translation,
                        sigma_rotation: memory_sigma_rotation_degrees.to_radians(),
                        floor_sigma: memory_floor_sigma,
                    },
                    prior,
                    &mut rng,
                )?;
            } else {
                ensure!(
                    !memory_only,
                    "--memory-only requires --memory-lambda-floor > 0"
                );
            }
            let phase_width = phase_field_seed.map(|_| phase_width.unwrap_or(0.5));
            if let Some(field) = phase_field_seed {
                ensure!(cluster_probability == 0. && gca_probability == 0.,
                    "internal phases are incompatible with FK and GCA moves");
                mc.enable_internal_phase(field, phase_width.unwrap(), &mut rng)?;
            }
            let exe_sha = std::env::current_exe().ok().and_then(|p| file_sha256(&p));
            let shape_sha = file_sha256(&shape);
            let chem_sha = chemistry_model.as_deref().and_then(file_sha256);
            let meta = json!({"git_hash": env!("GIT_HASH"),
                "phase_field_seed": phase_field_seed,
                "phase_width": phase_width,
                "git_dirty": env!("GIT_DIRTY") == "true",
                "executable_sha256": exe_sha,
                "shape_sha256": shape_sha,
                "chemistry_model_sha256": chem_sha,
                "shape": shape, "seed_config": seed_config, "seed_count": seed_count,
                "free_bodies": free_bodies, "concentration_um": concentration_um, "vessel_radius": radius,
                "epsilon": epsilon, "width": width, "solvation": !no_solvation, "sweeps": sweeps,
                "charge_groups": charge_groups, "like_charge_weight": like_charge_weight,
                "like_charge_cutoff": like_charge_cutoff, "chemistry_model": chemistry_model,
                "salt_type": salt_type, "salt_concentration_m": salt_concentration_m,
                "salt_concs_effective": salt_concs_effective,
                "hofmeister_weights_effective": hofmeister_weights_effective,
                "dock_library_beta": dock_library_beta, "dock_repeat_fraction": dock_repeat_fraction,
                "dock_repeat_local": dock_repeat_local,
                "dock_repeat_pair_fraction": dock_repeat_pair_fraction,
                "surface_prior_samples": surface_prior_samples,
                "surface_prior_beta": surface_prior_beta,
                "surface_prior_generated_poses": surf_prior.len(),
                "cluster_probability": cluster_probability, "cluster_max_size": cluster_max_size,
                "cluster_fk_beta": cluster_fk_beta, "cluster_dock_probability": cluster_dock_probability,
                "cluster_reinsertion_probability": cluster_reinsertion_probability,
                "cluster_translation": cluster_translation,
                "cluster_rotation_degrees": cluster_rotation_degrees,
                "cluster_size_scaling": !cluster_no_size_scaling,
                "gca_probability": gca_probability, "gca_fk_beta": gca_fk_beta,
                "center_shift_probability": center_shift_probability,
                "memory_lambda": eff_memory_lambda,
                "memory_lambda_n": memory_lambda_n,
                "memory_lambda_floor": memory_lambda_floor, "memory_lambda_prior": memory_lambda_prior,
                "memory_prior_model": memory_prior_model, "memory_death": memory_death,
                "memory_sigma_translation": memory_sigma_translation,
                "memory_sigma_rotation_degrees": memory_sigma_rotation_degrees,
                "memory_floor_sigma": memory_floor_sigma,
                "memory_refresh_per_sweep": memory_refresh_per_sweep,
                "memory_only": memory_only,
                "sample_every": sample_every, "seed": seed,
                "moves": if no_reinsertion {
                    "uniform free body; 0.5 tiny (0.1 A, 1 deg) / 0.5 medium (0.5 A, 4 deg); optional FK rigid cluster + half-turn GCA"
                } else {
                    "uniform free body; 0.5 tiny (0.1 A, 1 deg) / 0.45 medium (0.5 A, 4 deg) / 0.05 uniform reinsertion; optional FK rigid cluster + half-turn GCA"
                },
                "energy": "exact hard-sphere White Bear II morphometry (eta 0.383, R 1.4) + atom square well + like-charge + chemistry residual; exact hard cores and wall"});
            fs::write(
                out.join("config.json"),
                serde_json::to_string_pretty(&meta)?,
            )?;
            let learned = match &dock_model {
                Some(f) => {
                    let raw = fs::read(f)?;
                    let sha = tetramer_mc::simulation::hash_bytes(&fs::read(&shape)?);
                    let frozen =
                        tetramer_mc::proposal::FrozenRelativePoseProposal::from_json_str_open(
                            std::str::from_utf8(&raw)?,
                            [2. * radius; 3],
                            0.1,
                            &sha,
                        )?;
                    Some(std::sync::Arc::new(
                        tetramer_mc::docking::DockingProposal::new(
                            frozen,
                            tetramer_mc::docking::DockingMethod::PosteriorInvolution,
                            0.9,
                            [0.; 3],
                        )?,
                    ))
                }
                None => None,
            };
            let mut base_components: Vec<Pose> = match &dock_components {
                Some(f) => serde_json::from_slice(&fs::read(f)?)?,
                None => Vec::new(),
            };
            if memory_lambda_floor == 0. && !surf_prior.is_empty() {
                base_components.extend(surf_prior.iter().map(|&(p, _)| p));
            }
            let dock = if (dock_probability > 0. || (cluster_probability > 0. && cluster_dock_probability > 0.))
                && (learned.is_some() || !base_components.is_empty() || dock_library || memory_only)
            {
                Some(DockSettings {
                    learned,
                    library: dock_library && !memory_only,
                    memory_only,
                    library_beta: dock_library_beta,
                    components: base_components,
                    sigma_translation: dock_sigma_translation,
                    sigma_rotation: dock_sigma_rotation_degrees.to_radians(),
                    uniform_weight: dock_uniform_weight,
                })
            } else {
                None
            };
            let cs = ClusterSettings {
                max_size: cluster_max_size,
                fk_beta: cluster_fk_beta,
                dock_probability: cluster_dock_probability,
                reinsertion_probability: cluster_reinsertion_probability,
                translation: cluster_translation,
                rotation: cluster_rotation_degrees.to_radians(),
                size_scaling: !cluster_no_size_scaling,
            };
            fs::write(
                out.join("dock.json"),
                serde_json::to_string_pretty(
                    &json!({"components": dock_components, "model": dock_model, "library": dock_library && !memory_only,
                    "memory_only": memory_only,
                    "library_gap": dock_library_gap, "probability": dock_probability,
                    "repeat_fraction": dock_repeat_fraction, "repeat_local": dock_repeat_local,
                    "repeat_pair_fraction": dock_repeat_pair_fraction,
                    "sigma_translation": dock_sigma_translation, "sigma_rotation_degrees": dock_sigma_rotation_degrees,
                    "uniform_weight": dock_uniform_weight}),
                )?,
            )?;
            let mut traj = fs::File::create(out.join("trajectory.jsonl"))?;
            let mut log = fs::File::create(out.join("progress.jsonl"))?;
            ensure!(free_bodies > 0, "no free bodies");
            let tiny = MoveSettings {
                translation: 0.1,
                rotation: 1f64.to_radians(),
                reinsertion_probability: 0.,
            };
            let medium = MoveSettings {
                translation: 0.5,
                rotation: 4f64.to_radians(),
                reinsertion_probability: 0.,
            };
            let reinsert = MoveSettings {
                translation: 0.,
                rotation: 0.,
                reinsertion_probability: 1.,
            };
            for sweep in 0..=sweeps {
                if sweep % sample_every == 0 {
                    writeln!(
                        traj,
                        "{}",
                        json!({"sweep": sweep, "coordinate_wall_center": mc.coordinate_wall_center(), "poses": mc.poses(), "memory": mc.memory_slots(), "phase_angles": mc.phase_angles()})
                    )?;
                    let s = mc.stats;
                    writeln!(
                        log,
                        "{}",
                        json!({"sweep": sweep, "seconds": t0.elapsed().as_secs_f64(),
                        "solvation": mc.solvation_energy(), "well": mc.well_energy(), "like_charge": mc.like_energy(), "chemistry": mc.chem_energy(), "contacts": mc.contact_count(),
                        "attempts": s.attempts, "accepted": s.accepted, "hard_rejected": s.hard_rejected,
                        "wall_rejected": s.wall_rejected, "reinsertion_attempts": s.reinsertion_attempts,
                        "reinsertion_accepted": s.reinsertion_accepted, "dock_attempts": s.dock_attempts, "dock_accepted": s.dock_accepted,
                        "repeat_attempts": s.repeat_attempts, "repeat_draws": s.repeat_draws,
                        "repeat_valid": s.repeat_valid, "repeat_accepted": s.repeat_accepted,
                        "pair_attempts": s.pair_attempts, "pair_draws": s.pair_draws,
                        "pair_valid": s.pair_valid, "pair_accepted": s.pair_accepted,
                        "repeat_log_proposal_sum": s.repeat_log_proposal_sum,
                        "repeat_log_target_sum": s.repeat_log_target_sum,
                        "repeat_acceptance_sum": s.repeat_acceptance_sum,
                        "cluster_attempts": s.cluster_attempts, "cluster_accepted": s.cluster_accepted,
                        "cluster_multibody_attempts": s.cluster_multibody_attempts, "cluster_multibody_accepted": s.cluster_multibody_accepted,
                        "cluster_dock_attempts": s.cluster_dock_attempts, "cluster_dock_accepted": s.cluster_dock_accepted,
                        "cluster_reinsertion_attempts": s.cluster_reinsertion_attempts, "cluster_reinsertion_accepted": s.cluster_reinsertion_accepted,
                        "cluster_pinned_rejected": s.cluster_pinned_rejected, "cluster_cap_rejected": s.cluster_cap_rejected,
                        "gca_attempts": s.gca_attempts, "gca_accepted": s.gca_accepted, "gca_moved_bodies": s.gca_moved_bodies,
                        "center_shift_attempts": s.center_shift_attempts, "center_shift_accepted": s.center_shift_accepted})
                    )?;
                    log.flush()?;
                    traj.flush()?;
                }
                if sweep == sweeps {
                    break;
                }
                for _ in 0..free_bodies {
                    if gca_probability > 0. && rng.random::<f64>() < gca_probability {
                        mc.step_gca(&mut rng, gca_fk_beta)?;
                        continue;
                    }
                    if cluster_probability > 0. && rng.random::<f64>() < cluster_probability {
                        mc.step_cluster(&mut rng, &cs, dock.as_ref())?;
                        continue;
                    }
                    if let Some(d) = &dock {
                        if dock_probability > 0. && rng.random::<f64>() < dock_probability {
                            if dock_repeat_fraction > 0. && rng.random::<f64>() < dock_repeat_fraction {
                                if dock_repeat_pair_fraction > 0. && rng.random::<f64>() < dock_repeat_pair_fraction {
                                    mc.step_repeat_pair(&mut rng, d)?;
                                } else if dock_repeat_local {
                                    mc.step_repeat_local(&mut rng, d)?;
                                } else {
                                    mc.step_repeat_dock(&mut rng, d)?;
                                }
                            } else {
                                mc.step_dock(&mut rng, d)?;
                            }
                            continue;
                        }
                    }
                    let u = rng.random::<f64>();
                    let mv = if u < 0.5 {
                        tiny
                    } else if no_reinsertion || u < 0.95 {
                        medium
                    } else {
                        reinsert
                    };
                    mc.step(&mut rng, mv)?;
                }
                if center_shift_probability > 0. && rng.random::<f64>() < center_shift_probability {
                    mc.step_center_shift(&mut rng)?;
                }
                for _ in 0..memory_refresh_per_sweep {
                    mc.refresh_memory(&mut rng);
                }
                mc.phase_sweep(&mut rng);
                mc.recompute_memory();
            }
            let (sf, sw) = mc.recompute();
            fs::write(
                out.join("final_check.json"),
                serde_json::to_string_pretty(&json!({
                "solvation_cached": mc.solvation_energy(), "solvation_recomputed": sf,
                "well_cached": mc.well_energy(), "well_recomputed": sw,
                "like_charge_cached": mc.like_energy(), "like_charge_recomputed": mc.recompute_like(),
                "chemistry_cached": mc.chem_energy(), "chemistry_recomputed": mc.recompute_chem(),
                "phase_cached": mc.phase_energy(false), "phase_recomputed": mc.phase_energy(true),
                "memory_sum_relative_error": mc.memory_sum_error()}))?,
            )?;
        }
    }
    Ok(())
}
