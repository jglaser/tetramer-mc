use anyhow::Result;
use clap::Parser;
use std::io::BufRead;
use std::path::PathBuf;
use tetramer_mc::{
    geometry::{Placed, Shape, SphereTree},
    math::Pose,
    morph_mc::crystal_balance::{dock_flux, fragment_properties, site_integral},
};

#[derive(Parser)]
enum Probe {
    /// Exchange walkers between the two frozen fields through their B1 reference.
    Exchange {
        dir: PathBuf,
        schedule: PathBuf,
        seed: u64,
    },
    /// Importance samples for a bulk or surface vacancy at body zero.
    SiteBank {
        dir: PathBuf,
        samples: usize,
        seed: u64,
        #[arg(long)]
        pair_basis: bool,
    },
    /// Check augmented-state docking flux from a B1 move-scan seed directory.
    Balance {
        root: PathBuf,
        /// Use the repeat-release replica directory layout instead of move-scan.
        #[arg(long)]
        replica: Option<usize>,
    },
    /// Initial seed detachment energies and hard monomer volume.
    Fragment { dir: PathBuf },
    /// Joint local partition function around a labeled finite fragment.
    Basin {
        dir: PathBuf,
        reference: PathBuf,
        seed: u64,
        particles: usize,
        steps: usize,
        /// Emit monomer atom indices for every contact of each final particle.
        #[arg(long)]
        incidence: bool,
    },
    /// Fixed-cell periodic local-move stability control.
    Periodic {
        dir: PathBuf,
        arm: String,
        seed: u64,
        sweeps: usize,
    },
    /// Free energy windows: Einstein springs, hard insertions or chemistry coupling.
    Thermo {
        dir: PathBuf,
        schedule: PathBuf,
        seed: u64,
    },
    /// Periodic phase diagnostic: local moves and relocation, optional variable cell.
    Phase {
        dir: PathBuf,
        seed: u64,
        sweeps: usize,
        /// Reduced pressure in inverse cubic Angstroms. Omit for constant volume.
        #[arg(long)]
        pressure: Option<f64>,
        /// Uniformly place extra nonoverlapping molecules before release.
        #[arg(long, default_value_t = 0)]
        fill: usize,
        #[arg(long, default_value_t = 0)]
        insertions: usize,
        /// Retain only hard exclusion, still measuring the contact graph.
        #[arg(long)]
        hard: bool,
    },
    /// List all atomic contacts below 4 A in each trajectory frame.
    Contacts {
        shape: PathBuf,
        trajectories: Vec<PathBuf>,
    },
    /// Integrate one registered site against an isolated molecule (A^3).
    Site {
        dir: PathBuf,
        body: usize,
        samples: usize,
        seed: u64,
        /// Include conditional internal-phase insertion at widths 0.5, 0.75 and 1.
        #[arg(long)]
        phase_field_seed: Option<u64>,
        /// Resample the registered pose population during annealing.
        #[arg(long)]
        resample: bool,
        /// Number of intermediate temperature steps per valid draw.
        #[arg(long, default_value_t = 0)]
        anneal: usize,
    },
}

fn main() -> Result<()> {
    match Probe::parse() {
        Probe::Exchange {
            dir,
            schedule,
            seed,
        } => tetramer_mc::morph_mc::periodic_crystal::exchange::run(&dir, &schedule, seed),
        Probe::Thermo {
            dir,
            schedule,
            seed,
        } => tetramer_mc::morph_mc::periodic_crystal::thermo::run(&dir, &schedule, seed),
        Probe::SiteBank {
            dir,
            samples,
            seed,
            pair_basis,
        } => tetramer_mc::morph_mc::crystal_balance::site_bank(&dir, samples, seed, pair_basis),
        Probe::Balance { root, replica } => dock_flux(&root, replica),
        Probe::Fragment { dir } => fragment_properties(&dir),
        Probe::Basin {
            dir,
            reference,
            seed,
            particles,
            steps,
            incidence,
        } => tetramer_mc::morph_mc::periodic_crystal::basin::run_with_incidence(
            &dir, &reference, seed, particles, steps, incidence,
        ),
        Probe::Periodic {
            dir,
            arm,
            seed,
            sweeps,
        } => tetramer_mc::morph_mc::periodic_crystal::run(&dir, &arm, seed, sweeps),
        Probe::Phase {
            dir,
            seed,
            sweeps,
            pressure,
            fill,
            insertions,
            hard,
        } => tetramer_mc::morph_mc::periodic_crystal::phase::run(
            &dir, seed, sweeps, pressure, fill, insertions, hard,
        ),
        Probe::Contacts {
            shape,
            trajectories,
        } => {
            let mut shape: Shape = serde_json::from_slice(&std::fs::read(shape)?)?;
            for a in &mut shape.atoms {
                a.radius = 2.;
            }
            let tree = SphereTree::new(shape)?;
            let reach = (2. * tree.bound).powi(2);
            for path in trajectories {
                for line in std::io::BufReader::new(std::fs::File::open(path)?).lines() {
                    #[derive(serde::Deserialize)]
                    struct Frame {
                        poses: Vec<Pose>,
                        sweep: usize,
                    }
                    let frame: Frame = serde_json::from_str(&line?)?;
                    let placed: Vec<_> = frame.poses.iter().copied().map(Placed::new).collect();
                    let mut edges = Vec::new();
                    for (i, a) in placed.iter().enumerate() {
                        for (j, b) in placed.iter().enumerate().skip(i + 1) {
                            let dx = tetramer_mc::math::sub(
                                frame.poses[i].position,
                                frame.poses[j].position,
                            );
                            if tetramer_mc::math::dot(dx, dx) <= reach && tree.overlaps(a, b) {
                                edges.push((i, j));
                            }
                        }
                    }
                    println!("{}", serde_json::json!({"sweep":frame.sweep,"edges":edges}));
                }
            }
            Ok(())
        }
        Probe::Site {
            dir,
            body,
            samples,
            seed,
            anneal,
            phase_field_seed,
            resample,
        } => site_integral(&dir, body, samples, seed, anneal, phase_field_seed, resample),
    }
}
