//! Exact Metropolis sampler of identical rigid bodies in a spherical vessel with
//! morphometric solvation plus a pairwise atom square well:
//!   beta E = beta F_solv (exact union measures, `solvation`)
//!          - epsilon * #{atom pairs (i in A, j in B != A): |x_i - x_j| < r_i + r_j + width}
//! with exact atom hard cores (`SphereTree`) and an exact spherical wall (`Container`).
//! Moves of one non-fixed body chosen uniformly: a local move (Gaussian translation,
//! Cayley rotation with a symmetric Gaussian generator) or a uniform reinsertion (position
//! uniform in the vessel ball, Haar orientation). Both kernels are symmetric, so the
//! acceptance is min(1, exp(-beta dE)).
use crate::{
    geometry::{Placed, SphereTree},
    math::{
        Pose, Vec3, add, cayley, matmul, matvec, norm, quaternion, rotation, scale, sub, transpose,
    },
    memory_core,
    morphometry::BallGrid,
    physics_core,
    solvation::{SolvationModel, SolvationState},
    spherical::Container,
};
use anyhow::{Result, ensure};
use rand::{RngExt, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct SquareWell {
    /// kT per atom pair in range.
    pub epsilon: f64,
    /// Range beyond contact of the van der Waals spheres, A.
    pub width: f64,
}

/// A charged group of the body template: atom indices, sign and fractional charge.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
pub struct ChargeGroup {
    pub atoms: Vec<usize>,
    pub sign: i8,
    pub fraction: f64,
}

/// Like-charge contact penalty:
///   + weight * sum f_g f_h over like-signed groups g, h on different bodies
///     whose closest atom centres are nearer than `cutoff`.
#[derive(Clone, Debug, Default)]
pub struct LikeCharge {
    /// kT per pair of full like charges in contact.
    pub weight: f64,
    /// Closest atom-centre distance for contact, A.
    pub cutoff: f64,
    pub groups: Vec<ChargeGroup>,
}

/// Learned SE(3)-invariant interface chemistry + hydration-shell solvation model (Formulation 6b):
/// evaluates direct neutral and cationic H-bonds, bilateral-cationic anion-bridge triads,
/// water-bridged polar networks (gated by like-polar clashes), unsatisfied buried polar
/// and charged desolvation penalties, and optional 5-feature hydration-shell morphometric
/// solvation (`solv_weights`: `[w_p2, w_p3, w_a1, w_a2, w_a05]` for gap `g < 2.8 A`)
/// between interacting bodies.
#[derive(Clone, Debug, Default, serde::Deserialize, serde::Serialize)]
pub struct ChemistryModel {
    /// Standalone atom-type contributions in kT for d <= 3.5 and 3.5 < d <= 4 A.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub endpoint_weights: std::collections::BTreeMap<String, [f64; 2]>,
    /// Sum nonnegative Mayer contributions before converting to pair energy.
    #[serde(default)]
    pub endpoint_mayer: bool,
    /// Positive Boltzmann factors by extent, unordered atom pair, shell and shared atom.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interface_weights: Vec<Vec<f64>>,
    /// Fixed log-Boltzmann residual on the same normalized histogram as interface_weights.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interface_residual: Vec<Vec<f64>>,
    /// One quenched surface field, indexed in the monomer's atom order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interface_field: Vec<f64>,
    /// Constant in kT per contacting pair, for dilute association matching.
    #[serde(default)]
    pub interface_offset: f64,
    #[serde(skip)]
    pub interface_types: Vec<usize>,
    #[serde(default)]
    pub endpoint_mayer_wedge: bool,
    /// Offset per contacting body pair, then symmetric energy cap (zero disables cap).
    #[serde(default)]
    pub endpoint_offset: f64,
    #[serde(default)]
    pub endpoint_cap: f64,
    /// Energy per unordered pair of neighbours, in equal bins of the COM angle cosine.
    #[serde(default)]
    pub endpoint_wedge: Vec<f64>,
    /// Shared linear residual on pairs of directed interface patches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_orientation: Option<[f64; 8]>,
    /// Attraction (kT) for repeated outer interfaces along four-body contact paths.
    #[serde(default)]
    pub endpoint_repeat: f64,
    #[serde(skip)]
    pub endpoint_roles: Vec<i8>,
    #[serde(skip)]
    pub endpoint_atoms: Vec<[f64; 2]>,
    /// Per-atom 8-bit chemistry flags (length = number of body atoms, or empty if disabled).
    pub flags: Vec<u8>,
    /// Feature weights [w_hb, w_chb, w_cl, w_wb, w_clash, w_upol, w_uchg] in kT.
    pub weights: [f64; 7],
    /// Optional cap (`> 0`) on water-bridge score before clash gating (`0.0` = uncapped per-atom saturation).
    #[serde(default)]
    pub wb_cap: f64,
    /// Optional 5-feature hydration-shell morphometric solvation weights
    /// `[w_p2, w_p3, w_a1, w_a2, w_a05]` in kT for pairwise gap `g = d - (r_i + r_j) < 2.8 A`.
    #[serde(default)]
    pub solv_weights: [f64; 5],
    /// Optional cap (`> 0` in kT) on attractive pairwise hydration-shell solvation (`e_solv >= -solv_cap`),
    /// preventing unbounded linear solvation runaway on oversized non-native patches (`0.0` = uncapped).
    #[serde(default)]
    pub solv_cap: f64,
    /// Optional smooth Hermite burial gate `[b_on, b_full]` (in kT of `-e_solv_raw`) multiplying
    /// attractive polar/ion-bridge chemistry (`s_hb, s_chb, s_cl, s_wb`); disabled when `b_full <= b_on`.
    #[serde(default)]
    pub burial_gate: [f64; 2],
    /// Optional 2-feature SE(3)-invariant Stillinger-Weber / Tersoff 3-body cooperative
    /// weights `[w_wedge, w_tri]` in kT (`>= 0` for attraction) across contacting surface
    /// patches `s_{ij}` on a shared vertex body `i`.
    #[serde(default)]
    pub coop_weights: [f64; 2],
    /// Half-saturation surface burial scale `s_0` (default `15.0`) for `phi(s) = s / (s + s_0)`.
    #[serde(default = "default_coop_s0")]
    pub coop_s0: f64,
    /// Learned 3-body Lawrence-Colman junction weights `[w_seal, w_sat]` in kT:
    /// `-w_seal * (W_ABC / (W_ABC + junc_w0)) * (1 - R_ABC^2)^2 + w_sat * W_ABC * R_ABC^2`,
    /// where `N_A = R_A sum_{i in A} u_i^(A,B) u_i^(A,C) n_i^body`,
    /// `W_ABC = ||N_A|| + ||N_B|| + ||N_C||`, and `R_ABC = ||N_A + N_B + N_C|| / W_ABC`.
    #[serde(default)]
    pub junc_weights: [f64; 2],
    /// Half-saturation scale `W_0` (default `4.0`) for `W_ABC / (W_ABC + W_0)`.
    #[serde(default = "default_junc_w0")]
    pub junc_w0: f64,
    /// Learned monomer-level Cl-bridge pre-organization activity per atom `a_i in (0, 1]`
    /// (default `1.0` if empty).
    #[serde(default)]
    pub atom_cl_activity: Vec<f64>,
    /// Learned continuous Gaussian environment weights `[c_cat, w_ani, w_acc, w_hb]`
    /// for smooth, cutoff-free anion-bridge scoring (default `[0.04, 1.5, 2.0, 2.0]`).
    #[serde(default = "default_cl_env_weights")]
    pub cl_env_weights: [f64; 4],
    /// Learned per-atom contrastive cosine-similarity left embeddings `u_i in S^7`
    /// (length = number of body atoms, or empty if disabled).
    #[serde(default)]
    pub cos_u: Vec<[f64; 8]>,
    /// Learned per-atom contrastive cosine-similarity right embeddings `v_i in S^7`
    /// (length = number of body atoms, or empty if disabled).
    #[serde(default)]
    pub cos_v: Vec<[f64; 8]>,
    /// Learned per-atom surface cosine activity `a_i in [0, 1]`
    /// (length = number of body atoms, or empty if disabled).
    #[serde(default)]
    pub cos_activity: Vec<f64>,
    /// Contrastive cosine energy weights `[w_cos_pos, w_cos_neg]` in kT:
    /// `-g_burial * w_cos_pos * S_cos` for `S_cos >= 0`, and `-w_cos_neg * S_cos` (`> 0` repulsive) for `S_cos < 0`.
    #[serde(default)]
    pub cos_weights: [f64; 2],
    /// Optional 3-parameter Hill-function cooperative switch `[c_max, s_0, c_neg]` mapping raw surface
    /// cosine score `s_raw` to `S_cos = c_max * ((s_raw / s_0)^6 - c_neg) / ((s_raw / s_0)^6 + 1)`.
    #[serde(default)]
    pub cos_sat: [f64; 3],
    /// Monomer minimum steric contact distance `D_min` (in A) computed at hydration time from
    /// the monomer's smallest principal inertia radius `2 * sqrt(5/3) * Rg_min`, used to reject
    /// self-overlapping cyclic screw pitches `1.35 A < ||t_pitch|| < 0.80 * D_min`.
    #[serde(default)]
    pub d_min_monomer: f64,
    /// Optional universal monomer Cl-bridge intramolecular saturation parameters `[w_intra_acc, w_intra_ani]`.
    #[serde(default)]
    pub universal_cl_intra: [f64; 2],
    /// Optional 19-dim conformer descriptor anchors `g_s` for the universal monomer-hydrated operator.
    #[serde(default)]
    pub universal_g_anchors: Vec<[f64; 19]>,
    /// Optional conformer RBF bandwidth `sigma_g` (default `0.25`) for `phi_s(g) = exp(-0.5 ||g - g_s||^2 / sigma_g^2)`.
    #[serde(default)]
    pub universal_sigma_g: f64,
    /// Optional conformer-modulated operator weights `Alpha[s][b][c]` (`S x 358 x 19`: 8 `u`, 8 `v`, 1 `a`, 1 `gate_u`, 1 `gate_a`).
    #[serde(default)]
    pub universal_alpha: Vec<Vec<[f64; 19]>>,
    /// Optional 111-dim universal monomer environment standardization mean.
    #[serde(default)]
    pub universal_f_mean: Vec<f64>,
    /// Optional 111-dim universal monomer environment standardization std.
    #[serde(default)]
    pub universal_f_std: Vec<f64>,
    /// Optional 112-dim universal monomer environment linear projection weights.
    #[serde(default)]
    pub universal_w_a: Vec<f64>,
    /// Optional 4-component salt concentrations `[c_hal, c_chao, c_so4, c_na]` in mol/L
    /// for Hofmeister ion-bridge channels (default `[0.0; 4]`, backward-compatible).
    #[serde(default)]
    pub salt_concs: [f64; 4],
    /// Optional 5-component Hofmeister Langmuir dissociation constants `[Kd_hal, Kd_chao_cc, Kd_chao_cp, Kd_so4, Kd_na]`
    /// in mol/L (default `[0.25, 0.08, 0.15, 0.05, 0.40]`).
    #[serde(default = "default_hofmeister_kd")]
    pub hofmeister_kd: [f64; 5],
    /// Optional 5-component Hofmeister bridge coupling weights `[w_hal, w_chao_cc, w_chao_cp, w_so4, w_na]` in kT
    /// multiplying `ln(1 + c_I / Kd_I) * s_I` (default `[0.0; 5]`; set `[1.0; 5]` for zero-free-parameter Langmuir scaling).
    #[serde(default)]
    pub hofmeister_weights: [f64; 5],
    /// Optional 4-component bulk Hofmeister surface-tension slopes `[sigma_hal, sigma_chao, sigma_so4, sigma_na]`
    /// in L/mol scaling attractive hydration-shell burial (`e_solv < 0`) by `1 + sum_I sigma_I * c_I`.
    #[serde(default)]
    pub hofmeister_sigma: [f64; 4],
}

fn default_coop_s0() -> f64 {
    15.0
}

fn default_junc_w0() -> f64 {
    4.0
}

fn default_cl_env_weights() -> [f64; 4] {
    [0.04, 1.5, 2.0, 2.0]
}

fn default_hofmeister_kd() -> [f64; 5] {
    [0.25, 0.08, 0.15, 0.05, 0.40]
}

/// Precompute outward unit surface normals in the body frame for each template sphere `i`
/// from the negative gradient of the smooth molecular volume density field
/// `rho(x) = sum_j r_j^3 exp(-||x - x_j||^2 / sigma^2)` with `sigma = 3.5 A`.
pub fn compute_body_normals(centers: &[Vec3], vdw: &[f64]) -> Vec<Vec3> {
    let n = centers.len();
    let inv_sig2 = 1.0 / (3.5 * 3.5);
    let r3: Vec<f64> = vdw
        .iter()
        .map(|&r| {
            let r_pos = if r > 0.0 { r } else { 1.0 };
            r_pos * r_pos * r_pos
        })
        .collect();
    let mut normals = Vec::with_capacity(n);
    for i in 0..n {
        let xi = centers[i];
        let mut g = [0.0f64; 3];
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = sub(xi, centers[j]);
            let d2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
            if d2 > 1e-12 {
                let w = r3[j] * (-d2 * inv_sig2).exp();
                g[0] += w * dx[0];
                g[1] += w * dx[1];
                g[2] += w * dx[2];
            }
        }
        let gn = norm(g);
        if gn > 1e-12 {
            normals.push([g[0] / gn, g[1] / gn, g[2] / gn]);
        } else {
            let xn = norm(xi);
            if xn > 1e-12 {
                normals.push([xi[0] / xn, xi[1] / xn, xi[2] / xn]);
            } else {
                normals.push([1.0, 0.0, 0.0]);
            }
        }
    }
    normals
}

/// Directed interface patch summary on body `a` from its contact with body `b`.
#[derive(Clone, Debug, Default)]
pub struct PatchContact {
    pub interface: Option<Arc<EndpointPatch>>,
    /// Smooth 2.8 A surface burial sum `sum_{i in a} max_{j in b} max(0, 1 - g_{ij}/2.8)`.
    pub s: f64,
    /// Chemical complementarity gate `g_cos in [0, 1]` from contrastive cosine similarity `S_cos`.
    /// Equals `1.0` when `cos_u` is not configured, or `clamp(S_cos / 0.18, 0.0, 1.0)` when enabled.
    pub g_cos: f64,
    /// Unit vector from body `a`'s origin toward the burial-weighted interface centroid in `a`'s frame.
    pub u: Vec3,
    /// Per-atom 2.8 A burial weights `u_i^(a,b)` on body `a` (present when `s > 0.5` and `has_junction()`).
    pub u6: Option<Arc<[f64]>>,
}

/// Contact-pair averages, expressed in the frame of the central molecule.
#[derive(Clone, Copy, Debug, Default)]
pub struct EndpointPatch {
    center: Vec3,
    normal: Vec3,
    partner: Vec3,
    matching: f64,
}

impl EndpointPatch {
    pub fn features(&self, other: &Self) -> [f64; 8] {
        use crate::math::dot;
        let (a, b) = (self, other);
        let d = sub(b.center, a.center);
        let f = physics_core::junction(
            dot(a.normal, b.normal),
            dot(a.partner, b.partner),
            dot(a.normal, b.partner),
            dot(b.normal, a.partner),
            dot(a.normal, a.normal),
            dot(b.normal, b.normal),
            dot(d, d),
            dot(sub(a.normal, b.normal), d),
            dot(add(a.normal, a.partner), add(b.normal, b.partner)),
            a.matching,
            b.matching,
        );
        [f.nn, f.pp, f.cross, f.rough, f.near, f.facing, f.skew, f.matching]
    }
}

const CHEM_CAT: u8 = 0x01;
const CHEM_ANI: u8 = 0x02;
const CHEM_NDON: u8 = 0x04;
const CHEM_NACC: u8 = 0x08;
const CHEM_TYR_OH: u8 = 0x10;
const CHEM_AMIDE_ND: u8 = 0x20;
const CHEM_PURE_ACC: u8 = 0x40;
const CHEM_PURE_DON: u8 = 0x80;

impl ChemistryModel {
    pub fn has_solvation(&self) -> bool {
        self.solv_weights.iter().any(|&w| w != 0.)
    }

    fn eval_cl_score(
        &self,
        tn_pairs: &[(usize, usize, Vec3, f64)],
        centers: &[Vec3],
        map_a: impl Fn(Vec3) -> Vec3,
    ) -> f64 {
        if tn_pairs.is_empty() {
            return 0.0;
        }
        let ew = if self.cl_env_weights.iter().all(|&x| x == 0.0) {
            default_cl_env_weights()
        } else {
            self.cl_env_weights
        };
        let c_cat = ew[0].max(1e-4);
        let w_ani = ew[1];
        let w_acc = ew[2];
        let w_hb = ew[3];
        let cats_a: Vec<Vec3> = centers
            .iter()
            .enumerate()
            .filter(|&(i, _)| self.flags[i] & CHEM_CAT != 0)
            .map(|(_, &x)| map_a(x))
            .collect();
        let cats_b: Vec<Vec3> = centers
            .iter()
            .enumerate()
            .filter(|&(j, _)| self.flags[j] & CHEM_CAT != 0)
            .map(|(_, &x)| x)
            .collect();
        let anis_a: Vec<Vec3> = centers
            .iter()
            .enumerate()
            .filter(|&(i, _)| self.flags[i] & CHEM_ANI != 0)
            .map(|(_, &x)| map_a(x))
            .collect();
        let anis_b: Vec<Vec3> = centers
            .iter()
            .enumerate()
            .filter(|&(j, _)| self.flags[j] & CHEM_ANI != 0)
            .map(|(_, &x)| x)
            .collect();
        let accs_a: Vec<(usize, Vec3)> = centers
            .iter()
            .enumerate()
            .filter(|&(i, _)| self.flags[i] & (CHEM_ANI | CHEM_NACC | CHEM_PURE_ACC) != 0)
            .map(|(i, &x)| (i, map_a(x)))
            .collect();
        let accs_b: Vec<(usize, Vec3)> = centers
            .iter()
            .enumerate()
            .filter(|&(j, _)| self.flags[j] & (CHEM_ANI | CHEM_NACC | CHEM_PURE_ACC) != 0)
            .map(|(j, &x)| (j, x))
            .collect();
        let mut cl_cands: Vec<(usize, usize, f64)> = Vec::new();
        for &(i, j, mid, d) in tn_pairs {
            let act_i = self.atom_cl_activity.get(i).copied().unwrap_or(1.0);
            let act_j = self.atom_cl_activity.get(j).copied().unwrap_or(1.0);
            let act = act_i * act_j;
            if act <= 1e-6 {
                continue;
            }
            let u_d = (d - 4.05) / 0.50;
            let g_d = (-u_d * u_d).exp();
            let phi_cat_a: f64 = cats_a
                .iter()
                .map(|&c| {
                    let u = (norm(sub(c, mid)) - 6.5).max(0.0) / 2.0;
                    (-u * u).exp()
                })
                .sum();
            let phi_cat_b: f64 = cats_b
                .iter()
                .map(|&c| {
                    let u = (norm(sub(c, mid)) - 6.5).max(0.0) / 2.0;
                    (-u * u).exp()
                })
                .sum();
            let g_cat = (phi_cat_a / (phi_cat_a + c_cat)) * (phi_cat_b / (phi_cat_b + c_cat));
            let phi_ani: f64 = anis_a
                .iter()
                .chain(anis_b.iter())
                .map(|&c| {
                    let u = (norm(sub(c, mid)) - 3.0).max(0.0) / 1.8;
                    (-u * u).exp()
                })
                .sum();
            let phi_acc_a: f64 = accs_a
                .iter()
                .filter(|&&(idx, _)| idx != i)
                .map(|&(_, c)| {
                    let u = (norm(sub(c, mid)) - 2.80).max(0.0) / 0.28;
                    (-u * u).exp()
                })
                .sum();
            let phi_acc_b: f64 = accs_b
                .iter()
                .filter(|&&(idx, _)| idx != j)
                .map(|&(_, c)| {
                    let u = (norm(sub(c, mid)) - 2.80).max(0.0) / 0.28;
                    (-u * u).exp()
                })
                .sum();
            let phi_acc = phi_acc_a + phi_acc_b;
            let phi_hb = if self.flags[i] & CHEM_TYR_OH != 0 {
                let ya = map_a(centers[i]);
                accs_b
                    .iter()
                    .map(|&(_, c)| {
                        let u = (norm(sub(c, ya)) - 2.80).max(0.0) / 0.55;
                        (-u * u).exp()
                    })
                    .fold(0.0f64, f64::max)
            } else {
                let xb = centers[j];
                accs_a
                    .iter()
                    .map(|&(_, c)| {
                        let u = (norm(sub(c, xb)) - 2.80).max(0.0) / 0.55;
                        (-u * u).exp()
                    })
                    .fold(0.0f64, f64::max)
            };
            let val =
                act * g_d * g_cat * (-w_ani * phi_ani - w_acc * phi_acc - w_hb * phi_hb).exp();
            if val > 1e-6 {
                cl_cands.push((i, j, val));
            }
        }
        cl_cands.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| (a.0.min(a.1), a.0.max(a.1)).cmp(&(b.0.min(b.1), b.0.max(b.1))))
        });
        let mut used_a = Vec::new();
        let mut used_b = Vec::new();
        let mut s_cl = 0.0f64;
        for (i, j, val) in cl_cands {
            if !used_a.contains(&i) && !used_b.contains(&j) {
                used_a.push(i);
                used_b.push(j);
                s_cl += val;
            }
        }
        s_cl
    }

    pub fn has_junction(&self) -> bool {
        self.junc_weights.iter().any(|&w| w != 0.)
    }

    pub fn has_cooperativity(&self) -> bool {
        !self.endpoint_wedge.is_empty() || self.coop_weights.iter().any(|&w| w != 0.) || self.has_junction()
    }

    pub fn is_enabled(&self) -> bool {
        !self.endpoint_atoms.is_empty() || (!self.flags.is_empty() && self.legacy_enabled())
    }

    fn legacy_enabled(&self) -> bool {
        self.weights.iter().any(|&w| w != 0.)
            || self.has_solvation()
            || self.coop_weights.iter().any(|&w| w != 0.)
            || self.has_junction()
            || self.has_cosine()
            || self.has_hofmeister()
    }

    pub fn prepare_endpoints(&mut self, shape: &crate::geometry::Shape) -> Result<()> {
        ensure!(self.endpoint_repeat.is_finite() && (self.endpoint_repeat == 0. || self.endpoint_mayer_wedge));
        ensure!(
            !self.legacy_enabled()
                && self.universal_g_anchors.is_empty()
                && self.universal_f_mean.is_empty(),
            "endpoint weights require standalone chemistry"
        );
        ensure!(
            self.endpoint_offset.is_finite()
                && self.endpoint_cap.is_finite()
                && self.endpoint_cap >= 0.
                && self.endpoint_wedge.iter().all(|v| v.is_finite())
                && shape.atom_names.len() == shape.atoms.len()
                && self.endpoint_weights.values().flatten().all(|v| v.is_finite()),
            "endpoint chemistry requires atom names and finite weights"
        );
        ensure!(
            !self.endpoint_mayer || (self.endpoint_cap == 0. && self.endpoint_offset == 0.
                && self.endpoint_weights.values().flatten().all(|&v| v >= 0.)),
            "Mayer endpoints require nonnegative weights and no cap or offset"
        );
        if self.endpoint_mayer_wedge {
            let w = self.endpoint_orientation.unwrap_or_default();
            // The skew feature is a dot product of two sums of unit vectors.
            let bound = w.iter().map(|v| v.abs()).sum::<f64>() + 3. * w[6].abs();
            ensure!(
                self.endpoint_mayer && !self.endpoint_wedge.is_empty()
                    && self.endpoint_wedge.iter().all(|v| 1. + v > bound),
                "Mayer junctions require a strictly positive weight for every orientation"
            );
        }
        self.endpoint_atoms.clear();
        self.endpoint_roles.clear();
        self.interface_types.clear();
        ensure!(
            self.interface_offset.is_finite()
                && (self.interface_field.is_empty()
                    || (self.interface_field.len() == shape.atoms.len()
                        && self.interface_field.iter().all(|v| v.is_finite())))
                && (!self.interface_weights.is_empty()
                    || (self.interface_field.is_empty() && self.interface_offset == 0.)),
            "interface field requires one finite value per atom and an interface mixture"
        );
        ensure!(
            self.interface_residual.is_empty()
                || (self.interface_residual.len() == 6
                    && self.interface_weights.len() == 6
                    && self
                        .interface_residual
                        .iter()
                        .zip(&self.interface_weights)
                        .all(|(r, w)| r.len() == w.len() && r.iter().all(|v| v.is_finite()))),
            "interface residual requires six finite tables matching interface weights"
        );
        if !self.interface_weights.is_empty() {
            let n = self.endpoint_weights.len();
            ensure!(
                self.endpoint_mayer && self.interface_weights.len() == 6
                    && self.endpoint_weights.values().flatten().all(|&v| v == 0.)
                    && self.interface_weights.iter().all(|row| row.len() == 2 * n * (n + 1)
                        && row.iter().all(|v| v.is_finite() && *v > 0.)),
                "interface mixtures require six positive joint tables and zero endpoint weights"
            );
        }
        if let Some(w) = self.endpoint_orientation {
            ensure!(
                !self.endpoint_wedge.is_empty() && w.iter().all(|x| x.is_finite()),
                "orientation residual requires a wedge and finite coefficients"
            );
        }
        for (res, _, atom) in &shape.atom_names {
            let kind = match (res.as_str(), atom.as_str()) {
                ("LYS", "NZ") | ("ARG", "NE" | "NH1" | "NH2") => "+",
                ("ASP", "OD1" | "OD2") | ("GLU", "OE1" | "OE2") => "-",
                (_, "SE") => "Se",
                (_, a) if a.starts_with(['C', 'S']) => "C",
                (_, a) => a.get(..1).unwrap_or(""),
            };
            let w = self.endpoint_weights.get(kind).ok_or_else(|| {
                anyhow::anyhow!("missing endpoint type for {res}:{atom}")
            })?;
            self.endpoint_atoms.push(*w);
            if !self.interface_weights.is_empty() {
                self.interface_types.push(self.endpoint_weights.keys().position(|k| k == kind).unwrap());
            }
            self.endpoint_roles.push(match kind {
                "+" => 1,
                "-" => -1,
                "C" => 2,
                _ => 0,
            });
        }
        Ok(())
    }

    pub fn endpoint_energy(
        &self,
        centers: &[Vec3],
        grid: &BallGrid,
        active: &[(usize, Vec3)],
    ) -> Option<f64> {
        self.endpoint_contact(centers, grid, active, None).map(|v| v.0)
    }

    /// Active atoms of A are in B's frame; the rotation maps A vectors to B.
    pub fn endpoint_contact(
        &self,
        centers: &[Vec3],
        grid: &BallGrid,
        active: &[(usize, Vec3)],
        geometry: Option<(&[Vec3], crate::math::Mat3)>,
    ) -> Option<(f64, [EndpointPatch; 2])> {
        self.endpoint_contact_features(centers, grid, active, geometry, None)
    }

    pub fn endpoint_contact_features(
        &self,
        centers: &[Vec3],
        grid: &BallGrid,
        active: &[(usize, Vec3)],
        geometry: Option<(&[Vec3], crate::math::Mat3)>,
        histogram: Option<&mut [usize]>,
    ) -> Option<(f64, [EndpointPatch; 2])> {
        self.endpoint_with_incidence(centers, grid, active, geometry, histogram, None)
    }

    pub fn endpoint_with_incidence(
        &self,
        centers: &[Vec3],
        grid: &BallGrid,
        active: &[(usize, Vec3)],
        geometry: Option<(&[Vec3], crate::math::Mat3)>,
        mut histogram: Option<&mut [usize]>,
        mut incidence: Option<&mut Vec<usize>>,
    ) -> Option<(f64, [EndpointPatch; 2])> {
        let mut energy = 0.;
        let mut count = 0usize;
        let mut contacts = Vec::new();
        let mut patches = [EndpointPatch::default(); 2];
        for &(i, y) in active {
            for j in grid.near(&y) {
                let [x, y, z] = sub(y, centers[j]);
                let d2 = x * x + y * y + z * z;
                if d2 <= 16. {
                    count += 1;
                    if let Some(atoms) = incidence.as_deref_mut() {
                        atoms.extend([i, j]);
                    }
                    if self.interface_weights.is_empty() {
                        let [a0, a1] = self.endpoint_atoms[i];
                        let [b0, b1] = self.endpoint_atoms[j];
                        energy += physics_core::atom_energy(d2, a0, a1, b0, b1);
                    } else {
                        contacts.push((i, j, usize::from(d2 > 12.25)));
                    }
                    if let Some((normals, _)) = geometry {
                        for (patch, k) in patches.iter_mut().zip([i, j]) {
                            patch.center = add(patch.center, centers[k]);
                            patch.normal = add(patch.normal, normals[k]);
                        }
                        patches[0].matching += match self.endpoint_roles[i] * self.endpoint_roles[j] {
                            -1 | 4 => 1.,
                            1 => -1.,
                            _ => 0.,
                        };
                    }
                }
            }
        }
        if count == 0 {
            return None;
        }
        if let Some((_, r)) = geometry {
            let inv = 1. / count as f64;
            let matching = patches[0].matching * inv;
            for patch in &mut patches {
                patch.normal = scale(patch.normal, inv);
                patch.center = scale(patch.center, inv);
                patch.matching = matching;
            }
            patches[0].partner = matvec(transpose(r), patches[1].normal);
            patches[1].partner = matvec(r, patches[0].normal);
        }
        energy = if !contacts.is_empty() {
            let bin = count.ilog2().min(5) as usize;
            let weights = &self.interface_weights[bin];
            let residual = self.interface_residual.get(bin);
            let mut shift = 0.;
            let mut field = 0.;
            let mut norm_sq = 0usize;
            let mut total = 0.;
            for &(i, j, shell) in &contacts {
                let a = self.interface_types[i];
                let b = self.interface_types[j];
                let pair = a.max(b) * (a.max(b) + 1) / 2 + a.min(b);
                let shared = contacts.iter().any(|&(k, l, _)| (i == k) != (j == l));
                let index = 4 * pair + 2 * shell + usize::from(shared);
                total += weights[index];
                if let Some(w) = residual {
                    shift += w[index];
                }
                if !self.interface_field.is_empty() {
                    field += self.interface_field[i] + self.interface_field[j];
                    // Both copies use the same atom labels. Sum squared incidences.
                    for &(k, l, _) in &contacts {
                        norm_sq += usize::from(i == k)
                            + usize::from(i == l)
                            + usize::from(j == k)
                            + usize::from(j == l);
                    }
                }
                if let Some(row) = histogram.as_deref_mut() {
                    row[index] += 1;
                }
            }
            -physics_core::interface_weight(total, count as f64).ln() - shift / (1. + count as f64)
                + self.interface_offset
                - field / (norm_sq.max(1) as f64).sqrt()
        } else if self.endpoint_mayer {
            physics_core::mayer_energy(energy)
        } else {
            physics_core::capped(energy, self.endpoint_offset, self.endpoint_cap)
        };
        Some((energy, patches))
    }

    fn endpoint_angle(&self, a: &PatchContact, b: &PatchContact) -> f64 {
        let n = self.endpoint_wedge.len();
        let cos = crate::math::dot(a.u, b.u) / (norm(a.u) * norm(b.u));
        let bin = physics_core::bin_position(cos, n as f64) as usize;
        let base = self.endpoint_wedge[bin.min(n - 1)];
        let value = if let Some([w0, w1, w2, w3, w4, w5, w6, w7]) = self.endpoint_orientation {
            let [f0, f1, f2, f3, f4, f5, f6, f7] =
                a.interface.as_ref().unwrap().features(b.interface.as_ref().unwrap());
            physics_core::wedge(base, w0, w1, w2, w3, w4, w5, w6, w7, f0, f1, f2, f3, f4, f5, f6, f7)
        } else {
            base
        };
        if self.endpoint_mayer_wedge { physics_core::mayer_energy(value) } else { value }
    }

    pub fn has_hofmeister(&self) -> bool {
        self.salt_concs.iter().any(|&c| c > 0.0)
            && (self.hofmeister_weights.iter().any(|&w| w != 0.0)
                || self.hofmeister_sigma.iter().any(|&s| s != 0.0))
    }

    /// Evaluate the 5 Hofmeister ion-bridge scores `[s_hal, s_chao_cc, s_chao_cp, s_so4, s_na]`
    /// via deterministic 1-to-1 greedy matching per channel.
    pub fn eval_hofmeister_scores(
        cands: &[Vec<(usize, usize, f64)>; 5],
    ) -> [f64; 5] {
        let mut out = [0.0f64; 5];
        for (ch, list) in cands.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let mut sorted = list.clone();
            sorted.sort_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then_with(|| (a.0.min(a.1), a.0.max(a.1)).cmp(&(b.0.min(b.1), b.0.max(b.1))))
            });
            let mut used_a = Vec::new();
            let mut used_b = Vec::new();
            let mut s = 0.0f64;
            for (i, j, val) in sorted {
                if !used_a.contains(&i) && !used_b.contains(&j) {
                    used_a.push(i);
                    used_b.push(j);
                    s += val;
                }
            }
            out[ch] = s;
        }
        out
    }

    /// Evaluate the grand-canonical Langmuir ion-bridge free energy `E_hof` (in kT)
    /// from the 5 Hofmeister bridge channel scores `s_hof = [s_hal, s_chao_cc, s_chao_cp, s_so4, s_na]`.
    #[inline]
    pub fn eval_hofmeister_bridge_energy(&self, s_hof: &[f64; 5]) -> f64 {
        if !self.has_hofmeister() {
            return 0.0;
        }
        let kd = if self.hofmeister_kd.iter().all(|&k| k == 0.0) {
            default_hofmeister_kd()
        } else {
            self.hofmeister_kd
        };
        let c_hal = self.salt_concs[0].max(0.0);
        let c_chao = self.salt_concs[1].max(0.0);
        let c_so4 = self.salt_concs[2].max(0.0);
        let c_na = self.salt_concs[3].max(0.0);
        let has_polar_base = self.weights[0] > 0.5;
        let mu_hal_ref = if has_polar_base {
            (1.0 + 0.85 / kd[0].max(1e-4)).ln()
        } else {
            0.0
        };
        let mu_na_ref = if has_polar_base {
            (1.0 + 0.85 / kd[4].max(1e-4)).ln()
        } else {
            0.0
        };
        let mu = [
            (1.0 + c_hal / kd[0].max(1e-4)).ln() - mu_hal_ref,
            (1.0 + c_chao / kd[1].max(1e-4)).ln(),
            (1.0 + c_chao / kd[2].max(1e-4)).ln(),
            (1.0 + c_so4 / kd[3].max(1e-4)).ln(),
            (1.0 + c_na / kd[4].max(1e-4)).ln() - mu_na_ref,
        ];
        let mut e = 0.0f64;
        for m in 0..5 {
            e -= self.hofmeister_weights[m] * mu[m] * s_hof[m];
        }
        e
    }

    pub fn has_cosine(&self) -> bool {
        !self.cos_u.is_empty()
            && self.cos_u.len() == self.flags.len()
            && self.cos_v.len() == self.flags.len()
            && self.cos_activity.len() == self.flags.len()
            && self.cos_weights.iter().any(|&w| w != 0.0)
    }

    /// Inner contact-core hat basis `B_1(u) = max(0, 4u - 3)` on normalized proximity `u in [0, 1]`.
    #[inline]
    pub fn hat_b1(u: f64) -> f64 {
        (4.0 * u - 3.0).max(0.0)
    }

    /// Outer hydration-collar hat basis `B_2(u) = min(4/3 u, 4(1 - u))` on `u in [0, 1]`.
    #[inline]
    pub fn hat_b2(u: f64) -> f64 {
        ((4.0 / 3.0) * u).min(4.0 * (1.0 - u)).max(0.0)
    }

    /// Combined contact+collar support `B_12(u) = B_1(u) + B_2(u) = min(4/3 u, 1)` on `u in [0, 1]`.
    #[inline]
    pub fn hat_b12(u: f64) -> f64 {
        ((4.0 / 3.0) * u).clamp(0.0, 1.0)
    }

    /// Monotonically increasing direct H-bond / salt-bridge / burial radial weight `B_1(u) + 0.25 B_2(u)`.
    #[inline]
    pub fn hat_hb(u: f64) -> f64 {
        Self::hat_b1(u) + 0.25 * Self::hat_b2(u)
    }

    /// Hydration-collar water-bridge radial weight `B_2(u) (1 - B_1(u))`.
    #[inline]
    pub fn hat_wb(u: f64) -> f64 {
        let b1 = Self::hat_b1(u);
        let b2 = Self::hat_b2(u);
        b2 * (1.0 - b1)
    }

    /// Deviation of a relative rotation `r` from crystallographic point-group orders `{1, 2, 3, 4, 6}`.
    #[inline]
    pub fn cryst_rot_dev(r: [[f64; 3]; 3]) -> f64 {
        let tr = r[0][0] + r[1][1] + r[2][2];
        let r2 = matmul(r, r);
        let r3 = matmul(r2, r);
        let r4 = matmul(r2, r2);
        let r6 = matmul(r3, r3);
        let frob_id = |m: [[f64; 3]; 3]| -> f64 {
            let mut s = 0.0f64;
            for a in 0..3 {
                for b in 0..3 {
                    let d = m[a][b] - if a == b { 1.0 } else { 0.0 };
                    s += d * d;
                }
            }
            s.sqrt()
        };
        let cands = [
            (r, 3.0f64, 1.0f64),
            (r2, -1.0f64, std::f64::consts::FRAC_1_SQRT_2),
            (r3, 0.0f64, 1.0f64 / 3.0f64.sqrt()),
            (r4, 1.0f64, 0.5f64),
            (r6, 2.0f64, 1.0f64 / 6.0f64.sqrt()),
        ];
        let mut best = 99.0f64;
        for (rn, tr_n, scale_n) in cands {
            let d = (scale_n * frob_id(rn)).max((tr - tr_n).abs());
            if d < best {
                best = d;
            }
        }
        best
    }

    #[inline]
    pub fn cryst_rot_dev_norm(r: [[f64; 3]; 3]) -> f64 {
        let tr = r[0][0] + r[1][1] + r[2][2];
        let r2 = matmul(r, r);
        let r3 = matmul(r2, r);
        let r4 = matmul(r2, r2);
        let r6 = matmul(r3, r3);
        let frob_id = |m: [[f64; 3]; 3]| -> f64 {
            let mut s = 0.0f64;
            for a in 0..3 {
                for b in 0..3 {
                    let d = m[a][b] - if a == b { 1.0 } else { 0.0 };
                    s += d * d;
                }
            }
            s.sqrt()
        };
        let cands = [
            (r, 3.0f64, 0.50f64),
            (r2, -1.0f64, 0.50f64),
            (r3, 0.0f64, 0.40f64),
            (r4, 1.0f64, 0.35f64),
            (r6, 2.0f64, 0.25f64),
        ];
        let mut best = 99.0f64;
        for (rn, tr_n, scale_n) in cands {
            let d = (scale_n * frob_id(rn)).max((tr - tr_n).abs());
            if d < best {
                best = d;
            }
        }
        best
    }

    /// Length `||t_pitch||` of the cyclic screw translation vector `t_pitch = (I + R + ... + R^{n-1}) t`
    /// along the rotation axis of `r` for crystallographic rotation orders `n in {1, 2, 3, 4, 6}`.
    /// Returns `999.0` if `r` is not near a crystallographic rotation order.
    #[inline]
    pub fn screw_pitch_len(r: [[f64; 3]; 3], t: Vec3) -> f64 {
        let tr = r[0][0] + r[1][1] + r[2][2];
        if (tr - 3.0).abs() < 0.35 {
            return norm(t);
        }
        if (tr + 1.0).abs() < 0.35 {
            return norm(add(matvec(r, t), t));
        }
        if tr.abs() < 0.35 {
            let r2 = matmul(r, r);
            let t1 = add(matvec(r, t), t);
            return norm(add(matvec(r2, t), t1));
        }
        if (tr - 1.0).abs() < 0.35 {
            let r2 = matmul(r, r);
            let r3 = matmul(r2, r);
            let t2 = add(matvec(r2, t), add(matvec(r, t), t));
            return norm(add(matvec(r3, t), t2));
        }
        if (tr - 2.0).abs() < 0.35 {
            let r2 = matmul(r, r);
            let r3 = matmul(r2, r);
            let r4 = matmul(r2, r2);
            let r5 = matmul(r3, r2);
            let t3 = add(matvec(r3, t), add(matvec(r2, t), add(matvec(r, t), t)));
            return norm(add(matvec(r5, t), add(matvec(r4, t), t3)));
        }
        999.0
    }

    /// Check whether a single relative pose `(r, t)` has a self-overlapping cyclic screw translation
    /// in the steric dead zone `min_tol < ||t_pitch|| < 0.96 * d_min` or an axial C2 twist decoy.
    #[inline]
    pub fn is_valid_screw_pitch(r: [[f64; 3]; 3], t: Vec3, min_tol: f64, d_min: f64) -> bool {
        if d_min <= 0.0 {
            return true;
        }
        let tr = r[0][0] + r[1][1] + r[2][2];
        if (tr + 1.0).abs() < 0.35 && Self::cryst_rot_dev(r) > 0.22 {
            if norm(sub(t, matvec(r, t))) < 0.72 * d_min {
                return false;
            }
        }
        let sp = Self::screw_pitch_len(r, t);
        !(sp > min_tol && sp < 0.96 * d_min)
    }

    /// Check whether an open wedge `(p_b -> p_c1, p_b -> p_c2)` with vertex on `p_b` is compatible
    /// with crystallographic space-group generation: both edges `(r1, t1), (r2, t2)`, their relative
    /// pose `g_1^-1 g_2`, and their compositions `g_1 g_2, g_2 g_1` must have crystallographic
    /// rotation orders and non-overlapping cyclic screw pitches outside the dead zone `(min_tol, 0.80 * d_min)`.
    #[inline]
    pub fn is_crystal_wedge_poses(p_b: Pose, p_c1: Pose, p_c2: Pose, d_min: f64) -> bool {
        let rb_t = transpose(rotation(p_b.orientation));
        let r1 = matmul(rb_t, rotation(p_c1.orientation));
        let t1 = matvec(rb_t, sub(p_c1.position, p_b.position));
        let r2 = matmul(rb_t, rotation(p_c2.orientation));
        let t2 = matvec(rb_t, sub(p_c2.position, p_b.position));
        if Self::cryst_rot_dev_norm(r1) > 0.25
            || Self::cryst_rot_dev_norm(r2) > 0.25
            || !Self::is_valid_screw_pitch(r1, t1, 2.4, d_min)
            || !Self::is_valid_screw_pitch(r2, t2, 2.4, d_min)
        {
            return false;
        }
        let r1_t = transpose(r1);
        let r_rel = matmul(r1_t, r2);
        let t_rel = matvec(r1_t, sub(t2, t1));
        let r_p12 = matmul(r1, r2);
        let t_p12 = add(matvec(r1, t2), t1);
        let r_p21 = matmul(r2, r1);
        let t_p21 = add(matvec(r2, t1), t2);
        if Self::cryst_rot_dev_norm(r_rel) > 0.28
            || Self::cryst_rot_dev_norm(r_p12) > 0.28
            || Self::cryst_rot_dev_norm(r_p21) > 0.28
            || !Self::is_valid_screw_pitch(r_rel, t_rel, 2.6, d_min)
            || !Self::is_valid_screw_pitch(r_p12, t_p12, 2.6, d_min)
            || !Self::is_valid_screw_pitch(r_p21, t_p21, 2.6, d_min)
        {
            return false;
        }
        if d_min > 0.0 {
            let mut s = 0.0f64;
            for u in 0..3 {
                for v in 0..3 {
                    let d = r_p12[u][v] - r_p21[u][v];
                    s += d * d;
                }
            }
            if s.sqrt() < 0.25 {
                let comm = norm(sub(t_p12, t_p21));
                if comm > 2.6 && comm < 0.80 * d_min {
                    return false;
                }
            }
        }
        true
    }

    /// Evaluate the symmetric contrastive cosine-similarity score `S_cos(A, B)` across
    /// active inter-monomer atom pairs `(i, j, psi)` in the 2.8 A hydration shell, where
    /// `psi = B_12(u_ij)` is the piecewise-linear radial weight.
    pub fn eval_cos_score(&self, cos_pairs: &[(usize, usize, f64)], n: usize) -> f64 {
        self.eval_cos_score_with_sym(cos_pairs, n, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 99)
    }

    /// Check whether a 3-cycle `(p_i, p_j, p_k)` satisfies crystallographic space-group closure:
    /// either two edges share the same `SE(3)` contact mode, or one edge is a pure lattice
    /// translation, or all 3 edges have crystallographic rotation order `{1,2,3,4,6}` with at least
    /// two 2-fold axes (`D_2` screw triangle).
    #[inline]
    pub fn is_crystal_tri_poses(p_i: Pose, p_j: Pose, p_k: Pose) -> bool {
        let ri_t = transpose(rotation(p_i.orientation));
        let rj = rotation(p_j.orientation);
        let rk = rotation(p_k.orientation);
        let rj_t = transpose(rj);
        let rk_t = transpose(rk);

        let r_ij = matmul(ri_t, rj);
        let t_ij = matvec(ri_t, sub(p_j.position, p_i.position));
        let _r_ji = transpose(r_ij);
        let _t_ji = matvec(rj_t, sub(p_i.position, p_j.position));

        let r_ik = matmul(ri_t, rk);
        let t_ik = matvec(ri_t, sub(p_k.position, p_i.position));
        let r_ki = transpose(r_ik);
        let t_ki = matvec(rk_t, sub(p_i.position, p_k.position));

        let r_jk = matmul(rj_t, rk);
        let t_jk = matvec(rj_t, sub(p_k.position, p_j.position));
        let r_kj = transpose(r_jk);
        let t_kj = matvec(rk_t, sub(p_j.position, p_k.position));

        let frob = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| -> f64 {
            let mut s = 0.0f64;
            for u in 0..3 {
                for v in 0..3 {
                    let d = a[u][v] - b[u][v];
                    s += d * d;
                }
            }
            s.sqrt()
        };
        let same_mode =
            |ta: Vec3, ra: [[f64; 3]; 3], tb: Vec3, rb: [[f64; 3]; 3], tinv: Vec3, rinv: [[f64; 3]; 3]| -> bool {
                (norm(sub(ta, tb)) < 3.0 && frob(ra, rb) < 0.30)
                    || (norm(sub(ta, tinv)) < 3.0 && frob(ra, rinv) < 0.30)
            };
        if same_mode(t_ij, r_ij, t_ik, r_ik, t_ki, r_ki)
            || same_mode(t_ij, r_ij, t_jk, r_jk, t_kj, r_kj)
            || same_mode(t_ik, r_ik, t_jk, r_jk, t_kj, r_kj)
        {
            return true;
        }
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        if frob(r_ij, id) < 0.25 || frob(r_ik, id) < 0.25 || frob(r_jk, id) < 0.25 {
            return true;
        }
        if Self::cryst_rot_dev(r_ij) < 0.25
            && Self::cryst_rot_dev(r_ik) < 0.25
            && Self::cryst_rot_dev(r_jk) < 0.25
        {
            let tr_ij = r_ij[0][0] + r_ij[1][1] + r_ij[2][2];
            let tr_ik = r_ik[0][0] + r_ik[1][1] + r_ik[2][2];
            let tr_jk = r_jk[0][0] + r_jk[1][1] + r_jk[2][2];
            let n_c2 = usize::from((tr_ij + 1.0).abs() < 0.25)
                + usize::from((tr_ik + 1.0).abs() < 0.25)
                + usize::from((tr_jk + 1.0).abs() < 0.25);
            if n_c2 >= 2 {
                return true;
            }
        }
        false
    }

    /// Check whether a 4-cycle `(p_i, p_j, p_l, p_k)` with edges `(i,j), (i,k), (j,l), (k,l)`
    /// satisfies crystallographic parallelogram / space-group commutation closure.
    #[inline]
    pub fn is_crystal_quad_poses(p_i: Pose, p_j: Pose, p_k: Pose, p_l: Pose) -> bool {
        let ri_t = transpose(rotation(p_i.orientation));
        let rj = rotation(p_j.orientation);
        let rk = rotation(p_k.orientation);
        let rl = rotation(p_l.orientation);
        let rj_t = transpose(rj);
        let rk_t = transpose(rk);
        let rl_t = transpose(rl);

        let r_ij = matmul(ri_t, rj);
        let t_ij = matvec(ri_t, sub(p_j.position, p_i.position));
        let r_ik = matmul(ri_t, rk);
        let t_ik = matvec(ri_t, sub(p_k.position, p_i.position));

        let r_jl = matmul(rj_t, rl);
        let t_jl = matvec(rj_t, sub(p_l.position, p_j.position));
        let r_lj = transpose(r_jl);
        let t_lj = matvec(rl_t, sub(p_j.position, p_l.position));

        let r_kl = matmul(rk_t, rl);
        let t_kl = matvec(rk_t, sub(p_l.position, p_k.position));
        let r_lk = transpose(r_kl);
        let t_lk = matvec(rl_t, sub(p_k.position, p_l.position));

        let frob = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| -> f64 {
            let mut s = 0.0f64;
            for u in 0..3 {
                for v in 0..3 {
                    let d = a[u][v] - b[u][v];
                    s += d * d;
                }
            }
            s.sqrt()
        };
        let same_mode =
            |ta: Vec3, ra: [[f64; 3]; 3], tb: Vec3, rb: [[f64; 3]; 3], tinv: Vec3, rinv: [[f64; 3]; 3]| -> bool {
                (norm(sub(ta, tb)) < 3.0 && frob(ra, rb) < 0.30)
                    || (norm(sub(ta, tinv)) < 3.0 && frob(ra, rinv) < 0.30)
            };
        if same_mode(t_ij, r_ij, t_kl, r_kl, t_lk, r_lk)
            || same_mode(t_ik, r_ik, t_jl, r_jl, t_lj, r_lj)
        {
            return true;
        }
        if Self::cryst_rot_dev(r_ij) < 0.25
            && Self::cryst_rot_dev(r_ik) < 0.25
            && Self::cryst_rot_dev(r_jl) < 0.25
            && Self::cryst_rot_dev(r_kl) < 0.25
        {
            let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let r_il = matmul(ri_t, rl);
            let r_jk = matmul(rj_t, rk);
            if frob(r_il, id) < 0.25
                || frob(r_jk, id) < 0.25
                || frob(r_ij, r_kl) < 0.30
                || frob(r_ik, r_jl) < 0.30
            {
                return true;
            }
        }
        false
    }
    /// Evaluate `S_cos(A, B)` gated by crystallographic rotation order (`r_rel`), non-overlapping
    /// screw pitch (`t_rel`), and sub-angstrom lock-and-key steric packing (`n_tight` pairs with `g < 0.7 A`)
    /// when universal Hill saturation (`cos_sat[0] > 0`) is enabled.
    pub fn eval_cos_score_with_sym(
        &self,
        cos_pairs: &[(usize, usize, f64)],
        n: usize,
        r_rel: [[f64; 3]; 3],
        n_tight: usize,
    ) -> f64 {
        self.eval_cos_score_with_pose(cos_pairs, n, r_rel, [0.0; 3], n_tight, n_tight)
    }

    /// Evaluate `S_cos(A, B)` gated by full `SE(3)` crystallographic pose validity `(r_rel, t_rel)`.
    pub fn eval_cos_score_with_pose(
        &self,
        cos_pairs: &[(usize, usize, f64)],
        n: usize,
        r_rel: [[f64; 3]; 3],
        t_rel: Vec3,
        n_tight: usize,
        n_core: usize,
    ) -> f64 {
        if !self.has_cosine() || cos_pairs.is_empty() {
            return 0.0;
        }
        const C0: f64 = 0.25;
        let mut num_a = vec![0.0f64; n];
        let mut den_a = vec![0.0f64; n];
        let mut num_b = vec![0.0f64; n];
        let mut den_b = vec![0.0f64; n];
        for &(i, j, psi) in cos_pairs {
            if psi <= 0.0 {
                continue;
            }
            let ai = self.cos_activity[i];
            let aj = self.cos_activity[j];
            if ai <= 1e-8 || aj <= 1e-8 {
                continue;
            }
            let ui = &self.cos_u[i];
            let vi = &self.cos_v[i];
            let uj = &self.cos_u[j];
            let vj = &self.cos_v[j];
            let mut dot_uv = 0.0f64;
            let mut dot_vu = 0.0f64;
            for k in 0..8 {
                dot_uv += ui[k] * vj[k];
                dot_vu += uj[k] * vi[k];
            }
            let s_cos = 0.5 * (dot_uv + dot_vu);
            let wj = psi * aj;
            let wi = psi * ai;
            num_a[i] += wj * s_cos;
            den_a[i] += wj;
            num_b[j] += wi * s_cos;
            den_b[j] += wi;
        }
        let mut sum_a = 0.0f64;
        let mut sum_b = 0.0f64;
        for i in 0..n {
            if den_a[i] > 0.0 {
                sum_a += self.cos_activity[i] * (num_a[i] / (den_a[i] + C0));
            }
            if den_b[i] > 0.0 {
                sum_b += self.cos_activity[i] * (num_b[i] / (den_b[i] + C0));
            }
        }
        let s_raw = 0.5 * (sum_a + sum_b);
        if self.cos_sat[0] > 0.0 && self.cos_sat[1] > 0.0 {
            let mut d_rot = Self::cryst_rot_dev(r_rel);
            if norm(t_rel) > 1e-6 && !Self::is_valid_screw_pitch(r_rel, t_rel, 6.4, self.d_min_monomer) {
                d_rot = d_rot.max(0.85);
            }
            let g_rot = ((0.40 - d_rot) / 0.18).clamp(0.15, 1.0);
            let mut g_tight = (((n_tight as f64) - 6.0) / 8.0).clamp(0.25, 1.0)
                * (((n_core as f64) - 9.0) / 4.0).clamp(0.20, 1.0);
            let tr = r_rel[0][0] + r_rel[1][1] + r_rel[2][2];
            if (tr + 1.0).abs() < 0.35 && n_core < 15 && n_tight < 43 {
                g_tight *= 0.20;
            }
            let s_eff = s_raw * g_rot * g_tight;
            let h = (s_eff.max(0.0) / self.cos_sat[1]).powi(4);
            self.cos_sat[0] * (h - self.cos_sat[2]) / (h + 1.0)
        } else {
            s_raw
        }
    }

    /// Hydrate a universal (structure-independent) `ChemistryModel` directly from a monomer's
    /// `Shape` (`atoms` and `atom_names`) when `flags` or `cos_activity` do not yet match `shape.atoms`.
    pub fn hydrate_from_monomer(&mut self, shape: &crate::geometry::Shape) {
        let n = shape.atoms.len();
        if n == 0 || shape.atom_names.len() != n {
            return;
        }
        if self.flags.len() == n
            && self.cos_activity.len() == n
            && self.cos_u.len() == n
            && self.cos_v.len() == n
        {
            return;
        }
        let first_res = shape.atom_names.iter().map(|x| x.1).min().unwrap_or(0);
        let last_res = shape.atom_names.iter().map(|x| x.1).max().unwrap_or(0);
        let mut flags = vec![0u8; n];
        for (i, (r, resn, a)) in shape.atom_names.iter().enumerate() {
            let r_s = r.as_str();
            let a_s = a.as_str();
            let mut f = 0u8;
            if (r_s == "LYS" && a_s == "NZ")
                || (r_s == "ARG" && matches!(a_s, "NE" | "NH1" | "NH2"))
                || (r_s == "HIS" && matches!(a_s, "ND1" | "NE2"))
                || (*resn == first_res && a_s == "N")
            {
                f |= CHEM_CAT;
            }
            if (r_s == "ASP" && matches!(a_s, "OD1" | "OD2"))
                || (r_s == "GLU" && matches!(a_s, "OE1" | "OE2"))
                || (*resn == last_res && matches!(a_s, "O" | "OXT"))
            {
                f |= CHEM_ANI;
            }
            if (a_s == "N" && r_s != "PRO" && *resn > first_res)
                || matches!(
                    (r_s, a_s),
                    ("ASN", "ND2")
                        | ("GLN", "NE2")
                        | ("TRP", "NE1")
                        | ("SER", "OG")
                        | ("THR", "OG1")
                        | ("TYR", "OH")
                )
            {
                f |= CHEM_NDON;
            }
            if (a_s == "O" && *resn < last_res)
                || matches!(
                    (r_s, a_s),
                    ("ASN", "OD1")
                        | ("GLN", "OE1")
                        | ("SER", "OG")
                        | ("THR", "OG1")
                        | ("TYR", "OH")
                )
            {
                f |= CHEM_NACC;
            }
            if r_s == "TYR" && a_s == "OH" {
                f |= CHEM_TYR_OH;
            }
            if matches!(r_s, "ASN" | "GLN") && matches!(a_s, "ND2" | "NE2") {
                f |= CHEM_AMIDE_ND;
            }
            if a_s == "O"
                || matches!(
                    (r_s, a_s),
                    ("ASN", "OD1")
                        | ("GLN", "OE1")
                        | ("ASP", "OD1")
                        | ("ASP", "OD2")
                        | ("GLU", "OE1")
                        | ("GLU", "OE2")
                        | ("LEU", "OXT")
                )
            {
                f |= CHEM_PURE_ACC;
            }
            if (a_s == "N" && r_s != "PRO")
                || matches!(
                    (r_s, a_s),
                    ("ASN", "ND2")
                        | ("GLN", "NE2")
                        | ("TRP", "NE1")
                        | ("LYS", "NZ")
                        | ("ARG", "NE")
                        | ("ARG", "NH1")
                        | ("ARG", "NH2")
                )
            {
                f |= CHEM_PURE_DON;
            }
            flags[i] = f;
        }
        self.flags = flags.clone();

        let centers: Vec<Vec3> = shape.atoms.iter().map(|a| a.center).collect();
        let radii: Vec<f64> = shape.atoms.iter().map(|a| a.radius).collect();

        // Hydrate monomer Cl-bridge pre-organization activity:
        let w_intra_acc = if self.universal_cl_intra[0] > 0.0 {
            self.universal_cl_intra[0]
        } else {
            5.0
        };
        let w_intra_ani = if self.universal_cl_intra[1] > 0.0 {
            self.universal_cl_intra[1]
        } else {
            2.5
        };
        let mut cl_act = vec![0.0f64; n];
        for i in 0..n {
            if (flags[i] & (CHEM_TYR_OH | CHEM_AMIDE_ND)) == 0 {
                continue;
            }
            let k_prot = if (flags[i] & CHEM_TYR_OH) != 0 {
                1.0
            } else {
                2.0
            };
            let res_i = shape.atom_names[i].1;
            let xi = centers[i];
            let mut xi_cat = 0.0f64;
            let mut xi_ani = 0.0f64;
            let mut xi_acc = 0.0f64;
            for j in 0..n {
                let res_j = shape.atom_names[j].1;
                let d = norm(sub(centers[j], xi));
                if (flags[j] & CHEM_CAT) != 0 && res_j != res_i {
                    let u = ((d - 5.5).max(0.0)) / 2.2;
                    xi_cat += (-u * u).exp();
                }
                if (flags[j] & CHEM_ANI) != 0 && res_j != res_i {
                    let u = ((d - 4.0).max(0.0)) / 1.5;
                    xi_ani += (-u * u).exp();
                }
                if (flags[j] & (CHEM_ANI | CHEM_NACC | CHEM_PURE_ACC)) != 0
                    && (res_j - res_i).abs() >= 2
                {
                    let u = ((d - 3.0).max(0.0)) / 0.6;
                    xi_acc += (-u * u).exp();
                }
            }
            let defect = (xi_acc - 0.80 * (k_prot - 1.0)).powi(2);
            let ai = (xi_cat / (xi_cat + 0.04)) * (-w_intra_acc * defect - w_intra_ani * xi_ani).exp();
            cl_act[i] = (ai * 1e6).round() / 1e6;
        }
        self.atom_cl_activity = cl_act;

        let has_g_op = !self.universal_g_anchors.is_empty()
            && self.universal_alpha.len() == self.universal_g_anchors.len();
        let has_legacy_env = self.universal_f_mean.len() == 111
            && self.universal_f_std.len() == 111
            && self.universal_w_a.len() == 112;
        if !has_g_op && !has_legacy_env {
            return;
        }

        // Pairwise distance matrix and local coordination counts:
        let mut d_mat = vec![vec![0.0f64; n]; n];
        let mut n45 = vec![0usize; n];
        let mut npol5 = vec![0usize; n];
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let d = norm(sub(centers[i], centers[j]));
                d_mat[i][j] = d;
                if d <= 4.5 {
                    n45[i] += 1;
                }
                if flags[j] > 0 && d <= 5.0 {
                    npol5[i] += 1;
                }
            }
            if flags[i] > 0 {
                npol5[i] += 1;
            }
        }
        let mut apolar_surf = vec![false; n];
        let mut active = vec![false; n];
        let mut n_act_tot = 0.0f64;
        for i in 0..n {
            let a_s = shape.atom_names[i].2.as_str();
            let is_bb = matches!(a_s, "CA" | "C" | "N" | "O");
            apolar_surf[i] = flags[i] == 0 && !is_bb && n45[i] <= 15 && npol5[i] <= 5;
            active[i] = flags[i] > 0 || apolar_surf[i];
            if active[i] {
                n_act_tot += 1.0;
            }
        }
        let size_scale = 1.0 + 0.22 * (-((n_act_tot - 210.0) / 80.0).powi(2)).exp();
        let mut w_loc = vec![0.0f64; n];
        for i in 0..n {
            if !active[i] {
                continue;
            }
            let mut n_act = 0usize;
            for j in 0..n {
                if active[j] && d_mat[i][j] <= 7.0 {
                    n_act += 1;
                }
            }
            w_loc[i] = size_scale * 10.0 / (n_act as f64).max(4.0);
        }

        // 19-dim base atomic chemistry features:
        let mut f_base = vec![[0.0f64; 19]; n];
        for i in 0..n {
            let f = flags[i];
            let resn = shape.atom_names[i].0.as_str();
            let aname = shape.atom_names[i].2.as_str();
            f_base[i][0] = if (f & 1) != 0 { 1.0 } else { 0.0 };
            f_base[i][1] = if (f & 2) != 0 { 1.0 } else { 0.0 };
            f_base[i][2] = if (f & 4) != 0 { 1.0 } else { 0.0 };
            f_base[i][3] = if (f & 8) != 0 { 1.0 } else { 0.0 };
            f_base[i][4] = if (f & 16) != 0 { 1.0 } else { 0.0 };
            f_base[i][5] = if apolar_surf[i] { 1.0 } else { 0.0 };
            f_base[i][6] = radii[i] / 2.0;
            f_base[i][7] = if matches!(resn, "LYS" | "ARG" | "HIS") { 1.0 } else { 0.0 };
            f_base[i][8] = if matches!(resn, "ASP" | "GLU") { 1.0 } else { 0.0 };
            f_base[i][9] = if matches!(resn, "PHE" | "TYR" | "TRP") { 1.0 } else { 0.0 };
            f_base[i][10] = if matches!(resn, "SER" | "THR" | "ASN" | "GLN" | "CYS" | "TYR") { 1.0 } else { 0.0 };
            f_base[i][11] = if resn == "GLY" { 1.0 } else { 0.0 };
            f_base[i][12] = if resn == "PRO" { 1.0 } else { 0.0 };
            f_base[i][13] = if matches!(aname, "CA" | "C" | "N" | "O") { 1.0 } else { 0.0 };
            f_base[i][14] = if aname.starts_with('O') { 1.0 } else { 0.0 };
            f_base[i][15] = if aname.starts_with('N') { 1.0 } else { 0.0 };
            f_base[i][16] = if aname.starts_with('S') { 1.0 } else { 0.0 };
            f_base[i][17] = (n45[i] as f64) / 15.0;
            f_base[i][18] = (npol5[i] as f64) / 10.0;
        }

        // Principal inertia axes via 3x3 Jacobi eigendecomposition of covariance matrix:
        let mut mean_c = [0.0f64; 3];
        for c in &centers {
            mean_c[0] += c[0];
            mean_c[1] += c[1];
            mean_c[2] += c[2];
        }
        let inv_n = 1.0 / (n as f64);
        mean_c[0] *= inv_n;
        mean_c[1] *= inv_n;
        mean_c[2] *= inv_n;
        let xc: Vec<Vec3> = centers.iter().map(|&c| sub(c, mean_c)).collect();
        let mut cov = [[0.0f64; 3]; 3];
        for v in &xc {
            for r_i in 0..3 {
                for c_i in 0..3 {
                    cov[r_i][c_i] += v[r_i] * v[c_i] * inv_n;
                }
            }
        }
        let mut eigvecs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for _ in 0..50 {
            let mut p = 0;
            let mut q = 1;
            let mut max_val = cov[0][1].abs();
            for &(r_i, c_i) in &[(0, 2), (1, 2)] {
                if cov[r_i][c_i].abs() > max_val {
                    max_val = cov[r_i][c_i].abs();
                    p = r_i;
                    q = c_i;
                }
            }
            if max_val < 1e-14 {
                break;
            }
            let diff = cov[q][q] - cov[p][p];
            let t = if diff.abs() < 1e-14 {
                1.0
            } else {
                let phi = diff / (2.0 * cov[p][q]);
                let sgn = if phi >= 0.0 { 1.0 } else { -1.0 };
                sgn / (phi.abs() + (1.0 + phi * phi).sqrt())
            };
            let c_ang = 1.0 / (1.0 + t * t).sqrt();
            let s_ang = t * c_ang;
            let app = cov[p][p] - t * cov[p][q];
            let aqq = cov[q][q] + t * cov[p][q];
            cov[p][p] = app;
            cov[q][q] = aqq;
            cov[p][q] = 0.0;
            cov[q][p] = 0.0;
            for r_i in 0..3 {
                if r_i != p && r_i != q {
                    let arp = c_ang * cov[r_i][p] - s_ang * cov[r_i][q];
                    let arq = s_ang * cov[r_i][p] + c_ang * cov[r_i][q];
                    cov[r_i][p] = arp;
                    cov[p][r_i] = arp;
                    cov[r_i][q] = arq;
                    cov[q][r_i] = arq;
                }
                let vrp = c_ang * eigvecs[r_i][p] - s_ang * eigvecs[r_i][q];
                let vrq = s_ang * eigvecs[r_i][p] + c_ang * eigvecs[r_i][q];
                eigvecs[r_i][p] = vrp;
                eigvecs[r_i][q] = vrq;
            }
        }
        let mut order = [0usize, 1, 2];
        order.sort_by(|&a, &b| cov[a][a].total_cmp(&cov[b][b]));
        let eigvals = [cov[order[0]][order[0]], cov[order[1]][order[1]], cov[order[2]][order[2]]];
        let mut evecs = [
            [eigvecs[0][order[0]], eigvecs[0][order[1]], eigvecs[0][order[2]]],
            [eigvecs[1][order[0]], eigvecs[1][order[1]], eigvecs[1][order[2]]],
            [eigvecs[2][order[0]], eigvecs[2][order[1]], eigvecs[2][order[2]]],
        ];
        // Orient each principal inertia axis so its third central moment is non-negative:
        for ax in 0..3 {
            let mut m3 = 0.0f64;
            for v in &xc {
                let p = v[0] * evecs[0][ax] + v[1] * evecs[1][ax] + v[2] * evecs[2][ax];
                m3 += p * p * p;
            }
            if m3 < 0.0 {
                evecs[0][ax] = -evecs[0][ax];
                evecs[1][ax] = -evecs[1][ax];
                evecs[2][ax] = -evecs[2][ax];
            }
        }
        let radii_axes = [
            eigvals[0].max(1.0).sqrt(),
            eigvals[1].max(1.0).sqrt(),
            eigvals[2].max(1.0).sqrt(),
        ];
        self.d_min_monomer = 2.0 * (5.0f64 / 3.0f64).sqrt() * radii_axes[0];

        if !self.universal_g_anchors.is_empty()
            && self.universal_alpha.len() == self.universal_g_anchors.len()
        {
            let evals_safe = [
                eigvals[0].max(1e-4).sqrt(),
                eigvals[1].max(1e-4).sqrt(),
                eigvals[2].max(1e-4).sqrt(),
            ];
            let mut ps_all = vec![[0.0f64; 3]; n];
            let mut m3_ps = [0.0f64; 3];
            let mut m4_ps = [0.0f64; 3];
            for i in 0..n {
                let v = xc[i];
                for ax in 0..3 {
                    let p = (v[0] * evecs[0][ax] + v[1] * evecs[1][ax] + v[2] * evecs[2][ax])
                        / evals_safe[ax];
                    ps_all[i][ax] = p;
                    let p2 = p * p;
                    m3_ps[ax] += p2 * p * inv_n;
                    m4_ps[ax] += p2 * p2 * inv_n;
                }
            }
            let mut n45_mean = 0.0f64;
            for &cnt in &n45 {
                n45_mean += (cnt as f64) * inv_n;
            }
            let mut n45_var = 0.0f64;
            for &cnt in &n45 {
                let d = (cnt as f64) - n45_mean;
                n45_var += d * d * inv_n;
            }
            let desc = [
                (n.max(1) as f64).ln() / 7.0,
                eigvals[0].max(0.0).sqrt(),
                eigvals[1].max(0.0).sqrt(),
                eigvals[2].max(0.0).sqrt(),
                10.0 * m3_ps[0],
                10.0 * m3_ps[1],
                10.0 * m3_ps[2],
                5.0 * m4_ps[0],
                5.0 * m4_ps[1],
                5.0 * m4_ps[2],
                10.0 * (flags.iter().filter(|&&f| f > 0).count() as f64) * inv_n,
                10.0 * (flags.iter().filter(|&&f| (f & 1) != 0).count() as f64) * inv_n,
                10.0 * (flags.iter().filter(|&&f| (f & 2) != 0).count() as f64) * inv_n,
                10.0 * (flags.iter().filter(|&&f| (f & 4) != 0).count() as f64) * inv_n,
                10.0 * (flags.iter().filter(|&&f| (f & 8) != 0).count() as f64) * inv_n,
                10.0 * (flags.iter().filter(|&&f| (f & 16) != 0).count() as f64) * inv_n,
                10.0 * (flags.iter().filter(|&&f| (f & 32) != 0).count() as f64) * inv_n,
                n45_mean,
                n45_var.sqrt(),
            ];
            let sig_g = if self.universal_sigma_g > 0.0 {
                self.universal_sigma_g
            } else {
                0.25
            };
            let n_anc = self.universal_g_anchors.len();
            let mut phi_g = vec![0.0f64; n_anc];
            for (s, g_s) in self.universal_g_anchors.iter().enumerate() {
                let mut d2 = 0.0f64;
                for k in 0..19 {
                    let df = desc[k] - g_s[k];
                    d2 += df * df;
                }
                phi_g[s] = (-0.5 * d2 / (sig_g * sig_g)).exp();
            }
            const K_GRID: usize = 220;
            const L_DIM: usize = K_GRID + 138;
            let mut w_rec = [[0.0f64; 19]; L_DIM];
            for s in 0..n_anc {
                let pg = phi_g[s];
                if pg < 1e-12 || self.universal_alpha[s].len() != L_DIM {
                    continue;
                }
                for b in 0..L_DIM {
                    let row = &self.universal_alpha[s][b];
                    for c in 0..19 {
                        w_rec[b][c] += pg * row[c];
                    }
                }
            }
            let act_idx: Vec<usize> = (0..n).filter(|&i| active[i]).collect();
            let p_s = act_idx.len();
            let sig_t = 0.85 / (K_GRID as f64);
            let mut cos_act = vec![0.0f64; n];
            let mut cos_u = vec![[0.0f64; 8]; n];
            let mut cos_v = vec![[0.0f64; 8]; n];
            for (ord_p, &i) in act_idx.iter().enumerate() {
                let t_p = if p_s > 1 {
                    (ord_p as f64) / ((p_s - 1) as f64)
                } else {
                    0.0
                };
                let mut la = [0.0f64; L_DIM];
                for k in 0..K_GRID {
                    let c_k = (k as f64) / ((K_GRID - 1) as f64);
                    let u = (t_p - c_k) / sig_t;
                    la[k] = (-0.5 * u * u).exp();
                }
                let mut col = K_GRID;
                let ps_i = ps_all[i];
                for &f1 in &[1.0f64, 2.5, 5.0, 10.0, 20.0] {
                    for ax in 0..3 {
                        la[col] = (f1 * ps_i[ax]).sin();
                        la[col + 1] = (f1 * ps_i[ax]).cos();
                        col += 2;
                    }
                }
                for &(a_i, b_i) in &[(0usize, 1usize), (1, 2), (0, 2)] {
                    for &f1 in &[2.0f64, 6.0, 14.0] {
                        for &f2 in &[-14.0f64, -6.0, -2.0, 2.0, 6.0, 14.0] {
                            let arg = f1 * ps_i[a_i] + f2 * ps_i[b_i];
                            la[col] = arg.sin();
                            la[col + 1] = arg.cos();
                            col += 2;
                        }
                    }
                }
                let mut out_c = [0.0f64; 19];
                for b in 0..L_DIM {
                    let lb = la[b];
                    if lb.abs() < 1e-12 {
                        continue;
                    }
                    let wb = &w_rec[b];
                    for c in 0..19 {
                        out_c[c] += lb * wb[c];
                    }
                }
                let g_u = out_c[17];
                let g_a = out_c[18];
                if g_u > 0.0 {
                    let mut u_raw = [0.0f64; 8];
                    let mut v_raw = [0.0f64; 8];
                    let mut nu = 0.0f64;
                    let mut nv = 0.0f64;
                    for k in 0..8 {
                        let uk = out_c[k];
                        let vk = out_c[8 + k];
                        u_raw[k] = uk;
                        v_raw[k] = vk;
                        nu += uk * uk;
                        nv += vk * vk;
                    }
                    let inv_u = 1.0 / nu.sqrt().max(1e-8);
                    let inv_v = 1.0 / nv.sqrt().max(1e-8);
                    for k in 0..8 {
                        cos_u[i][k] = ((u_raw[k] * inv_u) * 1e6).round() / 1e6;
                        cos_v[i][k] = ((v_raw[k] * inv_v) * 1e6).round() / 1e6;
                    }
                } else {
                    cos_u[i][0] = 1.0;
                    cos_v[i][0] = -1.0;
                }
                let a_val = if g_a > 0.0 {
                    out_c[16].clamp(0.20, 2.35)
                } else {
                    0.70
                };
                cos_act[i] = (a_val * 1e6).round() / 1e6;
            }
            self.cos_activity = cos_act;
            self.cos_u = cos_u;
            self.cos_v = cos_v;
            return;
        }

        let rg_tot = (eigvals[0] + eigvals[1] + eigvals[2] + 1e-8).sqrt();
        let r3: Vec<f64> = radii.iter().map(|&r| r.max(1.0).powi(3)).collect();

        // Build 111-dim feature matrix F:
        let mut f_mat = vec![[0.0f64; 111]; n];
        for i in 0..n {
            for k in 0..19 {
                f_mat[i][k] = f_base[i][k];
            }
            let v = xc[i];
            for ax in 0..3 {
                let p_ax = (v[0] * evecs[0][ax] + v[1] * evecs[1][ax] + v[2] * evecs[2][ax]).abs();
                f_mat[i][19 + ax] = p_ax / radii_axes[ax];
            }
            let v_norm = norm(v);
            f_mat[i][22] = v_norm / rg_tot;
            let mut grad_rho = [0.0f64; 3];
            for j in 0..n {
                let dx = sub(centers[i], centers[j]);
                let w_g = r3[j] * (-((d_mat[i][j] / 3.8).powi(2))).exp();
                grad_rho[0] -= w_g * dx[0];
                grad_rho[1] -= w_g * dx[1];
                grad_rho[2] -= w_g * dx[2];
            }
            let g_norm = norm(grad_rho) + 1e-8;
            let u_surf = [
                -grad_rho[0] / g_norm,
                -grad_rho[1] / g_norm,
                -grad_rho[2] / g_norm,
            ];
            let u_rad = [
                v[0] / (v_norm + 1e-8),
                v[1] / (v_norm + 1e-8),
                v[2] / (v_norm + 1e-8),
            ];
            f_mat[i][23] = u_surf[0] * u_rad[0] + u_surf[1] * u_rad[1] + u_surf[2] * u_rad[2];
            for ax in 0..3 {
                f_mat[i][24 + ax] =
                    (u_surf[0] * evecs[0][ax] + u_surf[1] * evecs[1][ax] + u_surf[2] * evecs[2][ax]).abs();
            }
            for (s_idx, &sig) in [3.0f64, 5.0, 8.0, 12.0].iter().enumerate() {
                let mut sum_all = 0.0f64;
                let mut sum_act = 0.0f64;
                for j in 0..n {
                    let ks = (-0.5 * (d_mat[i][j] / sig).powi(2)).exp();
                    sum_all += ks;
                    if active[j] {
                        sum_act += ks;
                    }
                }
                f_mat[i][27 + 2 * s_idx] = sum_all / (1.0 + (sig / 2.5).powi(2));
                f_mat[i][27 + 2 * s_idx + 1] = sum_act / (1.0 + (sig / 3.0).powi(2));
            }
            for (s_idx, &sig) in [2.2f64, 3.8, 6.0, 9.0].iter().enumerate() {
                let mut w_sum = 0.0f64;
                let mut conv = [0.0f64; 19];
                for j in 0..n {
                    let ws = (-0.5 * (d_mat[i][j] / sig).powi(2)).exp();
                    w_sum += ws;
                    for k in 0..19 {
                        conv[k] += ws * f_base[j][k];
                    }
                }
                let denom = w_sum.max(1e-8);
                let base_off = 35 + 19 * s_idx;
                for k in 0..19 {
                    f_mat[i][base_off + k] = conv[k] / denom;
                }
            }
        }

        // Standardize and center over active surface atoms:
        let mut phi = vec![[0.0f64; 112]; n];
        let mut phi_mean = [0.0f64; 112];
        for i in 0..n {
            if !active[i] {
                continue;
            }
            phi[i][0] = 1.0;
            phi_mean[0] += 1.0 / n_act_tot.max(1.0);
            for k in 0..111 {
                let fn_k = (f_mat[i][k] - self.universal_f_mean[k]) / self.universal_f_std[k];
                phi[i][k + 1] = fn_k;
                phi_mean[k + 1] += fn_k / n_act_tot.max(1.0);
            }
        }
        let mut cos_act = vec![0.0f64; n];
        let mut cos_u = vec![[0.0f64; 8]; n];
        let mut cos_v = vec![[0.0f64; 8]; n];
        for i in 0..n {
            if !active[i] {
                continue;
            }
            let mut dot_w = 0.0f64;
            for k in 0..112 {
                dot_w += (phi[i][k] - phi_mean[k]) * self.universal_w_a[k];
            }
            let mult = (1.0 + dot_w).clamp(0.90, 1.18);
            cos_act[i] = (w_loc[i] * mult * 1e6).round() / 1e6;
            let q_i = (if (flags[i] & CHEM_CAT) != 0 { 1.0 } else { 0.0 })
                - (if (flags[i] & CHEM_ANI) != 0 { 1.0 } else { 0.0 });
            let p_i = (if (flags[i] & CHEM_PURE_DON) != 0 { 1.0 } else { 0.0 })
                - (if (flags[i] & CHEM_PURE_ACC) != 0 { 1.0 } else { 0.0 });
            cos_u[i][0] = 1.0;
            cos_u[i][1] = 0.25 * q_i;
            cos_u[i][2] = 0.20 * p_i;
            cos_v[i][0] = 1.0;
            cos_v[i][1] = -0.25 * q_i;
            cos_v[i][2] = -0.20 * p_i;
        }
        self.cos_activity = cos_act;
        self.cos_u = cos_u;
        self.cos_v = cos_v;
    }

    /// Stillinger-Weber / Tersoff bond-order saturation `phi(s) = s / (s + s_0)` for `s > 0.0`.
    #[inline]
    pub fn coop_phi(&self, s: f64) -> f64 {
        if s <= 0.0 {
            0.0
        } else {
            let s0 = if self.coop_s0 > 0.0 { self.coop_s0 } else { 15.0 };
            s / (s + s0)
        }
    }

    /// Chemically gated bond-order saturation `g_cos * phi(s)` on a directed `PatchContact`.
    #[inline]
    pub fn coop_eff_phi(&self, p: &PatchContact) -> f64 {
        self.coop_phi(p.s) * p.g_cos
    }

    /// Angular orthogonality factor `Psi(u_1, u_2) = 1 - max(0, u_1 . u_2)^2` on a vertex body.
    #[inline]
    pub fn coop_psi(u1: Vec3, u2: Vec3) -> f64 {
        let dot = (u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2]).clamp(-1.0, 1.0);
        if dot > 0.0 {
            1.0 - dot * dot
        } else {
            1.0
        }
    }

    /// Combine raw hydration-shell solvation `e_solv_raw`, buried hydration-shell atom sum
    /// `a1_burial = sum(u_a) + sum(u_b)`, and pairwise chemistry features into the total 2-body
    /// residual energy (kT), applying optional `solv_cap` and `burial_gate`.
    #[inline]
    pub fn combine_pair_energy(
        &self,
        e_solv_raw: f64,
        a1_burial: f64,
        s_hb: f64,
        s_chb: f64,
        s_cl: f64,
        s_wb: f64,
        s_clash: f64,
        unp_pol: f64,
        unp_chg: f64,
        s_cos: f64,
    ) -> f64 {
        let hof_surf = if self.has_hofmeister() && e_solv_raw < 0.0 {
            let s_ref = if self.weights[0] > 0.5 {
                0.85 * (self.hofmeister_sigma[0] + self.hofmeister_sigma[3])
            } else {
                0.0
            };
            let mut s = 1.0f64 - s_ref;
            for k in 0..4 {
                s += self.hofmeister_sigma[k] * self.salt_concs[k].max(0.0);
            }
            s.max(0.1)
        } else {
            1.0
        };
        let e_solv_scaled = e_solv_raw * hof_surf;
        let e_solv = if self.solv_cap > 0.0 {
            e_solv_scaled.max(-self.solv_cap)
        } else {
            e_solv_scaled
        };
        let g_burial = if self.burial_gate[1] > self.burial_gate[0] {
            let t = ((a1_burial - self.burial_gate[0])
                / (self.burial_gate[1] - self.burial_gate[0]))
                .clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        } else if self.burial_gate[0] > 0.0 {
            let a2 = a1_burial * a1_burial;
            let b02 = self.burial_gate[0] * self.burial_gate[0];
            a2 / (a2 + b02)
        } else {
            1.0
        };
        let e_cos = if s_cos >= 0.0 {
            -g_burial * self.cos_weights[0] * s_cos
        } else {
            -self.cos_weights[1] * s_cos
        };
        let w = &self.weights;
        e_solv - g_burial * (w[0] * s_hb + w[1] * s_chb + w[2] * s_cl + w[3] * s_wb)
            + w[4] * s_clash
            + w[5] * unp_pol
            + w[6] * unp_chg
            + e_cos
    }

    #[inline]
    pub fn record_hofmeister_pair(
        fi: u8,
        fj: u8,
        i: usize,
        j: usize,
        d: f64,
        hof_cands: &mut [Vec<(usize, usize, f64)>; 5],
    ) {
        if (3.2..=5.0).contains(&d) {
            if ((fi & CHEM_TYR_OH != 0) && (fj & CHEM_AMIDE_ND != 0))
                || ((fj & CHEM_TYR_OH != 0) && (fi & CHEM_AMIDE_ND != 0))
            {
                let u = (d - 4.05) / 0.55;
                hof_cands[0].push((i, j, (-u * u).exp()));
            } else if ((fi & CHEM_CAT != 0) && (fj & CHEM_NDON != 0) && (fj & CHEM_CAT == 0))
                || ((fj & CHEM_CAT != 0) && (fi & CHEM_NDON != 0) && (fi & CHEM_CAT == 0))
            {
                let u = (d - 4.15) / 0.55;
                hof_cands[0].push((i, j, 0.5 * (-u * u).exp()));
            }
        }
        if (3.2..=5.8).contains(&d) && (fi & CHEM_CAT != 0) && (fj & CHEM_CAT != 0) {
            let u = (d - 4.50) / 0.80;
            hof_cands[1].push((i, j, (-u * u).exp()));
        }
        if (3.0..=5.4).contains(&d)
            && (((fi & CHEM_CAT != 0) && (fj & (CHEM_NDON | CHEM_NACC) != 0))
                || ((fj & CHEM_CAT != 0) && (fi & (CHEM_NDON | CHEM_NACC) != 0)))
        {
            let u = (d - 4.20) / 0.70;
            hof_cands[2].push((i, j, (-u * u).exp()));
        }
        if (3.4..=6.0).contains(&d)
            && (((fi & CHEM_CAT != 0) && (fj & (CHEM_CAT | CHEM_NDON | CHEM_NACC) != 0))
                || ((fj & CHEM_CAT != 0) && (fi & (CHEM_CAT | CHEM_NDON | CHEM_NACC) != 0)))
        {
            let u = (d - 4.70) / 0.80;
            hof_cands[3].push((i, j, (-u * u).exp()));
        }
        if (2.2..=4.6).contains(&d)
            && (fi & (CHEM_PURE_ACC | CHEM_ANI) != 0)
            && (fj & (CHEM_PURE_ACC | CHEM_ANI) != 0)
        {
            let u = (d - 3.40) / 0.65;
            hof_cands[4].push((i, j, (-u * u).exp()));
        }
    }

    #[inline]
    fn complementary(fi: u8, fj: u8) -> bool {
        ((fi & CHEM_NDON != 0) && (fj & CHEM_NACC != 0))
            || ((fi & CHEM_NACC != 0) && (fj & CHEM_NDON != 0))
            || ((fi & CHEM_CAT != 0) && (fj & CHEM_NACC != 0))
            || ((fi & CHEM_NACC != 0) && (fj & CHEM_CAT != 0))
            || ((fi & CHEM_CAT != 0) && (fj & CHEM_ANI != 0))
            || ((fi & CHEM_ANI != 0) && (fj & CHEM_CAT != 0))
            || ((fi & CHEM_ANI != 0) && (fj & CHEM_NDON != 0))
            || ((fi & CHEM_NDON != 0) && (fj & CHEM_ANI != 0))
            || ((fi & CHEM_TYR_OH != 0) && (fj & CHEM_NACC != 0))
            || ((fi & CHEM_NACC != 0) && (fj & CHEM_TYR_OH != 0))
    }

    fn direct_complementary(fi: u8, fj: u8) -> bool {
        ((fi & CHEM_NDON != 0) && (fj & CHEM_NACC != 0))
            || ((fi & CHEM_NACC != 0) && (fj & CHEM_NDON != 0))
            || ((fi & CHEM_CAT != 0) && (fj & CHEM_NACC != 0))
            || ((fi & CHEM_NACC != 0) && (fj & CHEM_CAT != 0))
            || ((fi & CHEM_CAT != 0) && (fj & CHEM_ANI != 0))
            || ((fi & CHEM_ANI != 0) && (fj & CHEM_CAT != 0))
            || ((fi & CHEM_TYR_OH != 0) && (fj & CHEM_NACC != 0))
            || ((fi & CHEM_NACC != 0) && (fj & CHEM_TYR_OH != 0))
    }

    /// Whether chemical flag byte `f` represents a polar or charged side-chain functional group
    /// (cationic, anionic, aromatic OH, amide ND2/NE2, or dual donor+acceptor hydroxyl Ser/Thr/Tyr OH),
    /// as opposed to pure backbone NH (`CHEM_NDON | CHEM_BB_NH`) or backbone CO (`CHEM_NACC | CHEM_BB_CO`).
    fn is_sidechain_polar(f: u8) -> bool {
        (f & (CHEM_CAT | CHEM_ANI | CHEM_TYR_OH | CHEM_AMIDE_ND)) != 0
            || (f & (CHEM_NDON | CHEM_NACC)) == (CHEM_NDON | CHEM_NACC)
    }

    /// Pairwise chemistry residual energy (kT) between body `p` and body `q` with template
    /// atom centres `centers` and bounding radius `bound`. Symmetric in `(p, q)`.
    pub fn pair_energy(&self, centers: &[Vec3], bound: f64, p: Pose, q: Pose) -> f64 {
        if !self.is_enabled() || norm(sub(q.position, p.position)) > 2. * bound + 5.25 {
            return 0.;
        }
        let grid = BallGrid::new(centers, 5.25);
        self.pair_energy_with_grid(centers, bound, &grid, p, q)
    }

    /// Pairwise interface solvation + chemistry energy (kT) using atom radii `vdw` and a
    /// prebuilt template `BallGrid` (`cell >= 2*vmax + 2.8`).
    /// All 2-body terms use the unified 2-knot piecewise-linear radial basis `(B_1(u), B_2(u))`
    /// on the 2.8 A hydration shell `u = clamp(1 - g / 2.8, 0, 1)`.
    pub fn pair_energy_with_radii_and_grid(
        &self,
        centers: &[Vec3],
        vdw: &[f64],
        bound: f64,
        grid: &BallGrid,
        p: Pose,
        q: Pose,
    ) -> f64 {
        let max_cut = 6.6;
        if !self.is_enabled() || norm(sub(q.position, p.position)) > 2. * bound + max_cut {
            return 0.;
        }
        let n = centers.len();
        let rp = rotation(p.orientation);
        let rqt = transpose(rotation(q.orientation));
        let r_rel = matmul(rqt, rp);
        let t_rel = matvec(rqt, sub(p.position, q.position));
        let rpt = transpose(rp);
        let q_in_p = matvec(rpt, sub(q.position, p.position));
        let pre_cut2 = (bound + max_cut) * (bound + max_cut);

        let mut active_a: Vec<(usize, Vec3)> = Vec::new();
        for (i, &x) in centers.iter().enumerate() {
            let dx = sub(x, q_in_p);
            if dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2] <= pre_cut2 {
                active_a.push((i, add(matvec(r_rel, x), t_rel)));
            }
        }
        if active_a.is_empty() {
            return 0.;
        }

        if !self.endpoint_atoms.is_empty() {
            return self.endpoint_energy(centers, grid, &active_a).unwrap_or(0.);
        }
        let has_solv = self.has_solvation();
        let has_cos = self.has_cosine();
        let has_hof = self.has_hofmeister();
        let need_cl = self.weights[2] != 0.0;
        let mut p2 = 0.0f64;
        let mut p3 = 0.0f64;
        let mut max_u_a = vec![0.0f64; n];
        let mut max_u_b = vec![0.0f64; n];
        let mut max_comp_u_a = vec![0.0f64; n];
        let mut max_comp_u_b = vec![0.0f64; n];

        let mut hb_cands: Vec<(usize, usize, f64)> = Vec::new();
        let mut chb_cands: Vec<(usize, usize, f64, Vec3, f64)> = Vec::new();
        let mut tn_pairs: Vec<(usize, usize, Vec3, f64)> = Vec::new();
        let mut clash_candidates: Vec<(usize, usize, f64)> = Vec::new();
        let mut cos_pairs: Vec<(usize, usize, f64)> = Vec::new();
        let mut n_tight = 0usize;
        let mut n_core = 0usize;
        let mut hof_cands: [Vec<(usize, usize, f64)>; 5] = Default::default();

        for &(i, ya) in &active_a {
            let fi = self.flags[i];
            let ri = vdw[i];
            for j in grid.near(&ya) {
                let xb = centers[j];
                let r_sum = ri + vdw[j];
                let r_solv = r_sum + 2.8;
                let diff = sub(ya, xb);
                let d2 = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
                if d2 >= r_solv * r_solv {
                    continue;
                }
                let d = d2.sqrt();
                let g = d - r_sum;
                if g >= 2.8 {
                    continue;
                }
                let u = ((2.8 - g) * (1.0 / 2.8)).clamp(0.0, 1.0);
                if u <= 0.0 {
                    continue;
                }
                if has_solv {
                    let u2 = u * u;
                    p2 += u2;
                    p3 += u2 * u;
                }
                if u > max_u_a[i] {
                    max_u_a[i] = u;
                }
                if u > max_u_b[j] {
                    max_u_b[j] = u;
                }
                if g < 1.5 {
                    n_tight += 1;
                    if g < 0.8 {
                        n_core += 1;
                    }
                }
                if has_cos && self.cos_activity[i] > 1e-8 && self.cos_activity[j] > 1e-8 {
                    cos_pairs.push((i, j, Self::hat_b12(u)));
                }
                let fj = self.flags[j];
                if fi == 0 || fj == 0 {
                    continue;
                }
                let comp = Self::complementary(fi, fj);
                if comp {
                    if u > max_comp_u_a[i] {
                        max_comp_u_a[i] = u;
                    }
                    if u > max_comp_u_b[j] {
                        max_comp_u_b[j] = u;
                    }
                }
                let gh = Self::hat_hb(u);
                if gh > 0.0 {
                    if ((fi & CHEM_NDON != 0) && (fj & CHEM_NACC != 0))
                        || ((fi & CHEM_NACC != 0) && (fj & CHEM_NDON != 0))
                    {
                        hb_cands.push((i, j, gh));
                    }
                    if ((fi & CHEM_CAT != 0) && (fj & (CHEM_NACC | CHEM_ANI) != 0))
                        || ((fj & CHEM_CAT != 0) && (fi & (CHEM_NACC | CHEM_ANI) != 0))
                        || ((fi & CHEM_ANI != 0) && (fj & CHEM_NDON != 0))
                        || ((fj & CHEM_ANI != 0) && (fi & CHEM_NDON != 0))
                    {
                        chb_cands.push((i, j, gh, scale(add(ya, xb), 0.5), d));
                    }
                    if ((fi & CHEM_PURE_ACC != 0) && (fj & CHEM_PURE_ACC != 0))
                        || ((fi & CHEM_PURE_DON != 0) && (fj & CHEM_PURE_DON != 0))
                    {
                        clash_candidates.push((i, j, gh));
                    }
                }
                if need_cl
                    && (3.2..=4.9).contains(&d)
                    && (((fi & CHEM_TYR_OH != 0) && (fj & CHEM_AMIDE_ND != 0))
                        || ((fi & CHEM_AMIDE_ND != 0) && (fj & CHEM_TYR_OH != 0)))
                {
                    tn_pairs.push((i, j, scale(add(ya, xb), 0.5), d));
                }
                if has_hof {
                    Self::record_hofmeister_pair(fi, fj, i, j, d, &mut hof_cands);
                }
            }
        }

        let (e_solv, a1_burial) = {
            let mut a1 = 0.0f64;
            let mut a2 = 0.0f64;
            let mut a05 = 0.0f64;
            for &u in max_u_a.iter().chain(max_u_b.iter()) {
                if u > 0.0 {
                    a1 += u;
                    a2 += u * u;
                    a05 += u.sqrt();
                }
            }
            if has_solv {
                let sw = &self.solv_weights;
                (
                    sw[0] * p2 + sw[1] * p3 + sw[2] * a1 + sw[3] * a2 + sw[4] * a05,
                    a1,
                )
            } else if self.cos_sat[0] > 0.0 {
                (0.0, a1)
            } else {
                (0.0, 999.0)
            }
        };

        hb_cands.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| (a.0.min(a.1), a.0.max(a.1)).cmp(&(b.0.min(b.1), b.0.max(b.1))))
        });
        let mut used_hb_a = Vec::new();
        let mut used_hb_b = Vec::new();
        let mut s_hb = 0.0f64;
        for (i, j, gh) in hb_cands {
            if !used_hb_a.contains(&i) && !used_hb_b.contains(&j) {
                used_hb_a.push(i);
                used_hb_b.push(j);
                s_hb += gh;
                if self.cos_sat[0] > 0.0 {
                    s_hb = s_hb.min(2.5);
                }
            }
        }

        chb_cands.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| (a.0.min(a.1), a.0.max(a.1)).cmp(&(b.0.min(b.1), b.0.max(b.1))))
        });
        let mut used_chb_a = Vec::new();
        let mut used_chb_b = Vec::new();
        let mut s_chb = 0.0f64;
        for (i, j, gh, _, _) in chb_cands {
            if !used_chb_a.contains(&i) && !used_chb_b.contains(&j) {
                used_chb_a.push(i);
                used_chb_b.push(j);
                s_chb += gh;
                if self.cos_sat[0] > 0.0 {
                    s_chb = s_chb.min(2.5);
                }
            }
        }

        let s_cl = if need_cl {
            self.eval_cl_score(&tn_pairs, centers, |x| add(matvec(r_rel, x), t_rel))
        } else {
            0.0
        };

        let mut s_clash = 0.0f64;
        for (i, j, w_cl) in clash_candidates {
            let uncomp_a = 1.0 - Self::hat_b12(max_comp_u_a[i]);
            let uncomp_b = 1.0 - Self::hat_b12(max_comp_u_b[j]);
            s_clash += w_cl * uncomp_a * uncomp_b;
        }
        let mut s_wb_raw = 0.0f64;
        for &uc in max_comp_u_a.iter().chain(max_comp_u_b.iter()) {
            if uc > 0.0 {
                s_wb_raw += 0.5 * Self::hat_wb(uc);
            }
        }
        let s_wb_capped = if self.wb_cap > 0.0 {
            s_wb_raw.min(self.wb_cap)
        } else {
            s_wb_raw
        };
        let s_wb = s_wb_capped * (-1.5 * s_clash).exp();

        let mut unp_pol = 0.0f64;
        let mut unp_chg = 0.0f64;
        for (i, (&ua, &uc)) in max_u_a.iter().zip(&max_comp_u_a).enumerate() {
            if ua <= 0.0 {
                continue;
            }
            let fi = self.flags[i];
            if fi == 0 {
                continue;
            }
            let du = (Self::hat_hb(ua) - Self::hat_b12(uc)).max(0.0);
            if du > 0.0 {
                if (fi & (CHEM_CAT | CHEM_ANI)) != 0 {
                    unp_chg += du;
                } else if (fi & (CHEM_NDON | CHEM_NACC)) != 0 {
                    unp_pol += du;
                }
            }
        }
        for (j, (&ub, &uc)) in max_u_b.iter().zip(&max_comp_u_b).enumerate() {
            if ub <= 0.0 {
                continue;
            }
            let fj = self.flags[j];
            if fj == 0 {
                continue;
            }
            let du = (Self::hat_hb(ub) - Self::hat_b12(uc)).max(0.0);
            if du > 0.0 {
                if (fj & (CHEM_CAT | CHEM_ANI)) != 0 {
                    unp_chg += du;
                } else if (fj & (CHEM_NDON | CHEM_NACC)) != 0 {
                    unp_pol += du;
                }
            }
        }

        let s_cos = self.eval_cos_score_with_pose(&cos_pairs, n, r_rel, t_rel, n_tight, n_core);
        let e_hof = if has_hof {
            let s_hof = Self::eval_hofmeister_scores(&hof_cands);
            let raw_hof = self.eval_hofmeister_bridge_energy(&s_hof);
            let b0 = self.burial_gate[0];
            let g_b = if b0 > 0.0 {
                (a1_burial * a1_burial) / (a1_burial * a1_burial + b0 * b0)
            } else {
                1.0
            };
            let g_c = if raw_hof < 0.0 && has_cos {
                (s_cos / 0.50).clamp(0.0, 1.0)
            } else {
                1.0
            };
            g_b * g_c * raw_hof
        } else {
            0.0
        };

        self.combine_pair_energy(
            e_solv, a1_burial, s_hb, s_chb, s_cl, s_wb, s_clash, unp_pol, unp_chg, s_cos,
        ) + e_hof
    }

    /// Pairwise chemistry residual energy (kT) using a prebuilt template `BallGrid` and default 1.5 A radii.
    pub fn pair_energy_with_grid(
        &self,
        centers: &[Vec3],
        bound: f64,
        grid: &BallGrid,
        p: Pose,
        q: Pose,
    ) -> f64 {
        let vdw = vec![1.5; centers.len()];
        self.pair_energy_with_radii_and_grid(centers, &vdw, bound, grid, p, q)
    }
}

/// Finite memory as a Poisson point process of relative poses with intensity
///   mu_x(m) = lambda_floor floor(m) + lambda_prior P(m) + lambda sum_e kernel(m; g_e),
/// where P(m) = sum_c w_c kernel(m; p_c) is an optional fixed prior (e.g. the centres of a
/// blind contact map, weights summing to one), independent of x,
/// where g_e runs over the relative poses of the N current contact entries (both orders),
/// kernel = normalized Gaussian in translation (sigma_translation) times a Gaussian in
/// exponential coordinates of the rotation (sigma_rotation <= 20 deg, so its truncation at pi
/// is below 1e-16), and floor = Gaussian in translation (floor_sigma) times uniform rotation.
/// Total intensity Lambda(x) = lambda_floor + lambda_prior + lambda N. The joint target is
/// pi(x) exp(-Lambda(x)) prod_{m in M} mu_x(m), whose x-marginal is pi. A physical move carries
/// exp(-lambda (N' - N)) prod_m mu_x'(m) / mu_x(m): a fixed cost per contact formed, and
/// coupling only to slots that sit on changed contacts. The memory is refreshed at fixed x by
/// Poisson thinning and superposition (each slot dies with probability `death`, then
/// Poisson(death Lambda) births from mu_x / Lambda), which is reversible for the Poisson law.
/// Docking proposes from the library and the slots.
#[derive(Clone, Copy, Debug)]
pub struct MemorySettings {
    pub lambda_floor: f64,
    pub lambda_prior: f64,
    pub lambda: f64,
    pub death: f64,
    pub sigma_translation: f64,
    pub sigma_rotation: f64,
    pub floor_sigma: f64,
}

#[derive(Clone, Debug)]
struct Memory {
    s: MemorySettings,
    /// Fixed prior centres and normalized weights.
    prior: Vec<(Pose, f64)>,
    /// P(m_k) for every slot (independent of x).
    prior_values: Vec<f64>,
    slots: Vec<Pose>,
    /// Cached monomer-monomer pair surrogate energy `E_pair(identity, m_k)` for every slot (independent of x).
    slot_energies: Vec<f64>,
    /// S_k = sum over current contact entries of kernel(m_k; g_e).
    sums: Vec<f64>,
    /// Number of contact entries N (twice the number of contacts).
    entries: usize,
}

/// Relative pose of `pj` in the frame of `pi`.
fn rel_pose(pi: Pose, pj: Pose) -> Pose {
    let ri = rotation(pi.orientation);
    Pose {
        position: matvec(transpose(ri), sub(pj.position, pi.position)),
        orientation: quaternion(matmul(transpose(ri), rotation(pj.orientation))),
    }
}

// Helper quaternion operations for fast relative rotation checks.

/// Quaternion product `q1 * q2` for unit quaternions `[w, x, y, z]`.
#[inline]
fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Conjugate (inverse for unit quaternion) `[w, -x, -y, -z]`.
#[inline]
fn quat_conj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

/// Absolute dot product `|q1 . q2| = cos(theta / 2)` between two unit quaternions.
#[inline]
fn quat_abs_dot(a: [f64; 4], b: [f64; 4]) -> f64 {
    (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])
        .abs()
        .min(1.0)
}

fn accept_log_ratio(ratio: f64, rng: &mut StdRng) -> bool {
    // Preserve the random stream: no uniform draw on guaranteed acceptance.
    ratio >= 0. || rng.random::<f64>() < memory_core::probability(ratio)
}

fn dock_supported(dt: Vec3, theta: f64, st: f64) -> bool {
    theta < std::f64::consts::PI
        && physics_core::in_support(crate::math::dot(dt, dt), physics_core::translation_limit(st))
}

fn dock_reach(comps: &[(Pose, f64)], st: f64) -> f64 {
    // Floor marks need not be anywhere near the contact shell.
    comps.iter().map(|(c, _)| norm(c.position)).fold(0., f64::max) + physics_core::translation_limit(st)
}

/// Rotation matrix mapping unit vector `u` to unit vector `v`.
fn rotation_between_unit(u: Vec3, v: Vec3) -> [[f64; 3]; 3] {
    let dot = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]).clamp(-1.0, 1.0);
    if dot > 1.0 - 1e-10 {
        return [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    }
    if dot < -1.0 + 1e-10 {
        let ortho = if u[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let mut ax = [
            u[1] * ortho[2] - u[2] * ortho[1],
            u[2] * ortho[0] - u[0] * ortho[2],
            u[0] * ortho[1] - u[1] * ortho[0],
        ];
        let n = norm(ax);
        ax = [ax[0] / n, ax[1] / n, ax[2] / n];
        return rotation([0.0, ax[0], ax[1], ax[2]]);
    }
    let cross = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let q = [1.0 + dot, cross[0], cross[1], cross[2]];
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    rotation([q[0] / n, q[1] / n, q[2] / n, q[3] / n])
}

impl MemorySettings {
    fn kernel(&self, m: Pose, g: Pose) -> f64 {
        let (st, sr) = (self.sigma_translation, self.sigma_rotation);
        let d = sub(m.position, g.position);
        let t2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let cos_half = quat_abs_dot(m.orientation, g.orientation);
        let theta = 2. * cos_half.acos();
        let pi = std::f64::consts::PI;
        // draw resamples only the rotation vector outside the injectivity ball.
        // P(chi_3 < pi / sr) is the same for all centres, but not for the floor.
        let z = pi / sr;
        let mass = if z > 40. {
            1.
        } else {
            libm::erf(z / 2f64.sqrt()) - (2. / pi).sqrt() * z * (-0.5 * z * z).exp()
        };
        let c = (2. * pi * st * st).powf(-1.5) * 8. * pi * pi * (2. * pi * sr * sr).powf(-1.5);
        physics_core::mark_density(c, t2, theta, 2. * st * st, 2. * sr * sr, mass)
    }
    fn floor(&self, m: Pose) -> f64 {
        let s2 = self.floor_sigma * self.floor_sigma;
        let t2 = m.position.iter().map(|x| x * x).sum::<f64>();
        physics_core::floor_density((2. * std::f64::consts::PI * s2).powf(-1.5), t2, 2. * s2)
    }
    fn slot_delta(&self, m: Pose, prior: f64, old: f64, new: f64) -> f64 {
        let floor = self.floor(m);
        let intensity = |sum: f64| {
            memory_core::intensity(
                self.lambda_floor,
                self.lambda_prior,
                self.lambda,
                floor,
                prior,
                sum.max(0.),
            )
        };
        memory_core::slot_delta(intensity(old), intensity(new))
    }
    fn total(&self, entries: usize) -> f64 {
        memory_core::total(self.lambda_floor, self.lambda_prior, self.lambda, entries as f64)
    }
    fn prior_value(&self, prior: &[(Pose, f64)], m: Pose) -> f64 {
        prior.iter().map(|&(c, w)| w * self.kernel(m, c)).sum()
    }
    /// Number of births: Poisson with the given mean.
    fn poisson(rng: &mut StdRng, mean: f64) -> usize {
        if mean <= 0. {
            return 0;
        }
        let n: f64 = rand_distr::Poisson::new(mean).expect("finite mean").sample(rng);
        n as usize
    }
    /// Draw from mu_x / Lambda(x). Slots are auxiliary marks, not physical poses:
    /// conditioning on sterics here would change the density used by memory_delta.
    fn draw(
        &self,
        rng: &mut StdRng,
        entries: &[Pose],
        prior: &[(Pose, f64)],
    ) -> Pose {
        let normal = |rng: &mut StdRng| -> f64 { StandardNormal.sample(rng) };
        let total = self.total(entries.len());
        let u = rng.random::<f64>() * total;
        let branch = physics_core::mixture_branch(u, self.lambda_floor, self.lambda_prior);
        let use_prior = branch == 1 && !prior.is_empty();
        if branch == 0 || (!use_prior && entries.is_empty()) {
            let position: Vec3 = std::array::from_fn(|_| self.floor_sigma * normal(rng));
            let q: [f64; 4] = std::array::from_fn(|_| normal(rng));
            let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            return Pose {
                position,
                orientation: q.map(|x| x / n),
            };
        }
        let g = if use_prior {
            let mut v = rng.random::<f64>();
            let mut pick = prior[prior.len() - 1].0;
            for &(c, w) in prior {
                if v < w {
                    pick = c;
                    break;
                }
                v -= w;
            }
            pick
        } else {
            entries[rng.random_range(0..entries.len())]
        };
        let rg = rotation(g.orientation);
        let w: Vec3 = loop {
            let w: Vec3 = std::array::from_fn(|_| self.sigma_rotation * normal(rng));
            if norm(w) < std::f64::consts::PI {
                break w;
            }
        };
        let theta = norm(w);
        let e = if theta == 0. {
            [1., 0., 0., 0.]
        } else {
            let s = (theta / 2.).sin() / theta;
            [(theta / 2.).cos(), w[0] * s, w[1] * s, w[2] * s]
        };
        Pose {
            position: std::array::from_fn(|k| g.position[k] + self.sigma_translation * normal(rng)),
            orientation: quaternion(matmul(rg, rotation(e))),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MoveSettings {
    pub translation: f64,
    pub rotation: f64,
    pub reinsertion_probability: f64,
}

/// Settings for Fortuin-Kasteleyn (FK) rigid cluster moves and proper half-turn GCA
/// (`formal/ReversibleSampling/FkClusterMove.lean`).
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct ClusterSettings {
    /// Maximum cluster size `k_max` allowed for `step_cluster` (0 disables size cap).
    pub max_size: usize,
    /// Inverse-temperature scale `beta_fk` for FK bond activation `p_ab = 1 - exp(beta_fk * min(0, E_ab))`.
    /// `1.0` uses the exact pairwise surrogate energy; `0.0` disables multi-body recruitment (singleton only).
    pub fk_beta: f64,
    /// Probability that an FK cluster move proposes a rigid docking move (`step_cluster` dock branch).
    pub dock_probability: f64,
    /// Probability that a non-docking FK cluster move proposes a rigid uniform reinsertion of the handle.
    pub reinsertion_probability: f64,
    /// Base COM translation step size (Å) for local cluster diffusion (scaled by `|C|^-0.5` if `size_scaling` is true).
    pub translation: f64,
    /// Base COM rotation step size (radians) for local cluster diffusion (scaled by `|C|^-0.5` if `size_scaling` is true).
    pub rotation: f64,
    /// Scale local cluster translation/rotation step sizes by `|C|^-0.5` (`true` by default).
    pub size_scaling: bool,
}

impl Default for ClusterSettings {
    fn default() -> Self {
        Self {
            max_size: 6,
            fk_beta: 1.0,
            dock_probability: 0.5,
            reinsertion_probability: 0.2,
            translation: 0.5,
            rotation: 10f64.to_radians(),
            size_scaling: true,
        }
    }
}

/// Independent docking proposal: with probability `uniform_weight` a uniform pose in the
/// vessel ball (Haar orientation), otherwise a Gaussian about relative pose `components[k]`
/// (k uniform) in the frame of an anchor body chosen uniformly among the other bodies.
/// The full mixture density Q is evaluated at both endpoints (the anchor set is the same),
/// so the acceptance is min(1, exp(-beta dE) Q(old) / Q(new)).
///
/// With `learned`, G is instead a frozen learned relative-pose mixture (e.g. a blind contact
/// map): its exact independent draw and normalized density over the same anchors.
///
/// With `library` (requires `MorphMc::with_contact_library`), the components are instead the
/// relative poses of the current contacts between bodies other than the moved body b, in both
/// directions (plus any Poisson `memory_slots()`). When `memory_only` is true (or `library` is
/// false while `memory_only` is true), only the Poisson `memory_slots()` are used as docking
/// components, omitting the raw instantaneous contact pairs. They are a function of the other
/// bodies / auxiliary memory only, which the move leaves unchanged, so the same components
/// enter Q at both endpoints and the move is Metropolis-within-Gibbs for body b with an exact
/// acceptance (formal/ReversibleSampling/FrozenContext.lean). An empty component list makes
/// the proposal purely uniform.
#[derive(Clone, Default)]
pub struct DockSettings {
    pub learned: Option<std::sync::Arc<crate::docking::DockingProposal>>,
    pub library: bool,
    pub memory_only: bool,
    pub library_beta: f64,
    pub components: Vec<Pose>,
    pub sigma_translation: f64,
    pub sigma_rotation: f64,
    pub uniform_weight: f64,
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MoveStats {
    pub dock_attempts: u64,
    pub dock_accepted: u64,
    #[serde(default)]
    pub repeat_attempts: u64,
    #[serde(default)]
    pub repeat_draws: u64,
    #[serde(default)]
    pub repeat_valid: u64,
    #[serde(default)]
    pub repeat_accepted: u64,
    #[serde(default)]
    pub pair_attempts: u64,
    #[serde(default)]
    pub pair_draws: u64,
    #[serde(default)]
    pub pair_valid: u64,
    #[serde(default)]
    pub pair_accepted: u64,
    /// Sums over valid repeat draws with reverse support, excluding uniform draws.
    #[serde(default)]
    pub repeat_log_proposal_sum: f64,
    #[serde(default)]
    pub repeat_log_target_sum: f64,
    #[serde(default)]
    pub repeat_acceptance_sum: f64,
    pub attempts: u64,
    pub wall_rejected: u64,
    pub hard_rejected: u64,
    pub accepted: u64,
    pub reinsertion_attempts: u64,
    pub reinsertion_accepted: u64,
    pub cluster_attempts: u64,
    pub cluster_accepted: u64,
    pub cluster_multibody_attempts: u64,
    pub cluster_multibody_accepted: u64,
    pub cluster_dock_attempts: u64,
    pub cluster_dock_accepted: u64,
    pub cluster_reinsertion_attempts: u64,
    pub cluster_reinsertion_accepted: u64,
    pub cluster_pinned_rejected: u64,
    pub cluster_cap_rejected: u64,
    pub gca_attempts: u64,
    pub gca_accepted: u64,
    pub gca_moved_bodies: u64,
    pub center_shift_attempts: u64,
    pub center_shift_accepted: u64,
}

/// Sparse update of pairwise cache + optional patch contacts for a single moved body `b`.
struct SingleBodyDelta {
    phase: Option<internal_phase::Change>,
    dp_well: i64,
    dc_chem: f64,
    old_neighbors: Vec<usize>,
    new_pairs: Vec<(usize, u32, f64, PatchContact, PatchContact)>,
}

/// Cached pairwise interaction between body `a` and body `b` (`a != b`).
#[derive(Clone, Copy, Debug, Default)]
struct PairCache {
    well: u32,
    chem: f64,
    like: f64,
}

pub struct MorphMc {
    phase: Option<internal_phase::State>,
    tree: SphereTree,
    wall: Container,
    solv: SolvationState,
    pub well: SquareWell,
    centers: Vec<Vec3>,
    vdw: Vec<f64>,
    body_normals: Vec<Vec3>,
    template_grid: BallGrid,
    poses: Vec<Pose>,
    placed: Vec<Placed>,
    fixed: Vec<bool>,
    /// Spatial hash of body centers (`cell = 2 * bound + max_cutoff`) for O(1) neighbor lookup.
    body_grid: BallGrid,
    /// Cached symmetric pairwise `(well_pairs, chem_pair, like_pair)` matrix `pair_cache[a][b]`.
    pair_cache: Vec<Vec<PairCache>>,
    coordinate_wall_center: Vec3,
    /// Square-well atom pairs between different bodies, each pair once.
    pair_count: i64,
    like: LikeCharge,
    /// Largest distance of a charged-group atom from the body origin.
    charge_extent: f64,
    /// sum f_g f_h over like-charge contacts between different bodies, each pair once.
    like_sum: f64,
    /// Learned SE(3)-invariant interface chemistry residual model and cached total energy.
    chem: ChemistryModel,
    chem_grid: Option<BallGrid>,
    chem_sum: f64,
    /// Directed patch contact matrix `patch[a][b]` (`s > 0.5` when bodies `a, b` share 6 A interface)
    /// used when `chem.has_cooperativity()` is enabled.
    patch: Vec<Vec<PatchContact>>,
    /// Contact library: atom-gap threshold, its grid, and the symmetric contact matrix.
    contact_gap: Option<f64>,
    contact_grid: Option<BallGrid>,
    contact: Vec<Vec<bool>>,
    memory: Option<Memory>,
    pub stats: MoveStats,
}

impl MorphMc {
    pub fn new(
        tree: SphereTree,
        wall: Container,
        model: SolvationModel,
        well: SquareWell,
        poses: Vec<Pose>,
        fixed: Vec<bool>,
    ) -> Result<Self> {
        ensure!(
            fixed.len() == poses.len(),
            "fixed flags and poses differ in length"
        );
        ensure!(
            well.epsilon.is_finite() && well.width >= 0.,
            "invalid square well"
        );
        let centers: Vec<Vec3> = tree.shape.atoms.iter().map(|a| a.center).collect();
        let vdw: Vec<f64> = tree.shape.atoms.iter().map(|a| a.radius).collect();
        let body_normals = compute_body_normals(&centers, &vdw);
        let vmax = vdw.iter().copied().fold(0., f64::max);
        let template_grid = BallGrid::new(&centers, 2. * vmax + well.width);
        let solv = SolvationState::new(model, &centers, &vdw, &poses)?;
        let placed = poses.iter().map(|&p| Placed::new(p)).collect();
        let body_centers: Vec<Vec3> = poses.iter().map(|p| p.position).collect();
        let body_cell = (2. * tree.bound + well.width.max(12.0)).max(1.0);
        let body_grid = BallGrid::new(&body_centers, body_cell);
        let n_bodies = poses.len();
        let pair_cache = vec![vec![PairCache::default(); n_bodies]; n_bodies];
        let mut s = Self {
            tree,
            wall,
            solv,
            well,
            centers,
            vdw,
            body_normals,
            template_grid,
            poses,
            placed,
            fixed,
            body_grid,
            pair_cache,
            coordinate_wall_center: [0.; 3],
            pair_count: 0,
            like: LikeCharge::default(),
            charge_extent: 0.,
            like_sum: 0.,
            chem: ChemistryModel::default(),
            chem_grid: None,
            chem_sum: 0.,
            patch: Vec::new(),
            contact_gap: None,
            contact_grid: None,
            contact: Vec::new(),
            memory: None,
            stats: MoveStats::default(),
            phase: None,
        };
        for (b, &p) in s.poses.iter().enumerate() {
            ensure!(s.wall.contains(p), "body {b} outside the wall");
        }
        for a in 0..s.poses.len() {
            let pos_a = s.poses[a].position;
            for b in s.body_grid.near(&pos_a) {
                if b > a {
                    ensure!(
                        !s.tree.overlaps(&s.placed[a], &s.placed[b]),
                        "bodies {a} and {b} overlap"
                    );
                }
            }
        }
        let mut pairs = 0i64;
        for a in 0..n_bodies {
            let pos_a = s.poses[a].position;
            for b in s.body_grid.near(&pos_a) {
                if b > a {
                    let wp = s.well_pair_between(s.poses[a], s.poses[b]);
                    s.pair_cache[a][b].well = wp as u32;
                    s.pair_cache[b][a].well = wp as u32;
                    pairs += wp as i64;
                }
            }
        }
        s.pair_count = pairs;
        Ok(s)
    }

    fn rebuild_body_grid(&mut self) {
        let max_cut = self
            .well
            .width
            .max(self.like.cutoff)
            .max(self.contact_gap.unwrap_or(0.))
            .max(12.0);
        let cell = (2. * self.tree.bound + max_cut).max(1.0);
        let body_centers: Vec<Vec3> = self.poses.iter().map(|p| p.position).collect();
        self.body_grid = BallGrid::new(&body_centers, cell);
    }

    /// Switch on the like-charge contact penalty.
    pub fn with_like_charge(mut self, like: LikeCharge) -> Result<Self> {
        ensure!(
            like.weight.is_finite() && like.cutoff >= 0.,
            "invalid like-charge penalty"
        );
        for g in &like.groups {
            ensure!(
                !g.atoms.is_empty()
                    && g.atoms.iter().all(|&i| i < self.centers.len())
                    && (g.sign == 1 || g.sign == -1)
                    && g.fraction.is_finite(),
                "invalid charge group {g:?}"
            );
        }
        self.charge_extent = like
            .groups
            .iter()
            .flat_map(|g| g.atoms.iter().map(|&i| norm(self.centers[i])))
            .fold(0., f64::max);
        let reach = 2. * self.charge_extent + like.cutoff;
        self.like = like;
        self.rebuild_body_grid();
        let n = self.poses.len();
        let mut sum = 0.;
        for a in 0..n {
            for b in 0..n {
                self.pair_cache[a][b].like = 0.;
            }
        }
        if self.like.weight != 0. && !self.like.groups.is_empty() {
            for a in 0..n {
                let pos_a = self.poses[a].position;
                for b in self.body_grid.near_within(&pos_a, reach) {
                    if b > a {
                        let lk = self.like_pair_between(self.poses[a], self.poses[b]);
                        self.pair_cache[a][b].like = lk;
                        self.pair_cache[b][a].like = lk;
                        sum += lk;
                    }
                }
            }
        }
        self.like_sum = sum;
        Ok(self)
    }

    /// Switch on the learned interface chemistry residual model.
    pub fn with_chemistry_model(mut self, mut chem: ChemistryModel) -> Result<Self> {
        if chem.endpoint_weights.is_empty() {
            ensure!(
                !chem.endpoint_mayer && !chem.endpoint_mayer_wedge && chem.interface_weights.is_empty()
                    && chem.interface_residual.is_empty()
                    && chem.interface_field.is_empty() && chem.interface_offset == 0.
                    && chem.endpoint_orientation.is_none() && chem.endpoint_wedge.is_empty()
                    && chem.endpoint_offset == 0. && chem.endpoint_cap == 0. && chem.endpoint_repeat == 0.,
                "endpoint calibration requires endpoint weights"
            );
            chem.hydrate_from_monomer(&self.tree.shape);
        } else {
            chem.prepare_endpoints(&self.tree.shape)?;
        }
        ensure!(
            chem.flags.is_empty() || chem.flags.len() == self.centers.len(),
            "chemistry model flags length ({}) does not match body atoms ({})",
            chem.flags.len(),
            self.centers.len()
        );
        ensure!(
            chem.weights.iter().all(|w| w.is_finite())
                && chem.solv_weights.iter().all(|w| w.is_finite())
                && chem.solv_cap.is_finite()
                && chem.solv_cap >= 0.
                && chem.burial_gate.iter().all(|w| w.is_finite())
                && chem.coop_weights.iter().all(|w| w.is_finite())
                && chem.coop_s0.is_finite()
                && chem.junc_weights.iter().all(|w| w.is_finite())
                && chem.junc_w0.is_finite()
                && chem.wb_cap.is_finite()
                && chem.wb_cap >= 0.,
            "invalid chemistry model weights"
        );
        let vmax = self.vdw.iter().copied().fold(0., f64::max);
        let g_reach = if chem.has_cooperativity() { 4.2 } else { 2.8 };
        let cell = (2. * vmax + g_reach).max(5.25);
        if chem.is_enabled() {
            let t_cell = cell.max(2. * vmax + self.well.width);
            self.template_grid = BallGrid::new(&self.centers, t_cell);
            self.chem_grid = Some(BallGrid::new(&self.centers, (2. * vmax + 2.8).max(5.25)));
        } else {
            self.chem_grid = None;
        }
        self.chem = chem;
        let n = self.poses.len();
        for a in 0..n {
            for b in 0..n {
                self.pair_cache[a][b].chem = 0.;
            }
        }
        let has_coop = self.chem.has_cooperativity();
        if has_coop {
            self.patch = vec![vec![PatchContact::default(); n]; n];
        } else {
            self.patch.clear();
        }
        let mut sum = 0.;
        if self.chem.is_enabled() {
            for a in 0..n {
                let pos_a = self.poses[a].position;
                for b in self.body_grid.near(&pos_a) {
                    if b > a {
                        let (_, ch, pa, pb) =
                            self.well_chem_and_patch_between(self.poses[a], self.poses[b]);
                        self.pair_cache[a][b].chem = ch;
                        self.pair_cache[b][a].chem = ch;
                        if has_coop {
                            self.patch[a][b] = pa;
                            self.patch[b][a] = pb;
                        }
                        sum += ch;
                    }
                }
            }
        }
        self.chem_sum = sum + self.coop_total_from_matrix(&self.patch, &self.poses);
        Ok(self)
    }

    /// Track contacts (some atom pair with |x_i - x_j| < r_i + r_j + gap) for library docking.
    pub fn with_contact_library(mut self, gap: f64) -> Result<Self> {
        ensure!(gap.is_finite() && gap >= 0., "invalid contact gap");
        let vmax = self.vdw.iter().copied().fold(0., f64::max);
        self.contact_grid = Some(BallGrid::new(&self.centers, 2. * vmax + gap));
        self.contact_gap = Some(gap);
        self.rebuild_body_grid();
        let n = self.poses.len();
        self.contact = vec![vec![false; n]; n];
        for a in 0..n {
            let pos_a = self.poses[a].position;
            for c in self.body_grid.near(&pos_a) {
                if c > a {
                    let k = self.in_contact(a, self.poses[a], c);
                    self.contact[a][c] = k;
                    self.contact[c][a] = k;
                }
            }
        }
        Ok(self)
    }

    /// Whether body `a` placed at `p` is in contact with body `c` at its current pose.
    fn in_contact(&self, a: usize, p: Pose, c: usize) -> bool {
        let Some(gap) = self.contact_gap else {
            return false;
        };
        if a == c {
            return false;
        }
        self.tree.within_gap(p, self.poses[c], gap)
    }

    /// Precomputed body-frame indices of exposed surface atoms (atoms whose centroid along their
    /// outward body normal by `r_i + 1.4 A` is not buried inside any other atom's `r_j + 1.4 A` ball).
    pub fn surface_atoms(&self) -> Vec<usize> {
        let probe = 1.4;
        let mut out = Vec::new();
        for (i, (&xi, &ri)) in self.centers.iter().zip(&self.vdw).enumerate() {
            let ni = self.body_normals[i];
            let test_pt = add(xi, scale(ni, ri + probe));
            let mut exposed = true;
            for (j, (&xj, &rj)) in self.centers.iter().zip(&self.vdw).enumerate() {
                if i == j {
                    continue;
                }
                let d = sub(test_pt, xj);
                let cut = rj + probe - 0.35;
                if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < cut * cut {
                    exposed = false;
                    break;
                }
            }
            if exposed {
                out.push(i);
            }
        }
        if out.is_empty() {
            (0..self.centers.len()).collect()
        } else {
            out
        }
    }

    /// Generate `count` monomer-only surface-normal-opposed relative poses `(Pose, weight)`
    /// (plus reciprocal inverse poses for symmetry) that are hard-core valid and within
    /// `contact_gap`, optionally weighted by `exp(-beta * E_pair(identity, rel))` (clamped to `<= 25`).
    ///
    /// When `self.chem` is enabled with per-atom chemical functional group flags, systematically
    /// aligns deduplicated complementary polar/charged surface atom pairs `(i, j)` across 12
    /// axial twist angles and a 5-point local normal tilt cone (`0 deg`, `+-10 deg`) with radial
    /// outward un-clashing (`0.25 A` steps up to `2.0 A`), then selects `count` diverse
    /// low-energy dimer modes ranked by `pair_surrogate_energy`.
    pub fn generate_surface_normal_prior(
        &self,
        rng: &mut StdRng,
        count: usize,
        beta: f64,
    ) -> Vec<(Pose, f64)> {
        if count == 0 {
            return Vec::new();
        }
        let surf = self.surface_atoms();
        let identity = Pose {
            position: [0.; 3],
            orientation: [1., 0., 0., 0.],
        };
        let placed_id = Placed::new(identity);

        if self.chem.is_enabled() && self.chem.flags.len() == self.centers.len() {
            let mut pol_rep: Vec<usize> = Vec::new();
            for &i in &surf {
                let fi = self.chem.flags[i];
                if fi == 0 {
                    continue;
                }
                let xi = self.centers[i];
                if pol_rep.iter().all(|&k| {
                    self.chem.flags[k] != fi || norm(sub(xi, self.centers[k])) >= 2.5
                }) {
                    pol_rep.push(i);
                }
            }
            let sc_rep: Vec<usize> = {
                let v: Vec<usize> = pol_rep
                    .iter()
                    .copied()
                    .filter(|&i| ChemistryModel::is_sidechain_polar(self.chem.flags[i]))
                    .collect();
                if v.is_empty() {
                    pol_rep.clone()
                } else {
                    v
                }
            };
            let mut comp_pairs: Vec<(usize, usize)> = Vec::new();
            for &i in &sc_rep {
                let fi = self.chem.flags[i];
                for &j in &sc_rep {
                    if i != j {
                        let fj = self.chem.flags[j];
                        if ChemistryModel::direct_complementary(fi, fj) {
                            comp_pairs.push((i, j));
                        }
                    }
                }
                for &j in &pol_rep {
                    if !ChemistryModel::is_sidechain_polar(self.chem.flags[j]) {
                        let fj = self.chem.flags[j];
                        if ChemistryModel::direct_complementary(fi, fj) {
                            comp_pairs.push((i, j));
                        }
                    }
                }
            }
            if !comp_pairs.is_empty() {
                let mut surf_rep: Vec<usize> = Vec::new();
                for &i in &surf {
                    let xi = self.centers[i];
                    if surf_rep
                        .iter()
                        .all(|&k| norm(sub(xi, self.centers[k])) >= 2.2)
                    {
                        surf_rep.push(i);
                    }
                }
                let sr_centers: Vec<Vec3> = surf_rep.iter().map(|&idx| self.centers[idx]).collect();
                let sr_flags: Vec<u8> =
                    surf_rep.iter().map(|&idx| self.chem.flags[idx]).collect();
                let sr_cut = 2.6;
                let sr_cut2 = sr_cut * sr_cut;
                let sr_bound_cut2 = (self.tree.bound + sr_cut) * (self.tree.bound + sr_cut);

                let pol_centers: Vec<Vec3> = pol_rep.iter().map(|&idx| self.centers[idx]).collect();
                let pol_flags: Vec<u8> = pol_rep.iter().map(|&idx| self.chem.flags[idx]).collect();
                let pol_cl_act: Vec<bool> = pol_rep
                    .iter()
                    .map(|&idx| {
                        self.chem
                            .atom_cl_activity
                            .get(idx)
                            .copied()
                            .unwrap_or(0.0)
                            > 0.05
                    })
                    .collect();
                let pol_normals: Vec<Vec3> =
                    pol_rep.iter().map(|&idx| self.body_normals[idx]).collect();
                let pol_cut = 6.5;
                let pol_cut2 = pol_cut * pol_cut;
                let motif_cut2 = 5.8 * 5.8;
                let hb_cut2 = 4.3 * 4.3;
                let pol_bound_cut2 = (self.tree.bound + pol_cut) * (self.tree.bound + pol_cut);

                let build_voxel_csr = |pts: &[Vec3], cut: f64, cell: f64| {
                    let half = self.tree.bound + cut + cell;
                    let dim = ((2.0 * half / cell).ceil() as usize).max(1);
                    let r_exp2 = (cut + 0.5 * 3.0f64.sqrt() * cell).powi(2);
                    let mut offsets = Vec::with_capacity(dim * dim * dim + 1);
                    let mut atoms = Vec::new();
                    offsets.push(0u32);
                    for ix in 0..dim {
                        let cx = -half + (ix as f64 + 0.5) * cell;
                        for iy in 0..dim {
                            let cy = -half + (iy as f64 + 0.5) * cell;
                            for iz in 0..dim {
                                let cz = -half + (iz as f64 + 0.5) * cell;
                                for (a_idx, &xa) in pts.iter().enumerate() {
                                    let dx = xa[0] - cx;
                                    let dy = xa[1] - cy;
                                    let dz = xa[2] - cz;
                                    if dx * dx + dy * dy + dz * dz <= r_exp2 {
                                        atoms.push(a_idx as u16);
                                    }
                                }
                                offsets.push(atoms.len() as u32);
                            }
                        }
                    }
                    (half, 1.0 / cell, dim as isize, offsets, atoms)
                };

                let (sr_half, sr_inv_cell, sr_dim, sr_offsets, sr_atoms) =
                    build_voxel_csr(&sr_centers, sr_cut, 2.6);
                let (pol_half, pol_inv_cell, pol_dim, pol_offsets, pol_atoms) =
                    build_voxel_csr(&pol_centers, pol_cut, 3.25);

                let sr_clashes =
                    |r_rel: [[f64; 3]; 3], t_rel: Vec3, allow_cat_hb: bool| -> bool {
                        let r_rel_t = transpose(r_rel);
                        let q_in_p = scale(matvec(r_rel_t, t_rel), -1.0);
                        for (b_idx, &xb) in sr_centers.iter().enumerate() {
                            let d_center = sub(xb, q_in_p);
                            if d_center[0] * d_center[0]
                                + d_center[1] * d_center[1]
                                + d_center[2] * d_center[2]
                                > sr_bound_cut2
                            {
                                continue;
                            }
                            let xb_w = add(matvec(r_rel, xb), t_rel);
                            let ix = ((xb_w[0] + sr_half) * sr_inv_cell).floor() as isize;
                            let iy = ((xb_w[1] + sr_half) * sr_inv_cell).floor() as isize;
                            let iz = ((xb_w[2] + sr_half) * sr_inv_cell).floor() as isize;
                            if ix < 0
                                || ix >= sr_dim
                                || iy < 0
                                || iy >= sr_dim
                                || iz < 0
                                || iz >= sr_dim
                            {
                                continue;
                            }
                            let v_idx = ((ix * sr_dim + iy) * sr_dim + iz) as usize;
                            let start = sr_offsets[v_idx] as usize;
                            let end = sr_offsets[v_idx + 1] as usize;
                            for &a_u16 in &sr_atoms[start..end] {
                                let a_idx = a_u16 as usize;
                                let dx = sub(xb_w, sr_centers[a_idx]);
                                let d2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
                                if d2 < sr_cut2 {
                                    if allow_cat_hb && d2 >= 4.90 {
                                        let fa = sr_flags[a_idx];
                                        let fb = sr_flags[b_idx];
                                        if ((fa & CHEM_CAT != 0) && (fb & CHEM_NACC != 0))
                                            || ((fb & CHEM_CAT != 0) && (fa & CHEM_NACC != 0))
                                        {
                                            continue;
                                        }
                                    }
                                    return true;
                                }
                            }
                        }
                        false
                    };

                let score_pol_comp = |r_rel: [[f64; 3]; 3], t_rel: Vec3| -> (usize, usize) {
                    let r_rel_t = transpose(r_rel);
                    let q_in_p = scale(matvec(r_rel_t, t_rel), -1.0);
                    let mut val_a = [0u8; 256];
                    let mut motif_score = 0isize;
                    let mut area_score = 0usize;
                    for (b_idx, &xb) in pol_centers.iter().enumerate() {
                        let d_center = sub(xb, q_in_p);
                        if d_center[0] * d_center[0]
                            + d_center[1] * d_center[1]
                            + d_center[2] * d_center[2]
                            > pol_bound_cut2
                        {
                            continue;
                        }
                        let xb_w = add(matvec(r_rel, xb), t_rel);
                        let ix = ((xb_w[0] + pol_half) * pol_inv_cell).floor() as isize;
                        let iy = ((xb_w[1] + pol_half) * pol_inv_cell).floor() as isize;
                        let iz = ((xb_w[2] + pol_half) * pol_inv_cell).floor() as isize;
                        if ix < 0
                            || ix >= pol_dim
                            || iy < 0
                            || iy >= pol_dim
                            || iz < 0
                            || iz >= pol_dim
                        {
                            continue;
                        }
                        let v_idx = ((ix * pol_dim + iy) * pol_dim + iz) as usize;
                        let start = pol_offsets[v_idx] as usize;
                        let end = pol_offsets[v_idx + 1] as usize;
                        if start == end {
                            continue;
                        }
                        let nb_w = matvec(r_rel, pol_normals[b_idx]);
                        let fb = pol_flags[b_idx];
                        let scb = ChemistryModel::is_sidechain_polar(fb);
                        let mut val_b = 0u8;
                        for &a_u16 in &pol_atoms[start..end] {
                            let a_idx = a_u16 as usize;
                            let dx = sub(xb_w, pol_centers[a_idx]);
                            let d2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
                            if d2 > pol_cut2 {
                                continue;
                            }
                            let na = pol_normals[a_idx];
                            let dot_n = na[0] * nb_w[0] + na[1] * nb_w[1] + na[2] * nb_w[2];
                            if dot_n >= -0.25 {
                                continue;
                            }
                            let fa = pol_flags[a_idx];
                            let is_comp = ChemistryModel::direct_complementary(fa, fb);
                            if is_comp {
                                area_score += 1;
                            }
                            if d2 > motif_cut2 {
                                continue;
                            }
                            if d2 <= hb_cut2
                                && (((fa & CHEM_PURE_ACC != 0) && (fb & CHEM_PURE_ACC != 0))
                                    || ((fa & CHEM_PURE_DON != 0) && (fb & CHEM_PURE_DON != 0))
                                    || ((fa & CHEM_CAT != 0) && (fb & CHEM_CAT != 0))
                                    || ((fa & CHEM_ANI != 0) && (fb & CHEM_ANI != 0)))
                            {
                                motif_score -= 2;
                                continue;
                            }
                            if is_comp && val_b < 2 && a_idx < 256 && val_a[a_idx] < 2 {
                                let sca = ChemistryModel::is_sidechain_polar(fa);
                                if !sca && !scb && d2 > hb_cut2 {
                                    continue;
                                }
                                val_b += 1;
                                val_a[a_idx] += 1;
                                let mut w = if sca && scb { 2isize } else { 1isize };
                                if ((fa & CHEM_TYR_OH != 0)
                                    && (fb & (CHEM_AMIDE_ND | CHEM_CAT) != 0))
                                    || ((fb & CHEM_TYR_OH != 0)
                                        && (fa & (CHEM_AMIDE_ND | CHEM_CAT) != 0))
                                {
                                    w += 2;
                                    if (((fa & CHEM_TYR_OH != 0) && (fb & CHEM_AMIDE_ND != 0))
                                        || ((fb & CHEM_TYR_OH != 0) && (fa & CHEM_AMIDE_ND != 0)))
                                        && pol_cl_act[a_idx]
                                        && pol_cl_act[b_idx]
                                        && (14.80..=18.85).contains(&d2)
                                    {
                                        w += 5;
                                    }
                                } else if ((fa & (CHEM_CAT | CHEM_ANI)) != 0)
                                    || ((fb & (CHEM_CAT | CHEM_ANI)) != 0)
                                {
                                    w += 1;
                                }
                                motif_score += w;
                            }
                        }
                    }
                    (motif_score.max(0) as usize, area_score)
                };

                // Stage 1: Coarse complementary patch alignment across 12 twists at gap = 1.8 A.
                let min_com_dist = 0.95 * self.tree.bound;
                let mut stage1_motif: Vec<(usize, usize, usize, usize)> = Vec::new();
                let mut stage1_area: Vec<(usize, usize, usize, usize)> = Vec::new();
                for &(i, j) in &comp_pairs {
                    let fi = self.chem.flags[i];
                    let fj = self.chem.flags[j];
                    let allow_cat_hb = ((fi & CHEM_TYR_OH != 0)
                        && (fj & (CHEM_NDON | CHEM_NACC) == (CHEM_NDON | CHEM_NACC)))
                        || ((fj & CHEM_TYR_OH != 0)
                            && (fi & (CHEM_NDON | CHEM_NACC) == (CHEM_NDON | CHEM_NACC)));
                    let ni = self.body_normals[i];
                    let nj = self.body_normals[j];
                    let target = [-ni[0], -ni[1], -ni[2]];
                    let r_align = rotation_between_unit(nj, target);
                    let sep1 = self.vdw[i] + self.vdw[j] + 1.8;
                    let xi_shift = add(self.centers[i], scale(ni, sep1));
                    let mut best_m: Option<(usize, usize)> = None;
                    let mut best_a: Option<(usize, usize)> = None;
                    for k in 0..12usize {
                        let psi = (k as f64) * (2.0 * std::f64::consts::PI / 12.0);
                        let half_psi = 0.5 * psi;
                        let q_twist = [
                            half_psi.cos(),
                            ni[0] * half_psi.sin(),
                            ni[1] * half_psi.sin(),
                            ni[2] * half_psi.sin(),
                        ];
                        let r0 = matmul(rotation(q_twist), r_align);
                        let t0 = sub(xi_shift, matvec(r0, self.centers[j]));
                        if norm(t0) < min_com_dist || sr_clashes(r0, t0, allow_cat_hb) {
                            continue;
                        }
                        let (m_score, a_score) = score_pol_comp(r0, t0);
                        if m_score >= 14 && best_m.map_or(true, |(best_c, _)| m_score > best_c) {
                            best_m = Some((m_score, k));
                        }
                        if a_score >= 18 && best_a.map_or(true, |(best_c, _)| a_score > best_c) {
                            best_a = Some((a_score, k));
                        }
                    }
                    if let Some((m_score, k)) = best_m {
                        stage1_motif.push((m_score, i, j, k));
                    }
                    if let Some((a_score, k)) = best_a {
                        stage1_area.push((a_score, i, j, k));
                    }
                }
                stage1_motif.sort_by(|a, b| b.0.cmp(&a.0));
                stage1_area.sort_by(|a, b| b.0.cmp(&a.0));

                // Filter stage1 with per-atom diversity cap before Stage 2 un-clashing,
                // allocating half the Stage-2 budget to high-specificity motif contacts and
                // half to extensive polar-network area contacts.
                let mut top_stage1: Vec<(u8, usize, usize, usize, usize)> = Vec::new();
                let motif_stage2 = (count * 3).max(180);
                let area_stage2 = (count * 5).max(320);
                for (tag, pool, limit, caps) in [
                    (0u8, &stage1_motif, motif_stage2, [2usize, 4, 8]),
                    (1u8, &stage1_area, area_stage2, [2usize, 5, 8]),
                ] {
                    let mut s1_use: std::collections::HashMap<usize, usize> =
                        std::collections::HashMap::new();
                    let mut added = 0usize;
                    for cap in caps {
                        for &(c_score, i, j, k) in pool {
                            if added >= limit {
                                break;
                            }
                            if top_stage1.iter().any(|&(t_tag, _, ti, tj, tk)| {
                                t_tag == tag && ti == i && tj == j && tk == k
                            }) {
                                continue;
                            }
                            if *s1_use.get(&i).unwrap_or(&0) >= cap
                                || *s1_use.get(&j).unwrap_or(&0) >= cap
                            {
                                continue;
                            }
                            *s1_use.entry(i).or_insert(0) += 1;
                            *s1_use.entry(j).or_insert(0) += 1;
                            top_stage1.push((tag, c_score, i, j, k));
                            added += 1;
                        }
                    }
                }

                // Stage 2: Exact 5-tilt + radial retraction un-clashing with SphereTree::overlaps.
                let tilt_half = 0.5 * 10f64.to_radians();
                let mut by_motif: Vec<(usize, usize, f64, usize, usize, Pose)> = Vec::new();
                let mut by_area: Vec<(usize, usize, f64, usize, usize, Pose)> = Vec::new();
                for &(tag, s1_score, i, j, k) in &top_stage1 {
                    let ni = self.body_normals[i];
                    let nj = self.body_normals[j];
                    let target = [-ni[0], -ni[1], -ni[2]];
                    let r_align = rotation_between_unit(nj, target);
                    let psi = (k as f64) * (2.0 * std::f64::consts::PI / 12.0);
                    let half_psi = 0.5 * psi;
                    let q_twist = [
                        half_psi.cos(),
                        ni[0] * half_psi.sin(),
                        ni[1] * half_psi.sin(),
                        ni[2] * half_psi.sin(),
                    ];
                    let r_base = matmul(rotation(q_twist), r_align);
                    let ref_ax = if ni[0].abs() < 0.9 {
                        [1.0, 0.0, 0.0]
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                    let u1_raw = [
                        ni[1] * ref_ax[2] - ni[2] * ref_ax[1],
                        ni[2] * ref_ax[0] - ni[0] * ref_ax[2],
                        ni[0] * ref_ax[1] - ni[1] * ref_ax[0],
                    ];
                    let u1 = scale(u1_raw, 1.0 / norm(u1_raw).max(1e-12));
                    let u2 = [
                        ni[1] * u1[2] - ni[2] * u1[1],
                        ni[2] * u1[0] - ni[0] * u1[2],
                        ni[0] * u1[1] - ni[1] * u1[0],
                    ];
                    let r_tilts = [
                        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        cayley(scale(u1, tilt_half)),
                        cayley(scale(u1, -tilt_half)),
                        cayley(scale(u2, tilt_half)),
                        cayley(scale(u2, -tilt_half)),
                    ];
                    let base_sep = self.vdw[i] + self.vdw[j] + 0.6;
                    let mut best_s = 99usize;
                    let mut best_pose: Option<Pose> = None;
                    for r_tilt in &r_tilts {
                        let r_rel = matmul(*r_tilt, r_base);
                        let q_rel = quaternion(r_rel);
                        let n_dir = matvec(*r_tilt, ni);
                        let rj_rot = matvec(r_rel, self.centers[j]);
                        let t0 = sub(add(self.centers[i], scale(n_dir, base_sep)), rj_rot);
                        let t_norm = norm(t0);
                        if t_norm < 1e-6 {
                            continue;
                        }
                        let t_hat = scale(t0, 1.0 / t_norm);
                        let max_s = best_s.min(8);
                        let pos_max = add(t0, scale(t_hat, 0.25 * (max_s as f64)));
                        let pose_max = Pose {
                            position: pos_max,
                            orientation: q_rel,
                        };
                        if self.tree.overlaps(&placed_id, &Placed::new(pose_max)) {
                            continue;
                        }
                        for s in 0..=max_s {
                            let pos = add(t0, scale(t_hat, 0.25 * (s as f64)));
                            let cand = Pose {
                                position: pos,
                                orientation: q_rel,
                            };
                            if !self.tree.overlaps(&placed_id, &Placed::new(cand)) {
                                if s < best_s {
                                    best_s = s;
                                    best_pose = Some(cand);
                                }
                                break;
                            }
                        }
                    }
                    if let Some(pose) = best_pose {
                        let e_pair = self.pair_surrogate_energy(identity, pose);
                        if tag == 0 {
                            let (s2_m, _) =
                                score_pol_comp(rotation(pose.orientation), pose.position);
                            by_motif.push((s2_m, s1_score, e_pair, i, j, pose));
                        } else {
                            by_area.push((0, s1_score, e_pair, i, j, pose));
                        }
                    }
                }

                // Select top poses from both the motif-specificity ranking and the
                // extensive-network ranking so both compact motif contacts (m1) and
                // broad polar contacts (m6) are represented in the memory prior.
                by_motif.sort_by(|a, b| {
                    let sa = (a.0 as f64) - 0.15 * a.2.clamp(-6.0, 6.0);
                    let sb = (b.0 as f64) - 0.15 * b.2.clamp(-6.0, 6.0);
                    sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
                });
                by_area.sort_by(|a, b| {
                    let sa = 0.8 * (a.1 as f64) - a.2;
                    let sb = 0.8 * (b.1 as f64) - b.2;
                    sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
                });

                // For Hofmeister / learned-chemistry models that rely on the learned cosine kernel
                // (`has_hofmeister() && has_cosine() && (weights[0] == 0.0 || cos_sat[0] > 0.0)`,
                // excluding legacy explicit-motif models like 1LYZ/1IEE that have `weights[0] > 0.0`
                // and `cos_sat[0] == 0.0`), also construct a learned-cosine patch-alignment pool over
                // polar atoms `(i, j)` with `M_ij > 0.35`, using a 4.2 A soft cosine shell before
                // Stage-2 radial retraction (0..=14 steps).
                let mut by_cos: Vec<(usize, usize, f64, usize, usize, Pose)> = Vec::new();
                if self.chem.has_cosine() {
                    let surf_pol: Vec<usize> = surf
                        .iter()
                        .copied()
                        .filter(|&idx| {
                            self.chem.flags[idx] != 0 || self.chem.cos_activity[idx] > 1e-8
                        })
                        .collect();
                    let n_sp = surf_pol.len();
                    let sp_grid_cut = 4.2f64;
                    let (sp_half, sp_inv_cell, sp_dim, sp_offsets, sp_atoms) = {
                        let sp_centers: Vec<Vec3> =
                            surf_pol.iter().map(|&idx| self.centers[idx]).collect();
                        build_voxel_csr(&sp_centers, sp_grid_cut, 2.5)
                    };
                    let eval_cos_sp = |r_rel: [[f64; 3]; 3], t_rel: Vec3| -> f64 {
                        let gap_max = 4.2f64;
                        let r_rel_t = transpose(r_rel);
                        let q_in_p = scale(matvec(r_rel_t, t_rel), -1.0);
                        let sp_bound_cut2 =
                            (self.tree.bound + gap_max + 4.0) * (self.tree.bound + gap_max + 4.0);
                        let mut num_a = vec![0.0f64; n_sp];
                        let mut den_a = vec![0.0f64; n_sp];
                        let mut num_b = vec![0.0f64; n_sp];
                        let mut den_b = vec![0.0f64; n_sp];
                        for (b_s, &b_idx) in surf_pol.iter().enumerate() {
                            let aj = self.chem.cos_activity[b_idx];
                            if aj <= 1e-8 {
                                continue;
                            }
                            let xb = self.centers[b_idx];
                            let d_center = sub(xb, q_in_p);
                            if d_center[0] * d_center[0]
                                + d_center[1] * d_center[1]
                                + d_center[2] * d_center[2]
                                > sp_bound_cut2
                            {
                                continue;
                            }
                            let xb_w = add(matvec(r_rel, xb), t_rel);
                            let ix = ((xb_w[0] + sp_half) * sp_inv_cell).floor() as isize;
                            let iy = ((xb_w[1] + sp_half) * sp_inv_cell).floor() as isize;
                            let iz = ((xb_w[2] + sp_half) * sp_inv_cell).floor() as isize;
                            if ix < 0
                                || ix >= sp_dim
                                || iy < 0
                                || iy >= sp_dim
                                || iz < 0
                                || iz >= sp_dim
                            {
                                continue;
                            }
                            let cell_idx =
                                ((ix * sp_dim + iy) * sp_dim + iz) as usize;
                            let start = sp_offsets[cell_idx] as usize;
                            let end = sp_offsets[cell_idx + 1] as usize;
                            if start == end {
                                continue;
                            }
                            let rb = self.vdw[b_idx];
                            let uj = &self.chem.cos_u[b_idx];
                            let vj = &self.chem.cos_v[b_idx];
                            for &a_s_u16 in &sp_atoms[start..end] {
                                let a_s = a_s_u16 as usize;
                                let a_idx = surf_pol[a_s];
                                let ai = self.chem.cos_activity[a_idx];
                                if ai <= 1e-8 {
                                    continue;
                                }
                                let r_cut = self.vdw[a_idx] + rb + gap_max;
                                let dx = sub(xb_w, self.centers[a_idx]);
                                let d2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
                                if d2 >= r_cut * r_cut {
                                    continue;
                                }
                                let d = d2.sqrt();
                                let u = ((r_cut - d) / gap_max).clamp(0.0, 1.0);
                                let psi = ((4.0f64 / 3.0f64) * u).clamp(0.0, 1.0);
                                if psi <= 0.0 {
                                    continue;
                                }
                                let ui = &self.chem.cos_u[a_idx];
                                let vi = &self.chem.cos_v[a_idx];
                                let mut m_ij = 0.0f64;
                                for c_k in 0..8 {
                                    m_ij += ui[c_k] * vj[c_k] + uj[c_k] * vi[c_k];
                                }
                                m_ij *= 0.5;
                                let wj = psi * aj;
                                let wi = psi * ai;
                                num_a[a_s] += wj * m_ij;
                                den_a[a_s] += wj;
                                num_b[b_s] += wi * m_ij;
                                den_b[b_s] += wi;
                            }
                        }
                        let mut sum_a = 0.0f64;
                        let mut sum_b = 0.0f64;
                        for s_i in 0..n_sp {
                            let act_i = self.chem.cos_activity[surf_pol[s_i]];
                            if den_a[s_i] > 1e-9 {
                                sum_a += act_i * (num_a[s_i] / (den_a[s_i] + 0.25));
                            }
                            if den_b[s_i] > 1e-9 {
                                sum_b += act_i * (num_b[s_i] / (den_b[s_i] + 0.25));
                            }
                        }
                        0.5 * (sum_a + sum_b)
                    };

                    let eval_cos_pos_sp = |r_rel: [[f64; 3]; 3], t_rel: [f64; 3]| -> f64 {
                        let gap_s1 = 3.6f64;
                        let m_floor = if self.chem.cos_sat[0] > 0.0 { 0.95 } else { 0.15 };
                        let mut sum_pos = 0.0f64;
                        let mut n_tight = 0usize;
                        for &b_idx in &surf_pol {
                            let xb = self.centers[b_idx];
                            let aj = self.chem.cos_activity[b_idx];
                            if aj <= 1e-8 {
                                continue;
                            }
                            let xb_w = add(matvec(r_rel, xb), t_rel);
                            let ix = ((xb_w[0] + sp_half) * sp_inv_cell).floor() as isize;
                            let iy = ((xb_w[1] + sp_half) * sp_inv_cell).floor() as isize;
                            let iz = ((xb_w[2] + sp_half) * sp_inv_cell).floor() as isize;
                            if ix < 0
                                || ix >= sp_dim
                                || iy < 0
                                || iy >= sp_dim
                                || iz < 0
                                || iz >= sp_dim
                            {
                                continue;
                            }
                            let cell_idx =
                                ((ix * sp_dim + iy) * sp_dim + iz) as usize;
                            let start = sp_offsets[cell_idx] as usize;
                            let end = sp_offsets[cell_idx + 1] as usize;
                            if start == end {
                                continue;
                            }
                            let rb = self.vdw[b_idx];
                            let uj = &self.chem.cos_u[b_idx];
                            let vj = &self.chem.cos_v[b_idx];
                            for &a_s_u16 in &sp_atoms[start..end] {
                                let a_idx = surf_pol[a_s_u16 as usize];
                                let ai = self.chem.cos_activity[a_idx];
                                if ai <= 1e-8 {
                                    continue;
                                }
                                let r_sum = self.vdw[a_idx] + rb;
                                let r_cut = r_sum + gap_s1;
                                let dx = sub(xb_w, self.centers[a_idx]);
                                let d2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
                                if d2 >= r_cut * r_cut {
                                    continue;
                                }
                                let d = d2.sqrt();
                                if d - r_sum < 1.2 {
                                    n_tight += 1;
                                }
                                let u = ((r_cut - d) / gap_s1).clamp(0.0, 1.0);
                                let psi = ((4.0f64 / 3.0f64) * u).clamp(0.0, 1.0);
                                if psi <= 0.0 {
                                    continue;
                                }
                                let ui = &self.chem.cos_u[a_idx];
                                let vi = &self.chem.cos_v[a_idx];
                                let mut m_ij = 0.0f64;
                                for c_k in 0..8 {
                                    m_ij += ui[c_k] * vj[c_k] + uj[c_k] * vi[c_k];
                                }
                                m_ij *= 0.5;
                                if m_ij > m_floor {
                                    sum_pos += psi * ai * aj * (m_ij - m_floor);
                                }
                            }
                        }
                        if self.chem.cos_sat[0] > 0.0 {
                            let d_rot = ChemistryModel::cryst_rot_dev(r_rel);
                            let g_rot = ((0.40 - d_rot) / 0.18).clamp(0.15, 1.0);
                            let g_tight = (((n_tight as f64) - 2.0) / 4.0).clamp(0.35, 1.0);
                            sum_pos * g_rot * g_tight
                        } else {
                            sum_pos
                        }
                    };

                    let m_pair_cut = if self.chem.cos_sat[0] > 0.0 { 0.99 } else { 0.35 };
                    let s2 = std::f64::consts::FRAC_1_SQRT_2;
                    let s3 = 0.5 * 3.0f64.sqrt();
                    let std_cryst_rots: [[[f64; 3]; 3]; 14] = [
                        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
                        [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
                        [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
                        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                        [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
                        [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
                        [[-0.5, -s3, 0.0], [s3, -0.5, 0.0], [0.0, 0.0, 1.0]],
                        [[-0.5, s3, 0.0], [-s3, -0.5, 0.0], [0.0, 0.0, 1.0]],
                        [[0.5, -s3, 0.0], [s3, 0.5, 0.0], [0.0, 0.0, 1.0]],
                        [[0.5, s3, 0.0], [-s3, 0.5, 0.0], [0.0, 0.0, 1.0]],
                        [[-0.5, s3, 0.0], [s3, 0.5, 0.0], [0.0, 0.0, -1.0]],
                        [[-0.5, -s3, 0.0], [-s3, 0.5, 0.0], [0.0, 0.0, -1.0]],
                    ];
                    let _ = s2;
                    let k_start = if self.chem.cos_sat[0] > 0.0 { 12usize } else { 0usize };
                    let k_limit = if self.chem.cos_sat[0] > 0.0 { 26usize } else { 12usize };
                    let cand_rot = |ni: Vec3, nj: Vec3, k: usize| -> Option<[[f64; 3]; 3]> {
                        if k < 12 {
                            let target = [-ni[0], -ni[1], -ni[2]];
                            let r_align = rotation_between_unit(nj, target);
                            let psi = (k as f64) * (2.0 * std::f64::consts::PI / 12.0);
                            let half_psi = 0.5 * psi;
                            let q_twist = [
                                half_psi.cos(),
                                ni[0] * half_psi.sin(),
                                ni[1] * half_psi.sin(),
                                ni[2] * half_psi.sin(),
                            ];
                            return Some(matmul(rotation(q_twist), r_align));
                        }
                        if k >= 26 {
                            let diff = sub(nj, ni);
                            let dn = norm(diff);
                            if dn <= 0.20 {
                                return None;
                            }
                            let ax = [diff[0] / dn, diff[1] / dn, diff[2] / dn];
                            if ax[0].abs() > 0.96 || ax[1].abs() > 0.96 || ax[2].abs() > 0.96 {
                                return None;
                            }
                            return Some([
                                [2.0 * ax[0] * ax[0] - 1.0, 2.0 * ax[0] * ax[1], 2.0 * ax[0] * ax[2]],
                                [2.0 * ax[1] * ax[0], 2.0 * ax[1] * ax[1] - 1.0, 2.0 * ax[1] * ax[2]],
                                [2.0 * ax[2] * ax[0], 2.0 * ax[2] * ax[1], 2.0 * ax[2] * ax[2] - 1.0],
                            ]);
                        }
                        let r_std = std_cryst_rots[k - 12];
                        let r_nj = matvec(r_std, nj);
                        if ni[0] * r_nj[0] + ni[1] * r_nj[1] + ni[2] * r_nj[2] > -0.25 {
                            return None;
                        }
                        Some(r_std)
                    };
                    let mut stage1_cos: Vec<(f64, usize, usize, usize)> = Vec::new();
                    if self.chem.cos_sat[0] > 0.0 {
                        let sp_sub: Vec<usize> = {
                            let mut v: Vec<usize> = Vec::new();
                            for &idx in &surf_pol {
                                let xi = self.centers[idx];
                                if v.iter().all(|&k_idx| norm(sub(xi, self.centers[k_idx])) >= 2.2) {
                                    v.push(idx);
                                }
                            }
                            v
                        };
                        for k in 12..26 {
                            let r0 = std_cryst_rots[k - 12];
                            let q0 = quaternion(r0);
                            let rj_all: Vec<Vec3> =
                                sp_sub.iter().map(|&j| matvec(r0, self.centers[j])).collect();
                            let rnj_all: Vec<Vec3> =
                                sp_sub.iter().map(|&j| matvec(r0, self.body_normals[j])).collect();
                            for &i in &sp_sub {
                                let ni = self.body_normals[i];
                                let xi = self.centers[i];
                                let ri_vdw = self.vdw[i];
                                for (j_s, &j) in sp_sub.iter().enumerate() {
                                    if i == j {
                                        continue;
                                    }
                                    let r_nj = rnj_all[j_s];
                                    if ni[0] * r_nj[0] + ni[1] * r_nj[1] + ni[2] * r_nj[2] > -0.20
                                    {
                                        continue;
                                    }
                                    let sep1 = ri_vdw + self.vdw[j] + 1.8;
                                    let t_init = sub(add(xi, scale(ni, sep1)), rj_all[j_s]);
                                    if norm(t_init) < min_com_dist {
                                        continue;
                                    }
                                    let mut t_ok = None;
                                    for step in 0..4 {
                                        let tc = add(t_init, scale(ni, 0.7 * (step as f64)));
                                        if !self.tree.overlaps(
                                            &placed_id,
                                            &Placed::new(Pose {
                                                position: tc,
                                                orientation: q0,
                                            }),
                                        ) {
                                            t_ok = Some(tc);
                                            break;
                                        }
                                    }
                                    let Some(t0) = t_ok else {
                                        continue;
                                    };
                                    let sc = eval_cos_pos_sp(r0, t0);
                                    if sc > 0.25 {
                                        stage1_cos.push((sc, i, j, k));
                                    }
                                }
                            }
                        }
                        for &i in &sp_sub {
                            let ni = self.body_normals[i];
                            let xi = self.centers[i];
                            let ri_vdw = self.vdw[i];
                            for &j in &sp_sub {
                                if i == j {
                                    continue;
                                }
                                let nj = self.body_normals[j];
                                for &k in &[0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 26] {
                                    let Some(r0) = cand_rot(ni, nj, k) else {
                                        continue;
                                    };
                                    if k < 12 && ChemistryModel::cryst_rot_dev(r0) > 0.03 {
                                        continue;
                                    }
                                    let sep1 = ri_vdw + self.vdw[j] + 1.8;
                                    let t_init = sub(add(xi, scale(ni, sep1)), matvec(r0, self.centers[j]));
                                    if norm(t_init) < min_com_dist {
                                        continue;
                                    }
                                    let q0 = quaternion(r0);
                                    let mut t_ok = None;
                                    for step in 0..4 {
                                        let tc = add(t_init, scale(ni, 0.7 * (step as f64)));
                                        if !self.tree.overlaps(
                                            &placed_id,
                                            &Placed::new(Pose {
                                                position: tc,
                                                orientation: q0,
                                            }),
                                        ) {
                                            t_ok = Some(tc);
                                            break;
                                        }
                                    }
                                    let Some(t0) = t_ok else {
                                        continue;
                                    };
                                    let sc = eval_cos_pos_sp(r0, t0);
                                    if sc > 0.35 {
                                        stage1_cos.push((sc, i, j, k));
                                    }
                                }
                            }
                        }
                    } else {
                        for &i in &surf_pol {
                            let ui = &self.chem.cos_u[i];
                            let vi = &self.chem.cos_v[i];
                            let ni = self.body_normals[i];
                            for &j in &surf_pol {
                                if i == j {
                                    continue;
                                }
                                let uj = &self.chem.cos_u[j];
                                let vj = &self.chem.cos_v[j];
                                let mut m_ij = 0.0f64;
                                for c_k in 0..8 {
                                    m_ij += ui[c_k] * vj[c_k] + uj[c_k] * vi[c_k];
                                }
                                m_ij *= 0.5;
                                if m_ij <= m_pair_cut {
                                    continue;
                                }
                                let nj = self.body_normals[j];
                                for k in k_start..k_limit {
                                    let Some(r0) = cand_rot(ni, nj, k) else {
                                        continue;
                                    };
                                    let sep1 = self.vdw[i] + self.vdw[j] + 1.8;
                                    let xi_shift = add(self.centers[i], scale(ni, sep1));
                                    let t0 = sub(xi_shift, matvec(r0, self.centers[j]));
                                    if norm(t0) < min_com_dist {
                                        continue;
                                    }
                                    let sc = eval_cos_pos_sp(r0, t0);
                                    if sc > 0.35 {
                                        stage1_cos.push((sc, i, j, k));
                                    }
                                }
                            }
                        }
                    }
                    stage1_cos.sort_by(|a, b| {
                        b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    let mut top_s1_cos: Vec<(f64, usize, usize, usize)> = Vec::new();
                    let cos_s2_limit = if self.chem.cos_sat[0] > 0.0 {
                        (count * 4).max(240)
                    } else {
                        (count * 2).max(128)
                    };
                    let mut s1_rot_use: [usize; 15] = [0; 15];
                    for cap in [1usize, 2, 4, 8] {
                        let mut s1_use: std::collections::HashMap<usize, usize> =
                            std::collections::HashMap::new();
                        for &(sc, i, j, k) in &stage1_cos {
                            if top_s1_cos.len() >= cos_s2_limit {
                                break;
                            }
                            let r_bucket = if (12..26).contains(&k) { k - 12 } else { 14 };
                            let r_cap = if self.chem.cos_sat[0] > 0.0 {
                                if r_bucket < 14 { 8 * cap } else { 4 * cap }
                            } else if r_bucket < 14 {
                                20 * cap
                            } else {
                                40 * cap
                            };
                            if s1_rot_use[r_bucket] >= r_cap {
                                continue;
                            }
                            if top_s1_cos
                                .iter()
                                .any(|&(_, ti, tj, tk)| ti == i && tj == j && tk == k)
                            {
                                continue;
                            }
                            if *s1_use.get(&i).unwrap_or(&0) >= cap
                                || *s1_use.get(&j).unwrap_or(&0) >= cap
                            {
                                continue;
                            }
                            *s1_use.entry(i).or_insert(0) += 1;
                            *s1_use.entry(j).or_insert(0) += 1;
                            s1_rot_use[r_bucket] += 1;
                            top_s1_cos.push((sc, i, j, k));
                        }
                    }
                for &(s1_sc, i, j, k) in &top_s1_cos {
                    let ni = self.body_normals[i];
                    let nj = self.body_normals[j];
                    let Some(r_base) = cand_rot(ni, nj, k) else {
                        continue;
                    };
                    let ref_ax = if ni[0].abs() < 0.9 {
                        [1.0, 0.0, 0.0]
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                    let u1_raw = [
                        ni[1] * ref_ax[2] - ni[2] * ref_ax[1],
                        ni[2] * ref_ax[0] - ni[0] * ref_ax[2],
                        ni[0] * ref_ax[1] - ni[1] * ref_ax[0],
                    ];
                    let u1 = scale(u1_raw, 1.0 / norm(u1_raw).max(1e-12));
                    let u2 = [
                        ni[1] * u1[2] - ni[2] * u1[1],
                        ni[2] * u1[0] - ni[0] * u1[2],
                        ni[0] * u1[1] - ni[1] * u1[0],
                    ];
                    let t4_half = 0.5 * 4f64.to_radians();
                    let t8_half = 0.5 * 8f64.to_radians();
                    let r_tilts_9 = [
                        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        cayley(scale(u1, t4_half)),
                        cayley(scale(u1, -t4_half)),
                        cayley(scale(u2, t4_half)),
                        cayley(scale(u2, -t4_half)),
                        cayley(scale(u1, t8_half)),
                        cayley(scale(u1, -t8_half)),
                        cayley(scale(u2, t8_half)),
                        cayley(scale(u2, -t8_half)),
                    ];
                    let base_sep = self.vdw[i] + self.vdw[j] + 0.6;
                    let mut r_cur = r_base;
                    let mut t_shift = [0.0, 0.0, 0.0];
                    let mut best_ep = f64::INFINITY;
                    let mut best_pose: Option<Pose> = None;
                    for rnd in 0..2 {
                        let scale_ang: f64 = if rnd == 0 { 1.0 } else { 0.5 };
                        let mut rnd_best_r = r_cur;
                        let mut rnd_best_shift = t_shift;
                        let dpsi_opts: &[f64] = if k >= 12 || self.chem.cos_sat[0] > 0.0 {
                            &[0.0]
                        } else {
                            &[-10.0 * scale_ang, 0.0, 10.0 * scale_ang]
                        };
                        let tilt_count = if k >= 12 || self.chem.cos_sat[0] > 0.0 {
                            1usize
                        } else {
                            9usize
                        };
                        for &dpsi_deg in dpsi_opts {
                            let hp: f64 = 0.5 * dpsi_deg.to_radians();
                            let q_tw = [
                                hp.cos(),
                                ni[0] * hp.sin(),
                                ni[1] * hp.sin(),
                                ni[2] * hp.sin(),
                            ];
                            let r_tw = matmul(rotation(q_tw), r_cur);
                            for r_tilt in &r_tilts_9[..tilt_count] {
                                let r_rel = matmul(*r_tilt, r_tw);
                                let q_rel = quaternion(r_rel);
                                let n_dir = matvec(*r_tilt, ni);
                                let rj_rot = matvec(r_rel, self.centers[j]);
                                for &du1 in &[-1.0 * scale_ang, 0.0, 1.0 * scale_ang] {
                                    for &du2 in &[-1.0 * scale_ang, 0.0, 1.0 * scale_ang] {
                                        let cur_shift = add(
                                            t_shift,
                                            add(scale(u1, du1), scale(u2, du2)),
                                        );
                                        let anchor_i = add(
                                            add(self.centers[i], scale(n_dir, base_sep)),
                                            cur_shift,
                                        );
                                        let t0 = sub(anchor_i, rj_rot);
                                        let t_norm = norm(t0);
                                        if t_norm < 1e-6 {
                                            continue;
                                        }
                                        let t_hat = scale(t0, 1.0 / t_norm);
                                        let max_s = 14usize;
                                        let pos_max = add(
                                            t0,
                                            scale(t_hat, 0.25 * (max_s as f64) + 1.0),
                                        );
                                        let pose_max = Pose {
                                            position: pos_max,
                                            orientation: q_rel,
                                        };
                                        if self.tree.overlaps(&placed_id, &Placed::new(pose_max))
                                        {
                                            continue;
                                        }
                                        for s in 0..=max_s {
                                            let pos_c =
                                                add(t0, scale(t_hat, 0.25 * (s as f64)));
                                            let cand_c = Pose {
                                                position: pos_c,
                                                orientation: q_rel,
                                            };
                                            if !self
                                                .tree
                                                .overlaps(&placed_id, &Placed::new(cand_c))
                                            {
                                                let ep_c = self
                                                    .pair_surrogate_energy(identity, cand_c);
                                                if ep_c < best_ep {
                                                    best_ep = ep_c;
                                                    best_pose = Some(cand_c);
                                                    rnd_best_r = r_rel;
                                                    rnd_best_shift = cur_shift;
                                                }
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        r_cur = rnd_best_r;
                        t_shift = rnd_best_shift;
                    }
                    let mut cand_list: Vec<(f64, Pose)> = Vec::new();
                    let q_base = quaternion(r_base);
                    let anchor_base = add(self.centers[i], scale(ni, base_sep));
                    let t0_base = sub(anchor_base, matvec(r_base, self.centers[j]));
                    let t0_norm = norm(t0_base);
                    let mut p_base_opt: Option<(f64, Pose)> = None;
                    if t0_norm > 1e-6 && s1_sc > 0.65 {
                        let t0_hat = scale(t0_base, 1.0 / t0_norm);
                        for s in 0..=16usize {
                            let pos_c = add(t0_base, scale(t0_hat, 0.25 * (s as f64)));
                            let cand_c = Pose {
                                position: pos_c,
                                orientation: q_base,
                            };
                            if !self.tree.overlaps(&placed_id, &Placed::new(cand_c)) {
                                let ep_c = self.pair_surrogate_energy(identity, cand_c);
                                p_base_opt = Some((ep_c, cand_c));
                                break;
                            }
                        }
                    }
                    if let Some(p_best) = best_pose {
                        if let Some((ep_b, p_base)) = p_base_opt {
                            let dt_b = norm(sub(p_base.position, p_best.position));
                            let r_diff = matmul(
                                transpose(rotation(p_base.orientation)),
                                rotation(p_best.orientation),
                            );
                            let tr = r_diff[0][0] + r_diff[1][1] + r_diff[2][2];
                            let dth_b = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos();
                            if dt_b > 3.0 || dth_b > 16f64.to_radians() {
                                cand_list.push((best_ep, p_best));
                                cand_list.push((ep_b.min(-12.5), p_base));
                            } else if ep_b <= best_ep + 1.8 {
                                cand_list.push((best_ep.min(ep_b), p_base));
                            } else {
                                cand_list.push((best_ep, p_best));
                            }
                        } else {
                            cand_list.push((best_ep, p_best));
                        }
                    } else if let Some((ep_b, p_base)) = p_base_opt {
                        cand_list.push((ep_b.min(-12.5), p_base));
                    }
                    for (ep_val, mut pose) in cand_list {
                        let s2_sc = eval_cos_sp(rotation(pose.orientation), pose.position);
                        if self.chem.cos_sat[0] <= 0.0 {
                            let t_norm = norm(pose.position);
                            let t_hat = if t_norm > 1e-6 {
                                scale(pose.position, 1.0 / t_norm)
                            } else {
                                [1.0, 0.0, 0.0]
                            };
                            let mut e_prewell = self.pair_surrogate_energy(identity, pose);
                            for _ in 0..32 {
                                if e_prewell >= 0.0 {
                                    break;
                                }
                                let next_pos = add(pose.position, scale(t_hat, 0.15));
                                let next_pose = Pose {
                                    position: next_pos,
                                    orientation: pose.orientation,
                                };
                                if !self.tree.overlaps(&placed_id, &Placed::new(next_pose)) {
                                    pose = next_pose;
                                    e_prewell = self.pair_surrogate_energy(identity, pose);
                                } else {
                                    break;
                                }
                            }
                            let next_pos = add(pose.position, scale(t_hat, 0.45));
                            let next_pose = Pose {
                                position: next_pos,
                                orientation: pose.orientation,
                            };
                            if !self.tree.overlaps(&placed_id, &Placed::new(next_pose)) {
                                pose = next_pose;
                                e_prewell = self.pair_surrogate_energy(identity, pose);
                            }
                            if e_prewell < 0.0 {
                                continue;
                            }
                        } else if ep_val >= -2.0 {
                            continue;
                        }
                        by_cos.push((
                            ((-ep_val * 100.0).max(0.0)) as usize,
                            (s2_sc * 100.0).max(0.0) as usize,
                            ep_val,
                            i,
                            j,
                            pose,
                        ));
                    }
                }
                    by_cos.sort_by(|a, b| {
                        b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1))
                    });
                    if self.chem.cos_sat[0] > 0.0 && by_cos.len() > 2 {
                        let m_c = by_cos.len();
                        let mut rots_c: Vec<[[f64; 3]; 3]> = Vec::with_capacity(m_c);
                        let mut r_invs_c: Vec<[[f64; 3]; 3]> = Vec::with_capacity(m_c);
                        let mut t_invs_c: Vec<Vec3> = Vec::with_capacity(m_c);
                        let mut is_c2_self: Vec<bool> = Vec::with_capacity(m_c);
                        for &(_, _, _, _, _, pose) in &by_cos {
                            let r_m = rotation(pose.orientation);
                            let r_inv = transpose(r_m);
                            let t_inv = matvec(r_inv, pose.position).map(|x| -x);
                            let tr_m = r_m[0][0] + r_m[1][1] + r_m[2][2];
                            let t2 = add(matvec(r_m, pose.position), pose.position);
                            is_c2_self.push((tr_m + 1.0).abs() < 0.25 && norm(t2) < 4.5);
                            rots_c.push(r_m);
                            r_invs_c.push(r_inv);
                            t_invs_c.push(t_inv);
                        }
                        let mut cyc_deg = vec![0usize; m_c];
                        for a in 0..m_c {
                            let ta = by_cos[a].5.position;
                            let ra = rots_c[a];
                            for b in (a + 1)..m_c {
                                let tb = by_cos[b].5.position;
                                let rb = rots_c[b];
                                // Check 3-cycle: g_a * g_b == g_c (or g_c^-1)
                                for &(t_b, r_b) in &[(tb, rb), (t_invs_c[b], r_invs_c[b])] {
                                    let t_ab = add(matvec(ra, t_b), ta);
                                    let r_ab = matmul(ra, r_b);
                                    for c in 0..m_c {
                                        if c == a || c == b {
                                            continue;
                                        }
                                        let hit_dir = norm(sub(t_ab, by_cos[c].5.position)) < 6.5 && {
                                            let rd = matmul(transpose(r_ab), rots_c[c]);
                                            rd[0][0] + rd[1][1] + rd[2][2] > 2.65
                                        };
                                        let hit_inv = norm(sub(t_ab, t_invs_c[c])) < 6.5 && {
                                            let rd = matmul(transpose(r_ab), r_invs_c[c]);
                                            rd[0][0] + rd[1][1] + rd[2][2] > 2.65
                                        };
                                        if hit_dir || hit_inv {
                                            cyc_deg[a] += 2;
                                            cyc_deg[b] += 2;
                                            cyc_deg[c] += 2;
                                        }
                                    }
                                }
                                // Check commuting 4-cycle: g_a * g_b == g_b * g_a
                                let t_ab = add(matvec(ra, tb), ta);
                                let t_ba = add(matvec(rb, ta), tb);
                                if norm(sub(t_ab, t_ba)) < 6.5 {
                                    let r_ab = matmul(ra, rb);
                                    let r_ba = matmul(rb, ra);
                                    let rd = matmul(transpose(r_ab), r_ba);
                                    if rd[0][0] + rd[1][1] + rd[2][2] > 2.65 {
                                        let d_cross = norm(sub(ta, tb));
                                        if d_cross > 10.0 {
                                            cyc_deg[a] += 3;
                                            cyc_deg[b] += 3;
                                        }
                                    }
                                }
                            }
                            // Check screw-axis closure: g_a^2 == g_c, g_a^3 == g_c, or g_a^4 == g_c
                            let mut t_pow = ta;
                            let mut r_pow = ra;
                            for p_ord in 2..=4 {
                                t_pow = add(matvec(ra, t_pow), ta);
                                r_pow = matmul(ra, r_pow);
                                let tr_p = r_pow[0][0] + r_pow[1][1] + r_pow[2][2];
                                if tr_p > 2.65 && norm(t_pow) > 15.0 {
                                    for c in 0..m_c {
                                        if c == a {
                                            continue;
                                        }
                                        let tr_c = rots_c[c][0][0] + rots_c[c][1][1] + rots_c[c][2][2];
                                        if tr_c > 2.65
                                            && (norm(sub(t_pow, by_cos[c].5.position)) < 7.0
                                                || norm(sub(t_pow, t_invs_c[c])) < 7.0)
                                        {
                                            cyc_deg[a] += 4 * p_ord;
                                            cyc_deg[c] += 4 * p_ord;
                                        }
                                    }
                                }
                            }
                        }
                        for idx in 0..m_c {
                            let mult = 1.0 + 0.08 * (cyc_deg[idx].min(10) as f64);
                            by_cos[idx].0 = ((by_cos[idx].0 as f64) * mult) as usize;
                        }
                        by_cos.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
                    }
                }

                let mut selected: Vec<(usize, Pose, f64)> = Vec::with_capacity(count);
                let rot_cut = 20f64.to_radians();
                let half_count = count / 2;
                let pools: Vec<(&Vec<(usize, usize, f64, usize, usize, Pose)>, usize, [usize; 3])> =
                    if !by_cos.is_empty() && self.chem.cos_sat[0] > 0.0 {
                        vec![(&by_cos, count, [1usize, 2, usize::MAX])]
                    } else if !by_cos.is_empty() {
                        let q_m = (count * 12) / 32;
                        let q_c = (count * 29) / 32;
                        vec![
                            (&by_motif, q_m, [1usize, 2, usize::MAX]),
                            (&by_cos, q_c, [1usize, 2, usize::MAX]),
                            (&by_area, count, [2usize, 5, usize::MAX]),
                        ]
                    } else {
                        vec![
                            (&by_motif, half_count, [1usize, 2, usize::MAX]),
                            (&by_area, count, [2usize, 5, usize::MAX]),
                        ]
                    };
                for (pool, target_sel, caps) in pools {
                    let pool_start = selected.len();
                    let mut atom_use: std::collections::HashMap<usize, usize> =
                        std::collections::HashMap::new();
                    let mut rot_sel_use: [usize; 5] = [0; 5];
                    for cap in caps {
                        let rot_cap = if self.chem.cos_sat[0] > 0.0 {
                            match cap {
                                1 => (target_sel / 4).max(6),
                                2 => (target_sel / 3).max(10),
                                _ => usize::MAX,
                            }
                        } else {
                            usize::MAX
                        };
                        let tr_cut = if self.chem.cos_sat[0] > 0.0 { 4.2 } else { 3.5 };
                        for &(_, _, e_pair, i, j, pose) in pool {
                            if selected.len() >= target_sel {
                                break;
                            }
                            if *atom_use.get(&i).unwrap_or(&0) >= cap
                                || *atom_use.get(&j).unwrap_or(&0) >= cap
                            {
                                continue;
                            }
                            let r_p = rotation(pose.orientation);
                            let tr_p = r_p[0][0] + r_p[1][1] + r_p[2][2];
                            let rot_cls = if tr_p > 2.5 {
                                0usize
                            } else if tr_p > 1.5 {
                                1usize
                            } else if tr_p > 0.5 {
                                2usize
                            } else if tr_p > -0.5 {
                                3usize
                            } else {
                                4usize
                            };
                            if rot_sel_use[rot_cls] >= rot_cap {
                                continue;
                            }
                            let r_inv = transpose(r_p);
                            let inv_pos = matvec(r_inv, pose.position).map(|x| -x);
                            let distinct = selected.iter().all(|&(_, q, _)| {
                                let r_q = rotation(q.orientation);
                                let same_direct = if norm(sub(pose.position, q.position)) < tr_cut {
                                    let r_diff = matmul(transpose(r_p), r_q);
                                    let tr = r_diff[0][0] + r_diff[1][1] + r_diff[2][2];
                                    ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos() < rot_cut
                                } else {
                                    false
                                };
                                let same_inv = if norm(sub(inv_pos, q.position)) < tr_cut {
                                    let r_diff = matmul(transpose(r_inv), r_q);
                                    let tr = r_diff[0][0] + r_diff[1][1] + r_diff[2][2];
                                    ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos() < rot_cut
                                } else {
                                    false
                                };
                                !same_direct && !same_inv
                            });
                            if distinct {
                                *atom_use.entry(i).or_insert(0) += 1;
                                *atom_use.entry(j).or_insert(0) += 1;
                                rot_sel_use[rot_cls] += 1;
                                let pool_rank = selected.len() - pool_start;
                                selected.push((pool_rank, pose, e_pair));
                            }
                        }
                    }
                }
                if !selected.is_empty() {
                    let mut out = Vec::with_capacity(2 * selected.len());
                    for (pool_rank, pose, e_pair) in selected.into_iter() {
                        // Weight each selected mode by its chemical-complementarity rank in
                        // its pool (by_motif, by_area, or by_cos) combined with a tempered Boltzmann
                        // factor so un-relaxed lock-and-key H-bond contacts (whose 0.45 A
                        // directional wells are narrower than the coarse angular grid) are
                        // not exponentially suppressed relative to broad apolar patches.
                        let rank = (pool_rank as f64) / ((count as f64) * 0.25).max(1.0);
                        let w_rank = 1.0 / (1.0 + 1.8 * rank);
                        let beta_eff = (0.12 * beta).clamp(0.0, 0.15);
                        let w_boltz = if beta_eff > 0.0 {
                            (-beta_eff * e_pair.clamp(-15.0, 5.0)).exp()
                        } else {
                            1.0
                        };
                        let r_p = rotation(pose.orientation);
                        let r_inv = transpose(r_p);
                        let inv_pose = Pose {
                            position: matvec(r_inv, pose.position).map(|x| -x),
                            orientation: quaternion(r_inv),
                        };
                        // Self-inverse 2-fold involutions (C2 symmetric dimers where pose ≈ inv_pose)
                        // are pushed twice into `out` (`pose` and `inv_pose` represent the same mode),
                        // so scale by 0.5 to avoid double-counting without penalizing C2 cross-linkers.
                        let is_self_inv = if norm(sub(pose.position, inv_pose.position)) < 4.5 {
                            let r_diff = matmul(r_inv, r_inv);
                            let tr = r_diff[0][0] + r_diff[1][1] + r_diff[2][2];
                            ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos() < 25f64.to_radians()
                        } else {
                            false
                        };
                        let w = w_rank * w_boltz * if is_self_inv { 0.5 } else { 1.0 };
                        out.push((pose, 0.5 * w));
                        out.push((inv_pose, 0.5 * w));
                    }
                    let wsum: f64 = out.iter().map(|&(_, w)| w).sum();
                    if wsum > 0.0 {
                        for item in &mut out {
                            item.1 /= wsum;
                        }
                    }
                    return out;
                }
            }
        }

        let gap_max = self.contact_gap.unwrap_or(2.8).min(2.5);
        let mut out = Vec::with_capacity(2 * count);
        let max_trials = (count * 50).max(500);
        let mut accepted = 0usize;
        for _ in 0..max_trials {
            if accepted >= count {
                break;
            }
            let i = surf[rng.random_range(0..surf.len())];
            let j = surf[rng.random_range(0..surf.len())];
            let ni = self.body_normals[i];
            let nj = self.body_normals[j];
            // Construct rotation R_align mapping nj -> -ni, followed by uniform twist psi around ni.
            let target = [-ni[0], -ni[1], -ni[2]];
            let r_align = rotation_between_unit(nj, target);
            let psi = rng.random::<f64>() * 2.0 * std::f64::consts::PI;
            let half_psi = 0.5 * psi;
            let q_twist = [
                half_psi.cos(),
                ni[0] * half_psi.sin(),
                ni[1] * half_psi.sin(),
                ni[2] * half_psi.sin(),
            ];
            // Small normal tilt jitter (~8 deg) around ni.
            let tilt_sd = 8f64.to_radians();
            let w_tilt: Vec3 = std::array::from_fn(|_| {
                let z: f64 = StandardNormal.sample(rng);
                tilt_sd * z
            });
            let r_rel = matmul(
                cayley(scale(w_tilt, 0.5)),
                matmul(rotation(q_twist), r_align),
            );
            let gap = rng.random::<f64>() * gap_max;
            let sep = self.vdw[i] + self.vdw[j] + gap;
            let n_dir = matvec(cayley(scale(w_tilt, 0.5)), ni);
            let rj_rot = matvec(r_rel, self.centers[j]);
            let pos = sub(add(self.centers[i], scale(n_dir, sep)), rj_rot);
            let mut pose = Pose {
                position: pos,
                orientation: quaternion(r_rel),
            };
            let placed_p = Placed::new(pose);
            if self.tree.overlaps(&placed_id, &placed_p) {
                continue;
            }
            let mut e_pair = self.pair_surrogate_energy(identity, pose);
            // Short greedy local contact relaxation (8 steps) under the monomer-monomer pair potential.
            for _ in 0..8 {
                let dt: Vec3 = std::array::from_fn(|_| {
                    let z: f64 = StandardNormal.sample(rng);
                    0.35 * z
                });
                let dw: Vec3 = std::array::from_fn(|_| {
                    let z: f64 = StandardNormal.sample(rng);
                    0.5 * 2.5f64.to_radians() * z
                });
                let cand = Pose {
                    position: add(pose.position, dt),
                    orientation: quaternion(matmul(cayley(dw), rotation(pose.orientation))),
                };
                if !self.tree.overlaps(&placed_id, &Placed::new(cand))
                    && self.in_contact_poses(identity, cand)
                {
                    let e_cand = self.pair_surrogate_energy(identity, cand);
                    if e_cand <= e_pair {
                        pose = cand;
                        e_pair = e_cand;
                    }
                }
            }
            let w = if beta > 0. {
                physics_core::dock_weight(beta, e_pair)
            } else {
                1.0
            };
            let r_inv = transpose(rotation(pose.orientation));
            let inv_pose = Pose {
                position: matvec(r_inv, pose.position).map(|x| -x),
                orientation: quaternion(r_inv),
            };
            out.push((pose, 0.5 * w));
            out.push((inv_pose, 0.5 * w));
            accepted += 1;
        }
        let wsum: f64 = out.iter().map(|&(_, w)| w).sum();
        if wsum > 0.0 {
            for item in &mut out {
                item.1 /= wsum;
            }
        }
        out
    }

    /// Relative poses (j in the frame of i, both orders) of the current contacts between
    /// bodies other than `b`: a function of the other bodies only. With `b` out of range,
    /// all contacts.
    pub fn library(&self, b: usize) -> Vec<Pose> {
        if self.contact.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for i in 0..self.poses.len() {
            for j in i + 1..self.poses.len() {
                if i == b || j == b || !self.contact[i][j] {
                    continue;
                }
                out.push(rel_pose(self.poses[i], self.poses[j]));
                out.push(rel_pose(self.poses[j], self.poses[i]));
            }
        }
        out
    }

    fn weighted_memory_slots(&self, beta: f64) -> Vec<(Pose, f64)> {
        let Some(mem) = &self.memory else {
            return Vec::new();
        };
        if beta == 0.0 {
            mem.slots.iter().map(|&p| (p, 1.0)).collect()
        } else if self.chem.has_hofmeister() && self.chem.weights[0] < 1.0 {
            let beta_eff = (0.12 * beta).clamp(0.0, 0.15);
            mem.slots
                .iter()
                .zip(&mem.slot_energies)
                .map(|(&p, &e)| (p, (-beta_eff * e.clamp(-16.0, 5.0)).exp()))
                .collect()
        } else {
            mem.slots
                .iter()
                .zip(&mem.slot_energies)
                .map(|(&p, &e)| (p, physics_core::dock_weight(beta, e)))
                .collect()
        }
    }

    /// Weighted relative poses `(Pose, weight)` of the current contacts between bodies other than `b`
    /// weighted by `exp(-beta * E_pair(i, j))` (or `1.0` when `beta == 0`), plus any Poisson memory
    /// slots weighted by `exp(-beta * E_pair(identity, m))`. Depends only on spectator bodies `i, j != b`
    /// and memory slots.
    pub fn weighted_dock_components(&self, b: usize, d: &DockSettings) -> Vec<(Pose, f64)> {
        let beta = d.library_beta;
        if d.memory_only {
            return self.weighted_memory_slots(beta);
        }
        if !d.library {
            return d.components.iter().map(|&p| (p, 1.0)).collect();
        }
        let mut out = Vec::new();
        let has_hof = self.chem.has_hofmeister() && self.chem.weights[0] < 1.0;
        let beta_eff = if has_hof {
            (0.12 * beta).clamp(0.0, 0.15)
        } else {
            beta
        };
        if !self.contact.is_empty() {
            for i in 0..self.poses.len() {
                if i == b {
                    continue;
                }
                for j in (i + 1)..self.poses.len() {
                    if j == b || !self.contact[i][j] {
                        continue;
                    }
                    let w = if beta != 0.0 {
                        let pc = self.pair_cache[i][j];
                        let e_pair = -self.well.epsilon * (pc.well as f64)
                            + self.like.weight * pc.like
                            + pc.chem;
                        if has_hof {
                            (-beta_eff * e_pair.clamp(-16.0, 5.0)).exp()
                        } else {
                            physics_core::dock_weight(beta, e_pair)
                        }
                    } else {
                        1.0
                    };
                    out.push((rel_pose(self.poses[i], self.poses[j]), w));
                    out.push((rel_pose(self.poses[j], self.poses[i]), w));
                }
            }
        }
        out.extend(self.weighted_memory_slots(beta));
        out
    }

    /// Weighted relative poses `(Pose, weight)` of spectator contacts outside `in_cluster`.
    pub fn weighted_dock_components_excluding(
        &self,
        in_cluster: &[bool],
        d: &DockSettings,
    ) -> Vec<(Pose, f64)> {
        let beta = d.library_beta;
        if d.memory_only {
            return self.weighted_memory_slots(beta);
        }
        if !d.library {
            return d.components.iter().map(|&p| (p, 1.0)).collect();
        }
        let mut out = Vec::new();
        let has_hof = self.chem.has_hofmeister() && self.chem.weights[0] < 1.0;
        let beta_eff = if has_hof {
            (0.12 * beta).clamp(0.0, 0.15)
        } else {
            beta
        };
        if !self.contact.is_empty() {
            for i in 0..self.poses.len() {
                if in_cluster[i] {
                    continue;
                }
                for j in (i + 1)..self.poses.len() {
                    if in_cluster[j] || !self.contact[i][j] {
                        continue;
                    }
                    let w = if beta != 0.0 {
                        let pc = self.pair_cache[i][j];
                        let e_pair = -self.well.epsilon * (pc.well as f64)
                            + self.like.weight * pc.like
                            + pc.chem;
                        if has_hof {
                            (-beta_eff * e_pair.clamp(-16.0, 5.0)).exp()
                        } else {
                            physics_core::dock_weight(beta, e_pair)
                        }
                    } else {
                        1.0
                    };
                    out.push((rel_pose(self.poses[i], self.poses[j]), w));
                    out.push((rel_pose(self.poses[j], self.poses[i]), w));
                }
            }
        }
        out.extend(self.weighted_memory_slots(beta));
        out
    }

    /// Switch on finite memory (requires the contact library); the memory starts from an
    /// exact draw of the Poisson process with intensity mu_x.
    pub fn with_memory(
        mut self,
        s: MemorySettings,
        prior: Vec<(Pose, f64)>,
        rng: &mut StdRng,
    ) -> Result<Self> {
        ensure!(self.contact_gap.is_some(), "memory needs with_contact_library");
        let wsum: f64 = prior.iter().map(|p| p.1).sum();
        ensure!(
            prior.iter().all(|p| p.1 >= 0. && p.1.is_finite())
                && (prior.is_empty() || wsum > 0.)
                && (s.lambda_prior == 0. || !prior.is_empty()),
            "invalid memory prior"
        );
        let prior: Vec<(Pose, f64)> = prior.into_iter().map(|(c, w)| (c, w / wsum)).collect();
        ensure!(
            s.lambda_floor > 0.
                && s.lambda_prior >= 0.
                && s.lambda >= 0.
                && s.death > 0.
                && s.death <= 1.
                && s.sigma_translation > 0.
                && s.sigma_rotation > 0.
                && s.sigma_rotation <= 20f64.to_radians()
                && s.floor_sigma > 0.,
            "invalid memory settings"
        );
        let identity = Pose {
            position: [0.; 3],
            orientation: [1., 0., 0., 0.],
        };
        let placed_id = Placed::new(identity);
        let entries = self.library(usize::MAX);
        let n0 = MemorySettings::poisson(rng, s.total(entries.len()));
        let slots: Vec<Pose> = (0..n0)
            .map(|_| s.draw(rng, &entries, &prior))
            .collect();
        let prior_values = slots.iter().map(|&m| s.prior_value(&prior, m)).collect();
        let slot_energies = slots
            .iter()
            .map(|&m| {
                if self.tree.overlaps(&placed_id, &Placed::new(m)) {
                    0.0
                } else {
                    self.pair_surrogate_energy(identity, m)
                }
            })
            .collect();
        self.memory = Some(Memory {
            s,
            prior,
            prior_values,
            slot_energies,
            sums: vec![0.; slots.len()],
            slots,
            entries: entries.len(),
        });
        self.recompute_memory();
        Ok(self)
    }

    /// Recompute the cached kernel sums exactly (bounds rounding drift).
    pub fn recompute_memory(&mut self) {
        let entries = self.library(usize::MAX);
        if let Some(mem) = &mut self.memory {
            mem.entries = entries.len();
            for (k, m) in mem.slots.iter().enumerate() {
                mem.sums[k] = entries.iter().map(|&g| mem.s.kernel(*m, g)).sum();
            }
        }
    }

    /// Largest relative deviation of the cached kernel sums from a fresh evaluation.
    pub fn memory_sum_error(&self) -> f64 {
        let entries = self.library(usize::MAX);
        let Some(mem) = &self.memory else {
            return 0.;
        };
        let mut worst: f64 = if mem.entries == entries.len() { 0. } else { f64::INFINITY };
        for (k, m) in mem.slots.iter().enumerate() {
            let fresh: f64 = entries.iter().map(|&g| mem.s.kernel(*m, g)).sum();
            worst = worst.max((fresh - mem.sums[k]).abs() / fresh.abs().max(1e-300));
        }
        worst
    }

    /// Memory refresh at fixed configuration: Poisson thinning (each slot dies with
    /// probability `death`) and superposition (Poisson(death Lambda) births from mu_x /
    /// Lambda). Reversible for the Poisson process with intensity mu_x.
    pub fn refresh_memory(&mut self, rng: &mut StdRng) {
        let entries = self.library(usize::MAX);
        let Some(mem) = &self.memory else {
            return;
        };
        let s = mem.s;
        let prior = mem.prior.clone();
        let mut slots = Vec::with_capacity(mem.slots.len());
        let mut slot_energies = Vec::with_capacity(mem.slots.len());
        let mut sums = Vec::with_capacity(mem.slots.len());
        let mut prior_values = Vec::with_capacity(mem.slots.len());
        for (((m, sum), pv), se) in mem
            .slots
            .iter()
            .zip(&mem.sums)
            .zip(&mem.prior_values)
            .zip(&mem.slot_energies)
        {
            if rng.random::<f64>() >= s.death {
                slots.push(*m);
                sums.push(*sum);
                prior_values.push(*pv);
                slot_energies.push(*se);
            }
        }
        let identity = Pose {
            position: [0.; 3],
            orientation: [1., 0., 0., 0.],
        };
        let placed_id = Placed::new(identity);
        let births = MemorySettings::poisson(rng, s.death * s.total(entries.len()));
        for _ in 0..births {
            let m = s.draw(rng, &entries, &prior);
            sums.push(entries.iter().map(|&g| s.kernel(m, g)).sum());
            prior_values.push(s.prior_value(&prior, m));
            let e_slot = if self.tree.overlaps(&placed_id, &Placed::new(m)) {
                0.0
            } else {
                self.pair_surrogate_energy(identity, m)
            };
            slot_energies.push(e_slot);
            slots.push(m);
        }
        if let Some(mem) = &mut self.memory {
            mem.slots = slots;
            mem.slot_energies = slot_energies;
            mem.sums = sums;
            mem.prior_values = prior_values;
            mem.entries = entries.len();
        }
    }

    /// Memory slots (relative poses).
    pub fn memory_slots(&self) -> Option<&[Pose]> {
        self.memory.as_ref().map(|m| m.slots.as_slice())
    }

    /// Log of the memory factor exp(-lambda (N' - N)) prod_m mu_x'(m) / mu_x(m) for body `b`
    /// moving to `new`, with the updated sums, entry count and new contact partners of `b`.
    /// Without memory: zero.
    fn memory_delta(&self, b: usize, new: Pose) -> (f64, Vec<f64>, usize, Vec<usize>) {
        let Some(mem) = &self.memory else {
            return (0., Vec::new(), 0, Vec::new());
        };
        let old = self.poses[b];
        let mut partners: Vec<usize> = self
            .body_grid
            .near(&new.position)
            .filter(|&c| c != b && self.in_contact(b, new, c))
            .collect();
        partners.sort_unstable();
        let mut old_g = Vec::new();
        for c in self.body_grid.near(&old.position) {
            if c != b && self.contact[b][c] {
                old_g.push(rel_pose(old, self.poses[c]));
                old_g.push(rel_pose(self.poses[c], old));
            }
        }
        let mut new_g = Vec::new();
        for &c in &partners {
            new_g.push(rel_pose(new, self.poses[c]));
            new_g.push(rel_pose(self.poses[c], new));
        }
        let n_new = mem.entries + new_g.len() - old_g.len();
        if old_g.is_empty() && new_g.is_empty() {
            return (0., Vec::new(), n_new, partners);
        }
        let mut sums = mem.sums.clone();
        let mut d = memory_core::count_delta(mem.s.lambda, mem.entries as f64, n_new as f64);
        for (k, m) in mem.slots.iter().enumerate() {
            let removed: f64 = old_g.iter().map(|&g| mem.s.kernel(*m, g)).sum();
            let added: f64 = new_g.iter().map(|&g| mem.s.kernel(*m, g)).sum();
            if removed == 0. && added == 0. {
                continue;
            }
            let s_new = (mem.sums[k] - removed + added).max(0.);
            let pv = mem.prior_values[k];
            d += mem.s.slot_delta(*m, pv, mem.sums[k], s_new);
            sums[k] = s_new;
        }
        (d, sums, n_new, partners)
    }

    /// Commit the contacts (and memory sums) of an accepted move of body `b` from `old_pos` to `new_pos`.
    fn commit_memory(
        &mut self,
        b: usize,
        old_pos: Vec3,
        sums: Vec<f64>,
        entries: usize,
        partners: &[usize],
    ) {
        if let Some(mem) = &mut self.memory {
            if !sums.is_empty() {
                mem.sums = sums;
            }
            mem.entries = entries;
            for c in self.body_grid.near(&old_pos) {
                if c != b {
                    self.contact[b][c] = false;
                    self.contact[c][b] = false;
                }
            }
            for &c in partners {
                self.contact[b][c] = true;
                self.contact[c][b] = true;
            }
        } else if self.contact_gap.is_some() {
            for c in self.body_grid.near(&old_pos) {
                if c != b {
                    self.contact[b][c] = false;
                    self.contact[c][b] = false;
                }
            }
            let new_pos = self.poses[b].position;
            let cand: Vec<usize> = self.body_grid.near(&new_pos).filter(|&c| c != b).collect();
            for c in cand {
                let k = self.in_contact(b, self.poses[b], c);
                self.contact[b][c] = k;
                self.contact[c][b] = k;
            }
        }
    }

    /// Number of contacts between different bodies (each pair once).
    pub fn contact_count(&self) -> usize {
        self.contact.iter().map(|r| r.iter().filter(|&&k| k).count()).sum::<usize>() / 2
    }

    pub fn poses(&self) -> &[Pose] {
        &self.poses
    }
    pub fn like_energy(&self) -> f64 {
        self.like.weight * self.like_sum
    }
    pub fn chem_energy(&self) -> f64 {
        self.chem_sum
    }

    /// Sum of pairwise chemistry residual energy between body `b` placed at `p` and all others.
    pub fn chem_pairs(&self, b: usize, p: Pose) -> f64 {
        if !self.chem.is_enabled() {
            return 0.;
        }
        let mut sum = 0.;
        for c in self.body_grid.near(&p.position) {
            if c != b {
                sum += self.chem_pair_between(p, self.poses[c]);
            }
        }
        sum
    }

    /// sum f_g f_h over like-charge contacts between body `b` placed at `p` and all others.
    pub fn like_pairs(&self, b: usize, p: Pose) -> f64 {
        if self.like.weight == 0. || self.like.groups.is_empty() {
            return 0.;
        }
        let cut = self.like.cutoff;
        let reach = 2. * self.charge_extent + cut;
        let rb = rotation(p.orientation);
        let mut sum = 0.;
        for c in self.body_grid.near_within(&p.position, reach) {
            let q = self.poses[c];
            if c == b || norm(sub(q.position, p.position)) > reach {
                continue;
            }
            let rct = transpose(rotation(q.orientation));
            for g in &self.like.groups {
                // Atoms of group g of b in the frame of body c.
                let y: Vec<Vec3> = g
                    .atoms
                    .iter()
                    .map(|&i| matvec(rct, sub(add(matvec(rb, self.centers[i]), p.position), q.position)))
                    .collect();
                if y.iter().all(|&v| norm(v) > self.charge_extent + cut) {
                    continue;
                }
                for h in &self.like.groups {
                    if h.sign == g.sign
                        && y.iter().any(|&v| {
                            h.atoms
                                .iter()
                                .any(|&j| norm(sub(self.centers[j], v)) < cut)
                        })
                    {
                        sum += g.fraction * h.fraction;
                    }
                }
            }
        }
        sum
    }
    pub fn solvation_energy(&self) -> f64 {
        self.solv.energy()
    }
    pub fn well_energy(&self) -> f64 {
        -self.well.epsilon * self.pair_count as f64
    }
    pub fn pair_count(&self) -> i64 {
        self.pair_count
    }
    /// Change the well depth (replica exchange in epsilon); the configuration is kept.
    pub fn set_epsilon(&mut self, epsilon: f64) {
        self.well.epsilon = epsilon;
    }

    /// Square-well atom pairs between body `b` placed at `p` and all other bodies.
    pub fn well_pairs(&self, b: usize, p: Pose) -> usize {
        let mut count = 0;
        for c in self.body_grid.near(&p.position) {
            if c != b {
                count += self.well_pair_between(p, self.poses[c]);
            }
        }
        count
    }

    /// Combined `(well_pairs, chem_energy)` between body `b` placed at `p` and all other bodies,
    /// evaluated in a single spatial-grid pass per interacting body pair (including any 3-body
    /// cooperative pocket energy when `self.chem.has_cooperativity()`).
    pub fn well_and_chem_pairs(&self, b: usize, p: Pose) -> (usize, f64) {
        if !self.chem.is_enabled() {
            return (self.well_pairs(b, p), 0.);
        }
        if !self.chem.has_cooperativity() {
            let mut wp = 0usize;
            let mut ch = 0.0f64;
            for c in self.body_grid.near(&p.position) {
                if c != b {
                    let (w_pq, c_pq) = self.well_and_chem_pair_between(p, self.poses[c]);
                    wp += w_pq;
                    ch += c_pq;
                }
            }
            return (wp, ch);
        }
        let mut wp = 0usize;
        let mut ch = 0.0f64;
        let mut new_pairs = Vec::new();
        for c in self.body_grid.near(&p.position) {
            if c != b {
                let (w_pq, c_pq, pb, pc) = self.well_chem_and_patch_between(p, self.poses[c]);
                wp += w_pq;
                ch += c_pq;
                if pb.s > 0.0 || pc.s > 0.0 {
                    new_pairs.push((c, pb, pc));
                }
            }
        }
        ch += self.coop_single_body_sparse(b, p, &new_pairs);
        (wp, ch)
    }

    /// Cutoff-free 2-knot piecewise-linear radial surface-field junction energy on vertex body `v`
    /// from its contacts `p1` and `p2`:
    /// - Inner contact-core hat `B_1(u) = max(0, 4u - 3)` (`g in [0, 0.7 A]`, peaking at `g = 0`)
    ///   accumulates `V_core = sum_{i in v} B_1(u_{1,i}) B_1(u_{2,i}) psi_i` and penalizes steric/chemical
    ///   patch crowding via `+w_sat * ||V_core||`.
    /// - Outer hydration-collar hat `B_2(u) = min(4/3 u, 4(1 - u))` (`g in [0, 2.8 A]`, peaking at `g = 0.7 A`)
    ///   accumulates `V_collar = g_cos(p1) g_cos(p2) sum_{i in v} B_2(u_{1,i}) B_2(u_{2,i}) psi_i` and rewards
    ///   contiguous multi-patch rim dewetting via `-w_seal * ||V_collar||` without graph-triangle rules.
    #[inline]
    fn vertex_surface_field_junc(&self, p1: &PatchContact, p2: &PatchContact) -> f64 {
        let (Some(u1), Some(u2)) = (&p1.u6, &p2.u6) else {
            return 0.0;
        };
        let w_seal = self.chem.junc_weights[0];
        let w_sat = self.chem.junc_weights[1];
        let w0 = if self.chem.junc_w0 > 0.0 {
            self.chem.junc_w0
        } else {
            1.0
        };
        let g_pair = p1.g_cos * p2.g_cos;
        let need_collar = w_seal != 0.0 && g_pair > 0.0;
        let need_core = w_sat != 0.0;
        if !need_collar && !need_core {
            return 0.0;
        }
        let mut g_core = [0.0f64; 3];
        let mut c_core = [0.0f64; 8];
        let mut g_col = [0.0f64; 3];
        let mut c_col = [0.0f64; 8];
        let has_cos = self.chem.has_cosine();
        const GAMMA_C: f64 = 0.35;
        for (i, ((&a, &b), &nb)) in u1
            .iter()
            .zip(u2.iter())
            .zip(self.body_normals.iter())
            .enumerate()
        {
            if a <= 0.0 || b <= 0.0 {
                continue;
            }
            if need_core {
                let b1_a = (4.0 * a - 3.0).max(0.0);
                let b1_b = (4.0 * b - 3.0).max(0.0);
                let w1 = b1_a * b1_b;
                if w1 > 0.0 {
                    g_core[0] += w1 * nb[0];
                    g_core[1] += w1 * nb[1];
                    g_core[2] += w1 * nb[2];
                    if has_cos {
                        let wc = GAMMA_C * w1 * self.chem.cos_activity[i];
                        if wc > 0.0 {
                            let ui = &self.chem.cos_u[i];
                            let vi = &self.chem.cos_v[i];
                            for k in 0..8 {
                                c_core[k] += wc * (ui[k] - vi[k]);
                            }
                        }
                    }
                }
            }
            if need_collar {
                let b2_a = ((4.0 / 3.0) * a).min(4.0 * (1.0 - a));
                let b2_b = ((4.0 / 3.0) * b).min(4.0 * (1.0 - b));
                let w2 = b2_a * b2_b;
                if w2 > 0.0 {
                    g_col[0] += w2 * nb[0];
                    g_col[1] += w2 * nb[1];
                    g_col[2] += w2 * nb[2];
                    if has_cos {
                        let wc = GAMMA_C * w2 * self.chem.cos_activity[i];
                        if wc > 0.0 {
                            let ui = &self.chem.cos_u[i];
                            let vi = &self.chem.cos_v[i];
                            for k in 0..8 {
                                c_col[k] += wc * (ui[k] - vi[k]);
                            }
                        }
                    }
                }
            }
        }
        let mut e = 0.0f64;
        if need_core {
            let mut n2 = g_core[0] * g_core[0] + g_core[1] * g_core[1] + g_core[2] * g_core[2];
            if has_cos {
                for k in 0..8 {
                    n2 += c_core[k] * c_core[k];
                }
            }
            e += w_sat * n2.sqrt();
        }
        if need_collar {
            let mut n2 = g_col[0] * g_col[0] + g_col[1] * g_col[1] + g_col[2] * g_col[2];
            if has_cos {
                for k in 0..8 {
                    n2 += c_col[k] * c_col[k];
                }
            }
            if n2 > 0.0 {
                let norm_col = n2.sqrt();
                e -= w_seal * g_pair * (n2 / (norm_col + w0));
            }
        }
        e
    }

    /// Cooperative many-body surface-field contribution of all wedges `(c1, b, c2)` and `(b, c1, d)`
    /// involving body `b` given its sparse list of active patch contacts `contacts: &[(c, pb, pc)]`.
    fn coop_single_body_sparse(
        &self,
        b: usize,
        pose_b: Pose,
        contacts: &[(usize, PatchContact, PatchContact)],
    ) -> f64 {
        if !self.chem.has_cooperativity() || self.patch.is_empty() || contacts.is_empty() {
            return 0.0;
        }
        let w_wedge = self.chem.coop_weights[0];
        let w_tri = self.chem.coop_weights[1];
        let has_junc = self.chem.has_junction();
        let univ_sym = self.chem.cos_sat[0] > 0.0;
        let lookup_eff_phi_b = |d: usize| -> f64 {
            for &(c, ref pb, ref pc) in contacts {
                if c == d {
                    return 0.5
                        * (self.chem.coop_eff_phi(pb) + self.chem.coop_eff_phi(pc));
                }
            }
            0.0
        };
        let mut e_coop = if self.chem.endpoint_repeat != 0. {
            physics_core::repeat_energy(
                self.chem.endpoint_repeat,
                self.repeat_insertion(b, pose_b, contacts.iter().map(|x| x.0)),
            )
        } else {
            0.
        };
        // 1. Vertex on body b: pairs (c1, c2) both contacting b.
        for idx1 in 0..contacts.len() {
            let (c1, ref pb_c1, _) = contacts[idx1];
            if pb_c1.s <= 0.0 {
                continue;
            }
            let phi_bc1 = self.chem.coop_eff_phi(pb_c1);
            let u_bc1 = pb_c1.u;
            for &(c2, ref pb_c2, _) in &contacts[idx1 + 1..] {
                if pb_c2.s <= 0.0 {
                    continue;
                }
                let phi_bc2 = self.chem.coop_eff_phi(pb_c2);
                let u_bc2 = pb_c2.u;
                if !self.chem.endpoint_wedge.is_empty() {
                    e_coop += self.chem.endpoint_angle(pb_c1, pb_c2);
                    continue;
                }
                if phi_bc1 > 0.0 && phi_bc2 > 0.0 {
                    let psi_b = ChemistryModel::coop_psi(u_bc1, u_bc2);
                    let wedge_b = phi_bc1 * phi_bc2 * psi_b;
                    let mut phi_c1c2 = 0.5
                        * (self.chem.coop_eff_phi(&self.patch[c1][c2])
                            + self.chem.coop_eff_phi(&self.patch[c2][c1]));
                    if phi_c1c2 > 0.0
                        && univ_sym
                        && !ChemistryModel::is_crystal_tri_poses(
                            pose_b,
                            self.poses[c1],
                            self.poses[c2],
                        )
                    {
                        phi_c1c2 = 0.0;
                    } else if phi_c1c2 == 0.0 && univ_sym {
                        let pos_c1 = self.poses[c1].position;
                        let mut quad_sum = 0.0f64;
                        for l in self.body_grid.near(&pos_c1) {
                            if l == b || l == c1 || l == c2 {
                                continue;
                            }
                            let phi_c1l = 0.5
                                * (self.chem.coop_eff_phi(&self.patch[c1][l])
                                    + self.chem.coop_eff_phi(&self.patch[l][c1]));
                            if phi_c1l > 0.0 {
                                let phi_c2l = 0.5
                                    * (self.chem.coop_eff_phi(&self.patch[c2][l])
                                        + self.chem.coop_eff_phi(&self.patch[l][c2]));
                                if phi_c2l > 0.0
                                    && ChemistryModel::is_crystal_quad_poses(
                                        pose_b,
                                        self.poses[c1],
                                        self.poses[c2],
                                        self.poses[l],
                                    )
                                {
                                    quad_sum += phi_c1l * phi_c2l;
                                }
                            }
                        }
                        if quad_sum > 0.0 {
                            phi_c1c2 = 0.85 * (quad_sum / (quad_sum + 0.12));
                        }
                    }
                    let w_wedge_eff = if !univ_sym
                        || phi_c1c2 > 0.0
                        || ChemistryModel::is_crystal_wedge_poses(
                            pose_b,
                            self.poses[c1],
                            self.poses[c2],
                            self.chem.d_min_monomer,
                        )
                    {
                        w_wedge
                    } else {
                        0.0
                    };
                    e_coop -= (w_wedge_eff + w_tri * phi_c1c2) * wedge_b;
                }
                if has_junc {
                    e_coop += self.vertex_surface_field_junc(pb_c1, pb_c2);
                }
            }
        }
        // 2. Vertex on neighbor c: wedge (b, d) on vertex c for d != b, c.
        for &(c, _, ref pc_c) in contacts {
            if pc_c.s <= 0.0 {
                continue;
            }
            let phi_cb = self.chem.coop_eff_phi(pc_c);
            let u_cb = pc_c.u;
            let pos_c = self.poses[c].position;
            for d in self.body_grid.near(&pos_c) {
                if d == b || d == c {
                    continue;
                }
                let p_cd = &self.patch[c][d];
                if p_cd.s <= 0.0 {
                    continue;
                }
                let phi_cd = self.chem.coop_eff_phi(p_cd);
                if !self.chem.endpoint_wedge.is_empty() {
                    e_coop += self.chem.endpoint_angle(pc_c, p_cd);
                    continue;
                }
                if phi_cb > 0.0 && phi_cd > 0.0 {
                    let psi_c = ChemistryModel::coop_psi(u_cb, p_cd.u);
                    let wedge_c = phi_cb * phi_cd * psi_c;
                    let mut phi_bd = lookup_eff_phi_b(d);
                    if phi_bd > 0.0
                        && univ_sym
                        && !ChemistryModel::is_crystal_tri_poses(
                            self.poses[c],
                            pose_b,
                            self.poses[d],
                        )
                    {
                        phi_bd = 0.0;
                    } else if phi_bd == 0.0 && univ_sym {
                        let mut quad_sum = 0.0f64;
                        for &(l, ref pb_l, ref pc_l) in contacts {
                            if l == c || l == d {
                                continue;
                            }
                            let phi_bl =
                                0.5 * (self.chem.coop_eff_phi(pb_l) + self.chem.coop_eff_phi(pc_l));
                            if phi_bl > 0.0 {
                                let phi_dl = 0.5
                                    * (self.chem.coop_eff_phi(&self.patch[d][l])
                                        + self.chem.coop_eff_phi(&self.patch[l][d]));
                                if phi_dl > 0.0
                                    && ChemistryModel::is_crystal_quad_poses(
                                        self.poses[c],
                                        pose_b,
                                        self.poses[d],
                                        self.poses[l],
                                    )
                                {
                                    quad_sum += phi_bl * phi_dl;
                                }
                            }
                        }
                        if quad_sum > 0.0 {
                            phi_bd = 0.85 * (quad_sum / (quad_sum + 0.12));
                        }
                    }
                    let w_wedge_eff = if !univ_sym
                        || phi_bd > 0.0
                        || ChemistryModel::is_crystal_wedge_poses(
                            self.poses[c],
                            pose_b,
                            self.poses[d],
                            self.chem.d_min_monomer,
                        )
                    {
                        w_wedge
                    } else {
                        0.0
                    };
                    e_coop -= (w_wedge_eff + w_tri * phi_bd) * wedge_c;
                }
                if has_junc {
                    e_coop += self.vertex_surface_field_junc(pc_c, p_cd);
                }
            }
        }
        // 3. Vertex on second-shell neighbor l: wedge (c1, c2) on vertex l where b closes a 4-cycle l - c1 - b - c2 - l.
        if univ_sym && w_tri != 0.0 && contacts.len() >= 2 {
            let mut l_cands: Vec<usize> = Vec::new();
            for &(c, _, _) in contacts {
                let pos_c = self.poses[c].position;
                for l in self.body_grid.near(&pos_c) {
                    if l != b && (self.patch[l][c].s > 0.0 || self.patch[c][l].s > 0.0) && !l_cands.contains(&l) {
                        l_cands.push(l);
                    }
                }
            }
            for l in l_cands {
                let mut l_active: Vec<(usize, f64, Vec3)> = Vec::new();
                let pos_l = self.poses[l].position;
                for m in self.body_grid.near(&pos_l) {
                    if m != b && m != l && self.patch[l][m].s > 0.0 {
                        let phi_lm = self.chem.coop_eff_phi(&self.patch[l][m]);
                        if phi_lm > 0.0 {
                            l_active.push((m, phi_lm, self.patch[l][m].u));
                        }
                    }
                }
                if l_active.len() < 2 {
                    continue;
                }
                for idx1 in 0..l_active.len() {
                    let (j, phi_lj, u_lj) = l_active[idx1];
                    let phi_bj = lookup_eff_phi_b(j);
                    if phi_bj <= 0.0 {
                        continue;
                    }
                    for &(k, phi_lk, u_lk) in &l_active[idx1 + 1..] {
                        let phi_bk = lookup_eff_phi_b(k);
                        if phi_bk <= 0.0 {
                            continue;
                        }
                        if !ChemistryModel::is_crystal_quad_poses(
                            self.poses[l],
                            self.poses[j],
                            self.poses[k],
                            pose_b,
                        ) {
                            continue;
                        }
                        let phi_jk = 0.5
                            * (self.chem.coop_eff_phi(&self.patch[j][k])
                                + self.chem.coop_eff_phi(&self.patch[k][j]));
                        if phi_jk > 0.0
                            && ChemistryModel::is_crystal_tri_poses(
                                self.poses[l],
                                self.poses[j],
                                self.poses[k],
                            )
                        {
                            continue;
                        }
                        let psi_l = ChemistryModel::coop_psi(u_lj, u_lk);
                        let wedge_l = phi_lj * phi_lk * psi_l;
                        let pos_j = self.poses[j].position;
                        let mut quad_without_b = 0.0f64;
                        for m in self.body_grid.near(&pos_j) {
                            if m == b || m == l || m == j || m == k {
                                continue;
                            }
                            let phi_jm = 0.5
                                * (self.chem.coop_eff_phi(&self.patch[j][m])
                                    + self.chem.coop_eff_phi(&self.patch[m][j]));
                            if phi_jm > 0.0 {
                                let phi_km = 0.5
                                    * (self.chem.coop_eff_phi(&self.patch[k][m])
                                        + self.chem.coop_eff_phi(&self.patch[m][k]));
                                if phi_km > 0.0
                                    && ChemistryModel::is_crystal_quad_poses(
                                        self.poses[l],
                                        self.poses[j],
                                        self.poses[k],
                                        self.poses[m],
                                    )
                                {
                                    quad_without_b += phi_jm * phi_km;
                                }
                            }
                        }
                        let quad_with_b = quad_without_b + phi_bj * phi_bk;
                        let f_with = 0.85 * (quad_with_b / (quad_with_b + 0.12));
                        let f_without = if quad_without_b > 0.0 {
                            0.85 * (quad_without_b / (quad_without_b + 0.12))
                        } else {
                            0.0
                        };
                        e_coop -= w_tri * (f_with - f_without) * wedge_l;
                    }
                }
            }
        }
        e_coop
    }

    /// Cooperative many-body surface-field energy on a subset of vertex bodies `vertices`
    /// evaluated against the patch matrix `mat` and poses `poses`.
    fn coop_vertices_from_matrix(
        &self,
        mat: &[Vec<PatchContact>],
        vertices: &[usize],
        poses: &[Pose],
    ) -> f64 {
        if !self.chem.has_cooperativity() || mat.is_empty() || vertices.is_empty() {
            return 0.0;
        }
        let n = mat.len();
        let w_wedge = self.chem.coop_weights[0];
        let w_tri = self.chem.coop_weights[1];
        let has_junc = self.chem.has_junction();
        let univ_sym = self.chem.cos_sat[0] > 0.0;
        let mut e_coop = if self.chem.endpoint_repeat != 0. {
            physics_core::repeat_energy(self.chem.endpoint_repeat, repeat::matrix(mat, vertices, poses))
        } else {
            0.
        };
        for &i in vertices {
            let mut active: Vec<(usize, f64, Vec3)> = Vec::new();
            for j in 0..n {
                if j != i && mat[i][j].s > 0.0 {
                    active.push((j, self.chem.coop_eff_phi(&mat[i][j]), mat[i][j].u));
                }
            }
            for idx1 in 0..active.len() {
                let (j, phi_ij, u_ij) = active[idx1];
                for &(k, phi_ik, u_ik) in &active[idx1 + 1..] {
                    if !self.chem.endpoint_wedge.is_empty() {
                        e_coop += self.chem.endpoint_angle(&mat[i][j], &mat[i][k]);
                        continue;
                    }
                    if phi_ij > 0.0 && phi_ik > 0.0 {
                        let psi_i = ChemistryModel::coop_psi(u_ij, u_ik);
                        let wedge_i = phi_ij * phi_ik * psi_i;
                        let mut phi_jk = 0.5
                            * (self.chem.coop_eff_phi(&mat[j][k])
                                + self.chem.coop_eff_phi(&mat[k][j]));
                        if phi_jk > 0.0
                            && univ_sym
                            && !ChemistryModel::is_crystal_tri_poses(poses[i], poses[j], poses[k])
                        {
                            phi_jk = 0.0;
                        } else if phi_jk == 0.0 && univ_sym {
                            let mut quad_sum = 0.0f64;
                            for l in 0..n {
                                if l == i || l == j || l == k {
                                    continue;
                                }
                                let phi_jl = 0.5
                                    * (self.chem.coop_eff_phi(&mat[j][l])
                                        + self.chem.coop_eff_phi(&mat[l][j]));
                                if phi_jl > 0.0 {
                                    let phi_kl = 0.5
                                        * (self.chem.coop_eff_phi(&mat[k][l])
                                            + self.chem.coop_eff_phi(&mat[l][k]));
                                    if phi_kl > 0.0
                                        && ChemistryModel::is_crystal_quad_poses(
                                            poses[i], poses[j], poses[k], poses[l],
                                        )
                                    {
                                        quad_sum += phi_jl * phi_kl;
                                    }
                                }
                            }
                            if quad_sum > 0.0 {
                                phi_jk = 0.85 * (quad_sum / (quad_sum + 0.12));
                            }
                        }
                        let w_wedge_eff = if !univ_sym
                            || phi_jk > 0.0
                            || ChemistryModel::is_crystal_wedge_poses(
                                poses[i],
                                poses[j],
                                poses[k],
                                self.chem.d_min_monomer,
                            )
                        {
                            w_wedge
                        } else {
                            0.0
                        };
                        e_coop -= (w_wedge_eff + w_tri * phi_jk) * wedge_i;
                    }
                    if has_junc {
                        e_coop += self.vertex_surface_field_junc(&mat[i][j], &mat[i][k]);
                    }
                }
            }
        }
        e_coop
    }

    /// Total cooperative many-body surface-field energy across the full `n x n` patch matrix `mat`.
    fn coop_total_from_matrix(&self, mat: &[Vec<PatchContact>], poses: &[Pose]) -> f64 {
        if !self.chem.has_cooperativity() || mat.is_empty() {
            return 0.0;
        }
        let vertices: Vec<usize> = (0..mat.len()).collect();
        self.coop_vertices_from_matrix(mat, &vertices, poses)
    }

    /// Evaluate sparse `SingleBodyDelta` for moving single body `b` from `old` to `new`
    /// using `self.body_grid` and cached `self.pair_cache[b]`.
    fn single_body_well_and_chem_delta(&self, b: usize, old: Pose, new: Pose) -> SingleBodyDelta {
        let has_coop = self.chem.has_cooperativity();
        let mut old_neighbors = Vec::new();
        let mut wp_old = 0usize;
        let mut ch_old_pair = 0.0f64;
        let mut old_coop_contacts = Vec::new();
        for c in self.body_grid.near(&old.position) {
            if c != b {
                old_neighbors.push(c);
                let pc = self.pair_cache[b][c];
                wp_old += pc.well as usize;
                ch_old_pair += pc.chem;
                if has_coop && (self.patch[b][c].s > 0.0 || self.patch[c][b].s > 0.0) {
                    old_coop_contacts.push((c, self.patch[b][c].clone(), self.patch[c][b].clone()));
                }
            }
        }
        let mut wp_new = 0usize;
        let mut ch_new_pair = 0.0f64;
        let mut new_pairs = Vec::new();
        let mut new_coop_contacts = Vec::new();
        for c in self.body_grid.near(&new.position) {
            if c != b {
                let (w_pq, c_pq, pb, pc) = self.well_chem_and_patch_between(new, self.poses[c]);
                wp_new += w_pq;
                ch_new_pair += c_pq;
                if has_coop && (pb.s > 0.0 || pc.s > 0.0) {
                    new_coop_contacts.push((c, pb.clone(), pc.clone()));
                }
                if w_pq > 0 || c_pq != 0.0 || (has_coop && (pb.s > 0.0 || pc.s > 0.0)) {
                    new_pairs.push((c, w_pq as u32, c_pq, pb, pc));
                }
            }
        }
        let coop_delta = if has_coop {
            self.coop_single_body_sparse(b, new, &new_coop_contacts)
                - self.coop_single_body_sparse(b, old, &old_coop_contacts)
        } else {
            0.0
        };
        SingleBodyDelta {
            phase: self.phase.as_ref().map(|s| s.change(self, b, new)),
            dp_well: wp_new as i64 - wp_old as i64,
            dc_chem: (ch_new_pair - ch_old_pair) + coop_delta,
            old_neighbors,
            new_pairs,
        }
    }

    fn commit_single_body_delta(
        &mut self,
        b: usize,
        delta: SingleBodyDelta,
        old_like_neighbors: &[usize],
        new_likes: &[(usize, f64)],
    ) {
        if let Some(change) = delta.phase {
            self.phase.as_mut().unwrap().commit(b, change);
        }
        let has_coop = !self.patch.is_empty();
        for &c in &delta.old_neighbors {
            self.pair_cache[b][c].well = 0;
            self.pair_cache[c][b].well = 0;
            self.pair_cache[b][c].chem = 0.0;
            self.pair_cache[c][b].chem = 0.0;
            if has_coop {
                self.patch[b][c] = PatchContact::default();
                self.patch[c][b] = PatchContact::default();
            }
        }
        for &c in old_like_neighbors {
            self.pair_cache[b][c].like = 0.0;
            self.pair_cache[c][b].like = 0.0;
        }
        for (c, wp, ch, pb, pc) in delta.new_pairs {
            self.pair_cache[b][c].well = wp;
            self.pair_cache[c][b].well = wp;
            self.pair_cache[b][c].chem = ch;
            self.pair_cache[c][b].chem = ch;
            if has_coop {
                self.patch[b][c] = pb;
                self.patch[c][b] = pc;
            }
        }
        for &(c, lk) in new_likes {
            self.pair_cache[b][c].like = lk;
            self.pair_cache[c][b].like = lk;
        }
    }

    fn single_body_like_delta(
        &self,
        b: usize,
        old: Pose,
        new: Pose,
    ) -> (f64, Vec<usize>, Vec<(usize, f64)>) {
        if self.like.weight == 0. || self.like.groups.is_empty() {
            return (0., Vec::new(), Vec::new());
        }
        let reach = 2. * self.charge_extent + self.like.cutoff;
        let mut lk_old = 0.0f64;
        let mut old_like_neighbors = Vec::new();
        for c in self.body_grid.near_within(&old.position, reach) {
            if c != b {
                let lk = self.pair_cache[b][c].like;
                if lk != 0.0 {
                    lk_old += lk;
                    old_like_neighbors.push(c);
                }
            }
        }
        let mut lk_new = 0.0f64;
        let mut new_likes = Vec::new();
        for c in self.body_grid.near_within(&new.position, reach) {
            if c != b {
                let lk = self.like_pair_between(new, self.poses[c]);
                if lk != 0.0 {
                    lk_new += lk;
                    new_likes.push((c, lk));
                }
            }
        }
        (lk_new - lk_old, old_like_neighbors, new_likes)
    }

    fn hard_valid(&self, b: usize, p: Pose) -> bool {
        if !self.wall.contains(p) {
            return false;
        }
        let placed = Placed::new(p);
        let reach = 2. * self.tree.bound;
        let r2 = reach * reach;
        for c in self.body_grid.near(&p.position) {
            if c == b {
                continue;
            }
            let d = sub(self.poses[c].position, p.position);
            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= r2
                && self.tree.overlaps(&placed, &self.placed[c])
            {
                return false;
            }
        }
        true
    }

    /// One Metropolis step on a uniformly chosen non-fixed body. Returns true if accepted.
    pub fn step(&mut self, rng: &mut StdRng, mv: MoveSettings) -> Result<bool> {
        let free: Vec<usize> = (0..self.poses.len()).filter(|&b| !self.fixed[b]).collect();
        ensure!(!free.is_empty(), "no mobile body");
        let b = free[rng.random_range(0..free.len())];
        let old = self.poses[b];
        let reinsertion = rng.random::<f64>() < mv.reinsertion_probability;
        let new = if reinsertion {
            let r = self.wall.radius;
            let position = loop {
                let x: Vec3 = std::array::from_fn(|_| (2. * rng.random::<f64>() - 1.) * r);
                if norm(x) <= r {
                    break x;
                }
            };
            let q: [f64; 4] = std::array::from_fn(|_| StandardNormal.sample(rng));
            let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            Pose {
                position,
                orientation: q.map(|x| x / n),
            }
        } else {
            let d: Vec3 = std::array::from_fn(|_| {
                let z: f64 = StandardNormal.sample(rng);
                z * mv.translation
            });
            let c: Vec3 = std::array::from_fn(|_| {
                let z: f64 = StandardNormal.sample(rng);
                z * mv.rotation / 2.
            });
            Pose {
                position: add(old.position, d),
                orientation: quaternion(matmul(cayley(c), rotation(old.orientation))),
            }
        };
        self.stats.attempts += 1;
        self.stats.reinsertion_attempts += u64::from(reinsertion);
        if !self.wall.contains(new) {
            self.stats.wall_rejected += 1;
            return Ok(false);
        }
        if !self.hard_valid(b, new) {
            self.stats.hard_rejected += 1;
            return Ok(false);
        }
        let delta = self.single_body_well_and_chem_delta(b, old, new);
        let d_well = -self.well.epsilon * delta.dp_well as f64;
        let (dl, old_likes, new_likes) = self.single_body_like_delta(b, old, new);
        let update = self.solv.propose(&[(b, new)])?;
        let (dm, sums, n_entries, partners) = self.memory_delta(b, new);
        let de = update.delta + d_well + self.like.weight * dl + delta.dc_chem
            + delta.phase.as_ref().map_or(0., |p| p.energy);
        let a = memory_core::log_ratio(de, dm, 0.);
        ensure!(!a.is_nan(), "NaN energy change");
        if accept_log_ratio(a, rng) {
            self.solv.commit(update);
            self.pair_count += delta.dp_well;
            self.like_sum += dl;
            self.chem_sum += delta.dc_chem;
            self.commit_single_body_delta(b, delta, &old_likes, &new_likes);
            self.body_grid.relocate(b, &old.position, &new.position);
            self.poses[b] = new;
            self.placed[b] = Placed::new(new);
            self.commit_memory(b, old.position, sums, n_entries, &partners);
            self.stats.accepted += 1;
            self.stats.reinsertion_accepted += u64::from(reinsertion);
            return Ok(true);
        }
        Ok(false)
    }

    /// Log of the docking mixture density of pose `x` of body `b` (anchors: all others), with
    /// weighted Gaussian components `comps: &[(Pose, f64)]` and uniform weight `u` (1 when empty).
    fn dock_log_density(
        &self,
        b: usize,
        x: Pose,
        d: &DockSettings,
        comps: &[(Pose, f64)],
        w_sum: f64,
        u: f64,
    ) -> f64 {
        let r = self.wall.radius;
        let uniform = if norm(x.position) <= r {
            u.ln() - (4. / 3. * std::f64::consts::PI * r * r * r).ln()
        } else {
            f64::NEG_INFINITY
        };
        if let Some(m) = &d.learned {
            // G = (1/A) sum over all A anchors; anchors farther than 2 bound + 20 A carry
            // contributions below exp(-100) and are skipped, with the 1/A normalization kept.
            let all = self.poses.len() - 1;
            let cut = 2. * self.tree.bound + 20.;
            let near: Vec<Pose> = self
                .body_grid
                .near_within(&x.position, cut)
                .filter(|&a| a != b && norm(sub(self.poses[a].position, x.position)) < cut)
                .map(|a| self.poses[a])
                .collect();
            let g = if near.is_empty() {
                f64::NEG_INFINITY
            } else {
                m.members_log_density_pruned(&[x], &near)
                    .unwrap_or(f64::NEG_INFINITY)
                    + (near.len() as f64).ln()
                    - (all as f64).ln()
            };
            let l = (1. - u).ln() + g;
            let hi = uniform.max(l);
            if !hi.is_finite() {
                return hi;
            }
            return hi + ((uniform - hi).exp() + (l - hi).exp()).ln();
        }
        self.component_density(x, d, comps, w_sum, u, uniform, self.poses.len() - 1, |a| a != b)
    }

    fn component_density(
        &self,
        x: Pose,
        d: &DockSettings,
        comps: &[(Pose, f64)],
        w_sum: f64,
        u: f64,
        uniform: f64,
        anchors: usize,
        spectator: impl Fn(usize) -> bool,
    ) -> f64 {
        if comps.is_empty() || w_sum <= 0. {
            return uniform;
        }
        let reach = dock_reach(comps, d.sigma_translation);
        let relative = self.body_grid.near_within(&x.position, reach).filter_map(|a| {
            if !spectator(a) {
                return None;
            }
            let pa = self.poses[a];
            let dx = sub(x.position, pa.position);
            if crate::math::dot(dx, dx) > reach * reach {
                return None;
            }
            Some(Pose {
                position: matvec(transpose(rotation(pa.orientation)), dx),
                orientation: quat_mul(quat_conj(pa.orientation), x.orientation),
            })
        });
        Self::gaussian_log_mixture(d, comps, w_sum, u, uniform, anchors, relative)
    }

    fn gaussian_log_mixture(
        d: &DockSettings,
        comps: &[(Pose, f64)],
        w_sum: f64,
        u: f64,
        uniform: f64,
        anchors: usize,
        relative: impl Iterator<Item = Pose>,
    ) -> f64 {
        let (st, sr) = (d.sigma_translation, d.sigma_rotation);
        let norm_t = -1.5 * (2. * std::f64::consts::PI * st * st).ln();
        let norm_r = (8. * std::f64::consts::PI * std::f64::consts::PI).ln()
            - 1.5 * (2. * std::f64::consts::PI * sr * sr).ln();
        let mut terms = Vec::new();
        let lw_base = physics_core::mixture_log(u, anchors as f64, w_sum);
        let limit = physics_core::translation_limit(st);
        let inv_2st2 = 1. / (2. * st * st);
        let inv_2sr2 = 1. / (2. * sr * sr);
        for pose in relative {
            for &(c, w_c) in comps {
                let dt = sub(pose.position, c.position);
                let t2 = dt[0] * dt[0] + dt[1] * dt[1] + dt[2] * dt[2];
                if !physics_core::in_support(t2, limit) {
                    continue;
                }
                let cos_half = quat_abs_dot(c.orientation, pose.orientation);
                let theta = 2. * cos_half.acos();
                if theta >= std::f64::consts::PI {
                    continue;
                }
                terms.push(physics_core::component_log(
                    lw_base, w_c, norm_t, norm_r, t2, theta, inv_2st2, inv_2sr2,
                ));
            }
        }
        terms.push(uniform);
        let m = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !m.is_finite() {
            return m;
        }
        m + terms.iter().map(|t| (t - m).exp()).sum::<f64>().ln()
    }

    fn dock_log_densities(
        &self,
        b: usize,
        new: Pose,
        d: &DockSettings,
        comps: &[(Pose, f64)],
        w_sum: f64,
        u: f64,
    ) -> (f64, f64) {
        (
            self.dock_log_density(b, self.poses[b], d, comps, w_sum, u),
            self.dock_log_density(b, new, d, comps, w_sum, u),
        )
    }

    fn uniform_dock_pose(&self, rng: &mut StdRng) -> Pose {
        let r = self.wall.radius;
        let position = loop {
            let x: Vec3 = std::array::from_fn(|_| (2. * rng.random::<f64>() - 1.) * r);
            if norm(x) <= r {
                break x;
            }
        };
        let q: [f64; 4] = std::array::from_fn(|_| StandardNormal.sample(rng));
        let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        Pose { position, orientation: q.map(|x| x / n) }
    }

    fn gaussian_dock_pose(rng: &mut StdRng, d: &DockSettings, pa: Pose, c: Pose) -> Option<Pose> {
        let t: Vec3 = std::array::from_fn(|k| {
            let z: f64 = StandardNormal.sample(rng);
            c.position[k] + z * d.sigma_translation
        });
        let w: Vec3 = std::array::from_fn(|_| {
            let z: f64 = StandardNormal.sample(rng);
            z * d.sigma_rotation
        });
        let theta = norm(w);
        if !dock_supported(sub(t, c.position), theta, d.sigma_translation) {
            return None;
        }
        let e = if theta == 0. {
            [1., 0., 0., 0.]
        } else {
            let s = (theta / 2.).sin() / theta;
            [(theta / 2.).cos(), w[0] * s, w[1] * s, w[2] * s]
        };
        let rrel = matmul(rotation(c.orientation), rotation(e));
        let ra = rotation(pa.orientation);
        Some(Pose {
            position: add(pa.position, matvec(ra, t)),
            orientation: quaternion(matmul(ra, rrel)),
        })
    }

    /// One docking Metropolis-Hastings step on a uniformly chosen non-fixed body.
    pub fn step_dock(&mut self, rng: &mut StdRng, d: &DockSettings) -> Result<bool> {
        self.step_dock_impl(rng, d, false)
    }

    /// Copy a spectator interface onto an adjacent spectator, without a repeat energy.
    pub fn step_repeat_dock(&mut self, rng: &mut StdRng, d: &DockSettings) -> Result<bool> {
        ensure!(
            self.chem.endpoint_repeat == 0. && (d.library || d.memory_only)
                && d.sigma_translation.is_finite() && d.sigma_translation > 0.
                && d.sigma_rotation.is_finite() && d.sigma_rotation > 0.,
            "repeat proposals require library or memory docking, positive widths and no repeat energy"
        );
        self.step_dock_impl(rng, d, true)
    }

    fn step_dock_impl(&mut self, rng: &mut StdRng, d: &DockSettings, repeat: bool) -> Result<bool> {
        let free: Vec<usize> = (0..self.poses.len()).filter(|&b| !self.fixed[b]).collect();
        ensure!(
            !free.is_empty()
                && self.poses.len() > 1
                && (d.learned.is_some() || d.library || d.memory_only || !d.components.is_empty()),
            "invalid docking setup"
        );
        ensure!(
            !(d.library || d.memory_only) || (self.contact_gap.is_some() && d.learned.is_none()),
            "library/memory docking needs with_contact_library and no learned model"
        );
        ensure!(
            !d.memory_only || self.memory.is_some(),
            "memory_only docking needs with_memory"
        );
        ensure!(
            d.uniform_weight > 0. && d.uniform_weight < 1.,
            "docking uniform weight must lie in (0, 1)"
        );
        let b = free[rng.random_range(0..free.len())];
        let old = self.poses[b];
        self.stats.dock_attempts += 1;
        self.stats.repeat_attempts += u64::from(repeat);
        // Components: the contact library of the other bodies (unchanged by this move), or
        // the Poisson memory slots only when `memory_only` is set, or the fixed list.
        // Without components the proposal is uniform with probability one.
        let comps: Vec<(Pose, f64)> = if repeat {
            self.repeat_centers(b)
        } else if d.learned.is_some() {
            Vec::new()
        } else {
            self.weighted_dock_components(b, d)
        };
        let w_sum: f64 = comps.iter().map(|&(_, w)| w).sum();
        let u = if d.learned.is_none() && (comps.is_empty() || w_sum <= 0.) {
            1.
        } else {
            d.uniform_weight
        };
        let uniform = rng.random::<f64>() < u;
        let copied = repeat && !uniform;
        self.stats.repeat_draws += u64::from(copied);
        let new = if uniform {
            self.uniform_dock_pose(rng)
        } else if let Some(m) = &d.learned {
            let anchors: Vec<Pose> = (0..self.poses.len())
                .filter(|&a| a != b)
                .map(|a| self.poses[a])
                .collect();
            match m.draw_singleton_independent(rng, &anchors)?.0 {
                Some(p) => p,
                None => return Ok(false),
            }
        } else {
            let pa = if repeat {
                // Repeat centers already include the anchor in world coordinates.
                Pose { position: [0.; 3], orientation: [1., 0., 0., 0.] }
            } else {
                let others: Vec<usize> = (0..self.poses.len()).filter(|&a| a != b).collect();
                self.poses[others[rng.random_range(0..others.len())]]
            };
            let c = if repeat || d.library_beta == 0. {
                comps[rng.random_range(0..comps.len())].0
            } else {
                let mut v = rng.random::<f64>() * w_sum;
                let mut c = comps[comps.len() - 1].0;
                for &(pose_c, w_c) in &comps {
                    if v < w_c {
                        c = pose_c;
                        break;
                    }
                    v -= w_c;
                }
                c
            };
            let Some(pose) = Self::gaussian_dock_pose(rng, d, pa, c) else {
                return Ok(false);
            };
            pose
        };
        self.finish_dock(rng, b, new, copied, |mc| {
            Some(if repeat {
                (mc.repeat_log_density(old, d, &comps), mc.repeat_log_density(new, d, &comps))
            } else {
                mc.dock_log_densities(b, new, d, &comps, w_sum, u)
            })
        })
    }

    fn finish_dock(
        &mut self,
        rng: &mut StdRng,
        b: usize,
        new: Pose,
        copied: bool,
        log_densities: impl FnOnce(&Self) -> Option<(f64, f64)>,
    ) -> Result<bool> {
        let old = self.poses[b];
        self.stats.attempts += 1;
        if !self.wall.contains(new) {
            self.stats.wall_rejected += 1;
            return Ok(false);
        }
        if !self.hard_valid(b, new) {
            self.stats.hard_rejected += 1;
            return Ok(false);
        }
        let Some((log_old, log_new)) = log_densities(self) else {
            return Ok(false);
        };
        self.stats.repeat_valid += u64::from(copied);
        let delta = self.single_body_well_and_chem_delta(b, old, new);
        let d_well = -self.well.epsilon * delta.dp_well as f64;
        let (dl, old_likes, new_likes) = self.single_body_like_delta(b, old, new);
        let update = self.solv.propose(&[(b, new)])?;
        let (dm, sums, n_entries, partners) = self.memory_delta(b, new);
        let phase_energy = delta.phase.as_ref().map_or(0., |p| p.energy);
        let a = memory_core::dock_log_ratio(
            update.delta, d_well, self.like.weight * dl, delta.dc_chem + phase_energy, dm, log_old, log_new,
        );
        ensure!(!a.is_nan(), "NaN docking acceptance");
        if copied {
            self.stats.repeat_log_proposal_sum += log_old - log_new;
            self.stats.repeat_log_target_sum += memory_core::log_ratio(
                update.delta + d_well + self.like.weight * dl + delta.dc_chem + phase_energy, dm, 0.,
            );
            self.stats.repeat_acceptance_sum += memory_core::probability(a);
        }
        if accept_log_ratio(a, rng) {
            self.solv.commit(update);
            self.pair_count += delta.dp_well;
            self.like_sum += dl;
            self.chem_sum += delta.dc_chem;
            self.commit_single_body_delta(b, delta, &old_likes, &new_likes);
            self.body_grid.relocate(b, &old.position, &new.position);
            self.poses[b] = new;
            self.placed[b] = Placed::new(new);
            self.commit_memory(b, old.position, sums, n_entries, &partners);
            self.stats.accepted += 1;
            self.stats.dock_accepted += 1;
            self.stats.repeat_accepted += u64::from(copied);
            return Ok(true);
        }
        Ok(false)
    }

    /// Pairwise square-well atom contacts between pose `p` and pose `q`.
    pub fn well_pair_between(&self, p: Pose, q: Pose) -> usize {
        if self.well.width <= 0.0 {
            return 0;
        }
        let reach = 2. * self.tree.bound + self.well.width;
        let dpq = sub(q.position, p.position);
        if dpq[0] * dpq[0] + dpq[1] * dpq[1] + dpq[2] * dpq[2] > reach * reach {
            return 0;
        }
        let rb = rotation(p.orientation);
        let rct = transpose(rotation(q.orientation));
        let r_rel = matmul(rct, rb);
        let t_rel = matvec(rct, sub(p.position, q.position));
        let rbt = transpose(rb);
        let q_in_p = matvec(rbt, dpq);
        let mut active_a = Vec::new();
        self.tree
            .active_atoms_in_frame(&r_rel, &t_rel, &q_in_p, self.well.width, &mut active_a);
        let mut count = 0;
        for (i, y) in active_a {
            let ri = self.vdw[i];
            for j in self.template_grid.near(&y) {
                let r_cut = ri + self.vdw[j] + self.well.width;
                let diff = sub(self.centers[j], y);
                if diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2] < r_cut * r_cut {
                    count += 1;
                }
            }
        }
        count
    }

    /// Fused single-pass evaluation of `(well_pairs, chem_energy)` between pose `p` and pose `q`.
    pub fn well_and_chem_pair_between(&self, p: Pose, q: Pose) -> (usize, f64) {
        let (w, c, _, _) = self.well_chem_and_patch_between_inner(p, q, false, None);
        (w, c)
    }

    /// Fused single-pass evaluation of `(well_pairs, chem_energy, patch_p_from_q, patch_q_from_p)`.
    pub fn well_chem_and_patch_between(
        &self,
        p: Pose,
        q: Pose,
    ) -> (usize, f64, PatchContact, PatchContact) {
        self.well_chem_and_patch_between_inner(p, q, self.chem.has_cooperativity(), None)
    }

    /// Directed hydration-collar patch contacts `(patch_p_from_q, patch_q_from_p)` between pose `p` and pose `q`.
    pub fn patch_pair_between(&self, p: Pose, q: Pose) -> (PatchContact, PatchContact) {
        if !self.chem.endpoint_atoms.is_empty() {
            let (_, _, a, b) = self.well_chem_and_patch_between_inner(p, q, true, None);
            return (a, b);
        }
        let has_cos = self.chem.has_cosine();
        let cut_patch = 8.0;
        let reach = 2. * self.tree.bound + cut_patch;
        let dpq = sub(q.position, p.position);
        if dpq[0] * dpq[0] + dpq[1] * dpq[1] + dpq[2] * dpq[2] > reach * reach {
            return (PatchContact::default(), PatchContact::default());
        }
        let n = self.centers.len();
        let rp = rotation(p.orientation);
        let rqt = transpose(rotation(q.orientation));
        let r_rel = matmul(rqt, rp);
        let t_rel = matvec(rqt, sub(p.position, q.position));
        let rpt = transpose(rp);
        let q_in_p = matvec(rpt, dpq);
        let mut active_a = Vec::new();
        self.tree
            .active_atoms_in_frame(&r_rel, &t_rel, &q_in_p, cut_patch, &mut active_a);
        if active_a.is_empty() {
            return (PatchContact::default(), PatchContact::default());
        }
        let mut u6_a = Vec::new();
        let mut u6_b = Vec::new();
        let mut cos_pairs: Vec<(usize, usize, f64)> = Vec::new();
        let mut n_tight = 0usize;
        let mut n_core = 0usize;
        let mut any_patch = false;
        let mut any_28 = false;
        for (i, ya) in active_a {
            let ri = self.vdw[i];
            let ai_cos = has_cos && self.chem.cos_activity[i] > 1e-8;
            for j in self.template_grid.near(&ya) {
                let r_sum = ri + self.vdw[j];
                let r_patch = r_sum + 4.2;
                let diff = sub(ya, self.centers[j]);
                let d2 = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
                if d2 >= r_patch * r_patch {
                    continue;
                }
                let d = d2.sqrt();
                let g = d - r_sum;
                if g < 4.2 {
                    if !any_patch {
                        u6_a.resize(n, 0.0);
                        u6_b.resize(n, 0.0);
                        any_patch = true;
                    }
                    let u6 = ((4.2 - g.max(0.0)) * (1.0 / 4.2)).clamp(0.0, 1.0);
                    if u6 > u6_a[i] {
                        u6_a[i] = u6;
                    }
                    if u6 > u6_b[j] {
                        u6_b[j] = u6;
                    }
                }
                if g < 2.8 {
                    any_28 = true;
                    if g < 1.5 {
                        n_tight += 1;
                        if g < 0.8 {
                            n_core += 1;
                        }
                    }
                    if ai_cos && self.chem.cos_activity[j] > 1e-8 {
                        let u = ((2.8 - g) * (1.0 / 2.8)).clamp(0.0, 1.0);
                        cos_pairs.push((i, j, ChemistryModel::hat_b12(u)));
                    }
                }
            }
        }
        if !any_28 {
            return (PatchContact::default(), PatchContact::default());
        }
        let g_cos = if has_cos {
            let s_cos = self.chem.eval_cos_score_with_pose(&cos_pairs, n, r_rel, t_rel, n_tight, n_core);
            (s_cos / 0.18).clamp(0.0, 1.0)
        } else {
            1.0
        };
        (
            self.build_patch_contact(&u6_a, g_cos),
            self.build_patch_contact(&u6_b, g_cos),
        )
    }

    fn build_patch_contact(&self, u6: &[f64], g_cos: f64) -> PatchContact {
        let mut s = 0.0f64;
        let mut v = [0.0f64; 3];
        for (i, &u) in u6.iter().enumerate() {
            if u > 0.0 {
                s += u;
                let x = self.centers[i];
                v[0] += u * x[0];
                v[1] += u * x[1];
                v[2] += u * x[2];
            }
        }
        let vn = norm(v);
        if s > 0.0 && vn > 1e-12 {
            let u6_arc = if self.chem.has_junction() {
                Some(Arc::from(u6))
            } else {
                None
            };
            PatchContact {
                interface: None,
                s,
                g_cos,
                u: [v[0] / vn, v[1] / vn, v[2] / vn],
                u6: u6_arc,
            }
        } else {
            PatchContact::default()
        }
    }

    fn well_chem_and_patch_between_inner(
        &self,
        p: Pose,
        q: Pose,
        need_patch: bool,
        histogram: Option<&mut [usize]>,
    ) -> (usize, f64, PatchContact, PatchContact) {
        if !self.chem.is_enabled() {
            return (
                self.well_pair_between(p, q),
                0.,
                PatchContact::default(),
                PatchContact::default(),
            );
        }
        let max_chem_cut = if !self.chem.endpoint_atoms.is_empty() {
            4.0
        } else if need_patch {
            8.0
        } else {
            6.6
        };
        let well_reach = if self.well.width > 0.0 {
            2. * self.tree.bound + self.well.width
        } else {
            0.0
        };
        let chem_reach = 2. * self.tree.bound + max_chem_cut;
        let max_reach = well_reach.max(chem_reach);
        let dpq = sub(q.position, p.position);
        let d2_pq = dpq[0] * dpq[0] + dpq[1] * dpq[1] + dpq[2] * dpq[2];
        if d2_pq > max_reach * max_reach {
            return (0, 0., PatchContact::default(), PatchContact::default());
        }
        if d2_pq > chem_reach * chem_reach && !need_patch {
            return (
                self.well_pair_between(p, q),
                0.,
                PatchContact::default(),
                PatchContact::default(),
            );
        }
        let n = self.centers.len();
        let rp = rotation(p.orientation);
        let rqt = transpose(rotation(q.orientation));
        let r_rel = matmul(rqt, rp);
        let t_rel = matvec(rqt, sub(p.position, q.position));
        let rpt = transpose(rp);
        let q_in_p = matvec(rpt, dpq);
        let has_solv = self.chem.has_solvation();
        let has_cos = self.chem.has_cosine();
        let has_hof = self.chem.has_hofmeister();
        let need_cl = self.chem.weights[2] != 0.0;
        let extra = self.well.width.max(max_chem_cut);
        let mut active_a = Vec::new();
        self.tree
            .active_atoms_in_frame(&r_rel, &t_rel, &q_in_p, extra, &mut active_a);
        if active_a.is_empty() {
            return (0, 0., PatchContact::default(), PatchContact::default());
        }

        if !self.chem.endpoint_atoms.is_empty() {
            let geometry = (need_patch && self.chem.endpoint_orientation.is_some())
                .then_some((self.body_normals.as_slice(), r_rel));
            let contact = self.chem.endpoint_contact_features(
                &self.centers, &self.template_grid, &active_a, geometry, histogram,
            );
            let patch = |u, k: usize| match contact {
                Some((_, patches)) if need_patch => PatchContact {
                    s: 1.,
                    u,
                    interface: geometry.map(|_| Arc::new(patches[k])),
                    ..Default::default()
                },
                _ => PatchContact::default(),
            };
            return (
                self.well_pair_between(p, q),
                contact.map_or(0., |v| v.0),
                patch(q_in_p, 0),
                patch(t_rel, 1),
            );
        }
        let mut well_count = 0usize;
        let mut any_chem = false;
        let mut any_patch = false;
        let mut p2 = 0.0f64;
        let mut p3 = 0.0f64;
        let mut max_u_a: Vec<f64> = Vec::new();
        let mut max_u_b: Vec<f64> = Vec::new();
        let mut max_comp_u_a: Vec<f64> = Vec::new();
        let mut max_comp_u_b: Vec<f64> = Vec::new();
        let mut u6_a: Vec<f64> = Vec::new();
        let mut u6_b: Vec<f64> = Vec::new();

        let mut hb_cands: Vec<(usize, usize, f64)> = Vec::new();
        let mut chb_cands: Vec<(usize, usize, f64, Vec3, f64)> = Vec::new();
        let mut tn_pairs: Vec<(usize, usize, Vec3, f64)> = Vec::new();
        let mut clash_candidates: Vec<(usize, usize, f64)> = Vec::new();
        let mut cos_pairs: Vec<(usize, usize, f64)> = Vec::new();
        let mut n_tight = 0usize;
        let mut n_core = 0usize;
        let mut hof_cands: [Vec<(usize, usize, f64)>; 5] = Default::default();

        let r_chem_bound2 = (self.tree.bound + max_chem_cut) * (self.tree.bound + max_chem_cut);
        for (i, ya) in active_a {
            let x = self.centers[i];
            let ri = self.vdw[i];
            let r_pre = self.tree.bound + (ri + self.well.width).max(max_chem_cut);
            let dx = sub(x, q_in_p);
            let dx2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
            if dx2 > r_pre * r_pre {
                continue;
            }
            let fi = self.chem.flags[i];
            let in_chem_a = dx2 <= r_chem_bound2;
            for j in self.template_grid.near(&ya) {
                let xb = self.centers[j];
                let r_sum = ri + self.vdw[j];
                let r_well = if self.well.width > 0.0 {
                    r_sum + self.well.width
                } else {
                    0.0
                };
                let r_28 = r_sum + 2.8;
                let r_patch = if need_patch { r_sum + 4.2 } else { r_28 };
                let r_outer = r_well.max(r_patch);
                let diff = sub(ya, xb);
                let d2 = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
                if d2 >= r_outer * r_outer {
                    continue;
                }
                if d2 < r_well * r_well {
                    well_count += 1;
                }
                if !in_chem_a || d2 >= r_patch * r_patch {
                    continue;
                }
                let d = d2.sqrt();
                let g = d - r_sum;
                if need_patch && g < 4.2 {
                    if !any_patch {
                        u6_a.resize(n, 0.0);
                        u6_b.resize(n, 0.0);
                        any_patch = true;
                    }
                    let u6 = ((4.2 - g.max(0.0)) * (1.0 / 4.2)).clamp(0.0, 1.0);
                    if u6 > u6_a[i] {
                        u6_a[i] = u6;
                    }
                    if u6 > u6_b[j] {
                        u6_b[j] = u6;
                    }
                }
                if g >= 2.8 {
                    continue;
                }
                let u = ((2.8 - g) * (1.0 / 2.8)).clamp(0.0, 1.0);
                if u <= 0.0 {
                    continue;
                }
                if !any_chem {
                    max_u_a.resize(n, 0.0);
                    max_u_b.resize(n, 0.0);
                    max_comp_u_a.resize(n, 0.0);
                    max_comp_u_b.resize(n, 0.0);
                    any_chem = true;
                }
                if has_solv {
                    let u2 = u * u;
                    p2 += u2;
                    p3 += u2 * u;
                }
                if u > max_u_a[i] {
                    max_u_a[i] = u;
                }
                if u > max_u_b[j] {
                    max_u_b[j] = u;
                }
                if g < 1.5 {
                    n_tight += 1;
                    if g < 0.8 {
                        n_core += 1;
                    }
                }
                if has_cos && self.chem.cos_activity[i] > 1e-8 && self.chem.cos_activity[j] > 1e-8 {
                    cos_pairs.push((i, j, ChemistryModel::hat_b12(u)));
                }
                let fj = self.chem.flags[j];
                if fi == 0 || fj == 0 {
                    continue;
                }
                let comp = ChemistryModel::complementary(fi, fj);
                if comp {
                    if u > max_comp_u_a[i] {
                        max_comp_u_a[i] = u;
                    }
                    if u > max_comp_u_b[j] {
                        max_comp_u_b[j] = u;
                    }
                }
                let gh = ChemistryModel::hat_hb(u);
                if gh > 0.0 {
                    if ((fi & CHEM_NDON != 0) && (fj & CHEM_NACC != 0))
                        || ((fi & CHEM_NACC != 0) && (fj & CHEM_NDON != 0))
                    {
                        hb_cands.push((i, j, gh));
                    }
                    if ((fi & CHEM_CAT != 0) && (fj & (CHEM_NACC | CHEM_ANI) != 0))
                        || ((fj & CHEM_CAT != 0) && (fi & (CHEM_NACC | CHEM_ANI) != 0))
                        || ((fi & CHEM_ANI != 0) && (fj & CHEM_NDON != 0))
                        || ((fj & CHEM_ANI != 0) && (fi & CHEM_NDON != 0))
                    {
                        chb_cands.push((i, j, gh, scale(add(ya, xb), 0.5), d));
                    }
                    if ((fi & CHEM_PURE_ACC != 0) && (fj & CHEM_PURE_ACC != 0))
                        || ((fi & CHEM_PURE_DON != 0) && (fj & CHEM_PURE_DON != 0))
                    {
                        clash_candidates.push((i, j, gh));
                    }
                }
                if need_cl
                    && (3.2..=4.9).contains(&d)
                    && (((fi & CHEM_TYR_OH != 0) && (fj & CHEM_AMIDE_ND != 0))
                        || ((fi & CHEM_AMIDE_ND != 0) && (fj & CHEM_TYR_OH != 0)))
                {
                    tn_pairs.push((i, j, scale(add(ya, xb), 0.5), d));
                }
                if has_hof {
                    ChemistryModel::record_hofmeister_pair(fi, fj, i, j, d, &mut hof_cands);
                }
            }
        }

        let s_cos = if any_chem && has_cos {
            self.chem.eval_cos_score_with_pose(&cos_pairs, n, r_rel, t_rel, n_tight, n_core)
        } else {
            0.0
        };
        let g_cos = if has_cos {
            (s_cos / 0.18).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let (pa, pb) = if any_patch && any_chem {
            (
                self.build_patch_contact(&u6_a, g_cos),
                self.build_patch_contact(&u6_b, g_cos),
            )
        } else {
            (PatchContact::default(), PatchContact::default())
        };

        if !any_chem {
            return (well_count, 0.0, pa, pb);
        }

        let (e_solv, a1_burial) = {
            let mut a1 = 0.0f64;
            let mut a2 = 0.0f64;
            let mut a05 = 0.0f64;
            for &u in max_u_a.iter().chain(max_u_b.iter()) {
                if u > 0.0 {
                    a1 += u;
                    a2 += u * u;
                    a05 += u.sqrt();
                }
            }
            if has_solv {
                let sw = &self.chem.solv_weights;
                (
                    sw[0] * p2 + sw[1] * p3 + sw[2] * a1 + sw[3] * a2 + sw[4] * a05,
                    a1,
                )
            } else if self.chem.cos_sat[0] > 0.0 {
                (0.0, a1)
            } else {
                (0.0, 999.0)
            }
        };

        hb_cands.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| (a.0.min(a.1), a.0.max(a.1)).cmp(&(b.0.min(b.1), b.0.max(b.1))))
        });
        let mut used_hb_a = Vec::new();
        let mut used_hb_b = Vec::new();
        let mut s_hb = 0.0f64;
        for (i, j, gh) in hb_cands {
            if !used_hb_a.contains(&i) && !used_hb_b.contains(&j) {
                used_hb_a.push(i);
                used_hb_b.push(j);
                s_hb += gh;
                if self.chem.cos_sat[0] > 0.0 {
                    s_hb = s_hb.min(2.5);
                }
            }
        }

        chb_cands.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| (a.0.min(a.1), a.0.max(a.1)).cmp(&(b.0.min(b.1), b.0.max(b.1))))
        });
        let mut used_chb_a = Vec::new();
        let mut used_chb_b = Vec::new();
        let mut s_chb = 0.0f64;
        for (i, j, gh, _, _) in chb_cands {
            if !used_chb_a.contains(&i) && !used_chb_b.contains(&j) {
                used_chb_a.push(i);
                used_chb_b.push(j);
                s_chb += gh;
                if self.chem.cos_sat[0] > 0.0 {
                    s_chb = s_chb.min(2.5);
                }
            }
        }

        let s_cl = if need_cl {
            self.chem
                .eval_cl_score(&tn_pairs, &self.centers, |x| add(matvec(r_rel, x), t_rel))
        } else {
            0.0
        };

        let mut s_clash = 0.0f64;
        for (i, j, w_cl) in clash_candidates {
            let uncomp_a = 1.0 - ChemistryModel::hat_b12(max_comp_u_a[i]);
            let uncomp_b = 1.0 - ChemistryModel::hat_b12(max_comp_u_b[j]);
            s_clash += w_cl * uncomp_a * uncomp_b;
        }
        let mut s_wb_raw = 0.0f64;
        for &uc in max_comp_u_a.iter().chain(max_comp_u_b.iter()) {
            if uc > 0.0 {
                s_wb_raw += 0.5 * ChemistryModel::hat_wb(uc);
            }
        }
        let s_wb_capped = if self.chem.wb_cap > 0.0 {
            s_wb_raw.min(self.chem.wb_cap)
        } else {
            s_wb_raw
        };
        let s_wb = s_wb_capped * (-1.5 * s_clash).exp();

        let mut unp_pol = 0.0f64;
        let mut unp_chg = 0.0f64;
        for (i, (&ua, &uc)) in max_u_a.iter().zip(&max_comp_u_a).enumerate() {
            if ua <= 0.0 {
                continue;
            }
            let fi = self.chem.flags[i];
            if fi == 0 {
                continue;
            }
            let du = (ChemistryModel::hat_hb(ua) - ChemistryModel::hat_b12(uc)).max(0.0);
            if du > 0.0 {
                if (fi & (CHEM_CAT | CHEM_ANI)) != 0 {
                    unp_chg += du;
                } else if (fi & (CHEM_NDON | CHEM_NACC)) != 0 {
                    unp_pol += du;
                }
            }
        }
        for (j, (&ub, &uc)) in max_u_b.iter().zip(&max_comp_u_b).enumerate() {
            if ub <= 0.0 {
                continue;
            }
            let fj = self.chem.flags[j];
            if fj == 0 {
                continue;
            }
            let du = (ChemistryModel::hat_hb(ub) - ChemistryModel::hat_b12(uc)).max(0.0);
            if du > 0.0 {
                if (fj & (CHEM_CAT | CHEM_ANI)) != 0 {
                    unp_chg += du;
                } else if (fj & (CHEM_NDON | CHEM_NACC)) != 0 {
                    unp_pol += du;
                }
            }
        }

        let e_hof = if has_hof {
            let s_hof = ChemistryModel::eval_hofmeister_scores(&hof_cands);
            let raw_hof = self.chem.eval_hofmeister_bridge_energy(&s_hof);
            let b0 = self.chem.burial_gate[0];
            let g_b = if b0 > 0.0 {
                (a1_burial * a1_burial) / (a1_burial * a1_burial + b0 * b0)
            } else {
                1.0
            };
            let g_c = if raw_hof < 0.0 && has_cos {
                (s_cos / 0.50).clamp(0.0, 1.0)
            } else {
                1.0
            };
            g_b * g_c * raw_hof
        } else {
            0.0
        };
        let e_chem = self.chem.combine_pair_energy(
            e_solv, a1_burial, s_hb, s_chb, s_cl, s_wb, s_clash, unp_pol, unp_chg, s_cos,
        ) + e_hof;
        (well_count, e_chem, pa, pb)
    }

    /// Pairwise like-charge contact sum `sum f_g f_h` between pose `p` and pose `q`.
    pub fn like_pair_between(&self, p: Pose, q: Pose) -> f64 {
        if self.like.weight == 0. || self.like.groups.is_empty() {
            return 0.;
        }
        let cut = self.like.cutoff;
        let reach = 2. * self.charge_extent + cut;
        if norm(sub(q.position, p.position)) > reach {
            return 0.;
        }
        let rb = rotation(p.orientation);
        let rct = transpose(rotation(q.orientation));
        let mut sum = 0.;
        for g in &self.like.groups {
            let y: Vec<Vec3> = g
                .atoms
                .iter()
                .map(|&i| matvec(rct, sub(add(matvec(rb, self.centers[i]), p.position), q.position)))
                .collect();
            if y.iter().all(|&v| norm(v) > self.charge_extent + cut) {
                continue;
            }
            for h in &self.like.groups {
                if h.sign == g.sign
                    && y.iter().any(|&v| {
                        h.atoms
                            .iter()
                            .any(|&j| norm(sub(self.centers[j], v)) < cut)
                    })
                {
                    sum += g.fraction * h.fraction;
                }
            }
        }
        sum
    }

    /// Pairwise chemistry residual energy between pose `p` and pose `q`.
    pub fn chem_pair_between(&self, p: Pose, q: Pose) -> f64 {
        if let Some(grid) = &self.chem_grid {
            self.chem.pair_energy_with_radii_and_grid(
                &self.centers,
                &self.vdw,
                self.tree.bound,
                grid,
                p,
                q,
            )
        } else {
            self.chem.pair_energy(&self.centers, self.tree.bound, p, q)
        }
    }

    /// Total pairwise surrogate energy `E_well + E_like + dG_chem` between pose `p` and pose `q`.
    pub fn pair_surrogate_energy(&self, p: Pose, q: Pose) -> f64 {
        let (wp, ch) = self.well_and_chem_pair_between(p, q);
        let lk = self.like_pair_between(p, q);
        -self.well.epsilon * (wp as f64) + self.like.weight * lk + ch
    }

    /// Whether pose `p` and pose `q` are in contact according to `self.contact_gap`.
    fn in_contact_poses(&self, p: Pose, q: Pose) -> bool {
        let Some(gap) = self.contact_gap else {
            return false;
        };
        self.tree.within_gap(p, q, gap)
    }

    /// Relative poses (j in the frame of i, both orders) of the current contacts between
    /// spectator bodies outside `in_cluster`: invariant under any move of `in_cluster`.
    pub fn library_excluding(&self, in_cluster: &[bool]) -> Vec<Pose> {
        if self.contact.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for i in 0..self.poses.len() {
            if in_cluster[i] {
                continue;
            }
            for j in i + 1..self.poses.len() {
                if in_cluster[j] || !self.contact[i][j] {
                    continue;
                }
                out.push(rel_pose(self.poses[i], self.poses[j]));
                out.push(rel_pose(self.poses[j], self.poses[i]));
            }
        }
        out
    }

    /// Log of the docking mixture density of pose `x` of handle `b` anchored only on
    /// spectator bodies outside `in_cluster`.
    fn dock_log_density_subset(
        &self,
        in_cluster: &[bool],
        x: Pose,
        d: &DockSettings,
        comps: &[(Pose, f64)],
        w_sum: f64,
        u: f64,
    ) -> f64 {
        let r = self.wall.radius;
        let uniform = if norm(x.position) <= r {
            u.ln() - (4. / 3. * std::f64::consts::PI * r * r * r).ln()
        } else {
            f64::NEG_INFINITY
        };
        let spectators: Vec<usize> = (0..self.poses.len()).filter(|&a| !in_cluster[a]).collect();
        if spectators.is_empty() {
            return uniform;
        }
        if let Some(m) = &d.learned {
            let all = spectators.len();
            let cut = 2. * self.tree.bound + 20.;
            let near: Vec<Pose> = self
                .body_grid
                .near_within(&x.position, cut)
                .filter(|&a| !in_cluster[a] && norm(sub(self.poses[a].position, x.position)) < cut)
                .map(|a| self.poses[a])
                .collect();
            let g = if near.is_empty() {
                f64::NEG_INFINITY
            } else {
                m.members_log_density_pruned(&[x], &near)
                    .unwrap_or(f64::NEG_INFINITY)
                    + (near.len() as f64).ln()
                    - (all as f64).ln()
            };
            let l = (1. - u).ln() + g;
            let hi = uniform.max(l);
            if !hi.is_finite() {
                return hi;
            }
            return hi + ((uniform - hi).exp() + (l - hi).exp()).ln();
        }
        self.component_density(x, d, comps, w_sum, u, uniform, spectators.len(), |a| !in_cluster[a])
    }

    /// Multi-body memory delta and contact refresh for a subset `moves: &[(usize, Pose)]`.
    fn memory_delta_multi(
        &self,
        in_cluster: &[bool],
        moves: &[(usize, Pose)],
        flexible: bool,
    ) -> (f64, Vec<f64>, usize, Vec<(usize, usize, bool)>) {
        if self.contact_gap.is_none() {
            return (0., Vec::new(), 0, Vec::new());
        }
        let mut updates = Vec::new();
        let mut old_g = Vec::new();
        let mut new_g = Vec::new();
        let has_mem = self.memory.is_some();
        for &(b, p_new) in moves {
            let p_old = self.poses[b];
            for c in self.body_grid.near(&p_old.position) {
                if c == b || in_cluster[c] || !self.contact[b][c] {
                    continue;
                }
                let q = self.poses[c];
                let k_new = self.in_contact_poses(p_new, q);
                if !k_new {
                    updates.push((b, c, false));
                }
                if has_mem {
                    old_g.push(rel_pose(p_old, q));
                    old_g.push(rel_pose(q, p_old));
                }
            }
            for c in self.body_grid.near(&p_new.position) {
                if c == b || in_cluster[c] {
                    continue;
                }
                let q = self.poses[c];
                let k_new = self.in_contact_poses(p_new, q);
                if k_new {
                    if !self.contact[b][c] {
                        updates.push((b, c, true));
                    }
                    if has_mem {
                        new_g.push(rel_pose(p_new, q));
                        new_g.push(rel_pose(q, p_new));
                    }
                }
            }
        }
        // Rigid transport preserves internal transforms; paired draws do not.
        if flexible {
            let [(a, p), (b, q)] = *moves else { unreachable!() };
            let old = self.contact[a][b];
            let new = self.in_contact_poses(p, q);
            if old != new {
                updates.push((a, b, new));
            }
            if has_mem && old {
                old_g.push(rel_pose(self.poses[a], self.poses[b]));
                old_g.push(rel_pose(self.poses[b], self.poses[a]));
            }
            if has_mem && new {
                new_g.push(rel_pose(p, q));
                new_g.push(rel_pose(q, p));
            }
        }
        let Some(mem) = &self.memory else {
            return (0., Vec::new(), 0, updates);
        };
        let n_new = mem.entries + new_g.len() - old_g.len();
        if old_g.is_empty() && new_g.is_empty() {
            return (0., Vec::new(), n_new, updates);
        }
        let mut sums = mem.sums.clone();
        let mut d = memory_core::count_delta(mem.s.lambda, mem.entries as f64, n_new as f64);
        for (k, m) in mem.slots.iter().enumerate() {
            let removed: f64 = old_g.iter().map(|&g| mem.s.kernel(*m, g)).sum();
            let added: f64 = new_g.iter().map(|&g| mem.s.kernel(*m, g)).sum();
            if removed == 0. && added == 0. {
                continue;
            }
            let s_new = (mem.sums[k] - removed + added).max(0.);
            let pv = mem.prior_values[k];
            d += mem.s.slot_delta(*m, pv, mem.sums[k], s_new);
            sums[k] = s_new;
        }
        (d, sums, n_new, updates)
    }

    fn commit_memory_multi(
        &mut self,
        sums: Vec<f64>,
        entries: usize,
        updates: &[(usize, usize, bool)],
    ) {
        if let Some(mem) = &mut self.memory {
            if !sums.is_empty() {
                mem.sums = sums;
            }
            mem.entries = entries;
        }
        if self.contact_gap.is_some() {
            for &(b, c, k) in updates {
                self.contact[b][c] = k;
                self.contact[c][b] = k;
            }
        }
    }

    fn multi_reach(&self) -> f64 {
        let cut = if self.chem.has_cooperativity() {
            8.0
        } else if self.chem.has_solvation() {
            6.6
        } else {
            6.0
        };
        (2. * self.tree.bound + self.well.width.max(self.like.cutoff).max(cut))
            .max(2. * self.charge_extent + self.like.cutoff)
    }

    /// Fortuin-Kasteleyn (FK) rigid cluster step (`formal/ReversibleSampling/FkClusterMove.lean`):
    ///
    /// 1. Pick a random mobile seed body `b0` uniformly from free bodies.
    /// 2. Grow an FK cluster `C` via BFS using bond probability
    ///    `p_xy = 1 - exp(beta_fk * min(0, E_pair(x, y)))`.
    ///    If `C` recruits any fixed body (`fixed[c]`) or exceeds `cs.max_size`, retain the state
    ///    (exact self-loop by `complete_reversible`).
    /// 3. Propose a rigid SE(3) motion of `C` (either docking the handle `b0` onto spectator
    ///    anchors `V \ C`, uniform vessel reinsertion of `b0`, or local COM translation + rotation).
    /// 4. Accept with the exact FK-cancelled Metropolis ratio:
    ///    `min(1, (q_rev / q_fwd) * exp(-(dF_solv + dE_cut - dm) + beta_fk * (min(0, E_cut_new) - min(0, E_cut_old))))`.
    ///    When `beta_fk == 1`, all attractive cut energies cancel against the FK cut survival
    ///    probabilities, allowing pre-formed oligomers in bulk solution to diffuse and dock
    ///    onto the crystal seed without breaking their internal bonds.
    pub fn step_cluster(
        &mut self,
        rng: &mut StdRng,
        cs: &ClusterSettings,
        dock: Option<&DockSettings>,
    ) -> Result<bool> {
        ensure!(self.phase.is_none(), "internal phases require single-body moves");
        let n = self.poses.len();
        let free: Vec<usize> = (0..n).filter(|&b| !self.fixed[b]).collect();
        ensure!(!free.is_empty(), "no mobile body");
        let b0 = free[rng.random_range(0..free.len())];
        self.stats.cluster_attempts += 1;

        let mut in_cluster = vec![false; n];
        in_cluster[b0] = true;
        let mut members = vec![b0];
        let mut queue = std::collections::VecDeque::from([b0]);
        let mut pinned = false;
        let max_reach = self.multi_reach();

        if cs.fk_beta > 0. {
            while let Some(u) = queue.pop_front() {
                let pu = self.poses[u];
                for v in self.body_grid.near_within(&pu.position, max_reach) {
                    if in_cluster[v] {
                        continue;
                    }
                    let pc = self.pair_cache[u][v];
                    let e_uv = -self.well.epsilon * (pc.well as f64)
                        + self.like.weight * pc.like
                        + pc.chem;
                    if e_uv < 0. {
                        let p_bond = physics_core::bond(cs.fk_beta, e_uv);
                        if rng.random::<f64>() < p_bond {
                            if self.fixed[v] {
                                pinned = true;
                                break;
                            }
                            in_cluster[v] = true;
                            members.push(v);
                            if cs.max_size > 0 && members.len() > cs.max_size {
                                break;
                            }
                            queue.push_back(v);
                        }
                    }
                }
                if pinned || (cs.max_size > 0 && members.len() > cs.max_size) {
                    break;
                }
            }
        }

        if pinned {
            self.stats.cluster_pinned_rejected += 1;
            return Ok(false);
        }
        if cs.max_size > 0 && members.len() > cs.max_size {
            self.stats.cluster_cap_rejected += 1;
            return Ok(false);
        }
        members.sort_unstable();
        let is_multibody = members.len() > 1;
        self.stats.cluster_multibody_attempts += u64::from(is_multibody);

        let spectators: Vec<usize> = (0..n).filter(|&a| !in_cluster[a]).collect();
        let use_dock = dock.is_some()
            && !spectators.is_empty()
            && cs.dock_probability > 0.
            && rng.random::<f64>() < cs.dock_probability;

        let mut is_reinsertion = false;
        let mut log_q_ratio = 0.;

        let moves: Vec<(usize, Pose)> = if use_dock {
            let d = dock.unwrap();
            self.stats.cluster_dock_attempts += 1;
            let comps: Vec<(Pose, f64)> = if d.learned.is_some() {
                Vec::new()
            } else {
                self.weighted_dock_components_excluding(&in_cluster, d)
            };
            let w_sum: f64 = comps.iter().map(|&(_, w)| w).sum();
            let u = if d.learned.is_none() && (comps.is_empty() || w_sum <= 0.) {
                1.
            } else {
                d.uniform_weight
            };
            let old_b0 = self.poses[b0];
            let new_b0 = if rng.random::<f64>() < u {
                let r = self.wall.radius;
                let position = loop {
                    let x: Vec3 = std::array::from_fn(|_| (2. * rng.random::<f64>() - 1.) * r);
                    if norm(x) <= r {
                        break x;
                    }
                };
                let q: [f64; 4] = std::array::from_fn(|_| StandardNormal.sample(rng));
                let qn = q.iter().map(|x| x * x).sum::<f64>().sqrt();
                Pose {
                    position,
                    orientation: q.map(|x| x / qn),
                }
            } else if let Some(m) = &d.learned {
                let anchors: Vec<Pose> = spectators.iter().map(|&a| self.poses[a]).collect();
                match m.draw_singleton_independent(rng, &anchors)?.0 {
                    Some(p) => p,
                    None => return Ok(false),
                }
            } else {
                let a = spectators[rng.random_range(0..spectators.len())];
                let c = if d.library_beta == 0. {
                    comps[rng.random_range(0..comps.len())].0
                } else {
                    let mut v = rng.random::<f64>() * w_sum;
                    let mut c = comps[comps.len() - 1].0;
                    for &(pose_c, w_c) in &comps {
                        if v < w_c {
                            c = pose_c;
                            break;
                        }
                        v -= w_c;
                    }
                    c
                };
                let t: Vec3 = std::array::from_fn(|k| {
                    let z: f64 = StandardNormal.sample(rng);
                    c.position[k] + z * d.sigma_translation
                });
                let w: Vec3 = std::array::from_fn(|_| {
                    let z: f64 = StandardNormal.sample(rng);
                    z * d.sigma_rotation
                });
                let theta = norm(w);
                if !dock_supported(sub(t, c.position), theta, d.sigma_translation) {
                    return Ok(false);
                }
                let e = if theta == 0. {
                    [1., 0., 0., 0.]
                } else {
                    let s = (theta / 2.).sin() / theta;
                    [(theta / 2.).cos(), w[0] * s, w[1] * s, w[2] * s]
                };
                let rrel = matmul(rotation(c.orientation), rotation(e));
                let pa = self.poses[a];
                let ra = rotation(pa.orientation);
                Pose {
                    position: add(pa.position, matvec(ra, t)),
                    orientation: quaternion(matmul(ra, rrel)),
                }
            };
            log_q_ratio = self.dock_log_density_subset(&in_cluster, old_b0, d, &comps, w_sum, u)
                - self.dock_log_density_subset(&in_cluster, new_b0, d, &comps, w_sum, u);
            let carried = crate::rigid_subset::transport_members(&self.poses, &members, b0, new_b0)?;
            members.iter().copied().zip(carried).collect()
        } else if rng.random::<f64>() < cs.reinsertion_probability {
            is_reinsertion = true;
            self.stats.cluster_reinsertion_attempts += 1;
            let r = self.wall.radius;
            let position = loop {
                let x: Vec3 = std::array::from_fn(|_| (2. * rng.random::<f64>() - 1.) * r);
                if norm(x) <= r {
                    break x;
                }
            };
            let q: [f64; 4] = std::array::from_fn(|_| StandardNormal.sample(rng));
            let qn = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            let new_b0 = Pose {
                position,
                orientation: q.map(|x| x / qn),
            };
            let carried = crate::rigid_subset::transport_members(&self.poses, &members, b0, new_b0)?;
            members.iter().copied().zip(carried).collect()
        } else {
            let scale_f = if cs.size_scaling {
                (members.len() as f64).powf(-0.5)
            } else {
                1.0
            };
            let sigma_t = cs.translation * scale_f;
            let sigma_r = cs.rotation * scale_f;
            let mut com = [0.; 3];
            for &c in &members {
                com = add(com, self.poses[c].position);
            }
            com = scale(com, 1. / (members.len() as f64));
            let dt: Vec3 = std::array::from_fn(|_| {
                let z: f64 = StandardNormal.sample(rng);
                z * sigma_t
            });
            let c_rot: Vec3 = std::array::from_fn(|_| {
                let z: f64 = StandardNormal.sample(rng);
                z * sigma_r / 2.
            });
            let delta_r = cayley(c_rot);
            let new_com = add(com, dt);
            members
                .iter()
                .map(|&c| {
                    let old_p = self.poses[c];
                    let rel = sub(old_p.position, com);
                    (
                        c,
                        Pose {
                            position: add(new_com, matvec(delta_r, rel)),
                            orientation: quaternion(matmul(delta_r, rotation(old_p.orientation))),
                        },
                    )
                })
                .collect()
        };

        self.stats.attempts += 1;
        for &(_, p_new) in &moves {
            if !self.wall.contains(p_new) {
                self.stats.wall_rejected += 1;
                return Ok(false);
            }
        }

        // Fast sparse path when the FK cluster is a singleton `{b0}`:
        // avoids cloning the `n x n` patch matrix and avoids `O(n^2)` coop scans.
        if !is_multibody {
            let new_b0 = moves[0].1;
            let old_b0 = self.poses[b0];
            if !self.hard_valid(b0, new_b0) {
                self.stats.hard_rejected += 1;
                return Ok(false);
            }
            let delta = self.single_body_well_and_chem_delta(b0, old_b0, new_b0);
            let d_well = -self.well.epsilon * delta.dp_well as f64;
            let (dl, old_likes, new_likes) = self.single_body_like_delta(b0, old_b0, new_b0);
            let mut fk_log_survival_diff = 0.;
            if cs.fk_beta > 0. {
                let mut seen_old: Vec<usize> = delta.old_neighbors.clone();
                for &c in &old_likes {
                    if !seen_old.contains(&c) {
                        seen_old.push(c);
                    }
                }
                for c in seen_old {
                    let pc = self.pair_cache[b0][c];
                    let e_old =
                        -self.well.epsilon * (pc.well as f64) + self.like.weight * pc.like + pc.chem;
                    fk_log_survival_diff -= cs.fk_beta * e_old.min(0.);
                }
                let mut seen_new: Vec<(usize, u32, f64, f64)> = Vec::new();
                for (c, wp, ch, pb, pc) in &delta.new_pairs {
                    if *wp > 0 || *ch != 0.0 {
                        seen_new.push((*c, *wp, *ch, 0.0));
                    }
                    let _ = (pb, pc);
                }
                for &(c, lk) in &new_likes {
                    if let Some(entry) = seen_new.iter_mut().find(|e| e.0 == c) {
                        entry.3 = lk;
                    } else {
                        seen_new.push((c, 0, 0.0, lk));
                    }
                }
                for (_, wp, ch, lk) in seen_new {
                    let e_new = -self.well.epsilon * (wp as f64) + self.like.weight * lk + ch;
                    fk_log_survival_diff += cs.fk_beta * e_new.min(0.);
                }
            }
            let update = self.solv.propose(&moves)?;
            let (dm, sums, n_entries, partners) = self.memory_delta(b0, new_b0);
            let de_total = update.delta + d_well + self.like.weight * dl + delta.dc_chem;
            let log_acc = memory_core::log_ratio(de_total - fk_log_survival_diff, dm, log_q_ratio);
            ensure!(!log_acc.is_nan(), "NaN cluster move acceptance");
            if accept_log_ratio(log_acc, rng) {
                self.solv.commit(update);
                self.pair_count += delta.dp_well;
                self.like_sum += dl;
                self.chem_sum += delta.dc_chem;
                self.commit_single_body_delta(b0, delta, &old_likes, &new_likes);
                self.body_grid.relocate(b0, &old_b0.position, &new_b0.position);
                self.poses[b0] = new_b0;
                self.placed[b0] = Placed::new(new_b0);
                self.commit_memory(b0, old_b0.position, sums, n_entries, &partners);
                self.stats.accepted += 1;
                self.stats.cluster_accepted += 1;
                if use_dock {
                    self.stats.cluster_dock_accepted += 1;
                }
                if is_reinsertion {
                    self.stats.cluster_reinsertion_accepted += 1;
                }
                return Ok(true);
            }
            return Ok(false);
        }

        let accepted = self.finish_multi(rng, moves, &in_cluster, Some(cs.fk_beta), log_q_ratio)?;
        if accepted {
            self.stats.cluster_accepted += 1;
            self.stats.cluster_multibody_accepted += 1;
            self.stats.cluster_dock_accepted += u64::from(use_dock);
            self.stats.cluster_reinsertion_accepted += u64::from(is_reinsertion);
        }
        Ok(accepted)
    }

    // None denotes a flexible pair rather than a rigid FK cluster.
    fn finish_multi(
        &mut self,
        rng: &mut StdRng,
        moves: Vec<(usize, Pose)>,
        in_cluster: &[bool],
        fk: Option<f64>,
        log_q_ratio: f64,
    ) -> Result<bool> {
        let n = self.poses.len();
        let max_reach = self.multi_reach();
        let hard_reach = 2. * self.tree.bound;
        let hard_r2 = hard_reach * hard_reach;
        let placed_moves: Vec<(usize, Placed)> =
            moves.iter().map(|&(b, p)| (b, Placed::new(p))).collect();
        for &(b, ref pb) in &placed_moves {
            for d in self.body_grid.near(&pb.position) {
                if in_cluster[d] {
                    continue;
                }
                let diff = sub(self.poses[d].position, pb.position);
                if diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2] <= hard_r2
                    && self.tree.overlaps(pb, &self.placed[d])
                {
                    self.stats.hard_rejected += 1;
                    return Ok(false);
                }
            }
            // Also guard against numerical drift creating intra-cluster hard overlaps.
            for &(b2, ref pb2) in &placed_moves {
                if b2 > b {
                    let diff = sub(pb2.position, pb.position);
                    if diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2] <= hard_r2
                        && self.tree.overlaps(pb, pb2)
                    {
                        self.stats.hard_rejected += 1;
                        return Ok(false);
                    }
                }
            }
        }

        // Compute cut pairwise changes between C and V \ C using spatial grid lookups,
        // plus any floating-point intra-cluster drift so cached pair_count/like_sum/chem_sum stay machine-exact.
        let mut dp: i64 = 0;
        let mut dl: f64 = 0.;
        let mut dc: f64 = 0.;
        let mut fk_log_survival_diff = 0.;

        let has_coop = self.chem.has_cooperativity();
        let mut patch_updates: Vec<(usize, usize, PatchContact, PatchContact)> = Vec::new();
        let mut cache_updates: Vec<(usize, usize, PairCache)> = Vec::new();
        let mut cut_seen = vec![false; n];
        let mut coop_vertex_seen = vec![false; n];
        let mut coop_vertices: Vec<usize> = Vec::new();
        if has_coop {
            for &(b, _) in &moves {
                coop_vertex_seen[b] = true;
                coop_vertices.push(b);
            }
        }

        for &(b, p_new) in &moves {
            let p_old = self.poses[b];
            let mut active_spectators = Vec::new();
            for d in self.body_grid.near_within(&p_old.position, max_reach) {
                if !in_cluster[d] && !cut_seen[d] {
                    let pc = self.pair_cache[b][d];
                    if pc.well != 0
                        || pc.chem != 0.0
                        || pc.like != 0.0
                        || (has_coop && (self.patch[b][d].s > 0.0 || self.patch[d][b].s > 0.0))
                    {
                        cut_seen[d] = true;
                        active_spectators.push(d);
                    }
                }
            }
            for d in self.body_grid.near_within(&p_new.position, max_reach) {
                if !in_cluster[d] && !cut_seen[d] {
                    cut_seen[d] = true;
                    active_spectators.push(d);
                }
            }
            for &d in &active_spectators {
                cut_seen[d] = false;
                let q = self.poses[d];
                let pc_old = self.pair_cache[b][d];
                let wp_old = pc_old.well as i64;
                let ch_old = pc_old.chem;
                let lk_old = pc_old.like;
                let (wp_new_u, ch_new, pb, pd, lk_new) =
                    if norm(sub(p_new.position, q.position)) > max_reach {
                        (0, 0.0, PatchContact::default(), PatchContact::default(), 0.0)
                    } else {
                        let (w, c, pb, pd) = self.well_chem_and_patch_between(p_new, q);
                        let lk = self.like_pair_between(p_new, q);
                        (w, c, pb, pd, lk)
                    };
                if has_coop {
                    let had_patch = self.patch[b][d].s > 0.0 || self.patch[d][b].s > 0.0;
                    let has_patch = pb.s > 0.0 || pd.s > 0.0;
                    if had_patch || has_patch {
                        if !coop_vertex_seen[d] {
                            coop_vertex_seen[d] = true;
                            coop_vertices.push(d);
                        }
                        patch_updates.push((b, d, pb, pd));
                    }
                }
                let wp_new = wp_new_u as i64;
                cache_updates.push((
                    b,
                    d,
                    PairCache {
                        well: wp_new_u as u32,
                        chem: ch_new,
                        like: lk_new,
                    },
                ));
                dp += wp_new - wp_old;
                dl += lk_new - lk_old;
                dc += ch_new - ch_old;
                if let Some(beta) = fk.filter(|&b| b > 0.) {
                    let e_old =
                        -self.well.epsilon * (wp_old as f64) + self.like.weight * lk_old + ch_old;
                    let e_new =
                        -self.well.epsilon * (wp_new as f64) + self.like.weight * lk_new + ch_new;
                    fk_log_survival_diff += beta * (e_new.min(0.) - e_old.min(0.));
                }
            }
        }
        // Rigid moves only have roundoff drift; flexible pairs can form or break a contact.
        for (idx1, &(b1, p1_new)) in moves.iter().enumerate() {
            let p1_old = self.poses[b1];
            for &(b2, p2_new) in &moves[idx1 + 1..] {
                let p2_old = self.poses[b2];
                if fk.is_some() && norm(sub(p1_old.position, p2_old.position)) > max_reach {
                    continue;
                }
                let (wp12_new, ch12_new, p_b1, p_b2) =
                    self.well_chem_and_patch_between(p1_new, p2_new);
                let pc_old = self.pair_cache[b1][b2];
                let wp12_old = pc_old.well as usize;
                let ch12_old = pc_old.chem;
                let lk12_old = pc_old.like;
                let lk12_new = self.like_pair_between(p1_new, p2_new);
                cache_updates.push((
                    b1,
                    b2,
                    PairCache {
                        well: wp12_new as u32,
                        chem: ch12_new,
                        like: lk12_new,
                    },
                ));
                if has_coop {
                    let had_patch = self.patch[b1][b2].s > 0.0 || self.patch[b2][b1].s > 0.0;
                    let has_patch = p_b1.s > 0.0 || p_b2.s > 0.0;
                    if had_patch || has_patch {
                        patch_updates.push((b1, b2, p_b1, p_b2));
                    }
                }
                dp += wp12_new as i64 - wp12_old as i64;
                dl += lk12_new - lk12_old;
                dc += ch12_new - ch12_old;
            }
        }
        if has_coop {
            // Also include any spectator vertex `v` that contacts two vertices in `coop_vertices`
            // whose mutual triangle edge `(j, k)` is in `patch_updates`.
            if self.chem.coop_weights[1] != 0.0 && !patch_updates.is_empty() {
                for &(u, v, _, _) in &patch_updates {
                    for w in self.body_grid.near_within(&self.poses[u].position, max_reach) {
                        if !coop_vertex_seen[w]
                            && (self.patch[w][u].s > 0.0 || self.patch[u][w].s > 0.0)
                            && (self.patch[w][v].s > 0.0 || self.patch[v][w].s > 0.0 || self.chem.cos_sat[0] > 0.0)
                        {
                            coop_vertex_seen[w] = true;
                            coop_vertices.push(w);
                        }
                    }
                    if self.chem.cos_sat[0] > 0.0 {
                        for w in self.body_grid.near_within(&self.poses[v].position, max_reach) {
                            if !coop_vertex_seen[w]
                                && (self.patch[w][v].s > 0.0 || self.patch[v][w].s > 0.0)
                            {
                                coop_vertex_seen[w] = true;
                                coop_vertices.push(w);
                            }
                        }
                    }
                }
            }
            let coop_old = self.coop_vertices_from_matrix(&self.patch, &coop_vertices, &self.poses);
            let mut old_patches: Vec<(usize, usize, PatchContact, PatchContact)> =
                Vec::with_capacity(patch_updates.len());
            for (u, v, pu, pv) in &patch_updates {
                old_patches.push((
                    *u,
                    *v,
                    std::mem::replace(&mut self.patch[*u][*v], pu.clone()),
                    std::mem::replace(&mut self.patch[*v][*u], pv.clone()),
                ));
            }
            let mut new_poses = self.poses.clone();
            for &(b, p_new) in &moves {
                new_poses[b] = p_new;
            }
            let coop_new = self.coop_vertices_from_matrix(&self.patch, &coop_vertices, &new_poses);
            for (u, v, pu_old, pv_old) in old_patches {
                self.patch[u][v] = pu_old;
                self.patch[v][u] = pv_old;
            }
            dc += coop_new - coop_old;
        }

        let d_well = -self.well.epsilon * dp as f64;
        let update = self.solv.propose(&moves)?;
        let (dm, sums, n_entries, contact_updates) =
            self.memory_delta_multi(in_cluster, &moves, fk.is_none());
        let phases = self.phase.as_ref().map(|state| state.pair_change(self, &moves));
        let phase_delta = phases.as_ref().map_or(0., |c| c[0].energy + c[1].energy);
        let de_total = update.delta + d_well + self.like.weight * dl + dc + phase_delta;
        let log_acc = memory_core::log_ratio(de_total - fk_log_survival_diff, dm, log_q_ratio);
        ensure!(!log_acc.is_nan(), "NaN cluster move acceptance");
        if accept_log_ratio(log_acc, rng) {
            self.solv.commit(update);
            self.pair_count += dp;
            self.like_sum += dl;
            self.chem_sum += dc;
            for (u, v, pc) in cache_updates {
                self.pair_cache[u][v] = pc;
                self.pair_cache[v][u] = pc;
            }
            if has_coop {
                for (u, v, pu, pv) in patch_updates {
                    self.patch[u][v] = pu;
                    self.patch[v][u] = pv;
                }
            }
            if let Some(changes) = phases {
                let state = self.phase.as_mut().unwrap();
                for (&(b, _), change) in moves.iter().zip(changes) {
                    state.commit(b, change);
                }
            }
            for (b, p_new) in moves {
                let old_pos = self.poses[b].position;
                self.body_grid.relocate(b, &old_pos, &p_new.position);
                self.poses[b] = p_new;
                self.placed[b] = Placed::new(p_new);
            }
            self.commit_memory_multi(sums, n_entries, &contact_updates);
            self.stats.accepted += 1;
            return Ok(true);
        }
        Ok(false)
    }

    /// Proper centered half-turn GCA step (`spherical::HalfTurn` + Fortuin-Kasteleyn bonds +
    /// residual morphometric solvation gate, `formal/ReversibleSampling/FkClusterMove.lean`):
    ///
    /// 1. Draw an isotropic axis `u` on `S^2` and construct the chirality-preserving involution
    ///    `T_u(r) = 2 u (u . r) - r`.
    /// 2. Link pairs `(i, j)` that would hard-overlap across `old[i]` and `shadow[j]` (`p = 1`).
    /// 3. For non-overlapping pairs `(i, j)`, compute `dE_ij = E_pair(old[i], shadow[j]) - E_pair(old[i], old[j])`
    ///    and link `(i, j)` with FK probability `p_ij = max(0, 1 - exp(-fk_beta * dE_ij))`.
    /// 4. Partition into connected components. Any component containing a fixed seed body is
    ///    pinned (`flip = false`); each mobile component flips independently with probability 1/2.
    /// 5. Gate the collective move by the exact residual energy change (including many-body
    ///    morphometric solvation `self.solv.propose(&moves)` and Poisson memory `dm`).
    pub fn step_gca(&mut self, rng: &mut StdRng, fk_beta: f64) -> Result<bool> {
        ensure!(self.phase.is_none(), "internal phases require single-body moves");
        let n = self.poses.len();
        let free: Vec<usize> = (0..n).filter(|&b| !self.fixed[b]).collect();
        ensure!(!free.is_empty(), "no mobile body");
        let b0 = free[rng.random_range(0..free.len())];
        self.stats.gca_attempts += 1;
        let axis: Vec3 = loop {
            let v: Vec3 = std::array::from_fn(|_| StandardNormal.sample(rng));
            let len = norm(v);
            if len > 1e-12 {
                break v.map(|x| x / len);
            }
        };
        let transform = crate::spherical::HalfTurn::new(axis)?;

        let hard_reach = 2. * self.tree.bound;
        let max_chem_cut = if self.chem.has_cooperativity() {
            8.0
        } else if self.chem.has_solvation() {
            6.6
        } else {
            5.25
        };
        let like_reach = 2. * self.charge_extent + self.like.cutoff;
        let max_reach = (2. * self.tree.bound
            + self
                .well
                .width
                .max(self.like.cutoff)
                .max(max_chem_cut)
                .max(6.0))
        .max(like_reach);

        let mut in_cluster = vec![false; n];
        in_cluster[b0] = true;
        let mut moves = vec![(b0, transform.apply(self.poses[b0]))];
        let mut queue = std::collections::VecDeque::from([(b0, moves[0].1)]);
        let mut pinned = false;
        let mut gca_seen = vec![false; n];
        let mut cross_cache: Vec<(usize, usize, usize, f64, PatchContact, PatchContact, f64)> =
            Vec::new();

        while let Some((u, pu_new)) = queue.pop_front() {
            let pu_old = self.poses[u];
            let placed_u_new = Placed::new(pu_new);
            let mut candidates = Vec::new();
            for v in self.body_grid.near_within(&pu_old.position, max_reach) {
                if !in_cluster[v] && !gca_seen[v] {
                    gca_seen[v] = true;
                    candidates.push(v);
                }
            }
            // Because `HalfTurn` is an involution isometry (`||T(a) - b|| == ||a - T(b)||`),
            // `||pu_old - pv_new|| == ||pu_new - pv_old||`, so querying `body_grid` around
            // `pu_new.position` finds all bodies `v` whose shadow `pv_new` is within `max_reach` of `pu_old`.
            for v in self.body_grid.near_within(&pu_new.position, max_reach) {
                if !in_cluster[v] && !gca_seen[v] {
                    gca_seen[v] = true;
                    candidates.push(v);
                }
            }
            for &v in &candidates {
                gca_seen[v] = false;
                let pv_old = self.poses[v];
                let d_old = norm(sub(pu_old.position, pv_old.position));
                let d_cross = norm(sub(pu_new.position, pv_old.position));
                if d_old > max_reach && d_cross > max_reach {
                    continue;
                }
                let mut bonded = false;
                if d_cross <= hard_reach && self.tree.overlaps(&placed_u_new, &self.placed[v]) {
                    bonded = true;
                }
                if !bonded && fk_beta > 0. {
                    let pc_old = self.pair_cache[u][v];
                    let e_old = -self.well.epsilon * (pc_old.well as f64)
                        + self.like.weight * pc_old.like
                        + pc_old.chem;
                    if d_cross > max_reach {
                        // e_cross == 0 since ||pu_new - pv_old|| > max_reach.
                        let de = -e_old;
                        if de > 0. {
                            let p_bond = physics_core::bond(fk_beta, -de);
                            if rng.random::<f64>() < p_bond {
                                bonded = true;
                            }
                        }
                    } else {
                        let (wp_c, ch_c, pu_c, pv_c) =
                            self.well_chem_and_patch_between(pu_new, pv_old);
                        let lk_c = self.like_pair_between(pu_new, pv_old);
                        let e_cross =
                            -self.well.epsilon * (wp_c as f64) + self.like.weight * lk_c + ch_c;
                        let de = e_cross - e_old;
                        if de > 0. {
                            let p_bond = physics_core::bond(fk_beta, -de);
                            if rng.random::<f64>() < p_bond {
                                bonded = true;
                            }
                        }
                        if !bonded {
                            cross_cache.push((u, v, wp_c, ch_c, pu_c, pv_c, lk_c));
                        }
                    }
                }
                if bonded {
                    if self.fixed[v] {
                        pinned = true;
                        break;
                    }
                    in_cluster[v] = true;
                    let pv_new = transform.apply(pv_old);
                    moves.push((v, pv_new));
                    queue.push_back((v, pv_new));
                }
            }
            if pinned {
                break;
            }
        }

        if pinned {
            return Ok(false);
        }
        moves.sort_unstable_by_key(|&(i, _)| i);

        self.stats.attempts += 1;
        for &(_, p_new) in &moves {
            if !self.wall.contains(p_new) {
                self.stats.wall_rejected += 1;
                return Ok(false);
            }
        }

        // Fast sparse path when the GCA component is a singleton `{b0}`.
        if moves.len() == 1 {
            let new_b0 = moves[0].1;
            let old_b0 = self.poses[b0];
            if !self.hard_valid(b0, new_b0) {
                self.stats.hard_rejected += 1;
                return Ok(false);
            }
            let has_coop = self.chem.has_cooperativity();
            let mut old_neighbors = Vec::new();
            let mut wp_old = 0usize;
            let mut ch_old_pair = 0.0f64;
            let mut old_coop_contacts = Vec::new();
            for c in self.body_grid.near(&old_b0.position) {
                if c != b0 {
                    old_neighbors.push(c);
                    let pc = self.pair_cache[b0][c];
                    wp_old += pc.well as usize;
                    ch_old_pair += pc.chem;
                    if has_coop && (self.patch[b0][c].s > 0.0 || self.patch[c][b0].s > 0.0) {
                        old_coop_contacts.push((
                            c,
                            self.patch[b0][c].clone(),
                            self.patch[c][b0].clone(),
                        ));
                    }
                }
            }
            let mut wp_new = 0usize;
            let mut ch_new_pair = 0.0f64;
            let mut new_pairs = Vec::new();
            let mut new_coop_contacts = Vec::new();
            for c in self.body_grid.near(&new_b0.position) {
                if c != b0 {
                    let (w_pq, c_pq, pb, pc) =
                        if let Some(idx) = cross_cache.iter().position(|x| x.0 == b0 && x.1 == c) {
                            let (_, _, w, ch, pb, pc, _) = cross_cache.swap_remove(idx);
                            (w, ch, pb, pc)
                        } else {
                            self.well_chem_and_patch_between(new_b0, self.poses[c])
                        };
                    wp_new += w_pq;
                    ch_new_pair += c_pq;
                    if has_coop && (pb.s > 0.0 || pc.s > 0.0) {
                        new_coop_contacts.push((c, pb.clone(), pc.clone()));
                    }
                    if w_pq > 0 || c_pq != 0.0 || (has_coop && (pb.s > 0.0 || pc.s > 0.0)) {
                        new_pairs.push((c, w_pq as u32, c_pq, pb, pc));
                    }
                }
            }
            let coop_delta = if has_coop {
                self.coop_single_body_sparse(b0, new_b0, &new_coop_contacts)
                    - self.coop_single_body_sparse(b0, old_b0, &old_coop_contacts)
            } else {
                0.0
            };
            let delta = SingleBodyDelta {
                phase: None,
                dp_well: wp_new as i64 - wp_old as i64,
                dc_chem: (ch_new_pair - ch_old_pair) + coop_delta,
                old_neighbors,
                new_pairs,
            };
            let d_well = -self.well.epsilon * delta.dp_well as f64;
            let (dl, old_likes, new_likes) = self.single_body_like_delta(b0, old_b0, new_b0);
            let fk_log_survival_diff = if fk_beta > 0. {
                fk_beta
                    * (-self.well.epsilon * (delta.dp_well as f64)
                        + self.like.weight * dl
                        + (ch_new_pair - ch_old_pair))
            } else {
                0.
            };
            let update = self.solv.propose(&moves)?;
            let (dm, sums, n_entries, partners) = self.memory_delta(b0, new_b0);
            let de_total = update.delta + d_well + self.like.weight * dl + delta.dc_chem;
            let log_acc = memory_core::log_ratio(de_total - fk_log_survival_diff, dm, 0.);
            ensure!(!log_acc.is_nan(), "NaN GCA acceptance");
            if accept_log_ratio(log_acc, rng) {
                self.solv.commit(update);
                self.pair_count += delta.dp_well;
                self.like_sum += dl;
                self.chem_sum += delta.dc_chem;
                self.commit_single_body_delta(b0, delta, &old_likes, &new_likes);
                self.body_grid.relocate(b0, &old_b0.position, &new_b0.position);
                self.poses[b0] = new_b0;
                self.placed[b0] = Placed::new(new_b0);
                self.commit_memory(b0, old_b0.position, sums, n_entries, &partners);
                self.stats.accepted += 1;
                self.stats.gca_accepted += 1;
                self.stats.gca_moved_bodies += 1;
                return Ok(true);
            }
            return Ok(false);
        }

        let mut dp: i64 = 0;
        let mut dl: f64 = 0.;
        let mut dc: f64 = 0.;
        let mut fk_log_survival_diff = 0.;

        let has_coop = self.chem.has_cooperativity();
        let mut patch_updates: Vec<(usize, usize, PatchContact, PatchContact)> = Vec::new();
        let mut cache_updates: Vec<(usize, usize, PairCache)> = Vec::new();
        let mut cut_seen = vec![false; n];
        let mut coop_vertex_seen = vec![false; n];
        let mut coop_vertices: Vec<usize> = Vec::new();
        if has_coop {
            for &(b, _) in &moves {
                coop_vertex_seen[b] = true;
                coop_vertices.push(b);
            }
        }

        for &(b, p_new) in &moves {
            let p_old = self.poses[b];
            let mut active_spectators = Vec::new();
            for d in self.body_grid.near_within(&p_old.position, max_reach) {
                if !in_cluster[d] && !cut_seen[d] {
                    let pc = self.pair_cache[b][d];
                    if pc.well != 0
                        || pc.chem != 0.0
                        || pc.like != 0.0
                        || (has_coop && (self.patch[b][d].s > 0.0 || self.patch[d][b].s > 0.0))
                    {
                        cut_seen[d] = true;
                        active_spectators.push(d);
                    }
                }
            }
            for d in self.body_grid.near_within(&p_new.position, max_reach) {
                if !in_cluster[d] && !cut_seen[d] {
                    cut_seen[d] = true;
                    active_spectators.push(d);
                }
            }
            for &d in &active_spectators {
                cut_seen[d] = false;
                let q_old = self.poses[d];
                let pc_old = self.pair_cache[b][d];
                let wp_old = pc_old.well as i64;
                let ch_old = pc_old.chem;
                let lk_old = pc_old.like;
                let (wp_new_u, ch_new, pb, pd, lk_new) = if let Some(idx) =
                    cross_cache.iter().position(|x| x.0 == b && x.1 == d)
                {
                    let (_, _, w, c, pb, pd, lk) = cross_cache.swap_remove(idx);
                    (w, c, pb, pd, lk)
                } else if norm(sub(p_new.position, q_old.position)) > max_reach {
                    (0, 0.0, PatchContact::default(), PatchContact::default(), 0.0)
                } else {
                    let (w, c, pb, pd) = self.well_chem_and_patch_between(p_new, q_old);
                    let lk = self.like_pair_between(p_new, q_old);
                    (w, c, pb, pd, lk)
                };
                if has_coop {
                    let had_patch = self.patch[b][d].s > 0.0 || self.patch[d][b].s > 0.0;
                    let has_patch = pb.s > 0.0 || pd.s > 0.0;
                    if had_patch || has_patch {
                        if !coop_vertex_seen[d] {
                            coop_vertex_seen[d] = true;
                            coop_vertices.push(d);
                        }
                        patch_updates.push((b, d, pb, pd));
                    }
                }
                let wp_new = wp_new_u as i64;
                cache_updates.push((
                    b,
                    d,
                    PairCache {
                        well: wp_new_u as u32,
                        chem: ch_new,
                        like: lk_new,
                    },
                ));
                dp += wp_new - wp_old;
                dl += lk_new - lk_old;
                dc += ch_new - ch_old;
                if fk_beta > 0. {
                    let e_old =
                        -self.well.epsilon * (wp_old as f64) + self.like.weight * lk_old + ch_old;
                    let e_cross =
                        -self.well.epsilon * (wp_new as f64) + self.like.weight * lk_new + ch_new;
                    let de = e_cross - e_old;
                    // Forward survival contributed -fk_beta * max(0, de);
                    // Reverse survival contributes -fk_beta * max(0, -de).
                    // Ratio P_surv(rev) / P_surv(fwd) = exp(fk_beta * de).
                    fk_log_survival_diff += fk_beta * de;
                }
            }
        }
        for (idx1, &(b1, p1_new)) in moves.iter().enumerate() {
            let p1_old = self.poses[b1];
            for &(b2, p2_new) in &moves[idx1 + 1..] {
                let p2_old = self.poses[b2];
                if norm(sub(p1_old.position, p2_old.position)) > max_reach {
                    continue;
                }
                let (wp12_new, ch12_new, p_b1, p_b2) =
                    self.well_chem_and_patch_between(p1_new, p2_new);
                let pc_old = self.pair_cache[b1][b2];
                let wp12_old = pc_old.well as usize;
                let ch12_old = pc_old.chem;
                let lk12_old = pc_old.like;
                let lk12_new = self.like_pair_between(p1_new, p2_new);
                cache_updates.push((
                    b1,
                    b2,
                    PairCache {
                        well: wp12_new as u32,
                        chem: ch12_new,
                        like: lk12_new,
                    },
                ));
                if has_coop {
                    let had_patch = self.patch[b1][b2].s > 0.0 || self.patch[b2][b1].s > 0.0;
                    let has_patch = p_b1.s > 0.0 || p_b2.s > 0.0;
                    if had_patch || has_patch {
                        patch_updates.push((b1, b2, p_b1, p_b2));
                    }
                }
                dp += wp12_new as i64 - wp12_old as i64;
                dl += lk12_new - lk12_old;
                dc += ch12_new - ch12_old;
            }
        }
        if has_coop {
            if self.chem.coop_weights[1] != 0.0 && !patch_updates.is_empty() {
                for &(u, v, _, _) in &patch_updates {
                    for w in self.body_grid.near_within(&self.poses[u].position, max_reach) {
                        if !coop_vertex_seen[w]
                            && (self.patch[w][u].s > 0.0 || self.patch[u][w].s > 0.0)
                            && (self.patch[w][v].s > 0.0 || self.patch[v][w].s > 0.0 || self.chem.cos_sat[0] > 0.0)
                        {
                            coop_vertex_seen[w] = true;
                            coop_vertices.push(w);
                        }
                    }
                    if self.chem.cos_sat[0] > 0.0 {
                        for w in self.body_grid.near_within(&self.poses[v].position, max_reach) {
                            if !coop_vertex_seen[w]
                                && (self.patch[w][v].s > 0.0 || self.patch[v][w].s > 0.0)
                            {
                                coop_vertex_seen[w] = true;
                                coop_vertices.push(w);
                            }
                        }
                    }
                }
            }
            let coop_old = self.coop_vertices_from_matrix(&self.patch, &coop_vertices, &self.poses);
            let mut old_patches: Vec<(usize, usize, PatchContact, PatchContact)> =
                Vec::with_capacity(patch_updates.len());
            for (u, v, pu, pv) in &patch_updates {
                old_patches.push((
                    *u,
                    *v,
                    std::mem::replace(&mut self.patch[*u][*v], pu.clone()),
                    std::mem::replace(&mut self.patch[*v][*u], pv.clone()),
                ));
            }
            let mut new_poses = self.poses.clone();
            for &(b, p_new) in &moves {
                new_poses[b] = p_new;
            }
            let coop_new = self.coop_vertices_from_matrix(&self.patch, &coop_vertices, &new_poses);
            for (u, v, pu_old, pv_old) in old_patches {
                self.patch[u][v] = pu_old;
                self.patch[v][u] = pv_old;
            }
            dc += coop_new - coop_old;
        }

        let d_well = -self.well.epsilon * dp as f64;
        let update = self.solv.propose(&moves)?;
        let (dm, sums, n_entries, contact_updates) = self.memory_delta_multi(&in_cluster, &moves, false);
        let de_total = update.delta + d_well + self.like.weight * dl + dc;
        let log_acc = memory_core::log_ratio(de_total - fk_log_survival_diff, dm, 0.);
        ensure!(!log_acc.is_nan(), "NaN GCA acceptance");
        if accept_log_ratio(log_acc, rng) {
            let moved_count = moves.len() as u64;
            self.solv.commit(update);
            self.pair_count += dp;
            self.like_sum += dl;
            self.chem_sum += dc;
            for (u, v, pc) in cache_updates {
                self.pair_cache[u][v] = pc;
                self.pair_cache[v][u] = pc;
            }
            if has_coop {
                for (u, v, pu, pv) in patch_updates {
                    self.patch[u][v] = pu;
                    self.patch[v][u] = pv;
                }
            }
            for (b, p_new) in moves {
                let old_pos = self.poses[b].position;
                self.body_grid.relocate(b, &old_pos, &p_new.position);
                self.poses[b] = p_new;
                self.placed[b] = Placed::new(p_new);
            }
            self.commit_memory_multi(sums, n_entries, &contact_updates);
            self.stats.accepted += 1;
            self.stats.gca_accepted += 1;
            self.stats.gca_moved_bodies += moved_count;
            return Ok(true);
        }
        Ok(false)
    }

    /// Cumulative wall-center shift (`p_coordinate = p_sphere + coordinate_wall_center`).
    pub fn coordinate_wall_center(&self) -> Vec3 {
        self.coordinate_wall_center
    }

    /// Common-translation chord move (`Container::center_shift`) of all bodies (including the
    /// seed) inside the spherical vessel. Preserves all pairwise relative poses and energies
    /// exactly (`dE = 0`, rejection-free), shifting the seed off the sphere origin so subsequent
    /// centered `HalfTurn` GCA flips (`step_gca`) can transport oligomers radially.
    pub fn step_center_shift(&mut self, rng: &mut StdRng) -> Result<bool> {
        self.stats.center_shift_attempts += 1;
        let direction: Vec3 = loop {
            let v: Vec3 = std::array::from_fn(|_| StandardNormal.sample(rng));
            let len = norm(v);
            if len > 1e-12 {
                break v.map(|x| x / len);
            }
        };
        let open_u = ((rng.random::<u64>() >> 12) as f64 + 0.5) / 4503599627370496.;
        let outcome = self.wall.center_shift(&mut self.poses, direction, open_u)?;
        if outcome.degenerate {
            return Ok(false);
        }
        for (b, &p) in self.poses.iter().enumerate() {
            self.placed[b] = Placed::new(p);
        }
        self.rebuild_body_grid();
        self.solv.translate_all(&self.poses);
        self.coordinate_wall_center = sub(self.coordinate_wall_center, outcome.displacement);
        self.stats.center_shift_accepted += 1;
        Ok(true)
    }

    /// Recompute both energies from scratch (for checks).
    pub fn recompute(&self) -> (f64, f64) {
        let mut pairs = 0.;
        for a in 0..self.poses.len() {
            pairs += self.well_pairs(a, self.poses[a]) as f64;
        }
        (self.solv.recompute(), -self.well.epsilon * pairs / 2.)
    }

    /// Recompute the like-charge energy from scratch (for checks).
    pub fn recompute_like(&self) -> f64 {
        let sum: f64 = (0..self.poses.len())
            .map(|a| self.like_pairs(a, self.poses[a]))
            .sum();
        self.like.weight * sum / 2.
    }

    /// Recompute the chemistry residual energy from scratch (for checks).
    pub fn recompute_chem(&self) -> f64 {
        let sum: f64 = (0..self.poses.len())
            .map(|a| self.chem_pairs(a, self.poses[a]))
            .sum();
        let coop = if self.chem.has_cooperativity() {
            let n = self.poses.len();
            let mut mat = vec![vec![PatchContact::default(); n]; n];
            for a in 0..n {
                for b in a + 1..n {
                    let (pa, pb) = self.patch_pair_between(self.poses[a], self.poses[b]);
                    mat[a][b] = pa;
                    mat[b][a] = pb;
                }
            }
            self.coop_total_from_matrix(&mat, &self.poses)
        } else {
            0.0
        };
        sum / 2. + coop
    }
}

/// Uniform scale of a vector, re-exported for callers building start states.
pub fn scaled(v: Vec3, s: f64) -> Vec3 {
    scale(v, s)
}

pub mod crystal_balance;
mod internal_phase;
mod repeat;
pub mod periodic_crystal;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Atom, Shape};
    use crate::morphometry::union_measures;
    use crate::solvation::GaussConvention;
    use rand::SeedableRng;

    /// One fixed ball at the centre and one mobile ball in a spherical vessel: the
    /// sampled centre distance must follow d^2 exp(-beta E(d)) on [2 r, R - r], with E
    /// from the exact two-ball union measures plus the square well.
    #[test]
    fn two_ball_distance_distribution_is_exact() {
        let r = 1.0;
        let probe = 1.4;
        let shape = Shape {
            atom_names: vec![],
            name: "ball".into(),
            volume: 4. / 3. * std::f64::consts::PI,
            atoms: vec![Atom {
                center: [0.; 3],
                radius: r,
            }],
        };
        let tree = SphereTree::new(shape).unwrap();
        let wall = Container::new(7.0, &tree).unwrap();
        let model = SolvationModel {
            probe,
            pressure: 0.209,
            coefficients: vec![[-0.1564, 0.1362, -0.0369]],
            atom_types: vec![0],
            gauss_convention: GaussConvention::PatchGaussBonnet,
        };
        let well = SquareWell {
            epsilon: 1.2,
            width: 0.6,
        };
        let start = vec![
            Pose {
                position: [0.; 3],
                orientation: [1., 0., 0., 0.],
            },
            Pose {
                position: [4., 0., 0.],
                orientation: [1., 0., 0., 0.],
            },
        ];
        let mut mc =
            MorphMc::new(tree, wall, model.clone(), well, start, vec![true, false]).unwrap();
        let energy = |d: f64| {
            let rr = r + probe;
            let one = union_measures(&[[0.; 3]], &[rr]).unwrap();
            let two = union_measures(&[[0.; 3], [d, 0., 0.]], &[rr, rr]).unwrap();
            let c = model.coefficients[0];
            let f = |m: &crate::morphometry::UnionMeasures| {
                model.pressure * m.volume + c[0] * m.area + c[1] * m.mean + c[2] * m.gauss
            };
            let sw = if d < 2. * r + well.width {
                -well.epsilon
            } else {
                0.
            };
            f(&two) - 2. * f(&one) + sw
        };
        let (lo, hi) = (2. * r, 7.0 - r);
        let bins = 20;
        // Expected bin probabilities by fine quadrature of d^2 exp(-E).
        let mut expect = vec![0.; bins];
        let fine = 4000;
        for k in 0..fine {
            let d = lo + (k as f64 + 0.5) * (hi - lo) / fine as f64;
            expect[((d - lo) / (hi - lo) * bins as f64) as usize] += d * d * (-energy(d)).exp();
        }
        let z: f64 = expect.iter().sum();
        expect.iter_mut().for_each(|e| *e /= z);
        let mut rng = StdRng::seed_from_u64(3);
        let mv = MoveSettings {
            translation: 0.6,
            rotation: 0.3,
            reinsertion_probability: 0.3,
        };
        let mut hist = vec![0u64; bins];
        let (burn, n) = (5_000, 400_000);
        for t in 0..burn + n {
            mc.step(&mut rng, mv).unwrap();
            if t >= burn {
                let d = norm(mc.poses()[1].position);
                hist[(((d - lo) / (hi - lo) * bins as f64) as usize).min(bins - 1)] += 1;
            }
        }
        let (sf, sw) = mc.recompute();
        assert!((sf - mc.solvation_energy()).abs() < 1e-8 && (sw - mc.well_energy()).abs() < 1e-12);
        // Correlated samples: compare with a generous binomial tolerance.
        for k in 0..bins {
            eprintln!(
                "bin {k:2}: sampled {:.4} expected {:.4}",
                hist[k] as f64 / n as f64,
                expect[k]
            );
        }
        for k in 0..bins {
            let p = hist[k] as f64 / n as f64;
            let sd = (expect[k] * (1. - expect[k]) / n as f64).sqrt();
            let _ = sd;
            assert!(
                (p - expect[k]).abs() < 2.5e-3,
                "bin {k}: sampled {p:.4}, expected {:.4}",
                expect[k]
            );
        }
        assert!(
            expect[0] > 0.05,
            "contact bin must carry weight: {}",
            expect[0]
        );

        // Same target with docking proposals mixed in: Q at both endpoints must keep it exact.
        let dock = DockSettings {
            learned: None,
            library: false,
            memory_only: false,
            library_beta: 0.,
            components: vec![Pose {
                position: [2.4, 0., 0.],
                orientation: [1., 0., 0., 0.],
            }],
            sigma_translation: 0.3,
            sigma_rotation: 0.2,
            uniform_weight: 0.3,
        };
        let mut hist = vec![0u64; bins];
        for t in 0..burn + n {
            if t % 2 == 0 {
                mc.step_dock(&mut rng, &dock).unwrap();
            } else {
                mc.step(&mut rng, mv).unwrap();
            }
            if t >= burn {
                let d = norm(mc.poses()[1].position);
                hist[(((d - lo) / (hi - lo) * bins as f64) as usize).min(bins - 1)] += 1;
            }
        }
        assert!(
            mc.stats.dock_accepted > 10_000,
            "docking must be accepted: {:?}",
            mc.stats
        );
        for k in 0..bins {
            let p = hist[k] as f64 / n as f64;
            eprintln!("dock bin {k:2}: sampled {p:.4} expected {:.4}", expect[k]);
            assert!(
                (p - expect[k]).abs() < 2.5e-3,
                "dock bin {k}: sampled {p:.4}, expected {:.4}",
                expect[k]
            );
        }
    }
    /// Two balls, each carrying one like-charged group: the penalty is a step
    /// weight f^2 [d < cutoff] on top of solvation and well; local and docking moves.
    #[test]
    fn like_charge_two_ball_distribution_is_exact() {
        let r = 1.0;
        let probe = 1.4;
        let shape = Shape {
            atom_names: vec![],
            name: "ball".into(),
            volume: 4. / 3. * std::f64::consts::PI,
            atoms: vec![Atom {
                center: [0.; 3],
                radius: r,
            }],
        };
        let tree = SphereTree::new(shape).unwrap();
        let wall = Container::new(7.0, &tree).unwrap();
        let model = SolvationModel {
            probe,
            pressure: 0.209,
            coefficients: vec![[-0.1564, 0.1362, -0.0369]],
            atom_types: vec![0],
            gauss_convention: GaussConvention::PatchGaussBonnet,
        };
        let well = SquareWell {
            epsilon: 1.2,
            width: 0.6,
        };
        let like = LikeCharge {
            weight: 2.5,
            cutoff: 3.4,
            groups: vec![ChargeGroup {
                atoms: vec![0],
                sign: 1,
                fraction: 0.8,
            }],
        };
        let start = vec![
            Pose {
                position: [0.; 3],
                orientation: [1., 0., 0., 0.],
            },
            Pose {
                position: [4., 0., 0.],
                orientation: [1., 0., 0., 0.],
            },
        ];
        let mut mc = MorphMc::new(tree, wall, model.clone(), well, start, vec![true, false])
            .unwrap()
            .with_like_charge(like.clone())
            .unwrap();
        let energy = |d: f64| {
            let rr = r + probe;
            let one = union_measures(&[[0.; 3]], &[rr]).unwrap();
            let two = union_measures(&[[0.; 3], [d, 0., 0.]], &[rr, rr]).unwrap();
            let c = model.coefficients[0];
            let f = |m: &crate::morphometry::UnionMeasures| {
                model.pressure * m.volume + c[0] * m.area + c[1] * m.mean + c[2] * m.gauss
            };
            let sw = if d < 2. * r + well.width {
                -well.epsilon
            } else {
                0.
            };
            let lc = if d < like.cutoff {
                like.weight * 0.64
            } else {
                0.
            };
            f(&two) - 2. * f(&one) + sw + lc
        };
        let (lo, hi) = (2. * r, 7.0 - r);
        let bins = 20;
        let mut expect = vec![0.; bins];
        let fine = 4000;
        for k in 0..fine {
            let d = lo + (k as f64 + 0.5) * (hi - lo) / fine as f64;
            expect[((d - lo) / (hi - lo) * bins as f64) as usize] += d * d * (-energy(d)).exp();
        }
        let z: f64 = expect.iter().sum();
        expect.iter_mut().for_each(|e| *e /= z);
        let mv = MoveSettings {
            translation: 0.6,
            rotation: 0.3,
            reinsertion_probability: 0.3,
        };
        let dock = DockSettings {
            learned: None,
            library: false,
            memory_only: false,
            library_beta: 0.,
            components: vec![Pose {
                position: [2.4, 0., 0.],
                orientation: [1., 0., 0., 0.],
            }],
            sigma_translation: 0.3,
            sigma_rotation: 0.2,
            uniform_weight: 0.3,
        };
        let mut rng = StdRng::seed_from_u64(5);
        let mut hist = vec![0u64; bins];
        let (burn, n) = (5_000, 600_000);
        for t in 0..burn + n {
            if t % 2 == 0 {
                mc.step_dock(&mut rng, &dock).unwrap();
            } else {
                mc.step(&mut rng, mv).unwrap();
            }
            if t >= burn {
                let d = norm(mc.poses()[1].position);
                hist[(((d - lo) / (hi - lo) * bins as f64) as usize).min(bins - 1)] += 1;
            }
        }
        assert!((mc.recompute_like() - mc.like_energy()).abs() < 1e-9);
        for k in 0..bins {
            let p = hist[k] as f64 / n as f64;
            eprintln!("like bin {k:2}: sampled {p:.4} expected {:.4}", expect[k]);
            assert!(
                (p - expect[k]).abs() < 2.5e-3,
                "like bin {k}: sampled {p:.4}, expected {:.4}",
                expect[k]
            );
        }
    }

    /// Three balls (one fixed, two mobile): library docking (proposals from the contact of the
    /// two bodies not being moved) must sample the same distribution as local moves alone.
    /// Compared: histograms of d(0,1), d(0,2) and d(1,2), and the contact fraction.
    #[test]
    fn library_docking_matches_local_moves() {
        let r = 1.0;
        let shape = Shape {
            atom_names: vec![],
            name: "ball".into(),
            volume: 4. / 3. * std::f64::consts::PI,
            atoms: vec![Atom {
                center: [0.; 3],
                radius: r,
            }],
        };
        let model = SolvationModel {
            probe: 1.4,
            pressure: 0.209,
            coefficients: vec![[-0.1564, 0.1362, -0.0369]],
            atom_types: vec![0],
            gauss_convention: GaussConvention::PatchGaussBonnet,
        };
        let well = SquareWell {
            epsilon: 1.5,
            width: 0.6,
        };
        let start = vec![
            Pose {
                position: [0.; 3],
                orientation: [1., 0., 0., 0.],
            },
            Pose {
                position: [3., 0., 0.],
                orientation: [1., 0., 0., 0.],
            },
            Pose {
                position: [-3., 0., 0.],
                orientation: [1., 0., 0., 0.],
            },
        ];
        let make = || {
            let tree = SphereTree::new(shape.clone()).unwrap();
            let wall = Container::new(5.0, &tree).unwrap();
            MorphMc::new(tree, wall, model.clone(), well, start.clone(), vec![true, false, false])
                .unwrap()
                .with_contact_library(0.6)
                .unwrap()
        };
        let mv = MoveSettings {
            translation: 0.5,
            rotation: 0.3,
            reinsertion_probability: 0.2,
        };
        let dock = DockSettings {
            learned: None,
            library: true,
            memory_only: false,
            library_beta: 0.,
            components: Vec::new(),
            sigma_translation: 0.3,
            sigma_rotation: 0.3,
            uniform_weight: 0.3,
        };
        let (bins, lo, hi) = (12usize, 2.0, 8.0);
        let observe = |mc: &MorphMc, h: &mut Vec<u64>, contacts: &mut u64| {
            let p = mc.poses();
            for (k, (i, j)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
                let d = norm(sub(p[i].position, p[j].position));
                let bin = (((d - lo) / (hi - lo) * bins as f64) as usize).min(bins - 1);
                h[k * bins + bin] += 1;
            }
            *contacts += mc.contact_count() as u64;
        };
        let (burn, n) = (10_000, 1_500_000);
        let mut out = Vec::new();
        for (seed, with_dock) in [(11u64, false), (12, true)] {
            let mut mc = make();
            let mut rng = StdRng::seed_from_u64(seed);
            let mut h = vec![0u64; 3 * bins];
            let mut contacts = 0u64;
            for t in 0..burn + n {
                if with_dock && t % 2 == 0 {
                    mc.step_dock(&mut rng, &dock).unwrap();
                } else {
                    mc.step(&mut rng, mv).unwrap();
                }
                if t >= burn {
                    observe(&mc, &mut h, &mut contacts);
                }
            }
            if with_dock {
                assert!(
                    mc.stats.dock_accepted > 20_000,
                    "library docking must be accepted: {:?}",
                    mc.stats
                );
            }
            // The cached contact matrix must equal a fresh evaluation.
            let fresh = make();
            let mut check = fresh;
            check.poses = mc.poses.clone();
            check.placed = mc.placed.clone();
            let check = check.with_contact_library(0.6).unwrap();
            assert_eq!(check.contact, mc.contact, "cached contacts differ from recomputed");
            out.push((h, contacts as f64 / n as f64));
        }
        let (ha, ca) = &out[0];
        let (hb, cb) = &out[1];
        eprintln!("mean contacts: local {ca:.4}, with library docking {cb:.4}");
        for k in 0..3 * bins {
            let (pa, pb) = (ha[k] as f64 / n as f64, hb[k] as f64 / n as f64);
            eprintln!("bin {k:2}: local {pa:.4} library {pb:.4}");
            assert!(
                (pa - pb).abs() < 6e-3,
                "bin {k}: local {pa:.4} vs library docking {pb:.4}"
            );
        }
        assert!((ca - cb).abs() < 0.02, "contact fraction {ca:.4} vs {cb:.4}");
        assert!(*ca > 0.1, "contacts must carry weight: {ca}");
    }

    #[test]
    fn memory_births_follow_unconditioned_mixture() {
        let mut rng = StdRng::seed_from_u64(281);
        let s = MemorySettings {
            lambda_floor: 1.,
            lambda_prior: 1.,
            lambda: 1.,
            death: 0.1,
            sigma_translation: 0.1,
            sigma_rotation: 5f64.to_radians(),
            floor_sigma: 0.1,
        };
        let g = Pose { position: [2., 0., 0.], orientation: [1., 0., 0., 0.] };
        let p = Pose { position: [-2., 0., 0.], ..g };
        let mut bins = [0; 6];
        for _ in 0..30000 {
            let m = s.draw(&mut rng, &[g], &[(p, 1.)]);
            // For two unit balls the inner halves include steric clashes.
            let x = m.position[0];
            bins[[-2., -1., 0., 1., 2.].partition_point(|&t| t < x)] += 1;
        }
        assert!(bins.iter().all(|&n| (4600..5400).contains(&n)), "{bins:?}");
        let tail = Pose { position: [3.3, 0., 0.], ..g };
        assert!(s.kernel(tail, g) > 0.);
    }

    /// Finite memory: with slot refreshes and library+memory docking, the x-marginal must
    /// equal the local-move distribution (three balls), and the cached kernel sums must equal
    /// a fresh evaluation.
    #[test]
    fn memory_keeps_marginal() {
        let r = 1.0;
        let shape = Shape {
            atom_names: vec![],
            name: "ball".into(),
            volume: 4. / 3. * std::f64::consts::PI,
            atoms: vec![Atom {
                center: [0.; 3],
                radius: r,
            }],
        };
        let model = SolvationModel {
            probe: 1.4,
            pressure: 0.209,
            coefficients: vec![[-0.1564, 0.1362, -0.0369]],
            atom_types: vec![0],
            gauss_convention: GaussConvention::PatchGaussBonnet,
        };
        let well = SquareWell {
            epsilon: 1.5,
            width: 0.6,
        };
        let start = vec![
            Pose {
                position: [0.; 3],
                orientation: [1., 0., 0., 0.],
            },
            Pose {
                position: [3., 0., 0.],
                orientation: [1., 0., 0., 0.],
            },
            Pose {
                position: [-3., 0., 0.],
                orientation: [1., 0., 0., 0.],
            },
        ];
        // A fixed prior centre at contact distance exercises the prior term.
        let prior = vec![(
            Pose {
                position: [2.3, 0., 0.],
                orientation: [1., 0., 0., 0.],
            },
            1.,
        )];
        let mem = MemorySettings {
            lambda_floor: 2.,
            lambda_prior: 1.,
            lambda: 0.5,
            death: 0.3,
            sigma_translation: 0.3,
            sigma_rotation: 10f64.to_radians(),
            floor_sigma: 3.,
        };
        let mv = MoveSettings {
            translation: 0.5,
            rotation: 0.3,
            reinsertion_probability: 0.2,
        };
        let dock = DockSettings {
            learned: None,
            library: true,
            memory_only: false,
            library_beta: 0.,
            components: Vec::new(),
            sigma_translation: 0.3,
            sigma_rotation: 0.3,
            uniform_weight: 0.3,
        };
        let (bins, lo, hi) = (12usize, 2.0, 8.0);
        let (burn, n) = (10_000, 1_000_000);
        let mut out = Vec::new();
        // Independent chains on each side; compare group means against the between-chain
        // spread (memory pins remembered contacts, so samples are more correlated).
        let chains = [(21u64, false), (26, false), (27, false), (22, true), (23, true), (24, true)];
        for (seed, with_memory) in chains {
            let tree = SphereTree::new(shape.clone()).unwrap();
            let wall = Container::new(5.0, &tree).unwrap();
            let mut rng = StdRng::seed_from_u64(seed);
            let mut mc = MorphMc::new(tree, wall, model.clone(), well, start.clone(), vec![
                true, false, false,
            ])
            .unwrap()
            .with_contact_library(0.6)
            .unwrap();
            if with_memory {
                // A floor slot can lie beyond the contact-shell search radius.
                let far = Pose { position: [7., 0., 0.], ..start[0] };
                let x = Pose { position: [4., 0., 0.], ..start[0] };
                let comps = [(far, 1.)];
                let log_q = mc.dock_log_density(1, x, &dock, &comps, 1., 0.);
                assert!(log_q.is_finite());
                assert_eq!(
                    log_q,
                    mc.dock_log_density_subset(&[false, true, false], x, &dock, &comps, 1., 0.)
                );
                mc = mc.with_memory(mem, prior.clone(), &mut rng).unwrap();
            }
            let mut h = vec![0u64; 3 * bins];
            let mut contacts = 0u64;
            for t in 0..burn + n {
                if with_memory {
                    match t % 3 {
                        0 => {
                            mc.step_dock(&mut rng, &dock).unwrap();
                        }
                        1 => {
                            mc.step(&mut rng, mv).unwrap();
                        }
                        _ => mc.refresh_memory(&mut rng),
                    }
                } else {
                    mc.step(&mut rng, mv).unwrap();
                }
                if t >= burn {
                    let p = mc.poses();
                    for (k, (i, j)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
                        let d = norm(sub(p[i].position, p[j].position));
                        let bin = (((d - lo) / (hi - lo) * bins as f64) as usize).min(bins - 1);
                        h[k * bins + bin] += 1;
                    }
                    contacts += mc.contact_count() as u64;
                }
            }
            if with_memory {
                assert!(
                    mc.memory_sum_error() < 1e-9,
                    "cached memory sums drift: {}",
                    mc.memory_sum_error()
                );
                assert!(mc.stats.dock_accepted > 10_000, "docking must be accepted: {:?}", mc.stats);
            }
            out.push((h, contacts as f64 / n as f64));
        }
        let stats = |group: &[usize], k: usize| -> (f64, f64) {
            let v: Vec<f64> = group.iter().map(|&c| out[c].0[k] as f64 / n as f64).collect();
            let m = v.iter().sum::<f64>() / v.len() as f64;
            let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (v.len() - 1) as f64;
            (m, (var / v.len() as f64).sqrt())
        };
        let (local, memory) = ([0usize, 1, 2], [3usize, 4, 5]);
        for c in 0..chains.len() {
            eprintln!("chain {c} (memory {}): bin0 {:.4} bin12 {:.4} contacts {:.4}", chains[c].1,
                out[c].0[0] as f64 / n as f64, out[c].0[12] as f64 / n as f64, out[c].1);
        }
        for k in 0..3 * bins {
            let ((ma, sa), (mb, sb)) = (stats(&local, k), stats(&memory, k));
            let tol = 4. * (sa * sa + sb * sb).sqrt() + 2e-3;
            eprintln!("bin {k:2}: local {ma:.4}+-{sa:.4} memory {mb:.4}+-{sb:.4} (tol {tol:.4})");
            assert!((ma - mb).abs() < tol, "bin {k}: local {ma:.4} vs memory {mb:.4}");
        }
        let ca = local.iter().map(|&c| out[c].1).sum::<f64>() / 3.;
        let cb = memory.iter().map(|&c| out[c].1).sum::<f64>() / 3.;
        eprintln!("mean contacts: local {ca:.4}, with memory {cb:.4}");
        assert!((ca - cb).abs() < 0.03, "contact fraction {ca:.4} vs {cb:.4}");
    }

    /// Docking from a learned relative-pose mixture (exact independent draw and density over
    /// all other bodies as anchors) keeps the analytic two-ball distance distribution.
    #[test]
    fn learned_docking_keeps_two_ball_distribution() {
        use crate::docking::{DockingMethod, DockingProposal};
        use crate::math::{IDENTITY, cayley};
        use crate::proposal::FrozenRelativePoseProposal;
        use crate::simulation::hash_bytes;
        let r = 1.0;
        let probe = 1.4;
        let shape = Shape {
            atom_names: vec![],
            name: "ball".into(),
            volume: 4. / 3. * std::f64::consts::PI,
            atoms: vec![Atom {
                center: [0.; 3],
                radius: r,
            }],
        };
        let tree = SphereTree::new(shape).unwrap();
        let sha = hash_bytes(&serde_json::to_vec(&tree.shape).unwrap());
        let cov = |d: [f64; 6]| -> [[f64; 6]; 6] {
            std::array::from_fn(|i| std::array::from_fn(|j| if i == j { d[i] * d[i] } else { 0. }))
        };
        let model = serde_json::json!({
            "angular_length": 1., "shape_sha256": sha, "coordinate_convention": "anchor-body-relative",
            "anchors": [{"position": [2.3, 0., 0.], "rotation": IDENTITY}, {"position": [0., 2.6, 0.], "rotation": cayley([0.3, -0.5, 0.2])}],
            "means": [[0., 0., 0., 0., 0., 0.], [0., 0., 0., 0., 0., 0.]],
            "covariances": [cov([0.3, 0.4, 0.35, 0.6, 0.5, 0.7]), cov([0.5, 0.3, 0.4, 0.4, 0.8, 0.6])],
            "weights": [0.4, 0.6]
        });
        let frozen =
            FrozenRelativePoseProposal::from_json_str_open(&model.to_string(), [14.; 3], 0.1, &sha)
                .unwrap();
        let learned =
            DockingProposal::new(frozen, DockingMethod::PosteriorInvolution, 0.5, [0.; 3]).unwrap();
        let wall = Container::new(7.0, &tree).unwrap();
        let sm = SolvationModel {
            probe,
            pressure: 0.209,
            coefficients: vec![[-0.1564, 0.1362, -0.0369]],
            atom_types: vec![0],
            gauss_convention: GaussConvention::PatchGaussBonnet,
        };
        let well = SquareWell {
            epsilon: 1.2,
            width: 0.6,
        };
        let start = vec![
            Pose {
                position: [0.; 3],
                orientation: [1., 0., 0., 0.],
            },
            Pose {
                position: [4., 0., 0.],
                orientation: [1., 0., 0., 0.],
            },
        ];
        let mut mc = MorphMc::new(tree, wall, sm.clone(), well, start, vec![true, false]).unwrap();
        let energy = |d: f64| {
            let rr = r + probe;
            let one = union_measures(&[[0.; 3]], &[rr]).unwrap();
            let two = union_measures(&[[0.; 3], [d, 0., 0.]], &[rr, rr]).unwrap();
            let c = sm.coefficients[0];
            let f = |m: &crate::morphometry::UnionMeasures| {
                sm.pressure * m.volume + c[0] * m.area + c[1] * m.mean + c[2] * m.gauss
            };
            let sw = if d < 2. * r + well.width {
                -well.epsilon
            } else {
                0.
            };
            f(&two) - 2. * f(&one) + sw
        };
        let (lo, hi) = (2. * r, 7.0 - r);
        let bins = 20;
        let mut expect = vec![0.; bins];
        let fine = 4000;
        for k in 0..fine {
            let d = lo + (k as f64 + 0.5) * (hi - lo) / fine as f64;
            expect[((d - lo) / (hi - lo) * bins as f64) as usize] += d * d * (-energy(d)).exp();
        }
        let z: f64 = expect.iter().sum();
        expect.iter_mut().for_each(|e| *e /= z);
        let dock = DockSettings {
            learned: Some(std::sync::Arc::new(learned)),
            library: false,
            memory_only: false,
            library_beta: 0.,
            components: Vec::new(),
            sigma_translation: 0.,
            sigma_rotation: 0.,
            uniform_weight: 0.3,
        };
        let mv = MoveSettings {
            translation: 0.6,
            rotation: 0.3,
            reinsertion_probability: 0.3,
        };
        let mut rng = StdRng::seed_from_u64(9);
        let mut hist = vec![0u64; bins];
        let (burn, n) = (5_000, 1_200_000);
        for t in 0..burn + n {
            if t % 2 == 0 {
                mc.step_dock(&mut rng, &dock).unwrap();
            } else {
                mc.step(&mut rng, mv).unwrap();
            }
            if t >= burn {
                let d = norm(mc.poses()[1].position);
                hist[(((d - lo) / (hi - lo) * bins as f64) as usize).min(bins - 1)] += 1;
            }
        }
        assert!(
            mc.stats.dock_accepted > 10_000,
            "learned docking must be accepted: {:?}",
            mc.stats
        );
        for k in 0..bins {
            eprintln!(
                "learned dock bin {k:2}: sampled {:.4} expected {:.4}",
                hist[k] as f64 / n as f64,
                expect[k]
            );
        }
        for k in 0..bins {
            let p = hist[k] as f64 / n as f64;
            assert!(
                (p - expect[k]).abs() < 2.5e-3,
                "learned dock bin {k}: sampled {p:.4}, expected {:.4}",
                expect[k]
            );
        }
    }

    #[test]
    fn endpoint_shells_use_absolute_distance_and_both_atom_types() {
        let mut shape = Shape {
            name: "endpoint".into(),
            volume: 20.,
            atom_names: vec![("LYS".into(), 1, "NZ".into()), ("ASP".into(), 2, "OD1".into())],
            atoms: vec![
                Atom { center: [-3., 0., 0.], radius: 1.55 },
                Atom { center: [3., 0., 0.], radius: 1.52 },
            ],
        };
        let mut chem: ChemistryModel = serde_json::from_str(
            r#"{"weights":[0,0,0,0,0,0,0],"flags":[],"endpoint_weights":{"+":[1,2],"-":[-4,3]}}"#,
        ).unwrap();
        chem.prepare_endpoints(&shape).unwrap();
        let centers: Vec<_> = shape.atoms.iter().map(|a| a.center).collect();
        let pose = |x| Pose { position: [x, 0., 0.], orientation: [1., 0., 0., 0.] };
        for (d, expected) in [(3.5, -3.), (3.51, 5.), (4., 5.), (4.01, 0.)] {
            let (p, q) = (pose(0.), pose(6. + d));
            assert_eq!(chem.pair_energy(&centers, 5., p, q), expected);
            assert_eq!(chem.pair_energy(&centers, 5., q, p), expected);
        }
        chem.endpoint_offset = -1.;
        chem.endpoint_cap = 2.;
        chem.endpoint_wedge = vec![-0.5, 0.75];
        assert_eq!(chem.pair_energy(&centers, 5., pose(0.), pose(9.5)), -2.);
        assert_eq!(chem.pair_energy(&centers, 5., pose(0.), pose(10.1)), 0.);
        let tree = SphereTree::new(shape.clone()).unwrap();
        let wall = Container::new(25., &tree).unwrap();
        let model = SolvationModel {
            probe: 1.4,
            pressure: 0.,
            coefficients: vec![[0.; 3]],
            atom_types: vec![0; 2],
            gauss_convention: GaussConvention::PatchGaussBonnet,
        };
        let mc = MorphMc::new(
            tree, wall, model, SquareWell { epsilon: 0., width: 0. },
            vec![pose(-9.5), pose(0.), pose(9.5)], vec![false; 3],
        ).unwrap().with_chemistry_model(chem.clone()).unwrap();
        assert_eq!(mc.chem_energy(), -4.5);
        assert_eq!(mc.recompute_chem(), -4.5);
        assert_eq!(mc.well_and_chem_pairs(2, pose(9.5)).1, -2.5);
        assert_eq!(mc.well_and_chem_pairs(2, pose(12.)).1, 0.);
        // Flip only the outer molecule. The same two COM vectors and hard
        // contacts now expose like instead of opposite charges on the right.
        let mut oriented = chem.clone();
        oriented.endpoint_wedge = vec![0.; 2];
        oriented.endpoint_orientation = Some([0., 0., 0., 0., 0., 0., 0., 1.]);
        let mc = mc.with_chemistry_model(oriented).unwrap();
        let flipped = Pose { orientation: [0., 0., 0., 1.], ..pose(9.5) };
        let residual = |p| mc.well_and_chem_pairs(2, p).1 - mc.chem_pair_between(pose(0.), p);
        assert!((residual(pose(9.5)) + 1.).abs() < 1e-10);
        assert!((residual(flipped) - 1.).abs() < 1e-10);
        assert!((mc.chem_energy() - mc.recompute_chem()).abs() < 1e-10);
        shape.atom_names.clear();
        assert!(chem.prepare_endpoints(&shape).is_err());
    }

    /// Chemistry residual model: exact SE(3) invariance, pair symmetry E(A, B) == E(B, A),
    /// and zero drift between incremental move updates (`chem_energy()`) and full recomputation
    /// (`recompute_chem()`) under both local and docking moves.
    #[test]
    fn chemistry_model_is_symmetric_and_consistent_under_moves() {
        let shape = Shape {
            atom_names: vec![],
            name: "chem_dimer".into(),
            volume: 20.,
            atoms: vec![
                Atom { center: [-1.2, 0.0, 0.0], radius: 0.8 },
                Atom { center: [1.2, 0.0, 0.0], radius: 0.8 },
                Atom { center: [0.0, 1.3, 0.0], radius: 0.8 },
                Atom { center: [0.0, -1.3, 0.0], radius: 0.8 },
            ],
        };
        let tree = SphereTree::new(shape).unwrap();
        let wall = Container::new(10.0, &tree).unwrap();
        let model = SolvationModel {
            probe: 1.4,
            pressure: 0.,
            coefficients: vec![[0.; 3]],
            atom_types: vec![0; 4],
            gauss_convention: GaussConvention::PatchGaussBonnet,
        };
        let well = SquareWell { epsilon: 0.3, width: 6.0 };
        let chem = ChemistryModel {
            flags: vec![
                CHEM_CAT | CHEM_PURE_DON,
                CHEM_NACC | CHEM_TYR_OH,
                CHEM_NDON | CHEM_AMIDE_ND | CHEM_PURE_DON,
                CHEM_ANI | CHEM_PURE_ACC,
            ],
            weights: [1.45, 2.0, 12.5, 0.45, 1.8, 1.15, 2.2],
            solv_weights: [0.4645, -0.7707, -0.2771, -0.7201, 0.5226],
            solv_cap: 11.5,
            burial_gate: [4.0, 8.0],
            coop_weights: [1.5, 10.0],
            coop_s0: 15.0,
            junc_weights: [4.2, 0.7],
            junc_w0: 4.0,
            wb_cap: 5.0,
            cos_u: vec![
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ],
            cos_v: vec![
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            cos_activity: vec![0.8, 0.9, 0.7, 0.85],
            cos_weights: [2.5, 3.0],
            ..ChemistryModel::default()
        };
        let start = vec![
            Pose { position: [0., 0., 0.], orientation: [1., 0., 0., 0.] },
            Pose {
                position: [3.2, 1.8, -0.1],
                orientation: quaternion(cayley([0.1, -0.2, 0.15])),
            },
            Pose {
                position: [-3.2, 1.8, 0.1],
                orientation: quaternion(cayley([-0.25, 0.3, -0.1])),
            },
        ];
        let centers: Vec<Vec3> = tree.shape.atoms.iter().map(|a| a.center).collect();
        let vdw: Vec<f64> = tree.shape.atoms.iter().map(|a| a.radius).collect();
        let cgrid = BallGrid::new(&centers, 5.25);
        // Verify exact symmetry and SE(3) invariance on initial pairs.
        for i in 0..start.len() {
            for j in i + 1..start.len() {
                let e_ij = chem.pair_energy_with_radii_and_grid(&centers, &vdw, tree.bound, &cgrid, start[i], start[j]);
                let e_ji = chem.pair_energy_with_radii_and_grid(&centers, &vdw, tree.bound, &cgrid, start[j], start[i]);
                assert!(
                    (e_ij - e_ji).abs() < 1e-12,
                    "asymmetric pair chemistry+solvation energy: {e_ij} vs {e_ji}"
                );
            }
        }
        let mut mc = MorphMc::new(tree, wall, model, well, start.clone(), vec![true, false, false])
            .unwrap()
            .with_chemistry_model(chem)
            .unwrap();
        for i in 0..start.len() {
            for j in i + 1..start.len() {
                let (w_f, c_f) = mc.well_and_chem_pair_between(start[i], start[j]);
                let w_s = mc.well_pair_between(start[i], start[j]);
                let c_s = mc.chem_pair_between(start[i], start[j]);
                assert_eq!(w_f, w_s, "fused well count mismatch");
                assert!((c_f - c_s).abs() < 1e-12, "fused chem+solv mismatch: {c_f} vs {c_s}");
            }
        }
        let mv = MoveSettings {
            translation: 0.4,
            rotation: 0.25,
            reinsertion_probability: 0.1,
        };
        let dock = DockSettings {
            learned: None,
            library: false,
            memory_only: false,
            library_beta: 0.,
            components: vec![Pose {
                position: [4.6, 0., 0.],
                orientation: [1., 0., 0., 0.],
            }],
            sigma_translation: 0.4,
            sigma_rotation: 0.2,
            uniform_weight: 0.3,
        };
        let mut rng = StdRng::seed_from_u64(42);
        let cs = ClusterSettings {
            max_size: 3,
            fk_beta: 0.5,
            dock_probability: 0.1,
            reinsertion_probability: 0.1,
            translation: 0.4,
            rotation: 0.25,
            size_scaling: true,
        };
        for t in 0..2_000 {
            if t % 5 == 0 {
                mc.step_cluster(&mut rng, &cs, Some(&dock)).unwrap();
            } else if t % 3 == 0 {
                mc.step_dock(&mut rng, &dock).unwrap();
            } else {
                mc.step(&mut rng, mv).unwrap();
            }
            if t % 200 == 0 {
                let d = (mc.recompute_chem() - mc.chem_energy()).abs();
                assert!(
                    d < 1e-10,
                    "step {t}: cached chemistry energy {} differs from recomputed {} by {}",
                    mc.chem_energy(),
                    mc.recompute_chem(),
                    d
                );
            }
        }
        let diff = (mc.recompute_chem() - mc.chem_energy()).abs();
        assert!(
            diff < 1e-10,
            "cached chemistry energy {} differs from recomputed {} by {}",
            mc.chem_energy(),
            mc.recompute_chem(),
            diff
        );
    }

    /// FK rigid cluster moves (`step_cluster`: local COM diffusion, reinsertion, and library
    /// cluster docking) and proper half-turn GCA (`step_gca`) preserve the exact energy caches,
    /// contact matrix, and Poisson memory sums with zero drift across multi-body moves, and
    /// preserve the equilibrium radial/pair distance distribution.
    #[test]
    fn fk_cluster_and_gca_moves_preserve_caches_and_detailed_balance() {
        let r = 1.0;
        let probe = 1.4;
        let shape = Shape {
            atom_names: vec![],
            name: "dimer_ball".into(),
            volume: 2. * 4. / 3. * std::f64::consts::PI,
            atoms: vec![
                Atom {
                    center: [-0.8, 0., 0.],
                    radius: r,
                },
                Atom {
                    center: [0.8, 0., 0.],
                    radius: r,
                },
            ],
        };
        let tree = SphereTree::new(shape.clone()).unwrap();
        let wall = Container::new(8.5, &tree).unwrap();
        let model = SolvationModel {
            probe,
            pressure: 0.209,
            coefficients: vec![[-0.1564, 0.1362, -0.0369]],
            atom_types: vec![0, 0],
            gauss_convention: GaussConvention::PatchGaussBonnet,
        };
        let well = SquareWell {
            epsilon: 0.8,
            width: 0.8,
        };
        let like = LikeCharge {
            weight: 0.2,
            cutoff: 3.2,
            groups: vec![ChargeGroup {
                atoms: vec![0],
                sign: 1,
                fraction: 0.5,
            }],
        };
        let chem = ChemistryModel {
            flags: vec![CHEM_CAT | CHEM_PURE_DON, CHEM_ANI | CHEM_PURE_ACC],
            weights: [0.5, 0.8, 1.5, 0.45, 0.8, 0.85, 0.8],
            solv_weights: [0.4645, -0.7707, -0.2771, -0.7201, 0.5226],
            solv_cap: 11.5,
            burial_gate: [4.0, 8.0],
            coop_weights: [1.5, 10.0],
            coop_s0: 15.0,
            junc_weights: [4.2, 0.7],
            junc_w0: 4.0,
            wb_cap: 5.0,
            cos_u: vec![
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            cos_v: vec![
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            cos_activity: vec![0.85, 0.90],
            cos_weights: [1.5, 2.0],
            ..ChemistryModel::default()
        };
        let start = vec![
            Pose {
                position: [0.; 3],
                orientation: [1., 0., 0., 0.],
            },
            Pose {
                position: [0., 4.2, 0.],
                orientation: [1., 0., 0., 0.],
            },
            Pose {
                position: [0., 4.2, 2.25],
                orientation: [1., 0., 0., 0.],
            },
            Pose {
                position: [0., -4.2, 0.],
                orientation: [1., 0., 0., 0.],
            },
        ];
        let mut rng = StdRng::seed_from_u64(12345);
        let mem_s = MemorySettings {
            lambda_floor: 1.5,
            lambda_prior: 0.,
            lambda: 0.4,
            death: 0.2,
            sigma_translation: 0.3,
            sigma_rotation: 10f64.to_radians(),
            floor_sigma: 3.0,
        };
        let mut mc = MorphMc::new(
            tree,
            wall,
            model.clone(),
            well,
            start,
            vec![true, false, false, false],
        )
        .unwrap()
        .with_like_charge(like)
        .unwrap()
        .with_chemistry_model(chem)
        .unwrap()
        .with_contact_library(0.8)
        .unwrap()
        .with_memory(mem_s, Vec::new(), &mut rng)
        .unwrap();

        let mv = MoveSettings {
            translation: 0.4,
            rotation: 0.3,
            reinsertion_probability: 0.2,
        };
        let mut rng_prior = StdRng::seed_from_u64(999);
        let surf_prior = mc.generate_surface_normal_prior(&mut rng_prior, 8, 0.5);
        assert!(
            !surf_prior.is_empty(),
            "surface-normal-opposed prior should discover valid non-overlapping contacts"
        );
        let dock_comps: Vec<Pose> = surf_prior.into_iter().map(|(p, _)| p).collect();
        let dock = DockSettings {
            learned: None,
            library: true,
            memory_only: false,
            library_beta: 0.8,
            components: dock_comps,
            sigma_translation: 0.3,
            sigma_rotation: 0.3,
            uniform_weight: 0.3,
        };
        let cs = ClusterSettings {
            max_size: 4,
            fk_beta: 1.0,
            dock_probability: 0.5,
            reinsertion_probability: 0.25,
            translation: 0.5,
            rotation: 0.25,
            size_scaling: true,
        };
        for t in 0..3_000 {
            if t % 10 == 0 {
                mc.step_center_shift(&mut rng).unwrap();
            }
            match t % 4 {
                0 => {
                    mc.step_cluster(&mut rng, &cs, Some(&dock)).unwrap();
                }
                1 => {
                    mc.step_gca(&mut rng, 1.0).unwrap();
                }
                2 => {
                    mc.step_dock(&mut rng, &dock).unwrap();
                }
                _ => {
                    mc.step(&mut rng, mv).unwrap();
                    if t % 12 == 11 {
                        mc.refresh_memory(&mut rng);
                    }
                }
            }
            if t % 250 == 0 {
                let rc = mc.recompute_chem();
                let cc = mc.chem_energy();
                assert!(
                    (rc - cc).abs() < 1e-9,
                    "step {t}: chemistry drift recompute={rc} vs cached={cc}"
                );
            }
        }
        let (sf, sw) = mc.recompute();
        assert!((sf - mc.solvation_energy()).abs() < 1e-9, "solvation drift: {sf} vs {}", mc.solvation_energy());
        assert!((sw - mc.well_energy()).abs() < 1e-9, "well drift: {sw} vs {}", mc.well_energy());
        assert!((mc.recompute_like() - mc.like_energy()).abs() < 1e-9, "like-charge drift");
        assert!((mc.recompute_chem() - mc.chem_energy()).abs() < 1e-9, "chemistry drift");
        assert!(mc.memory_sum_error() < 1e-9, "memory sum drift: {}", mc.memory_sum_error());
        assert!(mc.stats.cluster_accepted >= 5, "cluster moves should be accepted: {:?}", mc.stats);
        assert!(mc.stats.cluster_multibody_accepted >= 5, "multi-body FK clusters should be accepted: {:?}", mc.stats);
        assert!(mc.stats.cluster_dock_accepted >= 1, "cluster dock moves should be accepted: {:?}", mc.stats);
        assert!(mc.stats.gca_accepted > 20, "half-turn GCA moves should be accepted: {:?}", mc.stats);
        assert!(mc.stats.center_shift_accepted > 200, "center_shift moves should be accepted: {:?}", mc.stats);
    }

    /// Three balls (one fixed, two mobile) with Boltzmann-weighted library docking
    /// (`library_beta > 0`): weighting spectator contact pairs by `exp(-beta * E_pair(i, j))`
    /// is invariant to the moved body and must preserve exact detailed balance.
    #[test]
    fn weighted_library_docking_preserves_detailed_balance() {
        let r = 1.0;
        let shape = Shape {
            atom_names: vec![],
            name: "ball".into(),
            volume: 4. / 3. * std::f64::consts::PI,
            atoms: vec![Atom {
                center: [0.; 3],
                radius: r,
            }],
        };
        let model = SolvationModel {
            probe: 1.4,
            pressure: 0.209,
            coefficients: vec![[-0.1564, 0.1362, -0.0369]],
            atom_types: vec![0],
            gauss_convention: GaussConvention::PatchGaussBonnet,
        };
        let well = SquareWell {
            epsilon: 1.5,
            width: 0.6,
        };
        let start = vec![
            Pose {
                position: [0.; 3],
                orientation: [1., 0., 0., 0.],
            },
            Pose {
                position: [3., 0., 0.],
                orientation: [1., 0., 0., 0.],
            },
            Pose {
                position: [-3., 0., 0.],
                orientation: [1., 0., 0., 0.],
            },
        ];
        let make = || {
            let tree = SphereTree::new(shape.clone()).unwrap();
            let wall = Container::new(5.0, &tree).unwrap();
            MorphMc::new(tree, wall, model.clone(), well, start.clone(), vec![true, false, false])
                .unwrap()
                .with_contact_library(0.6)
                .unwrap()
        };
        let mv = MoveSettings {
            translation: 0.5,
            rotation: 0.3,
            reinsertion_probability: 0.2,
        };
        let mut rng_p = StdRng::seed_from_u64(42);
        let prior_mc = make();
        let surf_prior = prior_mc.generate_surface_normal_prior(&mut rng_p, 4, 0.5);
        assert!(!surf_prior.is_empty());
        let wsum_surf: f64 = surf_prior.iter().map(|&(_, w)| w).sum();
        assert!(
            (wsum_surf - 1.0).abs() < 1e-12,
            "surface prior weights must be normalized to 1.0: {wsum_surf}"
        );
        let dock = DockSettings {
            learned: None,
            library: true,
            memory_only: false,
            library_beta: 0.8,
            components: surf_prior.into_iter().map(|(p, _)| p).collect(),
            sigma_translation: 0.3,
            sigma_rotation: 0.3,
            uniform_weight: 0.3,
        };
        let (bins, lo, hi) = (12usize, 2.0, 8.0);
        let (burn, n) = (10_000, 800_000);
        let mut out = Vec::new();
        for (seed, with_dock) in [(31u64, false), (32, true)] {
            let mut mc = make();
            let mut rng = StdRng::seed_from_u64(seed);
            let mut h = vec![0u64; 3 * bins];
            let mut contacts = 0u64;
            for t in 0..burn + n {
                if with_dock && t % 2 == 0 {
                    mc.step_dock(&mut rng, &dock).unwrap();
                } else {
                    mc.step(&mut rng, mv).unwrap();
                }
                if t >= burn {
                    let p = mc.poses();
                    for (k, (i, j)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
                        let d = norm(sub(p[i].position, p[j].position));
                        let bin = (((d - lo) / (hi - lo) * bins as f64) as usize).min(bins - 1);
                        h[k * bins + bin] += 1;
                    }
                    contacts += mc.contact_count() as u64;
                }
            }
            if with_dock {
                assert!(mc.stats.dock_accepted > 15_000);
            }
            out.push((h, contacts as f64 / n as f64));
        }
        let (ha, ca) = &out[0];
        let (hb, cb) = &out[1];
        for k in 0..3 * bins {
            let (pa, pb) = (ha[k] as f64 / n as f64, hb[k] as f64 / n as f64);
            assert!(
                (pa - pb).abs() < 8e-3,
                "weighted dock bin {k}: local {pa:.4} vs weighted library {pb:.4}"
            );
        }
        assert!((ca - cb).abs() < 0.025, "contact fraction {ca:.4} vs {cb:.4}");
    }

    #[test]
    fn chemical_complementarity_surface_prior_discovers_monomer_native_contacts() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let shape_path = root.join("examples/monomer-shape.json");
        let chem_path = root.join("examples/chemistry-model-monomer.json");
        if !shape_path.exists() || !chem_path.exists() {
            return;
        }
        let shape: Shape =
            serde_json::from_str(&std::fs::read_to_string(&shape_path).unwrap()).unwrap();
        let chem: ChemistryModel =
            serde_json::from_str(&std::fs::read_to_string(&chem_path).unwrap()).unwrap();
        let n = shape.atoms.len();
        let tree = SphereTree::new(shape).unwrap();
        let wall = Container::new(150.0, &tree).unwrap();
        let model = SolvationModel {
            probe: 1.4,
            pressure: 0.0,
            coefficients: vec![[0.0; 3]; n],
            atom_types: (0..n).collect(),
            gauss_convention: GaussConvention::PatchGaussBonnet,
        };
        let well = SquareWell {
            epsilon: 0.0,
            width: 0.6,
        };
        let identity = Pose {
            position: [0.0; 3],
            orientation: [1.0, 0.0, 0.0, 0.0],
        };
        let mc = MorphMc::new(tree, wall, model.clone(), well, vec![identity], vec![true])
            .unwrap()
            .with_chemistry_model(chem)
            .unwrap()
            .with_contact_library(2.8)
            .unwrap();
        let t0 = std::time::Instant::now();
        let mut rng = StdRng::seed_from_u64(42);
        let prior = mc.generate_surface_normal_prior(&mut rng, 64, 0.5);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("generate_surface_normal_prior(64) took {elapsed_ms:.1} ms, len={}", prior.len());
        assert_eq!(prior.len(), 128);
        let placed_id = Placed::new(identity);
        for &(p, w) in &prior {
            assert!(!mc.tree.overlaps(&placed_id, &Placed::new(p)));
            assert!(w > 0.0);
        }
        let nat_modes = [
            (
                "m1",
                Pose {
                    position: [19.47624995357571, 18.42510338365495, -9.475000000000003],
                    orientation: [0.7071067811865477, 0.0, 0.0, 0.7071067811865475],
                },
            ),
            (
                "m2",
                Pose {
                    position: [19.47624995357571, 18.42510338365495, 28.424999999999994],
                    orientation: [0.7071067811865477, 0.0, 0.0, 0.7071067811865475],
                },
            ),
            (
                "m4",
                Pose {
                    position: [-20.073750046424273, -20.07375004642428, -19.451561877005823],
                    orientation: [0.0, 0.7071067811865477, -0.7071067811865475, 0.0],
                },
            ),
            (
                "m6",
                Pose {
                    position: [21.124896616345055, -21.124896616345048, -0.5015618770058232],
                    orientation: [0.0, 0.7071067811865475, 0.7071067811865477, 0.0],
                },
            ),
        ];
        for (name, nat) in nat_modes {
            let r_nat = rotation(nat.orientation);
            let mut best_sc = 999.0f64;
            let mut best_dt = 999.0f64;
            let mut best_dth = 999.0f64;
            let mut best_e = 0.0f64;
            let mut best_w = 0.0f64;
            for &(p, w) in &prior {
                let dt = norm(sub(p.position, nat.position));
                let r_p = rotation(p.orientation);
                let r_diff = matmul(transpose(r_p), r_nat);
                let tr = r_diff[0][0] + r_diff[1][1] + r_diff[2][2];
                let dth = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees();
                let sc = ((dt / 2.0).powi(2) + (dth / 20.0).powi(2)).sqrt();
                if sc < best_sc {
                    best_sc = sc;
                    best_dt = dt;
                    best_dth = dth;
                    best_e = mc.pair_surrogate_energy(identity, p);
                    best_w = w;
                }
            }
            println!(
                "  {name}: best_sc={best_sc:.2} (dt={best_dt:.2} A, dth={best_dth:.1} deg, E={best_e:+.2} kT, w={best_w:.5}), E_nat={:+.2} kT",
                mc.pair_surrogate_energy(identity, nat)
            );
            if name == "m1" || name == "m6" {
                assert!(
                    best_sc < 1.8 && best_dt < 3.0 && best_dth < 20.0,
                    "expected {name} to be discovered in surface prior, got sc={best_sc:.2} (dt={best_dt:.2} A, dth={best_dth:.1} deg)"
                );
                assert!(
                    best_w > 0.002,
                    "expected {name} prior weight not to be Boltzmann-crushed, got w={best_w:.5}"
                );
            }
        }
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for &(p, w) in &prior {
            for x in p.position {
                x.to_bits().hash(&mut h);
            }
            for q in p.orientation {
                q.to_bits().hash(&mut h);
            }
            w.to_bits().hash(&mut h);
        }
        let out_hash = h.finish();
        println!("  1LYZ prior out_hash={out_hash:016x}, len={}", prior.len());
        assert_eq!(prior.len(), 128, "1LYZ surface prior must retain full 128 modes");
        let shape_1iee = root.join("examples/polymorphs/monomer-shape-tetragonal-1IEE.json");
        let chem_1iee = root.join("examples/polymorphs/chemistry-model-universal.json");
        if shape_1iee.exists() && chem_1iee.exists() {
            let sh2: Shape = serde_json::from_str(&std::fs::read_to_string(&shape_1iee).unwrap()).unwrap();
            let mut ch2: ChemistryModel = serde_json::from_str(&std::fs::read_to_string(&chem_1iee).unwrap()).unwrap();
            ch2.salt_concs = [0.85, 0.0, 0.0, 0.0];
            let tr2 = SphereTree::new(sh2).unwrap();
            let wl2 = Container::new(150.0, &tr2).unwrap();
            let mc2 = MorphMc::new(tr2, wl2, model.clone(), well, vec![identity], vec![true])
                .unwrap()
                .with_chemistry_model(ch2)
                .unwrap()
                .with_contact_library(2.8)
                .unwrap();
            let mut rng2 = StdRng::seed_from_u64(42);
            let prior2 = mc2.generate_surface_normal_prior(&mut rng2, 64, 0.5);
            let nat_1iee = [
                ("1IEE_c0(m1)", Pose { position: [19.7292, 17.99, -9.389], orientation: [0.7071068663189847, -0.007487998584367793, 0.011416997841576801, 0.7069748663439397] }),
                ("1IEE_c2(m6)", Pose { position: [21.6511, -20.3661, -0.9638], orientation: [0.0, -0.6850479922507371, -0.728483991759389, 0.004507999949005505] }),
                ("1IEE_c3(m4)", Pose { position: [-17.5659, -19.2315, -20.0125], orientation: [0.0, -0.7284207386623532, 0.6848727542861914, -0.01877599326368178] }),
                ("1IEE_c6(m2)", Pose { position: [19.335, 18.591, 27.827], orientation: [0.7071068663189847, -0.007487998584367793, 0.011416997841576801, 0.7069748663439397] }),
            ];
            for (name, nat) in nat_1iee {
                let r_nat = rotation(nat.orientation);
                let mut best_sc = 999.0f64;
                let mut best_dt = 999.0f64;
                let mut best_dth = 999.0f64;
                let mut best_w = 0.0f64;
                for &(p, w) in &prior2 {
                    let dt = norm(sub(p.position, nat.position));
                    let r_p = rotation(p.orientation);
                    let r_diff = matmul(transpose(r_p), r_nat);
                    let tr = r_diff[0][0] + r_diff[1][1] + r_diff[2][2];
                    let dth = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees();
                    let sc = ((dt / 2.0).powi(2) + (dth / 20.0).powi(2)).sqrt();
                    if sc < best_sc { best_sc = sc; best_dt = dt; best_dth = dth; best_w = w; }
                }
                let e_nat = mc2.pair_surrogate_energy(identity, nat);
                println!("  {name}: best_sc={best_sc:.2} (dt={best_dt:.2} A, dth={best_dth:.1} deg, w={best_w:.5}), E_nat={e_nat:+.2} kT");
                if name == "1IEE_c0(m1)" || name == "1IEE_c2(m6)" {
                    assert!(
                        best_sc < 2.2 && best_dt < 4.0 && best_dth < 25.0,
                        "expected {name} to be discovered in 1IEE surface prior, got sc={best_sc:.2} (dt={best_dt:.2} A, dth={best_dth:.1} deg)"
                    );
                }
            }
        }
        let shape_2d4i = root.join("examples/polymorphs/monomer-shape-monoclinic-2D4I.json");
        let chem_2d4i = root.join("examples/polymorphs/chemistry-model-universal.json");
        let lib_path = root.join("examples/polymorphs/polymorph-contact-library.json");
        if shape_2d4i.exists() && chem_2d4i.exists() && lib_path.exists() {
            let sh3: Shape = serde_json::from_str(&std::fs::read_to_string(&shape_2d4i).unwrap()).unwrap();
            let mut ch3: ChemistryModel = serde_json::from_str(&std::fs::read_to_string(&chem_2d4i).unwrap()).unwrap();
            ch3.salt_concs = [0.0, 0.30, 0.0, 0.0];
            let tr3 = SphereTree::new(sh3).unwrap();
            let wl3 = Container::new(150.0, &tr3).unwrap();
            let mc3 = MorphMc::new(tr3, wl3, model.clone(), well, vec![identity], vec![true])
                .unwrap()
                .with_chemistry_model(ch3)
                .unwrap()
                .with_contact_library(2.8)
                .unwrap();
            let mut rng3 = StdRng::seed_from_u64(42);
            let prior3 = mc3.generate_surface_normal_prior(&mut rng3, 64, 0.5);
            let lib_val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&lib_path).unwrap()).unwrap();
            let poly = lib_val["polymorphs"].as_array().unwrap().iter().find(|p| p["polymorph"] == "monoclinic-2D4I").unwrap();
            let contacts = poly["contacts"].as_array().unwrap();
            for &ci in &[0usize, 1, 2, 3, 4, 5, 6, 9, 12, 13, 14, 17, 21, 22] {
                let c = &contacts[ci];
                let t_arr = c["t_retracted"].as_array().unwrap();
                let pos = [t_arr[0].as_f64().unwrap(), t_arr[1].as_f64().unwrap(), t_arr[2].as_f64().unwrap()];
                let r_arr = c["R_rel"].as_array().unwrap();
                let mut r_nat = [[0.0; 3]; 3];
                for a in 0..3 {
                    for b in 0..3 {
                        r_nat[a][b] = r_arr[a].as_array().unwrap()[b].as_f64().unwrap();
                    }
                }
                let q_nat = quaternion(r_nat);
                let nat = Pose { position: pos, orientation: q_nat };
                let mut best_sc = 999.0f64;
                let mut best_dt = 999.0f64;
                let mut best_dth = 999.0f64;
                let mut best_w = 0.0f64;
                let mut best_idx = 999usize;
                for (p_idx, &(p, w)) in prior3.iter().enumerate() {
                    let dt = norm(sub(p.position, nat.position));
                    let r_p = rotation(p.orientation);
                    let r_diff = matmul(transpose(r_p), r_nat);
                    let tr = r_diff[0][0] + r_diff[1][1] + r_diff[2][2];
                    let dth = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees();
                    let sc = ((dt / 2.0).powi(2) + (dth / 20.0).powi(2)).sqrt();
                    if sc < best_sc { best_sc = sc; best_dt = dt; best_dth = dth; best_w = w; best_idx = p_idx; }
                }
                let e_nat = mc3.pair_surrogate_energy(identity, nat);
                println!("  2D4I_c{ci:02} nat_pos=[{:.1},{:.1},{:.1}]: best_sc={best_sc:.2} (dt={best_dt:.2} A, dth={best_dth:.1} deg, idx={best_idx:3}, w={best_w:.5}), E_nat={e_nat:+.2} kT", pos[0], pos[1], pos[2]);
            }
        }
    }

    #[test]
    fn benchmark_step_cluster_n80_monomers() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let shape_path = root.join("examples/monomer-shape.json");
        let chem_path = root.join("examples/chemistry-model-monomer.json");
        if !shape_path.exists() || !chem_path.exists() {
            return;
        }
        let shape: Shape =
            serde_json::from_str(&std::fs::read_to_string(&shape_path).unwrap()).unwrap();
        let chem: ChemistryModel =
            serde_json::from_str(&std::fs::read_to_string(&chem_path).unwrap()).unwrap();
        let n_atoms = shape.atoms.len();
        let tree = SphereTree::new(shape).unwrap();
        let wall = Container::new(150.0, &tree).unwrap();
        let model = SolvationModel {
            probe: 1.4,
            pressure: 0.0,
            coefficients: vec![[0.0; 3]; n_atoms],
            atom_types: (0..n_atoms).collect(),
            gauss_convention: GaussConvention::PatchGaussBonnet,
        };
        let well = SquareWell {
            epsilon: 0.0,
            width: 0.6,
        };
        let mut rng = StdRng::seed_from_u64(2026);
        let identity = Pose {
            position: [0.0; 3],
            orientation: [1.0, 0.0, 0.0, 0.0],
        };
        let m1 = Pose {
            position: [19.47624995357571, 18.42510338365495, -9.475000000000003],
            orientation: [0.7071067811865477, 0.0, 0.0, 0.7071067811865475],
        };
        let mut poses = vec![identity];
        let mut placed = vec![Placed::new(identity)];
        // Add a few pre-formed oligomers (dimers/trimers along m1) plus dispersed monomers up to N=80
        for k in 0..8 {
            let base_pos = [
                -80.0 + (k % 4) as f64 * 50.0,
                -50.0 + (k / 4) as f64 * 60.0,
                45.0,
            ];
            let p0 = Pose {
                position: base_pos,
                orientation: [1.0, 0.0, 0.0, 0.0],
            };
            let p1 = Pose {
                position: add(base_pos, m1.position),
                orientation: m1.orientation,
            };
            if wall.contains(p0)
                && wall.contains(p1)
                && placed.iter().all(|pl| !tree.overlaps(pl, &Placed::new(p0)))
            {
                poses.push(p0);
                placed.push(Placed::new(p0));
                if placed.iter().all(|pl| !tree.overlaps(pl, &Placed::new(p1))) {
                    poses.push(p1);
                    placed.push(Placed::new(p1));
                }
            }
        }
        while poses.len() < 80 {
            let r = wall.radius;
            let pos = loop {
                let x: Vec3 = std::array::from_fn(|_| (2. * rng.random::<f64>() - 1.) * r);
                if norm(x) <= r {
                    break x;
                }
            };
            let q: [f64; 4] = std::array::from_fn(|_| StandardNormal.sample(&mut rng));
            let qn = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            let p = Pose {
                position: pos,
                orientation: q.map(|x| x / qn),
            };
            let pl = Placed::new(p);
            if wall.contains(p) && placed.iter().all(|other| !tree.overlaps(other, &pl)) {
                poses.push(p);
                placed.push(pl);
            }
        }
        let mut fixed = vec![false; 80];
        fixed[0] = true;
        let mem_s = MemorySettings {
            lambda: 0.25,
            lambda_prior: 1.5,
            lambda_floor: 1e-4,
            death: 0.05,
            sigma_translation: 0.5,
            sigma_rotation: 5f64.to_radians(),
            floor_sigma: 20.0,
        };
        let mut mc = MorphMc::new(tree, wall, model, well, poses, fixed)
            .unwrap()
            .with_chemistry_model(chem)
            .unwrap()
            .with_contact_library(2.8)
            .unwrap();
        let prior = vec![(m1, 1.0)];
        mc = mc.with_memory(mem_s, prior, &mut rng).unwrap();
        let dock = DockSettings {
            learned: None,
            library: true,
            memory_only: true,
            library_beta: 0.15,
            components: vec![m1],
            sigma_translation: 0.5,
            sigma_rotation: 5f64.to_radians(),
            uniform_weight: 0.1,
        };
        let cs = ClusterSettings {
            max_size: 16,
            fk_beta: 0.35,
            dock_probability: 0.3,
            reinsertion_probability: 0.05,
            translation: 1.0,
            rotation: 10f64.to_radians(),
            size_scaling: true,
        };
        let n_steps = 500usize;
        let t0 = std::time::Instant::now();
        for _ in 0..n_steps {
            mc.step_cluster(&mut rng, &cs, Some(&dock)).unwrap();
        }
        let dt_cluster_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = std::time::Instant::now();
        for _ in 0..500 {
            mc.step_gca(&mut rng, 0.35).unwrap();
        }
        let dt_gca_ms = t1.elapsed().as_secs_f64() * 1000.0;
        println!(
            "N=80 benchmark: {n_steps} step_cluster = {dt_cluster_ms:.1} ms ({:.2} ms/step, multibody={}), 500 step_gca = {dt_gca_ms:.1} ms ({:.2} ms/step, gca_acc={}, gca_moved={})",
            dt_cluster_ms / n_steps as f64,
            mc.stats.cluster_multibody_attempts,
            dt_gca_ms / 500.0,
            mc.stats.gca_accepted,
            mc.stats.gca_moved_bodies,
        );
        let rc = mc.recompute_chem();
        let cc = mc.chem_energy();
        assert!((rc - cc).abs() < 1e-8, "chem drift after N=80 bench: {rc} vs {cc}");
        assert!(mc.memory_sum_error() < 1e-8);
    }

    #[test]
    fn piecewise_linear_surface_field_resolves_4_cycle_and_penalizes_core_crowding() {
        // 1. Verify exact partition identity u = B_1(u) + (3/4) B_2(u) on u in [0, 1].
        for k in 0..=100 {
            let u = k as f64 / 100.0;
            let b1 = (4.0 * u - 3.0).max(0.0);
            let b2 = ((4.0 / 3.0) * u).min(4.0 * (1.0 - u));
            assert!(
                (b1 + 0.75 * b2 - u).abs() < 1e-14,
                "hat basis partition failed at u={u}: B1={b1}, B2={b2}"
            );
        }
        // 2. Verify on 1L2Y monomer crystal model that the inter-helix 4-cycle corner (m2- + m4+)
        // receives attractive hydration-collar sealing without requiring a closed 3-body triangle,
        // while overlapping inner-core contacts receive repulsive crowding (+w_sat ||V_core||).
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let shape_path = root.join("examples/monomer-shape.json");
        let chem_path = root.join("examples/chemistry-model-monomer.json");
        if !shape_path.exists() || !chem_path.exists() {
            return;
        }
        let shape: Shape =
            serde_json::from_str(&std::fs::read_to_string(&shape_path).unwrap()).unwrap();
        let chem: ChemistryModel =
            serde_json::from_str(&std::fs::read_to_string(&chem_path).unwrap()).unwrap();
        let n = shape.atoms.len();
        let tree = SphereTree::new(shape).unwrap();
        let wall = Container::new(150.0, &tree).unwrap();
        let model = SolvationModel {
            probe: 1.4,
            pressure: 0.0,
            coefficients: vec![[0.0; 3]; n],
            atom_types: (0..n).collect(),
            gauss_convention: GaussConvention::PatchGaussBonnet,
        };
        let well = SquareWell {
            epsilon: 0.0,
            width: 0.6,
        };
        let p_id = Pose {
            position: [0.0; 3],
            orientation: [1.0, 0.0, 0.0, 0.0],
        };
        let p_m2_inv = Pose {
            position: [-18.425103383654946, 19.476249953575714, -28.424999999999994],
            orientation: [0.7071067811865477, 0.0, 0.0, -0.7071067811865475],
        };
        let p_m4 = Pose {
            position: [-20.073750046424273, -20.07375004642428, -19.451561877005823],
            orientation: [0.0, 0.7071067811865477, -0.7071067811865475, 0.0],
        };
        let mc = MorphMc::new(
            tree,
            wall,
            model,
            well,
            vec![p_id, p_m2_inv, p_m4],
            vec![true, false, false],
        )
        .unwrap()
        .with_chemistry_model(chem)
        .unwrap();

        let (_, _, p_id_m2, _) = mc.well_chem_and_patch_between(p_id, p_m2_inv);
        let (_, _, p_id_m4, _) = mc.well_chem_and_patch_between(p_id, p_m4);
        let (_, _, p_m2_m4, _) = mc.well_chem_and_patch_between(p_m2_inv, p_m4);
        // The diagonal (p_m2_inv, p_m4) is open (m3, g_cos = 0.0), so there is no closed triangle.
        assert_eq!(p_m2_m4.g_cos, 0.0);
        // Yet on vertex p_id, the contiguous m2- and m4+ patches seal their hydration collars (e_junc < -2.0 kT).
        let e_junc_corner = mc.vertex_surface_field_junc(&p_id_m2, &p_id_m4);
        assert!(
            e_junc_corner < -2.0,
            "expected negative hydration-collar sealing on m2- x m4+ 4-cycle corner, got {e_junc_corner:+.3} kT"
        );
        // Conversely, two non-complementary patches competing for the same inner contact core (g_cos = 0)
        // incur a strictly positive inner-core crowding penalty (+w_sat * ||V_core|| > 10 kT).
        let mut p_crowd = p_id_m4.clone();
        p_crowd.g_cos = 0.0;
        let e_junc_crowd = mc.vertex_surface_field_junc(&p_id_m4, &p_crowd);
        assert!(
            e_junc_crowd > 5.0,
            "expected positive inner-core crowding penalty on overlapping site, got {e_junc_crowd:+.3} kT"
        );
    }
}
