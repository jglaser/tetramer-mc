//! Independent numerical oracle for the LeanFran exports, not a second production kernel.
#[rustfmt::skip]
#[allow(dead_code, unsafe_op_in_unsafe_fn)]
#[path = "../src/memory_core.rs"]
mod core_mc;

use rand::{RngExt, SeedableRng, rngs::StdRng};

#[test]
fn marked_log_acceptance_matches_joint_density() {
    let mut rng = StdRng::seed_from_u64(4931);
    for _ in 0..10_000 {
        let (floor, prior, rate) = (1., 16., 0.125);
        let [n, k] = std::array::from_fn(|_| rng.random_range(0..256) as f64);
        let [x, y, qf, qr] = std::array::from_fn(|_| rng.random_range(0.01..10.0_f64));
        let mut dm = core_mc::count_delta(rate, n, k);
        let mut fwd = (-x - core_mc::total(floor, prior, rate, n)).exp() * qf;
        let mut rev = (-y - core_mc::total(floor, prior, rate, k)).exp() * qr;
        let mut expected = (x - y + rate * (n - k)).exp() * (qr / qf);
        for _ in 0..rng.random_range(0..9) {
            let [f, p, a, b] = std::array::from_fn(|_| rng.random::<f64>());
            let old = core_mc::intensity(floor, prior, rate, f, p, a);
            let new = core_mc::intensity(floor, prior, rate, f, p, b);
            dm += core_mc::slot_delta(old, new);
            fwd *= old;
            rev *= new;
            expected *= (floor * f + prior * p + rate * b) / (floor * f + prior * p + rate * a);
        }
        let chem = y - x - 0.75;
        let accept = core_mc::probability(core_mc::dock_log_ratio(
            1.,
            -0.5,
            0.25,
            chem,
            dm,
            qr.ln(),
            qf.ln(),
        ));
        let reverse = core_mc::probability(core_mc::dock_log_ratio(
            -1.,
            0.5,
            -0.25,
            -chem,
            -dm,
            qf.ln(),
            qr.ln(),
        ));
        assert!((accept / expected.min(1.) - 1.).abs() < 1e-12);
        assert!((fwd * accept / (rev * reverse) - 1.).abs() < 1e-12);
    }
}

#[test]
fn local_path_gate_corrects_for_new_paths_and_reverse_drift() {
    let forward = core_mc::path_log(4., 2.);
    let reverse = core_mc::path_log(6., 8.);
    let a = core_mc::dock_log_ratio(0., 0., 0., -0.5, 0., reverse, forward);
    let expected = (-0.5_f64).exp() / 4.;
    assert!((core_mc::probability(a) - expected).abs() < 1e-14);
}

#[test]
fn log_gate_handles_extremes() {
    assert_eq!(core_mc::probability(f64::NEG_INFINITY), 0.);
    assert_eq!(core_mc::probability(f64::INFINITY), 1.);
    assert_eq!(core_mc::probability(-0.), 1.);
    assert!(core_mc::probability(f64::NAN).is_nan());
    assert!((core_mc::slot_delta(1e-300, 1e300) - 600. * 10f64.ln()).abs() < 1e-12);
}
