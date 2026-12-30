//! Compare the generated kernels with independent physical identities.
#[rustfmt::skip]
#[allow(dead_code, unsafe_op_in_unsafe_fn)]
#[path = "../src/physics_core.rs"]
mod physics;

use physics::*;

#[test]
fn repeated_interface_uses_both_translations_and_best_direction() {
    let sigma = 15_f64.to_radians();
    let theta = 0.3_f64;
    let kernel = |u, v| repeat_kernel(u, v, (theta / 2.).cos(), sigma * sigma);
    let expected = (-0.5 * (10. / 16. + 2. * (1. - theta.cos()) / sigma.powi(2))).exp();
    for (u, v) in [(4., 16.), (16., 4.)] {
        let a = kernel(u, v);
        let b = kernel(20., 20.);
        assert!((repeat_energy(1.5, repeat_score(a, b)) + 1.5 * expected).abs() < 1e-14);
        assert_eq!(repeat_score(a, b), repeat_score(b, a));
    }
}

#[test]
fn mayer_contacts_add_before_conversion_to_energy() {
    assert_eq!(interface_weight(0., 0.), 1.);
    assert_eq!(interface_weight(0.5, 2.), 0.5);
    assert_eq!(interface_weight(7., 3.), 2.);
    for f in [0., 0.5, 40., 1e8] {
        let e = mayer_energy(f);
        assert!(((-e).exp() / (1. + f) - 1.).abs() < 1e-14);
    }
    assert!(mayer_energy(40.) > 40. * mayer_energy(1.));
}

#[test]
fn docking_and_memory_differ_by_the_conditioning_mass() {
    let base = mixture_log(0.25, 3., 5.);
    for theta in [0., 1e-12, 0.4, 3.1] {
        let mark = mark_density(6., 0.2, theta, 2., 0.5, 0.9);
        let dock = component_log(base, 2., 2f64.ln(), 3f64.ln(), 0.2, theta, 0.5, 2.);
        assert!((dock.exp() / mark - 0.9 * 0.75 * 2. / 15.).abs() < 1e-14);
    }
    let limit = translation_limit(0.25);
    assert!(in_support(6.25, limit));
    assert!(!in_support(6.25f64.next_up(), limit));
    assert_eq!(mixture_branch(1., 1., 0.), 2);
    assert_eq!(mixture_branch(1., 1., 2.), 1);
    assert_eq!(mixture_branch(3., 1., 2.), 2);
}

#[test]
fn endpoint_boundaries_and_junction_exchange() {
    let inner = atom_energy(12.25, 1., 2., -4., 3.);
    let outer = atom_energy(12.25f64.next_up(), -4., 3., 1., 2.);
    assert_eq!(capped(inner, -1., 0.), -4.);
    assert_eq!(capped(inner, -1., 2.), -2.);
    assert_eq!(capped(outer, -1., 2.), 2.);
    let f = junction(0.3, -0.4, 0.1, 0.5, 0.7, 0.8, 4., 0.2, 0.9, -1., 0.5);
    let g = junction(0.3, -0.4, 0.5, 0.1, 0.8, 0.7, 4., 0.2, 0.9, 0.5, -1.);
    assert_eq!(f, g);
    let e = wedge(
        0.7, 1., 2., 3., 4., 5., 6., 7., 8., f.nn, f.pp, f.cross, f.rough, f.near, f.facing,
        f.skew, f.matching,
    );
    let expected =
        0.7 + 0.3 - 0.8 + 0.9 + 0.24 + 11.3 * (-4f64 / 128.).exp() + 0.6 / 5f64.sqrt() + 1.6;
    assert!((e - expected).abs() < 1e-13);
}
