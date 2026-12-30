use rand::{SeedableRng, rngs::StdRng};
use tetramer_mc::{
    geometry::{Shape, SphereTree},
    math::Pose,
    morph_mc::{ChemistryModel, DockSettings, MorphMc, SquareWell},
    solvation::{GaussConvention, SolvationModel},
    spherical::Container,
};

fn pose(x: f64) -> Pose {
    Pose {
        position: [x, 0., 0.],
        orientation: [1., 0., 0., 0.],
    }
}

fn build(poses: Vec<Pose>, weight: f64) -> MorphMc {
    let fixed = vec![false; poses.len()];
    build_fixed(poses, weight, fixed)
}

fn build_fixed(poses: Vec<Pose>, weight: f64, fixed: Vec<bool>) -> MorphMc {
    let shape: Shape = serde_json::from_str(
        r#"{"volume":14,"atoms":[{"center":[0,0,0],"radius":1.5}],"atom_names":[["ALA",1,"CA"]]}"#,
    )
    .unwrap();
    let tree = SphereTree::new(shape).unwrap();
    let mut chem: ChemistryModel = serde_json::from_str(
        r#"{"weights":[0,0,0,0,0,0,0],"flags":[],"endpoint_weights":{"C":[0,0]},
        "endpoint_mayer":true,"endpoint_mayer_wedge":true,"endpoint_wedge":[0]}"#,
    )
    .unwrap();
    chem.endpoint_repeat = weight;
    let solv = SolvationModel {
        probe: 1.4,
        pressure: 0.,
        coefficients: vec![[0.; 3]],
        atom_types: vec![0],
        gauss_convention: GaussConvention::PatchGaussBonnet,
    };
    MorphMc::new(
        tree.clone(),
        Container::new(35., &tree).unwrap(),
        solv,
        SquareWell {
            epsilon: 0.,
            width: 0.,
        },
        poses,
        fixed,
    )
    .unwrap()
    .with_chemistry_model(chem)
    .unwrap()
}

#[test]
fn aggregate_moves_preserve_anchor_and_exclude_fixed_endpoints() {
    let d = DockSettings {
        sigma_translation: 0.25,
        sigma_rotation: 0.1,
        ..Default::default()
    };
    let mut rng = StdRng::seed_from_u64(4);
    let poses = vec![pose(0.), pose(3.5), pose(7.), pose(10.5)];
    let chain = |fixed| {
        build_fixed(poses.clone(), 0., fixed)
            .with_contact_library(0.6)
            .unwrap()
    };
    let mut blocked = chain(vec![true, false, false, true]);
    assert!(!blocked.step_repeat_local(&mut rng, &d).unwrap());
    assert_eq!(blocked.stats.repeat_draws, 0);

    let mut mc = chain(vec![true, true, true, false]);
    for _ in 0..200 {
        mc.step_repeat_local(&mut rng, &d).unwrap();
        assert_eq!(&mc.poses()[..3], &poses[..3]);
        let r = tetramer_mc::math::norm(mc.poses()[2].inverse(mc.poses()[3].position));
        assert!((3.0..=3.6).contains(&r));
    }
    assert!(mc.stats.repeat_accepted > 0);
    assert!(mc.stats.repeat_valid < mc.stats.repeat_draws);
    assert_eq!(mc.chem_energy(), mc.recompute_chem());
}

#[test]
fn repeated_chain_counts_once_for_each_insertion_role() {
    let poses = vec![pose(0.), pose(3.5), pose(7.), pose(10.5)];
    let mc = build(poses.clone(), 2.);
    assert_eq!(mc.recompute_chem(), -2.);
    for (i, &p) in poses.iter().enumerate() {
        let mut removed = poses.clone();
        removed.remove(i);
        assert_eq!(build(removed, 2.).chem_energy(), 0.);
        assert_eq!(mc.well_and_chem_pairs(i, p).1, -2.);
        assert_eq!(mc.well_and_chem_pairs(i, pose(25.)).1, 0.);
    }
    let flipped = Pose {
        orientation: [0., 0., 0., 1.],
        ..poses[3]
    };
    assert!(mc.well_and_chem_pairs(3, flipped).1.abs() < 1e-8);
}

#[test]
fn repeat_proposal_freezes_spectators_and_counts_all_centers() {
    let d = DockSettings {
        library: true,
        sigma_translation: 0.25,
        sigma_rotation: 0.1,
        uniform_weight: 0.4,
        ..Default::default()
    };
    let mut rng = StdRng::seed_from_u64(7);
    let chain = |x, weight| {
        build(vec![pose(0.), pose(3.5), pose(7.), pose(x)], weight)
            .with_contact_library(0.6)
            .unwrap()
    };
    let uniform = 1. / (4. / 3. * std::f64::consts::PI * 35_f64.powi(3));
    let peak = 1. / (std::f64::consts::PI * (d.sigma_translation * d.sigma_rotation).powi(3));
    // Two directed paths times two directions give -3.5, 3.5, 3.5, 10.5.
    for x in [10.5, 25.] {
        let mc = chain(x, 0.);
        for (y, copies) in [(-3.5, 1.), (3.5, 2.), (10.5, 1.), (25., 0.)] {
            let q = mc.repeat_dock_log_density(3, pose(y), &d).exp();
            let expected = 0.4 * uniform + 0.6 * copies * peak / 4.;
            assert!((q / expected - 1.).abs() < 1e-12);
        }
        // Removing the middle body leaves no two-edge spectator path.
        assert!((mc.repeat_dock_log_density(1, pose(x), &d).exp() / uniform - 1.).abs() < 1e-12);
    }
    assert!(chain(10.5, 2.).step_repeat_dock(&mut rng, &d).is_err());

    // A body already at a repeat peak can move to another peak without
    // paying the uniform-to-peak penalty. Restart each trial at the peak.
    let mut accepted = 0;
    for _ in 0..100 {
        let mut mc = chain(10.5, 0.);
        mc.step_repeat_dock(&mut rng, &d).unwrap();
        accepted += mc.stats.repeat_accepted;
        assert_eq!(mc.chem_energy(), 0.);
        assert_eq!(mc.recompute_chem(), 0.);
    }
    assert!(accepted > 0);
}
