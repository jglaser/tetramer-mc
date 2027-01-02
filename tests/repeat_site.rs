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

fn periodic_endpoint() -> serde_json::Value {
    serde_json::json!({
        "flags":[], "weights":[0,0,0,0,0,0,0],
        "endpoint_weights":{"C":[0,0]}, "endpoint_mayer":true, "endpoint_wedge":[0],
        "endpoint_orientation":[0,0,0,0,0,0,0,0], "interface_weights":vec![vec![1.;4];6],
        "interface_offset":-20.
    })
}

#[test]
fn cut_volume_preserves_dilute_isobaric_measure() {
    use std::{fs, process::Command};
    let dir = std::env::temp_dir().join(format!("cut-volume-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    for (name, value) in [
        ("endpoint", periodic_endpoint()),
        (
            "shape",
            serde_json::json!({"volume":14,"atoms":[{"center":[0,0,0],"radius":1.5}],"atom_names":[["ALA",1,"CA"]]}),
        ),
        (
            "cell",
            serde_json::json!({"matrix":[[40,0,0],[0,40,0],[0,0,40]],"inverse":[[0.025,0,0],[0,0.025,0],[0,0,0.025]],"poses":[pose(0.)]}),
        ),
        (
            "schedule",
            serde_json::json!({"count":4,"pressure":1e-7,"insertions":1,"cut_volume":true,"fine_volume":true,"burn":1000,"samples":50000}),
        ),
    ] {
        fs::write(dir.join(format!("{name}.json")), value.to_string()).unwrap();
    }
    let output = Command::new(env!("CARGO_BIN_EXE_crystal-probe"))
        .arg("thermo")
        .arg(&dir)
        .arg(dir.join("schedule.json"))
        .arg("903")
        .output()
        .unwrap();
    fs::remove_dir_all(dir).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let frame: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let samples = frame["samples"].as_array().unwrap();
    // In the dilute limit pV is Gamma(N + 1, 1), not Gamma(1, 1).
    let pv = 4e-7
        * samples
            .iter()
            .map(|row| row[1].as_f64().unwrap())
            .sum::<f64>()
        / samples.len() as f64;
    assert!((pv - 5.).abs() < 0.5, "{pv}");
}

#[test]
fn spring_refresh_samples_anchored_einstein_molecule() {
    use std::{fs, process::Command};
    let dir = std::env::temp_dir().join(format!("spring-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    for (name, value) in [
        ("endpoint", periodic_endpoint()),
        (
            "shape",
            serde_json::json!({"volume":14,"atoms":[{"center":[0,0,0],"radius":1.5}],"atom_names":[["ALA",1,"CA"]]}),
        ),
        (
            "cell",
            serde_json::json!({"matrix":[[40,0,0],[0,40,0],[0,0,40]],"inverse":[[0.025,0,0],[0,0.025,0],[0,0,0.025]],"poses":[pose(0.),pose(16.)]}),
        ),
        (
            "schedule",
            serde_json::json!({"springs":[1000.],"refresh":true,"burn":50,"samples":5000}),
        ),
    ] {
        fs::write(dir.join(format!("{name}.json")), value.to_string()).unwrap();
    }
    let output = Command::new(env!("CARGO_BIN_EXE_crystal-probe"))
        .arg("thermo")
        .arg(&dir)
        .arg(dir.join("schedule.json"))
        .arg("902")
        .output()
        .unwrap();
    fs::remove_dir_all(dir).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let frame: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let samples = frame["samples"].as_array().unwrap();
    let kh = 1000.
        * samples
            .iter()
            .map(|row| row[0].as_f64().unwrap())
            .sum::<f64>()
        / samples.len() as f64;
    // Three free translational and six angular coordinates shared by two bodies.
    assert!((kh - 2.25).abs() < 0.1, "{kh}");
}

#[test]
fn exchange_tracks_shared_atom_incidence_through_periodic_images() {
    use std::{fs, process::Command};
    let dir = std::env::temp_dir().join(format!("exchange-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let model = periodic_endpoint();
    let fields = [1., -2.].map(|w| {
        let mut field = model.clone();
        field["interface_field"] = serde_json::json!([w]);
        field["interface_offset"] = serde_json::json!(-19.5);
        field
    });
    for (name, value) in [
        (
            "shape",
            serde_json::json!({"volume":14,"atoms":[{"center":[0,0,0],"radius":1.5}],"atom_names":[["ALA",1,"CA"]]}),
        ),
        ("endpoint", model),
        ("fields", serde_json::json!(fields)),
        (
            "cell",
            serde_json::json!({"matrix":[[20,0,0],[0,20,0],[0,0,20]],"inverse":[[0.05,0,0],[0,0.05,0],[0,0,0.05]],"poses":[pose(0.),pose(16.5)]}),
        ),
        (
            "schedule",
            serde_json::json!({"intervals":2,"preparation":2,"rounds":8,"stride":1,"anneal":false}),
        ),
    ] {
        fs::write(dir.join(format!("{name}.json")), value.to_string()).unwrap();
    }
    let output = Command::new(env!("CARGO_BIN_EXE_crystal-probe"))
        .arg("exchange")
        .arg(&dir)
        .arg(dir.join("schedule.json"))
        .arg("901")
        .output()
        .unwrap();
    fs::remove_dir_all(dir).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    assert_eq!(text.lines().count(), 8);
    for (step, line) in text.lines().enumerate() {
        let rows: Vec<[f64; 7]> = serde_json::from_str(line).unwrap();
        assert_eq!(rows.len(), 5);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(&row[1..4], &[-20., -0.5, 2.5]);
            if step == 1 {
                assert_eq!(row[0], [1., 0., 3., 2., 4.][i]);
            }
        }
    }
}

#[test]
fn joint_cap_partition_counts_overlaps_and_lost_contacts() {
    use std::{fs, process::Command};
    let dir = std::env::temp_dir().join(format!("joint-caps-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(
        dir.join("shape.json"),
        r#"{"volume":14,"atoms":[{"center":[0,0,0],"radius":1.5}],"atom_names":[["ALA",1,"CA"]]}"#,
    )
    .unwrap();
    let model = serde_json::json!({
        "flags":[], "weights":[0,0,0,0,0,0,0],
        "endpoint_weights":{"C":[0,0]}, "endpoint_mayer":true, "endpoint_wedge":[0],
        "endpoint_orientation":[0,0,0,0,0,0,0,0], "interface_weights":vec![vec![1.;4];6],
        "interface_offset":-1.
    });
    fs::write(dir.join("endpoint.json"), model.to_string()).unwrap();
    let reference = dir.join("pair.json");
    fs::write(
        &reference,
        serde_json::to_vec(&[pose(0.), pose(3.5)]).unwrap(),
    )
    .unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_crystal-probe"))
        .arg("basin")
        .arg(&dir)
        .arg(reference)
        .args(["101", "1024", "4", "--incidence"])
        .output()
        .unwrap();
    fs::remove_dir_all(dir).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    let samples = v["incidence"].as_array().unwrap();
    assert_eq!(samples.len(), 1024);
    let mut bound = 0;
    for sample in samples {
        if !sample.as_array().unwrap().is_empty() {
            assert_eq!(sample, &serde_json::json!([[0, 1, [0, 0]]]));
            bound += 1;
        }
    }
    assert_eq!(v["mean_energy"].as_f64().unwrap(), -(bound as f64) / 1024.);
    // The difference of two independent ball samples has radial density
    // proportional to r^2 times the intersection volume of two balls.
    let cdf = |d: f64| {
        let a: f64 = 0.75;
        let dr = 2. * a / 10000.;
        (0..10000)
            .map(|i| {
                let r = (i as f64 + 0.5) * dr;
                let density = 3. * r * r / a.powi(3) * (1. - 0.75 * r / a + (r / a).powi(3) / 16.);
                let cos = (d * d - 3.5 * 3.5 - r * r) / (7. * r);
                dr * density * (1. + cos.clamp(-1., 1.)) / 2.
            })
            .sum::<f64>()
    };
    let hard = 1. - cdf(3.);
    let z = hard + (1_f64.exp() - 1.) * (cdf(4.) - cdf(3.));
    assert!((v["log_hard"].as_f64().unwrap() - hard.ln()).abs() < 0.035);
    assert!((v["log_z"].as_f64().unwrap() - z.ln()).abs() < 0.05);
}

#[test]
fn fixed_interface_residual_is_normalized_and_symmetric() {
    let shape: Shape = serde_json::from_str(
        r#"{"volume":14,"atoms":[{"center":[0,0,0],"radius":1.5}],"atom_names":[["ALA",1,"CA"]]}"#,
    )
    .unwrap();
    let mut chem = ChemistryModel::default();
    chem.endpoint_weights.insert("C".into(), [0.; 2]);
    chem.endpoint_mayer = true;
    chem.interface_weights = vec![vec![1.; 4]; 6];
    chem.interface_residual = vec![vec![0.; 4]; 6];
    chem.interface_residual[0][2] = 3.;
    chem.prepare_endpoints(&shape).unwrap();
    for (x, y) in [(0., 3.8), (3.8, 0.)] {
        assert_eq!(chem.pair_energy(&[[0.; 3]], 5., pose(x), pose(y)), -1.5);
    }
    chem.interface_residual[0].pop();
    assert!(chem.prepare_endpoints(&shape).is_err());
}

#[test]
fn field_counts_the_same_atom_on_both_monomers_and_matches_only_contacts() {
    let shape: Shape = serde_json::from_str(
        r#"{"volume":14,"atoms":[{"center":[0,0,0],"radius":1.5}],"atom_names":[["ALA",1,"CA"]]}"#,
    )
    .unwrap();
    let mut chem = ChemistryModel::default();
    chem.endpoint_weights.insert("C".into(), [0.; 2]);
    chem.endpoint_mayer = true;
    chem.interface_weights = vec![vec![1.; 4]; 6];
    chem.interface_field = vec![1.5];
    chem.interface_offset = 0.25;
    chem.prepare_endpoints(&shape).unwrap();
    let energy = |x| chem.pair_energy(&[[0.; 3]], 5., pose(0.), pose(x));
    assert_eq!(energy(3.8), -1.25);
    assert_eq!(energy(4.1), 0.);
    chem.interface_field.push(1.);
    assert!(chem.prepare_endpoints(&shape).is_err());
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
fn paired_repeat_uses_shared_paths_and_atomic_phase_updates() {
    let xy = |x, y| Pose {
        position: [x, y, 0.],
        ..pose(x)
    };
    let sites = [xy(3.5, 3.5), xy(7., 3.5)];
    let d = DockSettings {
        library: true,
        sigma_translation: 0.1,
        sigma_rotation: 0.05,
        uniform_weight: 0.25,
        ..Default::default()
    };
    let mut rng = StdRng::seed_from_u64(104);
    let mut accepted = 0;
    let mut blocked = 0;
    for trial in 0..100 {
        let mut poses = vec![xy(0., 3.5), pose(0.), pose(3.5), pose(7.)];
        poses.extend(sites);
        let mut mc = build_fixed(
            poses.clone(),
            0.,
            vec![true, true, true, true, false, false],
        )
        .with_contact_library(0.8)
        .unwrap();
        // One of two directed paths gives both sites. Mixing one site
        // from each path has only the uniform-pair floor.
        let volume = 4. / 3. * std::f64::consts::PI * 35_f64.powi(3);
        let peak = 1. / (std::f64::consts::PI * (d.sigma_translation * d.sigma_rotation).powi(3));
        let floor = 0.25 / volume.powi(2);
        let q = mc.repeat_pair_density([4, 5], sites, &d);
        assert!((q / (floor + 0.75 * peak.powi(2) / 2.) - 1.).abs() < 1e-12);
        let mixed = [sites[0], xy(3.5, 3.5)];
        assert!((mc.repeat_pair_density([4, 5], mixed, &d) / floor - 1.).abs() < 1e-12);
        if trial % 2 == 0 {
            mc.enable_internal_phase(7, 0.75, &mut rng).unwrap();
        }
        if mc.step_repeat_pair(&mut rng, &d).unwrap() {
            accepted += mc.stats.pair_accepted;
            assert_eq!(mc.poses()[..4], poses[..4]);
            assert_ne!(mc.poses()[4], poses[4]);
            assert_ne!(mc.poses()[5], poses[5]);
        } else {
            blocked += mc.stats.hard_rejected;
            assert_eq!(mc.poses(), poses);
        }
        assert!((mc.phase_energy(true) - mc.phase_energy(false)).abs() < 1e-10);
        assert!((mc.chem_energy() - mc.recompute_chem()).abs() < 1e-10);
        let contacts = mc
            .poses()
            .iter()
            .enumerate()
            .map(|(i, p)| {
                mc.poses()[..i]
                    .iter()
                    .filter(|q| {
                        tetramer_mc::math::norm(tetramer_mc::math::sub(p.position, q.position))
                            <= 3.8
                    })
                    .count()
            })
            .sum::<usize>();
        assert_eq!(mc.library(usize::MAX).len(), 2 * contacts);
    }
    assert!(accepted > 0 && blocked > 0);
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
