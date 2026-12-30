use tetramer_mc::{
    geometry::{Shape, SphereTree},
    math::Pose,
    morph_mc::{ChemistryModel, MorphMc, SquareWell},
    solvation::{GaussConvention, SolvationModel},
    spherical::Container,
};

#[test]
fn repeated_chain_counts_once_for_each_insertion_role() {
    let shape: Shape = serde_json::from_str(
        r#"{"volume":14,"atoms":[{"center":[0,0,0],"radius":1.5}],"atom_names":[["ALA",1,"CA"]]}"#,
    )
    .unwrap();
    let tree = SphereTree::new(shape).unwrap();
    let chem: ChemistryModel = serde_json::from_str(
        r#"{"weights":[0,0,0,0,0,0,0],"flags":[],"endpoint_weights":{"C":[0,0]},
        "endpoint_mayer":true,"endpoint_mayer_wedge":true,"endpoint_wedge":[0],"endpoint_repeat":2}"#,
    ).unwrap();
    let pose = |x| Pose {
        position: [x, 0., 0.],
        orientation: [1., 0., 0., 0.],
    };
    let build = |poses: Vec<Pose>| {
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
            poses.clone(),
            vec![false; poses.len()],
        )
        .unwrap()
        .with_chemistry_model(chem.clone())
        .unwrap()
    };
    let poses = vec![pose(0.), pose(3.5), pose(7.), pose(10.5)];
    let mc = build(poses.clone());
    assert_eq!(mc.recompute_chem(), -2.);
    for (i, &p) in poses.iter().enumerate() {
        let mut removed = poses.clone();
        removed.remove(i);
        assert_eq!(build(removed).chem_energy(), 0.);
        assert_eq!(mc.well_and_chem_pairs(i, p).1, -2.);
        assert_eq!(mc.well_and_chem_pairs(i, pose(25.)).1, 0.);
    }
    let flipped = Pose {
        orientation: [0., 0., 0., 1.],
        ..poses[3]
    };
    assert!(mc.well_and_chem_pairs(3, flipped).1.abs() < 1e-8);
}
