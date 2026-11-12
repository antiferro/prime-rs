mod data_preparation;
mod xyz;

use std::error::Error;

use antiferro_pretty::Pretty;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{Tensor, TensorSessionOpsExt};

use crate::data_preparation::prepare_data;
use crate::xyz::read_xyz_file;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();

    let molecule = {
        let molecules = read_xyz_file(&args[1]);
        molecules[0].clone()
    };

    let cutoff = 3.0; // ångstroms

    let (positions, node_attrs, edge_index, lengths, vectors) = prepare_data(molecule, cutoff);

    positions.print()?;
    node_attrs.print()?;
    edge_index.print()?;
    lengths.print()?;
    vectors.print()?;

    // Embeddings.
    // I ran the Python reference implementation and the value of `initial_node_features` is different each run.
    // Is there randomness in the embeddings step?
    // `edge_features` and `edge_attributes` are same each run.

    let num_edges = lengths.shape()[1];

    let mut engine = CpuEngine::serial();

    let edge_attributes = {
        let unit_vectors = vectors.div(&lengths, &mut engine)?;

        let mut colmaj = Vec::new();
        for node_index in 0..num_edges {
            let ex = unit_vectors.get::<f64>(&[0, node_index])?;
            let ey = unit_vectors.get::<f64>(&[1, node_index])?;
            let ez = unit_vectors.get::<f64>(&[2, node_index])?;

            let y00 = 1.0f64;
            let y10 = (3.0f64).sqrt() * ex;
            let y11 = (3.0f64).sqrt() * ey;
            let y12 = (3.0f64).sqrt() * ez;
            let y20 = (15.0f64).sqrt() * ez * ex;
            let y21 = (15.0f64).sqrt() * ex * ey;
            let y22 = (5.0f64).sqrt() * (ey * ey - ez * ez / 2.0 - ex * ex / 2.0);
            let y23 = (15.0f64).sqrt() * ey * ez;
            let y24 = (15.0f64).sqrt() * (ez * ez / 2.0 - ex * ex / 2.0);

            colmaj.push(y00);
            colmaj.push(y10);
            colmaj.push(y11);
            colmaj.push(y12);
            colmaj.push(y20);
            colmaj.push(y21);
            colmaj.push(y22);
            colmaj.push(y23);
            colmaj.push(y24);
        }

        Tensor::from_vec_col_major(vec![9, num_edges], colmaj)?
    };

    println!("edge_attributes");
    edge_attributes.print()?;

    // According to the reference implementation, the shape is [num_edge (74), num_bessel_func (8)].
    // Ref: mace's source code (python), mace/modules/blocks.py, `RadialEmbeddingBlock`.
    let edge_features = {
        // `edge_features` is constructed from:
        // - `lengths`
        // - `node_attrs`
        // - `edge_index`

        // In the reference implementation,
        // - radial_type is "bessel" (the default)
        // - distance_transform is "None" (the default)
        // - apply_cutoff is True (the default)
        // - num_polynomial_cutoff is 6
        // - r_max is same as `cutoff`.
        // Ref: mace's source code, mace/modules/model.py, `MACE` class.

        // BesselBasis and PolynomialCutoff is in mace/modules/radial.py.

        // ???

        // My clone of `mace.radial.BesselBasis`.
        let radial = {
            let r_max = cutoff;
            let num_basis = 8usize;

            let bessel_weights = Tensor::from_vec_col_major(
                vec![num_basis, 1],
                (1..(num_basis + 1)).into_iter().map(|a| a as f64).collect(),
            )?
            .scale_real(std::f64::consts::PI / r_max, &mut engine)?; // [num_basis, 1]

            // lengths [1, num_edges]

            bessel_weights
                .mul(&lengths, &mut engine)? // [num_basis,num_edges]
                .sin(&mut engine)?
                .div(&lengths, &mut engine)?
                .scale_real((2.0 / r_max).sqrt(), &mut engine)?
        };

        println!("radial");
        radial.print()?;

        // My colne of `mace.radial.PolynomialCutoff`.
        let pcutoff = {
            let r_max = cutoff;
            let p = 6;
            let r_over_r_max = lengths.scale_real(1.0 / r_max, &mut engine)?;

            // TODO (?): In the reference implementation (original MACE, python)
            // there is `envelope * (x < r_max)`.
            // What is `x < r_max` for?
            // `x` is supposed to be `length` which is already cutoffed by r_max,
            // so what is it for?
            // `x < r_max` is not implemented here.

            Tensor::from_vec_col_major(vec![], vec![1.0])?
                .sub(
                    &r_over_r_max
                        .pow(
                            &Tensor::from_vec_col_major(vec![], vec![p as f64])?,
                            &mut engine,
                        )?
                        .scale_real(((p + 1) * (p + 2) / 2) as f64, &mut engine)?, // one of p + 1 or p + 2 is even so it can divisible by two, still int
                    &mut engine,
                )?
                .add(
                    &r_over_r_max
                        .pow(
                            &Tensor::from_vec_col_major(vec![], vec![(p + 1) as f64])?,
                            &mut engine,
                        )?
                        .scale_real((p * (p + 2)) as f64, &mut engine)?,
                    &mut engine,
                )?
                .sub(
                    &r_over_r_max
                        .pow(
                            &Tensor::from_vec_col_major(vec![], vec![(p + 2) as f64])?,
                            &mut engine,
                        )?
                        .scale_real((p * (p + 1) / 2) as f64, &mut engine)?,
                    &mut engine,
                )?
        };

        println!("pcutoff");
        pcutoff.print()?;

        radial.mul(&pcutoff, &mut engine)?
    };

    println!("edge_features");
    edge_features.print()?;

    // Node embedding
    // At this point, it's mysterious for me because
    // the reference implementation (python mace) gives me
    // different result each time.
    // The same element has same rows though.
    // Maybe it's sampled randomly as the initial condition?

    // mace/modules/blocks.py (the reference implementation) has LinearNodeEmbeddingBlock.
    // mace/modules/wrapper_ops.py (the ref implementation) has Linear (not torch nn linear).
    // o3.Linear?
    // `irreps_in` and `irreps_out` are o3.Irreps

    // ???

    Ok(())
}
