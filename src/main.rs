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

    edge_attributes.print()?;

    Ok(())
}
