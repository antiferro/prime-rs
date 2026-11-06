mod data_preparation;
mod xyz;

use std::error::Error;

use antiferro_pretty::Pretty;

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

    // \ / m
    //  Y      ---- spherical harmonics! ----
    //  |  l

    let x = *vectors.get::<f64>(&[0, 0])?;
    let y = *vectors.get::<f64>(&[1, 0])?;
    let z = *vectors.get::<f64>(&[2, 0])?;

    let r = (x * x + y * y + z * z).sqrt();

    let ex = x / r;
    let ey = y / r;
    let ez = z / r;

    let y00 = 1.0f64;

    let y10 = (3.0f64).sqrt() * ex;
    let y11 = (3.0f64).sqrt() * ey;
    let y12 = (3.0f64).sqrt() * ez;

    let y20 = (15.0f64).sqrt() * ez * ex;
    let y21 = (15.0f64).sqrt() * ex * ey;
    let y22 = (5.0f64).sqrt() * (ey * ey - ez * ez / 2.0 - ex * ex / 2.0);
    let y23 = (15.0f64).sqrt() * ey * ez;
    let y24 = (15.0f64).sqrt() * (ez * ez / 2.0 - ex * ex / 2.0);

    println!("{y00} {y10} {y11} {y12} {y20} {y21} {y22} {y23} {y24}");

    Ok(())
}
