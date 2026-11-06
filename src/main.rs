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

    let (positions, node_attrs, edge_index, lengths, vectors) = prepare_data(molecule);

    positions.print()?;
    node_attrs.print()?;
    edge_index.print()?;
    lengths.print()?;
    vectors.print()?;

    Ok(())
}
