mod xyz;

use std::error::Error;

use tenferro_runtime::Tensor;

use antiferro_pretty::Pretty;

use crate::xyz::read_xyz_file;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();

    let molecule = {
        let molecules = read_xyz_file(&args[1]);
        molecules[0].clone()
    };

    println!("{molecule:?}");

    // Tenferro time!
    // I now noticed tenferro becomes v0.10 :D

    // x1 x2 ... xn
    // y1 y2 ... yn
    // z1 z2 ... zn

    let positions = {
        let mut colmaj = Vec::new();
        for atom in &molecule.atoms {
            colmaj.push(atom.x);
            colmaj.push(atom.y);
            colmaj.push(atom.z);
        }
        Tensor::from_vec_col_major(vec![3, molecule.atoms.len()], colmaj)?
    };

    positions.print()?;

    // Probably `node_attrs` is one hot repr for elements.
    // TODO: [H, C, O]. Currently hardcoded.
    let node_attrs = {
        let mut colmaj = Vec::new();
        for atom in &molecule.atoms {
            colmaj.push(if atom.element == "H" { 1.0 } else { 0.0 });
            colmaj.push(if atom.element == "C" { 1.0 } else { 0.0 });
            colmaj.push(if atom.element == "O" { 1.0 } else { 0.0 });
        }
        let num_elements = 3;
        Tensor::from_vec_col_major(vec![num_elements, molecule.atoms.len()], colmaj)?
    };

    node_attrs.print()?;

    // edge_index. What is this?
    //
    // > The 'edges' are stored by a list of 'senders' and 'receievers', which represent the start and end point of each edge.
    // > <https://colab.research.google.com/drive/1AlfjQETV_jZ0JQnV5M3FGwAM2SGCl2aU>
    //
    // But the .xyz file only contains the atom positions. How do I know which atom connects to which atoms?

    Ok(())
}
