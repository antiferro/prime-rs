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

    // > ```
    // > Rcut = 3.0 # cutoff radius
    // > ```
    // > <https://colab.research.google.com/drive/1AlfjQETV_jZ0JQnV5M3FGwAM2SGCl2aU>

    // OK...
    // I'm not sure it's the best algorithm.
    //
    // If I have
    // H-O-H
    // And the indices of H, O, and H are 0, 1, and 2 respectively then
    // edge_index = [[0, 1, 1, 2], [1, 0, 2, 1]]
    // than means, 0 connects to 1, 1 connects to 0, 1 connects to 2, and 2 connects to 1.
    // Note it's bidirectional (redundant).
    let (edge_index, lengths, vectors) = {
        let cutoff = 3.0;

        let mut indices1 = Vec::<i32>::new();
        let mut indices2 = Vec::<i32>::new();
        let mut lengths = Vec::new();
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut zs = Vec::new();

        for (index1, atom1) in molecule.atoms.clone().into_iter().enumerate() {
            for (index2, atom2) in molecule.atoms.clone().into_iter().enumerate() {
                if index1 == index2 {
                    continue;
                };

                let x = atom2.x - atom1.x;
                let y = atom2.y - atom1.y;
                let z = atom2.z - atom1.z;

                let length = x * x + y * y + z * z;

                if length <= cutoff {
                    indices1.push(index1 as i32);
                    indices2.push(index2 as i32);
                    lengths.push(length);
                    xs.push(x);
                    ys.push(y);
                    zs.push(z);
                }
            }
        }

        let edge_index_colmaj = [&indices1[..], &indices2[..]]
            .concat()
            .into_iter()
            .collect();
        let vectors_colmaj = [&xs[..], &ys[..], &zs[..]].concat().into_iter().collect();

        (
            Tensor::from_vec_col_major(vec![lengths.len(), 2], edge_index_colmaj)?,
            Tensor::from_vec_col_major(vec![lengths.len()], lengths.clone())?,
            Tensor::from_vec_col_major(vec![lengths.len(), 3], vectors_colmaj)?,
        )
    };

    edge_index.print()?;
    lengths.print()?;
    vectors.print()?;

    Ok(())
}
