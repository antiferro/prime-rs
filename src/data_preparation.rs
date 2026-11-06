use tenferro_runtime::Tensor;

use crate::xyz::Molecule;

pub fn prepare_data(molecule: Molecule) -> (Tensor, Tensor, Tensor, Tensor, Tensor) {
    let positions = {
        let mut colmaj = Vec::new();
        for atom in &molecule.atoms {
            colmaj.push(atom.x);
            colmaj.push(atom.y);
            colmaj.push(atom.z);
        }
        Tensor::from_vec_col_major(vec![3, molecule.atoms.len()], colmaj).unwrap()
    };

    // TODO: Elements are hardcoded: [H, C, O].
    let node_attrs = {
        let mut colmaj = Vec::new();
        for atom in &molecule.atoms {
            colmaj.push(if atom.element == "H" { 1.0 } else { 0.0 });
            colmaj.push(if atom.element == "C" { 1.0 } else { 0.0 });
            colmaj.push(if atom.element == "O" { 1.0 } else { 0.0 });
        }
        let num_elements = 3;
        Tensor::from_vec_col_major(vec![num_elements, molecule.atoms.len()], colmaj).unwrap()
    };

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

                let length = (x * x + y * y + z * z).sqrt();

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
            Tensor::from_vec_col_major(vec![lengths.len(), 2], edge_index_colmaj).unwrap(),
            Tensor::from_vec_col_major(vec![lengths.len()], lengths.clone()).unwrap(),
            Tensor::from_vec_col_major(vec![lengths.len(), 3], vectors_colmaj).unwrap(),
        )
    };

    (positions, node_attrs, edge_index, lengths, vectors)
}
