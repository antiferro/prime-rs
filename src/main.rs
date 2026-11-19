mod xyz;

use std::error::Error;

use antiferro_pretty::Pretty;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{Tensor, TensorSessionOpsExt};

use crate::xyz::read_xyz_file;

fn _main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();

    let molecule = {
        let molecules = read_xyz_file(&args[1]);
        molecules[0].clone()
    };

    let positions = {
        let mut colmaj = Vec::new();
        for atom in &molecule.atoms {
            colmaj.push(atom.x);
            colmaj.push(atom.y);
            colmaj.push(atom.z);
        }
        Tensor::from_vec_col_major(vec![3, molecule.atoms.len()], colmaj)?
    }; // [3, num_atoms]
    println!("positions");
    positions.print()?;

    let node_attrs = {
        let mut colmaj = Vec::new();
        let elements = ["H", "C", "O"];
        for atom in &molecule.atoms {
            for element in &elements {
                colmaj.push(if atom.element == *element { 1.0 } else { 0.0 });
            }
        }
        Tensor::from_vec_col_major(vec![elements.len(), molecule.atoms.len()], colmaj)?
    }; // [num_elements, num_atoms]
    println!("node_attrs");
    node_attrs.print()?;

    let cutoff = 3.0; // ångstroms

    let (num_edges, edge_index, lengths, vectors) = {
        let mut indices1 = Vec::new();
        let mut indices2 = Vec::new();
        let mut lengths_colmaj = Vec::new();
        let mut vectors_colmaj = Vec::new();
        let mut num_edges = 0;

        for (index1, atom1) in molecule.atoms.iter().enumerate() {
            for (index2, atom2) in molecule.atoms.iter().enumerate() {
                if index1 == index2 {
                    continue;
                };

                let delta_x = atom2.x - atom1.x;
                let delta_y = atom2.y - atom1.y;
                let delta_z = atom2.z - atom1.z;

                let length = (delta_x * delta_x + delta_y * delta_y + delta_z * delta_z).sqrt();

                if length > cutoff {
                    continue;
                }

                indices1.push(index1 as i32);
                indices2.push(index2 as i32);
                lengths_colmaj.push(length);
                vectors_colmaj.push(delta_x);
                vectors_colmaj.push(delta_y);
                vectors_colmaj.push(delta_z);
                num_edges += 1;
            }
        }

        let mut edge_index_colmaj = Vec::new();
        edge_index_colmaj.append(&mut indices1);
        edge_index_colmaj.append(&mut indices2);

        (
            num_edges,
            Tensor::from_vec_col_major(vec![num_edges, 2], edge_index_colmaj)?,
            Tensor::from_vec_col_major(vec![1, num_edges], lengths_colmaj)?,
            Tensor::from_vec_col_major(vec![3, num_edges], vectors_colmaj)?,
        )
    };

    // [num_edges, 2]
    println!("edge_index");
    edge_index.print()?;

    // [1, num_edges]
    println!("lengths");
    lengths.print()?;

    // [3, num_edges]
    println!("vectors");
    vectors.print()?;

    let mut engine = CpuEngine::serial();

    let unit_vectors = vectors.div(&lengths, &mut engine)?; // [3, num_edges]
    println!("unit_vectors");
    unit_vectors.print()?;

    let edge_attributes = {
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
    }; // [9, num_edges]
    println!("edge_attributes");
    edge_attributes.print()?;

    let radial = {
        let num_basis = 8;

        let a = Tensor::from_vec_col_major(
            vec![num_basis, 1],
            (1..(num_basis as i32 + 1)).map(f64::from).collect(),
        )?
        .scale_real(std::f64::consts::PI / cutoff, &mut engine)?; // [num_basis, 1]

        let a = a.mul(&lengths, &mut engine)?; // [num_basis, num_edges]

        a.sin(&mut engine)?
            .div(&lengths, &mut engine)?
            .scale_real((2.0 / cutoff).sqrt(), &mut engine)?
    }; // [num_basis, num_edges]
    println!("radial");
    radial.print()?;

    let fcut = {
        // TODO: In mace-torch, there is `x < r_max`.

        let p = 6;
        let a = lengths.scale_real(1.0 / cutoff, &mut engine)?; // r / r_max

        Tensor::from_vec_col_major(vec![], vec![1.0])?
            .sub(
                &a.pow(
                    &Tensor::from_vec_col_major(vec![], vec![p as f64])?,
                    &mut engine,
                )?
                .scale_real(((p + 1) * (p + 2) / 2) as f64, &mut engine)?,
                &mut engine,
            )?
            .add(
                &a.pow(
                    &Tensor::from_vec_col_major(vec![], vec![(p + 1) as f64])?,
                    &mut engine,
                )?
                .scale_real((p * (p + 2)) as f64, &mut engine)?,
                &mut engine,
            )?
            .sub(
                &a.pow(
                    &Tensor::from_vec_col_major(vec![], vec![(p + 2) as f64])?,
                    &mut engine,
                )?
                .scale_real((p * (p + 1) / 2) as f64, &mut engine)?,
                &mut engine,
            )?
    }; // [1, num_edges]
    println!("fcut");
    fcut.print()?;

    let edge_features = radial.mul(&fcut, &mut engine)?; // [num_basis, num_edges]
    println!("edge_features");
    edge_features.print()?;

    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();

    let configs_path = &args[1]; // .xyz
    let model_path = &args[2]; // .safetensors (use converter.py to convert a .model!)

    // .xyz may contains multiple molecules.
    // The original mace code seems to calculate them in parallel.
    // For now, my engine only calculates the first molecule
    let atoms = {
        let molecules = read_xyz_file(&args[1]);
        molecules[0].clone()
    };

    let model = safetenferro::load_safetensors_permuted(model_path)?;

    for (name, tensor) in model {
        println!("{name}");
        tensor.print()?;
    }

    // `data.AtomicData.from_config` from the official Python implementation mace
    // It returns an instance of AtomicData with a lot of fields (35)!
    // And I'm not sure, for usual inference workflow, whether
    // all of them are needed.
    // so, I'll implement each field
    // as I found the field
    // is actually needed for the computation.

    // `get_model_output` (from mace/cli/eval_configs.py from the official python mace)
    // This line does all the inference work!
    // Where is this function from? -> in the same file.
    //
    // `model(batch, **forward_args)` (from get_model_output, from python mace)
    // The architecture is already inside the pickle model perhaps?
    // The `print` of the `model` shows `ScaleShiftMACE` so
    // do I have to learn from it?
    // It's on mace/modules/models.py
    // ok it becomes clearer gradually!
    //
    // The problem is, although the same code is available
    // on mace/modules/model.py (maybe for training)
    // but if the architecture code is inside the model,
    // how do I practice my usual
    // "read and understant code written by other people" workflow
    // (that is, put `print` for each statements)?
    // Maybe don't use the `model` call and
    // instead extract model parameter tensors
    // from .model
    // and then put these tensors into the models.py?
    // I hope it works...
    //
    // ScaleShiftMACE has two parameters for the constructor.
    // atomic_inter_scale?
    // atomic_inter_shift?
    // ScaleShiftBlock.
    // -> I can access them by model.scaLe_shift.{scale,shift}ga
    // Are they hyperparameters or learned parameters?

    // ScalShiftMACE also takes kwargs for the `MACE` class...
    // And it has 15 required arguments for __init__...
    // And to retrieve these arguments from .model pickle
    // I have to search the source code deep...
    // For example I'm searcing for num_bessel
    // and I have model.radial_embedding.bessel_fn.num_basis
    // but I still have to go deeper...
    // (num_basis is probably stored in torch.linspace in BesselBasis.bessel_weights
    // or alternatively I can obtain the shape of the bessel.weights to indirectly obtain
    // num_bessel...
    //
    // Can I retrieve ALL the torch tensors from a torch module?
    // -> Thankfully, there IS! -> named_buffers and named_parameters!

    Ok(())
}

// Whoa, tenferro got a logo! cool
// And tenferro is now v0.12!
// (I'll bump tenferro later by the way)
