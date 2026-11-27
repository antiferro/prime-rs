mod xyz;

use std::collections::HashMap;

use antiferro_pretty::Pretty;
use std::error::Error;
use tenferro_cpu::CpuEngine;
use tenferro_einsum::TensorEinsumExt;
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
    let molecule = {
        let molecules = read_xyz_file(&args[1]);
        molecules[0].clone()
    };

    let model = safetenferro::load_safetensors_permuted(model_path)?;

    for (name, tensor) in &model {
        println!("\x1b[1m{name}\x1b[22m");
    }

    // `data.AtomicData.from_config` from the official Python implementation mace
    // It returns an instance of AtomicData with a lot of fields (35)!
    // I'll implement each field
    // as I found the field
    // is actually needed for the computation.

    // To explore a pickled MACE code by putting print-breakpoints
    // Add this on `get_model_output` on `mace/cli/eval_configs.py`.
    //
    // ```
    // from mace.modules.models import ScaleShiftMACE
    // print(f"\x1b[31m{isinstance(model, ScaleShiftMACE)}\x1b[39m")
    //
    // from copy import deepcopy
    // copied_model = deepcopy(model)
    // print(f"\x1b[31m{isinstance(copied_model, ScaleShiftMACE)}\x1b[39m")
    //
    // from functools import partial
    // copied_model.forward = partial(ScaleShiftMACE.forward, copied_model)
    // print(f"\x1b[31m{isinstance(copied_model, ScaleShiftMACE)}\x1b[39m")
    //
    // original_result = model(batch, **forward_args)
    // print(f"\x1b[32m{original_result}\x1b[39m")
    //
    // copied_result = copied_model(batch, **forward_args)
    // print(f"\x1b[33m{copied_result}\x1b[39m")
    // return original_result
    // ```
    //
    // UPDATE 2026-11-27:
    // It turns out I don't need the snippet above.
    // Instead, just edit `ScaleShiftMACE` source in mace/modules/models.py.
    // When the .model is unpickled, the edit on `ScaleShiftMACE` is catched as I wanted.

    // In the reference implementation (original PyTorch version),
    // `prepare_graph` returns tensors named the follows.
    // I guess not all of them are needed for every configuration.
    // I'll implement them when I found that they are needed.
    // - atomic_numbers
    // - batch
    // - cell
    // - charges
    // - charges_weight
    // - density_coefficients
    // - dipole
    // - dipole_weight
    // - edge_index
    // - elec_temp
    // - energy
    // - energy_weight
    // - external_field
    // - fermi_level
    // - forces
    // - forces_weight
    // - head
    // - magforces
    // - magforces_weight
    // - magmom
    // - node_attrs
    // - pbc
    // - polarizability
    // - polarizability_weight
    // - positions
    // - ptr
    // - rcell
    // - shifts
    // - stress
    // - stress_weight
    // - total_charge
    // - total_spin
    // - unit_shifts
    // - virials
    // - virials_weight
    // - volume
    // - weight

    let mut engine = CpuEngine::serial();

    // I'll port `node_e0`.
    // Needed tensors: `data["node_attrs"]`, `ctx.num_atoms_arange`, and `ctx.node_heads`.

    let num_config_atoms = molecule.atoms.len();

    let config_atomic_numbers = {
        // TODO: Froze the map.
        // TODO: Expand the table.
        let element_to_atomic_number = HashMap::<String, i64>::from([
            (String::from("H"), 1),
            (String::from("C"), 6),
            (String::from("N"), 7),
            (String::from("O"), 8),
        ]);

        let mut colmaj = Vec::new();
        for atom in &molecule.atoms {
            let atomic_number = element_to_atomic_number[&atom.element];
            colmaj.push(atomic_number);
        }

        Tensor::from_vec_col_major(vec![num_config_atoms], colmaj)?
    }; // [num_config_atoms]
    println!("config_atomic_numbers");
    config_atomic_numbers.print()?;

    // The atomic numbers the model supports.
    // If it only supports H, C, N, and O, then it'd be: [1, 6, 7, 8].
    let atomic_numbers = &model["atomic_numbers"]; // ~ z_table // [num_model_atoms]

    let num_model_atoms = atomic_numbers.shape()[0];

    let node_attrs = {
        // TODO: Consider using tenferro `scatter`.

        let mut colmaj = Vec::new();
        for config_atomic_number in config_atomic_numbers.as_slice::<i64>()? {
            for atomic_number in atomic_numbers.as_slice::<i64>()? {
                let onehot_value = if config_atomic_number == atomic_number {
                    1.0
                } else {
                    0.0
                };
                colmaj.push(onehot_value);
            }
        }

        Tensor::from_vec_col_major(vec![num_model_atoms, num_config_atoms], colmaj)?
    }; // [num_model_atoms, num_config_atoms]
    println!("node_attrs");
    node_attrs.print()?;

    // ==== 2026-11-27 ====

    let num_atoms_arange = Tensor::from_vec_col_major(
        vec![num_config_atoms],
        (0..num_config_atoms).map(|a| a as i64).collect(),
    )?;
    println!("num_atoms_arange");
    num_atoms_arange.print()?;

    // ---- Port `node_e0` ----

    // `ScaleShiftMACE` is decended from `MACE`.
    // `self.atomic_energies_fn` is assigned a value `AtomicEnergiesBlock(atomic_energies)` in `MACE.__init__`.
    // `atomic_energies` is inside the .model. It's named `atomic_energies_fn.atomic_energies`.
    // `AtomicEnergiesBlock` is defined in `mace/modules/blocks.py`.
    // The configuration I'm testing now (CH3OCOOCH3) gives a zero-vector with shape [num_config_atoms] for `node_heads`,
    // thus the subscripting with `[num_atoms_arange, node_heads]` has no real effect
    // (actually a colvec becomes a rowvec in PyTorch).

    // model["atomic_energies_fn.atomic_energies"] [num_model_atoms]
    let node_e0 = [&model["atomic_energies_fn.atomic_energies"], &node_attrs]
        .einsum("m,mc->c", &mut engine)?; // [num_config_atoms]
    println!("node_e0");
    node_e0.print()?;

    // TODO: Consider using tenferro's `scatter` etc.
    // instead of constructing `node_attrs` first then matmul it with `atomic_energies`.

    // ---- Port `e0` ----

    // `scatter_sum` is defined in `mace/tools/scatter`.

    let e0 = [&node_e0].einsum("c->", &mut engine)?;
    println!("e0");
    e0.print()?;

    // TODO: At least for the config I'm testing (CH3OCOOCH3), e0 is just a sum of
    // node_e0. I'm not sure at this point it holds for any cases.

    let mut e0_accumulated = e0.duplicate();

    // ---- Port `node_feats = self.node_embeddig(data["node_attrs"])` ----

    // `self.node_embedding` is assigned `LinearNodeEmbeddingBlock` in `MACE.__init__`.
    // `LinearNodeEmbeddingBlock` is defined in `mace/modules/blocks.py`.
    // `LinearNodeEmbeddingBlock` has an attribute `self.linear`, which is assigned `mace.modules.wrapper_ops.Linear`.
    // `mace.modules.wrapper_ops.Linear` has a branch whether cuET (maybe Cuda optimized for O(3)) is available or not. I'll go NOT.
    // Then there is `o3.Linear` inside `mace.modules.wrappper_ops.Linear`.
    // `o3.Linear` is defined in the Python package `e3nn`.
    // `cd ~/Desktop; git clone https://github.com/e3nn/e3nn`
    // `o3.Linear` is defined in `e3nn/e3nn/o3/_linear.py`.
    // `o3.Linear.forward` has `self._compiled_main`.
    // There is `self._codegen_register({"_compiled_main": graphmod})` inside `o3.Linear.__init__`.
    // TODO...

    // mace-mp-0a-small.model has the following tensors i found related to `node_embedding`.
    // - node_embedding.linear.output_mask
    // - node_embedding.linear.bias
    // - node_embedding.linear.weight

    model["node_embedding.linear.output_mask"].print()?; // F64 [128] with all values being 1.0
    println!(
        "{:?}",
        model["node_embedding.linear.output_mask"].as_slice::<f64>()
    );

    model["node_embedding.linear.bias"].print()?; // F64 [0]
    model["node_embedding.linear.weight"].print()?; // F64 [11392] // Note, 11392 = 128 * 89 = 128 * num_model_atoms

    Ok(())
}
