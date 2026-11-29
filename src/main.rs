mod xyz;

use std::collections::HashMap;
use std::io::Write;

use antiferro_pretty::Pretty;
use std::error::Error;
use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_runtime::{CoreOps, Tensor};

use crate::xyz::{Atom, read_xyz_file};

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

    print!("\x1b[91m");
    for (name, tensor) in &model {
        println!("{name}");
        tensor.print()?;
    }
    print!("\x1b[39m");
    std::io::stdout().flush()?;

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
    // `graphmod` is the first item of the result tuple of _codegen_linear.
    // `_codegen_linear` is defined in e3nn/e3nn/o3/_linear.py.

    // Then I have to learn from the e3nn source code.
    // I want to put breakpoints and prints in e3nn source code.
    // However, e3nn is outside the mace project.
    // So follow this:
    //
    // 1. Download a copy of e3nn version 0.4.4. Goto the e3nn repo, select v0.4.4 tag, download, and extract (unzip) it.
    // 2. Change a line in mace's setup.cfg: `e3nn==0.4.4` to `e3nn @ file:://path/to/e3nn-0.4.4`.
    // 3. Inside mace's root dir, run `uv pip install -e ".[dev]" (see https://github.com/ACEsuit/mace#development)
    // 4. Change something on my local copy of e3nn-0.4.4.
    //    then run `uv pip install --force-reinstall "e3nn @ file://path/to/e3nn-0.4.4 && uv run mace_eval_configs ...`.
    //    What I changed in the local copy applies!
    // 5. Repeat until I understand and port into my rust code what e3nn does.

    // The tensor calculation of `Linear` seems to be "compiled" (graphed) by _codegen_linear.
    // Which makes my print-breakpoints method ineffective...

    // mace-mp-0a-small.model has the following tensors i found related to `node_embedding`.
    // - node_embedding.linear.output_mask
    // - node_embedding.linear.bias
    // - node_embedding.linear.weight

    /*
    model["node_embedding.linear.output_mask"].print()?; // F64 [128] with all values being 1.0
    println!(
        "{:?}",
        model["node_embedding.linear.output_mask"].as_slice::<f64>()
    );

    model["node_embedding.linear.bias"].print()?; // F64 [0]
    model["node_embedding.linear.weight"].print()?; // F64 [11392] // Note, 11392 = 128 * 89 = 128 * num_model_atoms
    */

    // ==== 2026-11-28 ====

    // `e3nn.o3.Linear` has ten constructor arguments.
    //
    // - irreps_in:          `e3.Irreps([(num_elements, (0, 1)])                         (in mace/modules/models.py)
    // - irreps_out:         `e3.Irreps([(hidden_irreps.count(o3.Irrep(0, 1)), (0, 1))]) (in mace/modules/models.py)
    // - f_in:               Not set. Fall back to default `None`.
    // - f_out:              Not set. Fall back to default `None`.
    // - internal_weights:   True                                                        (in mace/modules/wrapper_ops.py)
    // - shared_weights:     True                                                        (in mace/modules/wrapper_ops.py)
    // - instructions:       Not set. Fall back to default `None`.
    // - biases:             Not set. Fall back to default `False`. (That may explain why bias is blank)
    // - path_normalization: Not set. Fall back to default `"element"`.
    // - _optimize_einsums:  Not set. Fall back to default `None`.

    // My current understanding is (perhaps wrong) that e3nn.o3.Linear is
    // an E(3) equivalent version of the linear block (x -> Wx+b etc.).

    // [I'm writing about e3nn/e3nn/o3/_linear.py...]
    // graph_mod (= self._compiled_main) is named graphmod_out inside _codegen_linear and is instance of `torch.fx.GraphModule`.
    // According to the result of `dir(self._compiled_main)`, `GraphModule` have `code`
    // and according to Pytorch Doc (https://docs.pytorch.org/docs/main/fx.html#torch.fx.GraphModule.code) it's
    // a Python script in str form!
    // `print(self._compiled_main.code)` and I now see a python script!
    //
    // Then I copy the printed python script into the code before `self._compiled_main(features, weight, bias)`.
    //
    // Problems...
    // - `print(self._compiled_main.code)` gives `_0 = __torch__.torch.functional.___torch_mangle_0.tensordot`. What is this?
    // - It gives `torch.size` but I don't find `torch.size` in the official pytorch doc (v2.15.0)... What is this??? THere is `torch.Size` though.
    // - It gives `torch.slice` so I searched the official PyTorch doc (v2.15) then there is no `torch.slice`
    //   but `torch.slice_{copy,inverse,scatter}` are there; I clicked on `torch.slice_copy` and it says "Performs the same operation as torch.slice() [...]".
    //   Isn't there `torch.slice`!?
    // - It gives `torch.add` with the second arguments of it being a Python `list`. And Python complains it for `TypeError`.
    // Is self._compiled_main.code really a valid Python code?? Perhaps it's just a pseudocode? Perhaps it generates code for an older version of PyTorch?
    //
    // https://docs.pytorch.org/docs/2.15/fx.html#debugging-the-generated-code
    //
    // Succeded to get the same tensor as `_compiled_main` with the generated code (`_compiled_main.code`)!
    // Replace as follows...
    // - `__torch__.torch.functional.___torch_mangle_0.tensordot` -> `torch.tensordot`
    // - `torch.size(x)` -> `x.size()`
    // - `torch.slice(getattr_1, 0, -1)`, for example -> `getattr_1[0]`
    // - `torch.add(getitem, [128])`, for example -> `[getitem, 128]` (Use Python's list! Calling it `add` confused me VERY much! It was no tensor addition at all; It's more like tensor cat!)
    //
    // Now I know how to calculate it but I still don't understand why these operations
    // are for E(3) equivalent version of x -> Wx+b.
    // I need to study the theory ...
    //
    // It takes time to reach here but it's really rewarding to do these all by hand. I love coding.

    // ==== 2026-11-29 ====

    let node_feats = {
        let weight = &model["node_embedding.linear.weight"]; // [num_nodes*num_model_atoms]
        let num_nodes = weight.shape()[0] / num_model_atoms;
        let weight = weight.reshape(&[num_nodes, num_model_atoms], &mut engine)?; // [num_nodes, num_model_atoms]

        // This magic number, 0.105999788000636, is obtained by putting `self._compiled_main.code` in e3nn's source code
        // with mace-mp-0a-small.model as the model.
        // I couldn't find a scalar Tensor with this value inside .safetensors.
        // I'm not sure what it is... TODO
        let a = node_attrs.scale_real(0.105999788000636, &mut engine)?; // [num_model_atoms, num_config_atoms]

        let a = [&a, &weight].einsum("mc,nm->nc", &mut engine)?; // [num_nodes, num_config_atoms]

        // The calculation was simple than I expected
        a
    };
    println!("node_feats");
    node_feats.print()?;

    // ---- Port edge_attrs ----

    let cutoff = *model["r_max"].get(&[])?;

    // In the reference implementation (PyTorch Mace)
    // the first item of the edge index is sorted
    // but the second isn't.
    // Read mace/data/neighborhood.py.
    // MACE uses matscipy.neighbours.neighbour_list (UK spelling) to
    // obtain the neighbouring atoms within the cutoff (r_max).
    // According to the matscipy doc (http://libatoms.github.io/matscipy/generated/matscipy.neighbours.html#matscipy.neighbours.neighbour_list):
    // > Indices in i are returned in ascending order 0..len(a), but the order of (i,j) pairs is not guaranteed.
    // Which is fine since the atom potential is not dependent to the order
    // how we sort the atoms.
    // But it's not fine because I'm writing my mace inference engine
    // in Rust by comparing the intermediate tensors with the
    // official implementation...
    // Hopefully the order of j is stable across runs and also stable across each i.
    //
    // Solution... Manually sort the atoms in the .xyz file I'm testing (ch3ocooch3)
    // so that the order of j is ascending.
    // The result forces and energy should not change.

    // TODO: some xyz files have pbc (periodic boundary condition)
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

    let unit_vectors = vectors.div(&lengths, &mut engine)?; // [3, num_edges]
    println!("unit_vectors");
    unit_vectors.print()?;

    // The reference implemantation (pytorch mace) with mace-mp-0a-small.model
    // returns edge_attrs (Ylm) up to Y3m (16 values; num_y := 16)
    // however I don't know where the "3" is specified
    // and I couldn't find any scalar tensor with value "3"
    // inside the converted .safetensors file. TODO
    let num_y = 16;

    let edge_attrs = {
        let mut colmaj = Vec::new();
        for node_index in 0..num_edges {
            let ex = unit_vectors.get::<f64>(&[0, node_index])?;
            let ey = unit_vectors.get::<f64>(&[1, node_index])?;
            let ez = unit_vectors.get::<f64>(&[2, node_index])?;

            // I referred to e3nn/o3/_spherical_harmonics.py (e3nn v0.6).
            // for the formulae of Ylm.

            let y00 = 1.0f64;

            let y10 = (3.0f64).sqrt() * ex;
            let y11 = (3.0f64).sqrt() * ey;
            let y12 = (3.0f64).sqrt() * ez;

            let y20 = (15.0f64).sqrt() * ez * ex;
            let y21 = (15.0f64).sqrt() * ex * ey;
            let y22 = (5.0f64).sqrt() * (ey * ey - ez * ez / 2.0 - ex * ex / 2.0);
            let y23 = (15.0f64).sqrt() * ey * ez;
            let y24 = (15.0f64).sqrt() * (ez * ez / 2.0 - ex * ex / 2.0);

            let y30 = (42.0f64).sqrt() / 6.0 * (y20 * ez + y24 * ex);
            let y31 = (7.0f64).sqrt() * y20 * ey;
            let y32 = (168.0f64).sqrt() / 8.0 * (4.0 * ey * ey - ex * ex - ez * ez) * ex;
            let y33 = (7.0f64).sqrt() / 2.0 * ey * (2.0 * ey * ey - 3.0 * ex * ex - 3.0 * ez * ez);
            let y34 = (168.0f64).sqrt() / 8.0 * ez * (4.0 * ey * ey - ex * ex - ez * ez);
            let y35 = (7.0f64).sqrt() * y24 * ey;
            let y36 = (42.0f64).sqrt() / 6.0 * (y24 * ez - y20 * ex);

            colmaj.push(y00);
            colmaj.push(y10);
            colmaj.push(y11);
            colmaj.push(y12);
            colmaj.push(y20);
            colmaj.push(y21);
            colmaj.push(y22);
            colmaj.push(y23);
            colmaj.push(y24);
            colmaj.push(y30);
            colmaj.push(y31);
            colmaj.push(y32);
            colmaj.push(y33);
            colmaj.push(y34);
            colmaj.push(y35);
            colmaj.push(y36);
        }
        Tensor::from_vec_col_major(vec![num_y, num_edges], colmaj)?
    }; // [num_y, num_edges]
    println!("edge_attrs");
    edge_attrs.print()?;

    Ok(())
}

// Currently I'm studying by reading these source files from PyTorch MACE and e3nn (v0.4.4).
// Thank you to the authors of those files for creating them and publishing them as open source.
// - mace/cli/eval_configs.py (entrypoint)
// - mace/models/models.py (ScaleShiftMACE)
// - mace/data/atomic_data (data & AtomicData)
// - mace/models/utils.py (ctx & prepare_graph)
// - e3nn/e3nn/o3/_linear.py (o3.Linear)
