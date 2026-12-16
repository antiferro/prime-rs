mod real_spherical_harmonics;
mod xyz;

use std::collections::HashMap;
use std::io::Write;
use std::iter::zip;

use antiferro_pretty::Pretty;
use std::error::Error;
use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_runtime::{CoreOps, SliceConfig, Tensor};
use tenferro_tensor::DType;

use crate::real_spherical_harmonics::real_spherical_harmonics;
use crate::xyz::read_xyz_file;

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

    let positions = {
        let mut colmaj = Vec::new();
        for atom in &molecule.atoms {
            colmaj.push(atom.x);
            colmaj.push(atom.y);
            colmaj.push(atom.z);
        }
        Tensor::from_vec_col_major(vec![3, num_config_atoms], colmaj)?
    };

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

    let mut e0_accumulated = e0.duplicate()?;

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
    // - `_1 = torch_slice(reshape_2, 0, 0, <whatever?>)` -> just `_1 = reshape_2`
    //   922...807 = 1 << 63)
    // - `torch.add(getitem, [128])`, for example -> `[getitem, 128]` (Use Python's list! Calling it `add` confused me VERY much! It was no tensor addition at all; It's more like tensor cat!)
    //   Or torch.add(getattr_4, [-1]) -> `[*getitem, -1]` (2026-12-09)
    // - `annotate(List[int], [])` -> `[]` (2026-12-06)
    // - !!!!! `torch.expand(empty, getitem2)` -> `empty.expand(1, 1, getitem2)` add 1's accodingly! (in this case getitem2 is the size of 3rd dimension) (2026-12-06)
    //   => I was wrong. `torch.expand(empty, getitem2)` -> `empty.expand(getitem2)`; Do not add 1's! (2026-12-10)
    // - `torch.broadcast_tensors([expand, expand_1])` -> remove `[` and `]`. (2026-12-06)
    // - `torch.broatcast_to(x1, add)` -> change `add` to `tuple(add)`. (2026-12-06)
    // - ```
    //   _2 = torch.slice(reshape_1, 0, 0, 922...807)
    //   getitem_7 = torch.slice(_3, 1, 4, 9)
    //   ```
    //    |
    //    V
    //   ```
    //   getitem_7 = reshape_1[:, 4:9]
    //   ```
    //   (2026-12-09)
    //
    // Now I know how to calculate it but I still don't understand why these operations
    // are for E(3) equivalent version of x -> Wx+b.
    // I need to study the theory ...
    //
    // It takes time to reach here but it's really rewarding to do these all by hand. I love coding.

    // ==== 2026-11-29 ====

    let (node_feats, num_nodes) = {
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
        (a, num_nodes)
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

    // The reference implemantation (pytorch mace) with mace-mp-0a-small.model
    // returns edge_attrs (Ylm) up to Y3m (16 values; num_y := 16)
    // however I don't know where the "3" is specified
    // and I couldn't find any scalar tensor with value "3"
    // inside the converted .safetensors file. TODO
    let num_y = 16;

    let edge_attrs = {
        let mut colmaj_sci = Vec::new();
        for node_index in 0..num_edges {
            let x = *vectors.get::<f64>(&[0, node_index])?;
            let y = *vectors.get::<f64>(&[1, node_index])?;
            let z = *vectors.get::<f64>(&[2, node_index])?;

            let theta = z.hypot(x).atan2(y);
            let phi = x.atan2(z);

            colmaj_sci.push(real_spherical_harmonics(0, 0, theta, phi));
            colmaj_sci.push(real_spherical_harmonics(1, -1, theta, phi));
            colmaj_sci.push(real_spherical_harmonics(1, 0, theta, phi));
            colmaj_sci.push(real_spherical_harmonics(1, 1, theta, phi));
            colmaj_sci.push(real_spherical_harmonics(2, -2, theta, phi));
            colmaj_sci.push(real_spherical_harmonics(2, -1, theta, phi));
            colmaj_sci.push(real_spherical_harmonics(2, 0, theta, phi));
            colmaj_sci.push(real_spherical_harmonics(2, 1, theta, phi));
            colmaj_sci.push(real_spherical_harmonics(2, 2, theta, phi));
            colmaj_sci.push(real_spherical_harmonics(3, -3, theta, phi));
            colmaj_sci.push(real_spherical_harmonics(3, -2, theta, phi));
            colmaj_sci.push(real_spherical_harmonics(3, -1, theta, phi));
            colmaj_sci.push(real_spherical_harmonics(3, 0, theta, phi));
            colmaj_sci.push(real_spherical_harmonics(3, 1, theta, phi));
            colmaj_sci.push(real_spherical_harmonics(3, 2, theta, phi));
            colmaj_sci.push(real_spherical_harmonics(3, 3, theta, phi));
        }
        Tensor::from_vec_col_major(vec![num_y, num_edges], colmaj_sci)?
    }; // [num_y, num_edges]
    println!("edge_attrs");
    edge_attrs.print()?;

    // ---- port edge_feats ----

    let edge_feats = {
        let radial = {
            let num_basis = 10;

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

        let fcut = {
            // TODO: In mace-torch, there is `x < r_max`.

            let p = *model["radial_embedding.cutoff_fn.p"].get::<f64>(&[])?;
            let a = lengths.scale_real(1.0 / cutoff, &mut engine)?; // r / r_max

            Tensor::from_vec_col_major(vec![], vec![1.0])?
                .sub(
                    &a.pow(&Tensor::from_vec_col_major(vec![], vec![p])?, &mut engine)?
                        .scale_real((p + 1.0) * (p + 2.0) / 2.0, &mut engine)?,
                    &mut engine,
                )?
                .add(
                    &a.pow(
                        &Tensor::from_vec_col_major(vec![], vec![p + 1.0])?,
                        &mut engine,
                    )?
                    .scale_real(p * (p + 2.0), &mut engine)?,
                    &mut engine,
                )?
                .sub(
                    &a.pow(
                        &Tensor::from_vec_col_major(vec![], vec![p + 2.0])?,
                        &mut engine,
                    )?
                    .scale_real(p * (p + 1.0) / 2.0, &mut engine)?,
                    &mut engine,
                )?
        }; // [1, num_edges]

        radial.mul(&fcut, &mut engine)?
    }; // [num_basis, num_edges]
    println!("edge_features");
    edge_feats.print()?;

    // ---- Port 'Interaction' and 'Product' ----

    let num_interactions = *model["num_interactions"].get::<i64>(&[])? as usize;
    let mut node_feats_list = Vec::new();

    let mut node_feats_ = node_feats;

    for i in 0..num_interactions {
        println!("\x1b[92minteraction {i}\x1b[39m");
        let (node_feats, sc) = calculate_interaction(
            i,
            &model,
            &node_feats_,
            &mut engine,
            num_nodes,
            &edge_feats,
            &edge_index,
            num_edges,
            &edge_attrs,
            num_config_atoms,
            &node_attrs,
            num_model_atoms,
        )?;

        println!("i={i} node_feats #1");
        node_feats.print()?;
        println!("i={i} sc");
        sc.print()?;

        let node_feats = calculate_product(
            &node_feats,
            &node_attrs,
            &model,
            &mut engine,
            num_nodes,
            i,
            &sc,
        )?;

        println!("i={i} node_feats #2");
        node_feats.print()?;

        node_feats_ = node_feats.duplicate()?; // TODO it's just a workaround

        node_feats_list.push(node_feats);
    }

    // ==== 2026-12-16 ====

    // ---- The readout layer ----

    let node_es_list = {
        let mut node_es_list = {
            let mut node_es_list = Vec::new();
            let x = Tensor::zeros(DType::F64, vec![num_config_atoms])?;
            node_es_list.push(x);
            node_es_list
        };

        let i = 0usize; // ~feat_idx

        let c = &node_feats_list[i];
        println!("c");
        c.print()?;

        // let node_heads = Tensor::zeros(DType::F64, vec![num_config_atoms])?;
        // It turns out `node_heads` is unused in the reference implementation.
        // Perhaps it's required for the argument of `forward` because of
        // class inheritance or something.

        // `self.readouts` is an instance of `torch.nn.ModuleList`.
        // It contains instances of `mace.modules.blocks.LinearReadoutBlock` for i=0
        // and `[...].NonLinearReadoutBlock` for i=1`.
        // Their `forward` method have `mace.modules.wrapper_ops.Linear` modules (again).
        // It's a wrapper for `o3.linear`.
        // print(self._compiled_main.code)

        {
            let x = &c; // [128, num_config_atoms] ~features
            let w = &model[&format!("readouts.0.linear.weight")]; // [128]

            // .code returns tensors with shape-1 dimensions.
            // I don't implement it here because it doesn't change the computation
            // Read [*] below
            let tensordot = [&x, &w].einsum("βα,β->α", &mut engine)?; // [num_config_atoms]

            let magic_number = 0.088388347648318447;
            let b = tensordot.scale_real(magic_number, &mut engine)?; // [num_config_atoms]

            /*
            // [*] Instead, I'll reshape the tensor to be a row vector (in pytorch, col vector) here.
            let result = mul.reshape(&[1, num_config_atoms], &mut engine)?;
            */
            // The reference implementation has `[num_atoms_arange, node_heads]` in mace.modules.models.
            // That means, the tensor is reshaped back to a column vector
            // (in mace-torch, it's actually row vector because pytorch is rowmaj).
            // So I don't have to reshape to column vector here actually.

            node_es_list.push(b);
        }

        let i = 1usize; // ~feat_idx

        let c = &node_feats_list[i];
        println!("i=1 c");
        c.print()?;

        // NonLinearReadoutBlock
        // linear_1 -> non_linearity -> linear_2
        // linear_1 and linear_2 are (again) o3.Linear => print(self._compiled_main.code)

        let a = {
            let x = &c; // [128, num_config_atoms] ~features
            let w = &model[&format!("readouts.1.linear_1.weight")]; // [2048]
            let w = w.reshape(&[16, 128], &mut engine)?; // ~reshape_3

            let tensordot = [&x, &w].einsum("βα,γβ->γα", &mut engine)?; // [16, num_config_atoms]

            let magic_number = 0.088388347648318447;
            let result = tensordot.scale_real(magic_number, &mut engine)?; // [16, num_config_atoms]

            result.print()?;
            // ok

            result
        };

        // `self.non_linearity` is a result of `mace.tools.compile.simplify_if_compile` function.
        // `mace.tools.compile.simplify_if_compile` was just a decorator.
        // It decorates `e3nn.nn.Activation`, which is defined in e3nn/nn/_activation.
        let x = {
            let features = &a;

            // `features.narrow(dim, index, mul)` does nothing, at least
            // for the setup I'm testing (CH3OCOOCH3 & mace-mp-0a-small)

            // `act` is `normalize2mom` at least for the setup I'm testing
            // read comment after "==== 2026-12-04 ===="
            let cst = 1.6791767923989418f64;

            let x = a.silu(&mut engine)?.scale_real(cst, &mut engine)?;
            x.print()?;
            // ok

            x
        };

        // I don't implement the `hasattr(self, "num_heads")` condition at this point
        // print(self._compiled_main.code) again
        let b = {
            let x = &x;
            let w = &model[&format!("readouts.1.linear_2.weight")]; // [16]

            let tensordot = [&x, &w].einsum("βα,β->α", &mut engine)?;

            let magic_number = 0.25; // looks less complex magick number TODO
            let mul = tensordot.scale_real(magic_number, &mut engine)?;

            mul.print()?;
            // ok

            mul
        };

        node_es_list.push(b);

        node_es_list
    };

    let node_feats_list = {
        let mut vec = Vec::new();
        for node_feats in &node_feats_list {
            vec.push(node_feats);
        }
        vec
    }; // TODO my code is not good. there should be a better way. I should learn Rust more

    let node_feats_out = Tensor::concatenate(&node_feats_list, 0, &mut engine)?;
    println!("node_feats_out");
    node_feats_out.print()?;
    // ok

    let node_es_list = {
        let mut vec = Vec::new();
        for node_es in &node_es_list {
            // node_es // [num_config_atoms]
            let node_es = node_es.reshape(&[num_config_atoms, 1], &mut engine)?;
            vec.push(node_es);
        }
        vec
    }; // TODO
    let node_es_list = {
        let mut vec = Vec::new();
        for node_es in &node_es_list {
            vec.push(node_es);
        }
        vec
    }; // TODO

    let node_inter_es = {
        let x = Tensor::concatenate(&node_es_list, 1, &mut engine)?; // stack

        let x = x.reduce_sum(Some(&[1isize]), &mut engine)?;
        x.print()?;
        // ok
        //
        x
    };

    // ---- port node_inter_es ----

    // node_inter_es is a result of `self.scale_shift`.
    // `self.scale_shift` is an instance of `mace.modules.blocks.ScaleShiftBlock`.

    // `self.scale` and `self.shift` are just 0D tensors (scalars).
    // at least for the setup I'm testing,
    // `node_heads` (`head` as the arguments of `ScaleShiftBlock.forward`)
    // is just a zero-vector with shape [num_config_atoms].
    // so `self.scale[head]` is effectively just broadcasting the
    // values of `scale` and `shift` to the shape [num_config_atoms]
    // Other models have different situation. I havent tested other models than mace-mp-0a-small at this point

    // effectively it's linear transformation
    let node_inter_es = model["scale_shift.scale"]
        .mul(&node_inter_es, &mut engine)?
        .add(&model["scale_shift.shift"], &mut engine)?;
    node_inter_es.print()?;
    // ok

    // ----

    let inter_e = node_inter_es.reduce_sum(None, &mut engine)?;
    inter_e.print()?;
    // ok

    let total_energy = e0_accumulated.add(&inter_e, &mut engine)?;
    total_energy.print()?;
    // ok

    let node_energy = node_e0.add(&node_inter_es, &mut engine)?;
    node_energy.print()?;
    // ok

    // Energy is calculated.

    // ---- port get_outputs ----

    // calculate forces for each atoms then
    // probably I have to use differentiation
    // It's defined on < mace.modules.utils >

    // mace-torch is, in default, at least for the configuration I'm testing,
    // only compute_force is True and other compute_* are False

    // the function `compute_force` (don't confuse with `compute_force`, which is bool)
    // uses torch.autograd.grad.
    // perhaps I can use tenferro ad?

    {
        let energy = &inter_e;
        let positions = &positions;

        // This is the first time I use tenferro AD.
        //
        // https://docs.pytorch.org/docs/main/generated/torch.autograd.grad.html
        // https://tensor4all.org/tenferro-rs/tutorials/eager-autodiff-pytorch-style.html

        // ???
        // Does `torch.autograd.grad` use
        // all the tensor compute graph from the start
        // of the calculation to calculate force???
    }

    Ok(())
}

fn calculate_product(
    node_feats: &Tensor,
    node_attrs: &Tensor,
    model: &HashMap<String, Tensor>,
    engine: &mut CpuEngine,
    num_nodes: usize,
    products_i: usize,
    sc: &Tensor,
) -> Result<Tensor, Box<dyn Error>> {
    // ---- port self.symmetric_contractions ----

    // - mace/modules/models.py (ScaleShiftMACE)
    // `self.symmetric_contractions` is an instance of `mace.modules.wrapper_ops.SymmetricContractionWrapper`.
    // It is a wrapper aronud `mace.modules.symmetric_contraction.SymmetricContraction`.

    // ==== 2026-12-14 ====

    // < I'm reading mace/modules/symmetric_contraction.py. >
    // `SymmetricContraction` has `self.contractions`, which is a list of the instances of `Contraction`.

    let node_feats = {
        let x = &node_feats; // [16, 128, num_config_atoms]
        let y = &node_attrs; // [num_model_atoms, num_config_atoms]

        /*
        println!("x");
        x.print()?;

        println!("y");
        y.print()?;
        */

        // < I'm reading mace/modules/symmetric_contraction.py, class definition of `Contraction` >
        // `self.graph_opt_main`: I can obtain the graph network pseudo code by `print(self.graph_opt_main.code)`, as usual.
        // `self.U_tensors(nu)` (in mace-torch) is equivalent to `&model[format!("products.{products_i}.symmetric_contractions.contractions.0.U_matrix_{nu}")]`.
        // The "pseudocode" actually works as a valid python somehow.

        let correlation = 3; // ~ self.correlation; TODO: I have no idea why it's three at now.

        let mut out = {
            let (x__, y__, w__, z__) = (
                &model[&format!(
                    "products.{products_i}.symmetric_contractions.contractions.0.U_matrix_{correlation}"
                )],
                &model[&format!(
                    "products.{products_i}.symmetric_contractions.contractions.0.weights_max"
                )],
                x,
                y,
            ); // confusing!

            // pseudo (colmaj)
            // tensordot = [z, y].einsum("mc,αβm->αβc") [128, 23, num_config_atoms]
            // einsum = [tensordot, w].einsum("bda,cba->cbda")
            // tensordot_1 = [einsum, x].einsum("adbc,baζη->ζηdc")

            // ~`z` is at least 2D
            // ~`y` is at least 1D
            //
            // ~`tensordot` is 4D
            // ~`w` is 3D "abc"
            //
            // ~`einsum` is 4D
            // ~`x` is at least 4D
            //
            // therefore...
            // ~x = x__
            // ~w = y__ or w__
            // ~z = y__ or w__ or z__
            // ~y = y__ or w__ or z__

            let tensordot = [&z__, &y__].einsum("mc,αβm->αβc", engine)?;
            let einsum = [&tensordot, &w__].einsum("bda,cba->cbda", engine)?;
            let tensordot_1 = [&einsum, &x__].einsum("adbc,baζη->ζηdc", engine)?;
            tensordot_1
        };
        // result matches up to here

        // ==== 2026-12-15 ====

        // contract_weights; .code again

        // TODO: it's hardcoded here; 2 is at least for MACE-MP-0a-small.
        // I've not checked the other models yet and the number may or may not vary.
        let loop_times = 2;

        for i in 0..loop_times {
            let x__ = &model[&format!(
                "products.{products_i}.symmetric_contractions.contractions.0.U_matrix_{}",
                correlation - i - 1
            )]; // 3D [num_a, 16, 16] for i==0 (colmaj)
            // 2D [num_a, 16] for i==1

            let y__ = &model[&format!(
                "products.{products_i}.symmetric_contractions.contractions.0.weights.{i}"
            )]; // ~weight

            let z__ = &y; // [num_model_atoms, num_config_atoms]

            // weight.print()?; // [128, num_a, num_model_atoms] where num_a is 4 for i=0 and 1 for i=1, at least for MACE-MP-0a-small.

            let c_tensor = match i {
                0 => {
                    let tensordot = [&z__, &y__].einsum("mc,αam->αac", engine)?;
                    let tensordot_1 = [&tensordot, &x__].einsum("αac,aβγ->βγαc", engine)?;
                    tensordot_1
                }
                1 => {
                    let tensordot = [&z__, &y__].einsum("mc,αam->αac", engine)?;
                    let tensordot_1 = [&tensordot, &x__].einsum("αac,aβ->βαc", engine)?;
                    tensordot_1
                }
                _ => panic!("not expected that"),
            };

            let c_tensor = c_tensor.add(&out, engine)?;

            match i {
                0 => {
                    // print(contract_features.code)
                    // It's just an einsum
                    out = [&x, &c_tensor].einsum("cba,cdba->dba", engine)?;
                }
                1 => {
                    // print(contract_features.code)
                    // It's just an einsum again
                    out = [&x, &c_tensor].einsum("cba,cba->ba", engine)?;
                }
                _ => panic!("not expected that"),
            }
        }

        out
    };

    // ---- port self.linear ----

    // In the reference implementation (official mace-torch):
    // `product` is an item of `self.products`.
    // `self.products` is a `torch.nn.ModuleList`; containing only `prod`..code` is same
    // `prod` is an instance of `mace.modules.blocks.EquivariantProductBasisBlock`. (not Equiva<le>nt! it's equiva<ria>nt!)
    // `mace.modules.blocks.EquivariantProductBasisBlock` has
    // - `self.linear`: `mace.modules.wrapper_ops.Linear` which I've ported as `calculate_product_common`.

    // corresponds to the reference implementation's EquivariantProductBasisBlock's result.
    let (result, _) = calculate_product_common(
        &model[&format!("products.{products_i}.linear.weight")],
        num_nodes,
        engine,
        &node_feats,
    )?;
    let result = result.add(&sc, engine)?;

    Ok(result)
}

fn calculate_product_common(
    weight: &Tensor,
    num_nodes: usize,
    engine: &mut CpuEngine,
    node_feats: &Tensor,
) -> Result<(Tensor, usize), Box<dyn Error>> {
    let num_fnodes = weight.shape()[0] / num_nodes; // TODO probably num_fnodes == num_nodes
    let weight = weight.reshape(&[num_fnodes, num_nodes], engine)?; // [num_fnodes, num_nodes]

    // Another magic number
    let a = node_feats.scale_real(0.088388347648318447, engine)?; // [num_nodes, num_config_atoms]

    let a = [&a, &weight].einsum("nc,fn->fc", engine)?; // [num_fnodes, num_config_atoms]

    // The calculation was simple than I expected
    Ok((a, num_fnodes))
}

fn calculate_interaction(
    i: usize,
    model: &HashMap<String, Tensor>,
    node_feats: &Tensor,
    engine: &mut CpuEngine,
    num_nodes: usize,
    edge_feats: &Tensor,
    edge_index: &Tensor,
    num_edges: usize,
    edge_attrs: &Tensor,
    num_config_atoms: usize,
    node_attrs: &Tensor,
    num_model_atoms: usize,
) -> Result<(Tensor, Tensor), Box<dyn Error>> {
    // In the reference implementation (pytorch mace),
    // `interaction` (an item of `self.interactions`) is an instance of `RealAgnosticResidualInteractionBlock`,
    // which is defined in mace/modules/blocks.py.

    // /-/-/-/-/-/-/-/-/-/-/

    // I haven't written code for `sc`
    // 2026-12-13

    // `sc` is the result tensor of `self.skip_tp`.
    // `self.skip_tp` is an instance of `mace.modules.wrapper_ops.FullyConnectedTensorProduct`.
    // `mace.modules.wrapper_ops.FullyConnectedTensorProduct` is an wrapper around `e3nn.o3.FullyConnectedTensorProduct`
    // (e3nn/o3/_tensor_product/_sub.py).
    // `e3nn.o3.FullyConnectedTensorProduct` is a subclass of `e3nn.o3.TensorProduct`
    //
    // compiled graph again.

    let sc = {
        let x1 = node_feats; // [128, num_config_atoms]
        // ~ broadcast_to
        // ~ reshape
        // ~ reshape_6

        // let x1_ = x1.reshape(&[1, 128, num_config_atoms], engine); // useless
        // ~ reshape_3

        let x2 = node_attrs; // [num_model_atoms(89), num_config_atoms]
        // ~ broadcast_to_1
        // ~ reshape_1
        // ~ reshape_7

        // let x2_ = x2.reshape(&[1, 89, num_config_atoms], engine); // useless
        // ~ reshape_4

        let w = &model[&format!("interactions.{i}.skip_tp.weight")]; // [16384*num_model_atoms (1458176)]
        // ~ reshape_2
        // ~ getitem_4

        let w_ = w.reshape(&[128, num_model_atoms, 128], engine)?;
        // ~ reshape_5

        /*
        x1.print()?;
        x2.print()?;
        w.print()?;
        */

        let some_magic_number_from_reference_implementation = 0.0093691461124482678; // TODO
        let mul = x2.scale_real(some_magic_number_from_reference_implementation, engine)?;

        let z = [&mul, &x1].einsum("bc,ac->abc", engine)?; // ~einsum_1
        let z = [&z, &w_].einsum("ψφα,βφψ->βα", engine)?; // [128, num_config_atoms] ~ tensordot
        z
    };

    // /-/-/-/-/-/-/-/-/-/-/

    // o3.Linear again
    // update node_feats
    let (node_feats, num_fnodes) = calculate_product_common(
        &model[&format!("interactions.{i}.linear_up.weight")],
        num_nodes,
        engine,
        &node_feats,
    )?;

    // ==== 2026-12-03 ====

    // ---- Port `tp_weights` ----

    // tp_weights is the result of forwarding `self.conv_tp_weights`, which is an instance of
    // `e3nn.nn.FullyConnectedNet`.
    // FullyConnectedNet has four `_Layer`s. The activation function (`act`) is `silu`.
    // `h2` (`h_out`) is inside the `__init__` call of `_Layer` but it's not used in `forward`
    // so I don't care it.
    // `var_in` is always 1, `var_out` is also always 1.
    // `hs` is probably just numbers, tensor shapes.
    //
    // So, unwrapped, FUllyConnectedNet is actually doing:
    // 1. x = x @ w0
    // 2. x = silu(x)       (self.act(x))
    // 3. x = x @ w1
    // 4. x = silu(x)
    // 5. x = x @ w2
    // 6. x = silu(x)
    // 7. x = x @ w3
    // (no last activation because of the if conditions)

    let w0 = &model[&format!("interactions.{i}.conv_tp_weights.layer0.weight")];
    let w1 = &model[&format!("interactions.{i}.conv_tp_weights.layer1.weight")];
    let w2 = &model[&format!("interactions.{i}.conv_tp_weights.layer2.weight")];
    let w3 = &model[&format!("interactions.{i}.conv_tp_weights.layer3.weight")];

    let num_0 = w0.shape()[1];
    let num_1 = w1.shape()[1];
    let num_2 = w2.shape()[1];
    let num_3 = w3.shape()[1];

    // Corresponds to the reference implementation's (Python e3nn's)
    // `/ (self.h_in * self.var_in)**0.5`
    let w0 = w0.scale_real(1.0f64 / (num_0 as f64).sqrt(), engine)?;
    let w1 = w1.scale_real(1.0f64 / (num_1 as f64).sqrt(), engine)?;
    let w2 = w2.scale_real(1.0f64 / (num_2 as f64).sqrt(), engine)?;
    let w3 = w3.scale_real(1.0f64 / (num_3 as f64).sqrt(), engine)?;

    // ==== 2026-12-04 ====

    // Yet another magic number...
    // I obtained it by modifying the Python o3nn code
    // 1. Go to e3nn/e3nn/math/_normalize_activation.py
    // 2. Add this line in `normalize2mom.forward`:
    //        print(f"\x1b[92m{self.cst=}\x1b[39m")
    // 3. Then go to the mace-torch repo (local copy), run `pip install --force-reinstall "e3nn @ path/to/e3nn-0.4.4"`
    // 4. run mace_eval_configs
    // 5. Now I obtain the number.
    // Again I couldn't find the number in the converted .model file (.safetensors file)
    // and I'm not sure what's perticularly special with this number... [TODO]
    let cst = 1.6791767923989418f64;

    // edge_feats [num_basis, num_edges]
    let x = [&edge_feats, &w0].einsum("be,αb->αe", engine)?;
    let x = x.silu(engine)?.scale_real(cst, engine)?;
    let x = [&x, &w1].einsum("αe,βα->βe", engine)?;
    let x = x.silu(engine)?.scale_real(cst, engine)?;
    let x = [&x, &w2].einsum("βe,γβ->γe", engine)?;
    let x = x.silu(engine)?.scale_real(cst, engine)?;
    let tp_weights = [&x, &w3].einsum("γe,δγ->δe", engine)?; // [num_δ, num_e]
    // correct up to here now.

    // ---- Port `mji` ----

    // In the official implementation (mace-torch):
    // `mji` is the output tensor of `self.conv_tp`.
    // `self.conv_tp` is an instance of `mace.modules.wrapper_ops.TensorProduct`.
    // If I don't use cuda cuEQ or OEQ, `mace.modules.wrapper_ops.TensorProduct` is `e3nn.o3.TensorProduct`.
    // `e3nn.o3.TensorProduct` is defined in `e3nn/o3/_tensor_product/_tensor_product.py`.

    /*
    print!("\x1b[94m");
    model["interactions.0.conv_tp.weight"].print()?; // a blank tensor
    print!("\x1b[39m");
    std::io::stdout().flush()?;
    */

    // ==== 2026-12-06 ====

    // `node_feats[edge_index[0]]`
    let x = {
        // TODO: This is not elegant; Can I use tenferro slice and gather instead?
        let mut colmaj = Vec::new();

        // Get the edge "sender" atom indices.
        let edge_index_0 = edge_index.slice(
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![num_edges, 1],
                strides: vec![1, 1],
            },
            engine,
        )?; // [num_edges(130), 1]
        // It should have been num_edges, not num_nodes!

        for i in edge_index_0.as_slice::<i32>()? {
            // The "slice" in the above line (Rust slice) and
            // the "slice" in the below line (tenferro slice operation) are different concepts.
            let b = node_feats.slice(
                SliceConfig {
                    starts: vec![0, *i as usize],
                    limits: vec![num_fnodes, (*i as usize) + 1],
                    strides: vec![1, 1],
                },
                engine,
            )?; // [num_fnodes, 1]

            colmaj.extend_from_slice(&b.as_slice::<f64>()?);
        }

        Tensor::from_vec_col_major(vec![num_fnodes, num_edges], colmaj)? // [num_fnodes(128), num_edges(130)]
    };

    // put `print(self._compiled_main_left_right.code) in `forward`

    // ==== 2026-12-09 ====

    // ==== 2026-12-10 ====

    let mji = {
        let x1 = x;
        let x2 = edge_attrs; // called "y" in Python e3nn source
        let w = tp_weights; // called "real_weight" in Python e3nn source

        // [] is <colmaj> order in the comments below
        // Reverse order from the Python e3nn source code!

        // If someone happen to read the comments below
        // I'm sorry but they may not be helpful to you... (thank you)
        // The tensor shape numbers below (130 etc) are specific to the model and the molecule
        // I'm testing the computation against.
        // I'm reading the e3nn's source code
        // by extracting the Pytorch graph calculation
        // with `self._compiled_main_left_right.code`.

        // x1.print()?;
        // [128, 130]
        // ~ broadcast_to [128, 130]
        // ~ reshape [128, 130]
        // ~ reshape_3 [1, 128, 130]
        // ~ reshape_9 [128, 130]
        // ~ reshape_13 [128, 130]
        // ~ reshape_16 [128, 130]
        // ~ reshape_19 [128, 130]

        // x2.print()?;
        // [16, 130]
        // ~ broadcast_to_1 [16, 130]
        // ~ reshape_1 [16, 130]

        // w.print()?;
        // [512, 130]
        // ~ broatcast_to_2 [512, 130]
        // ~ reshape_2 [512, 130]

        // num_edges = 130 in this example

        // getitem_4 = 128

        // ~~~~ slices of x2 ~~~~

        let a0 = x2.slice(
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![1, num_edges],
                strides: vec![1, 1],
            },
            engine,
        )?;
        // [1, 130]
        // ~ getitem_5 [1, 130]
        // ~ reshape_10 [1, 130]
        let a0_ = a0.reshape(&[1, 1, num_edges], engine)?;
        // ~ reshape_4 [1, 1, 130]

        let a1 = x2.slice(
            SliceConfig {
                starts: vec![1, 0],
                limits: vec![4, num_edges],
                strides: vec![1, 1],
            },
            engine,
        )?;
        // [3, 130]
        // ~ getitem_6 [3, 130]
        let a1_ = a1.reshape(&[3, 1, num_edges], engine)?;
        // ~ reshape_5 [3, 1, 130]

        let a2 = x2.slice(
            SliceConfig {
                starts: vec![4, 0],
                limits: vec![9, num_edges],
                strides: vec![1, 1],
            },
            engine,
        )?;
        // [5, 130]
        // ~ getitem_7 [5, 130]
        let a2_ = a2.reshape(&[5, 1, num_edges], engine)?;
        // ~ reshape_6 [5, 1, 130]

        let a3 = x2.slice(
            SliceConfig {
                starts: vec![9, 0],
                limits: vec![16, num_edges],
                strides: vec![1, 1],
            },
            engine,
        )?;
        // [7, 130]
        // ~ getitem_8 [7, 130]
        let a3_ = a3.reshape(&[7, 1, num_edges], engine)?;
        // ~ reshape_7 [7, 1, 130]

        // ~~~~ slices of w ~~~~

        let b0 = w.slice(
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![128, num_edges],
                strides: vec![1, 1],
            },
            engine,
        )?;
        // [128, 130]
        // ~ getitem_9 [128, 130]
        let b0_ = b0.reshape(&[1, 128, num_edges], engine)?;
        // ~ reshape_8 [1, 128, 130]

        let b1 = w.slice(
            SliceConfig {
                starts: vec![128, 0],
                limits: vec![256, num_edges],
                strides: vec![1, 1],
            },
            engine,
        )?;
        // [128, 130]
        // ~ getitem_10 [128, 130]
        let b1_ = b1.reshape(&[1, 128, num_edges], engine)?;
        // ~ reshape_12 [1, 128, 130]

        let b2 = w.slice(
            SliceConfig {
                starts: vec![256, 0],
                limits: vec![384, num_edges],
                strides: vec![1, 1],
            },
            engine,
        )?;
        // [128, 130]
        // ~ getitem_11 [128, 130]
        let b2_ = b2.reshape(&[1, 128, num_edges], engine)?;
        // ~ reshape_15 [1, 128, 130]

        let b3 = w.slice(
            SliceConfig {
                starts: vec![384, 0],
                limits: vec![512, num_edges],
                strides: vec![1, 1],
            },
            engine,
        )?;
        // [128, 130]
        // ~ getitem_12 [128, 130]
        let b3_ = b3.reshape(&[1, 128, num_edges], engine)?;
        // ~ reshape_18 [1, 128, 130]

        // ~~~~ einsums ~~~~

        // Don't confuse the a's and b's of `a0`, `b0' (tensors) etc
        // and those of einsum indices.

        // Einsum like "ca,ca->ca" is effectively just an hadamard product
        // or * in pytorch, .* in julia and .mul in tenferro

        /*
        let c0 = &[x1, b0, a0].einsum("ca,cab,cb->ca", engine)?;
        // [128, 130]
        // ~ reshape_11
        */

        // Remember tenferro is colmajor
        // but pyTorch is rowmajor
        // so I should flip the einsum order!

        let c0 = &[&x1, &b0_].einsum("ac,bac->bac", engine)?;
        let c0 = &[&c0, &a0].einsum("bac,bc->ac", engine)?;
        let c0 = c0.reshape(&[128, num_edges], engine)?; // ~reshape_11

        let c1 = &[&x1, &b1_].einsum("ac,bac->bac", engine)?;
        let c1 = &[&c1, &a1_].einsum("cbd,acd->abd", engine)?;
        let c1 = c1.reshape(&[384, num_edges], engine)?; // ~reshape_14

        let c2 = &[&x1, &b2_].einsum("ac,bac->bac", engine)?;
        let c2 = &[&c2, &a2_].einsum("cbd,acd->abd", engine)?;
        let c2 = c2.reshape(&[640, num_edges], engine)?; // ~reshape_17

        let c3 = &[&x1, &b3_].einsum("ac,bac->bac", engine)?;
        let c3 = &[&c3, &a3_].einsum("cbd,acd->abd", engine)?;
        let c3 = c3.reshape(&[896, num_edges], engine)?; // ~reshape_20

        Tensor::concatenate(&[&c0, &c1, &c2, &c3], 0, engine)? // [2048, num_edges]
    };
    // Finally I have mji

    // ==== 2026-11-11 ====

    // ---- Port `message` ----

    // (colmaj)
    // `message` [2048, num_config_atoms(12)] is the return value of `mace.tools.scatter_sum`.
    // `scatter_sum` takes tensor arguments:
    //  - `src=mji` [2048, num_edges(130)]
    //  - `index=edge_index[1]` [num_edges(130)]
    //  - `dim=0`
    //  - `dim_size=node_feats.shape[0]`, which is num_config_atoms(12).

    // Perhaps this is the "message-passing"

    let message = {
        let index = edge_index.slice(
            SliceConfig {
                starts: vec![0, 1],
                limits: vec![num_edges, 2],
                strides: vec![1, 1],
            },
            engine,
        )?; // [1, num_edges]
        let index = index.reshape(&[num_edges], engine)?; // [num_edges]

        /*
        let index = index.broadcast_in_dim(&[2048, num_edges], &[1], engine)?; // [2048, num_edges]
        println!("index");
        index.print()?;
        */

        let src = mji;

        /*
        let x = Tensor::zeros(DType::F64, vec![num_config_atoms, 2048])?;
        let x = x
        */
        // `scatter_sum` operation
        // consider Using `scatter` of tenferro TODO!
        let mut colmaj = Vec::new();
        for idx_config_atoms in 0..num_config_atoms {
            for idx_j in 0..2048 {
                let mut value = 0.0;
                for (idx_edges, idx_config_atoms_) in index.as_slice::<i32>()?.iter().enumerate() {
                    if (*idx_config_atoms_ as usize) == idx_config_atoms {
                        value += src.get(&[idx_j, idx_edges])?;
                    }
                }
                colmaj.push(value);
            }
        }
        Tensor::from_vec_col_major(vec![2048, num_config_atoms], colmaj)?
    };
    // success!
    // my triple for loops is not elegant though TODO

    // In the reference implementation (mace-torch),
    // there is a step `truncate_ghosts`.
    // Just for now i don't implement it.
    // (I don't see any effect of `truncate_ghosts` in my
    // specific test case (CH3OCOOCH3 and mace-mp-0a-small model))

    // ---- Port `self.linear(message) / self.avg_num_neighbors` ----
    // Compiled graph on e3 again

    let message = {
        // let x = message; // [2048, num_config_atoms]
        let w = &model[&format!("interactions.{i}.linear.weight")]; // [65536]

        // ~+~+~+~

        let a0 = message.slice(
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![128, num_config_atoms],
                strides: vec![1, 1],
            },
            engine,
        )?; // [128, num_config_atoms] ~ reshape_2
        let a0 = a0.reshape(&[1, 128, num_config_atoms], engine)?;

        let a1 = message.slice(
            SliceConfig {
                starts: vec![128, 0],
                limits: vec![128 + 384, num_config_atoms],
                strides: vec![1, 1],
            },
            engine,
        )?; // [384, num_config_atoms] ~ reshape_3
        let a1 = a1.reshape(&[3, 128, num_config_atoms], engine)?;

        let a2 = message.slice(
            SliceConfig {
                starts: vec![512, 0],
                limits: vec![512 + 640, num_config_atoms],
                strides: vec![1, 1],
            },
            engine,
        )?; // [640, num_config_atoms] ~ reshape_4
        let a2 = a2.reshape(&[5, 128, num_config_atoms], engine)?;

        let a3 = message.slice(
            SliceConfig {
                starts: vec![1152, 0],
                limits: vec![1152 + 896, num_config_atoms],
                strides: vec![1, 1],
            },
            engine,
        )?; // [896, num_config_atoms] ~ reshape_4
        let a3 = a3.reshape(&[7, 128, num_config_atoms], engine)?;

        // ~+~+~+~

        let b0 = w.slice(
            SliceConfig {
                starts: vec![0],
                limits: vec![16384],
                strides: vec![1],
            },
            engine,
        )?; // [16384]
        let b0 = b0.reshape(&[128, 128], engine)?;

        let b1 = w.slice(
            SliceConfig {
                starts: vec![16384],
                limits: vec![16384 + 16384],
                strides: vec![1],
            },
            engine,
        )?; // [16384]
        let b1 = b1.reshape(&[128, 128], engine)?;

        let b2 = w.slice(
            SliceConfig {
                starts: vec![32768],
                limits: vec![32768 + 16384],
                strides: vec![1],
            },
            engine,
        )?; // [16384]
        let b2 = b2.reshape(&[128, 128], engine)?;

        let b3 = w.slice(
            SliceConfig {
                starts: vec![49152],
                limits: vec![49152 + 16384],
                strides: vec![1],
            },
            engine,
        )?; // [16384]
        let b3 = b3.reshape(&[128, 128], engine)?;

        // =-=-=-=-=-=-=

        let another_magic_number_again = 0.088388347648318447;

        let a0 = a0.scale_real(another_magic_number_again, engine)?;
        let a1 = a1.scale_real(another_magic_number_again, engine)?;
        let a2 = a2.scale_real(another_magic_number_again, engine)?;
        let a3 = a3.scale_real(another_magic_number_again, engine)?;

        // =-=-=-=-=-=-=

        // a is "lαc" [num_l, 128, num_config_atoms] (in COLMAJ) (num_l is 1, 3, 5, 7 for a0, ..., a3)
        // b is "αβ" [128, 128]
        // ```pseudo-pytorch-python
        // x = tensordot(a0, b0, ([1], [0]), None, ) # As if "cαl,αβ->clβ" (in rowmaj)
        // x = torch.permute(x, [0, 2, 1]) # As if "clβ->cβl" (in rowmaj)
        // ```

        // But I'm computing in colmaj!
        let x0 = [&a0, &b0].einsum("lαc,βα->lβc", engine)?;
        let x1 = [&a1, &b1].einsum("lαc,βα->lβc", engine)?;
        let x2 = [&a2, &b2].einsum("lαc,βα->lβc", engine)?;
        let x3 = [&a3, &b3].einsum("lαc,βα->lβc", engine)?;

        let x0 = x0.reshape(&[128, num_config_atoms], engine)?;
        let x1 = x1.reshape(&[384, num_config_atoms], engine)?;
        let x2 = x2.reshape(&[640, num_config_atoms], engine)?;
        let x3 = x3.reshape(&[896, num_config_atoms], engine)?;

        let y = Tensor::concatenate(&[&x0, &x1, &x2, &x3], 0, engine)?; // [2048, num_config_atoms]

        // ==== 2026-12-12 ====

        let avg_num_neighbors = &model[&format!("interactions.{i}.avg_num_neighbors")]; // []
        let y = y.div(avg_num_neighbors, engine)?; // [2048, num_config_atoms]
        // Result is correct up to here.

        // y.reshape(&[16, 128, num_config_atoms], engine)?
        // NEXT: port `reshape_irreps`
        y
    };

    // ==== 2026-12-13 ====

    // my rust port of `mace.modules.reshape_irreps`
    let result = {
        let a0 = message.slice(
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![1 * 128, num_config_atoms],
                strides: vec![1, 1],
            },
            engine,
        )?;
        let a1 = message.slice(
            SliceConfig {
                starts: vec![1 * 128, 0],
                limits: vec![4 * 128, num_config_atoms],
                strides: vec![1, 1],
            },
            engine,
        )?;
        let a2 = message.slice(
            SliceConfig {
                starts: vec![4 * 128, 0],
                limits: vec![9 * 128, num_config_atoms],
                strides: vec![1, 1],
            },
            engine,
        )?;
        let a3 = message.slice(
            SliceConfig {
                starts: vec![9 * 128, 0],
                limits: vec![16 * 128, num_config_atoms],
                strides: vec![1, 1],
            },
            engine,
        )?;

        let a0 = a0.reshape(&[1, 128, num_config_atoms], engine)?;
        let a1 = a1.reshape(&[3, 128, num_config_atoms], engine)?;
        let a2 = a2.reshape(&[5, 128, num_config_atoms], engine)?;
        let a3 = a3.reshape(&[7, 128, num_config_atoms], engine)?;

        Tensor::concatenate(&[&a0, &a1, &a2, &a3], 0, engine)?
    };

    Ok((result, sc))
}

// Currently I'm studying by reading these source files from PyTorch MACE and e3nn (v0.4.4).
// Thank you to the authors of those files for creating them and publishing them as open source.
// - mace/cli/eval_configs.py (entrypoint)
// - mace/modules/models.py (ScaleShiftMACE)
// - mace/data/atomic_data (data & AtomicData)
// - mace/modules/utils.py (ctx & prepare_graph)
// - mace/modules/blocks.py (self.interactions & RealAgnosticResidualInteractionBlock)
// - e3nn/e3nn/o3/_linear.py (o3.Linear)
// - e3nn/e3nn/nn/_fc.py (self.conv_tp_weights & FullyConnectedNet & _Layer)
// - e3nn/e3nn/math/_normalize_activation.py (normalize2mom)
