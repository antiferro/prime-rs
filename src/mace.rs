use std::collections::HashMap;
use std::error::Error;
use std::sync::Arc;

use antiferro_pretty::Pretty;
use tenferro_ad::{EagerRuntime, EagerTensor};
use tenferro_cpu::CpuEngine;
use tenferro_einsum::EagerEinsumOps;
use tenferro_runtime::{CoreOps, GatherConfig, ScatterConfig, SliceConfig, Tensor};
use tenferro_tensor::DType;

use crate::model::{Layer, Model};
use crate::xyz::{Molecule, Property};

// These magic numbers are obtained by putting `self._compiled_main.code` in e3nn's source code
// with mace-mp-0a-small.model as the model.
// I couldn't find a scalar Tensor with this value inside .safetensors.
// I'm not sure what it is... TODO
//
// Update 2026-12-23: See e3nn/e3nn/o3/_tensor_product/_codegen.py.
// I see `torch.einsum(...) / sqrt(mul_ir_out.ir.dim)` etc.
// const MAGIC_9369: f64 = 1.0 / (128.0f64 * 89.0).sqrt(); // 9.369_146_112_448_268e-3; // 1/(9.369...)^2 = 11392 = 128 * 89
// const MAGIC_8838: f64 = 1.0 / 128.0f64.sqrt(); // 8.838_834_764_831_845e-2; // It's 1/sqrt(128) !
// const MAGIC_1059: f64 = 1.0 / 89.0f64.sqrt(); // 1.059_997_880_006_36e-1; // It's 1/sqrt(89) !
// const MAGIC_2500: f64 = 1.0 / 16.0f64.sqrt(); // 2.5e-1; // So It's probably meant to 1/sqrt(16)
// error cannot call non-const method in constants
// Probably MAGIC_1679 is a different sort of magic number.

// I obtained it by modifying the Python o3nn code
// 1. Go to e3nn/e3nn/math/_normalize_activation.py
// 2. Add this line in `normalize2mom.forward`:
//        print(f"\x1b[92m{self.cst=}\x1b[39m")
// 3. Then go to the mace-torch repo (local copy), run `pip install --force-reinstall "e3nn @ path/to/e3nn-0.4.4"`
// 4. run mace_eval_configs
// 5. Now I obtain the number.
// Again I couldn't find the number in the converted .model file (.safetensors file)
// and I'm not sure what's perticularly special with this number... [TODO]
const MAGIC_1679: f64 = 1.679_176_792_398_941_8;

pub fn run(
    molecules: &mut [Molecule],
    tensors: &mut HashMap<String, Tensor>,
) -> Result<(), Box<dyn Error>> {
    let runtime = EagerRuntime::new()?;
    let model = Model::new(tensors, &runtime)?;
    let mut engine = CpuEngine::serial();
    for molecule in molecules.iter_mut() {
        evaluate(&mut *molecule, &runtime, &model, &mut engine)?;
    }
    Ok(())
}

// “The paper” refers to: https://arxiv.org/abs/2206.07697
// “The notebook” refers to: https://colab.research.google.com/drive/1AlfjQETV_jZ0JQnV5M3FGwAM2SGCl2aU

fn evaluate(
    molecule: &mut Molecule,
    runtime: &Arc<EagerRuntime>,
    model: &Model,
    engine: &mut CpuEngine,
) -> Result<(), Box<dyn Error>> {
    let num_i = molecule.num_atoms; // N_atoms in the paper

    let positions = {
        let Property::Real(colmaj) = molecule
            .get_property("pos")
            .ok_or("property `pos` is missing")?
        else {
            return Err("property `pos` isn’t `Property::Real`".into());
        };
        Tensor::from_vec_col_major(vec![3, num_i], colmaj.clone())?
    };
    let positions = runtime.variable_from(positions)?; // [3, num_i] // r_i in the paper

    let config_atomic_numbers = {
        let periodic_table = "
            H                                                                                            He
            Li Be                                                                         B  C  N  O  F  Ne
            Na Mg                                                                         Al Si P  S  Cl Ar
            K  Ca                                           Sc Ti V  Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr
            Rb Sr                                           Y  Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I  Xe
            Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W  Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn
            Fr Ra Ac Th Pa U  Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og
            ";
        let element_symbols = periodic_table.split_whitespace();

        let mut element_symbol_to_atomic_number = HashMap::new();
        for (i, element_symbol) in element_symbols.enumerate() {
            let atomic_number = i as i64 + 1;
            element_symbol_to_atomic_number.insert(String::from(element_symbol), atomic_number);
        }

        let mut colmaj = Vec::new();
        let Property::String(species) = molecule
            .get_property("species")
            .ok_or("property `species` is missing")?
        else {
            return Err("property `species` isn’t `Property::String`".into());
        };
        for element in species.iter() {
            let atomic_number = element_symbol_to_atomic_number
                .get(element)
                .ok_or(format!("foobar {element}"))?;
            colmaj.push(*atomic_number);
        }

        Tensor::from_vec_col_major(vec![num_i], colmaj)?
    }; // [num_i] // z_i in the paper

    let node_attrs = {
        // TODO: Consider using tenferro `scatter`.

        let mut colmaj = Vec::new();
        for config_atomic_number in config_atomic_numbers.as_slice::<i64>()? {
            for atomic_number in model
                .atomic_numbers
                .tensor_read()
                .as_tensor()
                .unwrap()
                .as_slice::<i64>()?
            {
                let onehot_value = if config_atomic_number == atomic_number {
                    1.0
                } else {
                    0.0
                };
                colmaj.push(onehot_value);
            }
        }

        Tensor::from_vec_col_major(vec![model.num_z, num_i], colmaj)?
    }; // [num_z, num_i] // h^(0) in the paper
    let e_node_attrs = runtime.constant_from(node_attrs)?;

    // Note the number z is not exactly the usual atomic number Z.
    // It's just an Id to a atom species
    // so if, helium is not supported by the model,
    // z=0 is hydrogen and z=1 is lithium (not helium) etc..
    // Actually, the order is also not guaranteed (larger z might not mean larger Z)
    //
    // to_z [num_i] -> z
    let to_z = {
        let atomic_number_to_z: HashMap<i64, i64> = model
            .atomic_numbers
            .tensor_read()
            .as_tensor()
            .unwrap()
            .iter()?
            .enumerate()
            .map(|(z, atomic_number)| (*atomic_number, z as i64))
            .collect();

        let mut colmaj = Vec::new();
        for atomic_number in config_atomic_numbers.iter()? {
            let z = atomic_number_to_z.get(atomic_number).ok_or(format!(
                "atomic number {atomic_number:?} is not supported by the model"
            ))?;
            colmaj.push(*z);
        }
        Tensor::from_vec_col_major(vec![num_i], colmaj)?
    };
    let to_z = runtime.constant_from(to_z)?; // [num_i]

    // ---- Port `node_e0` ----

    // `ScaleShiftMACE` is decended from `MACE`.
    // `self.atomic_energies_fn` is assigned a value `AtomicEnergiesBlock(atomic_energies)` in `MACE.__init__`.
    // `atomic_energies` is inside the .model. It's named `atomic_energies_fn.atomic_energies`.
    // `AtomicEnergiesBlock` is defined in `mace/modules/blocks.py`.
    // The configuration I'm testing now (CH3OCOOCH3) gives a zero-vector with shape [num_i] for `node_heads`,
    // thus the subscripting with `[num_atoms_arange, node_heads]` has no real effect
    // (actually a colvec becomes a rowvec in PyTorch).

    // model.atomic_energies.tensor_read().as_tensor().unwrap().print()?;

    // model.atomic_energies [num_k]
    // e_node_e0 [num_i]
    //
    // e_node_e0[i] = model.atomic_energies[to_z[i]]
    let e_node_e0 = runtime.with_eager_session(engine, |session| {
        session.gather(
            &model.atomic_energies,
            &to_z,
            GatherConfig {
                offset_dims: vec![],
                collapsed_slice_dims: vec![0],
                start_index_map: vec![0],
                index_vector_dim: 1,
                slice_sizes: vec![1],
            },
        )
    })?; // [num_i]

    /* [2026-12-23]
    e_node_e0.tensor_read().as_tensor().unwrap().print()?;

    let e_node_e0 = runtime.with_eager_session(engine, |s| {
        s.einsum(&[&model.atomic_energies, &e_node_attrs], "k,ki->i")
    })?;
    // TODO: Consider using tenferro's `scatter` etc.
    // instead of constructing `node_attrs` first then matmul it with `atomic_energies`.

    e_node_e0.tensor_read().as_tensor().unwrap().print()?;
    */

    // ---- Port `e0` ----

    // `scatter_sum` is defined in `mace/tools/scatter`.

    // let e0 = [&node_e0].einsum("i->", engine)?; // []
    let e_e0 = runtime.with_eager_session(engine, |s| s.einsum(&[&e_node_e0], "i->"))?; // [] // It can be rewritten with reduce sum
    //let e_e0 = runtime.constant_from(e0)?;

    // TODO: At least for the config I'm testing (CH3OCOOCH3), e0 is just a sum of
    // node_e0. I'm not sure at this point it holds for any cases.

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

    // let num_k = model.node_embedding_linear_weight.shape()[0] / model.num_z;
    let num_k = 128; // TODO: Do not hardcode

    let mut e_node_feats = runtime.with_eager_session(engine, |session| {
        let weight = session.reshape(&model.node_embedding_linear_weight, [num_k, model.num_z])?; // [num_k, num_z] // ??? in the paper

        let a = session.scale_real(&e_node_attrs, 1.0 / (model.num_z as f64).sqrt())?; // [num_z, num_i]

        session.einsum(&[&a, &weight], "ki,nk->ni") // [num_k, num_i] // ??? in the paper
    })?;

    // ---- Port edge_attrs ----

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

    // In reference implementation (mace-torch),
    // `edge_index` doesn't carry `position`'s grad graph,
    // while `lengths` and `vectors` do.
    let (num_e, edge_index_origin, edge_index_target) = {
        let mut edge_index_origin_colmaj = Vec::new();
        let mut edge_index_target_colmaj = Vec::new();
        let mut num_e = 0;

        /*
        for (index1, atom1) in molecule.atoms.iter().enumerate() {
            for (index2, atom2) in molecule.atoms.iter().enumerate() {
        */
        let Property::Real(pos) = molecule.get_property("pos").unwrap().clone() else {
            panic!()
        };
        for index1 in 0..num_i {
            for index2 in 0..num_i {
                if index1 == index2 {
                    continue;
                };

                let delta_x = pos[3 * index1] - pos[3 * index2];
                let delta_y = pos[3 * index1 + 1] - pos[3 * index2 + 1];
                let delta_z = pos[3 * index1 + 2] - pos[3 * index2 + 2];

                let length = (delta_x * delta_x + delta_y * delta_y + delta_z * delta_z).sqrt();
                // This `length` is not used to construct the `lengths` tensor which should carry grad graph.

                if length > model.r_max {
                    continue;
                }

                edge_index_origin_colmaj.push(index1 as i32);
                edge_index_target_colmaj.push(index2 as i32);
                num_e += 1;
            }
        }

        (
            num_e,
            Tensor::from_vec_col_major(vec![num_e], edge_index_origin_colmaj)?,
            Tensor::from_vec_col_major(vec![num_e], edge_index_target_colmaj)?,
        )
    };
    // num_e: N_edges in the paper
    let e_edge_index_origin = runtime.constant_from(edge_index_origin.duplicate()?)?;
    let e_edge_index_target = runtime.constant_from(edge_index_target.duplicate()?)?;

    // What I've called "edge_index_origin" and "target" are called "sender" and "receiver" in mace-torch source code respectively.
    let e_vectors = runtime.with_eager_session(engine, |s| {
        // position_origin [num_e]
        // edge_index_origin_ [num_e] -> i
        // position [num_i]
        //
        // position_origin[e] = position[edge_index_origin_[e]]
        // gather again
        let e_position_origin = s.gather(
            &positions,
            &e_edge_index_origin,
            GatherConfig {
                offset_dims: vec![0],
                collapsed_slice_dims: vec![1],
                start_index_map: vec![1],
                index_vector_dim: 1,
                slice_sizes: vec![3, 1],
            },
        )?;

        let e_position_target = s.gather(
            &positions,
            &e_edge_index_target,
            GatherConfig {
                offset_dims: vec![0],
                collapsed_slice_dims: vec![1],
                start_index_map: vec![1],
                index_vector_dim: 1,
                slice_sizes: vec![3, 1],
            },
        )?;

        s.sub(&e_position_target, &e_position_origin)
    })?;
    // println!("{e_vectors:?}");
    // println!("{:?}", e_vectors.into_value()?);
    // vectors.print()?;
    // e_vectors.into_value()?.print()?; // ok

    // runtime.with_eager_session(engine, |s| s.backward(&e_vectors))?;
    // NonScalarGrad

    // let grad = positions.grad()?.unwrap(); // None returned
    // println!("{grad:?}");

    let e_lengths = runtime.with_eager_session(engine, |s| {
        let a = s.reduce_sum_squares(&e_vectors, Some(&[0]))?;
        s.sqrt(&a)
        // I could not chain the operations anymore because `&self` is not `Tensor` but `s`
    })?; // [num_e]
    // into_value causes `NotUnique` error

    // [num_e, 2]
    // edge_index.print()?;

    // [1, num_e]
    // lengths.print()?;

    // [3, num_e]
    // vectors.print()?;

    // The reference implemantation (pytorch mace) with mace-mp-0a-small.model
    // returns edge_attrs (Ylm) up to Y3m (16 values; num_y := 16)
    // however I don't know where the "3" is specified
    // and I couldn't find any scalar tensor with value "3"
    // inside the converted .safetensors file. TODO

    // In reference implementation (mace-torch),
    // edge_attrs carries grad graph.
    // That means I can't use tsci
    // because the shperical harmonics function receives not tenferro (eager) tensors but f64 and returns f64
    // tenferro-specials is planned (https://github.com/tensor4all/tenferro-sci-rs#planned-crates)
    // but the crate has not been  published yet.
    // I'm really looking forward when tenferro-specials is published !
    // it'd be amazing
    //
    // Some new functions added since I've checked the cargo doc of tsci-specials last time
    // sph_legendre_p_all sph_harm_y sph_harm_y_all etc
    // they may be useful for this engine if tenferro-specials is released
    //
    // I have to write spherical harmonics formula in Rust
    // with retaining the grad graph.
    //
    // Update 2026-12-21:
    // tenferro-special (Not plural!) starts to appear on the tenferro-sci-rs repo!
    // There are gamma function family and exponentials. Spherical harmonics not defined yet.
    // I'm really looking forward to it!

    let y00 = Tensor::ones(DType::F64, vec![1, num_e])?;
    let e_y00 = runtime.constant_from(y00.duplicate()?)?;

    let e_edge_attrs = runtime.with_eager_session(engine, |s| {
        let x = s.slice(
            &e_vectors,
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![1, num_e],
                strides: vec![1, 1],
            },
        )?;
        let y = s.slice(
            &e_vectors,
            SliceConfig {
                starts: vec![1, 0],
                limits: vec![2, num_e],
                strides: vec![1, 1],
            },
        )?;
        let z = s.slice(
            &e_vectors,
            SliceConfig {
                starts: vec![2, 0],
                limits: vec![3, num_e],
                strides: vec![1, 1],
            },
        )?;

        let ux = s.div(&x, &e_lengths)?;
        let uy = s.div(&y, &e_lengths)?;
        let uz = s.div(&z, &e_lengths)?;

        // I referred to e3nn/o3/_spherical_harmonics.py (e3nn v0.6).
        // for the formulae of Ylm.

        // let y00 = 1.0f64;

        // let y10 = (3.0f64).sqrt() * ex;
        let y10 = s.scale_real(&ux, (3.0f64).sqrt())?;
        // let y11 = (3.0f64).sqrt() * ey;
        let y11 = s.scale_real(&uy, (3.0f64).sqrt())?;
        // let y12 = (3.0f64).sqrt() * ez;
        let y12 = s.scale_real(&uz, (3.0f64).sqrt())?;

        // let y20 = (15.0f64).sqrt() * ez * ex;
        let y20 = s.mul(&uz, &ux)?;
        let y20 = s.scale_real(&y20, (15.0f64).sqrt())?;
        // let y21 = (15.0f64).sqrt() * ex * ey;
        let y21 = s.mul(&ux, &uy)?;
        let y21 = s.scale_real(&y21, (15.0f64).sqrt())?;
        // let y22 = (5.0f64).sqrt() * (ey * ey - ez * ez / 2.0 - ex * ex / 2.0);
        // let y22 = uy
        //     .mul(&uy, engine)?
        //     .sub(
        //         &uz.mul(&uz, engine)?.scale_real(0.5, engine)?,
        //         engine,
        //     )?
        //     .sub(
        //         &ux.mul(&ux, engine)?.scale_real(0.5, engine)?,
        //         engine,
        //     )?
        //     .scale_real((5.0f64).sqrt(), engine)?;
        let uxux = s.mul(&ux, &ux)?;
        let uyuy = s.mul(&uy, &uy)?;
        let uzuz = s.mul(&uz, &uz)?;
        let y22 = {
            let d = s.scale_real(&uzuz, 0.5)?;
            let b = s.sub(&uyuy, &d)?;
            let c = s.scale_real(&uxux, 0.5)?;
            let a = s.sub(&b, &c)?;
            s.scale_real(&a, (5.0f64).sqrt())?
        };
        // let y23 = (15.0f64).sqrt() * ey * ez;
        let uyuz = s.mul(&uy, &uz)?;
        let y23 = { s.scale_real(&uyuz, (15.0f64).sqrt())? };
        // let y24 = (15.0f64).sqrt() * (ez * ez / 2.0 - ex * ex / 2.0);
        let y24 = {
            let b = s.scale_real(&uzuz, 0.5)?;
            let c = s.scale_real(&uxux, 0.5)?;
            let a = s.sub(&b, &c)?;
            s.scale_real(&a, (15.0f64).sqrt())?
        };

        // let y30 = (42.0f64).sqrt() / 6.0 * (y20 * ez + y24 * ex);
        let y30 = {
            let b = s.mul(&y20, &uz)?;
            let c = s.mul(&y24, &ux)?;
            let a = s.add(&b, &c)?;
            s.scale_real(&a, (42.0f64).sqrt() / 6.0)?
        };
        // let y31 = (7.0f64).sqrt() * y20 * ey;
        let y31 = {
            let a = s.mul(&y20, &uy)?;
            s.scale_real(&a, (7.0f64).sqrt())?
        };
        // let y32 = (168.0f64).sqrt() / 8.0 * (4.0 * ey * ey - ex * ex - ez * ez) * ex;
        let y32 = {
            let b = s.scale_real(&uyuy, 4.0)?;
            let c = s.sub(&b, &uxux)?;
            let d = s.sub(&c, &uzuz)?;
            let a = s.mul(&d, &ux)?;
            s.scale_real(&a, (168.0f64).sqrt() / 8.0)?
        };
        // let y33 = (7.0f64).sqrt() / 2.0 * ey * (2.0 * ey * ey - 3.0 * ex * ex - 3.0 * ez * ez);
        let y33 = {
            let b = s.scale_real(&uyuy, 2.0)?;
            let c = s.scale_real(&uxux, 3.0)?;
            let d = s.scale_real(&uzuz, 3.0)?;
            let e = s.sub(&b, &c)?;
            let a = s.sub(&e, &d)?;
            let f = s.mul(&a, &uy)?;
            s.scale_real(&f, (7.0f64).sqrt() / 2.0)?
        };
        // let y34 = (168.0f64).sqrt() / 8.0 * ez * (4.0 * ey * ey - ex * ex - ez * ez);
        let y34 = {
            let b = s.scale_real(&uyuy, 4.0)?;
            let c = s.sub(&b, &uxux)?;
            let a = s.sub(&c, &uzuz)?;
            let d = s.mul(&uz, &a)?;
            s.scale_real(&d, (168.0f64).sqrt() / 8.0)?
        };
        // let y35 = (7.0f64).sqrt() * y24 * ey;
        let y35 = {
            let a = s.mul(&y24, &uy)?;
            s.scale_real(&a, (7.0f64).sqrt())?
        };
        // let y36 = (42.0f64).sqrt() / 6.0 * (y24 * ez - y20 * ex);
        let y36 = {
            let b = s.mul(&y24, &uz)?;
            let c = s.mul(&y20, &ux)?;
            let a = s.sub(&b, &c)?;
            s.scale_real(&a, (42.0f64).sqrt() / 6.0)?
        };
        // cannot borrow s as mutable more than once...

        s.concatenate(
            &[
                &e_y00, &y10, &y11, &y12, &y20, &y21, &y22, &y23, &y24, &y30, &y31, &y32, &y33,
                &y34, &y35, &y36,
            ],
            0,
        )
    })?; // [16, num_e]

    // ---- port edge_feats ----
    // Probably ref. [29] in the paper; I haven't read it yet though.

    let num_n = 10; // N_basis in the paper

    let arange_y = Tensor::from_vec_col_major(
        vec![num_n, 1],
        (1..(num_n as i32 + 1)).map(f64::from).collect(),
    )?
    .scale_real(std::f64::consts::PI / model.r_max, engine)?; // [num_n, 1]
    let e_arange_y = runtime.constant_from(arange_y.duplicate()?)?;

    let e_one = runtime.constant_from(Tensor::from_vec_col_major(vec![], vec![1.0])?)?; // []
    let e_p0 = runtime.constant_from(Tensor::from_vec_col_major(vec![], vec![model.p])?)?; // []
    let e_p1 = runtime.constant_from(Tensor::from_vec_col_major(vec![], vec![model.p + 1.0])?)?; // []
    let e_p2 = runtime.constant_from(Tensor::from_vec_col_major(vec![], vec![model.p + 2.0])?)?; // []

    let e_edge_feats = runtime.with_eager_session(engine, |s| {
        let radial = {
            let a = s.mul(&e_arange_y, &e_lengths)?; // [num_n, num_e]

            let a = s.sin(&a)?;
            let a = s.div(&a, &e_lengths)?;

            s.scale_real(&a, (2.0 / model.r_max).sqrt())?
        }; // [num_n, num_e]

        let fcut = {
            // TODO: In mace-torch, there is `x < r_max`.

            let a = s.scale_real(&e_lengths, 1.0 / model.r_max)?; // r / r_max

            /*
            e_one
                .sub(
                    &a.pow(
                        &Tensor::from_vec_col_major(vec![], vec![model.p])?,
                        engine,
                    )?
                    .scale_real((model.p + 1.0) * (model.p + 2.0) / 2.0, engine)?,
                    engine,
                )?
                .add(
                    &a.pow(
                        &Tensor::from_vec_col_major(vec![], vec![model.p + 1.0])?,
                        engine,
                    )?
                    .scale_real(model.p * (model.p + 2.0), engine)?,
                    engine,
                )?
                .sub(
                    &a.pow(
                        &Tensor::from_vec_col_major(vec![], vec![model.p + 2.0])?,
                        engine,
                    )?
                    .scale_real(model.p * (model.p + 1.0) / 2.0, engine)?,
                    engine,
                )?
            */

            let b0 = s.pow(&a, &e_p0)?;
            let b0 = s.scale_real(&b0, (model.p + 1.0) * (model.p + 2.0) / 2.0)?;

            let b1 = s.pow(&a, &e_p1)?;
            let b1 = s.scale_real(&b1, model.p * (model.p + 2.0))?;

            let b2 = s.pow(&a, &e_p2)?;
            let b2 = s.scale_real(&b2, model.p * (model.p + 1.0) / 2.0)?;

            let c = s.sub(&e_one, &b0)?;
            let c = s.add(&c, &b1)?;
            s.sub(&c, &b2)?
        }; // [1, num_e]

        s.mul(&radial, &fcut)
    })?; // [num_n, num_e] // j (not the subscript one) in the "Deep Dive" notebook

    // ---- Port 'Interaction' and 'Product' ----
    // Eq. (12) in the paper

    let mut node_feats_list = Vec::new();

    // let mut e_node_feats_ = e_node_feats;

    for layer in model.layers.iter() {
        // The second term of the RHS of Eq. (12) in the paper
        let e_sc = calculate_sc(
            &e_node_feats,
            &e_node_attrs,
            layer,
            model,
            engine,
            num_k,
            runtime,
        )?;

        let e_node_feats_ = calculate_interaction(
            &e_node_feats,
            engine,
            &e_edge_feats,
            num_e,
            &e_edge_attrs,
            num_i,
            layer,
            num_k,
            &edge_index_origin,
            &edge_index_target,
            runtime,
        )?; // A in the paper

        // node_feats.print()?; // [16, 128, num_i]
        // sc.print()?; // [128, num_i]
        //

        e_node_feats = calculate_product(
            &e_node_feats_,
            &e_node_attrs,
            engine,
            num_k,
            &e_sc,
            layer,
            runtime,
        )?;

        // node_feats.print()?; // [128, num_i]

        // e_node_feats_ = e_node_feats.duplicate()?; // TODO it's just a workaround // method not found in EagerTensor

        node_feats_list.push(e_node_feats.clone());
    }

    /*
    let result_ = e_result.tensor_read().as_tensor().unwrap();
    println!("\x1b[90mSTART\x1b[39m");
    for k in 0..num_k {
        for i in 0..12 {
            let a: f64 = *result.get(&[k, i])?;
            let b: f64 = *result_.get(&[k, i])?;
            /*
            if (a - b).abs() <= 1e-9 {
                print!("\x1b[32m+\x1b[39m");
            } else {
                print!("\x1b[31mX\x1b[39m");
            }
            */
            // if (a - b).abs() >= 1e-9 {
            if a != b {
                println!("\x1b[31m{k}, {i}\x1b[39m");
            }
        }
        // println!();
    }
    println!("\x1b[90mEND\x1b[39m");
    exit(1);
    */

    // Almost there

    // ==== 2026-12-16 ====

    // ---- The readout layer ----
    // Eq. (13) in the paper

    /*
    let node_es_list = {
        let mut node_es_list = {
            let mut node_es_list = Vec::new();
            let x = Tensor::zeros(DType::F64, vec![num_i])?;
            node_es_list.push(x);
            node_es_list
        };

        let i = 0usize; // ~feat_idx

        let c = &node_feats_list[i];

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
            let x = &c; // [128, num_i] ~features

            // .code returns tensors with shape-1 dimensions.
            // I don't implement it here because it doesn't change the computation
            // Read [*] below
            let tensordot = [x, model.readouts_0_linear_weight].einsum("βα,β->α", engine)?; // [num_i]

            let b = tensordot.scale_real(MAGIC_8838, engine)?; // [num_i]; E^(1) in the paper

            /*
            // [*] Instead, I'll reshape the tensor to be a row vector (in pytorch, col vector) here.
            let result = mul.reshape(&[1, num_config_atoms], engine)?;
            */
            // The reference implementation has `[num_atoms_arange, node_heads]` in mace.modules.models.
            // That means, the tensor is reshaped back to a column vector
            // (in mace-torch, it's actually row vector because pytorch is rowmaj).
            // So I don't have to reshape to column vector here actually.

            node_es_list.push(b);
        }

        // ----

        let i = 1usize; // ~feat_idx

        let c = &node_feats_list[i];

        // NonLinearReadoutBlock
        // linear_1 -> non_linearity -> linear_2
        // linear_1 and linear_2 are (again) o3.Linear => print(self._compiled_main.code)

        let a = {
            let x = &c; // [128, num_i] ~features
            let w = model
                .readouts_1_linear_1_weight
                .reshape(&[16, 128], engine)?; // ~reshape_3

            let tensordot = [x, &w].einsum("βα,γβ->γα", engine)?; // [16, num_i]

            let result = tensordot.scale_real(MAGIC_8838, engine)?; // [16, num_i]

            // ok

            result
        };

        // `self.non_linearity` is a result of `mace.tools.compile.simplify_if_compile` function.
        // `mace.tools.compile.simplify_if_compile` was just a decorator.
        // It decorates `e3nn.nn.Activation`, which is defined in e3nn/nn/_activation.
        let x = {
            // let features = &a;

            // `features.narrow(dim, index, mul)` does nothing, at least
            // for the setup I'm testing (CH3OCOOCH3 & mace-mp-0a-small)

            // `act` is `normalize2mom` at least for the setup I'm testing
            // read comment after "==== 2026-12-04 ===="

            let x = a.silu(engine)?.scale_real(MAGIC_1679, engine)?;
            // ok

            x
        };

        // I don't implement the `hasattr(self, "num_heads")` condition at this point
        // print(self._compiled_main.code) again
        let b = {
            let x = &x;

            let tensordot =
                [&x, &model.readouts_1_linear_2_weight].einsum("βα,β->α", engine)?;

            let mul = tensordot.scale_real(MAGIC_2500, engine)?;

            // ok

            mul
        }; // [num_i]; E^(2) (= E^(T)) in the paper

        node_es_list.push(b);

        node_es_list
    };
    */

    let mut node_es_list = {
        let mut node_es_list = Vec::new();
        let x = Tensor::zeros(DType::F64, vec![num_i])?;
        let x = runtime.constant_from(x)?;
        node_es_list.push(x);
        node_es_list
    };

    let i = 0usize; // ~feat_idx

    let c = &node_feats_list[i];

    let b = runtime.with_eager_session(engine, |s| {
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

        let x = &c; // [128, num_i] ~features

        // .code returns tensors with shape-1 dimensions.
        // I don't implement it here because it doesn't change the computation
        // Read [*] below
        let tensordot = s.einsum(&[x, &model.readouts_0_linear_weight], "βα,β->α")?; // [num_i]

        s.scale_real(&tensordot, 1.0 / (num_k as f64).sqrt()) // [num_i]; E^(1) in the paper

        /*
        // [*] Instead, I'll reshape the tensor to be a row vector (in pytorch, col vector) here.
        let result = mul.reshape(&[1, num_config_atoms], engine)?;
        */
        // The reference implementation has `[num_atoms_arange, node_heads]` in mace.modules.models.
        // That means, the tensor is reshaped back to a column vector
        // (in mace-torch, it's actually row vector because pytorch is rowmaj).
        // So I don't have to reshape to column vector here actually.
    })?;
    node_es_list.push(b);

    // ----

    let i = 1usize; // ~feat_idx

    let c = &node_feats_list[i];

    let b = runtime.with_eager_session(engine, |s| {
        // NonLinearReadoutBlock
        // linear_1 -> non_linearity -> linear_2
        // linear_1 and linear_2 are (again) o3.Linear => print(self._compiled_main.code)

        let a = {
            let x = &c; // [128, num_i] ~features
            let w = s.reshape(&model.readouts_1_linear_1_weight, [16, 128])?; // ~reshape_3

            let tensordot = s.einsum(&[x, &w], "βα,γβ->γα")?; // [16, num_i]

            let result = s.scale_real(&tensordot, 1.0 / (num_k as f64).sqrt())?; // [16, num_i]

            // ok

            result
        };

        // `self.non_linearity` is a result of `mace.tools.compile.simplify_if_compile` function.
        // `mace.tools.compile.simplify_if_compile` was just a decorator.
        // It decorates `e3nn.nn.Activation`, which is defined in e3nn/nn/_activation.
        let x = {
            // let features = &a;

            // `features.narrow(dim, index, mul)` does nothing, at least
            // for the setup I'm testing (CH3OCOOCH3 & mace-mp-0a-small)

            // `act` is `normalize2mom` at least for the setup I'm testing
            // read comment after "==== 2026-12-04 ===="

            let x = s.silu(&a)?;
            let x = s.scale_real(&x, MAGIC_1679)?;
            // ok

            x
        };

        // I don't implement the `hasattr(self, "num_heads")` condition at this point
        // print(self._compiled_main.code) again
        {
            let x = &x;

            let tensordot = s.einsum(&[x, &model.readouts_1_linear_2_weight], "βα,β->α")?;

            let mul = s.scale_real(&tensordot, 1.0 / 16.0f64.sqrt());

            // ok

            mul
        } // [num_i]; E^(2) (= E^(T)) in the paper
    })?;
    node_es_list.push(b);

    let node_feats_list = {
        let mut vec = Vec::new();
        for node_feats in &node_feats_list {
            vec.push(node_feats);
        }
        vec
    }; // TODO my code is not good. there should be a better way. I should learn Rust more

    let _e_node_feats_out =
        runtime.with_eager_session(engine, |s| s.concatenate(&node_feats_list, 0))?;

    let node_es_list = {
        let mut vec = Vec::new();
        for node_es in &node_es_list {
            // node_es // [num_i]
            let node_es = runtime.with_eager_session(engine, |s| s.reshape(node_es, [num_i, 1]))?;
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

    let node_inter_es = runtime.with_eager_session(engine, |s| {
        let x = s.concatenate(&node_es_list, 1)?; // stack

        s.reduce_sum(&x, Some(&[1isize]))
    })?;

    /*

    // ---- port node_inter_es ----

    // node_inter_es is a result of `self.scale_shift`.
    // `self.scale_shift` is an instance of `mace.modules.blocks.ScaleShiftBlock`.

    // effectively it's linear transformation
    let node_inter_es = model
        .scale
        .mul(&node_inter_es, engine)?
        .add(model.shift, engine)?;
    // ok
    */

    let node_inter_es = runtime.with_eager_session(engine, |s| {
        let x = s.mul(&model.scale, &node_inter_es)?;
        s.add(&x, &model.shift)
    })?;

    // ----

    /*
    let inter_e = node_inter_es.reduce_sum(None, engine)?; // []
    println!("inter_e");
    inter_e.print()?;
    // ok
    */

    let inter_e = runtime.with_eager_session(engine, |s| s.reduce_sum(&node_inter_es, None))?;
    // OK!

    /*
    let total_energy = e0.add(&inter_e, engine)?; // []
    println!("total_energy");
    total_energy.print()?;
    // ok
    */

    let total_energy = runtime.with_eager_session(engine, |s| s.add(&e_e0, &inter_e))?;

    /*
    let node_energy = node_e0.add(&node_inter_es, engine)?; // [num_i]; E in the paper
    println!("node_eneregy");
    node_energy.print()?;
    // ok
    */
    let _node_energy = runtime.with_eager_session(engine, |s| s.add(&e_node_e0, &node_inter_es))?;

    // Finally, energy is calculated again!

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
        runtime.with_eager_session(engine, |s| s.backward(&inter_e))?;

        let grad = positions.grad(); // result

        let grad = grad.unwrap(); // option

        let grad = grad.unwrap(); // `GradientValue`

        let forces = grad
            .tensor_read()
            .unwrap()
            .as_tensor()
            .unwrap()
            .neg(engine)?;

        /*
        let mut species_out = Vec::new();
        for atom in &molecule.atoms {
            species_out.push(atom.element.clone());
        }
        */

        /*
        let mut pos_out = Vec::new();
        for atom in &molecule.atoms {
            pos_out.push(atom.x);
            pos_out.push(atom.y);
            pos_out.push(atom.z);
        }
        */

        let energy_out: f64 = *total_energy.tensor_read().as_tensor().unwrap().get(&[])?;
        let (_, forces_out) = forces.into_vec_col_major()?;

        /*
        let molecule = Molecule {
            num_atoms: num_i,
            key_value_pairs: vec![
                (String::from("MACE_energy"), Value::Real(*energy_out)),
                (String::from("pbc"), Value::String(String::from("F F F"))),
            ],
            properties: vec![
                (String::from("species"), Property::String(species_out)),
                (String::from("pos"), Property::Real(pos_out)),
                (String::from("MACE_forces"), Property::Real(forces_out)),
            ],
        };
        */
        molecule
            .key_value_pairs
            .push((String::from("MACE_energy"), format!("{:?}", energy_out)));
        molecule
            .properties
            .push((String::from("MACE_forces"), Property::Real(forces_out)));

        // Implementation done!!! :D

        // This is the first time I use tenferro AD.
        //
        // https://docs.pytorch.org/docs/main/generated/torch.autograd.grad.html
        // https://tensor4all.org/tenferro-rs/tutorials/eager-autodiff-pytorch-style.html

        // ???
        // Does `torch.autograd.grad` use
        // all the tensor compute graph from the start
        // of the calculation to calculate force???

        // In a copy of source code of reference implementation (mace-torch)
        // file mace/modules/utils.py, function `compute_forces`
        // I inserted this and run it:
        //
        // ```
        // from torchviz import make_dot
        // make_dot(energy).render("out", format="png")
        // ```
        //
        // It returned very long diagram.
        // In mace-torch `energy` holds a backprop graph.

        // Maybe I have to rewrite all the code with `tenferro_ad::EagerTensor`
        //
        // "variable" and "constant"

        // Or maybe I have to use TracedTensor
        // `(&x * &x)?` What is this?
        //
        // > Prefer using the `*` operator when it reads naturally
        // > from `https://docs.rs/tenferro-runtime/latest/tenferro_runtime/traced/struct.TracedTensor.html#method.mul`
        //
        // So `(&x * &x)?` is a syntactic sugar of `x.mul(&x)?` ?
        // At least It's possible to use `x.mul(&x)`,
        // which matches what I've written in this project
        // so rewrite is much easier than using EagerTensor maybe?
        //
        // So:
        // `Tensor::from_vec_col_major` -> `trace.from_vec_col_major`
        //
        // TracedTensor does not have `shape` and `as_slice` methods.
        // I don't have to update tenferro pretty
        // I have to "run" the forward in order to see the intermediate result?
        // Maybe that's what "traced" means.

        // mace-torch has `prepare_graph` (mace/modules/utils.py)
        // perhaps this is the starting point of grad (`inputs` of torch.autograd.grad)
        // In `prepare_graph` there is `data["positions"].requires_grad_(True)`
        //
        //    <.xyz file>
        //         |                         [FORWARD]
        //         V              +------------------------------+
        // <position tensor> ===> | a lot of tensor calculations | => <energy tensor>
        //                        +------------------------------+           |
        //                                                                   |
        //                                  [BACKWARD]                       |
        //  backprop'd            +------------------------------+           |
        // <position tensor> <=== | grad of the operations       | <---------+
        //                        +------------------------------+
    }

    Ok(())
}

fn calculate_product(
    e_node_feats: &EagerTensor,
    e_node_attrs: &EagerTensor,
    engine: &mut CpuEngine,
    num_k: usize,
    e_sc: &EagerTensor,
    layer: &Layer,
    runtime: &Arc<EagerRuntime>,
) -> Result<EagerTensor, Box<dyn Error>> {
    // ---- port self.symmetric_contractions ----

    // - mace/modules/models.py (ScaleShiftMACE)
    // `self.symmetric_contractions` is an instance of `mace.modules.wrapper_ops.SymmetricContractionWrapper`.
    // It is a wrapper aronud `mace.modules.symmetric_contraction.SymmetricContraction`.

    // ==== 2026-12-14 ====

    // < I'm reading mace/modules/symmetric_contraction.py. >
    // `SymmetricContraction` has `self.contractions`, which is a list of the instances of `Contraction`.
    //

    // Eq. (10) and Eq. (11) in the paper
    // Algorithm 1 in the paper
    let e_node_feats = runtime.with_eager_session(engine, |s| {
        // < I'm reading mace/modules/symmetric_contraction.py, class definition of `Contraction` >
        // `self.graph_opt_main`: I can obtain the graph network pseudo code by `print(self.graph_opt_main.code)`, as usual.
        // `self.U_tensors(nu)` (in mace-torch) is equivalent to `&model[format!("products.{products_i}.symmetric_contractions.contractions.0.U_matrix_{nu}")]`.
        // The "pseudocode" actually works as a valid python somehow.

        // let correlation = 3; // ~ self.correlation; TODO: I have no idea why it's three at now.

        // ---- The ν = 3 term of Eq (11) in the paper ----

        let c_tensor = s.einsum(
            &[
                &layer.symmetric_contractions_contractions_0_u_matrix_3, // [23, 16, 16, 16]
                &layer.symmetric_contractions_contractions_0_weights_max, // [num_k, 23, num_z]
                e_node_attrs,                                            // [num_z, num_i]
            ],
            "ηαβγ,kηz,zi->αβγki",
        )?;

        let out = s.einsum(&[e_node_feats, &c_tensor], "αki,αβγki->βγki")?;
        // Now I see the pattern among nu=3, 2, and 1

        // ==== 2026-12-15 ====

        // contract_weights; .code again

        // TODO: 2 is at least for MACE-MP-0a-small.
        // I've not checked the other models yet and the number may or may not vary.
        // let loop_times = 2;

        // ---- The ν = 2 term of Eq (11) in the paper ----

        // let i = 0;

        /*
        let x__ = &model[&format!(
            "products.{products_i}.symmetric_contractions.contractions.0.U_matrix_{}",
            correlation - i - 1
        )];
        */

        let c_tensor = s.einsum(
            &[
                &layer.symmetric_contractions_contractions_0_u_matrix_2, // [4, 16, 16]
                &layer.symmetric_contractions_contractions_0_weights_0,  // [num_k, 4, num_z]
                e_node_attrs,                                            // [num_z, num_i]
            ],
            "ηαβ,kηz,zi->αβki",
        )?;

        let c_tensor = s.add(&c_tensor, &out)?;

        // print(contract_features.code)
        // It's just an einsum
        let out = s.einsum(&[e_node_feats, &c_tensor], "αki,αβki->βki")?;

        // ---- The ν = 1 term of the Eq (11) in the paper ----

        // let i = 1;

        /*
        let x__ = &model[&format!(
            "products.{products_i}.symmetric_contractions.contractions.0.U_matrix_{}",
            correlation - i - 1
        )];
        */

        let c_tensor = s.einsum(
            &[
                &layer.symmetric_contractions_contractions_0_u_matrix_1, // [1, 16]
                &layer.symmetric_contractions_contractions_0_weights_1,  // [num_k, 1, num_z]
                e_node_attrs,                                            // [num_z, num_i]
            ],
            "ηα,kηz,zi->αki",
        )?;

        let c_tensor = s.add(&c_tensor, &out)?;

        // print(contract_features.code)
        // It's just an einsum again
        s.einsum(&[e_node_feats, &c_tensor], "αki,αki->ki")

        // 23, 4, 1? => probably numbers of clebsch-gordan coefficients. TODO
        // 1 + 2*2 + 3*3 + 3*3 = 23
        // probably they're η_ν
    })?;

    // ---- port self.linear ----

    // In the reference implementation (official mace-torch):
    // `product` is an item of `self.products`.
    // `self.products` is a `torch.nn.ModuleList`; containing only `prod`..code` is same
    // `prod` is an instance of `mace.modules.blocks.EquivariantProductBasisBlock`. (not Equiva<le>nt! it's equiva<ria>nt!)
    // `mace.modules.blocks.EquivariantProductBasisBlock` has
    // - `self.linear`: `mace.modules.wrapper_ops.Linear` which I've ported as `calculate_product_common`.

    // corresponds to the reference implementation's EquivariantProductBasisBlock's result.

    // Eq. (12) in the paper
    let e_result = runtime.with_eager_session(engine, |s| {
        // W_(k L, ~k) in the paper
        // product.linear_weight

        let weight = s.reshape(&layer.product_linear_weight, [num_k, num_k])?;

        let a = s.scale_real(&e_node_feats, 1.0 / (num_k as f64).sqrt())?; // [num_k, num_i]

        // The first term of the RHS of Eq. (12) in the paper
        let result = s.einsum(&[&weight, &a], "Kk,ki->Ki")?; // [num_k, num_i]

        s.add(&result, e_sc)
    })?;

    Ok(e_result)
}

#[allow(clippy::too_many_arguments)] // TODO
fn calculate_sc(
    e_node_feats: &EagerTensor,
    e_node_attrs: &EagerTensor,
    layer: &Layer,
    model: &Model,
    engine: &mut CpuEngine,
    num_k: usize,
    runtime: &Arc<EagerRuntime>,
) -> Result<EagerTensor, Box<dyn Error>> {
    // `sc` is the result tensor of `self.skip_tp`.
    // `self.skip_tp` is an instance of `mace.modules.wrapper_ops.FullyConnectedTensorProduct`.
    // `mace.modules.wrapper_ops.FullyConnectedTensorProduct` is an wrapper around `e3nn.o3.FullyConnectedTensorProduct`
    // (e3nn/o3/_tensor_product/_sub.py).
    // `e3nn.o3.FullyConnectedTensorProduct` is a subclass of `e3nn.o3.TensorProduct`

    // The capital indices L and M are present in the paper
    // but they are missing in my code ?

    // STUDY
    // {
    //     e_node_attrs
    //         .tensor_read()
    //         .as_tensor()
    //         .unwrap()
    //         .print()
    //         .unwrap();
    // }
    // My earlier comment:
    // > Maybe the paper omits the "z_i" index for "h", because it already has "i" index.
    //
    // Remember e_node_attrs ([num_z, num_i]) is the one hot atomic number representation.
    // Probably it's here to "bridge" skip_tp_weight (W, which has 'z_i' index in the paper)
    // and node_feats (h, which has 'i' index in the paper).

    // The second term of the right hand side of Eq. (12) in the paper
    let x = runtime.with_eager_session(engine, |session| {
        let weight = &layer.skip_tp_weight; // [num_k*num_z*num_k]
        let weight = &session.reshape(weight, [num_k, model.num_z, num_k])?; // [num_k, num_z, num_k]
        let weight = &session.scale_real(weight, 1.0 / ((model.num_z * num_k) as f64).sqrt())?; // [num_k, num_z, num_k]

        session.einsum(&[e_node_feats, e_node_attrs, weight], "ki,zi,Kzk->Ki")
    })?; // [num_k, num_i]
    Ok(x)
}

#[allow(clippy::too_many_arguments)] // TODO
fn calculate_interaction(
    e_node_feats: &EagerTensor,
    engine: &mut CpuEngine,
    e_edge_feats: &EagerTensor,
    num_e: usize,
    e_edge_attrs: &EagerTensor,
    num_i: usize,
    layer: &Layer,
    num_k: usize,
    edge_index_origin: &Tensor,
    edge_index_target: &Tensor,
    runtime: &Arc<EagerRuntime>,
) -> Result<EagerTensor, Box<dyn Error>> {
    // In the reference implementation (pytorch mace),
    // `interaction` (an item of `self.interactions`) is an instance of `RealAgnosticResidualInteractionBlock`,
    // which is defined in mace/modules/blocks.py.

    // o3.Linear again
    // update node_feats

    let e_node_feats = runtime.with_eager_session(engine, |s| {
        let weight = s.reshape(&layer.linear_up_weight, [num_k, num_k])?;

        let a = s.scale_real(e_node_feats, 1.0 / (num_k as f64).sqrt())?; // [num_k, num_i]

        s.einsum(&[&weight, &a], "Kk,ki->Ki") // [num_k, num_i]
    })?;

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

    let num_0 = layer
        .conv_tp_weights_layer0_weight
        .tensor_read()
        .as_tensor()
        .unwrap()
        .shape()[1]; // = num_n
    let num_1 = layer
        .conv_tp_weights_layer1_weight
        .tensor_read()
        .as_tensor()
        .unwrap()
        .shape()[1];
    let num_2 = layer
        .conv_tp_weights_layer2_weight
        .tensor_read()
        .as_tensor()
        .unwrap()
        .shape()[1];
    let num_3 = layer
        .conv_tp_weights_layer3_weight
        .tensor_read()
        .as_tensor()
        .unwrap()
        .shape()[1]; // = num_k * 4

    // Corresponds to the reference implementation's (Python e3nn's)
    // `/ (self.h_in * self.var_in)**0.5`
    let e_w0 = runtime.with_eager_session(engine, |session| {
        session.scale_real(
            &layer.conv_tp_weights_layer0_weight,
            1.0f64 / (num_0 as f64).sqrt(),
        )
    })?;
    let e_w1 = runtime.with_eager_session(engine, |session| {
        session.scale_real(
            &layer.conv_tp_weights_layer1_weight,
            1.0f64 / (num_1 as f64).sqrt(),
        )
    })?;
    let e_w2 = runtime.with_eager_session(engine, |session| {
        session.scale_real(
            &layer.conv_tp_weights_layer2_weight,
            1.0f64 / (num_2 as f64).sqrt(),
        )
    })?;
    let e_w3 = runtime.with_eager_session(engine, |session| {
        session.scale_real(
            &layer.conv_tp_weights_layer3_weight,
            1.0f64 / (num_3 as f64).sqrt(),
        )
    })?;

    // ==== 2026-12-04 ====

    let e_tp_weights = runtime.with_eager_session(engine, |s| {
        let x = s.einsum(&[&e_w0, e_edge_feats], "βn,ne->βe")?;
        let x = s.silu(&x)?;
        let x = s.scale_real(&x, MAGIC_1679)?;
        let x = s.einsum(&[&e_w1, &x], "βα,αe->βe")?;
        let x = s.silu(&x)?;
        let x = s.scale_real(&x, MAGIC_1679)?;
        let x = s.einsum(&[&e_w2, &x], "βα,αe->βe")?;
        let x = s.silu(&x)?;
        let x = s.scale_real(&x, MAGIC_1679)?;
        s.einsum(&[&e_w3, &x], "βα,αe->βe") // [num_k * 4, num_e]; R in the paper
    })?;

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

    /*
    // `node_feats[edge_index[0]]`
    let x = {
        // TODO: This is not elegant; Can I use tenferro slice and gather instead?
        let mut colmaj = Vec::new();

        for i in edge_index_origin.as_slice::<i32>()? {
            // The "slice" in the above line (Rust slice) and
            // the "slice" in the below line (tenferro slice operation) are different concepts.
            let b = node_feats.slice(
                SliceConfig {
                    starts: vec![0, *i as usize],
                    limits: vec![num_k, (*i as usize) + 1],
                    strides: vec![1, 1],
                },
                engine,
            )?; // [num_k, 1]

            colmaj.extend_from_slice(b.as_slice::<f64>()?);
        }

        Tensor::from_vec_col_major(vec![num_k, num_e], colmaj)?
    };
    // edge_index_origin [num_e] -> returns i
    // node_feats [num_k, num_i]
    //
    // x[k, e] = node_feats[k, edge_index_origin[e]]

    print!(
        "\x1b[91medge_index_origin\n{}\x1b[39m",
        edge_index_origin.format()?
    );
    print!("\x1b[91mnode_feats\n{}\x1b[39m", node_feats.format()?);
    print!("\x1b[91mx\n{}\x1b[39m", x.format()?);

    */
    let e_mji = runtime.with_eager_session(engine, |s| {
        let edge_index_origin = s.constant_from(edge_index_origin.duplicate()?)?;

        let x = s.gather(
            // node_feats: 'operand' in the XLA documentation
            &e_node_feats,
            &edge_index_origin, // 'start_indices'
            GatherConfig {
                offset_dims: vec![0],
                collapsed_slice_dims: vec![1],
                start_index_map: vec![1],
                index_vector_dim: 1,
                slice_sizes: vec![num_k, 1], // 'slice_sizes'
            },
        )?;
        // Okay
        // The `indices` (`edge_index_origin` here) is a
        // 1 (index_vector_dim) dimensional tensor.
        // Each content in `indices` is the index to
        // a column (i.e., 1st index (0-based), collapsed_slice_dims).
        // of `self` (`node_feats` here).
        // Then for each content slice `self` accordingly with size `slice_sizes`.
        //
        // I haven't fully understood the API of CoreOps::gather
        // but anyways I get the correct tensor (TODO)

        // About the docs.rs of `CoreOps::gather`, where is "the gather test"?
        //
        // https://docs.pytorch.org/docs/2.14/generated/torch.gather.html
        // https://openxla.org/xla/operation_semantics#gather
        // https://openxla.org/stablehlo/spec#gather

        // print!("\x1b[92mx_\n{}\x1b[39m", x_.format()?);

        // put `print(self._compiled_main_left_right.code) in `forward`

        // ==== 2026-12-09 ====

        // ==== 2026-12-10 ====

        let mji = {
            let x1 = x;
            let x2 = e_edge_attrs; // called "y" in Python e3nn source; Y in the paper
            let w = e_tp_weights; // called "real_weight" in Python e3nn source

            // ~~~~ slices of x2 ~~~~

            let a0 = s.slice(
                x2,
                SliceConfig {
                    starts: vec![0, 0],
                    limits: vec![1, num_e],
                    strides: vec![1, 1],
                },
            )?;
            let a0_ = s.reshape(&a0, [1, num_e])?;

            let a1 = s.slice(
                x2,
                SliceConfig {
                    starts: vec![1, 0],
                    limits: vec![4, num_e],
                    strides: vec![1, 1],
                },
            )?;
            let a1_ = s.reshape(&a1, [3, num_e])?;

            let a2 = s.slice(
                x2,
                SliceConfig {
                    starts: vec![4, 0],
                    limits: vec![9, num_e],
                    strides: vec![1, 1],
                },
            )?;
            let a2_ = s.reshape(&a2, [5, num_e])?;

            let a3 = s.slice(
                x2,
                SliceConfig {
                    starts: vec![9, 0],
                    limits: vec![16, num_e],
                    strides: vec![1, 1],
                },
            )?;
            let a3_ = s.reshape(&a3, [7, num_e])?;

            // ~~~~ slices of w ~~~~

            let b0 = s.slice(
                &w,
                SliceConfig {
                    starts: vec![0, 0],
                    limits: vec![num_k, num_e],
                    strides: vec![1, 1],
                },
            )?;
            let b0_ = s.reshape(&b0, [num_k, num_e])?;

            let b1 = s.slice(
                &w,
                SliceConfig {
                    starts: vec![num_k, 0],
                    limits: vec![num_k * 2, num_e],
                    strides: vec![1, 1],
                },
            )?;
            let b1_ = s.reshape(&b1, [num_k, num_e])?;

            let b2 = s.slice(
                &w,
                SliceConfig {
                    starts: vec![num_k * 2, 0],
                    limits: vec![num_k * 3, num_e],
                    strides: vec![1, 1],
                },
            )?;
            let b2_ = s.reshape(&b2, [num_k, num_e])?;

            let b3 = s.slice(
                &w,
                SliceConfig {
                    starts: vec![num_k * 3, 0],
                    limits: vec![num_k * 4, num_e],
                    strides: vec![1, 1],
                },
            )?;
            let b3_ = s.reshape(&b3, [num_k, num_e])?;

            // ~~~~ einsums ~~~~

            let c0 = s.einsum(&[&x1, &b0_], "ke,ke->ke")?;
            let c0 = s.einsum(&[&c0, &a0_], "ke,me->mke")?;
            let c0 = s.reshape(&c0, [num_k, num_e])?;

            let c1 = s.einsum(&[&x1, &b1_], "ke,ke->ke")?;
            let c1 = s.einsum(&[&c1, &a1_], "ke,me->mke")?;
            let c1 = s.reshape(&c1, [num_k * 3, num_e])?;

            let c2 = s.einsum(&[&x1, &b2_], "ke,ke->ke")?;
            let c2 = s.einsum(&[&c2, &a2_], "ke,me->mke")?;
            let c2 = s.reshape(&c2, [num_k * 5, num_e])?;

            let c3 = s.einsum(&[&x1, &b3_], "ke,ke->ke")?;
            let c3 = s.einsum(&[&c3, &a3_], "ke,me->mke")?;
            let c3 = s.reshape(&c3, [num_k * 7, num_e])?;

            s.concatenate(&[&c0, &c1, &c2, &c3], 0) // [num_k * 16, num_e]
        };
        // Finally I have mji
        // ??? in the paper? The name `mji` implies it's Eq. (11)?
        //
        mji
    })?;

    // ==== 2026-11-11 ====

    // ---- Port `message` ----

    // (colmaj)
    // `message` [2048, num_i] is the return value of `mace.tools.scatter_sum`.
    // `scatter_sum` takes tensor arguments:
    //  - `src=mji` [2048, num_e(130)]
    //  - `index=edge_index[1]` [num_e(130)]
    //  - `dim=0`
    //  - `dim_size=node_feats.shape[0]`, which is num_i(12).

    // Perhaps this is the "message-passing"

    let e_message = runtime.with_eager_session(engine, |s| {
        /*
        let index = index.broadcast_in_dim(&[2048, num_e], &[1], engine)?; // [2048, num_e]
        println!("index");
        index.print()?;
        */

        let src = e_mji;

        /*
        let x = Tensor::zeros(DType::F64, vec![num_i, 2048])?;
        let x = x
        */
        /*
        // `scatter_sum` operation
        // consider Using `scatter` of tenferro TODO!
        let mut colmaj = Vec::new();
        for idx_config_atoms in 0..num_i {
            for idx_j in 0..(16 * num_k) {
                let mut value = 0.0;
                for (idx_edges, idx_config_atoms_) in
                    edge_index_target.as_slice::<i32>()?.iter().enumerate()
                {
                    if (*idx_config_atoms_ as usize) == idx_config_atoms {
                        value += src.get(&[idx_j, idx_edges])?;
                    }
                }
                colmaj.push(value);
            }
        }
        let message = Tensor::from_vec_col_major(vec![16 * num_k, num_i], colmaj)?;
        // success!
        // my triple for loops is not elegant though TODO
        // And it might cause issues for autodiff, which I may use for force calculation later.

        println!("edge_index_target");
        edge_index_target.print()?;

        println!("src");
        src.print()?;

        println!("message");
        message.print()?;
        */

        // scatter
        // docs.rs tenferro-runtime: What is the "`scatter` tests`?

        // edge_index_target [num_e] -> i
        // src [num_k * 16, num_e]
        // message [num_k * 16 (:= num_j), num_i]
        //
        // message[j, i] = ∑_e src[j, e] δ(edge_index_target[e], i)

        let edge_index_target = s.constant_from(edge_index_target.duplicate()?)?;

        let z = s.constant_from(Tensor::zeros(DType::F64, vec![num_k * 16, num_i])?)?;

        let message = s.scatter(
            &z,
            &edge_index_target,
            &src,
            ScatterConfig {
                update_window_dims: vec![0],
                inserted_window_dims: vec![1],
                scatter_dims_to_operand_dims: vec![1],
                index_vector_dim: 1,
            },
        )?;
        // Get the desired result by chance after some try-and-error!
        // TODO: understand the `CoreOps::scatter` API

        // In the reference implementation (mace-torch),
        // there is a step `truncate_ghosts`.
        // Just for now i don't implement it.
        // (I don't see any effect of `truncate_ghosts` in my
        // specific test case (CH3OCOOCH3 and mace-mp-0a-small model))

        // ---- Port `self.linear(message) / self.avg_num_neighbors` ----
        // Compiled graph on e3 again
        // a0 to a3: ϕ in the "Deep Dive" notebook

        let a0 = s.slice(
            &message,
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![num_k, num_i],
                strides: vec![1, 1],
            },
        )?;
        let a0 = s.reshape(&a0, [1, num_k, num_i])?;

        let a1 = s.slice(
            &message,
            SliceConfig {
                starts: vec![num_k, 0],
                limits: vec![num_k * 4, num_i],
                strides: vec![1, 1],
            },
        )?;
        let a1 = s.reshape(&a1, [3, num_k, num_i])?;

        let a2 = s.slice(
            &message,
            SliceConfig {
                starts: vec![num_k * 4, 0],
                limits: vec![num_k * 9, num_i],
                strides: vec![1, 1],
            },
        )?;
        let a2 = s.reshape(&a2, [5, num_k, num_i])?;

        let a3 = s.slice(
            &message,
            SliceConfig {
                starts: vec![num_k * 9, 0],
                limits: vec![num_k * 16, num_i],
                strides: vec![1, 1],
            },
        )?;
        let a3 = s.reshape(&a3, [7, num_k, num_i])?;

        // ~+~+~+~

        // b0 to b3: W_(k k~ η l) in the "Deep Dive" notebook

        let b0 = s.slice(
            &layer.interaction_linear_weight,
            SliceConfig {
                starts: vec![0],
                limits: vec![num_k * num_k],
                strides: vec![1],
            },
        )?;
        let b0 = s.reshape(&b0, [num_k, num_k])?;

        let b1 = s.slice(
            &layer.interaction_linear_weight,
            SliceConfig {
                starts: vec![num_k * num_k],
                limits: vec![num_k * num_k * 2],
                strides: vec![1],
            },
        )?;
        let b1 = s.reshape(&b1, [num_k, num_k])?;

        let b2 = s.slice(
            &layer.interaction_linear_weight,
            SliceConfig {
                starts: vec![num_k * num_k * 2],
                limits: vec![num_k * num_k * 3],
                strides: vec![1],
            },
        )?;
        let b2 = s.reshape(&b2, [num_k, num_k])?;

        let b3 = s.slice(
            &layer.interaction_linear_weight,
            SliceConfig {
                starts: vec![num_k * num_k * 3],
                limits: vec![num_k * num_k * 4],
                strides: vec![1],
            },
        )?;
        let b3 = s.reshape(&b3, [num_k, num_k])?;

        // =-=-=-=-=-=-=

        let a0 = s.scale_real(&a0, 1.0 / (num_k as f64).sqrt())?; // [1, num_k, num_i]
        let a1 = s.scale_real(&a1, 1.0 / (num_k as f64).sqrt())?; // [3, num_k, num_i]
        let a2 = s.scale_real(&a2, 1.0 / (num_k as f64).sqrt())?; // [5, num_k, num_i]
        let a3 = s.scale_real(&a3, 1.0 / (num_k as f64).sqrt())?; // [7, num_k, num_i]

        // =-=-=-=-=-=-=

        // a is "lαc" [num_l, 128, num_i] (in COLMAJ) (num_l is 1, 3, 5, 7 for a0, ..., a3)
        // b is "αβ" [128, 128]
        // ```pseudo-pytorch-python
        // x = tensordot(a0, b0, ([1], [0]), None, ) # As if "cαl,αβ->clβ" (in rowmaj)
        // x = torch.permute(x, [0, 2, 1]) # As if "clβ->cβl" (in rowmaj)
        // ```

        // But I'm computing in colmaj!
        let x0 = s.einsum(&[&b0, &a0], "Kk,mki->mKi")?; // [1, num_k, num_i]
        let x1 = s.einsum(&[&b1, &a1], "Kk,mki->mKi")?; // [3, num_k, num_i]
        let x2 = s.einsum(&[&b2, &a2], "Kk,mki->mKi")?; // [5, num_k, num_i]
        let x3 = s.einsum(&[&b3, &a3], "Kk,mki->mKi")?; // [7, num_k, num_i]

        // TODO: By the way, where is η?

        let y = s.concatenate(&[&x0, &x1, &x2, &x3], 0)?;

        s.div(&y, &layer.avg_num_neighbors) // [16, num_k, num_i]
    })?;

    /*
    // Why not reshape!
    let result = message.reshape(&[16, 128, num_i], engine)?;
    // Because it's wrong TODO
    */

    Ok(e_message)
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

/*
- <https://github.com/ACEsuit/mace>
- "the 'Deep Dive' notebook" <https://colab.research.google.com/drive/1AlfjQETV_jZ0JQnV5M3FGwAM2SGCl2aU> (<https://github.com/imagdau/Tutorials>)
- “the paper”: <https://proceedings.neurips.cc/paper_files/paper/2022/file/4a36c3c51af11ed9f34615b81edb5bbc-Paper-Conference.pdf> (arXiv version https://arxiv.org/abs/2206.07697)
- <https://github.com/e3nn/e3nn>
*/

#[cfg(test)]
mod test {
    use super::*;

    use std::iter::zip;
    use std::path::Path;

    use antiferro_safetensors::load_safetensors_permuted;

    use crate::xyz::read_xyz_file;

    // Verify the evaluation results of my engine with that of mace-torch, the reference
    // implementation.
    #[test]
    fn test() {
        let path = Path::new("oracle");
        if !path.try_exists().unwrap() {
            // If directory `oracle` doesn’t exist, don’t run the test.
            // To run the test, first generate the test oracle with `oracle.py`.
            return;
        }

        let mut tensors = load_safetensors_permuted(&path.join("mp-small.safetensors")).unwrap();
        let mut molecules = read_xyz_file(&path.join("mp-small.xyz")).unwrap();

        let runtime = EagerRuntime::new().unwrap();
        let model = Model::new(&mut tensors, &runtime).unwrap();
        let mut engine = CpuEngine::serial();
        for molecule in molecules.iter_mut() {
            evaluate(&mut *molecule, &runtime, &model, &mut engine).unwrap();

            // ase, the package that mace-torch uses to write .xyz, writes properties with 8 digits
            // after the decimal point.
            let epsilon = 1e-8;

            let my_energy: f64 = molecule.get_value("MACE_energy").unwrap().parse().unwrap();
            let oracle_energy: f64 = molecule.get_value("energy").unwrap().parse().unwrap();
            assert!(
                (my_energy - oracle_energy).abs() < epsilon,
                "{my_energy} {oracle_energy}"
            );

            let Property::Real(my_forces) = molecule.get_property("MACE_forces").unwrap() else {
                panic!()
            };
            let Property::Real(oracle_forces) = molecule.get_property("forces").unwrap() else {
                panic!()
            };
            for (my_force, oracle_force) in zip(my_forces, oracle_forces) {
                assert!(
                    (my_force - oracle_force).abs() < epsilon,
                    "{my_force} {oracle_force}"
                );
            }
        }
    }
}
