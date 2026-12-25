use std::collections::HashMap;
use std::error::Error;
use std::iter::zip;
use std::sync::Arc;

use antiferro_pretty::Pretty;
use tenferro_ad::{EagerRuntime, EagerTensor};
use tenferro_cpu::CpuEngine;
use tenferro_einsum::EagerEinsumOps;
use tenferro_runtime::{CoreOps, GatherConfig, ScatterConfig, SliceConfig, Tensor};
use tenferro_tensor::DType;

use crate::model::{Layer, Model};
use crate::xyz::{Molecule, Property};

// A Monte-Carlo approximate value of the second moment of silu(z) for random variable z which is
// sampled from the normal distribution.
//
// Refer to: https://github.com/e3nn/e3nn/blob/main/e3nn/math/_normalize_activation.py
//
// ```py
// import torch
// from torch.nn.functional import silu
// generator = torch.Generator().manual_seed(0)
// z = torch.randn(1_000_000, generator=generator, dtype=torch.float64)
// silu(z).pow(2).mean().pow(-0.5).item()
// ```
const SILU_NORMALIZATION: f64 = 1.679_176_792_398_941_8;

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

struct Embedding {
    positions: EagerTensor,
    to_z: EagerTensor,
    edge_index_origin: EagerTensor,
    edge_index_target: EagerTensor,
    edge_attrs: EagerTensor,
    edge_feats: EagerTensor,

    num_i: usize,
    num_e: usize,
}
impl Embedding {
    fn new(
        molecule: &Molecule,
        runtime: &Arc<EagerRuntime>,
        model: &Model,
        engine: &mut CpuEngine,
    ) -> Result<Self, Box<dyn Error>> {
        let num_i = molecule.num_atoms; // N_atoms in the paper

        let positions = {
            let property = molecule
                .get_property("pos")
                .ok_or("property `pos` is missing")?;

            let pos = match property {
                Property::Real(pos) => pos,
                _ => return Err("property `pos` isn’t `Property::Real`".into()),
            };

            let positions = Tensor::from_vec_col_major(vec![3, num_i], pos.clone())?;
            runtime.variable_from(positions)? // [3, num_i] // r_i (not r_ij) in the paper
        };

        // Note the number z is not exactly the usual atomic number Z.
        // It's just an Id to a atom species
        // so if, helium is not supported by the model,
        // z=0 is hydrogen and z=1 is lithium (not helium) etc..
        // Actually, the order is also not guaranteed (larger z might not mean larger Z)
        let to_z = {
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
            for (element_symbol, atomic_number) in zip(element_symbols, 1..) {
                element_symbol_to_atomic_number
                    .insert(String::from(element_symbol), atomic_number as i64);
            }

            let atomic_number_to_z: HashMap<i64, i64> = model
                .atomic_numbers
                .iter()?
                .enumerate()
                .map(|(z, atomic_number)| (*atomic_number, z as i64))
                .collect();

            let property = molecule
                .get_property("species")
                .ok_or("property `species` is missing")?;

            let species = match property {
                Property::String(species) => species,
                _ => return Err("property `species` isn’t `Property::String`".into()),
            };

            let mut colmaj = Vec::new();
            for element in species.iter() {
                let atomic_number = element_symbol_to_atomic_number
                    .get(element)
                    .ok_or(format!("the engine doesn’t recognize element {element:?}"))?;

                let z = atomic_number_to_z.get(atomic_number).ok_or(format!(
                    "the model doesn’t support element {element:?} (atomic number {atomic_number})"
                ))?;
                colmaj.push(*z);
            }
            let to_z = Tensor::from_vec_col_major(vec![molecule.num_atoms], colmaj)?;
            runtime.constant_from(to_z)? // [num_i] // Each element points to index z.
        };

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
        //
        // TODO: xyz files have pbc (periodic boundary condition)
        //
        // In reference implementation (mace-torch),
        // `edge_index` doesn't carry `position`'s grad graph,
        // while `lengths` and `vectors` do.
        let (edge_index_origin, edge_index_target, num_e) = {
            let mut edge_index_origin_colmaj = Vec::new();
            let mut edge_index_target_colmaj = Vec::new();
            let mut num_e = 0;

            let positions = positions.tensor_read().as_tensor().unwrap();

            for index1 in 0..num_i {
                for index2 in 0..num_i {
                    if index1 == index2 {
                        continue;
                    };

                    let position1 = positions.slice(
                        SliceConfig {
                            starts: vec![0, index1],
                            limits: vec![3, index1 + 1],
                            strides: vec![1, 1],
                        },
                        engine,
                    )?;
                    let position2 = positions.slice(
                        SliceConfig {
                            starts: vec![0, index2],
                            limits: vec![3, index2 + 1],
                            strides: vec![1, 1],
                        },
                        engine,
                    )?;

                    let r_vec = position2.sub(&position1, engine)?;
                    let r = r_vec.reduce_sum_squares(None, engine)?;
                    let r = r.sqrt(engine)?;
                    let r: f64 = *r.get(&[])?;

                    if r > model.r_max {
                        continue;
                    }

                    edge_index_origin_colmaj.push(index1 as i32);
                    edge_index_target_colmaj.push(index2 as i32);
                    num_e += 1;
                }
            }

            let edge_index_origin =
                Tensor::from_vec_col_major(vec![num_e], edge_index_origin_colmaj)?;
            let edge_index_origin = runtime.constant_from(edge_index_origin)?;

            let edge_index_target =
                Tensor::from_vec_col_major(vec![num_e], edge_index_target_colmaj)?;
            let edge_index_target = runtime.constant_from(edge_index_target)?;

            (
                edge_index_origin, // [num_e] // Each element points to index i.
                edge_index_target, // [num_e] // Each element points to index i.
                num_e,             // N_edges in the paper
            )
        };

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
                &edge_index_origin,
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
                &edge_index_target,
                GatherConfig {
                    offset_dims: vec![0],
                    collapsed_slice_dims: vec![1],
                    start_index_map: vec![1],
                    index_vector_dim: 1,
                    slice_sizes: vec![3, 1],
                },
            )?;

            s.sub(&e_position_target, &e_position_origin)
        })?; // Vector r_ij (not r_i) in the paper

        let e_lengths = runtime.with_eager_session(engine, |s| {
            let a = s.reduce_sum_squares(&e_vectors, Some(&[0]))?;
            s.sqrt(&a)
        })?; // [num_e] // Scalar r_ij (not r_i) in the paper

        let edge_attrs = runtime.with_eager_session(engine, |s| {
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

            let y00 = Tensor::ones(DType::F64, vec![1, num_e])?;
            let e_y00 = s.constant_from(y00.duplicate()?)?;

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

            s.concatenate(
                &[
                    &e_y00, &y10, &y11, &y12, &y20, &y21, &y22, &y23, &y24, &y30, &y31, &y32, &y33,
                    &y34, &y35, &y36,
                ],
                0,
            )
        })?; // [16, num_e] // Y in the paper

        // Probably ref. [29] in the paper; I haven't read it yet though.
        let edge_feats = runtime.with_eager_session(engine, |s| {
            let arange_y = Tensor::from_vec_col_major(
                vec![model.num_n, 1],
                (1..(model.num_n as i32 + 1)).map(f64::from).collect(),
            )?;
            let e_arange_y = s.constant_from(arange_y.duplicate()?)?;
            let e_arange_y = s.scale_real(&e_arange_y, std::f64::consts::PI / model.r_max)?; // [num_n, 1]

            let e_one = s.constant_from(Tensor::from_vec_col_major(vec![], vec![1.0])?)?; // []
            let e_p0 = s.constant_from(Tensor::from_vec_col_major(vec![], vec![model.p])?)?; // []
            let e_p1 = s.constant_from(Tensor::from_vec_col_major(vec![], vec![model.p + 1.0])?)?; // []
            let e_p2 = s.constant_from(Tensor::from_vec_col_major(vec![], vec![model.p + 2.0])?)?; // []

            let radial = {
                let a = s.mul(&e_arange_y, &e_lengths)?; // [num_n, num_e]

                let a = s.sin(&a)?;
                let a = s.div(&a, &e_lengths)?;

                s.scale_real(&a, (2.0 / model.r_max).sqrt())?
            }; // [num_n, num_e]

            let fcut = {
                // TODO: In mace-torch, there is `x < r_max`.

                let a = s.scale_real(&e_lengths, 1.0 / model.r_max)?; // r / r_max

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
        })?; // [num_n, num_e] // j (not subscript j) in the notebook

        Ok(Self {
            positions,
            to_z,
            edge_index_origin,
            edge_index_target,
            edge_attrs,
            edge_feats,

            num_i,
            num_e,
        })
    }
}

fn evaluate(
    molecule: &mut Molecule,
    runtime: &Arc<EagerRuntime>,
    model: &Model,
    engine: &mut CpuEngine,
) -> Result<(), Box<dyn Error>> {
    let embedding = Embedding::new(molecule, runtime, model, engine)?;

    // ---- Port `node_e0` ----

    // `ScaleShiftMACE` is decended from `MACE`.
    // `self.atomic_energies_fn` is assigned a value `AtomicEnergiesBlock(atomic_energies)` in `MACE.__init__`.
    // `atomic_energies` is inside the .model. It's named `atomic_energies_fn.atomic_energies`.
    // `AtomicEnergiesBlock` is defined in `mace/modules/blocks.py`.
    // The configuration I'm testing now (CH3OCOOCH3) gives a zero-vector with shape [num_i] for `node_heads`,
    // thus the subscripting with `[num_atoms_arange, node_heads]` has no real effect
    // (actually a colvec becomes a rowvec in PyTorch).

    // e_node_e0[i] = model.atomic_energies[to_z[i]]
    let e_node_e0 = runtime.with_eager_session(engine, |session| {
        let atomic_energies = &model.atomic_energies; // [num_z]

        session.gather(
            atomic_energies,
            &embedding.to_z,
            GatherConfig {
                offset_dims: vec![],
                collapsed_slice_dims: vec![0],
                start_index_map: vec![0],
                index_vector_dim: 1,
                slice_sizes: vec![1],
            },
        ) // [num_i]
    })?;

    // ---- Port `e0` ----

    // `scatter_sum` is defined in `mace/tools/scatter`.

    let e_e0 = runtime.with_eager_session(engine, |s| s.einsum(&[&e_node_e0], "i->"))?; // []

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
    //    then run `uv pip install --force-reinstall "e3nn @ file://path/to/e3nn-0.4.4" && uv run mace_eval_configs ...`.
    //    What I changed in the local copy applies!
    // 5. Repeat until I understand and port into my rust code what e3nn does.

    // The tensor calculation of `Linear` seems to be "compiled" (graphed) by _codegen_linear.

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

    // ==== 2026-11-29 ====

    // e_node_feats[k, i] = weight[k, to_z[i]]
    let mut e_node_feats = runtime.with_eager_session(engine, |session| {
        let weight = &model.node_embedding_linear_weight; // [num_k*num_z]
        let weight = &session.reshape(weight, [model.num_k, model.num_z])?; // [num_k, num_z]
        let weight = &session.scale_real(weight, 1.0 / (model.num_z as f64).sqrt())?; // [num_k, num_z]

        session.gather(
            weight,
            &embedding.to_z,
            GatherConfig {
                offset_dims: vec![0],
                collapsed_slice_dims: vec![1],
                start_index_map: vec![1],
                index_vector_dim: 1,
                slice_sizes: vec![model.num_k, 1],
            },
        )
    })?; // [num_k, num_i]

    // ---- Port 'Interaction' and 'Product' ----
    // Eq. (12) in the paper

    let mut node_feats_list = Vec::new();

    // let mut e_node_feats_ = e_node_feats;

    for layer in model.layers.iter() {
        // The second term of the RHS of Eq. (12) in the paper
        let e_sc = calculate_sc(&e_node_feats, layer, model, engine, runtime, &embedding)?;
        // 2nd layer OK (medium)

        /*
        e_sc
            .tensor_read()
            .as_tensor()
            .unwrap()
            .print()
            .unwrap();
        */
        // TODO (medium) -> zero-filling
        //
        // In mace-torch, the shape of e_sc is
        // - [num_i, num_k]     (colmaj) dense tensor                                      for MACE-MP-0a small model
        // - [num_i, num_k * 4] (colmaj) tensor with [:, 0:num_k] dense and the rest zeros for MACE-MP-0a medium model
        // - [num_i, num_k * 9] (colmaj) tensor with [:, 0:num_k] dense and the rest zeros for MACE-MP-0a large model
        //
        // Perhaps this is the capital L and M indices.
        // In general, [num_i, num_k * num_a], num_a = 1^2, 2^2, 3^2

        let e_node_feats_ =
            calculate_interaction(&e_node_feats, engine, &embedding, layer, runtime, model)?; // A in the paper

        /*
        e_node_feats_
            .tensor_read()
            .as_tensor()
            .unwrap()
            .print()
            .unwrap();
        */

        e_node_feats = calculate_product(
            &e_node_feats_,
            engine,
            &e_sc,
            layer,
            runtime,
            &embedding,
            model,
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

            let x = a.silu(engine)?.scale_real(SILU_NORMALIZATION, engine)?;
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
        let x = Tensor::zeros(DType::F64, vec![embedding.num_i])?;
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

        s.scale_real(&tensordot, 1.0 / (model.num_k as f64).sqrt()) // [num_i]; E^(1) in the paper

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

            let result = s.scale_real(&tensordot, 1.0 / (model.num_k as f64).sqrt())?; // [16, num_i]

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
            let x = s.scale_real(&x, SILU_NORMALIZATION)?;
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
            let node_es =
                runtime.with_eager_session(engine, |s| s.reshape(node_es, [embedding.num_i, 1]))?;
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

        let grad = embedding.positions.grad(); // result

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
    engine: &mut CpuEngine,
    e_sc: &EagerTensor,
    layer: &Layer,
    runtime: &Arc<EagerRuntime>,
    embedding: &Embedding,
    model: &Model,
) -> tenferro_ad::Result<EagerTensor> {
    runtime.with_eager_session(engine, |session| {
        // ---- port self.symmetric_contractions ----

        // - mace/modules/models.py (ScaleShiftMACE)
        // `self.symmetric_contractions` is an instance of `mace.modules.wrapper_ops.SymmetricContractionWrapper`.
        // It is a wrapper aronud `mace.modules.symmetric_contraction.SymmetricContraction`.

        // ==== 2026-12-14 ====

        // < I'm reading mace/modules/symmetric_contraction.py. >
        // `SymmetricContraction` has `self.contractions`, which is a list of the instances of `Contraction`.
        //

        // Eq. (10) and (11), and Algorithm 1 in the paper

        // < I'm reading mace/modules/symmetric_contraction.py, class definition of `Contraction` >
        // `self.graph_opt_main`: I can obtain the graph network pseudo code by `print(self.graph_opt_main.code)`, as usual.
        // `self.U_tensors(nu)` (in mace-torch) is equivalent to `&model[format!("products.{products_i}.symmetric_contractions.contractions.0.U_matrix_{nu}")]`.
        // The "pseudocode" actually works as a valid python somehow.

        // products.0 contractions.0.U_matrix_3 [23, 16, 16, 16   ]
        // products.0 contractions.0.U_matrix_2 [ 4, 16, 16       ]
        // products.0 contractions.0.U_matrix_1 [ 1, 16           ]
        //
        // products.0 contractions.1.U_matrix_3 [51, 16, 16, 16, 3]
        // products.0 contractions.1.U_matrix_2 [ 6, 16, 16,     3]
        // products.0 contractions.1.U_matrix_1 [ 1, 16,         3]
        //
        // products.1 contractions.0.U_matrix_3 [23, 16, 16, 16   ]
        // products.1 contractions.0.U_matrix_2 [ 4, 16, 16       ]
        // products.1 contractions.0.U_matrix_1 [ 1, 16           ]

        // products.0 contractions.0.weights_max [128, 23, 89]
        // products.0 contractions.0.weights.0   [128,  4, 89]
        // products.0 contractions.0.weights.1   [128,  1, 89]
        //
        // products.0 contractions.1.weights_max [128, 51, 89]
        // products.0 contractions.1.weights.0   [128,  6, 89]
        // products.0 contractions.1.weights.1   [128,  1, 89]
        //
        // products.0 contractions.0.weights_max [128, 23, 89]
        // products.0 contractions.0.weights.0   [128,  4, 89]
        // products.0 contractions.0.weights.1   [128,  1, 89]

        // The ν=3 term in the paper
        let weight = &layer.symmetric_contractions_contractions_0_weights_max; // [num_k, 23, num_z]
        let weight = &session.gather(
            weight,
            &embedding.to_z,
            GatherConfig {
                offset_dims: vec![0, 1],
                collapsed_slice_dims: vec![2],
                start_index_map: vec![2],
                index_vector_dim: 1,
                slice_sizes: vec![model.num_k, 23, 1],
            },
        )?; // [num_k, 23, num_i]
        let u_matrix = &layer.symmetric_contractions_contractions_0_u_matrix_3; // [23, 16, 16, 16]
        let out = session.einsum(&[weight, u_matrix], "kηi,ηαβγ->αβγki")?; // [16, 16, 16, num_k, num_i]
        let out = session.einsum(&[e_node_feats, &out], "αki,αβγki->βγki")?; // [16, 16, num_k, num_i]

        // The ν=2 term in the paper
        let weight = &layer.symmetric_contractions_contractions_0_weights_0; // [num_k, 4, num_z]
        let weight = &session.gather(
            weight,
            &embedding.to_z,
            GatherConfig {
                offset_dims: vec![0, 1],
                collapsed_slice_dims: vec![2],
                start_index_map: vec![2],
                index_vector_dim: 1,
                slice_sizes: vec![model.num_k, 4, 1],
            },
        )?; // [num_k, 4, num_i]
        let u_matrix = &layer.symmetric_contractions_contractions_0_u_matrix_2; // [4, 16, 16]
        let c_tensor = session.einsum(&[weight, u_matrix], "kηi,ηαβ->αβki")?; // [16, 16, num_k, num_i]
        let out = session.add(&out, &c_tensor)?; // [16, 16, num_k, num_i]
        let out = session.einsum(&[e_node_feats, &out], "αki,αβki->βki")?; // [16, num_k, num_i]

        // The ν=1 term in the paper
        let weight = &layer.symmetric_contractions_contractions_0_weights_1; // [num_k, 1, num_z]
        let weight = &session.gather(
            weight,
            &embedding.to_z,
            GatherConfig {
                offset_dims: vec![0, 1],
                collapsed_slice_dims: vec![2],
                start_index_map: vec![2],
                index_vector_dim: 1,
                slice_sizes: vec![model.num_k, 1, 1],
            },
        )?; // [num_k, 1, num_i]
        let u_matrix = &layer.symmetric_contractions_contractions_0_u_matrix_1; // [1, 16]
        let c_tensor = session.einsum(&[weight, u_matrix], "kηi,ηα->αki")?; // [16, num_k, num_i]
        let out = session.add(&out, &c_tensor)?; // [16, num_k, num_i]
        let out1 = session.einsum(&[e_node_feats, &out], "αki,αki->ki")?; // [num_k, num_i]
        // OK (medium)

        // e_node_feats.tensor_read().as_tensor().unwrap().print().unwrap();
        // std::process::exit(1);

        let e_node_feats = if layer
            .symmetric_contractions_contractions_1_weights_max
            .is_some()
        {
            // The ν=3 term in the paper
            let weight = &layer
                .symmetric_contractions_contractions_1_weights_max
                .as_ref()
                .unwrap(); // [num_k, 51, num_z]
            let weight = &session.gather(
                weight,
                &embedding.to_z,
                GatherConfig {
                    offset_dims: vec![0, 1],
                    collapsed_slice_dims: vec![2],
                    start_index_map: vec![2],
                    index_vector_dim: 1,
                    slice_sizes: vec![model.num_k, 51, 1],
                },
            )?; // [num_k, 51, num_i]
            let u_matrix = &layer
                .symmetric_contractions_contractions_1_u_matrix_3
                .as_ref()
                .unwrap(); // [51, 16, 16, 16, 3]
            let out = session.einsum(&[weight, u_matrix], "kηi,ηαβγm->αβγmki")?; // [16, 16, 16, 3, num_k, num_i]
            let out = session.einsum(&[e_node_feats, &out], "αki,αβγmki->βγmki")?; // [16, 16, 3, num_k, num_i]

            // The ν=2 term in the paper
            let weight = &layer
                .symmetric_contractions_contractions_1_weights_0
                .as_ref()
                .unwrap(); // [num_k, 6, num_z]
            let weight = &session.gather(
                weight,
                &embedding.to_z,
                GatherConfig {
                    offset_dims: vec![0, 1],
                    collapsed_slice_dims: vec![2],
                    start_index_map: vec![2],
                    index_vector_dim: 1,
                    slice_sizes: vec![model.num_k, 6, 1],
                },
            )?; // [num_k, 6, num_i]
            let u_matrix = &layer
                .symmetric_contractions_contractions_1_u_matrix_2
                .as_ref()
                .unwrap(); // [6, 16, 16, 3]
            let c_tensor = session.einsum(&[weight, u_matrix], "kηi,ηαβm->αβmki")?; // [16, 16, 3, num_k, num_i]
            let out = session.add(&out, &c_tensor)?; // [16, 16, 3, num_k, num_i]
            let out = session.einsum(&[e_node_feats, &out], "αki,αβmki->βmki")?; // [16, 3, num_k, num_i]

            // The ν=1 term in the paper
            let weight = &layer
                .symmetric_contractions_contractions_1_weights_1
                .as_ref()
                .unwrap(); // [num_k, 1, num_z]
            let weight = &session.gather(
                weight,
                &embedding.to_z,
                GatherConfig {
                    offset_dims: vec![0, 1],
                    collapsed_slice_dims: vec![2],
                    start_index_map: vec![2],
                    index_vector_dim: 1,
                    slice_sizes: vec![model.num_k, 1, 1],
                },
            )?; // [num_k, 1, num_i]
            let u_matrix = &layer
                .symmetric_contractions_contractions_1_u_matrix_1
                .as_ref()
                .unwrap(); // [1, 16, 3]
            let c_tensor = session.einsum(&[weight, u_matrix], "kηi,ηαm->αmki")?; // [16, 3, num_k, num_i]
            let out = session.add(&out, &c_tensor)?; // [16, 3, num_k, num_i]
            let out = session.einsum(&[e_node_feats, &out], "αki,αmki->mki")?; // [3, num_k, num_i]
            let out3 = session.reshape(&out, [3 * model.num_k, embedding.num_i])?; // [3*num_k, num_i]

            session.concatenate(&[&out1, &out3], 0)? // [4*num_k, num_i]
        } else {
            out1 // [num_k, num_i]
        };

        // 23, 4, 1? => probably numbers of clebsch-gordan coefficients. TODO
        // 1 + 2*2 + 3*3 + 3*3 = 23
        // probably they're η_ν

        // ---- port self.linear ----

        // In the reference implementation (official mace-torch):
        // `product` is an item of `self.products`.
        // `self.products` is a `torch.nn.ModuleList`; containing only `prod`..code` is same
        // `prod` is an instance of `mace.modules.blocks.EquivariantProductBasisBlock`. (not Equiva<le>nt! it's equiva<ria>nt!)
        // `mace.modules.blocks.EquivariantProductBasisBlock` has

        // corresponds to the reference implementation's EquivariantProductBasisBlock's result.

        /*
        e_node_feats
            .tensor_read()
            .as_tensor()
            .unwrap()
            .print()
            .unwrap();
        e_sc.tensor_read().as_tensor().unwrap().print().unwrap();
        layer
            .product_linear_weight
            .tensor_read()
            .as_tensor()
            .unwrap()
            .print()
            .unwrap();
        e_sc.tensor_read().as_tensor().unwrap().print().unwrap();
        */

        if e_node_feats.shape()[0] == model.num_k {
            let weight = &layer.product_linear_weight; // [num_k*num_k]
            let weight = &session.reshape(weight, [model.num_k, model.num_k])?; // [num_k, num_k]
            let weight = &session.scale_real(weight, 1.0 / (model.num_k as f64).sqrt())?; // [num_k, num_k]

            // The first term of the right hand side of Eq. (12) in the paper
            let result = session.einsum(&[weight, &e_node_feats], "Kk,ki->Ki")?; // [num_k, num_i]

            session.add(&result, e_sc) // [num_k, num_i]
        } else if e_node_feats.shape()[0] == 4 * model.num_k {
            let weight = &layer.product_linear_weight; // [num_k*num_k*2]

            let weight1 = &session.slice(
                weight,
                SliceConfig {
                    starts: vec![0],
                    limits: vec![model.num_k * model.num_k],
                    strides: vec![1],
                },
            )?; // [num_k*num_k]
            let weight1 = &session.reshape(weight1, [model.num_k, model.num_k])?; // [num_k, num_k]
            let weight1 = &session.scale_real(weight1, 1.0 / (model.num_k as f64).sqrt())?; // [num_k, num_k]

            let weight2 = &session.slice(
                weight,
                SliceConfig {
                    starts: vec![model.num_k * model.num_k],
                    limits: vec![model.num_k * model.num_k * 2],
                    strides: vec![1],
                },
            )?; // [num_k*num_k]
            let weight2 = &session.reshape(weight2, [model.num_k, model.num_k])?; // [num_k, num_k]
            let weight2 = &session.scale_real(weight2, 1.0 / (model.num_k as f64).sqrt())?; // [num_k, num_k]

            // TODO: e_node_feats will be sliced evetually so
            // the concatenate above is meaningless

            let e_node_feats1 = &session.slice(
                &e_node_feats,
                SliceConfig {
                    starts: vec![0, 0],
                    limits: vec![model.num_k, embedding.num_i],
                    strides: vec![1, 1],
                },
            )?;

            let e_node_feats2 = &session.slice(
                &e_node_feats,
                SliceConfig {
                    starts: vec![model.num_k, 0],
                    limits: vec![4 * model.num_k, embedding.num_i],
                    strides: vec![1, 1],
                },
            )?;
            let e_node_feats2 =
                &session.reshape(e_node_feats2, [3, model.num_k, embedding.num_i])?;

            let result1 = session.einsum(&[weight1, e_node_feats1], "Kk,ki->Ki")?; // [num_k, num_i]

            let result2 = session.einsum(&[weight2, e_node_feats2], "Kk,mki->mKi")?; // [3, num_k, num_i]
            let result2 = session.reshape(&result2, [3 * model.num_k, embedding.num_i])?; // [3*num_k, num_i]

            let result = session.concatenate(&[&result1, &result2], 0)?; // [4*num_k, num_i]
            // OK (medium)

            let zero = Tensor::zeros(DType::F64, vec![3 * model.num_k, embedding.num_i])?;
            let zero = &session.constant_from(zero)?;
            let e_sc = &session.concatenate(&[e_sc, zero], 0)?; // [4*num_k, num_i]

            session.add(&result, e_sc) // [4*num_k, num_i]
        } else {
            panic!();
        }
    })
}

fn calculate_sc(
    e_node_feats: &EagerTensor,
    layer: &Layer,
    model: &Model,
    engine: &mut CpuEngine,
    runtime: &Arc<EagerRuntime>,
    embedding: &Embedding,
) -> tenferro_ad::Result<EagerTensor> {
    runtime.with_eager_session(engine, |session| {
        // `sc` is the result tensor of `self.skip_tp`.
        // `self.skip_tp` is an instance of `mace.modules.wrapper_ops.FullyConnectedTensorProduct`.
        // `mace.modules.wrapper_ops.FullyConnectedTensorProduct` is an wrapper around `e3nn.o3.FullyConnectedTensorProduct`
        // (e3nn/o3/_tensor_product/_sub.py).
        // `e3nn.o3.FullyConnectedTensorProduct` is a subclass of `e3nn.o3.TensorProduct`

        // The capital indices L and M are present in the paper
        // but they are missing in my code ?

        // The second term of Eq. (12) in the paper
        let weight = &layer.skip_tp_weight; // [num_k*num_z*num_k]
        let weight = &session.reshape(weight, [model.num_k, model.num_z, model.num_k])?; // [num_k, num_z, num_k]
        let weight =
            &session.scale_real(weight, 1.0 / ((model.num_z * model.num_k) as f64).sqrt())?; // [num_k, num_z, num_k]
        let weight = &session.gather(
            weight,
            &embedding.to_z,
            GatherConfig {
                offset_dims: vec![0, 2],
                collapsed_slice_dims: vec![1],
                start_index_map: vec![1],
                index_vector_dim: 1,
                slice_sizes: vec![model.num_k, 1, model.num_k],
            },
        )?; // [num_k, num_i, num_k]

        /*
        e_node_feats
            .tensor_read()
            .as_tensor()
            .unwrap()
            .print()
            .unwrap();
        */

        let e_node_feats = &session.slice(
            e_node_feats,
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![model.num_k, embedding.num_i],
                strides: vec![1, 1],
            },
        )?;

        session.einsum(&[e_node_feats, weight], "ki,Kik->Ki") // [num_k, num_i]
    })
}

fn calculate_interaction(
    e_node_feats: &EagerTensor,
    engine: &mut CpuEngine,
    embedding: &Embedding,
    layer: &Layer,
    runtime: &Arc<EagerRuntime>,
    model: &Model,
) -> tenferro_ad::Result<EagerTensor> {
    runtime.with_eager_session(engine, |session| {
        // In the reference implementation (pytorch mace),
        // `interaction` (an item of `self.interactions`) is an instance of `RealAgnosticResidualInteractionBlock`,
        // which is defined in mace/modules/blocks.py.

        let weight = &layer.linear_up_weight; // [num_k*num_k]

        let e_node_feats =
            if weight.tensor_read().as_tensor().unwrap().shape()[0] == model.num_k * model.num_k {
                let weight = &session.reshape(weight, [model.num_k, model.num_k])?; // [num_k, num_k]
                let weight = &session.scale_real(weight, 1.0 / (model.num_k as f64).sqrt())?; // [num_k, num_i]

                session.einsum(&[weight, e_node_feats], "Kk,ki->Ki")? // [num_k, num_i]
            } else if weight.tensor_read().as_tensor().unwrap().shape()[0]
                == 2 * model.num_k * model.num_k
            {
                let weight1 = &session.slice(
                    weight,
                    SliceConfig {
                        starts: vec![0],
                        limits: vec![model.num_k * model.num_k],
                        strides: vec![1],
                    },
                )?; // [num_k*num_k]
                let weight1 = &session.reshape(weight1, [model.num_k, model.num_k])?; // [num_k, num_k]
                let weight1 = &session.scale_real(weight1, 1.0 / (model.num_k as f64).sqrt())?; // [num_k, num_k]

                let weight2 = &session.slice(
                    weight,
                    SliceConfig {
                        starts: vec![model.num_k * model.num_k],
                        limits: vec![model.num_k * model.num_k * 2],
                        strides: vec![1],
                    },
                )?; // [num_k*num_k]
                let weight2 = &session.reshape(weight2, [model.num_k, model.num_k])?; // [num_k, num_k]
                let weight2 = &session.scale_real(weight2, 1.0 / (model.num_k as f64).sqrt())?; // [num_k, num_k]

                let e_node_feats1 = &session.slice(
                    e_node_feats,
                    SliceConfig {
                        starts: vec![0, 0],
                        limits: vec![model.num_k, embedding.num_i],
                        strides: vec![1, 1],
                    },
                )?;

                let e_node_feats2 = &session.slice(
                    e_node_feats,
                    SliceConfig {
                        starts: vec![model.num_k, 0],
                        limits: vec![4 * model.num_k, embedding.num_i],
                        strides: vec![1, 1],
                    },
                )?;
                let e_node_feats2 =
                    &session.reshape(e_node_feats2, [3, model.num_k, embedding.num_i])?;

                let result1 = session.einsum(&[weight1, e_node_feats1], "Kk,ki->Ki")?; // [num_k, num_i]

                let result2 = session.einsum(&[weight2, e_node_feats2], "Kk,mki->mKi")?; // [3, num_k, num_i]
                let result2 = session.reshape(&result2, [3 * model.num_k, embedding.num_i])?; // [3*num_k, num_i]

                session.concatenate(&[&result1, &result2], 0)? // [4*num_k, num_i]
            } else {
                panic!();
            };
        // 2nd layer OK (medium)

        // e_node_feats.tensor_read().as_tensor().unwrap().print().unwrap();

        // The sum over tilde-k in Eq. (8) in the paper
        // h_tilde in the notebook
        let h_tilde = session.gather(
            // node_feats: 'operand' in the XLA documentation
            &e_node_feats,
            &embedding.edge_index_origin, // 'start_indices'
            GatherConfig {
                offset_dims: vec![0],
                collapsed_slice_dims: vec![1],
                start_index_map: vec![1],
                index_vector_dim: 1,
                slice_sizes: vec![
                    e_node_feats.tensor_read().as_tensor().unwrap().shape()[0],
                    1,
                ], // 'slice_sizes'
            },
        )?; // [num_k, num_e] or [4*num_k, num_e]

        // ==== 2026-12-03 ====

        // ---- Port `tp_weights` ----

        // tp_weights is the result of forwarding `self.conv_tp_weights`, which is an instance of
        // `e3nn.nn.FullyConnectedNet`.
        // FullyConnectedNet has four `_Layer`session. The activation function (`act`) is `silu`.
        // `h2` (`h_out`) is inside the `__init__` call of `_Layer` but it'session not used in `forward`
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

        // Corresponds to the reference implementation'session (Python e3nn'session)
        // `/ (self.h_in * self.var_in)**0.5`
        let e_w0 = session.scale_real(
            &layer.conv_tp_weights_layer0_weight,
            1.0f64 / (model.num_n as f64).sqrt(),
        )?;
        let e_w1 = session.scale_real(
            &layer.conv_tp_weights_layer1_weight,
            1.0f64 / (model.num_w as f64).sqrt(),
        )?;
        let e_w2 = session.scale_real(
            &layer.conv_tp_weights_layer2_weight,
            1.0f64 / (model.num_w as f64).sqrt(),
        )?;
        let e_w3 = session.scale_real(
            &layer.conv_tp_weights_layer3_weight,
            1.0f64 / (model.num_w as f64).sqrt(),
        )?;

        // ==== 2026-12-04 ====

        // R in the paper
        let x = session.einsum(&[&e_w0, &embedding.edge_feats], "wn,ne->we")?;
        let x = session.silu(&x)?;
        let x = session.scale_real(&x, SILU_NORMALIZATION)?;
        let x = session.einsum(&[&e_w1, &x], "Ww,we->We")?;
        let x = session.silu(&x)?;
        let x = session.scale_real(&x, SILU_NORMALIZATION)?;
        let x = session.einsum(&[&e_w2, &x], "Ww,we->We")?;
        let x = session.silu(&x)?;
        let x = session.scale_real(&x, SILU_NORMALIZATION)?;
        let e_tp_weights = session.einsum(&[&e_w3, &x], "αw,we->αe")?; // [num_k*num_q, num_e]; R in the paper
        // num_q=4  for the 1st layer (medium)
        // num_q=10 for the 2nd layer (medium)
        // e_tp_weights.tensor_read().as_tensor().unwrap().print().unwrap();
        // 2nd layer OK (medium)

        // ---- Port `mji` ----

        // In the official implementation (mace-torch):
        // `mji` is the output tensor of `self.conv_tp`.
        // `self.conv_tp` is an instance of `mace.modules.wrapper_ops.TensorProduct`.
        // If I don't use cuda cuEQ or OEQ, `mace.modules.wrapper_ops.TensorProduct` is `e3nn.o3.TensorProduct`.
        // `e3nn.o3.TensorProduct` is defined in `e3nn/o3/_tensor_product/_tensor_product.py`.

        // About the docs.rs of `CoreOps::gather`, where is "the gather test"?
        //
        // https://docs.pytorch.org/docs/2.14/generated/torch.gather.html
        // https://openxla.org/xla/operation_semantics#gather
        // https://openxla.org/stablehlo/spec#gather

        // put `print(self._compiled_main_left_right.code) in `forward`

        // ==== 2026-12-09 ====

        // ==== 2026-12-10 ====

        // The sum over j in Eq. (8) in the paper

        // ```py
        // # mace/modules/blocks.py RealAgnosticResidualInteractionBlock
        // print(self.conv_tp)
        // ```
        //
        // 1st layer (small):  128x0e               x 1x0e+1x1o+1x2e+1x3o -> 128x0e+128x1o+128x2e+128x3o
        // 2nd layer (small):  128x0e               x 1x0e+1x1o+1x2e+1x3o -> 128x0e+128x1o+128x2e+128x3o
        //
        // 1st layer (medium): 128x0e               x 1x0e+1x1o+1x2e+1x3o -> 128x0e+128x1o+128x2e+128x3o
        // 2nd layer (medium): 128x0e+128x1o        x 1x0e+1x1o+1x2e+1x3o -> 256x0e+384x1o+384x2e+256x3o
        //
        // 1st layer (large):  128x0e               x 1x0e+1x1o+1x2e+1x3o -> 128x0e+128x1o+128x2e+128x3o
        // 2nd layer (large):  128x0e+128x1o+128x2e x 1x0e+1x1o+1x2e+1x3o -> 384x0e+640x1o+640x2e+512x3o
        //
        // TODO:
        // Can these "irreps" information be inferred from tensor shapes?
        // Should I pull this "irreps" information from .model
        // and store it to .safetensors as metadata?

        // ~~~~ slices of x2 ~~~~

        let e_mji = if layer.conv_tp_compiled_main_left_right_w3j_1_1_2.is_some() {
            let w3j_1_2_1 = &layer.conv_tp_compiled_main_left_right_w3j_1_2_1;
            let w3j_1_1_2 = &layer.conv_tp_compiled_main_left_right_w3j_1_1_2;
            let w3j_1_3_2 = &layer.conv_tp_compiled_main_left_right_w3j_1_3_2;
            let w3j_1_2_3 = &layer.conv_tp_compiled_main_left_right_w3j_1_2_3;

            let w3j_1_2_1 = &w3j_1_2_1.as_ref().unwrap(); // [3, 5, 3]
            let w3j_1_1_2 = &w3j_1_1_2.as_ref().unwrap(); // [5, 3, 3]
            let w3j_1_3_2 = &w3j_1_3_2.as_ref().unwrap(); // [5, 7, 3]
            let w3j_1_2_3 = &w3j_1_2_3.as_ref().unwrap(); // [7, 5, 3]

            let w3j_1_2_1 = &session.scale_real(w3j_1_2_1, (3.0f64).sqrt())?; // [3, 5, 3]
            let w3j_1_1_2 = &session.scale_real(w3j_1_1_2, (5.0f64).sqrt())?; // [5, 3, 3]
            let w3j_1_3_2 = &session.scale_real(w3j_1_3_2, (5.0f64).sqrt())?; // [5, 7, 3]
            let w3j_1_2_3 = &session.scale_real(w3j_1_2_3, (7.0f64).sqrt())?; // [7, 5, 3]

            macro_rules! slice {
                ($starts:expr, $limits:expr) => {
                    SliceConfig {
                        starts: $starts,
                        limits: $limits,
                        strides: vec![1, 1],
                    }
                };
            }

            let h_tilde = &h_tilde; // [4*num_k, num_e] // ~ x1

            let h_tilde_0 = &session.slice(
                h_tilde,
                slice!(vec![0, 0], vec![model.num_k, embedding.num_e]),
            )?; // [num_k, num_e]
            let h_tilde_1 = &session.slice(
                h_tilde,
                slice!(vec![model.num_k, 0], vec![4 * model.num_k, embedding.num_e]),
            )?; // [3 * num_k, num_e]

            let h_tilde_0 = &session.reshape(h_tilde_0, &[1, model.num_k, embedding.num_e])?; // [1, num_k, num_e]
            let h_tilde_1 = &session.reshape(h_tilde_1, &[3, model.num_k, embedding.num_e])?; // [3, num_k, num_e]

            let h_tilde_0_ = &session.reshape(h_tilde_0, &[model.num_k, embedding.num_e])?; // [num_k, num_e]

            let edge_attrs = &embedding.edge_attrs; // [16, num_e] // ~ x2

            let a0 = &session.slice(edge_attrs, slice!(vec![0, 0], vec![1, embedding.num_e]))?; // [1, num_e]
            let a1 = &session.slice(edge_attrs, slice!(vec![1, 0], vec![4, embedding.num_e]))?; // [3, num_e]
            let a2 = &session.slice(edge_attrs, slice!(vec![4, 0], vec![9, embedding.num_e]))?; // [5, num_e]
            let a3 = &session.slice(edge_attrs, slice!(vec![9, 0], vec![16, embedding.num_e]))?; // [7, num_e]

            let a0_ = &session.reshape(&a0, &[1, 1, embedding.num_e])?; // [1, 1, num_e]
            let a1_ = &session.reshape(&a1, &[3, 1, embedding.num_e])?; // [3, 1, num_e]
            let a2_ = &session.reshape(&a2, &[5, 1, embedding.num_e])?; // [5, 1, num_e]
            let a3_ = &session.reshape(&a3, &[7, 1, embedding.num_e])?; // [7, 1, num_e]

            let e_tp_weights = &e_tp_weights; // [10*num_k, num_e] // ~ w

            let b0 = &session.slice(
                e_tp_weights,
                slice!(vec![0, 0], vec![model.num_k, embedding.num_e]),
            )?; // [num_k, num_e]
            let b1 = &session.slice(
                e_tp_weights,
                slice!(vec![model.num_k, 0], vec![2 * model.num_k, embedding.num_e]),
            )?; // [num_k, num_e]
            let b2 = &session.slice(
                e_tp_weights,
                slice!(
                    vec![2 * model.num_k, 0],
                    vec![3 * model.num_k, embedding.num_e]
                ),
            )?; // [num_k, num_e]
            let b3 = &session.slice(
                e_tp_weights,
                slice!(
                    vec![3 * model.num_k, 0],
                    vec![4 * model.num_k, embedding.num_e]
                ),
            )?; // [num_k, num_e]
            let b4 = &session.slice(
                e_tp_weights,
                slice!(
                    vec![4 * model.num_k, 0],
                    vec![5 * model.num_k, embedding.num_e]
                ),
            )?; // [num_k, num_e]
            let b5 = &session.slice(
                e_tp_weights,
                slice!(
                    vec![5 * model.num_k, 0],
                    vec![6 * model.num_k, embedding.num_e]
                ),
            )?; // [num_k, num_e]
            let b6 = &session.slice(
                e_tp_weights,
                slice!(
                    vec![6 * model.num_k, 0],
                    vec![7 * model.num_k, embedding.num_e]
                ),
            )?; // [num_k, num_e]
            let b7 = &session.slice(
                e_tp_weights,
                slice!(
                    vec![7 * model.num_k, 0],
                    vec![8 * model.num_k, embedding.num_e]
                ),
            )?; // [num_k, num_e]
            let b8 = &session.slice(
                e_tp_weights,
                slice!(
                    vec![8 * model.num_k, 0],
                    vec![9 * model.num_k, embedding.num_e]
                ),
            )?; // [num_k, num_e]
            let b9 = &session.slice(
                e_tp_weights,
                slice!(
                    vec![9 * model.num_k, 0],
                    vec![10 * model.num_k, embedding.num_e]
                ),
            )?; // [num_k, num_e]

            let b0_ = &session.reshape(&b0, &[1, model.num_k, embedding.num_e])?; // [1, num_k, num_e]
            let b1_ = &session.reshape(&b1, &[1, model.num_k, embedding.num_e])?; // [1, num_k, num_e]
            let b2_ = &session.reshape(&b2, &[1, model.num_k, embedding.num_e])?; // [1, num_k, num_e]
            let b3_ = &session.reshape(&b3, &[1, model.num_k, embedding.num_e])?; // [1, num_k, num_e]
            let b4_ = &session.reshape(&b4, &[1, model.num_k, embedding.num_e])?; // [1, num_k, num_e]
            let b5_ = &session.reshape(&b5, &[1, model.num_k, embedding.num_e])?; // [1, num_k, num_e]
            let b6_ = &session.reshape(&b6, &[1, model.num_k, embedding.num_e])?; // [1, num_k, num_e]
            let b7_ = &session.reshape(&b7, &[1, model.num_k, embedding.num_e])?; // [1, num_k, num_e]
            let b8_ = &session.reshape(&b8, &[1, model.num_k, embedding.num_e])?; // [1, num_k, num_e]
            let b9_ = &session.reshape(&b9, &[1, model.num_k, embedding.num_e])?; // [1, num_k, num_e]

            let c0 = &session.einsum(&[h_tilde_0, b0, a0], "mke,ke,Me->ke")?;

            let a1 = &session.scale_real(a1, 1.0 / (3.0f64).sqrt())?;
            let c1 = &session.einsum(&[a1, h_tilde_1], "ad,abd->bd")?;
            let c1 = &session.einsum(&[c1, b1], "ac,ac->ac")?;

            let c2 = &session.einsum(&[h_tilde_0_, b2_], "ac,bac->bac")?;
            let c2 = &session.einsum(&[c2, a1_], "cbd,acd->abd")?;
            let c2 = &session.reshape(c2, &[3 * model.num_k, embedding.num_e])?;

            let c3 = &session.einsum(&[a0, b3_], "bc,bac->ac")?;
            let c3 = &session.einsum(&[c3, h_tilde_1], "bc,abc->abc")?;
            let c3 = &session.reshape(c3, &[3 * model.num_k, embedding.num_e])?;

            let c4_ = &session.einsum(&[a2_, h_tilde_1], "bde,ace->badce")?;
            let c4 = &session.einsum(&[c4_, w3j_1_2_1], "abCDE,Fab->FCDE")?;
            let c4 = &session.einsum(&[c4, b4_], "acbd,cbd->abd")?;
            let c4 = &session.reshape(c4, &[3 * model.num_k, embedding.num_e])?;

            let c5 = &session.einsum(&[h_tilde_0_, b5_], "ac,bac->bac")?;
            let c5 = &session.einsum(&[c5, a2_], "cbd,acd->abd")?;
            let c5 = &session.reshape(c5, &[5 * model.num_k, embedding.num_e])?;

            let c6 = &session.einsum(&[h_tilde_1, b6_], "abd,cbd->cabd")?;
            let c6_ = &session.einsum(&[a1_, w3j_1_1_2], "aBC,DaF->DFBC")?;
            let c6 = &session.einsum(&[c6_, c6], "bade,dace->bce")?;
            let c6 = &session.reshape(c6, &[5 * model.num_k, embedding.num_e])?;

            let c7 = &session.einsum(&[h_tilde_1, b7_], "abd,cbd->cabd")?;
            let c7_ = &session.einsum(&[a3_, w3j_1_3_2], "aBC,DaF->DFBC")?;
            let c7 = &session.einsum(&[c7_, c7], "bade,dace->bce")?;
            let c7 = &session.reshape(c7, &[5 * model.num_k, embedding.num_e])?;

            let c8 = &session.einsum(&[h_tilde_0_, b8_], "ac,bac->bac")?;
            let c8 = &session.einsum(&[c8, a3_], "cbd,acd->abd")?;
            let c8 = &session.reshape(c8, &[7 * model.num_k, embedding.num_e])?;

            let c9 = &session.einsum(&[c4_, w3j_1_2_3], "abCDE,Fab->FCDE")?;
            let c9 = &session.einsum(&[c9, b9_], "acbd,cbd->abd")?;
            let c9 = &session.reshape(c9, &[7 * model.num_k, embedding.num_e])?;

            session.concatenate(&[c0, c1, c2, c3, c4, c5, c6, c7, c8, c9], 0)? // [num_k*40, num_e]
        } else {
            let a0 = session.slice(
                &embedding.edge_attrs,
                SliceConfig {
                    starts: vec![0, 0],
                    limits: vec![1, embedding.num_e],
                    strides: vec![1, 1],
                },
            )?;
            let a0_ = session.reshape(&a0, [1, embedding.num_e])?;

            let a1 = session.slice(
                &embedding.edge_attrs,
                SliceConfig {
                    starts: vec![1, 0],
                    limits: vec![4, embedding.num_e],
                    strides: vec![1, 1],
                },
            )?;
            let a1_ = session.reshape(&a1, [3, embedding.num_e])?;

            let a2 = session.slice(
                &embedding.edge_attrs,
                SliceConfig {
                    starts: vec![4, 0],
                    limits: vec![9, embedding.num_e],
                    strides: vec![1, 1],
                },
            )?;
            let a2_ = session.reshape(&a2, [5, embedding.num_e])?;

            let a3 = session.slice(
                &embedding.edge_attrs,
                SliceConfig {
                    starts: vec![9, 0],
                    limits: vec![16, embedding.num_e],
                    strides: vec![1, 1],
                },
            )?;
            let a3_ = session.reshape(&a3, [7, embedding.num_e])?;

            // ~~~~ slices of w ~~~~

            let b0 = session.slice(
                &e_tp_weights,
                SliceConfig {
                    starts: vec![0, 0],
                    limits: vec![model.num_k, embedding.num_e],
                    strides: vec![1, 1],
                },
            )?;
            let b0_ = session.reshape(&b0, [model.num_k, embedding.num_e])?;

            let b1 = session.slice(
                &e_tp_weights,
                SliceConfig {
                    starts: vec![model.num_k, 0],
                    limits: vec![model.num_k * 2, embedding.num_e],
                    strides: vec![1, 1],
                },
            )?;
            let b1_ = session.reshape(&b1, [model.num_k, embedding.num_e])?;

            let b2 = session.slice(
                &e_tp_weights,
                SliceConfig {
                    starts: vec![model.num_k * 2, 0],
                    limits: vec![model.num_k * 3, embedding.num_e],
                    strides: vec![1, 1],
                },
            )?;
            let b2_ = session.reshape(&b2, [model.num_k, embedding.num_e])?;

            let b3 = session.slice(
                &e_tp_weights,
                SliceConfig {
                    starts: vec![model.num_k * 3, 0],
                    limits: vec![model.num_k * 4, embedding.num_e],
                    strides: vec![1, 1],
                },
            )?;
            let b3_ = session.reshape(&b3, [model.num_k, embedding.num_e])?;

            // ~~~~ einsums ~~~~

            let c0 = session.einsum(&[&h_tilde, &b0_], "ke,ke->ke")?;
            let c0 = session.einsum(&[&c0, &a0_], "ke,me->mke")?;
            let c0 = session.reshape(&c0, [model.num_k, embedding.num_e])?;

            let c1 = session.einsum(&[&h_tilde, &b1_], "ke,ke->ke")?;
            let c1 = session.einsum(&[&c1, &a1_], "ke,me->mke")?;
            let c1 = session.reshape(&c1, [model.num_k * 3, embedding.num_e])?;

            let c2 = session.einsum(&[&h_tilde, &b2_], "ke,ke->ke")?;
            let c2 = session.einsum(&[&c2, &a2_], "ke,me->mke")?;
            let c2 = session.reshape(&c2, [model.num_k * 5, embedding.num_e])?;

            let c3 = session.einsum(&[&h_tilde, &b3_], "ke,ke->ke")?;
            let c3 = session.einsum(&[&c3, &a3_], "ke,me->mke")?;
            let c3 = session.reshape(&c3, [model.num_k * 7, embedding.num_e])?;

            session.concatenate(&[&c0, &c1, &c2, &c3], 0)? // [num_k * 16, num_e]
        };

        // ==== 2026-11-11 ====

        // ---- Port `message` ----

        // (colmaj)
        // `message` [2048, num_i] is the return value of `mace.tools.scatter_sum`.
        // `scatter_sum` takes tensor arguments:
        //  - `src=mji` [2048, num_e(130)]
        //  - `index=edge_index[1]` [num_e(130)]
        //  - `dim=0`
        //  - `dim_size=node_feats.shape[0]`, which is num_i(12).

        // scatter
        // docs.rs tenferro-runtime: What is the "`scatter` tests`?

        // edge_index_target [num_e] -> i
        // src [num_k * 16, num_e]
        // message [num_k * 16 (:= num_j), num_i]
        //
        // message[j, i] = ∑_e src[j, e] δ(edge_index_target[e], i)

        let z = session.constant_from(Tensor::zeros(
            DType::F64,
            vec![
                e_mji.tensor_read().as_tensor().unwrap().shape()[0],
                embedding.num_i,
            ],
        )?)?;

        // Sum over j in Eq. (8) in the paper
        let message = session.scatter(
            &z,
            &embedding.edge_index_target,
            &e_mji,
            ScatterConfig {
                update_window_dims: vec![0],
                inserted_window_dims: vec![1],
                scatter_dims_to_operand_dims: vec![1],
                index_vector_dim: 1,
            },
        )?;
        message.tensor_read().as_tensor().unwrap().print().unwrap();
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
        // A in the paper

        // ```py
        // # mace/mace/modules.blocks.py RealAgnosticResidualInteractionBlock
        // print(self.linear)
        // ```
        //
        // 1st layer (small):  128x0e+128x1o+128x2e+128x3o -> 128x0e+128x1o+128x2e+128x3o
        // 2nd layer (small):  128x0e+128x1o+128x2e+128x3o -> 128x0e+128x1o+128x2e+128x3o
        //
        // 1st layer (medium): 128x0e+128x1o+128x2e+128x3o -> 128x0e+128x1o+128x2e+128x3o
        // 2nd layer (medium): 256x0e+384x1o+384x2e+256x3o -> 128x0e+128x1o+128x2e+128x3o
        //
        // 1st layer (large):  128x0e+128x1o+128x2e+128x3o -> 128x0e+128x1o+128x2e+128x3o
        // 2nd layer (large):  384x0e+640x1o+640x2e+512x3o -> 128x0e+128x1o+128x2e+128x3o

        let a0 = session.slice(
            &message,
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![model.num_k, embedding.num_i],
                strides: vec![1, 1],
            },
        )?;
        let a0 = session.reshape(&a0, [1, model.num_k, embedding.num_i])?;

        let a1 = session.slice(
            &message,
            SliceConfig {
                starts: vec![model.num_k, 0],
                limits: vec![model.num_k * 4, embedding.num_i],
                strides: vec![1, 1],
            },
        )?;
        let a1 = session.reshape(&a1, [3, model.num_k, embedding.num_i])?;

        let a2 = session.slice(
            &message,
            SliceConfig {
                starts: vec![model.num_k * 4, 0],
                limits: vec![model.num_k * 9, embedding.num_i],
                strides: vec![1, 1],
            },
        )?;
        let a2 = session.reshape(&a2, [5, model.num_k, embedding.num_i])?;

        let a3 = session.slice(
            &message,
            SliceConfig {
                starts: vec![model.num_k * 9, 0],
                limits: vec![model.num_k * 16, embedding.num_i],
                strides: vec![1, 1],
            },
        )?;
        let a3 = session.reshape(&a3, [7, model.num_k, embedding.num_i])?;

        // ~+~+~+~

        // b0 to b3: W_(k k~ η l) in the "Deep Dive" notebook (???)

        let b0 = session.slice(
            &layer.interaction_linear_weight,
            SliceConfig {
                starts: vec![0],
                limits: vec![model.num_k * model.num_k],
                strides: vec![1],
            },
        )?;
        let b0 = session.reshape(&b0, [model.num_k, model.num_k])?;

        let b1 = session.slice(
            &layer.interaction_linear_weight,
            SliceConfig {
                starts: vec![model.num_k * model.num_k],
                limits: vec![model.num_k * model.num_k * 2],
                strides: vec![1],
            },
        )?;
        let b1 = session.reshape(&b1, [model.num_k, model.num_k])?;

        let b2 = session.slice(
            &layer.interaction_linear_weight,
            SliceConfig {
                starts: vec![model.num_k * model.num_k * 2],
                limits: vec![model.num_k * model.num_k * 3],
                strides: vec![1],
            },
        )?;
        let b2 = session.reshape(&b2, [model.num_k, model.num_k])?;

        let b3 = session.slice(
            &layer.interaction_linear_weight,
            SliceConfig {
                starts: vec![model.num_k * model.num_k * 3],
                limits: vec![model.num_k * model.num_k * 4],
                strides: vec![1],
            },
        )?;
        let b3 = session.reshape(&b3, [model.num_k, model.num_k])?;

        // =-=-=-=-=-=-=

        let a0 = session.scale_real(&a0, 1.0 / (model.num_k as f64).sqrt())?; // [1, num_k, num_i]
        let a1 = session.scale_real(&a1, 1.0 / (model.num_k as f64).sqrt())?; // [3, num_k, num_i]
        let a2 = session.scale_real(&a2, 1.0 / (model.num_k as f64).sqrt())?; // [5, num_k, num_i]
        let a3 = session.scale_real(&a3, 1.0 / (model.num_k as f64).sqrt())?; // [7, num_k, num_i]

        // =-=-=-=-=-=-=

        let x0 = session.einsum(&[&b0, &a0], "Kk,mki->mKi")?; // [1, num_k, num_i]
        let x1 = session.einsum(&[&b1, &a1], "Kk,mki->mKi")?; // [3, num_k, num_i]
        let x2 = session.einsum(&[&b2, &a2], "Kk,mki->mKi")?; // [5, num_k, num_i]
        let x3 = session.einsum(&[&b3, &a3], "Kk,mki->mKi")?; // [7, num_k, num_i]

        let y = session.concatenate(&[&x0, &x1, &x2, &x3], 0)?;

        session.div(&y, &layer.avg_num_neighbors) // [16, num_k, num_i]

        /*
        // Why not reshape!
        let result = message.reshape(&[16, 128, num_i], engine)?;
        // Because it'session wrong TODO
        */
    })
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
    fn test_mp(name: &str) {
        let path = Path::new("oracle");
        if !path.try_exists().unwrap() {
            // If directory `oracle` doesn’t exist, don’t run the test.
            // To run the test, first generate the test oracle with `oracle.py`.
            return;
        }

        let mut tensors =
            load_safetensors_permuted(&path.join(format!("mp-{name}.safetensors"))).unwrap();
        let mut molecules = read_xyz_file(&path.join(format!("mp-{name}.xyz"))).unwrap();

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

    #[test]
    fn test_mp_small() {
        test_mp("small");
    }

    #[test]
    fn test_mp_medium() {
        test_mp("medium");
    }
}
