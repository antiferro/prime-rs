use std::collections::HashMap;
use std::error::Error;
use std::iter::zip;
use std::sync::Arc;

use tenferro_ad::{EagerRuntime, EagerTensor};
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{GatherConfig, SliceConfig, Tensor};
use tenferro_tensor::DType;

use crate::model::Model;
use crate::xyz::{Molecule, Property};

pub struct Embedding {
    pub positions: EagerTensor,
    pub to_z: EagerTensor,
    pub edge_index_origin: EagerTensor,
    pub edge_index_target: EagerTensor,
    pub edge_attrs: EagerTensor,
    pub edge_feats: EagerTensor,

    pub num_i: usize,
    pub num_e: usize,
}
impl Embedding {
    pub fn new(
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

            // let positions = positions.tensor_read().as_tensor().unwrap();

            for index1 in 0..num_i {
                for index2 in 0..num_i {
                    if index1 == index2 {
                        continue;
                    };

                    let r_vec = runtime.with_eager_session(engine, |session| {
                        let position1 = session.slice(
                            &positions,
                            SliceConfig {
                                starts: vec![0, index1],
                                limits: vec![3, index1 + 1],
                                strides: vec![1, 1],
                            },
                        )?;
                        let position2 = session.slice(
                            &positions,
                            SliceConfig {
                                starts: vec![0, index2],
                                limits: vec![3, index2 + 1],
                                strides: vec![1, 1],
                            },
                        )?;

                        session.sub(&position2, &position1)
                    })?;

                    let length = runtime.with_eager_session(engine, |session| {
                        let r = session.reduce_sum_squares(&r_vec, Some(&[0]))?;
                        session.sqrt(&r)
                    })?;

                    let r = length.tensor_read().as_tensor().unwrap();
                    let r: f64 = *r.get(&[0])?;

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

        let edge_attrs = runtime.with_eager_session(engine, |session| {
            // Cartesian components of edge vectors
            let x = session.slice(
                &e_vectors,
                SliceConfig {
                    starts: vec![0, 0],
                    limits: vec![1, num_e],
                    strides: vec![1, 1],
                },
            )?;
            let y = session.slice(
                &e_vectors,
                SliceConfig {
                    starts: vec![1, 0],
                    limits: vec![2, num_e],
                    strides: vec![1, 1],
                },
            )?;
            let z = session.slice(
                &e_vectors,
                SliceConfig {
                    starts: vec![2, 0],
                    limits: vec![3, num_e],
                    strides: vec![1, 1],
                },
            )?;

            // Cartesian componets of edge direction vectors
            let x = session.div(&x, &e_lengths)?;
            let y = session.div(&y, &e_lengths)?;
            let z = session.div(&z, &e_lengths)?;

            let xx = session.mul(&x, &x)?;
            let yy = session.mul(&y, &y)?;
            let zz = session.mul(&z, &z)?;

            // Real spherical harmonics
            // I read the result of `real_spherical_harmonics.py`, simplified it with
            // x² + y² + z² = 1 by hand, and obtained the formulas.
            let rsh_0_0 = {
                // 1
                let rsh = Tensor::ones(DType::F64, vec![1, num_e])?;
                session.constant_from(rsh)?
            };
            let rsh_1_m1 = {
                // √3 x
                session.scale_real(&x, (3.0f64).sqrt())?
            };
            let rsh_1_0 = {
                // √3 y
                session.scale_real(&y, (3.0f64).sqrt())?
            };
            let rsh_1_p1 = {
                // √3 z
                session.scale_real(&z, (3.0f64).sqrt())?
            };
            let rsh_2_m2 = {
                // √15 z x
                let rsh = session.mul(&z, &x)?;
                session.scale_real(&rsh, (15.0f64).sqrt())?
            };
            let rsh_2_m1 = {
                // √15 x y
                let rsh = session.mul(&x, &y)?;
                session.scale_real(&rsh, (15.0f64).sqrt())?
            };
            let rsh_2_0 = {
                // √5/2 (2y² − z² − x²)
                let yy2 = session.scale_real(&yy, 2.0)?;
                let rsh = session.sub(&yy2, &zz)?;
                let rsh = session.sub(&rsh, &xx)?;
                session.scale_real(&rsh, (5.0f64).sqrt() / 2.0)?
            };
            let rsh_2_p1 = {
                // √15 y z
                let rsh = session.mul(&y, &z)?;
                session.scale_real(&rsh, (15.0f64).sqrt())?
            };
            let rsh_2_p2 = {
                // √5/2 (z² − x²)
                let rsh = session.sub(&zz, &xx)?;
                session.scale_real(&rsh, (15.0f64).sqrt() / 2.0)?
            };
            let rsh_3_m3 = {
                // √70/4 (3z² − x²) x
                let zz3 = session.scale_real(&zz, 3.0)?;
                let rsh = session.sub(&zz3, &xx)?;
                let rsh = session.mul(&rsh, &x)?;
                session.scale_real(&rsh, (70.0f64).sqrt() / 4.0)?
            };
            let rsh_3_m2 = {
                // √105 y z x
                let rsh = session.mul(&y, &z)?;
                let rsh = session.mul(&rsh, &x)?;
                session.scale_real(&rsh, (105.0f64).sqrt())?
            };
            let rsh_3_m1 = {
                // √42/4 (4y² − z² − x²) x
                let yy4 = session.scale_real(&yy, 4.0)?;
                let rsh = session.sub(&yy4, &zz)?;
                let rsh = session.sub(&rsh, &xx)?;
                let rsh = session.mul(&rsh, &x)?;
                session.scale_real(&rsh, (42.0f64).sqrt() / 4.0)?
            };
            let rsh_3_0 = {
                // √7/2 (2y² − 3z² − 3x²) y
                let yy2 = session.scale_real(&yy, 2.0)?;
                let zz3 = session.scale_real(&zz, 3.0)?;
                let xx3 = session.scale_real(&xx, 3.0)?;
                let rsh = session.sub(&yy2, &zz3)?;
                let rsh = session.sub(&rsh, &xx3)?;
                let rsh = session.mul(&rsh, &y)?;
                session.scale_real(&rsh, (7.0f64).sqrt() / 2.0)?
            };
            let rsh_3_p1 = {
                // √42/4 (4y² − z² − x²) z
                let yy4 = session.scale_real(&yy, 4.0)?;
                let rsh = session.sub(&yy4, &zz)?;
                let rsh = session.sub(&rsh, &xx)?;
                let rsh = session.mul(&rsh, &z)?;
                session.scale_real(&rsh, (42.0f64).sqrt() / 4.0)?
            };
            let rsh_3_p2 = {
                // √105/2 (z² − x²) y
                let rsh = session.sub(&zz, &xx)?;
                let rsh = session.mul(&rsh, &y)?;
                session.scale_real(&rsh, (105.0f64).sqrt() / 2.0)?
            };
            let rsh_3_p3 = {
                // √70/4 (z² − 3x²) z
                let xx3 = session.scale_real(&xx, 3.0)?;
                let rsh = session.sub(&zz, &xx3)?;
                let rsh = session.mul(&rsh, &z)?;
                session.scale_real(&rsh, (70.0f64).sqrt() / 4.0)?
            };

            session.concatenate(
                &[
                    &rsh_0_0, &rsh_1_m1, &rsh_1_0, &rsh_1_p1, &rsh_2_m2, &rsh_2_m1, &rsh_2_0,
                    &rsh_2_p1, &rsh_2_p2, &rsh_3_m3, &rsh_3_m2, &rsh_3_m1, &rsh_3_0, &rsh_3_p1,
                    &rsh_3_p2, &rsh_3_p3,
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
