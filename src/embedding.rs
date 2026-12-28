use std::collections::HashMap;
use std::error::Error;
use std::iter::zip;
use std::sync::Arc;

use antiferro_pretty::Pretty;
use tenferro_ad::{EagerRuntime, EagerTensor};
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{GatherConfig, SliceConfig, Tensor};
use tenferro_tensor::DType;

use crate::model::Model;
use crate::xyz::{Molecule, Property};

pub struct Embedding {
    pub indices: EagerTensor,
    pub positions: EagerTensor,
    pub edge_index_i: EagerTensor,
    pub edge_index_j: EagerTensor,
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

        // `indices[i]` gives the index of the element of the ith atom.
        //
        // Generally, an index is not the atomic number Z of an element.
        // Rather, it’s an ID for the element.
        //
        // For instance, if a model supports only H, C, N, and O,
        // then `model.atomic_numbers` is `[1, 6, 7, 8]`.
        // The indices of H, C, N, O, is `0`, `1`, `2, `3`, respectively.
        //
        // Note the order of `model.atomic_numbers` might not be sorted.
        // It could be `[7, 6, 8, 1]`.
        //
        // Throughout the code, this engine uses this `indices` and gathers
        // where mace-torch uses one-hot representation and matmuls.
        // The both methods are mathematically equivalent, so that won’t affect the result.
        //
        // 𝑧_𝑖 in the paper
        let indices = {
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
                .map(|(indices, atomic_number)| (*atomic_number, indices as i64))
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

                let indices = atomic_number_to_z.get(atomic_number).ok_or(format!(
                    "the model doesn’t support element {element:?} (atomic number {atomic_number})"
                ))?;
                colmaj.push(*indices);
            }
            let indices = Tensor::from_vec_col_major(vec![num_i], colmaj)?;
            runtime.constant_from(indices)? // [num_i]
        };

        // `indices[:, i]` gives the position of the ith atom.
        // The 0th dimension (size 3) stores (x, y, z) in ångstroms.
        //
        // 𝒓_𝑖 in the paper
        let positions = {
            let property = molecule
                .get_property("pos")
                .ok_or("property `pos` is missing")?;

            let pos = match property {
                Property::Real(pos) => pos,
                _ => return Err("property `pos` isn’t `Property::Real`".into()),
            };

            let positions = Tensor::from_vec_col_major(vec![3, num_i], pos.clone())?;
            runtime.variable_from(positions)? // [3, num_i]
        };

        // All atom pairs within the cutoff radius.
        //
        // This engine sorts the edges (pairs of i’s) in ascending order,
        // while the matscipy, the library mace-torch uses under the hood,
        // doesn’t sort by the second atom index.
        // https://libatoms.github.io/matscipy/generated/matscipy.neighbours.html#matscipy.neighbours.neighbour_list
        //
        // The calculated physical properties doesn’t depend on how I number the edges,
        // so that’s fine.
        //
        // TODO: Periodic boundary condition
        let mut edge_index_i_colmaj = Vec::new();
        let mut edge_index_j_colmaj = Vec::new();
        let mut num_e = 0;

        for index_i in 0..num_i {
            for index_j in 0..num_i {
                if index_i == index_j {
                    continue;
                };

                let r = runtime.with_eager_session(engine, |session| {
                    let position_i = session.slice(
                        &positions,
                        SliceConfig {
                            starts: vec![0, index_i],
                            limits: vec![3, index_i + 1],
                            strides: vec![1, 1],
                        },
                    )?;
                    let position_j = session.slice(
                        &positions,
                        SliceConfig {
                            starts: vec![0, index_j],
                            limits: vec![3, index_j + 1],
                            strides: vec![1, 1],
                        },
                    )?;

                    let x = session.sub(&position_j, &position_i)?;
                    let x = session.reduce_sum_squares(&x, Some(&[0]))?;
                    session.sqrt(&x)
                })?;
                let r = r.tensor_read().as_tensor().unwrap();
                let r: f64 = *r.get(&[0])?;

                if r > model.r_max {
                    continue;
                }

                edge_index_i_colmaj.push(index_i as i32);
                edge_index_j_colmaj.push(index_j as i32);
                num_e += 1;
            }
        }

        let edge_index_i = Tensor::from_vec_col_major(vec![num_e], edge_index_i_colmaj)?;
        let edge_index_j = Tensor::from_vec_col_major(vec![num_e], edge_index_j_colmaj)?;

        let edge_index_i = runtime.constant_from(edge_index_i)?; // [num_e]
        let edge_index_j = runtime.constant_from(edge_index_j)?; // [num_e]

        // What I've called "edge_index_i" and "target" are called "sender" and "receiver" in mace-torch source code respectively.
        let e_vectors = runtime.with_eager_session(engine, |s| {
            // position_origin [num_e]
            // edge_index_i_ [num_e] -> i
            // position [num_i]
            //
            // position_origin[e] = position[edge_index_i_[e]]
            // gather again
            let e_position_origin = s.gather(
                &positions,
                &edge_index_i,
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
                &edge_index_j,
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

        let lengths = runtime.with_eager_session(engine, |session| {
            let a = session.reduce_sum_squares(&e_vectors, Some(&[0]))?;
            let a = session.sqrt(&a)?;
            session.reshape(&a, [1, num_e])
        })?; // [1, num_e] // Scalar r_ij (not r_i) in the paper

        let unit_vectors =
            runtime.with_eager_session(engine, |session| session.div(&e_vectors, &lengths))?;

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
                let a = s.mul(&e_arange_y, &lengths)?; // [num_n, num_e]

                let a = s.sin(&a)?;
                let a = s.div(&a, &lengths)?;

                s.scale_real(&a, (2.0 / model.r_max).sqrt())?
            }; // [num_n, num_e]

            let fcut = {
                // TODO: In mace-torch, there is `x < r_max`.

                let a = s.scale_real(&lengths, 1.0 / model.r_max)?; // r / r_max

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

            fcut.tensor_read().as_tensor().unwrap().print().unwrap();

            s.mul(&radial, &fcut)
        })?; // [num_n, num_e] // j (not subscript j) in the notebook

        let edge_attrs = runtime.with_eager_session(engine, |session| {
            // Cartesian components of edge direction vectors
            let x = session.slice(
                &unit_vectors,
                SliceConfig {
                    starts: vec![0, 0],
                    limits: vec![1, num_e],
                    strides: vec![1, 1],
                },
            )?;
            let y = session.slice(
                &unit_vectors,
                SliceConfig {
                    starts: vec![1, 0],
                    limits: vec![2, num_e],
                    strides: vec![1, 1],
                },
            )?;
            let indices = session.slice(
                &unit_vectors,
                SliceConfig {
                    starts: vec![2, 0],
                    limits: vec![3, num_e],
                    strides: vec![1, 1],
                },
            )?;

            let xx = session.mul(&x, &x)?;
            let yy = session.mul(&y, &y)?;
            let zz = session.mul(&indices, &indices)?;

            // Real spherical harmonics
            // I read the result of `real_spherical_harmonics.py`, simplified it with
            // x² + y² + indices² = 1 by hand, and obtained the formulas.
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
                // √3 indices
                session.scale_real(&indices, (3.0f64).sqrt())?
            };
            let rsh_2_m2 = {
                // √15 indices x
                let rsh = session.mul(&indices, &x)?;
                session.scale_real(&rsh, (15.0f64).sqrt())?
            };
            let rsh_2_m1 = {
                // √15 x y
                let rsh = session.mul(&x, &y)?;
                session.scale_real(&rsh, (15.0f64).sqrt())?
            };
            let rsh_2_0 = {
                // √5/2 (2y² − indices² − x²)
                let yy2 = session.scale_real(&yy, 2.0)?;
                let rsh = session.sub(&yy2, &zz)?;
                let rsh = session.sub(&rsh, &xx)?;
                session.scale_real(&rsh, (5.0f64).sqrt() / 2.0)?
            };
            let rsh_2_p1 = {
                // √15 y indices
                let rsh = session.mul(&y, &indices)?;
                session.scale_real(&rsh, (15.0f64).sqrt())?
            };
            let rsh_2_p2 = {
                // √5/2 (indices² − x²)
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
                // √105 y indices x
                let rsh = session.mul(&y, &indices)?;
                let rsh = session.mul(&rsh, &x)?;
                session.scale_real(&rsh, (105.0f64).sqrt())?
            };
            let rsh_3_m1 = {
                // √42/4 (4y² − indices² − x²) x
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
                // √42/4 (4y² − indices² − x²) indices
                let yy4 = session.scale_real(&yy, 4.0)?;
                let rsh = session.sub(&yy4, &zz)?;
                let rsh = session.sub(&rsh, &xx)?;
                let rsh = session.mul(&rsh, &indices)?;
                session.scale_real(&rsh, (42.0f64).sqrt() / 4.0)?
            };
            let rsh_3_p2 = {
                // √105/2 (indices² − x²) y
                let rsh = session.sub(&zz, &xx)?;
                let rsh = session.mul(&rsh, &y)?;
                session.scale_real(&rsh, (105.0f64).sqrt() / 2.0)?
            };
            let rsh_3_p3 = {
                // √70/4 (indices² − 3x²) indices
                let xx3 = session.scale_real(&xx, 3.0)?;
                let rsh = session.sub(&zz, &xx3)?;
                let rsh = session.mul(&rsh, &indices)?;
                session.scale_real(&rsh, (70.0f64).sqrt() / 4.0)?
            }; // [16, num_e] // Y in the paper

            session.concatenate(
                &[
                    &rsh_0_0, &rsh_1_m1, &rsh_1_0, &rsh_1_p1, &rsh_2_m2, &rsh_2_m1, &rsh_2_0,
                    &rsh_2_p1, &rsh_2_p2, &rsh_3_m3, &rsh_3_m2, &rsh_3_m1, &rsh_3_0, &rsh_3_p1,
                    &rsh_3_p2, &rsh_3_p3,
                ],
                0,
            )
        })?;

        Ok(Self {
            indices,
            positions,
            edge_index_i,
            edge_index_j,
            edge_attrs,
            edge_feats,

            num_i,
            num_e,
        })
    }
}
