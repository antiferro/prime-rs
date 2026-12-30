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
use crate::xyz::{Property, Structure};

pub struct Embedding {
    pub num_i: usize,
    pub num_e: usize,

    pub indices: EagerTensor,
    pub positions: EagerTensor,
    pub edge_indices_send: EagerTensor,
    pub edge_indices_recv: EagerTensor,
    pub edge_attrs: EagerTensor,
    pub edge_feats: EagerTensor,
}
impl Embedding {
    pub fn new(
        structure: &Structure,
        runtime: &Arc<EagerRuntime>,
        model: &Model,
        engine: &mut CpuEngine,
    ) -> Result<Self, Box<dyn Error>> {
        let num_i = structure.num_atoms; // N_atoms in the paper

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
        // Ref: mace.data.atomic_data.AtomicData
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

            let mut element_symbols_to_atomic_numbers = HashMap::new();
            for (element_symbol, atomic_number) in zip(element_symbols, 1..) {
                element_symbols_to_atomic_numbers
                    .insert(String::from(element_symbol), atomic_number as i64);
            }

            let atomic_numbers_to_indices: HashMap<i64, i64> = model
                .atomic_numbers
                .iter()?
                .enumerate()
                .map(|(indices, atomic_number)| (*atomic_number, indices as i64))
                .collect();

            let property = structure
                .get_property("species")
                .ok_or("property `species` is missing")?;

            let species = match property {
                Property::String(species) => species,
                _ => return Err("property `species` isn’t `Property::String`".into()),
            };

            let mut colmaj = Vec::new();
            for element in species.iter() {
                let atomic_number = element_symbols_to_atomic_numbers
                    .get(element)
                    .ok_or(format!("the engine doesn’t recognize element {element:?}"))?;

                let indices = atomic_numbers_to_indices.get(atomic_number).ok_or(format!(
                    "the model doesn’t support element {element:?} (atomic number {atomic_number})"
                ))?;
                colmaj.push(*indices);
            }
            let indices = Tensor::from_vec_col_major(vec![num_i], colmaj)?;
            runtime.constant_from(indices)? // [num_i] // 𝑧_𝑖 in the paper
        };

        // `indices[:, i]` gives the position of the ith atom.
        // The 0th dimension (size 3) stores (x,y,z) in ångstroms.
        let positions = {
            let property = structure
                .get_property("pos")
                .ok_or("property `pos` is missing")?;

            let pos = match property {
                Property::Real(pos) => pos,
                _ => return Err("property `pos` isn’t `Property::Real`".into()),
            };

            let positions = Tensor::from_vec_col_major(vec![3, num_i], pos.clone())?;
            runtime.variable_from(positions)? // [3 (x,y,z), num_i] // 𝒓_𝑖 in the paper
        };

        // Lattice vectors
        let (lattice_a, lattice_b, lattice_c) = {
            // Periodic boundary condition
            let pbc = match structure.get_value("pbc") {
                None => vec![false, false, false],
                Some(property) => {
                    let mut pbc = Vec::new();
                    for a in property.split_whitespace() {
                        if a == "T" {
                            pbc.push(true);
                        } else if a == "F" {
                            pbc.push(false);
                        } else {
                            return Err("`pbc` has unexpected value".into());
                        }
                    }

                    if pbc.len() == 3 {
                        pbc
                    } else {
                        return Err("`pbc` doesn’t have three values".into());
                    }
                }
            };

            let lattice = match structure.get_value("Lattice") {
                None => {
                    vec![
                        f64::INFINITY,
                        0.0,
                        0.0,
                        0.0,
                        f64::INFINITY,
                        0.0,
                        0.0,
                        0.0,
                        f64::INFINITY,
                    ]
                }
                Some(property) => {
                    let mut lattice = Vec::new();
                    for a in property.split_whitespace() {
                        let a: f64 = a.parse()?;
                        lattice.push(a);
                    }

                    if lattice.len() == 9 {
                        lattice
                    } else {
                        return Err("`Lattice` doesn’t have nine values".into());
                    }
                }
            };

            let lattice_a = runtime.with_eager_session(engine, |session| {
                let a = lattice[..3].to_vec();
                let a = Tensor::from_vec_col_major([3, 1], a)?;
                let a = session.constant_from(a)?;
                if pbc[0] {
                    Ok(a)
                } else {
                    session.scale_real(&a, 1.0e9)
                }
            })?;

            let lattice_b = runtime.with_eager_session(engine, |session| {
                let a = lattice[3..6].to_vec();
                let a = Tensor::from_vec_col_major([3, 1], a)?;
                let a = session.constant_from(a)?;
                if pbc[1] {
                    Ok(a)
                } else {
                    session.scale_real(&a, 1.0e9)
                }
            })?;

            let lattice_c = runtime.with_eager_session(engine, |session| {
                let a = lattice[6..].to_vec();
                let a = Tensor::from_vec_col_major([3, 1], a)?;
                let a = session.constant_from(a)?;
                if pbc[2] {
                    Ok(a)
                } else {
                    session.scale_real(&a, 1.0e9)
                }
            })?;

            (lattice_a, lattice_b, lattice_c)
        };

        let transitions = {
            let mut list = Vec::new();
            for a in [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0] {
                for b in [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0] {
                    for c in [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0] {
                        list.push((a, b, c));
                    }
                }
            }

            let mut transitions = Vec::new();
            for (a, b, c) in list {
                let transition = runtime.with_eager_session(engine, |session| {
                    let lattice_a = session.scale_real(&lattice_a, a)?;
                    let lattice_b = session.scale_real(&lattice_b, b)?;
                    let lattice_c = session.scale_real(&lattice_c, c)?;

                    let transition = session.add(&lattice_a, &lattice_b)?;
                    session.add(&transition, &lattice_c)
                })?;
                transitions.push(transition);
            }
            transitions
        };

        // All atom pairs within the cutoff radius.
        //
        // This engine sorts the edges (pairs of `index_send` and `index_recv`) in ascending order,
        // while matscipy, the library mace-torch uses under the hood,
        // doesn’t sort by the second atom (`index_recv`) index.
        // https://libatoms.github.io/matscipy/generated/matscipy.neighbours.html#matscipy.neighbours.neighbour_list
        //
        // The physical quantities doesn’t depend on how I number the edges, so that’s fine.
        //
        // Ref: mace.data.neighborhood
        //
        // TODO: Periodic boundary condition
        let (num_e, edge_indices_send, edge_indices_recv, edge_transitions) = {
            let mut num_e = 0;
            let mut edge_indices_send_colmaj = Vec::new();
            let mut edge_indices_recv_colmaj = Vec::new();
            let mut edge_transitions = Vec::new();

            for index_send in 0..num_i {
                for index_recv in 0..num_i {
                    for transition in transitions.iter() {
                        if transition
                            .tensor_read()
                            .as_tensor()
                            .unwrap()
                            .as_slice::<f64>()?
                            == [0.0, 0.0, 0.0]
                            && index_send == index_recv
                        {
                            continue;
                        };

                        let r = runtime.with_eager_session(engine, |session| {
                            let position_i = session.slice(
                                &positions,
                                SliceConfig {
                                    starts: vec![0, index_send],
                                    limits: vec![3, index_send + 1],
                                    strides: vec![1, 1],
                                },
                            )?;

                            let position_j = session.slice(
                                &positions,
                                SliceConfig {
                                    starts: vec![0, index_recv],
                                    limits: vec![3, index_recv + 1],
                                    strides: vec![1, 1],
                                },
                            )?;
                            // position_j.tensor_read().as_tensor().unwrap().print().unwrap();

                            let position_j = session.add(&position_j, transition)?;
                            // position_j.tensor_read().as_tensor().unwrap().print().unwrap();

                            let x = session.sub(&position_j, &position_i)?;
                            let x = session.reduce_sum_squares(&x, Some(&[0]))?;
                            session.sqrt(&x)
                        })?;
                        let r = r.tensor_read().as_tensor().unwrap();
                        let r: f64 = *r.get(&[0])?;

                        if r > model.r_max {
                            continue;
                        }

                        num_e += 1;
                        edge_indices_send_colmaj.push(index_send as i32);
                        edge_indices_recv_colmaj.push(index_recv as i32);
                        edge_transitions.push(transition);

                        /*
                        let v = transition.tensor_read().as_tensor().unwrap();
                        println!(
                            "e={num_e:8} {:8.3} {:8.3} {:8.3} r={r:8.3}",
                            v.get::<f64>(&[0])?,
                            v.get::<f64>(&[1])?,
                            v.get::<f64>(&[2])?,
                        );
                        */
                    }
                }
            }

            let edge_indices_send =
                Tensor::from_vec_col_major(vec![num_e], edge_indices_send_colmaj)?;
            let edge_indices_recv =
                Tensor::from_vec_col_major(vec![num_e], edge_indices_recv_colmaj)?;
            let edge_transitions = runtime.with_eager_session(engine, |session| {
                /*
                let mut list = Vec::new();
                for edge_transition in edge_transitions.iter() {
                    let item = edge_transition
                        .tensor_read()
                        .as_tensor()
                        .unwrap()
                        .duplicate()?;
                    let item = session.constant_from(item)?;
                    let item = session.reshape(&item, [3, 1])?;
                    list.push(item);
                }

                let list: Vec<_> = list.iter().collect();
                session.concatenate(&list, 1)
                */
                session.concatenate(&edge_transitions, 1)
            })?;

            (
                num_e,                                     // N_edges in the paper
                runtime.constant_from(edge_indices_send)?, // [num_e]
                runtime.constant_from(edge_indices_recv)?, // [num_e]
                edge_transitions,
            )
        };

        // edge_transitions
        //     .tensor_read()
        //     .as_tensor()
        //     .unwrap()
        //     .print()
        //     .unwrap();

        // Ref: mace.modules.utils.get_edge_vectors_and_lengths
        let (lengths, unit_vectors) = {
            let vectors = runtime.with_eager_session(engine, |session| {
                let positions_send = session.gather(
                    &positions,
                    &edge_indices_send,
                    GatherConfig {
                        offset_dims: vec![0],
                        collapsed_slice_dims: vec![1],
                        start_index_map: vec![1],
                        index_vector_dim: 1,
                        slice_sizes: vec![3, 1],
                    },
                )?; // [3 (x,y,z), num_e]

                let positions_recv = session.gather(
                    &positions,
                    &edge_indices_recv,
                    GatherConfig {
                        offset_dims: vec![0],
                        collapsed_slice_dims: vec![1],
                        start_index_map: vec![1],
                        index_vector_dim: 1,
                        slice_sizes: vec![3, 1],
                    },
                )?; // [3 (x,y,z), num_e]

                let vector = session.sub(&positions_recv, &positions_send)?; // [3 (x,y,z), num_e]
                session.add(&vector, &edge_transitions)
            })?;

            let v = vectors.tensor_read().as_tensor().unwrap();
            for e in 0..num_e {
                println!(
                    "e={e:8} {:8} {:8} {:8}",
                    v.get::<f64>(&[0, e])?,
                    v.get::<f64>(&[1, e])?,
                    v.get::<f64>(&[2, e])?,
                );
            }

            let lengths = runtime.with_eager_session(engine, |session| {
                let a = session.reduce_sum_squares(&vectors, Some(&[0]))?;
                let a = session.sqrt(&a)?;
                session.reshape(&a, [1, num_e])
            })?; // [1, num_e] // 𝑟_𝑖𝑗 in the paper

            let unit_vectors =
                runtime.with_eager_session(engine, |session| session.div(&vectors, &lengths))?; // [3 (x,y,z), num_e] // 𝒓̂_𝑖𝑗 in the paper

            (lengths, unit_vectors)
        };

        // Ref: mace.modules.blocks.RadialEmbeddingBlock
        let edge_feats = runtime.with_eager_session(engine, |session| {
            // Ref: mace.modules.radial.PolynomialCutoff
            let cutoff = {
                let r_over_r_max = session.scale_real(&lengths, 1.0 / model.r_max)?; // [1, num_e]

                let a = Tensor::from_vec_col_major(vec![], vec![1.0])?;
                let a = session.constant_from(a)?; // []

                let b = Tensor::from_vec_col_major(vec![], vec![model.p])?;
                let b = session.constant_from(b)?; // []
                let b = session.pow(&r_over_r_max, &b)?; // [1, num_e]
                let b = session.scale_real(&b, (model.p + 1.0) * (model.p + 2.0) / 2.0)?; // [1, num_e]
                let a = session.sub(&a, &b)?; // [1, num_e]

                let b = Tensor::from_vec_col_major(vec![], vec![model.p + 1.0])?;
                let b = session.constant_from(b)?; // []
                let b = session.pow(&r_over_r_max, &b)?; // [1, num_e]
                let b = session.scale_real(&b, model.p * (model.p + 2.0))?; // [1, num_e]
                let a = session.add(&a, &b)?; // [1, num_e]

                let b = Tensor::from_vec_col_major(vec![], vec![model.p + 2.0])?;
                let b = session.constant_from(b)?; // []
                let b = session.pow(&r_over_r_max, &b)?; // [1, num_e]
                let b = session.scale_real(&b, model.p * (model.p + 1.0) / 2.0)?; // [1, num_e]
                session.sub(&a, &b)? // [1, num_e] // 𝑢 in the DimeNet paper
            };

            // Ref: mace.modules.radial.BesselBasis
            let radial = {
                let bessel_weights = Tensor::from_vec_col_major(
                    vec![model.num_n, 1],
                    (1..(model.num_n as i32 + 1)).map(f64::from).collect(),
                )?;
                let bessel_weights = session.constant_from(bessel_weights)?; // [num_n, 1]
                let bessel_weights =
                    session.scale_real(&bessel_weights, std::f64::consts::PI / model.r_max)?; // [num_n, 1]

                let a = session.mul(&bessel_weights, &lengths)?; // [num_n, num_e]
                let a = session.sin(&a)?; // [num_n, num_e]
                let a = session.div(&a, &lengths)?; // [num_n, num_e]
                session.scale_real(&a, (2.0 / model.r_max).sqrt())? // [num_n, num_e] // 𝑒̃_RBF in the DimeNet paper
            };

            session.mul(&radial, &cutoff) // [num_n, num_e] // 𝑗^𝑛_0 in the notebook
        })?;

        // Ref: o3.ShpericalHarmonics
        let edge_attrs = runtime.with_eager_session(engine, |session| {
            // Cartesian components of `unit_vectors`
            let x = session.slice(
                &unit_vectors,
                SliceConfig {
                    starts: vec![0, 0],
                    limits: vec![1, num_e],
                    strides: vec![1, 1],
                },
            )?; // [1, num_e]
            let y = session.slice(
                &unit_vectors,
                SliceConfig {
                    starts: vec![1, 0],
                    limits: vec![2, num_e],
                    strides: vec![1, 1],
                },
            )?; // [1, num_e]
            let z = session.slice(
                &unit_vectors,
                SliceConfig {
                    starts: vec![2, 0],
                    limits: vec![3, num_e],
                    strides: vec![1, 1],
                },
            )?; // [1, num_e]

            let xx = session.mul(&x, &x)?; // [1, num_e]
            let yy = session.mul(&y, &y)?; // [1, num_e]
            let zz = session.mul(&z, &z)?; // [1, num_e]

            // Real spherical harmonics
            // I read the result of `util/rsh.py`, simplified it with x² + y² + z² = 1 by hand,
            // and obtained the formulas.
            let rsh_0_0 = {
                // 1
                let rsh = Tensor::ones(DType::F64, vec![1, num_e])?;
                session.constant_from(rsh)?
            }; // [1, num_e]
            let rsh_1_m1 = {
                // √3 x
                session.scale_real(&x, (3.0f64).sqrt())?
            }; // [1, num_e]
            let rsh_1_0 = {
                // √3 y
                session.scale_real(&y, (3.0f64).sqrt())?
            }; // [1, num_e]
            let rsh_1_p1 = {
                // √3 z
                session.scale_real(&z, (3.0f64).sqrt())?
            }; // [1, num_e]
            let rsh_2_m2 = {
                // √15 z x
                let rsh = session.mul(&z, &x)?;
                session.scale_real(&rsh, (15.0f64).sqrt())?
            }; // [1, num_e]
            let rsh_2_m1 = {
                // √15 x y
                let rsh = session.mul(&x, &y)?;
                session.scale_real(&rsh, (15.0f64).sqrt())?
            }; // [1, num_e]
            let rsh_2_0 = {
                // √5/2 (2y² − z² − x²)
                let yy2 = session.scale_real(&yy, 2.0)?;
                let rsh = session.sub(&yy2, &zz)?;
                let rsh = session.sub(&rsh, &xx)?;
                session.scale_real(&rsh, (5.0f64).sqrt() / 2.0)?
            }; // [1, num_e]
            let rsh_2_p1 = {
                // √15 y z
                let rsh = session.mul(&y, &z)?;
                session.scale_real(&rsh, (15.0f64).sqrt())?
            }; // [1, num_e]
            let rsh_2_p2 = {
                // √5/2 (z² − x²)
                let rsh = session.sub(&zz, &xx)?;
                session.scale_real(&rsh, (15.0f64).sqrt() / 2.0)?
            }; // [1, num_e]
            let rsh_3_m3 = {
                // √70/4 (3z² − x²) x
                let zz3 = session.scale_real(&zz, 3.0)?;
                let rsh = session.sub(&zz3, &xx)?;
                let rsh = session.mul(&rsh, &x)?;
                session.scale_real(&rsh, (70.0f64).sqrt() / 4.0)?
            }; // [1, num_e]
            let rsh_3_m2 = {
                // √105 y z x
                let rsh = session.mul(&y, &z)?;
                let rsh = session.mul(&rsh, &x)?;
                session.scale_real(&rsh, (105.0f64).sqrt())?
            }; // [1, num_e]
            let rsh_3_m1 = {
                // √42/4 (4y² − z² − x²) x
                let yy4 = session.scale_real(&yy, 4.0)?;
                let rsh = session.sub(&yy4, &zz)?;
                let rsh = session.sub(&rsh, &xx)?;
                let rsh = session.mul(&rsh, &x)?;
                session.scale_real(&rsh, (42.0f64).sqrt() / 4.0)?
            }; // [1, num_e]
            let rsh_3_0 = {
                // √7/2 (2y² − 3z² − 3x²) y
                let yy2 = session.scale_real(&yy, 2.0)?;
                let zz3 = session.scale_real(&zz, 3.0)?;
                let xx3 = session.scale_real(&xx, 3.0)?;
                let rsh = session.sub(&yy2, &zz3)?;
                let rsh = session.sub(&rsh, &xx3)?;
                let rsh = session.mul(&rsh, &y)?;
                session.scale_real(&rsh, (7.0f64).sqrt() / 2.0)?
            }; // [1, num_e]
            let rsh_3_p1 = {
                // √42/4 (4y² − z² − x²) z
                let yy4 = session.scale_real(&yy, 4.0)?;
                let rsh = session.sub(&yy4, &zz)?;
                let rsh = session.sub(&rsh, &xx)?;
                let rsh = session.mul(&rsh, &z)?;
                session.scale_real(&rsh, (42.0f64).sqrt() / 4.0)?
            }; // [1, num_e]
            let rsh_3_p2 = {
                // √105/2 (z² − x²) y
                let rsh = session.sub(&zz, &xx)?;
                let rsh = session.mul(&rsh, &y)?;
                session.scale_real(&rsh, (105.0f64).sqrt() / 2.0)?
            }; // [1, num_e]
            let rsh_3_p3 = {
                // √70/4 (z² − 3x²) z
                let xx3 = session.scale_real(&xx, 3.0)?;
                let rsh = session.sub(&zz, &xx3)?;
                let rsh = session.mul(&rsh, &z)?;
                session.scale_real(&rsh, (70.0f64).sqrt() / 4.0)?
            }; // [1, num_e]

            session.concatenate(
                &[
                    &rsh_0_0, &rsh_1_m1, &rsh_1_0, &rsh_1_p1, &rsh_2_m2, &rsh_2_m1, &rsh_2_0,
                    &rsh_2_p1, &rsh_2_p2, &rsh_3_m3, &rsh_3_m2, &rsh_3_m1, &rsh_3_0, &rsh_3_p1,
                    &rsh_3_p2, &rsh_3_p3,
                ],
                0,
            ) // [1×1+1×3+1×5+1×7=16 (1x0e+1x1o+1x2e+1x3o), num_e] // 𝑌^𝑚₁_𝑙₁ in the paper
        })?;

        Ok(Self {
            num_i,
            num_e,

            indices,
            positions,
            edge_indices_send,
            edge_indices_recv,
            edge_attrs,
            edge_feats,
        })
    }
}
