use std::collections::HashMap;
use std::error::Error;
use std::sync::Arc;

use tenferro_ad::{EagerRuntime, EagerTensor};
use tenferro_cpu::CpuEngine;
use tenferro_einsum::EagerEinsumOps;
use tenferro_runtime::{CoreOps, GatherConfig, ScatterConfig, SliceConfig, Tensor};
use tenferro_tensor::DType;

use crate::e3::EagerE3Ops;
use crate::embedding::Embedding;
use crate::model::{Layer, Model};
use crate::xyz::{Property, Structure};

macro_rules! _tshow {
    ($tensor:expr) => {
        println!("{} {}", line!(), stringify!($tensor));
        $tensor.tensor_read().as_tensor().unwrap().print().unwrap();
    };
}

// A Monte-Carlo apprximate value of the second moment of silu(indices) for random variable indices which is
// sampled from the normal distribution.
//
// Refer to: https://gihub.com/e3nn/e3nn/blob/main/e3nn/math/_normalize_activation.py
//
// ```py
// import torch
// from torch.nn *functional import silu
// generator = torch.Generator().manual_seed(0)
// indices = torch.randn(1_000_000, generator=generator, dtype=torch.float64)
// silu(indices).pow(2).mean().pow(-0.5).item()
// ```
const SILU_NORMALIZATION: f64 = 1.679_176_792_398_941_8; // [16, num_k, num_i]

pub fn run(
    molecules: &mut [Structure], // [16, num_k, num_i]
    tensors: &mut HashMap<String, Tensor>,
) -> Result<(), Box<dyn Error>> {
    let runtime = EagerRuntime::new()?;
    let model = Model::new(tensors, &runtime)?;
    let mut engine = CpuEngine::serial();
    for structure in molecules.iter_mut() {
        evaluate(&mut *structure, &runtime, &model, &mut engine)?;
    }
    Ok(())
}

// “The paper” refers to: https://arxiv.org/abs/2206.07697
// “The notebook” refers to: https://colab.research.google.com/drive/1AlfjQETV_jZ0JQnV5M3FGwAM2SGCl2aU

// Ref: mace.modules.models.ScaleShiftMACE
fn evaluate(
    structure: &mut Structure,
    runtime: &Arc<EagerRuntime>,
    model: &Model,
    engine: &mut CpuEngine,
) -> Result<(), Box<dyn Error>> {
    let embedding = Embedding::new(structure, runtime, model, engine)?;

    // Ref: mace.modules.blocks.LinearNodeEmbeddingBlock
    let node_feats_0 = runtime.with_eager_session(engine, |session| {
        let weight = session.reshape(
            &model.node_embedding_linear_weight,
            [model.num_k, model.num_z],
        )?; // [num_k × 1x0e, num_z]

        // a[k, i] = weight[k, indices[z]]
        let a = session.gather(
            &weight,
            &embedding.indices,
            GatherConfig {
                offset_dims: vec![0],
                collapsed_slice_dims: vec![1],
                start_index_map: vec![1],
                index_vector_dim: 1,
                slice_sizes: vec![model.num_k, 1],
            },
        )?; // [num_k × 1x0e, num_i]
        session.scale_real(&a, 1.0 / (model.num_z as f64).sqrt()) // [num_k × 1x0e, num_i]
    })?;

    let node_feats_1 = message_pass(
        &node_feats_0,
        &model.layers[0],
        &embedding,
        model,
        runtime,
        engine,
    )?; // [num_k × irreps_out_1, num_i]

    let node_feats_2 = message_pass(
        &node_feats_1,
        &model.layers[1],
        &embedding,
        model,
        runtime,
        engine,
    )?; // [num_k × irreps_out_2, num_i]

    // Ref: mace.modules.blocks.AtomicEnergiesBlock
    let node_e0 = runtime.with_eager_session(engine, |session| {
        // node_e0[i] = atomic_energies[indices[i]]
        session.gather(
            &model.atomic_energies, // [num_z]
            &embedding.indices,
            GatherConfig {
                offset_dims: vec![],
                collapsed_slice_dims: vec![0],
                start_index_map: vec![0],
                index_vector_dim: 1,
                slice_sizes: vec![1],
            },
        ) // [num_i]
    })?;

    // Ref: mace.modules.blocks.LinearReadoutBlock
    let node_inter_e_1 = runtime.with_eager_session(engine, |session| {
        let x = session.e3_linear(
            &node_feats_1,
            &model.readouts_0_linear_weight,
            &[model.num_k, model.num_k], // TODO: It's actually &[model.num_k] for MACE-MP-0a, though the result is the same.
            &[1],
            embedding.num_i,
        )?; // [1, num_i]
        session.reshape(&x, [embedding.num_i]) // [num_i]
    })?;

    // Ref: mace.modules.blocks.NonLinearReadoutBlock
    let node_inter_e_2 = runtime.with_eager_session(engine, |session| {
        let x = session.e3_linear(
            &node_feats_2,
            &model.readouts_1_linear_1_weight,
            &[model.num_k],
            &[16],
            embedding.num_i,
        )?; // [16, num_i]

        let x = session.silu(&x)?; // [16, num_i]
        let x = session.scale_real(&x, SILU_NORMALIZATION)?; // [16, num_i]

        let x = session.e3_linear(
            &x,
            &model.readouts_1_linear_2_weight,
            &[16],
            &[1],
            embedding.num_i,
        )?; // [1, num_i]

        session.reshape(&x, [embedding.num_i]) // [num_i]
    })?;

    // Ref: mace.modules.blocks.ScaleShiftBlock
    let node_inter_es = runtime.with_eager_session(engine, |session| {
        let x = session.add(&node_inter_e_1, &node_inter_e_2)?; // [num_i]
        let x = session.mul(&x, &model.scale)?; // [num_i]
        session.add(&x, &model.shift) // [num_i]
    })?;

    // E_i = E^(0)_i + E^(1)_i + E^(2)_i in the paper
    let node_energy = runtime.with_eager_session(engine, |s| s.add(&node_e0, &node_inter_es))?;

    // E = ∑_i′ E_i′
    let total_energy =
        runtime.with_eager_session(engine, |session| session.reduce_sum(&node_energy, None))?;

    // F_i = −∂E/∂x_i
    runtime.with_eager_session(engine, |session| session.backward(&total_energy))?;
    let grad = embedding
        .positions
        .grad()?
        .ok_or("failed to evaluate forces")?
        .to_tensor(engine)?;
    let forces = grad.neg(engine)?;

    {
        let key = String::from("MACE_energy");

        let value: f64 = *total_energy.into_value()?.get(&[])?;
        let value = format!("{:?}", value);

        structure.key_value_pairs.push((key, value));
    }
    {
        let key = String::from("MACE_forces");

        let (_, colmaj) = forces.into_vec_col_major()?;
        let property = Property::Real(colmaj);

        structure.properties.push((key, property));
    }
    {
        let key = String::from("MACE_node_energies");

        let (_, colmaj) = node_energy.into_value()?.into_vec_col_major()?;
        let property = Property::Real(colmaj);

        structure.properties.push((key, property));
    }

    Ok(())
}

fn message_pass(
    node_feats: &EagerTensor,
    layer: &Layer,
    embedding: &Embedding,
    model: &Model,
    runtime: &Arc<EagerRuntime>,
    engine: &mut CpuEngine,
) -> Result<EagerTensor, Box<dyn Error>> {
    // “∑ 𝑊 ℎ” in Eq. (12) in the paper
    // Ref: mace.modules.blocks.RealAgnosticResidualInteractionBlock.skip_tp
    let sc = runtime.with_eager_session(engine, |session| {
        let weight = &layer.skip_tp_weight; // [num_k*num_z*num_k]
        let weight = session.reshape(weight, [model.num_k, model.num_z, model.num_k])?; // [num_k, num_z, num_k]
        let weight = session.gather(
            &weight,
            &embedding.indices,
            GatherConfig {
                offset_dims: vec![0, 2],
                collapsed_slice_dims: vec![1],
                start_index_map: vec![1],
                index_vector_dim: 1,
                slice_sizes: vec![model.num_k, 1, model.num_k],
            },
        )?; // [num_k, num_i, num_k]

        let e_node_feats = session.slice(
            node_feats,
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![model.num_k, embedding.num_i],
                strides: vec![1, 1],
            },
        )?;

        let sc = session.einsum(&[&e_node_feats, &weight], "ki,Kik->Ki")?; // [num_k, num_i]
        let sc = session.scale_real(&sc, 1.0 / ((model.num_z * model.num_k) as f64).sqrt())?; // [num_k, num_z, num_k]

        if layer
            .symmetric_contractions_contractions_1_weights_max
            .is_some()
        {
            let zero = Tensor::zeros(DType::F64, vec![3 * model.num_k, embedding.num_i])?;
            let zero = &session.constant_from(zero)?;
            session.concatenate(&[&sc, zero], 0) // [4*num_k, num_i]
        } else {
            Ok(sc)
        }
    })?;

    // “∑ 𝑊 ℎ” in Eq. (8) in the paper
    // Ref: mace.modules.blocks.RealAgnosticResidualInteractionBlock.linear_up
    let node_feats = runtime.with_eager_session(engine, |session| {
        let node_feats_shape = node_feats.tensor_read().as_tensor().unwrap().shape();

        if node_feats_shape == [model.num_k, embedding.num_i] {
            // 1Kx0e (node_feats_irreps) -> 1Kx0e (edge_irreps)

            session.e3_linear(
                node_feats, // [1Kx0e, num_i]
                &layer.linear_up_weight,
                &[model.num_k],
                &[model.num_k],
                embedding.num_i,
            ) // [1Kx0e, num_i]
        } else if node_feats_shape == [4 * model.num_k, embedding.num_i] {
            // 1Kx0e+1Kx1o (node_feats_irreps) -> 1Kx0e+1Kx1o (edge_irreps)

            session.e3_linear(
                node_feats, // [1Kx0e+1Kx1o, num_i]
                &layer.linear_up_weight,
                &[model.num_k, model.num_k],
                &[model.num_k, model.num_k],
                embedding.num_i,
            ) // [1Kx0e+1Kx1o, num_i]
        } else {
            unimplemented!();
        } // [edge_irreps, num_i]
    })?;

    //

    // 𝑅^(𝑡)_𝑘𝑙₁𝑙₂𝑙₃ in Eq. (8) in the paper.
    // Ref: mace.modules.blocks.RealAgnosticResidualInteractionBlock.conv_tp_weights
    let tp_weights = runtime.with_eager_session(engine, |session| {
        let a = session.einsum(
            &[&layer.conv_tp_weights_layer0_weight, &embedding.edge_feats],
            "wn,ne->we",
        )?;
        let a = session.scale_real(&a, 1.0f64 / (model.num_n as f64).sqrt())?;

        let a = session.silu(&a)?;
        let a = session.scale_real(&a, SILU_NORMALIZATION)?;

        let a = session.einsum(&[&layer.conv_tp_weights_layer1_weight, &a], "Ww,we->We")?;
        let a = session.scale_real(&a, 1.0f64 / (model.num_w as f64).sqrt())?;

        let a = session.silu(&a)?;
        let a = session.scale_real(&a, SILU_NORMALIZATION)?;

        let a = session.einsum(&[&layer.conv_tp_weights_layer2_weight, &a], "Ww,we->We")?;
        let a = session.scale_real(&a, 1.0f64 / (model.num_w as f64).sqrt())?;

        let a = session.silu(&a)?;
        let a = session.scale_real(&a, SILU_NORMALIZATION)?;

        let a = session.einsum(&[&layer.conv_tp_weights_layer3_weight, &a], "αw,we->αe")?;
        session.scale_real(&a, 1.0f64 / (model.num_w as f64).sqrt())
    })?;

    // Ref: mace.modules.blocks.RealAgnosticResidualInteractionBlock (node_feats[edge_index[0]])
    let a = runtime.with_eager_session(engine, |session| {
        let node_feats_shape = node_feats.tensor_read().as_tensor().unwrap().shape();

        if node_feats_shape == [model.num_k, embedding.num_i] {
            session.gather(
                &node_feats,
                &embedding.edge_indices_send,
                GatherConfig {
                    offset_dims: vec![0],
                    collapsed_slice_dims: vec![1],
                    start_index_map: vec![1],
                    index_vector_dim: 1,
                    slice_sizes: vec![model.num_k, 1],
                },
            ) // [1Kx0e, num_e]
        } else if node_feats_shape == [4 * model.num_k, embedding.num_i] {
            session.gather(
                &node_feats,
                &embedding.edge_indices_send,
                GatherConfig {
                    offset_dims: vec![0],
                    collapsed_slice_dims: vec![1],
                    start_index_map: vec![1],
                    index_vector_dim: 1,
                    slice_sizes: vec![4 * model.num_k, 1],
                },
            ) // [1Kx0e+1Kx1o, num_e]
        } else {
            unimplemented!();
        }
    })?;

    // “𝑅 𝑌 ∑ 𝑊 ℎ” in Eq. (8) in the paper
    // Ref: mace.modules.blocks.RealAgnosticResidualInteractionBlock.conv_tp
    let mji = runtime.with_eager_session(engine, |session| {
        let node_feats_shape = node_feats.tensor_read().as_tensor().unwrap().shape();

        if node_feats_shape == [4 * model.num_k, embedding.num_i] {
            session.e3_product_24(
                &a,
                &embedding.edge_attrs,
                &tp_weights,
                model.num_k,
                embedding.num_e,
                layer,
            )
        } else if node_feats_shape == [model.num_k, embedding.num_i] {
            session.e3_product_14(
                &a,
                &embedding.edge_attrs,
                &tp_weights,
                model.num_k,
                embedding.num_e,
            )
        } else {
            unimplemented!();
        }
    })?;

    // “∑ 𝑅 𝑌 ∑ 𝑊 ℎ” in Eq. (8) in the paper
    // Ref: mace.modules.blocks.RealAgnosticResidualInteractionBlock (scatter_sum)
    let message = runtime.with_eager_session(engine, |session| {
        let indices = session.constant_from(Tensor::zeros(
            DType::F64,
            vec![
                mji.tensor_read().as_tensor().unwrap().shape()[0],
                embedding.num_i,
            ],
        )?)?;

        session.scatter(
            &indices,
            &embedding.edge_indices_recv,
            &mji,
            ScatterConfig {
                update_window_dims: vec![0],
                inserted_window_dims: vec![1],
                scatter_dims_to_operand_dims: vec![1],
                index_vector_dim: 1,
            },
        )
    })?;

    // 𝐴^(𝑡)_𝑖,𝑘𝑙₃𝑚₃ in the paper
    // Ref: mace.modules.blocks.RealAgnosticResidualInteractionBlock.{linear,reshape}
    let node_feats = runtime.with_eager_session(engine, |session| {
        let message = if message.tensor_read().as_tensor().unwrap().shape()[0] == 40 * model.num_k {
            session.e3_linear(
                &message,
                &layer.interaction_linear_weight,
                &[
                    2 * model.num_k,
                    3 * model.num_k,
                    3 * model.num_k,
                    2 * model.num_k,
                ],
                &[model.num_k, model.num_k, model.num_k, model.num_k],
                embedding.num_i,
            )? // [1Kx0e+1Kx1o+1Kx2e+1Kx3o, num_i]
        } else {
            session.e3_linear(
                &message,
                &layer.interaction_linear_weight,
                &[model.num_k, model.num_k, model.num_k, model.num_k],
                &[model.num_k, model.num_k, model.num_k, model.num_k],
                embedding.num_i,
            )? // [1Kx0e+1Kx1o+1Kx2e+1Kx3o, num_i]
        };

        let message = session.div(&message, &layer.avg_num_neighbors)?; // [16, num_k, num_i]

        // my rust port of `mace.modules.reshape_irreps`
        let a0 = session.slice(
            &message,
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![model.num_k, embedding.num_i],
                strides: vec![1, 1],
            },
        )?;
        let a1 = session.slice(
            &message,
            SliceConfig {
                starts: vec![model.num_k, 0],
                limits: vec![4 * model.num_k, embedding.num_i],
                strides: vec![1, 1],
            },
        )?;
        let a2 = session.slice(
            &message,
            SliceConfig {
                starts: vec![4 * model.num_k, 0],
                limits: vec![9 * model.num_k, embedding.num_i],
                strides: vec![1, 1],
            },
        )?;
        let a3 = session.slice(
            &message,
            SliceConfig {
                starts: vec![9 * model.num_k, 0],
                limits: vec![16 * model.num_k, embedding.num_i],
                strides: vec![1, 1],
            },
        )?;

        let a0 = session.reshape(&a0, [1, model.num_k, embedding.num_i])?;
        let a1 = session.reshape(&a1, [3, model.num_k, embedding.num_i])?;
        let a2 = session.reshape(&a2, [5, model.num_k, embedding.num_i])?;
        let a3 = session.reshape(&a3, [7, model.num_k, embedding.num_i])?;

        session.concatenate(&[&a0, &a1, &a2, &a3], 0)
    })?;

    // 𝑚^(𝑡)_𝑖,𝑘𝐿𝑀 in the paper
    // Ref: Eq. (11), Eq. (12), and Algorithm 1 in the paper
    // Ref: mace.modules.blocks.EquivariantProductBasisBlock.symmetric_contractions
    let result = runtime.with_eager_session(engine, |session| {
        let out1 = session.e3_product_0(
            &node_feats,
            &layer.symmetric_contractions_contractions_0_weights_max,
            &layer.symmetric_contractions_contractions_0_weights_0,
            &layer.symmetric_contractions_contractions_0_weights_1,
            &embedding.indices,
            model.num_k,
            layer,
        )?;

        let e_node_feats =
            if let Some(weights_max) = &layer.symmetric_contractions_contractions_1_weights_max {
                let out3 = session.e3_product_1(
                    &node_feats,
                    weights_max,
                    layer
                        .symmetric_contractions_contractions_1_weights_0
                        .as_ref()
                        .unwrap(),
                    layer
                        .symmetric_contractions_contractions_1_weights_1
                        .as_ref()
                        .unwrap(),
                    &embedding.indices,
                    model.num_k,
                    embedding.num_i,
                    layer,
                )?;

                session.concatenate(&[&out1, &out3], 0)? // [4*num_k, num_i]
            } else {
                out1 // [num_k, num_i]
            };

        if e_node_feats.shape()[0] == model.num_k {
            session.e3_linear(
                &e_node_feats,
                &layer.product_linear_weight,
                &[model.num_k],
                &[model.num_k],
                embedding.num_i,
            )
        } else if e_node_feats.shape()[0] == 4 * model.num_k {
            session.e3_linear(
                &e_node_feats,
                &layer.product_linear_weight,
                &[model.num_k, model.num_k],
                &[model.num_k, model.num_k],
                embedding.num_i,
            )
        } else {
            panic!();
        }
    })?;

    // ℎ^(𝑡+1)_𝑖,𝑘𝐿𝑀 in Eq. (12) in the paper
    // Ref: mace.modules.blocks.EquivariantProductBasisBlock
    let node_feats = runtime.with_eager_session(engine, |session| session.add(&result, &sc))?;

    Ok(node_feats)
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

// Link I find useful:
// https://molssi-ai.github.io/e3nn-course/notebooks/03b_tensor_products_e3nn.html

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

        let (mut tensors, _) =
            load_safetensors_permuted(&path.join(format!("mp-{name}.safetensors"))).unwrap();
        let mut molecules = read_xyz_file(&path.join(format!("mp-{name}.xyz"))).unwrap();

        let runtime = EagerRuntime::new().unwrap();
        let model = Model::new(&mut tensors, &runtime).unwrap();
        let mut engine = CpuEngine::serial();
        for structure in molecules.iter_mut() {
            evaluate(&mut *structure, &runtime, &model, &mut engine).unwrap();

            // ase, the package that mace-torch uses to write .xyz, writes properties with 8 digits
            // after the decimal point.
            let epsilon = 1e-8;

            let my_energy: f64 = structure.get_value("MACE_energy").unwrap().parse().unwrap();
            let oracle_energy: f64 = structure.get_value("energy").unwrap().parse().unwrap();
            assert!(
                (my_energy - oracle_energy).abs() < epsilon,
                "{my_energy} {oracle_energy}"
            );

            let my_forces = match structure.get_property("MACE_forces").unwrap() {
                Property::Real(my_forces) => my_forces,
                _ => panic!(),
            };
            let oracle_forces = match structure.get_property("forces").unwrap() {
                Property::Real(oracle_forces) => oracle_forces,
                _ => panic!(),
            };
            for (my_force, oracle_force) in zip(my_forces, oracle_forces) {
                assert!(
                    (my_force - oracle_force).abs() < epsilon,
                    "{my_force} {oracle_force}"
                );
            }

            let my_energies = match structure.get_property("MACE_node_energies").unwrap() {
                Property::Real(my_energies) => my_energies,
                _ => panic!(),
            };
            let oracle_energies = match structure.get_property("energies").unwrap() {
                Property::Real(oracle_energies) => oracle_energies,
                _ => panic!(),
            };
            for (my_energy, oracle_energy) in zip(my_energies, oracle_energies) {
                assert!(
                    (my_energy - oracle_energy).abs() < epsilon,
                    "{my_energy} {oracle_energy}"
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

    #[test]
    fn test_mp_large() {
        test_mp("large");
    }
}
