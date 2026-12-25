use std::collections::HashMap;
use std::error::Error;
use std::sync::Arc;

use tenferro_ad::{EagerRuntime, EagerTensor};
use tenferro_runtime::Tensor;

fn get_tensor(model: &mut HashMap<String, Tensor>, key: &str) -> Result<Tensor, Box<dyn Error>> {
    Ok(model
        .remove(key)
        .ok_or(format!("{key} is missing from .safetensors"))?)
}

fn get_option_tensor(
    model: &mut HashMap<String, Tensor>,
    key: &str,
    runtime: &Arc<EagerRuntime>,
) -> Result<Option<EagerTensor>, Box<dyn Error>> {
    Ok(match model.remove(key) {
        None => None,
        Some(tensor) => Some(runtime.constant_from(tensor)?),
    })
}

pub struct Layer {
    // [16384*num_model_atoms (1458176)]
    pub skip_tp_weight: EagerTensor,

    pub linear_up_weight: EagerTensor,

    pub conv_tp_weights_layer0_weight: EagerTensor,
    pub conv_tp_weights_layer1_weight: EagerTensor,
    pub conv_tp_weights_layer2_weight: EagerTensor,
    pub conv_tp_weights_layer3_weight: EagerTensor,

    pub conv_tp_compiled_main_left_right_w3j_1_1_2: Option<EagerTensor>,
    pub conv_tp_compiled_main_left_right_w3j_1_2_1: Option<EagerTensor>,
    pub conv_tp_compiled_main_left_right_w3j_1_2_3: Option<EagerTensor>,
    pub conv_tp_compiled_main_left_right_w3j_1_3_2: Option<EagerTensor>,

    // [65536]
    pub interaction_linear_weight: EagerTensor,

    // []
    pub avg_num_neighbors: EagerTensor,

    // 2D [num_a, 16] for i==1
    pub symmetric_contractions_contractions_0_u_matrix_1: EagerTensor,

    // 3D [num_a, 16, 16] for i==0 (colmaj)
    pub symmetric_contractions_contractions_0_u_matrix_2: EagerTensor,

    pub symmetric_contractions_contractions_0_u_matrix_3: EagerTensor,

    pub symmetric_contractions_contractions_0_weights_max: EagerTensor,

    // ~weight
    pub symmetric_contractions_contractions_0_weights_0: EagerTensor,

    // ~weight
    pub symmetric_contractions_contractions_0_weights_1: EagerTensor,

    pub symmetric_contractions_contractions_1_u_matrix_1: Option<EagerTensor>,
    pub symmetric_contractions_contractions_1_u_matrix_2: Option<EagerTensor>,
    pub symmetric_contractions_contractions_1_u_matrix_3: Option<EagerTensor>,
    pub symmetric_contractions_contractions_1_weights_max: Option<EagerTensor>,
    pub symmetric_contractions_contractions_1_weights_0: Option<EagerTensor>,
    pub symmetric_contractions_contractions_1_weights_1: Option<EagerTensor>,

    pub product_linear_weight: EagerTensor,
}
impl Layer {
    fn new(
        tensors: &mut HashMap<String, Tensor>,
        i: usize,
        runtime: &Arc<EagerRuntime>,
    ) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            skip_tp_weight: runtime.constant_from(get_tensor(
                tensors,
                &format!("interactions.{i}.skip_tp.weight"),
            )?)?,
            linear_up_weight: runtime.constant_from(get_tensor(
                tensors,
                &format!("interactions.{i}.linear_up.weight"),
            )?)?,
            conv_tp_weights_layer0_weight: runtime.constant_from(get_tensor(
                tensors,
                &format!("interactions.{i}.conv_tp_weights.layer0.weight"),
            )?)?,
            conv_tp_weights_layer1_weight: runtime.constant_from(get_tensor(
                tensors,
                &format!("interactions.{i}.conv_tp_weights.layer1.weight"),
            )?)?,
            conv_tp_weights_layer2_weight: runtime.constant_from(get_tensor(
                tensors,
                &format!("interactions.{i}.conv_tp_weights.layer2.weight"),
            )?)?,
            conv_tp_weights_layer3_weight: runtime.constant_from(get_tensor(
                tensors,
                &format!("interactions.{i}.conv_tp_weights.layer3.weight"),
            )?)?,
            conv_tp_compiled_main_left_right_w3j_1_1_2: get_option_tensor(
                tensors,
                &format!("interactions.{i}.conv_tp._compiled_main_left_right._w3j_1_1_2"),
                runtime,
            )?,
            conv_tp_compiled_main_left_right_w3j_1_2_1: get_option_tensor(
                tensors,
                &format!("interactions.{i}.conv_tp._compiled_main_left_right._w3j_1_2_1"),
                runtime,
            )?,
            conv_tp_compiled_main_left_right_w3j_1_2_3: get_option_tensor(
                tensors,
                &format!("interactions.{i}.conv_tp._compiled_main_left_right._w3j_1_2_3"),
                runtime,
            )?,
            conv_tp_compiled_main_left_right_w3j_1_3_2: get_option_tensor(
                tensors,
                &format!("interactions.{i}.conv_tp._compiled_main_left_right._w3j_1_3_2"),
                runtime,
            )?,
            interaction_linear_weight: runtime.constant_from(get_tensor(
                tensors,
                &format!("interactions.{i}.linear.weight"),
            )?)?,
            avg_num_neighbors: runtime.constant_from(get_tensor(
                tensors,
                &format!("interactions.{i}.avg_num_neighbors"),
            )?)?,
            symmetric_contractions_contractions_0_u_matrix_1: runtime.constant_from(get_tensor(
                tensors,
                &format!("products.{i}.symmetric_contractions.contractions.0.U_matrix_1"),
            )?)?,
            symmetric_contractions_contractions_0_u_matrix_2: runtime.constant_from(get_tensor(
                tensors,
                &format!("products.{i}.symmetric_contractions.contractions.0.U_matrix_2"),
            )?)?,
            symmetric_contractions_contractions_0_u_matrix_3: runtime.constant_from(get_tensor(
                tensors,
                &format!("products.{i}.symmetric_contractions.contractions.0.U_matrix_3"),
            )?)?,
            symmetric_contractions_contractions_0_weights_max: runtime.constant_from(
                get_tensor(
                    tensors,
                    &format!("products.{i}.symmetric_contractions.contractions.0.weights_max"),
                )?,
            )?,
            symmetric_contractions_contractions_0_weights_0: runtime.constant_from(get_tensor(
                tensors,
                &format!("products.{i}.symmetric_contractions.contractions.0.weights.0"),
            )?)?,
            symmetric_contractions_contractions_0_weights_1: runtime.constant_from(get_tensor(
                tensors,
                &format!("products.{i}.symmetric_contractions.contractions.0.weights.1"),
            )?)?,
            symmetric_contractions_contractions_1_u_matrix_1: get_option_tensor(
                tensors,
                &format!("products.{i}.symmetric_contractions.contractions.1.U_matrix_1"),
                runtime,
            )?,
            symmetric_contractions_contractions_1_u_matrix_2: get_option_tensor(
                tensors,
                &format!("products.{i}.symmetric_contractions.contractions.1.U_matrix_2"),
                runtime,
            )?,
            symmetric_contractions_contractions_1_u_matrix_3: get_option_tensor(
                tensors,
                &format!("products.{i}.symmetric_contractions.contractions.1.U_matrix_3"),
                runtime,
            )?,
            symmetric_contractions_contractions_1_weights_max: get_option_tensor(
                tensors,
                &format!("products.{i}.symmetric_contractions.contractions.1.weights_max"),
                runtime,
            )?,
            symmetric_contractions_contractions_1_weights_0: get_option_tensor(
                tensors,
                &format!("products.{i}.symmetric_contractions.contractions.1.weights.0"),
                runtime,
            )?,
            symmetric_contractions_contractions_1_weights_1: get_option_tensor(
                tensors,
                &format!("products.{i}.symmetric_contractions.contractions.1.weights.1"),
                runtime,
            )?,
            product_linear_weight: runtime
                .constant_from(get_tensor(tensors, &format!("products.{i}.linear.weight"))?)?,
        })
    }
}

pub struct Model {
    // Cutoff
    pub r_max: f64,

    pub p: f64,

    // The atomic numbers the model supports.
    // If it only supports H, C, N, and O, then it'd be: [1, 6, 7, 8].
    // ~ z_table // [num_model_atoms]
    pub atomic_numbers: Tensor,

    pub atomic_energies: EagerTensor, // [num_k]; W_readout^(0) in the paper

    // [num_nodes*num_model_atoms]
    pub node_embedding_linear_weight: EagerTensor,

    pub layers: Vec<Layer>,

    // [128]
    pub readouts_0_linear_weight: EagerTensor,

    // [2048]
    pub readouts_1_linear_1_weight: EagerTensor,

    // [16]
    pub readouts_1_linear_2_weight: EagerTensor,

    // `self.scale` and `self.shift` are just 0D tensors (scalars).
    // at least for the setup I'm testing,
    // `node_heads` (`head` as the arguments of `ScaleShiftBlock.forward`)
    // is just a zero-vector with shape [num_config_atoms].
    // so `self.scale[head]` is effectively just broadcasting the
    // values of `scale` and `shift` to the shape [num_config_atoms]
    // Other models have different situation. I havent tested other models than mace-mp-0a-small at this point
    pub scale: EagerTensor,
    pub shift: EagerTensor,

    pub num_z: usize, // N_elements in the paper
    pub num_k: usize, // N_channels in the paper
    pub num_n: usize, // N_basis in the paper
    pub num_w: usize, // MLP width
}
impl Model {
    pub fn new(
        tensors: &mut HashMap<String, Tensor>,
        runtime: &Arc<EagerRuntime>,
    ) -> Result<Self, Box<dyn Error>> {
        let mut layers = Vec::new();
        let num_interactions = *get_tensor(tensors, "num_interactions")?.get::<i64>(&[])? as usize;
        for i in 0..num_interactions {
            layers.push(Layer::new(tensors, i, runtime)?);
        }

        // STUDY
        // {
        //     /*
        //     let a = layers[0]
        //         .symmetric_contractions_contractions_0_u_matrix_3
        //         .tensor_read()
        //         .as_tensor()
        //         .unwrap();
        //     // very sparse
        //     for l in 0..16 {
        //         for k in 0..16 {
        //             for j in 0..16 {
        //                 for i in 0..23 {
        //                     let b = a.get::<f64>(&[i, j, k, l]).unwrap();
        //                     if *b != 0.0 {
        //                         println!("[{i}, {j}, {k}, {l}] {b}");
        //                     }
        //                 }
        //             }
        //         }
        //     }
        //     */
        //     let a = layers[0]
        //         .symmetric_contractions_contractions_0_u_matrix_1
        //         .tensor_read()
        //         .as_tensor()
        //         .unwrap();
        //     // very sparse
        //     for j in 0..16 {
        //         for i in 0..1 {
        //             let b = a.get::<f64>(&[i, j]).unwrap();
        //             if *b != 0.0 {
        //                 println!("[{i}, {j}] {b}");
        //             }
        //         }
        //     }
        //     println!();
        //     println!("{:?}", a.shape());
        //     panic!();
        //
        //     // This should be clebsh gordan matrix or something.
        //     //
        //     // < mace.tools.cg.U_matrix_real >
        // }

        let atomic_numbers = get_tensor(tensors, "atomic_numbers")?;
        let num_z = *atomic_numbers
            .shape()
            .first()
            .ok_or("failed to obtain num_z")?;

        let readouts_0_linear_weight = get_tensor(tensors, "readouts.0.linear.weight")?;
        let num_k = *readouts_0_linear_weight
            .shape()
            .first()
            .ok_or("failed to obtain num_k")?;

        let conv_tp_weights_layer0_weight = layers[0]
            .conv_tp_weights_layer0_weight
            .tensor_read()
            .as_tensor()
            .unwrap();
        let num_n = *conv_tp_weights_layer0_weight
            .shape()
            .last()
            .ok_or("failed to obtain num_n")?;
        let num_w = *conv_tp_weights_layer0_weight
            .shape()
            .first()
            .ok_or("failed to obtain num_w")?;

        Ok(Self {
            r_max: *get_tensor(tensors, "r_max")?.get(&[])?,
            p: *get_tensor(tensors, "radial_embedding.cutoff_fn.p")?.get(&[])?,

            atomic_numbers,
            atomic_energies: runtime
                .constant_from(get_tensor(tensors, "atomic_energies_fn.atomic_energies")?)?,
            node_embedding_linear_weight: runtime
                .constant_from(get_tensor(tensors, "node_embedding.linear.weight")?)?,
            layers,
            readouts_0_linear_weight: runtime.constant_from(readouts_0_linear_weight)?,
            readouts_1_linear_1_weight: runtime
                .constant_from(get_tensor(tensors, "readouts.1.linear_1.weight")?)?,
            readouts_1_linear_2_weight: runtime
                .constant_from(get_tensor(tensors, "readouts.1.linear_2.weight")?)?,
            scale: runtime.constant_from(get_tensor(tensors, "scale_shift.scale")?)?,
            shift: runtime.constant_from(get_tensor(tensors, "scale_shift.shift")?)?,

            num_z,
            num_k,
            num_n,
            num_w,
        })
    }
}
