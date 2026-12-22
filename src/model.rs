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

pub struct Interaction {
    // [16384*num_model_atoms (1458176)]
    pub skip_tp_weight: EagerTensor,

    pub linear_up_weight: EagerTensor,

    pub conv_tp_weights_layer0_weight: EagerTensor,
    pub conv_tp_weights_layer1_weight: EagerTensor,
    pub conv_tp_weights_layer2_weight: EagerTensor,
    pub conv_tp_weights_layer3_weight: EagerTensor,

    // [65536]
    pub linear_weight: EagerTensor,

    // []
    pub avg_num_neighbors: EagerTensor,
}

impl Interaction {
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
            linear_weight: runtime.constant_from(get_tensor(
                tensors,
                &format!("interactions.{i}.linear.weight"),
            )?)?,
            avg_num_neighbors: runtime.constant_from(get_tensor(
                tensors,
                &format!("interactions.{i}.avg_num_neighbors"),
            )?)?,
        })
    }
}

pub struct Product {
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

    pub linear_weight: EagerTensor,
}

impl Product {
    fn new(
        tensors: &mut HashMap<String, Tensor>,
        i: usize,
        runtime: &Arc<EagerRuntime>,
    ) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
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
            linear_weight: runtime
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
    pub atomic_numbers: EagerTensor,

    pub atomic_energies: EagerTensor, // [num_k]; W_readout^(0) in the paper

    // [num_nodes*num_model_atoms]
    pub node_embedding_linear_weight: EagerTensor,

    pub interactions: Vec<Interaction>,
    pub products: Vec<Product>,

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
}

impl Model {
    pub fn new(
        tensors: &mut HashMap<String, Tensor>,
        runtime: &Arc<EagerRuntime>,
    ) -> Result<Self, Box<dyn Error>> {
        let mut interactions = Vec::new();
        let mut products = Vec::new();
        let num_interactions = *get_tensor(tensors, "num_interactions")?.get::<i64>(&[])? as usize;
        for i in 0..num_interactions {
            interactions.push(Interaction::new(tensors, i, runtime)?);
            products.push(Product::new(tensors, i, runtime)?);
        }

        let atomic_numbers = get_tensor(tensors, "atomic_numbers")?;
        let num_z = *atomic_numbers
            .shape()
            .first()
            .ok_or("failed to obtain num_z")?;

        Ok(Self {
            r_max: *get_tensor(tensors, "r_max")?.get(&[])?,
            p: *get_tensor(tensors, "radial_embedding.cutoff_fn.p")?.get(&[])?,

            atomic_numbers: runtime.constant_from(atomic_numbers)?,
            atomic_energies: runtime
                .constant_from(get_tensor(tensors, "atomic_energies_fn.atomic_energies")?)?,
            node_embedding_linear_weight: runtime
                .constant_from(get_tensor(tensors, "node_embedding.linear.weight")?)?,
            interactions,
            products,
            readouts_0_linear_weight: runtime
                .constant_from(get_tensor(tensors, "readouts.0.linear.weight")?)?,
            readouts_1_linear_1_weight: runtime
                .constant_from(get_tensor(tensors, "readouts.1.linear_1.weight")?)?,
            readouts_1_linear_2_weight: runtime
                .constant_from(get_tensor(tensors, "readouts.1.linear_2.weight")?)?,
            scale: runtime.constant_from(get_tensor(tensors, "scale_shift.scale")?)?,
            shift: runtime.constant_from(get_tensor(tensors, "scale_shift.shift")?)?,

            num_z,
        })
    }
}
