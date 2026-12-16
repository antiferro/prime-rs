use std::collections::HashMap;
use std::error::Error;

use tenferro_runtime::Tensor;

fn get_tensor<'a>(
    model: &'a HashMap<String, Tensor>,
    key: &str,
) -> Result<&'a Tensor, Box<dyn Error>> {
    Ok(model
        .get(key)
        .ok_or(format!("{key} is missing from model.safetensors"))?)
}

pub struct Model_<'a> {
    // The atomic numbers the model supports.
    // If it only supports H, C, N, and O, then it'd be: [1, 6, 7, 8].
    // ~ z_table // [num_model_atoms]
    pub atomic_numbers: &'a Tensor,
}

impl<'a> Model_<'a> {
    pub fn new(model: &'a HashMap<String, Tensor>) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            atomic_numbers: get_tensor(model, "atomic_numbers")?,
        })
    }
}
