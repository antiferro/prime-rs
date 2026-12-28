use std::iter::zip;

use tenferro_ad::{EagerSession, EagerTensor};
use tenferro_einsum::EagerEinsumOps;
use tenferro_runtime::SliceConfig;

pub trait EagerE3Ops {
    /// Performs subset of `e3nn.o3.Linear`.
    /// Supports only the irreps with parities of spherical harmonics (`0e`, `1o`, `2e`, `3o`, …).
    ///
    /// ### Example
    ///
    /// - `256x0e+384x1o+384x2e+256x3o -> 128x0e+128x1o+128x2e+128x3o` in e3nn:
    ///   `input_sizes: &[256, 384, 384, 256], output_sizes: &[128, 128, 128, 128]`
    /// - `128x0e+128x1o -> 1x0e` in e3nn:
    ///   `input_sizes: &[128, 128], output_sizes: &[1]`
    fn e3_linear(
        &mut self,
        input: &EagerTensor,
        weight: &EagerTensor,
        input_sizes: &[usize],
        output_sizes: &[usize],
        num_i: usize,
    ) -> tenferro_ad::Result<EagerTensor>;
}
impl<'a> EagerE3Ops for EagerSession<'a> {
    fn e3_linear(
        &mut self,
        input: &EagerTensor,  // [num_l^2 * ∑_l input_sizes[l], num_i]
        weight: &EagerTensor, // [∑_l output_sizes[l] * input_sizes[l]]
        input_sizes: &[usize],
        output_sizes: &[usize],
        num_i: usize,
    ) -> tenferro_ad::Result<EagerTensor> {
        let mut cumulative_input_size = 0;
        let mut cumulative_weight_size = 0;
        let mut sliced_outputs = Vec::new();

        for (l, (input_size, output_size)) in
            zip(input_sizes.iter(), output_sizes.iter()).enumerate()
        {
            let num_m = 2 * l + 1;

            let sliced_input = self.slice(
                input,
                SliceConfig {
                    starts: vec![cumulative_input_size, 0],
                    limits: vec![cumulative_input_size + num_m * input_size, num_i],
                    strides: vec![1, 1],
                },
            )?;
            let sliced_input = self.reshape(&sliced_input, [num_m, *input_size, num_i])?; // [num_m, input_size, num_i]
            cumulative_input_size += num_m * input_size;

            let sliced_weight = self.slice(
                weight,
                SliceConfig {
                    starts: vec![cumulative_weight_size],
                    limits: vec![cumulative_weight_size + output_size * input_size],
                    strides: vec![1],
                },
            )?;
            let sliced_weight = self.reshape(&sliced_weight, [*output_size, *input_size])?; // [output_size, input_size]
            cumulative_weight_size += output_size * input_size;

            let sliced_output = self.einsum(&[&sliced_weight, &sliced_input], "βα,mαi->mβi")?; // [num_m, output_size, num_i]
            let sliced_output =
                self.scale_real(&sliced_output, 1.0 / (*input_size as f64).sqrt())?; // [num_m, output_size, num_i]
            let sliced_output = self.reshape(&sliced_output, [num_m * output_size, num_i])?; // [num_m * output_size, num_i]
            sliced_outputs.push(sliced_output);
        }

        let sliced_outputs: Vec<_> = sliced_outputs.iter().collect();
        self.concatenate(&sliced_outputs, 0) // [num_l^2 * ∑_l output_sizes[l], num_i]
    }
}
