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

    /// Performs a special case of `e3nn.o3.TensorProduct`:
    /// `1Kx0e x 1x0e+1x1o+1x2e+1x3o -> 1Kx0e+1Kx1o+1Kx2e+1Kx3o`
    /// 1Kx0e x 1x0e -> 1K0e
    /// 1Kx0e x 1x1o -> 1K1o
    /// 1Kx0e x 1x2e -> 1K2e
    /// 1Kx0e x 1x3o -> 1K3o
    /// ```
    fn e3_product_14(
        &mut self,
        input1: &EagerTensor,
        input2: &EagerTensor,
        weight: &EagerTensor,
        num_k: usize,
        num_e: usize,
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

    fn e3_product_14(
        &mut self,
        input1: &EagerTensor,
        input2: &EagerTensor,
        weight: &EagerTensor,
        num_k: usize,
        num_e: usize,
    ) -> tenferro_ad::Result<EagerTensor> {
        let input1_0e = self.slice(
            input1,
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![num_k, num_e],
                strides: vec![1, 1],
            },
        )?;
        let input1_0e = self.reshape(&input1_0e, [1, num_k, num_e])?;

        let input2_0e = self.slice(
            input2,
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![1, num_e],
                strides: vec![1, 1],
            },
        )?;
        let input2_0e = self.reshape(&input2_0e, [1, 1, num_e])?;

        let input2_1o = self.slice(
            input2,
            SliceConfig {
                starts: vec![1, 0],
                limits: vec![4, num_e],
                strides: vec![1, 1],
            },
        )?;
        let input2_1o = self.reshape(&input2_1o, [3, 1, num_e])?;

        let input2_2e = self.slice(
            input2,
            SliceConfig {
                starts: vec![4, 0],
                limits: vec![9, num_e],
                strides: vec![1, 1],
            },
        )?;
        let input2_2e = self.reshape(&input2_2e, [5, 1, num_e])?;

        let input2_3o = self.slice(
            input2,
            SliceConfig {
                starts: vec![9, 0],
                limits: vec![16, num_e],
                strides: vec![1, 1],
            },
        )?;
        let input2_3o = self.reshape(&input2_3o, [7, 1, num_e])?;

        let weight_0e_0e = self.slice(
            weight,
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![num_k, num_e],
                strides: vec![1, 1],
            },
        )?;
        let weight_0e_0e = self.reshape(&weight_0e_0e, [num_k, num_e])?;

        let weight_0e_1o = self.slice(
            weight,
            SliceConfig {
                starts: vec![num_k, 0],
                limits: vec![num_k * 2, num_e],
                strides: vec![1, 1],
            },
        )?;
        let weight_0e_1o = self.reshape(&weight_0e_1o, [num_k, num_e])?;

        let weight_0e_2e = self.slice(
            weight,
            SliceConfig {
                starts: vec![num_k * 2, 0],
                limits: vec![num_k * 3, num_e],
                strides: vec![1, 1],
            },
        )?;
        let weight_0e_2e = self.reshape(&weight_0e_2e, [num_k, num_e])?;

        let weight_0e_3o = self.slice(
            weight,
            SliceConfig {
                starts: vec![num_k * 3, 0],
                limits: vec![num_k * 4, num_e],
                strides: vec![1, 1],
            },
        )?;
        let weight_0e_3o = self.reshape(&weight_0e_3o, [num_k, num_e])?;

        let output_0e_0e =
            self.einsum(&[&input1_0e, &input2_0e, &weight_0e_0e], "1ke,m1e,ke->mke")?;
        let output_0e_0e = self.reshape(&output_0e_0e, [num_k, num_e])?; // 0e

        let output_0e_1o =
            self.einsum(&[&input1_0e, &input2_1o, &weight_0e_1o], "1ke,m1e,ke->mke")?;
        let output_0e_1o = self.reshape(&output_0e_1o, [3 * num_k, num_e])?; // 1o

        let output_0e_2e =
            self.einsum(&[&input1_0e, &input2_2e, &weight_0e_2e], "1ke,m1e,ke->mke")?;
        let output_0e_2e = self.reshape(&output_0e_2e, [5 * num_k, num_e])?; // 2e

        let output_0e_3o =
            self.einsum(&[&input1_0e, &input2_3o, &weight_0e_3o], "1ke,m1e,ke->mke")?;
        let output_0e_3o = self.reshape(&output_0e_3o, [7 * num_k, num_e])?; // 3o

        self.concatenate(
            &[&output_0e_0e, &output_0e_1o, &output_0e_2e, &output_0e_3o],
            0,
        ) // [16 * num_k, num_e]
    }
}
