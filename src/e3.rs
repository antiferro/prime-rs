use std::iter::zip;

use tenferro_ad::{EagerSession, EagerTensor};
use tenferro_einsum::EagerEinsumOps;
use tenferro_runtime::{GatherConfig, SliceConfig};

use crate::model::Layer;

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
    ///
    /// ```text
    /// 1Kx0e x 1x0e -> 1K0e
    /// 1Kx0e x 1x1o ->        1K1o
    /// 1Kx0e x 1x2e ->               1K2e
    /// 1Kx0e x 1x3o ->                      1K3o
    ///                 1K0e + 1K1o + 1K2e + 1K3o
    /// ```
    fn e3_product_14(
        &mut self,
        input1: &EagerTensor,
        input2: &EagerTensor,
        weight: &EagerTensor,
        num_k: usize,
        num_e: usize,
    ) -> tenferro_ad::Result<EagerTensor>;

    /// Performs a special case of `e3nn.o3.TensorProduct`:
    /// `1Kx0e+1Kx1o x 1x0e+1x1o+1x2e+1x3o -> 2Kx0e+3Kx1o+3Kx2e+2Kx3o`
    ///
    /// ```text
    /// 1Kx0e x 1x0e -> 1K0e
    /// 1Kx0e x 1x1o ->        1K1o
    /// 1Kx0e x 1x2e ->               1K2e
    /// 1Kx0e x 1x3o ->                      1K3o
    /// 1Kx1o x 1x0e ->        1K1o
    /// 1Kx1o x 1x1o -> 1K0e +(1K1e)+ 1K2o
    /// 1Kx1o x 1x2e ->        1K1o +(1K2o)+ 1K3o
    /// 1Kx1o x 1x3o ->               1K2e +(1K3e)+(1K4e)
    ///                 2K0e + 3K1o + 3K2o + 2K3o
    /// ```
    fn e3_product_24(
        &mut self,
        input1: &EagerTensor,
        input2: &EagerTensor,
        weight: &EagerTensor,
        num_k: usize,
        num_e: usize,
        layer: &Layer,
    ) -> tenferro_ad::Result<EagerTensor>;

    #[allow(clippy::too_many_arguments)] // TODO
    fn e3_product_0(
        &mut self,
        node_feats: &EagerTensor,
        weight3: &EagerTensor,
        weight2: &EagerTensor,
        weight1: &EagerTensor,
        indices: &EagerTensor,
        num_k: usize,
        layer: &Layer,
    ) -> tenferro_ad::Result<EagerTensor>;

    #[allow(clippy::too_many_arguments)] // TODO
    fn e3_product_1(
        &mut self,
        node_feats: &EagerTensor,
        weight3: &EagerTensor,
        weight2: &EagerTensor,
        weight1: &EagerTensor,
        indices: &EagerTensor,
        num_k: usize,
        num_i: usize,
        layer: &Layer,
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

    fn e3_product_24(
        &mut self,
        input1: &EagerTensor,
        input2: &EagerTensor,
        weight: &EagerTensor,
        num_k: usize,
        num_e: usize,
        layer: &Layer,
    ) -> tenferro_ad::Result<EagerTensor> {
        let c121 = layer
            .conv_tp_compiled_main_left_right_w3j_1_2_1
            .as_ref()
            .unwrap(); // [3, 5, 3]
        let c112 = layer
            .conv_tp_compiled_main_left_right_w3j_1_1_2
            .as_ref()
            .unwrap(); // [5, 3, 3]
        let c132 = layer
            .conv_tp_compiled_main_left_right_w3j_1_3_2
            .as_ref()
            .unwrap(); // [5, 7, 3]
        let c123 = layer
            .conv_tp_compiled_main_left_right_w3j_1_2_3
            .as_ref()
            .unwrap(); // [7, 5, 3]

        macro_rules! slice {
            ($starts:expr, $limits:expr) => {
                SliceConfig {
                    starts: $starts,
                    limits: $limits,
                    strides: vec![1, 1],
                }
            };
        }

        let a0 = self.slice(input1, slice!(vec![0, 0], vec![num_k, num_e]))?;
        let a0 = self.reshape(&a0, [1, num_k, num_e])?;

        let a1 = self.slice(input1, slice!(vec![num_k, 0], vec![4 * num_k, num_e]))?;
        let a1 = self.reshape(&a1, [3, num_k, num_e])?;

        let b0 = self.slice(input2, slice!(vec![0, 0], vec![1, num_e]))?;
        let b0 = self.reshape(&b0, [1, 1, num_e])?;

        let b1 = self.slice(input2, slice!(vec![1, 0], vec![4, num_e]))?;
        let b1 = self.reshape(&b1, [3, 1, num_e])?;

        let b2 = self.slice(input2, slice!(vec![4, 0], vec![9, num_e]))?;
        let b2 = self.reshape(&b2, [5, 1, num_e])?;

        let b3 = self.slice(input2, slice!(vec![9, 0], vec![16, num_e]))?;
        let b3 = self.reshape(&b3, [7, 1, num_e])?;

        let w000 = &self.slice(weight, slice!(vec![0, 0], vec![num_k, num_e]))?;
        let w111 = &self.slice(weight, slice!(vec![num_k, 0], vec![2 * num_k, num_e]))?;
        let w011 = &self.slice(weight, slice!(vec![2 * num_k, 0], vec![3 * num_k, num_e]))?;
        let w101 = &self.slice(weight, slice!(vec![3 * num_k, 0], vec![4 * num_k, num_e]))?;
        let w121 = &self.slice(weight, slice!(vec![4 * num_k, 0], vec![5 * num_k, num_e]))?;
        let w022 = &self.slice(weight, slice!(vec![5 * num_k, 0], vec![6 * num_k, num_e]))?;
        let w112 = &self.slice(weight, slice!(vec![6 * num_k, 0], vec![7 * num_k, num_e]))?;
        let w132 = &self.slice(weight, slice!(vec![7 * num_k, 0], vec![8 * num_k, num_e]))?;
        let w033 = &self.slice(weight, slice!(vec![8 * num_k, 0], vec![9 * num_k, num_e]))?;
        let w123 = &self.slice(weight, slice!(vec![9 * num_k, 0], vec![10 * num_k, num_e]))?;

        let o000 = &self.einsum(&[&a0, &b0, w000], "1ke,11e,ke->ke")?;

        let o111 = &self.einsum(&[&a1, &b1, w111], "mke,m1e,ke->ke")?;
        let o111 = &self.scale_real(o111, 1.0 / (3.0f64).sqrt())?;

        let o011 = &self.einsum(&[&a0, &b1, w011], "1ke,m1e,ke->mke")?;
        let o011 = &self.reshape(o011, [3 * num_k, num_e])?;

        let o101 = &self.einsum(&[&a1, &b0, w101], "Mke,11e,ke->Mke")?;
        let o101 = &self.reshape(o101, [3 * num_k, num_e])?;

        let o121 = &self.einsum(&[&a1, &b2, w121, c121], "Mke,m1e,ke,?mM->?ke")?;
        let o121 = &self.reshape(o121, [3 * num_k, num_e])?;
        let o121 = &self.scale_real(o121, (3.0f64).sqrt())?;

        let o022 = &self.einsum(&[&a0, &b2, w022], "1ke,m1e,ke->mke")?;
        let o022 = &self.reshape(o022, [5 * num_k, num_e])?;

        let o112 = &self.einsum(&[&a1, &b1, w112, c112], "Mke,m1e,ke,?mM->?ke")?;
        let o112 = &self.reshape(o112, [5 * num_k, num_e])?;
        let o112 = &self.scale_real(o112, (5.0f64).sqrt())?;

        let o132 = &self.einsum(&[&a1, &b3, w132, c132], "Mke,m1e,ke,?mM->?ke")?;
        let o132 = &self.reshape(o132, [5 * num_k, num_e])?;
        let o132 = &self.scale_real(o132, (5.0f64).sqrt())?;

        let o333 = &self.einsum(&[&a0, &b3, w033], "1ke,m1e,ke->mke")?;
        let o333 = &self.reshape(o333, [7 * num_k, num_e])?;

        let o123 = &self.einsum(&[&a1, &b2, w123, c123], "Mke,m1e,ke,?mM->?ke")?;
        let o123 = &self.reshape(o123, [7 * num_k, num_e])?;
        let o123 = &self.scale_real(o123, (7.0f64).sqrt())?;

        self.concatenate(
            &[o000, o111, o011, o101, o121, o022, o112, o132, o333, o123],
            0,
        )
    }

    fn e3_product_0(
        &mut self,
        node_feats: &EagerTensor,
        weight3: &EagerTensor,
        weight2: &EagerTensor,
        weight1: &EagerTensor,
        indices: &EagerTensor,
        num_k: usize,
        layer: &Layer,
    ) -> tenferro_ad::Result<EagerTensor> {
        // The ν=3 term in the paper
        let weight = &self.gather(
            weight3,
            indices,
            GatherConfig {
                offset_dims: vec![0, 1],
                collapsed_slice_dims: vec![2],
                start_index_map: vec![2],
                index_vector_dim: 1,
                slice_sizes: vec![num_k, 23, 1],
            },
        )?; // [num_k, 23, num_i]
        let u_matrix = &layer.symmetric_contractions_contractions_0_u_matrix_3; // [23, 16, 16, 16]
        let out = self.einsum(&[weight, u_matrix], "kηi,ηαβγ->αβγki")?; // [16, 16, 16, num_k, num_i]
        let out = self.einsum(&[node_feats, &out], "αki,αβγki->βγki")?; // [16, 16, num_k, num_i]

        // The ν=2 term in the paper
        let weight = &self.gather(
            weight2,
            indices,
            GatherConfig {
                offset_dims: vec![0, 1],
                collapsed_slice_dims: vec![2],
                start_index_map: vec![2],
                index_vector_dim: 1,
                slice_sizes: vec![num_k, 4, 1],
            },
        )?; // [num_k, 4, num_i]
        let u_matrix = &layer.symmetric_contractions_contractions_0_u_matrix_2; // [4, 16, 16]
        let c_tensor = self.einsum(&[weight, u_matrix], "kηi,ηαβ->αβki")?; // [16, 16, num_k, num_i]
        let out = self.add(&out, &c_tensor)?; // [16, 16, num_k, num_i]
        let out = self.einsum(&[node_feats, &out], "αki,αβki->βki")?; // [16, num_k, num_i]

        // The ν=1 term in the paper
        let weight = &self.gather(
            weight1,
            indices,
            GatherConfig {
                offset_dims: vec![0, 1],
                collapsed_slice_dims: vec![2],
                start_index_map: vec![2],
                index_vector_dim: 1,
                slice_sizes: vec![num_k, 1, 1],
            },
        )?; // [num_k, 1, num_i]
        let u_matrix = &layer.symmetric_contractions_contractions_0_u_matrix_1; // [1, 16]
        let c_tensor = self.einsum(&[weight, u_matrix], "kηi,ηα->αki")?; // [16, num_k, num_i]
        let out = self.add(&out, &c_tensor)?; // [16, num_k, num_i]
        self.einsum(&[node_feats, &out], "αki,αki->ki") // [num_k, num_i]
    }

    fn e3_product_1(
        &mut self,
        node_feats: &EagerTensor,
        weight3: &EagerTensor,
        weight2: &EagerTensor,
        weight1: &EagerTensor,
        indices: &EagerTensor,
        num_k: usize,
        num_i: usize,
        layer: &Layer,
    ) -> tenferro_ad::Result<EagerTensor> {
        // The ν=3 term in the paper
        let weight = &self.gather(
            weight3,
            indices,
            GatherConfig {
                offset_dims: vec![0, 1],
                collapsed_slice_dims: vec![2],
                start_index_map: vec![2],
                index_vector_dim: 1,
                slice_sizes: vec![num_k, 51, 1],
            },
        )?; // [num_k, 51, num_i]
        let u_matrix = &layer
            .symmetric_contractions_contractions_1_u_matrix_3
            .as_ref()
            .unwrap(); // [51, 16, 16, 16, 3]
        let out = self.einsum(&[weight, u_matrix], "kηi,ηαβγm->αβγmki")?; // [16, 16, 16, 3, num_k, num_i]
        let out = self.einsum(&[node_feats, &out], "αki,αβγmki->βγmki")?; // [16, 16, 3, num_k, num_i]

        // The ν=2 term in the paper
        let weight = &self.gather(
            weight2,
            indices,
            GatherConfig {
                offset_dims: vec![0, 1],
                collapsed_slice_dims: vec![2],
                start_index_map: vec![2],
                index_vector_dim: 1,
                slice_sizes: vec![num_k, 6, 1],
            },
        )?; // [num_k, 6, num_i]
        let u_matrix = &layer
            .symmetric_contractions_contractions_1_u_matrix_2
            .as_ref()
            .unwrap(); // [6, 16, 16, 3]
        let c_tensor = self.einsum(&[weight, u_matrix], "kηi,ηαβm->αβmki")?; // [16, 16, 3, num_k, num_i]
        let out = self.add(&out, &c_tensor)?; // [16, 16, 3, num_k, num_i]
        let out = self.einsum(&[node_feats, &out], "αki,αβmki->βmki")?; // [16, 3, num_k, num_i]

        // The ν=1 term in the paper
        let weight = &self.gather(
            weight1,
            indices,
            GatherConfig {
                offset_dims: vec![0, 1],
                collapsed_slice_dims: vec![2],
                start_index_map: vec![2],
                index_vector_dim: 1,
                slice_sizes: vec![num_k, 1, 1],
            },
        )?; // [num_k, 1, num_i]
        let u_matrix = &layer
            .symmetric_contractions_contractions_1_u_matrix_1
            .as_ref()
            .unwrap(); // [1, 16, 3]
        let c_tensor = self.einsum(&[weight, u_matrix], "kηi,ηαm->αmki")?; // [16, 3, num_k, num_i]
        let out = self.add(&out, &c_tensor)?; // [16, 3, num_k, num_i]
        let out = self.einsum(&[node_feats, &out], "αki,αmki->mki")?; // [3, num_k, num_i]
        self.reshape(&out, [3 * num_k, num_i]) // [3*num_k, num_i]
    }
}
