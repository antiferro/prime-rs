use tenferro_ad::{EagerSession, EagerTensor};
use tenferro_einsum::EagerEinsumOps;
use tenferro_runtime::SliceConfig;

pub trait EagerE3Ops {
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
        input: &EagerTensor,
        weight: &EagerTensor,
        input_sizes: &[usize],
        output_sizes: &[usize],
        num_i: usize,
    ) -> tenferro_ad::Result<EagerTensor> {
        // 256x0e+384x1o+384x2e+256x3o -> 128x0e+128x1o+128x2e+128x3o

        let a0 = self.slice(
            input,
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![input_sizes[0], num_i],
                strides: vec![1, 1],
            },
        )?;
        let a0 = self.reshape(&a0, [1, input_sizes[0], num_i])?; // 2 = 2 (256/num_k) * 1 (l=0)

        let a1 = self.slice(
            input,
            SliceConfig {
                starts: vec![input_sizes[0], 0],
                limits: vec![input_sizes[0] + 3 * input_sizes[1], num_i],
                strides: vec![1, 1],
            },
        )?;
        let a1 = self.reshape(&a1, [3, input_sizes[1], num_i])?; // 9 = 3 (384/num_k) * 3 (l=1)

        let a2 = self.slice(
            input,
            SliceConfig {
                starts: vec![input_sizes[0] + 3 * input_sizes[1], 0],
                limits: vec![input_sizes[0] + 3 * input_sizes[1] + 5 * input_sizes[2], num_i],
                strides: vec![1, 1],
            },
        )?;
        let a2 = self.reshape(&a2, [5, input_sizes[2], num_i])?; // 15 = 3 (384/num_k) * 5 (l=2)

        let a3 = self.slice(
            input,
            SliceConfig {
                starts: vec![input_sizes[0] + 3 * input_sizes[1] + 5 * input_sizes[2], 0],
                limits: vec![input_sizes[0] + 3 * input_sizes[1] + 5 * input_sizes[2] + 7 * input_sizes[3], num_i],
                strides: vec![1, 1],
            },
        )?;
        let a3 = self.reshape(&a3, [7, input_sizes[3], num_i])?; // 14 = 2 (256/num_k) * 7 (l=3)

        // ~+~+~+~

        // b0 to b3: W_(k k~ η l) in the "Deep Dive" notebook (???)

        let b0 = self.slice(
            weight,
            SliceConfig {
                starts: vec![0],
                limits: vec![output_sizes[0] * input_sizes[0]],
                strides: vec![1],
            },
        )?;
        let b0 = self.reshape(&b0, [output_sizes[0], input_sizes[0]])?; // 2 (256/num_k)

        let b1 = self.slice(
            weight,
            SliceConfig {
                starts: vec![output_sizes[0] * input_sizes[0]],
                limits: vec![output_sizes[0] * input_sizes[0] + output_sizes[1] * input_sizes[1]],
                strides: vec![1],
            },
        )?;
        let b1 = self.reshape(&b1, [output_sizes[1], input_sizes[1]])?; // 3 (384/num_k)

        let b2 = self.slice(
            weight,
            SliceConfig {
                starts: vec![output_sizes[0] * input_sizes[0] + output_sizes[1] * input_sizes[1]],
                limits: vec![output_sizes[0] * input_sizes[0] + output_sizes[1] * input_sizes[1] + output_sizes[2] * input_sizes[2]],
                strides: vec![1],
            },
        )?;
        let b2 = self.reshape(&b2, [output_sizes[2], input_sizes[2]])?; // 3 (384/num_k)

        let b3 = self.slice(
            weight,
            SliceConfig {
                starts: vec![output_sizes[0] * input_sizes[0] + output_sizes[1] * input_sizes[1] + output_sizes[2] * input_sizes[2]],
                limits: vec![output_sizes[0] * input_sizes[0] + output_sizes[1] * input_sizes[1] + output_sizes[2] * input_sizes[2] + output_sizes[3] * input_sizes[3]],
                strides: vec![1],
            },
        )?;
        let b3 = self.reshape(&b3, [output_sizes[3], input_sizes[3]])?; // 2 (256/num_k)

        // =-=-=-=-=-=-=

        // let a0 = self.scale_real(&a0, 1.0 / (model.num_k as f64).sqrt())?; // [1, num_k, num_i]
        // let a1 = self.scale_real(&a1, 1.0 / (model.num_k as f64).sqrt())?; // [3, num_k, num_i]
        // let a2 = self.scale_real(&a2, 1.0 / (model.num_k as f64).sqrt())?; // [5, num_k, num_i]
        // let a3 = self.scale_real(&a3, 1.0 / (model.num_k as f64).sqrt())?; // [7, num_k, num_i]

        let a0 = self.scale_real(&a0, 1.0 / (input_sizes[0] as f64).sqrt())?; // [1, num_k, num_i]
        let a1 = self.scale_real(&a1, 1.0 / (input_sizes[1] as f64).sqrt())?; // [3, num_k, num_i]
        let a2 = self.scale_real(&a2, 1.0 / (input_sizes[2] as f64).sqrt())?; // [5, num_k, num_i]
        let a3 = self.scale_real(&a3, 1.0 / (input_sizes[3] as f64).sqrt())?; // [7, num_k, num_i]

        // =-=-=-=-=-=-=

        let x0 = self.einsum(&[&b0, &a0], "Kk,mki->mKi")?; // [1, num_k, num_i]
        let x1 = self.einsum(&[&b1, &a1], "Kk,mki->mKi")?; // [3, num_k, num_i]
        let x2 = self.einsum(&[&b2, &a2], "Kk,mki->mKi")?; // [5, num_k, num_i]
        let x3 = self.einsum(&[&b3, &a3], "Kk,mki->mKi")?; // [7, num_k, num_i]

        self.concatenate(&[&x0, &x1, &x2, &x3], 0)
    }
}

// tenferro v0.19 released!
