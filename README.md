# A MACE inference engine

I attempted to build a [MACE](https://github.com/ACEsuit/mace) inference engine from scratch.

> [!NOTE]
> This project is _not_ affiliated with [MACE](https://github.com/ACEsuit/mace) and [ACEsuit](https://github.com/ACEsuit).
>
> This project is _not_ affiliated with [tenferro](https://github.com/tensor4all/tenferro-rs) and [tensor4all](https://github.com/tensor4all).

> [!NOTE]
> I worked on this project just for educational puropose (for me).
> It has rough edges and _a lot_ of missing features.
> **I advise agaist using this project for an actual material study.**
>
> Instead, I recommend well-maintained MACE inference engines such as [mace-torch](https://github.com/ACEsuit/mace) and [llmlip.rs](https://github.com/mizukami-group/llmlip.rs).

## Quickstart

### Step 1: Clone this repository

```sh
git clone https://github.com/antiferro/prime-rs.git
cd prime-rs
```

### Step 2: Build

```sh
cargo build --release
```

### Step 3: Download the pretrained model

We’ll download the [MACE-MP-0a small](https://github.com/ACEsuit/mace-foundations) model.

First, we’ll set up a Python virtual environment.
Please use Python <3.15, otherwise `h5py` fails to build at least on my environment.
Although the code snippets below use Python’s built-in `venv`, `uv` or other package managers for Python might work too.

```sh
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Then, run the script.

```sh
.venv/bin/python convert.py small model.safetensors
```

### Step 4: Run

Let’s evaluate the molecular energy and forces for each atom of a water molecule.

```sh
cargo run --release -- model.safetensors water.xyz output.xyz
```

## Limitations of my engine

- I tested this engine only for MACE-MP-0a small, medium, and large. I hardcoded e3nn tensor products that are needed for the three models. This engine may simply fail if it encounter an e3nn tensor products with unimplemented combination of irreps.
- This engine can’t handle periodic boundary condition, thus essentially crystals are not supported. The information of PBC that’s present in an XYZ file will be simply ignored.
- This engine can evaluate only total energy and force vectors. Other physical properties such as stress are not supported.
- There are calculations involving Clebsch-Gordan coefficients during inference. For such calculations, this engine performs dense tensor multiplications. However, there may be computationally more efficent way to do so since CG coefficients are sparse tensors.
- This engine loads CG coefficients (as `w3j` and `U_matrix`) from the model file. They actually don’t need to be loaded per model since they’re mathematical constants.
- There are more limitations. There may be more limitations that I haven’t even noticed yet.

These limitations are _not_ because of the software stack this project depends on (Rust, tenferro, etc.) _but_ because of my coding skill.
Again, I advise agaist using this project for an actual material study.

## Credits

These are not formal academic acknowledgements.

- [mace-torch](https://github.com/ACEsuit/mace) for reference implementation. I wrote code for this project by studying the source code of mace-torch.
  - [_MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields_](https://arxiv.org/abs/2206.07697) (the MACE paper) for devising MACE. I wrote code for this project by referencing this paper.
  - [_Deep Dive into the MACE Architecture_](https://colab.research.google.com/drive/1AlfjQETV_jZ0JQnV5M3FGwAM2SGCl2aU) (a Jupyter Notebook) for teaching me the internal of MACE inference.
- [e3nn](https://github.com/e3nn/e3nn) for reference implementation. I wrote code for this project by studying the source code of e3nn.
- [_Equivariant Graph Neural Networks with e3nn_](https://molssi-ai.github.io/e3nn-course/book/intro.html) (a website) for teaching me the internal of e3nn.
- [llmlip.rs](https://github.com/mizukami-group/llmlip.rs) for inspiration: the idea of creating third-party MACE inference engine and doing so in Rust. Note that I did not take any code from llmlip.rs.
- [tenferro](https://github.com/tensor4all/tenferro-rs) for providing me a tensor library in Rust. tenferro’s autodiff really helped for the calculation of force vectors.

## Development

This is a hobby project of mine I started from scratch.

- 2026-11-04: I started working on this project.
- 2026-12-20: The engine finally can work from start to end.

I did not use generative AI to write code for this project.
