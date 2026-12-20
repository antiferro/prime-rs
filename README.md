# MACE inference engine built on tenferro

I built a [MACE](https://github.com/ACEsuit/mace) inference engine from scratch.

It’s built on [tenferro](https://github.com/tensor4all/tenferro-rs), a Rust-native tensor library.

> [!NOTE]
> I’m still actively working on this project.
> It has rough edges and _a lot_ of missing features.
> **I don’t recommend using this project for an actual molecular study!**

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

```sh
curl --output model.model --location https://github.com/ACEsuit/mace-foundations/releases/download/mace_mp_0/2023-12-10-mace-128-L0_energy_epoch-249.model
```

### Step 4: Convert the model to a Safetensors file

The `.model` model is a Python Pickle checkpoint.
We’ll convert it to a `.safetensors` model with Python, so that the Rust engine can load it.

First, we’ll set up a Python virtual environment.
Please use Python <3.15, otherwise `h5py` fails to build at least on my environment.
Although the code snippets below use Python’s built-in `venv`, `uv` or other package managers for Python might work too.

```sh
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Then, convert the model.

```sh
.venv/bin/python converter.py model.model model.safetensors
```

### Step 5: Run

Let’s evaluate the molecular energy and forces for each atom of a water molecule.

```sh
cargo run --release -- model.safetensors water.xyz output.xyz
```

## Development

This is a hobby project of mine I started from scratch.

- 2026-11-04: I started working on this project.
- 2026-12-20: The engine finally can work from start to end.

I referred the source code of <https://github.com/ACEsuit/mace> and e3nn to build this engine.
Thanks to the authors of MACE and e3nn.

This project is possible thanks to tenferro.
tenferro's correctness, nn operations, einsum, eager autodiff, etc. really helped.

Thanks to llmlip.rs for inspiration: the idea of crating third-party inference engine for MACE, in Rust.
Note that I did not take any code from llmlip.rs.

I’m studying machine learning interatomic potential (MLIP) at university.
I use generative AI to aid studying it: coding, reading papers (<https://arxiv.org/abs/2205.06643>, etc.), discussion, etc.

Although I wrote above that I use generative AI to code for my MLIP research, this project (prime-rs) and one of my other project ([xyz-js](https://github.com/antiferro/xyz-js), `.xyz` visualizer in JavaScript) are _the exception_: I did _not_ use generative AI to write code for the two projects.
The two are my hobby projects.

I did _not_ use generative AI to write code for this project.
_writing code for this project_ includes, but is not limited to: writing `src/*.rs`, `*.py`, `Cargo.toml`, `requirements.txt`, `.gitignore`, `water.xyz`, and `README.md`; searching and reading documentation of tenferro, Rust, MACE, e3nn, ASE, PyTorch, Python, etc.; reading and debugging the original MACE implementation (mace-torch) and e3nn; any other tasks related to coding (managing git, running shell, etc.)
