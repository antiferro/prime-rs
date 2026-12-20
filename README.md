# MACE inference engine built on tenferro

I built a [MACE](https://github.com/ACEsuit/mace) inference engine from scratch.

It is built on [tenferro](https://github.com/tensor4all/tenferro-rs), a Rust-native tensor library.

> [!NOTE]
> I’m actively working on this project.
> It has rough edges and **a lot** of missing features.
> **I don’t recommend using this for actual molecular study!**

## Quickstart

### Step 1: Clone this repository

```sh
git clone https://github.com/krswm/prime
cd prime
```

### Step 2: Download the pretrained model

```sh
curl -JL https://github.com/ACEsuit/mace-foundations/releases/download/mace_mp_0/2023-12-10-mace-128-L0_energy_epoch-249.model -o model.model
```

### Step 3: Convert the model to a Safetensors file

The model is a Python pickle, which need to be converted to use in Rust.

```sh
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python converter.py model.model model.safetensors
```

### Step 4: Build

```sh
cargo build --release
```

### Step 5: Run

```sh
cargo run --release water.xyz model.safetensors output.xyz
```

## Development

This is a hobby project of mine I started from scratch.

- 2026-11-04: I started working on this project.
- 2026-12-20: The engine finally can work from start to end.

I referred the source code of <https://github.com/ACEsuit/mace> to build this engine.
I thank to the authors of MACE.

I’m working on machine learning interatomic potential at university.
I used generative AI to aid reading papers (<https://arxiv.org/abs/2205.06643>, etc.).

I did _not_ use generative AI to write code for this project.
_writing code for this project_ includes, but is not limited to: writing `src/*.rs`, `*.py`, `Cargo.toml`, `requirements.txt`, `water.xyz`, and `README.md`; searching and reading documentation of tenferro, Rust, MACE, ASE, Python, etc.; reading and debugging the original MACE implementation (mace-torch)
