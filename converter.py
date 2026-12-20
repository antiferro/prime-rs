"""
PyTorch pickle (.model) to Safetensors (.safetensors) converter for the
MACE models
"""

from argparse import ArgumentParser
from pathlib import Path
from pprint import pprint
import re

import mace.modules
import e3nn.o3
import safetensors.torch
import torch


def _main() -> None:
    parser = ArgumentParser()
    parser.add_argument("in_path", type=Path, help="input .model file")
    parser.add_argument("out_path", type=Path, help="output .safetensors file")
    args = parser.parse_args()

    safe_globals = [
        e3nn.math._normalize_activation.normalize2mom,
        e3nn.nn._activation.Activation,
        e3nn.nn._fc.FullyConnectedNet,
        e3nn.nn._fc._Layer,
        e3nn.o3._irreps.Irrep,
        e3nn.o3._irreps.Irreps,
        e3nn.o3._irreps._MulIr,
        e3nn.o3._linear.Instruction,
        e3nn.o3._linear.Linear,
        e3nn.o3._spherical_harmonics.SphericalHarmonics,
        e3nn.o3._tensor_product._instruction.Instruction,
        e3nn.o3._tensor_product._sub.FullyConnectedTensorProduct,
        e3nn.o3._tensor_product._tensor_product.TensorProduct,
        mace.modules.blocks.AtomicEnergiesBlock,
        mace.modules.blocks.EquivariantProductBasisBlock,
        mace.modules.blocks.LinearNodeEmbeddingBlock,
        mace.modules.blocks.LinearReadoutBlock,
        mace.modules.blocks.NonLinearReadoutBlock,
        mace.modules.blocks.RadialEmbeddingBlock,
        mace.modules.blocks.RealAgnosticResidualInteractionBlock,
        mace.modules.blocks.ScaleShiftBlock,
        mace.modules.irreps_tools.reshape_irreps,
        mace.modules.models.ScaleShiftMACE,
        mace.modules.radial.BesselBasis,
        mace.modules.radial.PolynomialCutoff,
        mace.modules.symmetric_contraction.Contraction,
        mace.modules.symmetric_contraction.SymmetricContraction,
        torch.fx._symbolic_trace.Tracer,
        torch.fx.graph_module.reduce_graph_module,
        torch.nn.functional.silu,
        torch.nn.modules.container.ModuleList,
        torch.nn.modules.container.ParameterList,
    ]

    with torch.serialization.safe_globals(safe_globals):
        model = torch.load(args.in_path, map_location="cpu", weights_only=True)

    tensors = dict(model.named_parameters()) | dict(model.named_buffers())

    safetensors.torch.save_file(tensors, args.out_path)

    print("Model converted successfully.")
    print(f"{args.in_path} → {args.out_path}")


if __name__ == "__main__":
    _main()

# `python3 -m venv .venv; .venv/bin/pip insntall -r requirements.txt` (the Python is v3.15) fails because `h5py` fails to build.
# Workaround: Use `python3.14` instead. It works somehow. Perhaps `uv` works too?
#
# With python3.14 I get an error originated from e3nn. "AttributeError: module 'torch.jit' has no attribute 'script'"
# Then I run `.venv/bin/pip install --upgrade e3nn`
#
# According to https://github.com/ACEsuit/mace/blob/develop/setup.cfg
# "torch 2.16 no longer exports torch.jit.sript, .... e3nn 0.4.4 calls torch.jit.script at import..."
#
# Wow, the comment on the setup.cfg I mentioned was written JUST 3 days ago (today is 2026-12-20)!
# So, maybe Pypi hasn't synced and I get the "not torch.jit error"
