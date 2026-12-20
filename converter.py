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

    """
    safe_globals = [
        mace.modules.models,
        mace.modules.blocks,
        e3nn.o3._linear.Linear,
    ]
    with torch.serialization.safe_globals(safe_globals):
        model = torch.load(args.model_path, map_location="cpu", weights_only=True)
    """

    # TODO: Warning! for future me!
    # The line below (weights_only=False) is
    # generally considered "dangerous"
    # since it unpickles the python code
    # embedded into the .model file
    # that means, if a person with malcious intent
    # distributed the file and I load it,
    # Python will execute arbitrary code!
    # However, I trust the authors of MACE-MP-0a-small model
    # which I'm using for testing this converter code,
    # so I'm leaving weights_only to False.
    # The recommended solution
    # according to the error message of pytorch is
    # to use weights_only=True
    # and use torch.serialization.safe_globals.
    # That's TODO for future me!

    safe_globals = [
    ]
    sgs = []

    while True:
        try:
            with torch.serialization.safe_globals(safe_globals):
                model = torch.load(args.in_path, map_location="cpu", weights_only=True)
        except Exception as e:
            r = str(e)
            x = re.search(r"GLOBAL ([A-Za-z0-9._]*)", r)
            print(f"\x1b[33m{x[1]}\x1b[39m")
            sgs.append(x[1])
            eval(f"safe_globals.append({x[1]})") # eval is evil!
        else:
            break

    print(f"\x1b[33m{len(safe_globals)}\x1b[39m")

    for sg in sorted(sgs):
        print(f"\x1b[32m{sg}\x1b[39m");

    print(dir(mace.modules.blocks))

    for sg in sorted(torch.serialization.get_unsafe_globals_in_checkpoint(args.in_path)):
        print(f"\x1b[32m{sg}\x1b[39m");
    # same


    # TODO: Should I load scalars like r_max as tenferro or f64?
    """
    tensors = {
        "atomic_numbers": model.atomic_numbers,
        "r_max": model.r_max,
        "scale_shift_scale": model.scale_shift.scale,
        "scale_shift_shift": model.scale_shift.shift,
    }
    safetensors.torch.save_file(model, args.out_path)
    """

    tensors = dict(model.named_parameters()) | dict(model.named_buffers())

    # pprint(tensors)
    safetensors.torch.save_file(tensors, args.out_path)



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
