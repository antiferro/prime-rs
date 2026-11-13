"""PyTorch Pickle to Safetensors Converter for the MACE Models"""

from argparse import ArgumentParser
from pathlib import Path

import torch


def _main() -> None:
    parser = ArgumentParser()
    parser.add_argument("model_path", type=Path)
    args = parser.parse_args()

    model = torch.load(args.model_path, map_location="cpu", weights_only=True)
    model = torch.load(args.model_path, map_location="cpu", weights_only=True)
    print(model)

    # WeightsUnpickler error?
    # Do I need to "import" mace.modules.models.ScaleShiftMACE from the
    # mace code somehow???
    # Then how other "Pickle to something" converters work???


if __name__ == "__main__":
    _main()
