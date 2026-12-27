"""Debug models"""

from argparse import ArgumentParser
from pathlib import Path
from warnings import catch_warnings

with catch_warnings(action="ignore"):
    from mace.calculators import mace_mdp, mace_mp, mace_off


class Debug:
    def __init__(self) -> None:
        parser = ArgumentParser()
        parser.add_argument("path", type=Path)
        args = parser.parse_args()

        self._path = args.path

    def run(self) -> None:
        self._path.mkdir(exist_ok=True)

        self._print_mp("small")
        self._print_mp("medium")
        self._print_mp("large")

        self._print_mp("small-0b")
        self._print_mp("medium-0b")

        self._print_mp("small-0b2")
        self._print_mp("medium-0b2")
        self._print_mp("large-0b2")

        self._print_mp("medium-0b3")

        self._print_mp("medium-mpa-0")

        self._print_mp("small-omat-0")
        self._print_mp("medium-omat-0")

        self._print_mp("mace-matpes-pbe-0")
        self._print_mp("mace-matpes-r2scan-0")

        # mh-0: "Head keyword was not provided, [...]"
        # mh-1: "Head keyword was not provided, [...]"

        self._print_off("small")
        self._print_off("medium")
        self._print_off("large")

    def _print_mp(self, model_name: str) -> None:
        with catch_warnings(action="ignore"):
            calc = mace_mp(model=model_name, default_dtype="float64")
        model = calc.models[0]
        self._print_model(f"mp_{model_name}", model)

    def _print_off(self, model_name: str) -> None:
        with catch_warnings(action="ignore"):
            calc = mace_off(model=model_name, default_dtype="float64")
        model = calc.models[0]
        self._print_model(f"off_{model_name}", model)

    def _print_model(self, file_name: str, model) -> None:
        with open(self._path.joinpath(f"{file_name}_arch.txt"), "w") as file:
            print(model, file=file)

        with open(self._path.joinpath(f"{file_name}_tens.txt"), "w") as file:
            print("# parameters", file=file)
            for name, tensor in sorted(model.named_parameters()):
                print(
                    f"{name:64} {list(tensor.shape)!r:32} {tensor.is_contiguous()!r:5}",
                    file=file,
                )
            print("# buffers", file=file)
            for name, tensor in sorted(model.named_buffers()):
                print(
                    f"{name:64} {list(tensor.shape)!r:32} {tensor.is_contiguous()!r:5}",
                    file=file,
                )

        # "module 'matplotlib.cm' has no attribute 'get_cmap'"
        # Workaround: `uv pip install --upgrade 'matplotlib<3.11'
        for i, interaction in enumerate(model.interactions):
            fig, _ = interaction.conv_tp.visualize()
            fig.suptitle(interaction.conv_tp, fontsize=8)
            fig.savefig(self._path.joinpath(f"{file_name}_{i}.png"))
            fig.clf()


if __name__ == "__main__":
    Debug().run()
