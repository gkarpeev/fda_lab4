"""Write the slide numbers from the laboratory 4 facts and compile the slides.

    python scripts/build_lab4_slides.py [--tectonic PATH]

No number is typed into ``slides/lab4_presentation.tex``: every one is a
macro of ``slides/lab4_numbers.tex``, written here from ``eqgraph.facts``
after the claims check has passed. The fonts are the DejaVu files shipped
with Matplotlib, as in laboratory 3; their location depends on the
machine, hence ``slides/lab4_fonts.tex`` is generated and not stored in
Git.
"""

import argparse
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib
from check_lab4_claims import check_claims

from eqgraph.facts import render

ROOT = Path(__file__).resolve().parents[1]
SLIDES = ROOT / "slides"
TEX = SLIDES / "lab4_presentation.tex"
FIGURES = ROOT / "results/lab4"
# Macro of the deck -> (fact, format spec). A fact name may hold another
# fact in braces: the exact check is quoted at the N of the network.
MACROS = {
    "Edges": ("edges", ""),
    "ModelsSynthetic": ("models_synthetic", ""),
    "ModelsLab": ("models_lab", ""),
    "ModelsOutside": ("models_outside", ""),
    "SamplesSynthetic": ("samples_synthetic", ""),
    "SamplesLab": ("samples_lab", ""),
    "SamplesOutside": ("samples_outside", ""),
    "Copies": ("copies", ""),
    "CopyLevels": ("copy_levels", ""),
    "PartTrain": ("part_train", ""),
    "PartValidation": ("part_validation", ""),
    "PartTest": ("part_test", ""),
    "Weight": ("stability_weight", "g"),
    "Structures": ("structures", ""),
    "ObjectiveSynthetic": ("objective_synthetic_with_stability", ".2f"),
    "ObjectiveLab": ("objective_lab_with_stability", ".2f"),
    "MainBeta": ("main_beta", "g"),
    "Draws": ("draws", ""),
    "BetaZeroSyntheticTrue": (
        "config_empty_beta0_synthetic_exact_truth",
        ".2f",
    ),
    "BetaZeroLabTrue": ("config_empty_beta0_lab_exact_truth", ".2f"),
    "BetaZeroSyntheticBest": (
        "config_empty_beta0_synthetic_exact_minimiser",
        ".2f",
    ),
    "BetaZeroLabBest": ("config_empty_beta0_lab_exact_minimiser", ".2f"),
    "BetaHalfSyntheticTrue": (
        "config_empty_beta05_synthetic_exact_truth",
        ".2f",
    ),
    "BetaHalfLabTrue": ("config_empty_beta05_lab_exact_truth", ".2f"),
    "BetaHalfSyntheticBest": (
        "config_empty_beta05_synthetic_exact_minimiser",
        ".2f",
    ),
    "BetaHalfLabBest": ("config_empty_beta05_lab_exact_minimiser", ".2f"),
    "BetaOneSyntheticTrue": (
        "config_empty_beta1_synthetic_exact_truth",
        ".2f",
    ),
    "BetaOneLabTrue": ("config_empty_beta1_lab_exact_truth", ".2f"),
    "BetaOneSyntheticBest": (
        "config_empty_beta1_synthetic_exact_minimiser",
        ".2f",
    ),
    "BetaOneLabBest": ("config_empty_beta1_lab_exact_minimiser", ".2f"),
    "ConditionSize": ("network_condition_size", ""),
    "Steps": ("network_steps", ""),
    "ForecastDraws": ("network_forecast_draws", ""),
    "ExactAtSteps": ("exact_empty_{network_steps}", ".3f"),
    "ExactControl": ("exact_control_{network_steps}", ".2f"),
    "RlcShare": ("rlc_share", ".0%"),
    "TestSyntheticNetwork": ("test_synthetic_network_exact_truth", ".2f"),
    "TestLabNetwork": ("test_lab_network_exact_truth", ".2f"),
    "TestSyntheticMinimiser": ("test_synthetic_minimiser_exact_truth", ".2f"),
    "TestLabMinimiser": ("test_lab_minimiser_exact_truth", ".2f"),
    "SameSyntheticNetwork": (
        "test_synthetic_network_same_graph_all_levels",
        ".2f",
    ),
    "SameLabNetwork": ("test_lab_network_same_graph_all_levels", ".2f"),
    "SameSyntheticMinimiser": (
        "test_synthetic_minimiser_same_graph_all_levels",
        ".2f",
    ),
    "SameLabMinimiser": ("test_lab_minimiser_same_graph_all_levels", ".2f"),
    "EulerNetwork": ("model_lab11_euler_network", ".2f"),
    "EulerNetworkMin": ("model_lab11_euler_network_min", ".2f"),
    "EulerNetworkMax": ("model_lab11_euler_network_max", ".2f"),
    "EulerMinimiser": ("model_lab11_euler_minimiser", ".2f"),
    "LevelTurbineBase": ("objective_level_lab02_turbine_0", ".2f"),
    "LevelTurbineLast": ("objective_level_lab02_turbine_3", ".2f"),
    "LevelMazeBase": ("objective_level_lab10_maze_0", ".2f"),
    "LevelMazeLast": ("objective_level_lab10_maze_3", ".2f"),
    "LevelHeatBase": ("objective_level_lab09_heat_0", ".2f"),
    "LevelHeatLast": ("objective_level_lab09_heat_3", ".2f"),
    "ModelTurbineNetwork": ("model_lab02_turbine_network", ".2f"),
    "ModelTurbineMinimiser": ("model_lab02_turbine_minimiser", ".2f"),
    "ModelMazeNetwork": ("model_lab10_maze_network", ".2f"),
    "ModelMazeMinimiser": ("model_lab10_maze_minimiser", ".2f"),
    "ModelHeatNetwork": ("model_lab09_heat_network", ".2f"),
    "ModelHeatMinimiser": ("model_lab09_heat_minimiser", ".2f"),
    "SeparationLabAuc": ("separation_lab_auc", ".2f"),
    "HeldRlc": ("held_lab_lab06_rlc_network", ".2f"),
    "HeldMaxwell": ("held_lab_lab04_maxwell_network", ".2f"),
    "RlcErrorA": ("rlc_error_a", ".1%"),
    "RlcErrorB": ("rlc_error_b", ".1%"),
    "RlcNoiseA": ("rlc_noise_ratio_a", ".2f"),
    "RlcNoiseB": ("rlc_noise_ratio_b", ".2f"),
    "CostRatio": ("cost_sampler_over_forecast_median", ".0f"),
}


def macro_texts(values):
    """Macro name -> its fact formatted for TeX; the percent sign of a
    percent format becomes a thin space and \\%."""
    texts = {}
    for macro, (fact, spec) in MACROS.items():
        text = render(f"[[{fact.format(**values)}:{spec}]]", values)
        texts[macro] = text.replace("%", r"\,\%")
    return texts


def write_numbers(texts):
    lines = ["% Written by scripts/build_lab4_slides.py; do not edit."]
    for name, text in texts.items():
        lines.append(rf"\newcommand{{\{name}}}{{{text}}}")
    (SLIDES / "lab4_numbers.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_fonts():
    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    path = f"Path={fonts}/, Extension=.ttf"
    families = {
        "DejaVuSans": (
            ("setsansfont", r"newfontfamily\cyrillicfontsf"),
            "BoldFont=DejaVuSans-Bold, ItalicFont=DejaVuSans-Oblique, "
            "BoldItalicFont=DejaVuSans-BoldOblique, Scale=0.88",
        ),
        "DejaVuSerif": (
            ("setmainfont", r"newfontfamily\cyrillicfont"),
            "BoldFont=DejaVuSerif-Bold, ItalicFont=DejaVuSerif-Italic, "
            "BoldItalicFont=DejaVuSerif-BoldItalic, Scale=0.88",
        ),
        "DejaVuSansMono": (
            ("setmonofont", r"newfontfamily\cyrillicfonttt"),
            "BoldFont=DejaVuSansMono-Bold, "
            "ItalicFont=DejaVuSansMono-Oblique, Scale=0.8",
        ),
    }
    lines = ["% Written by scripts/build_lab4_slides.py; machine-specific."]
    for family, (commands, shapes) in families.items():
        for command in commands:
            lines.append(rf"\{command}{{{family}}}[{path}, {shapes}]")
    (SLIDES / "lab4_fonts.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def check_figures(tex):
    """Every included figure must be an output of the executed notebook."""
    names = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    missing = [
        name for name in names if not (FIGURES / f"{name}.png").exists()
    ]
    if missing:
        raise SystemExit(
            "Run scripts/execute_lab4.py first; missing figures: "
            + ", ".join(missing)
        )
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tectonic", default=shutil.which("tectonic"))
    arguments = parser.parse_args()
    if arguments.tectonic is None:
        raise SystemExit(
            "tectonic not found; install it (conda install -c conda-forge "
            "tectonic) or pass --tectonic PATH"
        )
    values = check_claims(ROOT)
    names = check_figures(TEX.read_text(encoding="utf-8"))
    write_numbers(macro_texts(values))
    write_fonts()
    subprocess.run(
        [arguments.tectonic, "-X", "compile", TEX.name], cwd=SLIDES, check=True
    )
    print(f"Wrote {TEX.with_suffix('.pdf')} with {len(names)} figures")


if __name__ == "__main__":
    main()
