"""
Point d'entrée en ligne de commande.

Charge les données, résout le problème pour epsilon et affiche les résultats.
"""

import argparse
from pathlib import Path

from src.analysis import (
    SensitivityResult,
    count_modified_transitions,
    print_verification,
    save_sensitivity_chart,
    save_visualizations,
    top_modified_transitions,
    verification_errors,
)
from src.data_loader import RoadNetwork, load_network
from src.model import StationaryDistributionLP
from src.solver import solve

#: Fichier de données utilisé par défaut.
DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "data_small_roads.mat"


def parse_args() -> argparse.Namespace:
    """Lit les options --data et --epsilon de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description="Adaptation d'un réseau à une distribution stationnaire cible."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="fichier .mat des données",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.25,
        help="paramètre de la cible mu_hat(eps) (défaut : 0.25)",
    )
    return parser.parse_args()


def sensitivity_results(network: RoadNetwork) -> list[SensitivityResult]:
    """Résout le problème pour les cinq valeurs d'epsilon demandées."""
    results = []
    for epsilon in (0.05, 0.1, 0.25, 0.5, 0.75):
        problem = StationaryDistributionLP(network, epsilon)
        result = solve(problem)
        if not result.success:
            raise RuntimeError(
                f"Resolution impossible pour epsilon={epsilon}: {result.message}"
            )
        results.append(
            {
                "epsilon": epsilon,
                "objective": result.objective,
                "count": count_modified_transitions(result.delta),
            }
        )
    return results


def main() -> None:
    """Charge les données, résout le PL et affiche le résultat."""
    args = parse_args()
    network = load_network(args.data)
    problem = StationaryDistributionLP(network, args.epsilon)

    print(f"n = {problem.n} états, |Omega| = {problem.m} entrées modifiables")
    print(
        f"Forme standard : {problem.num_variables} variables, "
        f"{problem.num_constraints} contraintes"
    )
    print(f"epsilon = {args.epsilon}")

    result = solve(problem)
    print(f"Statut : {result.message}")
    if not result.success:
        raise RuntimeError(f"Échec de la résolution : {result.message}")

    print(
        f"||Delta*||_1 = {result.objective:.6f}  "
        f"({result.iterations} itérations)"
    )
    errors = verification_errors(result.G_hat, problem.mu_hat)
    print_verification(errors)

    top = top_modified_transitions(problem, result.delta)
    print("Transitions les plus fortement modifiées :")
    for origin, destination, value in top[:10]:
        print(f"  {origin} -> {destination}: Delta* = {value:+.6e}")

    plot_dir = Path(__file__).resolve().parent / "docs" / "results"
    paths = save_visualizations(problem, result.delta, plot_dir)
    sensitivities = sensitivity_results(network)
    paths.append(
        save_sensitivity_chart(
            sensitivities,
            plot_dir / "sensitivity.png",
        )
    )
    print("Figures enregistrées :")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
