"""
Point d'entrée en ligne de commande.

Charge le réseau, construit et résout le PL pour la valeur de epsilon donnée,
puis affiche les dimensions du problème et la valeur optimale ||Delta*||_1.


Options :
    --data     fichier de données (défaut : data/data_small_roads.mat)
    --epsilon  paramètre de la cible, dans [0, 1] (défaut : 0.1)
"""

import argparse
from pathlib import Path

from src.data_loader import load_network
from src.model import StationaryDistributionLP
from src.solver import solve

#: Fichier de données utilisé par défaut.
DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "data_small_roads.mat"


def parse_args() -> argparse.Namespace:
    """Lit les options --data et --epsilon de la ligne de commande."""
    parser = argparse.ArgumentParser(description="Adaptation d'un réseau à une distribution stationnaire cible.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="fichier .mat des données")
    parser.add_argument("--epsilon", type=float, default=0.1, help="paramètre de la cible mu_hat(eps)")
    return parser.parse_args()


def main() -> None:
    """Charge les données, résout le PL et affiche le résultat."""
    args = parse_args()
    network = load_network(args.data)
    problem = StationaryDistributionLP(network, args.epsilon)

    print(f"n = {problem.n} états, |Omega| = {problem.m} entrées modifiables")
    print(f"Forme standard : {problem.num_variables} variables, {problem.num_constraints} contraintes")
    print(f"epsilon = {args.epsilon}")

    result = solve(problem)
    print(f"Statut : {result.message}")
    if result.success:
        print(f"||Delta*||_1 = {result.objective:.6f}  ({result.iterations} itérations)")


if __name__ == "__main__":
    main()
