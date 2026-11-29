"""Vérification et visualisation des résultats du problème."""

from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

from .model import StationaryDistributionLP


class SensitivityResult(TypedDict):
    """Données d'une résolution pour une valeur de epsilon.

    Champs :
        epsilon : paramètre de la distribution cible
        objective : valeur optimale de la norme ℓ1
        count : nombre d'entrées modifiées
    """
    epsilon: float
    objective: float
    count: int

TOP_STATE_COUNT = 10
TOP_TRANSITION_COUNT = 15
MODIFIED_THRESHOLD = 1e-7
TRANSITION_THRESHOLD = 1e-8
FIGURE_DPI = 180


def verification_errors(
    G_hat: sp.csr_matrix,
    mu_hat: np.ndarray,
) -> dict[str, float]:
    """
    Calcule les erreurs de positivité, de somme des lignes et de stationnarité.

    Paramètres :
        G_hat   matrice de transition adaptée
        mu_hat  distribution stationnaire cible
    """
    minimum = float(G_hat.data.min()) if G_hat.nnz else 0.0
    row_sums = np.asarray(G_hat.sum(axis=1)).ravel()
    stationarity_residual = np.asarray(mu_hat @ G_hat).ravel() - mu_hat

    return {
        "positivity": max(0.0, -minimum),
        "row_sum": float(np.max(np.abs(row_sums - 1.0))),
        "stationarity": float(np.max(np.abs(stationarity_residual))),
    }


def print_verification(errors: dict[str, float]) -> None:
    """
    Affiche les erreurs de vérification en notation scientifique.

    Paramètres :
        errors  dictionnaire retourné par ``verification_errors``
    """
    print("Vérification de G_hat = G + Delta*")
    print(f"  positivité : {errors['positivity']:.3e}")
    print(f"  somme des lignes : {errors['row_sum']:.3e}")
    print(f"  stationnarité : {errors['stationarity']:.3e}")


def top_modified_transitions(
    problem: StationaryDistributionLP,
    delta: sp.csr_matrix,
    limit: int = TOP_TRANSITION_COUNT,
    threshold: float = TRANSITION_THRESHOLD,
) -> list[tuple[str, str, float]]:
    """
    Retourne les transitions les plus modifiées, par ordre décroissant.

    Paramètres :
        problem    modèle contenant le réseau et les noms des villes
        delta      matrice creuse de perturbation
        limit      nombre maximal de transitions
        threshold  seuil minimal de modification absolue
    """
    coo = delta.tocoo()
    transitions = [
        (
            problem.network.city_names[row],
            problem.network.city_names[col],
            float(value),
        )
        for row, col, value in zip(coo.row, coo.col, coo.data)
        if abs(value) > threshold
    ]
    transitions.sort(key=lambda item: abs(item[2]), reverse=True)
    return transitions[:limit]


def save_visualizations(
    problem: StationaryDistributionLP,
    delta: sp.csr_matrix,
    output_dir: str | Path,
) -> list[Path]:
    """
    Enregistre les graphiques des distributions et des transitions modifiées.

    Paramètres :
        problem    modèle contenant le réseau et la distribution cible
        delta      matrice creuse de perturbation optimale
        output_dir dossier où enregistrer les images
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    distribution_path = output_dir / (
        f"distributions_epsilon_{problem.epsilon:.3f}.png"
    )
    transition_path = output_dir / (
        f"transitions_epsilon_{problem.epsilon:.3f}.png"
    )

    _save_distribution_chart(problem, distribution_path)
    _save_transition_chart(problem, delta, transition_path)
    return [distribution_path, transition_path]


def _save_distribution_chart(
    problem: StationaryDistributionLP,
    output_path: Path,
) -> None:
    """
    Enregistre le graphique comparant les distributions des états extrêmes.

    Paramètres :
        problem     modèle contenant les distributions et les noms des états
        output_path chemin du fichier image à créer
    """
    mu = problem.network.mu
    highest = np.argsort(mu)[-TOP_STATE_COUNT:][::-1]
    lowest = np.argsort(mu)[:TOP_STATE_COUNT]
    indices = np.concatenate((highest, lowest))
    positions = np.arange(indices.size)
    width = 0.38

    fig, axis = plt.subplots(figsize=(12, 7))
    axis.bar(
        positions - width / 2,
        mu[indices],
        width,
        label="Distribution actuelle µ",
    )
    axis.bar(
        positions + width / 2,
        problem.mu_hat[indices],
        width,
        label="Distribution cible µ̂",
    )
    axis.set_xticks(
        positions,
        [problem.network.city_names[index] for index in indices],
        rotation=45,
        ha="right",
    )
    axis.set_ylabel("Probabilité stationnaire")
    axis.set_title(
        f"µ et µ̂ pour epsilon = {problem.epsilon:.2f}"
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)


def _save_transition_chart(
    problem: StationaryDistributionLP,
    delta: sp.csr_matrix,
    output_path: Path,
) -> None:
    """
    Enregistre le graphique des transitions les plus modifiées.

    Paramètres :
        problem     modèle contenant les noms des états
        delta       matrice creuse de perturbation
        output_path chemin du fichier image à créer
    """
    transitions = top_modified_transitions(problem, delta)
    labels = [
        f"{origin} → {destination}"
        for origin, destination, _ in transitions
    ]
    values = [value for _, _, value in transitions]
    colors = ["tab:red" if value < 0 else "tab:blue" for value in values]
    positions = np.arange(len(labels))

    fig, axis = plt.subplots(figsize=(11, 7))
    axis.barh(positions, values, color=colors)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Modification Δ*")
    axis.set_title("Transitions les plus fortement modifiées")
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)


def count_modified_transitions(
    delta: sp.csr_matrix,
    threshold: float = MODIFIED_THRESHOLD,
) -> int:
    """
    Compte les entrées de Delta dont la valeur dépasse le seuil.

    Paramètres :
        delta      matrice creuse de perturbation
        threshold  seuil minimal de modification absolue
    """
    return int(np.count_nonzero(np.abs(delta.data) > threshold))


def save_sensitivity_chart(
    results: list[SensitivityResult],
    output_path: str | Path,
) -> Path:
    """
    Enregistre les courbes du coût et du nombre de modifications selon epsilon.

    Paramètres :
        results     résultats des résolutions, avec epsilon, objective et count
        output_path chemin du graphique à créer
    """
    if not results:
        raise ValueError("Il faut au moins un résultat pour tracer la sensibilité.")

    epsilons = [result["epsilon"] for result in results]
    objectives = [result["objective"] for result in results]
    counts = [result["count"] for result in results]

    fig, (cost_axis, count_axis) = plt.subplots(1, 2, figsize=(13, 5))
    cost_axis.plot(epsilons, objectives, "o-", color="tab:blue", linewidth=2)
    cost_axis.set_xlabel("epsilon")
    cost_axis.set_ylabel("||Δ*||₁")
    cost_axis.set_title("Coût minimal")
    cost_axis.grid(True, alpha=0.25)

    count_axis.plot(epsilons, counts, "o-", color="tab:red", linewidth=2)
    count_axis.set_xlabel("epsilon")
    count_axis.set_ylabel("Nombre de transitions modifiées")
    count_axis.set_title("Parcimonie")
    count_axis.grid(True, alpha=0.25)

    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)
    return output_path
