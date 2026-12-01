"""Construction simple du problème linéaire de modification de la chaîne de Markov.

Les variables sont séparées en six blocs de même taille :
``Delta+``, ``Delta-``, ``t``, ``e1``, ``e2`` et ``e3``.
On cherche ``Delta = Delta+ - Delta-`` afin de minimiser ``sum(t)``.

Les vecteurs t, e1, e2 et e3 servent à écrire les contraintes suivantes avec
des égalités et des variables toujours positives :

* ``t >= Delta`` et ``t >= -Delta`` ;
* ``G + Delta >= 0`` ;
* chaque ligne de ``G + Delta`` vaut 1 ;
* ``G + Delta`` a pour distribution cible ``mu_hat``.
"""

import numpy as np
import scipy.sparse as sp

from .data_loader import RoadNetwork
from .lp_data import StandardFormLP


VARIABLE_BLOCKS = ("delta_plus", "delta_minus", "t", "e1", "e2", "e3")


def target_distribution(mu: np.ndarray, epsilon: float) -> np.ndarray:
    """Retourne ``mu_hat = (1-epsilon) mu + epsilon/n``."""
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError(f"epsilon doit être dans [0, 1], reçu {epsilon}")
    return (1 - epsilon) * mu + epsilon / mu.size


def allowed_entries(G: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """Retourne les positions autorisées : entrées positives de G et boucles."""
    identity = sp.identity(G.shape[0], dtype=int, format="csr")
    pattern = ((G > 0).astype(int) + identity).tocsr()
    pattern.sort_indices()
    entries = pattern.tocoo()
    return entries.row.astype(int), entries.col.astype(int)


class StationaryDistributionLP:
    """Modèle linéaire permettant de rapprocher G de mu_hat."""

    def __init__(self, network: RoadNetwork, epsilon: float):
        self.network = network
        self.epsilon = epsilon
        self.mu_hat = target_distribution(network.mu, epsilon)
        self.rows, self.cols = allowed_entries(network.G)
        self.g_omega = np.asarray(network.G[self.rows, self.cols]).ravel()

    @property
    def n(self) -> int:
        return self.network.n

    @property
    def m(self) -> int:
        return self.rows.size

    @property
    def num_variables(self) -> int:
        return len(VARIABLE_BLOCKS) * self.m

    @property
    def num_constraints(self) -> int:
        return 3 * self.m + 2 * self.n

    def block_slice(self, name: str) -> slice:
        """Retourne la portion du vecteur x correspondant au bloc demandé."""
        if name not in VARIABLE_BLOCKS:
            raise ValueError(
                f"bloc inconnu : {name}. "
                f"Choix possibles : {', '.join(VARIABLE_BLOCKS)}"
            )
        start = VARIABLE_BLOCKS.index(name) * self.m
        return slice(start, start + self.m)

    def _row_sum_matrix(self) -> sp.csr_matrix:
        """Somme les entrées Delta dans chaque ligne."""
        columns = np.arange(self.m)
        return sp.csr_matrix(
            (np.ones(self.m), (self.rows, columns)),
            shape=(self.n, self.m),
        )

    def _stationarity_matrix(self) -> sp.csr_matrix:
        """Construit F telle que F @ Delta = mu_hat.T @ Delta."""
        columns = np.arange(self.m)
        return sp.csr_matrix(
            (self.mu_hat[self.rows], (self.cols, columns)),
            shape=(self.n, self.m),
        )

    def build(self) -> StandardFormLP:
        """Construit les tableaux c, A et b de la forme standard."""
        m, n = self.m, self.n
        identity_m = sp.identity(m, format="csr")
        zero_m = sp.csr_matrix((m, m))
        zero_n_m = sp.csr_matrix((n, m))

        row_sum = self._row_sum_matrix()
        stationarity = self._stationarity_matrix()

        # Les cinq lignes suivantes sont les contraintes du modèle.
        A = sp.bmat([
            [-identity_m,  identity_m, identity_m, -identity_m, zero_m, zero_m],
            [ identity_m, -identity_m, identity_m, zero_m,     -identity_m, zero_m],
            [ identity_m, -identity_m, zero_m,      zero_m,     zero_m, -identity_m],
            [ row_sum,   -row_sum,   zero_n_m,   zero_n_m,   zero_n_m, zero_n_m],
            [ stationarity, -stationarity, zero_n_m, zero_n_m, zero_n_m, zero_n_m],
        ], format="csr")

        b = np.concatenate([
            np.zeros(2 * m),
            -self.g_omega,
            np.zeros(n),
            self.mu_hat - self.network.G.T @ self.mu_hat,
        ])

        c = np.zeros(self.num_variables)
        c[self.block_slice("t")] = 1.0

        return StandardFormLP(c=c, A=A, b=b)

    def delta_from_x(self, x: np.ndarray) -> sp.csr_matrix:
        """Reconstruit la matrice Delta = Delta+ - Delta-."""
        delta = (
            x[self.block_slice("delta_plus")]
            - x[self.block_slice("delta_minus")]
        )
        return sp.csr_matrix(
            (delta, (self.rows, self.cols)),
            shape=(self.n, self.n),
        )
