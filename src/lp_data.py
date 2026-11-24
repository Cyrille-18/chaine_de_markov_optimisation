"""Types de données utilisés pour représenter un problème linéaire."""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class StandardFormLP:
    """Contient un PL sous la forme min(c.T @ x) avec A @ x = b et x >= 0.

    c : coefficients de la fonction objectif ; A : matrice des contraintes ;
    b : seconds membres. Ces données sont transmises à ``linprog``.
    """

    c: np.ndarray
    A: sp.csr_matrix
    b: np.ndarray


@dataclass(frozen=True)
class LPResult:
    """Résultat de la résolution d'un problème linéaire."""

    success: bool
    status: int
    message: str
    x: np.ndarray | None
    objective: float | None
    delta: sp.csr_matrix | None
    G_hat: sp.csr_matrix | None
    iterations: int
