"""
Résolution du problème linéaire avec scipy.optimize.linprog (solveur HiGHS).

La forme standard construite par model.StationaryDistributionLP est passée à
linprog avec A_eq, b_eq et les bornes x >= 0. La solution est ensuite convertie
en Delta* et en matrice adaptée G_hat = G + Delta*.
"""

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from .model import StationaryDistributionLP
from .lp_data import LPResult


def solve(problem: StationaryDistributionLP, method: str = "highs-ds") -> LPResult:
    """
    Résout le PL associé à `problem`.

    Paramètres :
        problem  instance du problème (réseau + epsilon)
        method   méthode linprog : "highs-ds" (simplexe dual, défaut),
                 "highs-ipm" (points intérieurs) ou "highs" (automatique).
                 Le simplexe renvoie un sommet du polyèdre.

    Retour :
        LPResult
    """
    lp = problem.build()
    res = linprog(c=lp.c, A_eq=lp.A, b_eq=lp.b, bounds=(0, None), method=method)

    if not res.success:
        return LPResult(False, res.status, res.message, None, None, None, None, res.nit)

    delta = problem.delta_from_x(res.x)
    return LPResult(
        success=True,
        status=res.status,
        message=res.message,
        x=res.x,
        objective=float(res.fun),
        delta=delta,
        G_hat=sp.csr_matrix(problem.network.G + delta),
        iterations=res.nit,
    )
