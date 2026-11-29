"""
Question 7 : la solution du solveur est-elle un sommet du polyèdre ?

Rappel du cours (forme standard  P = {x | Ax = b, x >= 0}) :
    x admissible est un SOMMET  <=>  les colonnes de A associées aux
    composantes NON NULLES de x sont linéairement indépendantes.
    (c'est la définition d'une "solution admissible de base")
"""
import numpy as np
from lp_model import charger_donnees, cible, resoudre_lp


def verifier_sommet(A, b, x, tol=1e-9, afficher=True):
    # x est-il bien admissible ?  (Ax = b et x >= 0)
    erreur_egalites = np.max(np.abs(A @ x - b))
    plus_petit_x = x.min()

    # le support : les positions où x est non nul
    support = np.where(x > tol)[0]
    k = len(support)

    # rang des colonnes du support
    A_support = A[:, support].toarray()
    rang_support = np.linalg.matrix_rank(A_support)

    # rang de A en entier (pour comparer)
    rang_A = np.linalg.matrix_rank(A.toarray())

    est_sommet = (rang_support == k)

    if afficher:
        print(f"Taille de A                              : {A.shape[0]} équations x {A.shape[1]} variables")
        print(f"Admissibilité : max |Ax - b| = {erreur_egalites:.2e},  plus petit x_i = {plus_petit_x:.2e}")
        print(f"Variables non nulles (support)           : {k}")
        print(f"Rang des colonnes du support             : {rang_support}")
        print(f"Rang de A                                : {rang_A}")
        print(f"Colonnes du support indépendantes ?      : {'OUI' if est_sommet else 'NON'}")
        print(f"=> la solution est {'un SOMMET' if est_sommet else 'PAS un sommet'} du polyèdre")
    return est_sommet, k, rang_support, rang_A


if __name__ == "__main__":
    G, mu = charger_donnees("data_small_roads.mat")
    eps = 0.25
    mu_hat = cible(mu, eps)

    for methode in ["highs-ds", "highs-ipm"]:
        print(f"\n===== méthode {methode}, epsilon = {eps} =====")
        Delta, res, (A, b, c, omega) = resoudre_lp(G, mu_hat, methode=methode)
        verifier_sommet(A, b, res.x)
