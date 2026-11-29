"""
verify.py  -  Question 4 : vérifier numériquement la solution Delta*.

On pose G_hat = G + Delta et on contrôle les 3 conditions du sujet :
    1)  G_hat >= 0                  (aucune probabilité négative)
    2)  G_hat · 1 = 1               (chaque ligne fait 100 %)
    3)  mu_hat^T G_hat = mu_hat^T   (mu_hat est bien la distribution stationnaire)
"""
import numpy as np
import scipy.sparse as sp


def verifier(G, Delta, mu_hat, afficher=True):
    n = G.shape[0]
    G_hat = sp.csr_matrix(G) + sp.csr_matrix(Delta)

    # positivité : on regarde la plus petite entrée de G_hat
    plus_petite = G_hat.min()                     # peut être -1e-17 à cause des arrondis
    erreur_positivite = max(0.0, -plus_petite)    # 0 si tout est >= 0

    # lignes : max sur les villes de |somme de la ligne - 1|
    sommes_lignes = np.asarray(G_hat @ np.ones(n)).ravel()
    erreur_lignes = np.max(np.abs(sommes_lignes - 1))

    # équilibre : max sur les villes de |(mu_hat^T G_hat)_j - mu_hat_j|
    mu_apres = np.asarray(G_hat.T @ mu_hat).ravel()
    erreur_equilibre = np.max(np.abs(mu_apres - mu_hat))

    if afficher:
        print("Vérification de G_hat = G + Delta*")
        print(f"  1) plus petite entrée de G_hat      : {plus_petite: .3e}   -> erreur de positivité = {erreur_positivite:.3e}")
        print(f"  2) max |G_hat·1 - 1|                : {erreur_lignes:.3e}")
        print(f"  3) max |mu_hat^T G_hat - mu_hat^T|  : {erreur_equilibre:.3e}")
    return erreur_positivite, erreur_lignes, erreur_equilibre


if __name__ == "__main__":
    from lp_model import charger_donnees, cible, resoudre_lp

    G, mu = charger_donnees("data_small_roads.mat")
    eps = 0.25
    mu_hat = cible(mu, eps)
    Delta, res, _ = resoudre_lp(G, mu_hat)
    print(f"epsilon = {eps},  ||Delta*||_1 = {res.fun:.4f}\n")
    verifier(G, Delta, mu_hat)
