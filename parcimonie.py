"""
Question 6 : la solution Delta* est-elle creuse ?
"""
import numpy as np
import scipy.sparse as sp
from lp_model import charger_donnees, cible, resoudre_lp, construire_omega


def analyser_parcimonie(G, Delta, tol=1e-9, afficher=True):
    omega = construire_omega(G)
    taille_omega = len(omega)                      # |Omega| = 672

    D = sp.coo_matrix(Delta)
    valeurs = np.abs(D.data)
    non_nulles = valeurs > tol                     # on ignore les valeurs <= tol (bruit)
    nb_non_nul = int(non_nulles.sum())
    pourcentage = 100 * nb_non_nul / taille_omega

    # détail : routes existantes / "rester sur place"
    diag = (D.row == D.col) & non_nulles
    nb_diag = int(diag.sum())
    nb_routes = nb_non_nul - nb_diag
    nb_routes_possibles = taille_omega - G.shape[0]   # 672 - 200 = 472 routes existantes

    # concentration : quelle part du coût total portent les plus grosses modifications ?
    tri = np.sort(valeurs[non_nulles])[::-1]
    part_top10 = tri[:10].sum() / tri.sum() * 100
    part_top50 = tri[:50].sum() / tri.sum() * 100

    if afficher:
        print(f"Transitions autorisées |Omega|        : {taille_omega}")
        print(f"Entrées non nulles de Delta* (> {tol:g}) : {nb_non_nul}  ({pourcentage:.1f} % de |Omega|)")
        print(f"   dont routes existantes modifiées    : {nb_routes} sur {nb_routes_possibles}")
        print(f"   dont 'rester sur place' modifiées   : {nb_diag} sur {G.shape[0]}")
        print(f"Entrées nulles                          : {taille_omega - nb_non_nul}  ({100 - pourcentage:.1f} %)")
        print(f"Part de ||Delta||_1 portée par les 10 plus grosses modifications : {part_top10:.1f} %")
        print(f"Part de ||Delta||_1 portée par les 50 plus grosses modifications : {part_top50:.1f} %")
    return nb_non_nul, pourcentage


if __name__ == "__main__":
    G, mu = charger_donnees("data_small_roads.mat")

    eps = 0.25
    Delta, res, _ = resoudre_lp(G, cible(mu, eps))
    print(f"epsilon = {eps}   ||Delta*||_1 = {res.fun:.4f}\n")
    analyser_parcimonie(G, Delta)

    # le résultat dépend-il du seuil choisi pour dire "nul" ?
    print("\nSensibilité au seuil :")
    for tol in [1e-12, 1e-9, 1e-6, 1e-4]:
        nb, pc = analyser_parcimonie(G, Delta, tol=tol, afficher=False)
        print(f"   seuil {tol:g} : {nb} entrées non nulles ({pc:.1f} %)")
