"""
Question 8 : sensibilité à la cible.

On résout le problème pour eps dans {0.05, 0.1, 0.25, 0.5, 0.75}, puis on trace :
   - la valeur optimale ||Delta*||_1 en fonction de eps
   - le nombre de transitions modifiées en fonction de eps
"""
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
from lp_model import charger_donnees, cible, resoudre_lp, construire_omega

EPSILONS = [0.05, 0.1, 0.25, 0.5, 0.75]
TOL = 1e-9


def etudier(G, mu, epsilons=EPSILONS):
    n = G.shape[0]
    taille_omega = len(construire_omega(G))
    resultats = []
    supports = {}
    for eps in epsilons:
        Delta, res, _ = resoudre_lp(G, cible(mu, eps))
        D = sp.coo_matrix(Delta)
        garde = np.abs(D.data) > TOL
        support = set(zip(D.row[garde].tolist(), D.col[garde].tolist()))
        supports[eps] = support
        resultats.append({
            "eps": eps,
            "cout": res.fun,                                   # ||Delta*||_1
            "nb_modif": len(support),                          # transitions modifiées
            "pct": 100 * len(support) / taille_omega,
            "grosses": int((np.abs(D.data[garde]) > 0.1).sum()),   # modifications > 0.1
            "masse_deplacee": 100 * res.fun / (2 * n),         # % moyen de la proba d'un état qui est déplacé
        })
    return resultats, supports


def afficher(resultats):
    print(f"{'eps':>5} {'||D||_1':>9} {'nb modif':>9} {'% de Omega':>11} {'|D|>0.1':>8} {'% masse déplacée':>17}")
    for r in resultats:
        print(f"{r['eps']:>5} {r['cout']:>9.4f} {r['nb_modif']:>9d} {r['pct']:>10.1f}% {r['grosses']:>8d} {r['masse_deplacee']:>16.1f}%")


def tracer(resultats, taille_omega, fichier="fig3_sensibilite.png"):
    eps = [r["eps"] for r in resultats]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

    ax[0].plot(eps, [r["cout"] for r in resultats], "o-")
    ax[0].set_xlabel("epsilon")
    ax[0].set_ylabel("valeur optimale ||Delta*||_1")
    ax[0].set_title("Coût de la modification")
    ax[0].grid(alpha=0.3)

    ax[1].plot(eps, [r["nb_modif"] for r in resultats], "o-", color="tab:red")
    ax[1].set_xlabel("epsilon")
    ax[1].set_ylabel("nombre de transitions modifiées")
    ax[1].axhline(taille_omega, color="gray", ls="--", lw=1, label=f"|Omega| = {taille_omega}")
    ax[1].set_ylim(0, taille_omega * 1.05)          # l'axe part de 0 pour ne pas exagérer la croissance
    ax[1].legend()
    ax[1].set_title("Nombre de transitions modifiées")
    ax[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(fichier, dpi=150)
    print("Figure enregistrée :", fichier)


if __name__ == "__main__":
    G, mu = charger_donnees("data_small_roads.mat")
    resultats, supports = etudier(G, mu)
    afficher(resultats)

    # les transitions modifiées pour un petit eps le restent-elles quand eps augmente ?
    print()
    e = EPSILONS
    for a, b in zip(e[:-1], e[1:]):
        commun = len(supports[a] & supports[b])
        print(f"eps {a} -> {b} : {commun} transitions modifiées dans les deux cas "
              f"({len(supports[a])} puis {len(supports[b])})")

    tracer(resultats, len(construire_omega(G)))
    plt.show()
