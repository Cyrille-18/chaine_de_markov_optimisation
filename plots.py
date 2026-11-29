"""
 Question 5 : visualisation et interprétation.
"""
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import matplotlib.pyplot as plt

from lp_model import charger_donnees, cible, resoudre_lp


def _texte(x):
    while isinstance(x, np.ndarray):
        x = x.ravel()[0] if x.size > 0 else ""
    return str(x)


def charger_infos(chemin="data_small_roads.mat"):
    """Noms des villes + coordonnées (pour la carte)."""
    d = sio.loadmat(chemin)
    noms = [_texte(x) for x in np.asarray(d["city_names"]).ravel()]
    lat = np.asarray(d["lat"]).ravel()
    lon = np.asarray(d["lon"]).ravel()
    return noms, lat, lon


# tableau
def transitions_les_plus_modifiees(G, Delta, noms, k=10):
    G = sp.csr_matrix(G)
    coo = sp.coo_matrix(Delta)
    ordre = np.argsort(-np.abs(coo.data))[:k]
    print(f"\n{k} transitions les plus modifiées :")
    print(f"{'de':>22} -> {'vers':<22} {'G_ij':>7} {'Delta':>8} {'G_hat':>7}")
    for idx in ordre:
        i, j, dv = coo.row[idx], coo.col[idx], coo.data[idx]
        gij = G[i, j]
        vers = "(reste sur place)" if i == j else noms[j]
        print(f"{noms[i]:>22} -> {vers:<22} {gij:7.3f} {dv:+8.3f} {gij + dv:7.3f}")


# figure 1
def figure_mu(mu, mu_hat, noms, eps, fichier="fig1_mu_vs_muhat.png"):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))

    # a) nuage de points
    ax[0].scatter(mu, mu_hat, s=25)   # beaucoup de villes ont le même mu : les points se superposent
    maxi = max(mu.max(), mu_hat.max())
    ax[0].plot([0, maxi], [0, maxi], "k--", label="mu_hat = mu (aucun changement)")
    ax[0].set_xlabel("mu (trafic actuel)")
    ax[0].set_ylabel("mu_hat (trafic cible)")
    ax[0].set_title(f"mu contre mu_hat (eps = {eps})")
    ax[0].legend()

    # b) barres triées
    ordre = np.argsort(-mu)
    ax[1].bar(np.arange(len(mu)), mu[ordre], width=1.0, alpha=0.6, label="mu")
    ax[1].bar(np.arange(len(mu)), mu_hat[ordre], width=1.0, alpha=0.6, label="mu_hat")
    ax[1].axhline(1 / len(mu), color="k", ls="--", lw=1, label="1/n (égalité parfaite)")
    ax[1].set_xlabel("villes, triées par mu décroissant")
    ax[1].set_ylabel("proportion du trafic")
    ax[1].set_title("Villes triées par trafic actuel")
    ax[1].legend()

    plt.tight_layout()
    plt.savefig(fichier, dpi=150)
    print("Figure enregistrée :", fichier)


# figure 2
def figure_reseau(G, Delta, mu, mu_hat, lat, lon, eps, fichier="fig2_reseau.png"):
    coo_G = sp.coo_matrix(G)
    D = sp.csr_matrix(Delta)
    fig, ax = plt.subplots(figsize=(9, 7))

    for i, j in zip(coo_G.row, coo_G.col):             # routes inchangées en gris
        if D[i, j] == 0:
            ax.plot([lon[i], lon[j]], [lat[i], lat[j]], color="lightgray", lw=0.6, zorder=1)
    coo_D = sp.coo_matrix(D)
    for i, j, dv in zip(coo_D.row, coo_D.col, coo_D.data):   # routes modifiées en rouge
        if i != j:
            ax.plot([lon[i], lon[j]], [lat[i], lat[j]], color="red",
                    lw=0.5 + 6 * abs(dv), alpha=0.8, zorder=2)

    gain = mu_hat - mu                                  # bleu = gagne du trafic, orange = en perd
    sc = ax.scatter(lon, lat, c=gain, cmap="coolwarm_r", s=25, zorder=3,
                    vmin=-np.abs(gain).max(), vmax=np.abs(gain).max())
    plt.colorbar(sc, label="mu_hat - mu (bleu : gagne du trafic, rouge : en perd)")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(f"Réseau : routes modifiées en rouge (eps = {eps})")
    plt.tight_layout()
    plt.savefig(fichier, dpi=150)
    print("Figure enregistrée :", fichier)


if __name__ == "__main__":
    eps = 0.25
    G, mu = charger_donnees("data_small_roads.mat")
    noms, lat, lon = charger_infos("data_small_roads.mat")
    mu_hat = cible(mu, eps)
    Delta, res, _ = resoudre_lp(G, mu_hat)

    print(f"eps = {eps}, ||Delta*||_1 = {res.fun:.4f}")
    transitions_les_plus_modifiees(G, Delta, noms, k=10)
    figure_mu(mu, mu_hat, noms, eps)
    figure_reseau(G, Delta, mu, mu_hat, lat, lon, eps)
    plt.show()
