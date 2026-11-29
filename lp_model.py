"""
Question 3 : construire et résoudre le programme linéaire.
Forme standard utilisée (celle de la Question 2) :
    x = (D+, D-, t, e1, e2, e3)   chaque bloc a m = |Omega| éléments, tous >= 0
    min  somme(t)
    t - D+ + D- - e1 = 0
    t + D+ - D- - e2 = 0
        -D+ + D- + e3 = G_Omega
    R (D+ - D-) = 0                              (chaque ligne de G reste à 100 %)
    M (D+ - D-) = mu_hat - G^T mu_hat            (le trafic cible est stable)
"""
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from scipy.optimize import linprog


#1. données
def charger_donnees(chemin="data_small_roads.mat"):
    d = sio.loadmat(chemin)
    G = sp.csr_matrix(d["G"])
    mu = np.asarray(d["mu"]).ravel()
    return G, mu


# 2. Omega
def construire_omega(G):
    """Liste des couples (i, j) modifiables : routes existantes + 'rester sur place'."""
    n = G.shape[0]
    coo = G.tocoo()
    omega = set(zip(coo.row.tolist(), coo.col.tolist()))   # G(i,j) > 0
    omega |= {(i, i) for i in range(n)}                    # i = j
    return sorted(omega)                                   # liste ordonnée : l'indice k = numéro de variable


# 3. cible
def cible(mu, eps):
    n = len(mu)
    return (1 - eps) * mu + eps / n


# 4. le LP
def resoudre_lp(G, mu_hat, methode="highs-ds"):
    G = sp.csr_matrix(G)
    n = G.shape[0]
    omega = construire_omega(G)
    m = len(omega)
    lignes = np.array([i for i, _ in omega])
    cols = np.array([j for _, j in omega])
    G_omega = np.asarray(G[lignes, cols]).ravel()          # G_ij pour (i,j) dans Omega

    # R (n x m) : R[i,k] = 1 si la variable k part de la ville i
    R = sp.csr_matrix((np.ones(m), (lignes, np.arange(m))), shape=(n, m))
    # M (n x m) : M[j,k] = mu_hat[i] si la variable k est (i,j)
    M = sp.csr_matrix((mu_hat[lignes], (cols, np.arange(m))), shape=(n, m))

    I = sp.identity(m, format="csr")
    A = sp.bmat([
        [-I,  I,  I, -I,  None, None],   # t - D+ + D- - s1 = 0
        [ I, -I,  I, None, -I,  None],   # t + D+ - D- - s2 = 0
        [-I,  I, None, None, None,  I],  # -D+ + D- + s3 = G
        [ R, -R, None, None, None, None],  # lignes
        [ M, -M, None, None, None, None],  # trafic
    ], format="csr")

    b = np.concatenate([np.zeros(m), np.zeros(m), G_omega,
                        np.zeros(n), mu_hat - G.T @ mu_hat])
    c = np.concatenate([np.zeros(2 * m), np.ones(m), np.zeros(3 * m)])

    res = linprog(c, A_eq=A, b_eq=b, bounds=(0, None), method=methode)
    if res.status != 0:
        raise RuntimeError("Le solveur a échoué : " + res.message)

    x = res.x
    valeurs = x[:m] - x[m:2 * m]                           # Delta = D+ - D-
    valeurs[np.abs(valeurs) < 1e-9] = 0                    # on enlève le bruit numérique
    Delta = sp.csr_matrix((valeurs, (lignes, cols)), shape=(n, n))
    Delta.eliminate_zeros()                                # on supprime les 0 stockés : Delta.nnz = vrai nombre de modifications
    return Delta, res, (A, b, c, omega)


# test
if __name__ == "__main__":
    # Test 1 : mini-réseau à 3 villes, cible uniforme -> coût attendu 0.8
    G3 = np.array([[0.5, 0.5, 0.0],
                   [0.2, 0.3, 0.5],
                   [0.0, 0.6, 0.4]])
    D3, r3, _ = resoudre_lp(G3, np.ones(3) / 3)
    print("Mini-réseau : coût =", round(r3.fun, 6), "(attendu 0.8)")
    print((sp.csr_matrix(G3) + D3).toarray().round(3))

    # Test 2 : vraies données
    G, mu = charger_donnees()
    for eps in [0.05, 0.5]:
        D, r, (A, b, c, omega) = resoudre_lp(G, cible(mu, eps))
        print(f"eps={eps}: ||Delta||_1 = {r.fun:.4f}, |Omega| = {len(omega)}, A = {A.shape}")
