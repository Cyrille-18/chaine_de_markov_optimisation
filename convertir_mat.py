"""
convertir_mat.py
"""
import csv
import sys
import numpy as np
import scipy.io as sio
import scipy.sparse as sp


def nom_propre(x):
    """Dans le .mat, un nom est souvent rangé dans un petit tableau : on en extrait le texte."""
    while isinstance(x, np.ndarray):
        x = x.ravel()[0] if x.size > 0 else ""
    return str(x)


def convertir(chemin_mat):
    d = sio.loadmat(chemin_mat)

    G = sp.csr_matrix(d["G"])
    mu = np.asarray(d["mu"]).ravel()
    lat = np.asarray(d["lat"]).ravel()
    lon = np.asarray(d["lon"]).ravel()
    noms = [nom_propre(x) for x in np.asarray(d["city_names"]).ravel()]
    n = G.shape[0]

    # 1) les villes
    with open("villes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "nom", "latitude", "longitude", "mu"])
        for i in range(n):
            w.writerow([i, noms[i], lat[i], lon[i], mu[i]])

    # 2) les routes (entrées non nulles de G)
    coo = G.tocoo()
    with open("transitions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["i", "j", "G_ij"])
        for i, j, v in zip(coo.row, coo.col, coo.data):
            w.writerow([i, j, v])

    # 3) un résumé
    with open("resume.txt", "w", encoding="utf-8") as f:
        f.write(f"Nombre d'etats n = {n}\n")
        f.write(f"Nombre de transitions non nulles = {G.nnz}\n")
        f.write(f"Somme de mu = {mu.sum():.6f}\n")
        f.write(f"Variables presentes dans le .mat : {[k for k in d if not k.startswith('__')]}\n")

    print("Fichiers créés : villes.csv, transitions.csv, resume.txt")


if __name__ == "__main__":
    chemin = sys.argv[1] if len(sys.argv) > 1 else "data_small_roads.mat"
    convertir(chemin)
