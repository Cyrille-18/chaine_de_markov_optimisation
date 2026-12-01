"""
Chargement du réseau routier.

Lit le fichier de données  et le convertit en un objet RoadNetwork.
Seuls les champs utiles sont chargés : G, mu, city_names, lat, lon.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp


@dataclass(frozen=True)
class RoadNetwork:
    """
    Réseau routier vu comme une chaîne de Markov (objet immuable)

    Attributs :
        G           matrice de transition creuse (n x n), G >= 0, G 1 = 1
        mu          distribution stationnaire de G, shape (n,)
        city_names  noms des villes associées aux états
        lat, lon    coordonnées géographiques des villes, shape (n,)
    """

    G: sp.csr_matrix
    mu: np.ndarray
    city_names: list[str]
    lat: np.ndarray
    lon: np.ndarray

    @property
    def n(self) -> int:
        """Nombre d'états (villes) du réseau."""
        return self.G.shape[0]


def load_network(path: str | Path) -> RoadNetwork:
    """
    Charge un réseau depuis un fichier .mat

    Paramètres :
        path  chemin du fichier

    Retour :
        RoadNetwork avec G au format CSR (G est très creuse : ne stocker
        que les valeurs non nulles économise la mémoire et accélère les calculs)
    """
    raw = scipy.io.loadmat(str(path))

    return RoadNetwork(
        G=sp.csr_matrix(raw["G"], dtype=float),
        mu=np.asarray(raw["mu"], dtype=float).ravel(),
        city_names=[str(np.squeeze(name)) for name in raw["city_names"].ravel()],
        lat=np.asarray(raw["lat"], dtype=float).ravel(),
        lon=np.asarray(raw["lon"], dtype=float).ravel(),
    )
