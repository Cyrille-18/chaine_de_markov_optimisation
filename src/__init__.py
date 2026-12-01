"""
Adaptation d'une chaîne de Markov à une distribution stationnaire cible.

On cherche la perturbation Delta de norme l1 minimale telle que G + Delta reste
stochastique et admette mu_hat(eps) = (1 - eps) mu + eps 1/n comme distribution
stationnaire, en ne modifiant que les entrées de Omega = {G_ij > 0 ou i = j}.

Modules :
    data_loader  chargement du réseau (.mat)
    lp_data      structures de données du problème linéaire
    model        construction du PL en forme standard
    solver       résolution avec scipy.optimize.linprog

Point d'entrée : main.py à la racine du projet.
"""
