# Adaptation d’une chaîne de Markov

Ce programme modifie un réseau routier représenté par une chaîne de Markov
afin que sa distribution stationnaire se rapproche d’une distribution cible.
Il cherche une perturbation `Δ` de norme `ℓ₁` minimale telle que
`Ĝ = G + Δ` reste stochastique et admette `µ̂` comme distribution
stationnaire.

La cible est définie par

```text
µ̂(ε) = (1 − ε)µ + ε/n
```

où `µ` est la distribution stationnaire initiale, `n` le nombre d’états et
`ε ∈ [0, 1]` le degré d’uniformisation souhaité. Les transitions modifiables
sont celles déjà présentes dans le réseau, ainsi que les boucles :
`Ω = {(i,j) : Gᵢⱼ > 0 ou i = j}`.

## Installation

Python 3.10 ou plus récent est recommandé. Depuis la racine du dépôt, créez un
environnement virtuel et installez les dépendances :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Utilisation

Lancer le programme avec les paramètres par défaut :

```powershell
python main.py
```

Par défaut, le programme utilise les données `data/data_small_roads.mat` et
`ε = 0.25`. Il résout le problème, affiche les erreurs de vérification de `Ĝ`
et les transitions les plus modifiées, puis calcule les résultats pour
`ε ∈ {0.05, 0.1, 0.25, 0.5, 0.75}` afin de tracer la sensibilité.

Pour choisir une autre valeur de `ε` ou un autre fichier de données :

```powershell
python main.py --epsilon 0.1
python main.py --data chemin\vers\reseau.mat --epsilon 0.5
```

`ε` doit être compris entre 0 et 1. La valeur fournie à `--epsilon` détermine
la solution principale; sans option `--epsilon`, la valeur `0.25` est utilisée.
La série de valeurs de sensibilité reste fixe.

## Vérifications et graphiques

Les vérifications affichent les erreurs maximales pour :

- la non-négativité de `Ĝ`;
- la somme égale à 1 des lignes de `Ĝ`;
- la stationnarité `µ̂ᵀĜ = µ̂ᵀ`.

Les graphiques sont automatiquement enregistrés dans `docs/results/`. Le
dossier est créé s’il n’existe pas et il est ignoré par Git : les images
générées ne sont pas incluses dans les commits.

| Fichier | Contenu |
|---|---|
| `distributions_epsilon_*.png` | Comparaison de `µ` et `µ̂` pour les états ayant les probabilités initiales les plus fortes et les plus faibles |
| `transitions_epsilon_*.png` | Les quinze entrées de `Δ*` ayant la plus grande valeur absolue |
| `sensitivity.png` | Évolution de la norme `ℓ₁` et du nombre de transitions modifiées en fonction de `ε` |

Une entrée est comptée comme modifiée lorsque `|Δᵢⱼ| > 10⁻⁷`, afin d’écarter
les résidus numériques proches de zéro.

## Formulation linéaire

Seules les entrées de `Ω` sont représentées par des variables. On décompose
chaque perturbation en parties positives et négatives,
`Δᵢⱼ = Δ⁺ᵢⱼ − Δ⁻ᵢⱼ`, et on introduit des variables auxiliaires pour exprimer
la norme `ℓ₁` et les contraintes sous forme linéaire.

Le problème est transmis au solveur sous forme standard :

```text
min cᵀx
sous Ax = b, x ≥ 0
```

La résolution utilise `scipy.optimize.linprog` avec le solveur HiGHS.

## Organisation du code

| Chemin | Rôle |
|---|---|
| `main.py` | Lecture des arguments, résolution et orchestration de l’analyse |
| `data/data_small_roads.mat` | Matrice de transition, distribution stationnaire et informations sur les états |
| `src/data_loader.py` | Chargement des données du réseau |
| `src/model.py` | Construction du problème linéaire |
| `src/solver.py` | Résolution du problème linéaire |
| `src/analysis.py` | Vérifications numériques, comptage des modifications et graphiques |
| `src/lp_data.py` | Structures de données du modèle et du résultat |
| `requirements.txt` | Dépendances Python |
