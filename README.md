# Prédiction des Prix de l'Immobilier en Californie (OLS, Ridge & Lasso)

Projet de modélisation prédictive visant à estimer la valeur médiane des logements (`median_house_value`) à partir du jeu de données **California Housing** (`20 640` quartiers, `10` variables), selon une démarche complète sans fuite de données (*data leakage*).

---

## Objectifs du projet

1. **Intégrité des données** : Auditer les valeurs manquantes et appliquer un prétraitement strictement ajusté sur l'ensemble d'entraînement uniquement.
2. **Pertinence métier (Feature Engineering)** : Construire des ratios immobiliers plus explicatifs que les volumes bruts par quartier et diagnostiquer la multicolinéarité.
3. **Rigueur algorithmique** : Comparer objectivement une régression linéaire classique (**OLS**) aux approches régularisées **Ridge (L2)** et **Lasso (L1)** optimisées par validation croisée (`GridSearchCV`).
4. **Évaluation & Diagnostic** : Justifier le modèle retenu à l'aide de métriques standardisées (**RMSE**, **MAE**, **$R^2$**) et de l'analyse des résidus.

---

## Structure du dépôt

```text
Projet_1/
├── Cahier des Charges - Prédiction des Prix Immobiliers.pdf   # Spécifications et grille d'évaluation
├── exercice_best.ipynb                                        # Notebook final structuré (Phases 1 à 5)
├── exercice_house_price.ipynb                                 # Premier brouillon d'exploration
├── LICENSE
└── README.md
```

---

## Démarche méthodologique

### Phase 1 — Exploration et Nettoyage des Données
* Audit du jeu de données (`20 640` lignes × `10` colonnes) : `207` valeurs manquantes identifiées uniquement sur `total_bedrooms` (`1,0 %`), distribution asymétrique justifiant une imputation par la médiane.
* Matrice de corrélation (*heatmap*) mettant en évidence :
  * Une forte **multicolinéarité** entre les variables de volume (`total_rooms`, `total_bedrooms`, `population`, `households`), ainsi qu'une forte anti-corrélation géographique (`latitude` / `longitude`).
  * `median_income` ($r = 0{,}69$) comme principal prédicteur linéaire de `median_house_value`.

### Phase 2 — Ingénierie des Caractéristiques (*Feature Engineering*)
Création de trois ratios immobiliers :
* `pieces_par_foyer` = `total_rooms / households` ($r = 0{,}152$)
* `chambres_par_piece` = `total_bedrooms / total_rooms` ($r = -0{,}256$)
* `personnes_par_menage` = `population / households` ($r = -0{,}024$)

Contrôle post-création validant l'absence de division par zéro (`0` valeur infinie).

### Phase 3 — Prétraitement & Séparation Anti-Fuite
* Découpage reproductible **80 % entraînement / 20 % test** (`random_state = 42`) : `16 512` lignes d'entraînement et `4 128` lignes de test.
* Construction d'un `Pipeline` + `ColumnTransformer` (`16` variables en sortie, `0` valeur manquante) :
  * **Variables numériques** : `SimpleImputer(strategy="median")` suivi de `StandardScaler()`.
  * **Variable catégorielle** (`ocean_proximity`) : `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

### Phase 4 — Modélisation & Optimisation (`GridSearchCV`, `cv = 5`)
Exploration d'une grille logarithmique pour `alpha` (`50` valeurs entre `0.001` et `1000`, métrique `neg_root_mean_squared_error`) :

| Modèle | Meilleur `alpha` | RMSE Validation Croisée ($) | Effet observé sur les coefficients |
| :--- | :---: | :---: | :--- |
| **Ridge (L2)** | `0.8685` | `67 847,58` | Stabilise les coefficients des catégories rares (ex. `ISLAND`) |
| **Lasso (L1)** | `2.0236` | `67 848,66` | Annule `1` variable redondante (`ocean_proximity_<1H OCEAN`) |

### Phase 5 — Évaluation sur le Jeu de Test & Diagnostic

| Modèle | RMSE ($) | MAE ($) | $R^2$ |
| :--- | :---: | :---: | :---: |
| **OLS (Baseline)** | `69 127,04` | `49 645,49` | `0.6353` |
| **Ridge (Optimal)** | `69 133,98` | `49 651,42` | `0.6353` |
| **Lasso (Optimal)** | `69 129,23` | `49 647,39` | `0.6353` |

* **Analyse comparative** : Les trois modèles offrent des performances quasi identiques ($R^2 = 0{,}6353$). Grâce au grand volume d'observations par rapport au nombre de variables, OLS souffre peu de surapprentissage, mais **Lasso** et **Ridge** apportent une meilleure stabilité numérique face à la multicolinéarité et aux modalités rares.
* **Limites identifiées** :
  * Effet de plafonnement (censure) des prix réels à `500 000 $` dans les données sources, qui pénalise les erreurs sur le haut du marché (et explique l'écart entre MAE et RMSE).
  * Relations non-linéaires (notamment spatiales autour des grandes agglomérations californiennes) qui limitent les modèles linéaires autour de $R^2 \approx 0{,}64$.

---

## Prérequis et exécution

### Environnement Python
* Python 3.10+
* `numpy`
* `pandas`
* `matplotlib`
* `seaborn`
* `scikit-learn`
* `jupyter`

### Lancer le notebook
```bash
git clone <url-du-depot>
cd Projet_1
jupyter notebook exercice_best.ipynb
```
Exécuter toutes les cellules dans l'ordre (`Kernel -> Restart & Run All`).

---

## Pistes d'amélioration
* Tester des modèles non-linéaires (ex. `RandomForestRegressor`, `GradientBoostingRegressor`) en réutilisant directement le même `preprocessor` sans fuite de données.
* Enrichir les variables géographiques (distance aux grands pôles économiques : San Francisco, Los Angeles).
