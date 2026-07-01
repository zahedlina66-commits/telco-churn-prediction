# Prédiction du Churn Client — Telco Customer Churn

## Contexte et objectif

Ce projet vise à développer un modèle de machine learning capable de prédire quels clients d'une entreprise de télécommunications risquent de résilier leur abonnement (churn). L'entreprise fait face à une concurrence accrue sur le marché des télécoms, et la rétention client est devenue un enjeu stratégique majeur : conserver un client coûte généralement moins cher que d'en acquérir un nouveau.

Le projet couvre l'ensemble de la chaîne de traitement de la donnée : stockage en base SQL, analyse exploratoire, modélisation prédictive, et restitution via un dashboard interactif.

## Données

- **Source** : dataset "Telco Customer Churn" (Kaggle)
- **Volume** : 7 043 clients, 21 variables
- **Variables** : informations démographiques (genre, statut senior, situation familiale), services souscrits (téléphone, internet, sécurité en ligne, streaming...), informations contractuelles (type de contrat, méthode de paiement, facturation) et variable cible `Churn` (Oui/Non)
- **Répartition de la cible** : environ 26,6 % de clients en situation de churn, 73,4 % de clients fidèles (dataset déséquilibré)

## Architecture du projet

```
Données brutes (CSV)
   → Base de données SQLite (01_setup_db.py)
   → Nettoyage, modélisation ML (02_train_model.py)
   → Dashboard interactif (app.py)
```

### Fichiers du projet

| Fichier | Rôle |
|---|---|
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Données brutes sources |
| `01_setup_db.py` | Chargement et nettoyage initial, création de la base SQLite |
| `02_train_model.py` | Préparation des features, entraînement et évaluation des modèles |
| `app.py` | Dashboard Streamlit (visualisation + simulateur de prédiction) |
| `churn.db` | Base de données SQLite générée |
| `model.pkl`, `scaler.pkl`, `columns.pkl` | Modèle entraîné et objets nécessaires aux prédictions |

## Démarche technique

### 1. Nettoyage des données
- Conversion de la colonne `TotalCharges` (stockée en texte) en valeur numérique
- Suppression des lignes avec valeurs manquantes (11 clients concernés, sans impact significatif sur l'analyse)
- Encodage des variables catégorielles (one-hot encoding)

### 2. Analyse exploratoire
Étude des facteurs associés au churn, notamment :
- Le type de contrat (les contrats mensuels sans engagement présentent un taux de churn nettement supérieur aux contrats annuels)
- L'ancienneté du client (les clients récents résilient davantage)
- La méthode de paiement (le paiement par chèque électronique est associé à un churn plus élevé)

### 3. Modélisation
Deux modèles ont été entraînés et comparés :
- **Régression logistique** : modèle simple et interprétable, utile comme référence (baseline)
- **Random Forest** : modèle plus complexe, capable de capter des interactions non linéaires entre variables

Split des données : 80 % entraînement / 20 % test, avec stratification pour conserver la même proportion de churn dans les deux ensembles.

### 4. Évaluation
Le choix des métriques ne s'est pas limité à l'accuracy, peu pertinente sur un jeu de données déséquilibré. Ont été analysés : precision, recall, F1-score et matrice de confusion.

D'un point de vue métier, un faux négatif (un client qui va churner mais que le modèle ne détecte pas) est plus coûteux qu'un faux positif (relancer à tort un client fidèle) : manquer un client à risque signifie perdre définitivement son chiffre d'affaires, alors qu'une relance injustifiée a un coût marketing limité. Le recall a donc été considéré comme une métrique prioritaire.

**Résultats obtenus** (sur la classe "Churn = Yes", la classe minoritaire et la plus importante à détecter) :

| Modèle | Precision | Recall | F1-score |
|---|---|---|---|
| Régression logistique | 0,65 | 0,57 | 0,61 |
| Random Forest | 0,62 | 0,51 | 0,56 |

La régression logistique obtient un meilleur F1-score que le Random Forest sur la classe minoritaire. Ce résultat, bien que moins intuitif qu'un Random Forest systématiquement supérieur, illustre un cas fréquent en pratique : sur un problème relativement linéaire avec un nombre limité de features informatives, un modèle simple peut égaler ou dépasser un modèle plus complexe, tout en restant plus interprétable. Le Random Forest reste néanmoins conservé comme modèle de production dans ce projet pour son interprétabilité via `feature_importances_`, mais la régression logistique constitue une alternative solide à considérer pour un déploiement réel.

Accuracy globale : 0,80 (régression logistique) et 0,79 (Random Forest) — à interpréter avec prudence puisque le dataset est déséquilibré (73 % de non-churn), une accuracy élevée reflète en partie la bonne prédiction de la classe majoritaire.

### 5. Interprétabilité
D'après le Random Forest, les variables les plus déterminantes dans la prédiction du churn sont, par ordre d'importance :
1. **TotalCharges** (montant total facturé) — 0,194
2. **tenure** (ancienneté du client) — 0,169
3. **MonthlyCharges** (facture mensuelle) — 0,168
4. **InternetService_Fiber optic** (abonnement fibre) — 0,039
5. **PaymentMethod_Electronic check** (paiement par chèque électronique) — 0,038

Les trois premières variables, toutes numériques et liées à la facturation et à l'ancienneté, concentrent à elles seules plus de 53 % de l'importance totale. Cela suggère que le comportement de churn est avant tout lié au profil économique du client (montant payé, durée de la relation) plutôt qu'aux services souscrits en tant que tels.

## Dashboard

Le dashboard Streamlit propose trois volets :
1. **Vue d'ensemble** : indicateurs clés (taux de churn, nombre de clients, facture moyenne)
2. **Analyse détaillée** : visualisations croisées (churn par contrat, par ancienneté, par méthode de paiement)
3. **Simulateur de prédiction** : à partir des caractéristiques d'un client saisies manuellement, le modèle calcule en temps réel sa probabilité de résiliation

## Limites et pistes d'amélioration

- Le déséquilibre des classes (26,6 % de churn) pourrait être traité plus finement avec des techniques de rééquilibrage (SMOTE, pondération des classes)
- Le dataset ne contient pas d'information temporelle (évolution du comportement client dans le temps), ce qui limite la détection de signaux précurseurs
- D'autres modèles pourraient être testés (XGBoost, gradient boosting) pour comparer les performances
- Un seuil de décision personnalisé (au lieu du seuil par défaut de 0,5) pourrait être calibré selon le coût réel métier des faux négatifs et faux positifs

## Stack technique

Python (pandas, scikit-learn, matplotlib, seaborn), SQL (SQLite), Streamlit
