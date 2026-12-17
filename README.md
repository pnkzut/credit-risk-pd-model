# Modélisation de la Probabilité de Défaut (PD) - Risque de Crédit

Projet complet de **Credit Scoring** développé sous Python selon les standards bancaires (Bâle III / IFRS 9), à partir du jeu de données réel *Home Credit Default Risk* (307 511 clients, taux de défaut global de 8,07 %).

## Objectif du projet
Construire un modèle robuste, interprétable et conforme à la réglementation permettant :
- D'estimer la **Probabilité de Défaut (PD)** individuelle d'un emprunteur.
- De convertir cette PD en **Score bancaire (0–1000)** et en **Grille de Notation (AAA à CCC)**.
- De simuler une décision d'octroi en temps réel pour un nouveau client.

## Méthodologie appliquée
1. **Audit & Nettoyage des données :** Détection et traitement de l'anomalie `DAYS_EMPLOYED = 365243` (retraités/sans emploi) avec création d'une variable indicatrice dédiée.
2. **Feature Engineering métier :** Création de ratios financiers (endettement crédit/revenu, taux d'effort, stabilité professionnelle).
3. **Discrétisation réglementaire (WoE & IV) :** Calcul du Weight of Evidence et sélection des variables via l'Information Value (en excluant le genre `CODE_GENDER` par conformité légale).
4. **Modélisation sans fuite de données :** Séparation stricte Train (80 %) / Test (20 %), encodage WoE appris uniquement sur le Train, puis **Régression Logistique**.
5. **Validation & Calibration :** Construction d'une grille de notation *Master Scale* et vérification de la monotonie du risque.

## Résultats obtenus (sur 61 503 clients de test)
- **Pouvoir discriminant :** AUC-ROC ≈ 0.74 | Coefficient de Gini ≈ 47 %
- **Calibration :** Taux de défaut réel strictement croissant de **1,68 %** (classe `AAA`) à **30,05 %** (classe `CCC`).
- **Simulateur interactif :** Outil intégré dans le notebook permettant de tester un nouveau dossier client en direct.

## Technologies utilisées
- **Python** (Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn)
- **Jupyter Notebook** (VS Code)

## Tester l'application en direct
**[Ouvrir le Simulateur d'Octroi de Crédit & Risque](https://simulateur-credit-pd.streamlit.app)**
