# Prévision de la VaR et de l'Expected Shortfall par régression quantile ML

Projet du module **Machine Learning**, École Mohammadia d'Ingénieurs, Département Modélisation et Informatique Scientifique.
Encadré par **Pr. Youssef LAMRANI**.

**Équipe :** KENDOUSSI Malak, HABLOUK Marwa, BAKKOU Imane

**Application déployée :** https://var-es-app-complete-2vgdtnggc2nrgtptv8m825.streamlit.app/

---

## Objectif

Prévoir chaque jour les quantiles **1 %, 5 % et 95 %** du rendement du marché américain (Mkt-RF, Fama-French), en déduire la **Value-at-Risk** et l'**Expected Shortfall**, et comparer **11 modèles** répartis en 4 générations :

| Génération | Modèles |
|---|---|
| 1. Classiques | Simulation historique, GARCH(1,1)-Student, Régression quantile linéaire, CAViaR |
| 2. Ensembles d'arbres | Quantile Regression Forest, LightGBM (perte quantile), CatBoost (MultiQuantile) |
| 3. Réseaux de neurones | MLP multi-quantiles, LSTM multi-quantiles (sans croisement) |
| 4. Approches récentes | Chronos-Bolt (zéro-shot), Régression quantile conforme (CQR statique et glissante) |

## Données (open data)

- **Fama-French** (Kenneth French Data Library) : Mkt-RF, SMB, HML journaliers.
- **FRED** (Federal Reserve Bank of St. Louis) : taux à 10 ans (DGS10) et à 3 mois (DGS3MO).
- Dataset final : **11 361 jours**, du 2 octobre 1981 au 30 octobre 2026, avec 9 variables toutes décalées d'un jour (pas de fuite de données).

## Protocole

- Séparation temporelle : **Train** 1981–2002, **Validation** 2003–2007 (choix des hyperparamètres, early stopping, calibration CQR), **Test** 2008–2026 (évaluation finale, avec les crises de 2008 et 2020).
- Évaluation : pinball loss, taux de violation, tests de Kupiec et de Christoffersen, perte FZ0 (VaR + ES), test de Diebold–Mariano contre le GARCH.
- Extensions : données synthétiques GARCH-t (vrai quantile connu), analyse des crises, interprétabilité (coefficients, importance des variables, analyse des violations).

## Principaux résultats (Test 2008–2026)

| Modèle | Pinball 1 % | Pinball 5 % | Violations 1 % | Violations 5 % |
|---|---|---|---|---|
| GARCH-t | 0,0401 | 0,1344 | 1,77 % | 6,63 % |
| Régression quantile | 0,0418 | **0,1337** | 1,98 % | 6,59 % |
| CAViaR | **0,0387** | 0,1361 | 1,67 % | 6,52 % |
| LightGBM | 0,0492 | 0,1445 | 2,87 % | 6,82 % |
| MLP | 0,0411 | 0,1361 | 1,79 % | 5,74 % |
| Chronos-Bolt | 0,1234 | 0,1675 | 13,99 % | 13,99 % |
| Régression quantile + CQR glissante | – | – | **1,20 %** | **5,15 %** |

- Les modèles classiques restent très difficiles à battre : seul le CAViaR est significativement meilleur que le GARCH (à 1 %).
- La **CQR glissante** ramène tous les modèles près du bon taux de violation ; la régression quantile + CQR glissante est la seule variante qui passe Kupiec et Christoffersen aux trois niveaux.

## Structure du dépôt

```
projet-var-es/
├── projet_VaR_ES_complet.ipynb   # notebook complet : données, 11 modèles, évaluation, modèle final
├── requirements.txt
├── data/
│   ├── raw/                      # CSV bruts Fama-French et FRED (voir data/raw/README.md)
│   └── processed/
│       └── dataset_final_var.csv # dataset final (cible + 9 variables)
├── outputs/                      # fichiers lus par l'application
│   └── prevision_demain.csv      # VaR et ES du prochain jour (modèle final)
├── app/                          # application Streamlit
├── rapport/                      # rapport LaTeX (Overleaf) + PDF
└── presentation/                 # présentation Beamer (Overleaf) + PDF
```

## Installation et exécution

```bash
git clone https://github.com/<compte>/projet-var-es.git
cd projet-var-es
pip install -r requirements.txt
jupyter notebook projet_VaR_ES_complet.ipynb   # exécuter toutes les cellules
streamlit run app/app.py                       # lancer l'application
```

Le notebook télécharge Fama-French automatiquement. Les taux FRED sont lus dans `data/raw/` (téléchargement manuel, voir `data/raw/README.md`).

## Déploiement

- **Prévision de demain** : modèle final **LightGBM + CQR**, réentraîné sur 1981–2026 et enregistré avec `joblib` (`Model_final_lightgbm.pkl`).
- **Comparaison** : les prévisions et les scores des **11 modèles** sur le Test sont exportés en CSV et affichés dans l'application.
- **Application en ligne : https://var-es-app-complete-2vgdtnggc2nrgtptv8m825.streamlit.app/**

Prévision du 2 novembre 2026 (modèle final) : VaR 1 % = −3,00 %, VaR 5 % = −1,71 %, ES 1 % = −3,89 %, ES 5 % = −2,27 %.
