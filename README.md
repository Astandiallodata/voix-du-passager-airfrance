
# ✈️ Voix du Passager — Étude de cas Air France

### Analyse NLP des avis passagers · Sentiments, irritants & satisfaction client

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat&logo=huggingface&logoColor=black)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat&logo=plotly&logoColor=white)

**Auteur : Astan Diallo**

Projet indépendant de Data Science, Natural Language Processing (NLP) et Deep Learning.

---

## 1. Présentation du projet

Voix du Passager est une application interactive d'analyse de la satisfaction client appliquée au secteur aérien.

Ce projet exploite 2 560 avis publics concernant Air France, publiés entre février 2016 et novembre 2024, afin d'identifier les sentiments des passagers, de détecter les principaux motifs d'insatisfaction et d'étudier leur évolution temporelle.

L'objectif est de transformer des commentaires non structurés en informations exploitables pour l'aide à la décision.

## 2. Problématique

Comment exploiter le Natural Language Processing et le Machine Learning pour mieux comprendre l'expérience des passagers, identifier les irritants prioritaires et proposer des pistes d'amélioration opérationnelles ?

## 3. Résultats clés

| Indicateur | Résultat |
|---|---:|
| Avis analysés | 2 560 |
| Période étudiée | 2016-2024 |
| Note moyenne | 3,13/5 |
| Avis positifs | 48,1 % |
| Avis négatifs | 35,7 % |
| Thématiques identifiées | 14 |
| Exactitude de DistilBERT | 90,63 % |
| Score F1 macro | 78,31 % |
| Gain F1 macro face à la régression logistique | +11,31 points |
| Taux de regroupement BERTopic | 82,28 % |

Les performances de classification sont mesurées sur le jeu de test temporel.

## 4. Données

- Source : [Air France Reviews Dataset — Kaggle](https://www.kaggle.com/datasets/saharnazyaghoobpoor/air-france-reviews-dataset).
- Acquisition automatisée via KaggleHub.
- 2 560 avis passagers.
- Période : février 2016 à novembre 2024.
- Sentiments de référence construits à partir des notes.
- Trois classes : négatif, neutre et positif.

Les données ne sont pas nécessairement représentatives de l'ensemble des passagers d'Air France.

### Licence et attribution des données

Ce projet utilise les données issues du
[Air France Reviews Dataset](https://www.kaggle.com/datasets/saharnazyaghoobpoor/air-france-reviews-dataset),
publié sur Kaggle par saharnazyaghoobpoor.

La base de données est mise à disposition sous licence
[Open Data Commons Attribution License (ODC-By) 1.0](https://opendatacommons.org/licenses/by/1-0/index.html).

Les fichiers CSV de ce projet contiennent des données transformées,
des variables dérivées et des résultats statistiques produits
dans le cadre de cette étude indépendante.

La licence des données est distincte des droits applicables
au code source et aux modèles utilisés.

## 5. Architecture du projet

```mermaid
flowchart TD
    A[Dataset Kaggle] --> B[Préparation des données]
    B --> C[Analyse exploratoire]
    C --> D[Apprentissage supervisé]
    C --> E[Apprentissage non supervisé]

    D --> F[Dummy Classifier]
    D --> G[TF-IDF + Régression logistique]
    D --> H[DistilBERT]

    E --> I[Sentence Transformers]
    I --> J[UMAP]
    J --> K[HDBSCAN]
    K --> L[BERTopic V2]

    H --> M[Évaluation des sentiments]
    L --> N[Identification des irritants]

    M --> O[Analyse métier]
    N --> O

    O --> P[Application Streamlit]
```

## 6. Protocole expérimental

Une séparation temporelle a été utilisée pour évaluer la capacité de généralisation des modèles sur des avis plus récents.

| Jeu de données | Nombre d'avis | Période | Proportion |
|---|---:|---|---:|
| Entraînement | 1 664 | 2016-2019 | 65,00 % |
| Validation | 416 | 2016-2019 | 16,25 % |
| Test temporel | 480 | 2020-2024 | 18,75 % |

La vectorisation TF-IDF est ajustée uniquement sur les données d'entraînement.

La sélection du meilleur checkpoint DistilBERT est réalisée sur le jeu de validation.

## 7. Apprentissage supervisé

Trois approches ont été comparées :

- Dummy Classifier.
- TF-IDF associé à une régression logistique.
- Fine-tuning de DistilBERT.

### Performances sur le jeu de test temporel

| Modèle | Exactitude | Précision macro | Rappel macro | F1 macro |
|---|---:|---:|---:|---:|
| Dummy Classifier | 19,79 % | 6,60 % | 33,33 % | 11,01 % |
| TF-IDF + Régression logistique | 86,67 % | 65,97 % | 68,52 % | 67,00 % |
| **DistilBERT** | **90,63 %** | **75,29 %** | **84,60 %** | **78,31 %** |

Le F1 macro est privilégié en raison du déséquilibre des classes.

DistilBERT classe correctement 435 avis sur 480, contre 416 pour la régression logistique.

Le rappel de la classe neutre progresse de 30,77 % à 61,54 %.

## 8. Apprentissage non supervisé

BERTopic est utilisé pour identifier les principales thématiques présentes dans les avis négatifs.

Le pipeline repose sur :

- Sentence Transformers pour les embeddings sémantiques.
- UMAP pour la réduction de dimension.
- HDBSCAN pour le clustering.
- BERTopic pour la représentation des thématiques.
- Interprétation et labellisation métier des sujets.

### Comparaison des configurations BERTopic

| Indicateur | V1 | V2 |
|---|---:|---:|
| Nombre de thématiques | 3 | 14 |
| Avis non classés | 92 | 162 |
| Taux non classés | 10,07 % | 17,72 % |
| Part du sujet dominant | 70,24 % | 16,19 % |

La configuration V2 est retenue pour sa meilleure granularité et l'interprétabilité de ses thématiques, malgré une augmentation du taux d'avis non classés.

## 9. Principaux enseignements métier

- Les pertes et retards de bagages représentent 16,19 % des avis négatifs sur l'ensemble de la période.
- Les difficultés en aéroport et lors des correspondances en représentent 15,54 %.
- Les remboursements et annulations atteignent 24,44 % en 2020-2021.
- Les pertes et retards de bagages atteignent 23,05 % en 2022-2024.
- La part des avis négatifs associés au service client passe de 2,52 % à 10,04 % entre les périodes 2016-2019 et 2022-2024.

Ces résultats décrivent les avis collectés et ne démontrent pas de relations causales.

## 10. Application Streamlit

L'application est composée de sept pages :

1. Vue d'ensemble.
2. Analyse des irritants.
3. Analyse temporelle.
4. Performances des modèles.
5. Analyser un avis.
6. Recommandations.
7. Méthodologie.

### Fonctionnalités

- Indicateurs de satisfaction.
- Filtres temporels interactifs.
- Analyse des thématiques BERTopic.
- Matrices de confusion.
- Comparaison des performances des modèles.
- Analyse de sentiments en français et en anglais.
- Exemples de commentaires préremplis.
- Distribution des probabilités estimées.
- Avertissement indicatif pour les scores inférieurs à 70 %.
- Recommandations opérationnelles et KPI proposés.

Les commentaires français sont traduits automatiquement vers l'anglais avec Helsinki-NLP avant leur classification par DistilBERT.

## 11. Technologies utilisées

| Domaine | Technologies |
|---|---|
| Programmation | Python |
| Manipulation des données | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch, DistilBERT |
| NLP | Hugging Face, Sentence Transformers |
| Topic Modeling | BERTopic |
| Réduction de dimension | UMAP |
| Clustering | HDBSCAN |
| Traduction automatique | Helsinki-NLP |
| Visualisation | Plotly |
| Application interactive | Streamlit |
| Entraînement | Google Colab, GPU |

## 12. Structure du projet

```
AirFrance_NLP/
├── .streamlit/
│   └── config.toml
├── data/
├── models/
├── notebooks/
│   └── AirFrance_NLP.ipynb
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

Les modèles volumineux et l'environnement virtuel ne sont pas intégrés directement au dépôt GitHub.

## 13. Installation et exécution locale

Créer un environnement virtuel :

```bash
python -m venv .venv
```

Activer l'environnement sous macOS ou Linux :

```bash
source .venv/bin/activate
```

Installer les dépendances :

```bash
python -m pip install -r requirements.txt
```

Lancer l'application :

```bash
python -m streamlit run app.py
```

Accéder à l'application :

https://voix-du-passager-airfrance.streamlit.app

Le modèle DistilBERT entraîné doit être disponible dans le dossier `models/distilbert/` pour utiliser la configuration locale actuelle.

Les modalités de téléchargement du modèle seront précisées après son hébergement sur Hugging Face.

Le notebook contient les étapes d'analyse et d'entraînement. Les dépendances de reproduction des entraînements sont distinctes de celles de l'application Streamlit.

## 14. Limites de l'étude

- Données publiques non nécessairement représentatives.
- Déséquilibre des classes.
- Labels de sentiment dérivés des notes.
- Difficulté de classification des avis neutres et mitigés.
- Probabilités non calibrées.
- Performances en français non évaluées séparément.
- Nuances potentiellement perdues lors de la traduction.
- Troncature des commentaires longs lors de la modélisation.
- 17,72 % des avis négatifs non classés par BERTopic.
- Absence de données opérationnelles internes.
- Impossibilité d'établir des relations causales.

## 15. Perspectives d'amélioration

- Enrichissement et diversification du corpus.
- Annotation humaine des sentiments.
- Évaluation de modèles multilingues.
- Amélioration de la reconnaissance des sentiments neutres.
- Calibration des probabilités.
- Optimisation du Topic Modeling.
- Suivi de la dérive des données et des performances.
- Segmentation des commentaires longs.

## 16. Auteur

**Astan Diallo**

Data Science · Natural Language Processing · Machine Learning · Deep Learning

Projet de portfolio indépendant, réalisé à partir de données publiques, sans affiliation avec Air France.

Les recommandations proposées nécessitent une validation opérationnelle avant toute mise en œuvre.
