# Prédiction de CTR multimodale – WWW 2025 EReL@MIR (MicroLens-1M)

Reproduction de la baseline officielle du challenge **MM-CTR** (atelier EReL@MIR, WWW 2025) sur le jeu de données **MicroLens-1M, version x2**, et comparaison d'une variante d'hyperparamètre. Le modèle est le **DIN** (Deep Interest Network) du dépôt officiel `reczoo/WWW2025_MMCTR_Challenge`, entraîné avec la bibliothèque **FuxiCTR 2.3.10**.

Page du challenge : https://erel-mir.github.io/challenge/mmctr-track2/

## Objectif

Prédire la probabilité qu'un utilisateur clique sur une vidéo (CTR), à partir de son historique (50 positions, complété par des zéros), des informations de la vidéo cible (identifiant, étiquettes) et de son embedding multimodal de dimension 128. Métrique officielle : **AUC**.

## Statut par rapport aux tâches du challenge

| Élément | Statut |
|---|---|
| Reproduction de la baseline officielle (DIN, version x2) | Réalisée |
| Variation de la dimension d'embedding (32 contre 64) | Réalisée, sans amélioration |
| Task 1 : produire ses propres embeddings multimodaux | Non réalisée : les embeddings fournis par les organisateurs sont utilisés sans modification |
| Task 2 : améliorer le modèle CTR | Non réalisée : le modèle DIN n'est pas modifié |
| Task 1 et 2 combinées | Non réalisée |
| Soumission sur la plateforme du challenge | Non réalisée |

## Données

| Ensemble | Lignes |
|---|---|
| Entraînement | 6 155 540 |
| Validation | 340 220 |
| Test (sans étiquettes) | 343 025 |

- Taux de clics de 20 % en entraînement et en validation.
- Les embeddings multimodaux sont ceux fournis par les organisateurs ; ils ne sont pas modifiés.
- Version utilisée : **x2**. Le dépôt officiel indique que la version x1 contient une fuite d'étiquettes qui gonflait l'AUC ; elle n'est pas utilisée pour les résultats de ce dépôt.
- Les données ne sont pas incluses (téléchargement : ModelScope, `reczoo/MicroLens_1M_x2`).

## Méthode

- Modèle : DIN du dépôt officiel, **non modifié**.
- Configuration de la baseline (une seule combinaison, tirée de la grille de la configuration officielle) : dimension d'embedding 64, régularisation des embeddings 1e-6, MLP [1024, 512, 256], attention [512, 256] avec softmax, dropout 0,1, normalisation par batch, taux d'apprentissage 1e-3, taille de batch 8192, graine 20242025.
- Entraînement : 10 époques maximum, arrêt anticipé (patience de 3), sauvegarde du meilleur modèle selon l'AUC de validation.
- Adaptations techniques : les colonnes `timestamp` et `hist_seq_ts`, inutilisées par la configuration, sont retirées des fichiers pour réduire la mémoire ; la colonne de prédiction s'appelle `Task1&2`, comme l'exige le README officiel pour la phase de recherche en cours.
- Matériel : GPU Tesla T4 (Kaggle).

## Résultats

### Baseline (dimension d'embedding 64, 8 341 506 paramètres)

| Époque | AUC (validation) | Perte d'entraînement |
|---|---|---|
| 1 | 0,7363 | 0,461 |
| 2 | 0,7519 | 0,435 |
| 3 | 0,7602 | 0,421 |
| 4 | 0,7602 | 0,406 |

- L'entraînement a été annulé pendant l'époque 5, avant le déclenchement de l'arrêt anticipé.
- Entre les époques 3 et 4, l'AUC progresse de 0,00008 seulement alors que la perte d'entraînement continue de baisser : elle stagne.
- Le modèle conservé est celui de meilleure AUC de validation (0,7602), selon le mécanisme `save_best_only`.
- Durée : environ 9,5 minutes par époque.
- Répétabilité : deux entraînements d'une époque avec cette configuration ont donné 0,7369 et 0,7363.

### Essai : dimension d'embedding 32 (4 567 298 paramètres)

Une seule variation de la grille officielle a été comparée à la baseline : la dimension d'embedding passe de 64 à 32, tout le reste (données, hyperparamètres, graine) restant identique. L'entraînement est limité à 3 époques.

| Époque | AUC dimension 64 | AUC dimension 32 | Écart |
|---|---|---|---|
| 1 | 0,7363 | 0,7344 | −0,0019 |
| 2 | 0,7519 | 0,7486 | −0,0033 |
| 3 | 0,7602 | 0,7574 | −0,0028 |

- La perte d'entraînement est quasi identique à celle de la baseline (0,4218 à l'époque 3, contre 0,4209).
- Durée : environ 8 minutes par époque (session différente de celle de la baseline).
- La dimension 32 reste inférieure à la baseline à chaque époque, avec un écart de 0,002 à 0,003. Cet écart dépasse celui observé entre deux exécutions identiques (0,0006), mais une seule graine et une seule exécution par configuration ont été réalisées : il n'est pas validé statistiquement.
- L'AUC de la dimension 32 progressait encore à l'époque 3 (+0,009) ; une comparaison à 4 époques n'a pas été réalisée.
- Il s'agit d'une variation d'hyperparamètre, et non d'une amélioration du modèle (Task 2) ni d'une production d'embeddings (Task 1).

### Fichiers de prédiction

| | Lignes | Colonnes | Valeurs manquantes | Probabilité moyenne |
|---|---|---|---|---|
| Baseline (dimension 64) | 343 025 | `ID`, `Task1&2` | 0 | 0,206 |
| Essai (dimension 32) | 343 025 | `ID`, `Task1&2` | 0 | 0,198 |

L'AUC sur le jeu de test n'est pas disponible : seules les valeurs de validation sont rapportées.

## Limites

- Le modèle DIN n'est pas modifié : seule la dimension d'embedding a été variée (32 contre 64), sans amélioration.
- Une seule graine (20242025) et une seule exécution par configuration : aucune mesure de variabilité complète.
- Deux combinaisons de la grille officielle (régularisation des embeddings 1e-7) n'ont pas été testées.
- Les AUC de ce dépôt (version x2) ne sont pas comparables à celles obtenues sur la version x1.
- Aucune soumission sur la plateforme du challenge n'a été effectuée.

## Contenu du dépôt

- `notebooks/01_entrainement_DIN.ipynb` : préparation des données et entraînement de la baseline (le code de prédiction qu'il contient n'a pas été exécuté).
- `notebooks/02_prediction_checkpoint.ipynb` : prédiction à partir du modèle de la baseline sauvegardé sur Kaggle.
- `notebooks/03_essai_embedding_dim32.ipynb` : préparation des données, entraînement avec dimension 32 (3 époques) et prédiction.
- `config/DIN_microlens_mmctr_config_long.yaml` : configuration de la baseline.
- `resultats/train_long.log` : journal d'entraînement de la baseline (AUC par époque).
- `resultats/train_emb32.log` : journal d'entraînement de l'essai.
- `resultats/DIN_microlens_mmctr_tuner_config_emb32.yaml` : configuration de l'essai.
- `resultats/` : fichiers `.zip` de prédiction de la baseline et de l'essai, au format de soumission.
- Les modèles sauvegardés (environ 32 Mo pour la baseline) ne sont pas versionnés.

## Reproduction (Kaggle)

1. Créer un notebook Kaggle avec le GPU T4 et l'accès Internet activés.
2. Exécuter le notebook 01 (baseline) ou 03 (essai) : téléchargement du jeu x2 (environ 1 à 3 minutes), préparation des fichiers, puis entraînement.
3. Pour que l'exécution se poursuive sans surveillance, utiliser Save Version avec Save and Run All.

## Références

- Page du challenge : https://erel-mir.github.io/challenge/mmctr-track2/
- Dépôt officiel de la baseline : https://github.com/reczoo/WWW2025_MMCTR_Challenge
- Zhu et al., *Open Benchmarking for Click-Through Rate Prediction*, CIKM 2021 (FuxiCTR).

## Auteure

Chaymae Hanida – Master MLAIM, Faculté des Sciences Dhar El Mahraz, USMBA Fès
