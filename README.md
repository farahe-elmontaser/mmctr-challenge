# MM-CTR Challenge : prédire les clics sur des vidéos courtes

Projet réalisé pour le **MM-CTR Challenge (WWW 2025)**, sur le jeu de données **MicroLens** ([Codabench, compétition 5372](https://www.codabench.org/competitions/5372/)).

Le but est de prédire si un utilisateur va cliquer sur une vidéo, à partir de son historique et du contenu multimodal des vidéos (titre, image de couverture, tags).

![Graphical abstract](figures/graphical_abstract.png)

## Approche en deux étapes

1. **Task 1 – Embedding multimodal.** Chaque vidéo est résumée en un vecteur de 128 nombres, à partir du titre (BERT, 768), de la couverture (CLIP RN50, 1024) et des tags. Chaque source est projetée en 128, puis les trois sont fusionnées (concat → MLP → 128). L'embedding est ensuite figé.
2. **Task 2 – Modèle CTR.** Un **DIN** (Deep Interest Network) compare les 50 dernières vidéos de l'utilisateur à la vidéo candidate avec une attention, puis un réseau de neurones et une sigmoïde donnent la probabilité de clic.

| Schéma | Fichier |
|---|---|
| Task 1 : fusion multimodale | [figures/task1_embedding.png](figures/task1_embedding.png) |
| Entraînement de l'embedding | [figures/task1_training.png](figures/task1_training.png) |
| Task 2 : DIN | [figures/task2_din.png](figures/task2_din.png) |
| DIN contre TransformerCTR | [figures/din_vs_transformer.png](figures/din_vs_transformer.png) |

Les dimensions et hyperparamètres détaillés sont dans [docs/architecture.md](docs/architecture.md).

## Résultats (validation officielle, 340 220 exemples)

| Embedding (Task 1) | Modèle (Task 2) | AUC | Logloss |
|---|---|---|---|
| Officiel | DIN | 0,7600 | 0,4278 |
| Officiel | TransformerCTR | 0,7746 | 0,4193 |
| **Concat (le nôtre)** | **DIN** | **0,7824** | **0,4144** |
| Gate (le nôtre) | DIN | 0,7770 | 0,4182 |
| Gate + collaboratif (le nôtre) | DIN | 0,7611 | 0,4382 |

Notre embedding multimodal fait gagner **+2,2 points d'AUC** au DIN, plus que le passage au TransformerCTR (+1,5). Tous les modèles atteignent leur meilleur score vers l'époque 2, puis sur-apprennent ; l'arrêt anticipé garde le meilleur modèle. Conformément au règlement de la Task 2, chaque prédiction vient d'un seul réseau (pas d'ensemble).

## Structure

```
src/
  data.py          chargement et cache des données MicroLens
  models.py        DIN, TransformerCTR et autres modèles CTR
  task1_embed.py   fusion multimodale (concat, gate) et son entraînement
  train.py         entraînement, évaluation (AUC, logloss), soumission Codabench
scripts/
  run_plan.py      lance une liste d'expériences et affiche le classement
  eda.py           exploration des données
plans/             configurations des expériences (JSON)
notebooks/         notebooks Colab prêts à lancer (GPU T4)
figures/           schémas de l'architecture
docs/              architecture détaillée
```

## Reproduire

Sur Google Colab avec un GPU T4 :

| Notebook | Expérience | Durée environ |
|---|---|---|
| `notebooks/01_din_baseline.ipynb` | DIN avec l'embedding officiel | 25 min |
| `notebooks/02_transformer_ctr.ipynb` | TransformerCTR avec l'embedding officiel | 45 min |
| `notebooks/03_task1_embeddings.ipynb` | 3 fusions multimodales, puis un DIN sur chacune | 1 h 45 |

Chaque notebook télécharge les données MicroLens_1M_x2 depuis ModelScope, lance les expériences et produit le fichier de prédiction pour Codabench.

En local :

```bash
pip install -r requirements.txt
python scripts/run_plan.py plans/task1_court.json outputs
```

Les données doivent se trouver dans `data/MicroLens_1M_x2/`.
