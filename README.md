# MM-CTR Challenge : prédire les clics sur des vidéos courtes
 
Projet réalisé pour le **MM-CTR Challenge (WWW 2025)**, sur le jeu de données **MicroLens** ([Codabench, compétition 5372](https://www.codabench.org/competitions/5372/)).

🎥 **Vidéo de présentation** : [Regarder sur Google Drive](https://drive.google.com/file/d/1UsULJaTzlmNd5Qbh_7Ux6aN3MyiJGfgi/view?usp=sharing)


Le but est de prédire si un utilisateur va cliquer sur une vidéo, à partir de son historique et du contenu multimodal des vidéos (titre, image de couverture, tags).
 
![Graphical abstract](figures/graphical_abstract.png)
 
## Architecture
 
### Vue d'ensemble
 
```mermaid
flowchart LR
    classDef t1 fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef t2 fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef out fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
 
    A["Titre · Image · Tags"]:::t1 --> B["Task 1<br/>Fusion multimodale"]:::t1
    B --> C[("Table e<br/>128 par vidéo")]:::t1
    C --> D["Task 2<br/>Modèle DIN"]:::t2
    H["Historique + vidéo candidate"]:::t2 --> D
    D --> P(["P(clic)"]):::out
```
 
- **Task 1** : résumer chaque vidéo en **128 nombres** (une seule fois, puis figé).
- **Task 2** : comparer l'historique de l'utilisateur à la vidéo proposée → **probabilité de clic**.
 
### Task 1 : embedding multimodal
 
```mermaid
flowchart TB
    classDef src fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
    classDef proj fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef fus fill:#CECBF6,stroke:#534AB7,color:#26215C
    classDef tab fill:#E1F5EE,stroke:#0F6E56,color:#085041
 
    TXT["Titre<br/>BERT · 768"]:::src
    IMG["Couverture<br/>CLIP RN50 · 1024"]:::src
    TAG["Tags<br/>≤ 5 numéros"]:::src
 
    PT["LayerNorm<br/>768 → 512 · GELU<br/>→ 128"]:::proj
    PI["LayerNorm<br/>1024 → 512 · GELU<br/>→ 128"]:::proj
    PG["Table d'embedding<br/>moyenne masquée<br/>→ 128"]:::proj
 
    CAT["Fusion concat<br/>128 + 128 + 128 = 384<br/>→ 512 · GELU → 128<br/>LayerNorm"]:::fus
    E[("Table e<br/>91 718 × 128<br/>figée")]:::tab
 
    TXT --> PT --> CAT
    IMG --> PI --> CAT
    TAG --> PG --> CAT
    CAT --> E
```
 
 
**Fusions comparées** : concat **0,7824** ✅ · gate 0,7770 (tags 96 %) · gate + collab 0,7611
 
### Comment la Task 1 est entraînée
 
```mermaid
flowchart LR
    classDef fus fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef aux fill:#FAECE7,stroke:#993C1D,color:#712B13
    classDef loss fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
 
    H["Historique · 50"] --> F1["Fusion Task 1"]:::fus
    F1 --> TR["Transformer<br/>1 couche · 4 têtes"]:::aux
    TR --> U["Pooling → u"]:::aux
    C["Vidéo candidate"] --> F2["Fusion Task 1"]:::fus
    F2 --> S["Score de clic"]:::aux
    U --> S
    S --> L(["BCE + 0,5 × InfoNCE"]):::loss
    U --> L
    F2 --> L
```
 
### Task 2 : modèle DIN
 
```mermaid
flowchart TB
    classDef in fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
    classDef enc fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef att fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    classDef out fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
 
    H["Historique<br/>50 vidéos"]:::in
    C["Vidéo candidate"]:::in
    E[("Table e")]:::in
    CTX["Likes · Vues<br/>64 + 64"]:::in
 
    V["Encodeur vidéo · 192<br/>ID 64 + tags 64 + e 64"]:::enc
    ATT["Attention DIN<br/>[q, k, q−k, q×k] → score<br/>softmax → somme pondérée"]:::att
    CC["Concat · 512<br/>intérêt + cible + likes + vues"]:::enc
    DNN["DNN<br/>1024 → 512 → 256 → 1"]:::enc
    OUT(["Sigmoïde → P(clic)"]):::out
 
    H --> V
    C --> V
    E -.-> V
    V -->|"50 vidéos"| ATT
    V -->|"cible"| ATT
    V -->|"cible"| CC
    ATT -->|"intérêt"| CC
    CTX --> CC
    CC --> DNN --> OUT
```
 
### Variante : TransformerCTR
 
```mermaid
flowchart LR
    classDef base fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
    classDef sa fill:#FAECE7,stroke:#993C1D,color:#712B13
    classDef din fill:#9FE1CB,stroke:#0F6E56,color:#04342C
 
    subgraph D1["DIN · AUC 0,7824 (notre embedding)"]
        A1["Historique"]:::base --> B1["Attention DIN"]:::din --> C1(["P(clic)"]):::base
    end
    subgraph D2["TransformerCTR · AUC 0,7746 (embedding officiel) · 3× plus lent"]
        A2["Historique"]:::base --> S2["Self-attention<br/>2 couches · 4 têtes"]:::sa --> B2["Attention DIN"]:::din --> C2(["P(clic)"]):::base
    end
```
 
- **Self-attention** (orange) : l'historique avec l'historique.
- **Attention DIN** (vert) : l'historique avec la vidéo cible.
 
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
 
