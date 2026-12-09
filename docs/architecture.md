# Architecture du modèle MM-CTR

**Figure 1.** Architecture complète. La Task 1 apprend un embedding multimodal de 128 dimensions par vidéo, qui est ensuite figé. La Task 2 l'utilise dans un modèle DIN pour prédire la probabilité de clic.

```mermaid
flowchart TB
    subgraph T1["Task 1 : embedding multimodal (appris une fois, puis figé)"]
        direction TB
        TXT["Titre<br/>BERT · 768"]
        IMG["Couverture<br/>CLIP RN50 · 1024"]
        TAG["Tags<br/>≤ 5 identifiants"]
        PT["Projection texte<br/>LayerNorm → 768→512 → GELU → 128"]
        PI["Projection image<br/>LayerNorm → 1024→512 → GELU → 128"]
        PG["Embedding des tags<br/>moyenne masquée → 128"]
        CAT["Fusion concat<br/>384 → 512 → GELU → 128 → LayerNorm"]
        E[("Table d'embeddings e<br/>91 718 × 128")]
        TXT --> PT --> CAT
        IMG --> PI --> CAT
        TAG --> PG --> CAT
        CAT --> E
    end

    subgraph T2["Task 2 : modèle CTR (DIN)"]
        direction TB
        H["Historique utilisateur<br/>50 dernières vidéos cliquées"]
        C["Vidéo candidate"]
        V["Vecteur vidéo · 192<br/>Emb(id) 64 ‖ moy. Emb(tags) 64 ‖ Linear(e) 64"]
        ATT["Attention DIN<br/>MLP([q, k, q−k, q⊙k]) : 768→512→256→1<br/>softmax masqué → somme pondérée · 192"]
        CTX["Contexte<br/>Emb(likes) 64 ‖ Emb(vues) 64"]
        CC["Concaténation · 512"]
        DNN["DNN 1024 → 512 → 256 → 1<br/>BatchNorm · ReLU · Dropout 0,1"]
        OUT(["Sigmoïde → P(clic)"])
        H --> V
        C --> V
        V -->|"historique k1…k50"| ATT
        V -->|"cible q"| ATT
        V -->|"cible q"| CC
        ATT --> CC
        CTX --> CC
        CC --> DNN --> OUT
    end

    E -.->|"lecture (embedding figé)"| V
```

**Figure 2.** Apprentissage de l'embedding de la Task 1. La tour utilisateur est auxiliaire : elle sert seulement à entraîner la fusion et est supprimée ensuite.

```mermaid
flowchart LR
    HS["Historique · 50 vidéos"] --> F1["Fusion Task 1<br/>→ 50 × 128"]
    F1 --> TR["Transformer<br/>1 couche · 4 têtes<br/>+ positions apprises"]
    TR --> POOL["Pooling par attention<br/>→ u (128)"]
    CD["Vidéo candidate"] --> F2["Fusion Task 1<br/>→ e (128)"]
    POOL --> SC["MLP([u, e, u⊙e, |u−e|])<br/>512 → 256 → 1"]
    F2 --> SC
    SC --> L1["Perte BCE"]
    POOL --> L2["Perte InfoNCE<br/>négatifs dans le batch"]
    F2 --> L2
    L1 --> LT(["Perte totale = BCE + 0,5 × InfoNCE"])
    L2 --> LT
```

## Hyperparamètres

| | Task 1 (embedding `concat`) | Task 2 (DIN) |
|---|---|---|
| Paramètres | 3,09 M | 8,34 M |
| Optimiseur | AdamW, lr 1e-3, weight decay 1e-5 | Adam, lr 1e-3 |
| Taille de batch | 4096 | 8192 |
| Époques | 3 (patience 1) | 4 max, arrêt anticipé (patience 1) |
| Perte | BCE + 0,5 × InfoNCE | BCE + L2 sur les embeddings (1e-6) |
| Autres | gradient clipping 5, AMP float16 | gradient clipping 10, AMP float16, lr × 0,1 si plateau |
| Durée (GPU T4) | 21,5 min | 11,3 min |

## Résultats (AUC sur la validation officielle, 340 220 exemples)

| Embedding (Task 1) | Modèle (Task 2) | AUC | Logloss |
|---|---|---|---|
| Officiel | DIN | 0,7600 | 0,4278 |
| Officiel | TransformerCTR | 0,7746 | 0,4193 |
| **Concat (le nôtre)** | **DIN** | **0,7824** | **0,4144** |
| Gate (le nôtre) | DIN | 0,7770 | 0,4182 |
| Gate + collaboratif (le nôtre) | DIN | 0,7611 | 0,4382 |
