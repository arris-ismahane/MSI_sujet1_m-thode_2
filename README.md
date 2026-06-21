# Recherche d'images médicales par le contenu (CBIR)
**Adaptation auto-supervisée pour la détection de *near duplicates* en radiologie**

> Projet MSI – Université Paris Cité · Ismahane Arris

---

## Objectif

Apprendre une représentation visuelle adaptée à la recherche d'images médicales radiologiques (*Content-Based Image Retrieval*), sans recourir à un modèle vision-langage de type CLIP.

La question centrale : comment adapter des modèles auto-supervisés conçus pour les images naturelles (SimCLR, MoCo v2, DINOv2) au domaine médical, où les images se ressemblent toutes structurellement (niveaux de gris, mêmes formes anatomiques) ?

**Réponse du projet** : injecter le signal médical directement dans la fonction de perte contrastive, via les **CUIs** (concepts médicaux UMLS).

---

## Données — ROCOv2

Images de radiologie extraites d'articles PubMed (CT, IRM, échographie, radio…), annotées par concepts médicaux UMLS.

| Split | Taille |
|-------|--------|
| Train | ~60 000 images |
| Validation | 9 904 images |
| Test | 9 927 images |

Chaque échantillon contient : l'image, une légende (*caption*), et une liste de **CUIs** (concepts UMLS). Ces CUIs jouent un double rôle : signal de supervision dans la perte, et vérité terrain pour l'évaluation.

---

## Protocole d'évaluation

*Leave-one-out* sur le jeu de test : chaque image interroge les 9 926 autres par similarité cosinus sur les embeddings. La pertinence d'un voisin est mesurée par le **Jaccard entre listes de CUIs**.

| Métrique | Description |
|----------|-------------|
| **CUI@K** | NDCG pondéré Jaccard — récompense les bonnes images en premier |
| **MeanJaccard@K** | Jaccard moyen sur les K voisins |
| **Hit@K** | 1 si au moins un voisin partage un concept |

> **Note** : le jeu de test ne contient qu'une vingtaine de CUIs distincts (contre ~1 947 en théorie), ce qui gonfle les scores absolus. Ce sont les **gains relatifs** qui font foi.

---

## Structure du projet

```
MSI_sujet1_m-thode_2/
│
├── sota_zeroshot.ipynb              # Évaluation zero-shot des trois backbones
├── comparaison_updated.ipynb        # Tableau de bord comparatif de toutes les approches
│
├── SimCLR/
│   ├── simclr_preprocess_fast.ipynb # Prétraitement OCR + inpainting (génère roco_clean_v4)
│   ├── fine_tune_simclr_self_sup.ipynb  # FT standard sans signal médical (NT-Xent)
│   ├── fine_tune_cui.ipynb          # FT avec perte douce guidée par Jaccard des CUIs ★
│   ├── fine_tune_artifact.ipynb     # FT + augmentations d'artefacts synthétiques
│   └── fine_tune_ocr.ipynb          # FT sur images nettoyées (OCR + inpainting)
│
└── MoCo/
    ├── fine_tune_moco.ipynb         # FT MoCo standard (InfoNCE, sans signal CUI)
    └── cuiatk_supcon.ipynb          # FT MoCo avec SoftSupConLoss pondérée CUI ★ MEILLEUR
```

---

## Résultats

| Modèle | Configuration | CUI@5 |
|--------|--------------|-------|
| SimCLR | Zero-shot | 0.50 |
| MoCo v2 | Zero-shot | 0.88 |
| DINOv2 | Zero-shot | 0.89 |
| SimCLR | FT standard (NT-Xent, sans CUI) | ~0.48 |
| SimCLR | FT avec perte guidée CUI (Jaccard) | 0.88 |
| SimCLR | + augmentations artefacts synthétiques | 0.83 |
| SimCLR | + nettoyage OCR / inpainting | 0.83 |
| MoCo v2 | FT InfoNCE sans signal CUI | 0.41 |
| **MoCo v2** | **SoftSupConLoss pondérée CUI** | **0.93** |

### Lecture des résultats

- **Le signal CUI dans la perte est le levier principal.** Tout modèle dont la perte exploite les CUIs progresse ; le seul qui les ignore (MoCo InfoNCE) régresse par *catastrophic forgetting*.
- SimCLR zero-shot (0.50) → FT avec CUI (0.88) : **+78 %**.
- MoCo zero-shot (0.88) → SoftSupCon CUI (0.93) : meilleur score du projet.
- La performance ne dépend pas de l'architecture mais de la **pertinence du signal médical qui guide la perte**.

---

## Guide de navigation

| Vous voulez… | Allez dans… |
|---|---|
| Voir tous les résultats en un coup d'œil | [comparaison_updated.ipynb](comparaison_updated.ipynb) |
| Comprendre les baselines (zero-shot) | [sota_zeroshot.ipynb](sota_zeroshot.ipynb) |
| Voir la meilleure approche (MoCo + SupCon CUI) | [MoCo/cuiatk_supcon.ipynb](MoCo/cuiatk_supcon.ipynb) |
| Comprendre l'adaptation SimCLR avec CUI | [SimCLR/fine_tune_cui.ipynb](SimCLR/fine_tune_cui.ipynb) |
| Voir le prétraitement OCR/inpainting | [SimCLR/simclr_preprocess_fast.ipynb](SimCLR/simclr_preprocess_fast.ipynb) |
| Comprendre l'effet des artefacts synthétiques | [SimCLR/fine_tune_artifact.ipynb](SimCLR/fine_tune_artifact.ipynb) |

---

## Dépendances principales

- PyTorch, torchvision
- EasyOCR (nettoyage des images)
- OpenCV (`cv2.inpaint` pour l'inpainting)
- scikit-learn (évaluation, similarité cosinus)
- ROCOv2 dataset

---

## Références

- Wei, Kurtz & Cloppet, *CVIU* 2025 (article de référence)
- Prannay Khosla et al., *Supervised Contrastive Learning*, NeurIPS 2021
- He et al., *MoCo v2*, 2020
- Oquab et al., *DINOv2*, 2023
- Chen et al., *SimCLR*, ICML 2020
