# Talent Intelligence Platform

**Trouver le bon consultant pour une mission, expliquer pourquoi, et le vérifier.**

Plateforme de staffing pour une ESN : elle lit des CV et des fiches de mission hétérogènes (PDF, Word, texte),
classe les consultants pour chaque mission avec un score explicable, cartographie les profils, répond aux
questions des recruteurs avec des sources vérifiables et génère des dossiers de compétences anonymisés.

Le projet existe en **deux éditions** :
- une édition **Cloud** sur Databricks et Azure ;
- une édition **locale** sur Docker, conçue pour que les CV ne quittent pas la machine.

> Ce dépôt est une **vitrine** : présentation, captures, vidéo et choix techniques. Le code source est privé et
> **disponible sur demande** pour un entretien.

![Aperçu de l'application](media/apercu.gif)

## 🎬 Démonstration

▶️ **[Vidéo de démonstration (2 min 11)](media/demo.mp4)** : édition locale, **8 offres et 201 profils réels anonymisés**
(Djinni Recruitment Dataset, licence MIT), classés par le score aux poids appris.

▶️ [Vidéo précédente (1 min 38)](media/demo-v1-jeu-fictif.mp4) : jeu fictif de 30 CV, avec l'assistant IA et les dossiers
de compétences.

## Fonctionnalités

| | |
|---|---|
| **Extraction des CV et des missions** | Lecture PDF / DOCX / TXT et profil structuré (compétences, expériences, certifications, années). Extraction par LLM ou par règles locales. Versionnement des CV et déduplication. |
| **Matching explicable** | Score hybride, somme pondérée de critères lisibles. Édition locale : **poids appris sur données réelles** (sémantique 30 %, expérience 26 %, intitulé 16 %, compétences 9 %, couverture 9 %, certifications 10 %). Édition Cloud : 40 % compétences, 35 % sémantique, 15 % expérience, 10 % certifications. Décomposition détaillée, filtres éliminatoires, rang du candidat face au reste du classement, comparaison côte à côte de la fiche de mission et des CV du top 3. |
| **Cartographie des profils** | Clustering non supervisé des consultants, avec un nombre de groupes choisi automatiquement. Familles nommées par leurs termes distinctifs. Carte 2D (ACP et LDA). |
| **Assistant IA agentique** | Questions en langage naturel. L'agent appelle des outils (recherche, profils, scores, comparaison, couverture de compétences) et chaque affirmation cite une preuve (E1, E2…). Une réponse sans preuve valide est rejetée. |
| **Dossiers de compétences** | CV anonymisé au format de l'entreprise, en Word et PDF, ciblé sur une mission. Mise en forme optionnelle par LLM, vérifiée : une compétence ou un chiffre inventé fait rejeter la version. |
| **Boucle de feedback** | Avis 👍 / 👎 des recruteurs et évaluation d'un modèle d'apprentissage concurrent du score métier. |
| **Pilotage** | Vue d'ensemble, statistiques, suivi des traitements, consommation et budget LLM, journal d'audit. |

## Captures

Données réelles anonymisées (Djinni, 8 offres de test et 201 profils) :

| Classement d'une mission | Décomposition du score appris |
|---|---|
| ![Matching](media/screenshots/05-matching.png) | ![Explication](media/screenshots/05c-matching-comparaison.png) |
| **Carte des profils (clusters)** | **Familles retrouvées sans supervision** |
| ![Clusters](media/screenshots/06-clusters-carte.png) | ![Familles](media/screenshots/07-clusters-familles.png) |

Le clustering, non supervisé, retrouve seul les trois métiers du jeu : Data Engineer, Data Scientist et Data Analyst.

Jeu fictif (fonctions qui appellent un LLM ou exigent des avis, non rejouées sur données réelles) :

| Assistant avec sources | Dossier de compétences | Évaluation par le feedback |
|---|---|---|
| ![Assistant](media/screenshots/08-assistant-ia.png) | ![Dossier](media/screenshots/04-dossier-competences.png) | ![Feedback](media/screenshots/10-feedback-challenger.png) |

Les autres captures sont dans [media/screenshots](media/screenshots).

## Architecture

```mermaid
flowchart LR
    subgraph Entrées
        CV[CV PDF / DOCX / TXT]
        MI[Fiches de mission]
    end
    CV --> EX[Extraction<br/>LLM ou règles]
    MI --> EX
    EX --> P[(Profils structurés)]
    P --> EMB[Embeddings]
    P --> M[Matching hybride<br/>explicable]
    EMB --> M
    EMB --> CL[Clustering<br/>+ carte 2D]
    P --> AG[Agent IA<br/>outils + preuves]
    M --> AG
    P --> DOS[Dossiers de<br/>compétences]
    M --> UI[Application<br/>Streamlit]
    CL --> UI
    AG --> UI
    DOS --> UI
    UI --> FB[Feedback 👍 / 👎] --> EV[Évaluation<br/>du score]
```

| | Édition Cloud | Édition locale |
|---|---|---|
| **Infrastructure** | Databricks : Unity Catalog, Jobs, Databricks Apps | Docker Compose : 3 conteneurs, base non exposée |
| **Données** | Tables Delta (bronze, silver, gold) et Volumes | PostgreSQL 16 avec pgvector |
| **Extraction et agent** | Azure AI Foundry (GPT-4.1-mini) | LLM externe via API (Anthropic), désactivable |
| **Embeddings** | `text-embedding-3-large` | Modèles open source locaux : Qwen3-Embedding-0.6B sur GPU, e5-small sur CPU |
| **Recherche documentaire** | Foundry File Search / Vector Store | Recherche vectorielle pgvector |
| **Confidentialité** | Données dans le tenant Azure | Mode **100 % local** possible : aucun appel externe |
| **Suivi des modèles** | Intégration MLflow du modèle concurrent écrite, non exécutée (aucun avis réel) | Serveur MLflow local : runs d'évaluation et registre des versions du score |

Détails : [docs/architecture.md](docs/architecture.md).

## Le modèle de score : du premier au second, et leur suivi

### Modèle 1 · une formule à poids métier (stage)

Le premier score est une somme pondérée fixée par expertise métier : **40 % compétences obligatoires, 35 %
similarité sémantique, 15 % expérience, 10 % certifications**. C'est toujours le score de l'édition Cloud.
Il a été contrôlé trois fois, sans jamais pouvoir être départagé :

| Contrôle | Résultat |
|---|---|
| Accord avec des avis 👍 / 👎 (31 avis d'un seul évaluateur, jeu fictif) | **AUC 0,895** ; un modèle appris concurrent fait 0,859 : pas mieux |
| Jeu Data / IA synthétique : 64 CV × 12 missions, 768 couples annotés par un LLM-juge | 1er candidat pertinent pour **12 missions sur 12**, nDCG@5 **0,965** ; un modèle appris atteint le même plafond |
| De nouveaux signaux, testés sur un jeu synthétique neuf | Gain apparent en validation croisée (0,979 contre 0,965) qui **disparaît** sur données neuves (0,980 contre 0,986) : surapprentissage détecté, signaux écartés |

Conclusion : ces données étaient trop faciles pour dire si les poids étaient les bons. Il fallait de vraies données.

### Modèle 2 · des poids appris sur données réelles (édition locale)

- **Données** : 48 offres × 950 profils IT réels anonymisés (Djinni, licence MIT), 1 865 couples annotés à l'aveugle par
  un LLM-juge (accord entre deux juges : κ = 0,90).
- **Protocole** : classement par paires, validation croisée imbriquée groupée par offre, règle de décision écrite
  avant le test, code figé par empreinte, test lancé une seule fois.

| Sur 18 offres jamais vues (nDCG@10) | Résultat |
|---|---|
| Modèle 1 (formule 40/35/15/10) | 0,655 |
| **Modèle 2, banc (10 signaux, linéaire)** | **0,802** : +0,147, IC à 95 % [0,08 ; 0,22] ; écart entraînement / validation 0,01, **pas de surapprentissage** |
| Arbres boostés (contrôle) | 0,774 : surapprennent (écart 0,05) sans faire mieux, écartés |
| **Modèle 2, version produit** (5 signaux que l'application calcule) | +0,067 sur un test vierge, avec l'autre modèle d'embeddings |

Nouveaux poids du produit : **sémantique 30 %, expérience 26 %, intitulé du poste 16 %, compétences 9 %, couverture 9 %,
certifications 10 %**. Sur de vraies offres, l'expérience et l'adéquation au métier comptent bien plus que la liste
des compétences.

### Le suivi des modèles dans MLflow

Les deux modèles et toutes leurs évaluations sont tracés dans un **serveur MLflow local** (conteneur Docker) :
un run par modèle et par jeu de données, avec paramètres, métriques, courbes d'apprentissage, source et empreinte
des résultats. Le **registre** versionne le score livré : version 1 = Modèle 1 (alias `historique`),
version 2 = Modèle 2 (alias `production`, celle qu'applique l'application). Les modèles suivants s'y ajouteront
comme version 3, 4…

| Registre des versions du score | Run du modèle retenu |
|---|---|
| ![Registre MLflow](media/screenshots/11-mlflow-registre.png) | ![Run MLflow](media/screenshots/12-mlflow-run.png) |

> Le suivi a été mis en place après les évaluations : l'historique y est repris depuis les rapports de résultats
> figés, sans relancer le test, pour ne pas fausser le protocole.

**Dans l'application, une page « Modèles ML »** lit MLflow en lecture seule :
- la version du score en production et **la vérification qu'elle a exactement les poids appliqués** ;
- les poids du Modèle 1 face au Modèle 2 ;
- le registre des versions ;
- la comparaison de tous les modèles sur les offres jamais vues, avec intervalles de confiance ;
- le diagnostic de sur- et sous-apprentissage, avec la courbe d'apprentissage ;
- les contrôles du Modèle 1.

| Score en production et poids des deux modèles | Comparaison et diagnostic |
|---|---|
| ![Page Modèles ML](media/screenshots/13-modeles-ml.png) | ![Comparaison des modèles](media/screenshots/14-modeles-ml-comparaison.png) |

### Autres mesures

| Mesure | Résultat |
|---|---|
| Stabilité du clustering (ARI) | **0,66** en local, 0,61 sur le Cloud |
| Choix du modèle d'embeddings | 3 modèles open source comparés : **Qwen3** retenu sur GPU (AUC 0,95 sur les paires de compétences), **e5-small** sur CPU (100× plus rapide sans GPU) |
| Coût d'une question à l'assistant | **≈ 0,01 à 0,02 $** |
| Tests automatisés (édition locale) | **103** : unitaires, intégration PostgreSQL et interface |

Méthode et limites : [docs/evaluation.md](docs/evaluation.md).

## Choix techniques

- **Un score explicable, aux poids mesurés.** Le score reste une somme pondérée de critères lisibles, donc chaque
  point se justifie face à un recruteur. Ses poids ont été appris sur des données réelles annotées, avec un
  protocole contre le surapprentissage (découpage par offre, validation croisée imbriquée, test unique). Des
  modèles plus complexes (arbres boostés) ont été évalués : ils surapprennent sans faire mieux, donc ils sont écartés.
- **Un LLM encadré.** Le LLM extrait et reformule, mais ne décide pas. L'agent doit citer une preuve issue des
  outils pour chaque affirmation. Les reformulations des dossiers sont vérifiées mot à mot face au CV.
- **La confidentialité par conception.**
  - Coordonnées masquées avant tout envoi à un LLM.
  - Mode entièrement local et fonctionnalités LLM activables une à une.
  - Anonymisation contrôlée des dossiers, avec génération bloquée si une donnée personnelle subsiste.
  - Sauvegardes chiffrées (AES-256-GCM), rôles (lecteur, manager, administrateur) et journal d'audit.
- **Des calculs incrémentaux.** Signatures de paires (CV, mission, modèle, version du score) : seul ce qui a
  changé est recalculé. File de traitements PostgreSQL (`FOR UPDATE SKIP LOCKED`).
- **Des coûts maîtrisés.** Budget mensuel LLM, plafond de jetons par opération et suivi par appel.

Détails : [docs/choix-techniques.md](docs/choix-techniques.md).

## Stack

`Python` · `Streamlit` · `PostgreSQL` · `pgvector` · `Docker` · `Databricks` · `Delta Lake` · `Azure AI Foundry` ·
`sentence-transformers` · `PyTorch` · `scikit-learn` · `MLflow` · `Plotly` · `pytest`

## Données

- **Évaluation, captures 01, 02, 03, 05 à 07 et vidéo principale** : édition locale, offres et profils **réels
  anonymisés** du [Djinni Recruitment Dataset](https://aclanthology.org/2024.unlp-1.2) (licence MIT). Les profils
  n'ont pas de nom : ils sont affichés « Profil Djinni Cxxxx ». L'application les traite en mode 100 % local ; seule
  l'annotation du banc d'évaluation a été faite par un LLM-juge.
- **Captures 04, 08 à 10 et vidéo précédente** : jeu **fictif** de 30 CV et 9 missions générés pour les tests.
- **Captures 11 à 14** : interface MLflow et page « Modèles ML » ; elles ne contiennent que des paramètres, des
  mesures et des poids, aucun CV.
- Aucun CV de personne identifiable n'apparaît dans ce dépôt.

## Auteur

**Zakaria Fayssal**. Code source disponible sur demande.
