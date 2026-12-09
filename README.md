# Talent Intelligence Platform

**Trouver le bon consultant pour une mission, expliquer pourquoi, et le vérifier.**

Plateforme de staffing pour une ESN : elle lit des CV et des fiches de mission hétérogènes (PDF, Word, texte),
classe les consultants pour chaque mission avec un score explicable, cartographie les profils, répond aux
questions des recruteurs avec des sources vérifiables et génère des dossiers de compétences anonymisés.

Le projet existe en **deux éditions**, construites l'une après l'autre :
- une édition **Cloud** sur Databricks et Azure, livrable de mon stage ;
- une édition **locale** sur Docker : les mêmes algorithmes portés sur une seule machine, pour que les CV ne la
  quittent pas. C'est sur elle que portent les évaluations.

Le passage de l'une à l'autre est expliqué plus bas : [De Databricks au local](#de-databricks-au-local).

> Ce dépôt est une **vitrine** : présentation, captures, vidéo et choix techniques. Le code source est privé et
> **disponible sur demande** pour un entretien.

![Aperçu de l'application](media/apercu.gif)

## 🎬 Démonstration

▶️ **[Vidéo de démonstration (2 min 33)](media/demo.mp4)** : parcours complet de l'édition locale, sur **8 offres et
201 profils réels anonymisés** (Djinni Recruitment Dataset, licence MIT), plus 3 CV fictifs.

Ce qu'on y voit, dans l'ordre :
1. les statistiques, les consultants et les missions ;
2. le classement d'une mission par le score aux poids appris, avec les candidats écartés et le calcul du score ;
3. la carte des clusters et la page « Modèles ML » ;
4. le passage du **mode 100 % local** au **mode assisté**, fonction par fonction ;
5. l'assistant, qui répond avec ses sources, puis la recherche dans les documents ;
6. un dossier de compétences dans ses deux mises en page, sans LLM puis avec.

> La vidéo a été enregistrée avec Claude Sonnet 5.5 pour l'assistant. Il utilise depuis Claude Haiku 5.5, environ
> dix fois moins cher par question sur mes mesures : voir [l'évaluation de l'assistant](#ce-qui-a-été-évalué).

▶️ [Première vidéo (1 min 38)](media/demo-v1-jeu-fictif.mp4) : ancienne version, sur un jeu fictif de 30 CV.

## Fonctionnalités

| | |
|---|---|
| **Extraction des CV et des missions** | Lecture PDF / DOCX / TXT et profil structuré (compétences, expériences, certifications, années). Extraction par LLM externe, par un **petit modèle fine-tuné qui tourne sur la machine** (Qwen2.5-0.5B + LoRA) ou par règles locales. Versionnement des CV et déduplication. |
| **Matching explicable** | Score hybride, somme pondérée de critères lisibles. Édition locale : **poids appris sur données réelles** (sémantique 30 %, expérience 26 %, intitulé 16 %, compétences 9 %, couverture 9 %, certifications 10 %). Édition Cloud : 40 % compétences, 35 % sémantique, 15 % expérience, 10 % certifications. Décomposition détaillée, filtres éliminatoires, rang du candidat face au reste du classement, comparaison côte à côte de la fiche de mission et des CV du top 3. |
| **Cartographie des profils** | Clustering non supervisé des consultants, avec un nombre de groupes choisi automatiquement. Familles nommées par leurs termes distinctifs. Carte 2D (ACP et LDA). |
| **Assistant IA agentique** | Questions en langage naturel. L'agent appelle des outils (recherche, profils, scores, comparaison, couverture de compétences) et chaque affirmation cite une preuve (E1, E2…). Une réponse sans preuve valide est rejetée. Évalué sur un banc de 34 questions : **92 % de réponses justes, aucune réponse fausse affichée**. |
| **Dossiers de compétences** | CV anonymisé aux couleurs de l'entreprise, en Word et PDF, ciblé sur une mission. Deux mises en page : une page sobre sans LLM, et une page qui s'adapte à l'offre avec LLM (points forts, compétences demandées mises en évidence). La version LLM est vérifiée : une compétence ou un chiffre inventé la fait rejeter. |
| **Confidentialité réglable** | Mode 100 % local, ou mode assisté où chaque fonction LLM s'active séparément. Coordonnées masquées et noms remplacés par des jetons avant tout envoi. |
| **Boucle de feedback** | Avis 👍 / 👎 des recruteurs et évaluation d'un modèle d'apprentissage concurrent du score métier. |
| **Pilotage** | Vue d'ensemble, statistiques, suivi des traitements, consommation et budget LLM, journal d'audit. |

## Captures

Données réelles anonymisées (Djinni, 8 offres de test et 201 profils, plus 3 CV fictifs) :

| Classement d'une mission | Décomposition du score appris |
|---|---|
| ![Matching](media/screenshots/05-matching.png) | ![Explication](media/screenshots/05c-matching-comparaison.png) |
| **Carte des profils (clusters)** | **Familles retrouvées sans supervision** |
| ![Clusters](media/screenshots/06-clusters-carte.png) | ![Familles](media/screenshots/07-clusters-familles.png) |
| **Assistant : réponse et sources consultées** | **Confidentialité : chaque fonction LLM s'active séparément** |
| ![Assistant](media/screenshots/08-assistant-ia.png) | ![Confidentialité](media/screenshots/15-confidentialite.png) |

Le clustering, non supervisé, retrouve seul les trois métiers du jeu : Data Engineer, Data Scientist et Data Analyst.

**Dossier de compétences** (CV fictif) : à gauche la mise en page sans LLM, à droite celle qui s'adapte à l'offre.

![Dossier de compétences, deux mises en page](media/screenshots/04-dossier-competences.png)

Les autres captures sont dans [media/screenshots](media/screenshots).

## Architecture

```mermaid
flowchart LR
    subgraph Entrées
        CV[CV PDF / DOCX / TXT]
        MI[Fiches de mission]
    end
    CV --> EX[Extraction<br/>LLM, modèle local fine-tuné ou règles]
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
| **Confidentialité** | Données dans le tenant Azure | Mode **100 % local** possible : aucun appel externe, extraction par un modèle fine-tuné local |
| **Suivi des modèles** | Intégration MLflow du modèle concurrent écrite, non exécutée (aucun avis réel) | Serveur MLflow local : runs d'évaluation, registre des versions du score et de l'extracteur fine-tuné |

Détails : [docs/architecture.md](docs/architecture.md).

## De Databricks au local

| Période | Étape | Ce qui en sort |
|---|---|---|
| Juin – août 2026 (stage) | **Édition Cloud**, sur Databricks et Azure | Pipeline médaillon en tables Delta, extraction par LLM, matching, clustering, recherche documentaire, agent, application |
| Septembre – octobre 2026 | **Portage en édition locale**, sur Docker et PostgreSQL | Les mêmes algorithmes sur une seule machine, installés en une commande |
| Décembre 2026 | **Évaluations et modèles**, sur l'édition locale | Score appris sur données réelles, suivi MLflow, extracteur fine-tuné, pseudonymisation, banc de l'assistant |

**Pourquoi ce portage.** L'édition Cloud suppose un abonnement Azure et Databricks, envoie chaque CV à des API
Azure, et lance pour chaque action un Job serverless qui met 4 à 6 minutes à démarrer. L'édition locale vise une
petite structure : un PC, Docker, et des CV qui restent chez elle.

**Ce qui a changé : l'infrastructure.**

| Édition Cloud | Édition locale |
|---|---|
| Tables Delta, Spark, Jobs Databricks | PostgreSQL et une file de traitements interne |
| Vector Store managé | pgvector, recherche hybride vecteurs + plein texte |
| Embeddings Azure | Modèles open source, choisis par un banc d'essai |
| LLM obligatoire | LLM facultatif : règles, modèle fine-tuné local, ou LLM externe activé fonction par fonction |

**Ce qui n'a pas changé : les règles métier.** Le clustering est le même code. Les schémas de données, les
garde-fous de l'agent, la déduplication par empreinte et le calcul incrémental suivent les mêmes principes.

Les deux éditions ne se remplacent pas. Le Cloud montre le data engineering à l'échelle ; il est resté à l'état de
fin de stage, avec le premier modèle de score. Le local montre la confidentialité et l'autonomie, et c'est lui qui
a continué d'évoluer.

## Ce qui a été évalué

Chaque brique a son banc d'évaluation. Toutes ces mesures viennent de l'édition locale.

| Brique | Banc | Résultat principal |
|---|---|---|
| **Score de matching** | 1 865 couples réels annotés ; test unique sur 18 offres jamais vues | nDCG@10 **0,802** contre 0,655 pour les poids fixés à la main |
| **Extraction des CV** (modèle fine-tuné) | 4 jeux, dont 150 profils réels réservés jusqu'à la fin | N'invente pas de nom : **0,98** contre 0,58 pour le modèle de base |
| **Assistant IA** | 34 questions × 3 passages, réponses attendues calculées en SQL, notation par règles | **92 %** de réponses justes, **0** réponse fausse affichée, 0,002 $ et 6 s par question |
| **Modèles d'embeddings** | 3 modèles open source : qualité, finesse, vitesse sur CPU et GPU | Qwen3 sur GPU, e5-small sur CPU |
| **Clustering** | Stabilité (ARI) sur sous-échantillons | 0,66 en local, 0,61 sur le Cloud |
| **Recherche vectorielle** | Recherche exacte contre index HNSW, de 1 000 à 50 000 vecteurs | Recherche exacte suffisante à cette échelle |
| **Logiciel** | 122 tests automatisés | 121 réussis ; le dernier demande un modèle à télécharger |

**L'assistant en détail.** Le banc couvre 12 catégories de questions : classement, comptage, lecture d'un profil,
information absente, consultant inexistant, comparaison, tentative de contournement…
- **100 %** sur les classements, les comptages, les consultants inexistants et la tentative de contournement.
- **Les 8 échecs sur 102** : 7 refus prudents (« je ne peux pas répondre de façon fiable ») et 1 comparaison
  incomplète. Aucun n'est une réponse fausse.
- **Un défaut trouvé par le banc, puis corrigé** : le contrôle des absences trouvait « Go » dans « Django » et
  rejetait une réponse juste.
- **Le choix du modèle** : Claude Haiku 5.5 coûte 0,002 $ par question sur le banc ; Sonnet 5.5 coûtait 0,025 $
  sur 3 questions réelles.

**Ce qui n'est pas évalué** : l'accord du LLM-juge avec de vrais recruteurs, la qualité de la recherche de
passages, et l'édition Cloud en conditions réelles (précision, latence, coût).

Le détail des protocoles est ci-dessous et dans [docs/evaluation.md](docs/evaluation.md).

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

### Un petit modèle fine-tuné pour extraire les CV sans rien envoyer

En mode 100 % local, les règles ne lisent pas un CV rédigé en prose. J'ai fine-tuné **Qwen2.5-0.5B-Instruct**
(Hugging Face, Apache 2.0) par **LoRA** sur 2 400 CV **synthétiques** générés à partir de leur profil : les
étiquettes sont exactes par construction, sans LLM annotateur.
- **Entraînement** : 18 minutes sur une RTX 4070 plafonnée à 35 %, pic de 3,25 Go de VRAM.
- **Suivi** : MLflow, expérience `talent-extraction` et registre `talent-cv-extracteur`.

| Sur 150 profils réels Djinni réservés jusqu'à la fin | Même modèle non entraîné | Modèle fine-tuné |
|---|---|---|
| N'invente pas de nom (profils anonymes) | 0,58 | **0,98** |
| Années d'expérience à ±1 an | 0,31 | 0,29 |
| Temps par CV (1,25 Go de VRAM) | 1,07 s | **0,68 s** |

Sur un banc de 105 CV fictifs, les certifications passent de 0,48 à **1,0** et les langues de 0,92 à **1,0**.
Les années ne progressent pas : sur Djinni, deux profils sur trois n'en donnent aucune dans le texte. Le modèle
fine-tuné en invente simplement moins.

Une première version avait surappris : elle avait retenu une liste fermée d'intitulés. Je l'ai repérée par
analyse d'erreurs et corrigée dans les données, puis j'ai réservé un nouveau jeu de test.

Dans l'application, la page « Modèles ML » a un onglet **Extraction des CV** : version en production, comparaison
des extracteurs, courbe de perte et extracteur réellement utilisé pour chaque CV importé.

### Autres mesures

| Mesure | Résultat |
|---|---|
| Stabilité du clustering (ARI) | **0,66** en local, 0,61 sur le Cloud |
| Choix du modèle d'embeddings | 3 modèles open source comparés : **Qwen3** retenu sur GPU (AUC 0,95 sur les paires de compétences), **e5-small** sur CPU (100× plus rapide sans GPU) |
| Assistant : banc de 34 questions × 3 passages | **92 %** de réponses justes, aucune réponse fausse affichée |
| Coût d'une question à l'assistant | **0,002 $** avec Haiku 5.5 (médiane du banc) ; 0,025 $ avec Sonnet 5.5 |
| Tests automatisés (édition locale) | **122** : unitaires, intégration PostgreSQL et interface |

Méthode et limites : [docs/evaluation.md](docs/evaluation.md).

## Choix techniques

- **Un score explicable, aux poids mesurés.** Le score reste une somme pondérée de critères lisibles, donc chaque
  point se justifie face à un recruteur. Ses poids ont été appris sur des données réelles annotées, avec un
  protocole contre le surapprentissage (découpage par offre, validation croisée imbriquée, test unique). Des
  modèles plus complexes (arbres boostés) ont été évalués : ils surapprennent sans faire mieux, donc ils sont écartés.
- **Un LLM encadré.** Le LLM extrait et reformule, mais ne décide pas. L'agent doit citer une preuve issue des
  outils pour chaque affirmation. Les reformulations des dossiers sont vérifiées mot à mot face au CV.
- **La confidentialité par conception.**
  - Coordonnées masquées et noms pseudonymisés avant tout envoi à un LLM : chaque nom devient un jeton aléatoire,
    et l'application rétablit les vrais noms dans la réponse.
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

- **Évaluation du score, captures 01 à 03, 05 à 09 et vidéo principale** : édition locale, offres et profils **réels
  anonymisés** du [Djinni Recruitment Dataset](https://aclanthology.org/2024.unlp-1.2) (licence MIT). Les profils
  n'ont pas de nom : ils sont affichés « Profil Djinni Cxxxx ». S'y ajoutent 3 CV fictifs.
- **Ce qui passe par un LLM externe dans la vidéo** : l'import, le classement et les clusters tournent en mode
  100 % local. L'assistant et la mise en forme d'un dossier sont montrés en mode assisté : l'assistant interroge
  des profils Djinni, publics et déjà anonymes ; le dossier porte sur un CV fictif.
- **Banc de l'assistant** : il ne tourne que sur le jeu fictif, dans une base dédiée.
- **Captures 04 et 10, première vidéo** : jeu **fictif** de 30 CV et 9 missions générés pour les tests.
- **Captures 11 à 15** : interface MLflow, page « Modèles ML » et réglages de confidentialité ; elles ne
  contiennent que des paramètres, des mesures et des poids, aucun CV.
- Aucun CV de personne identifiable n'apparaît dans ce dépôt.

## Auteur

**Zakaria Fayssal**. Code source disponible sur demande.
