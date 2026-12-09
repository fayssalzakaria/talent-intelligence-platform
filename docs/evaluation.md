# Évaluation

La section 1 suit l'histoire du score dans l'ordre :
- **Modèle 1**, la formule à poids métier 40/35/15/10, contrôlée sur un jeu fictif de 30 CV (1), puis sur des jeux
  synthétiques Data / IA (1 bis) ;
- **Modèle 2**, des poids appris sur données réelles, Djinni (1 ter) ;
- leur **suivi dans MLflow** (1 quater).

Les sections 2 à 5 portent sur le jeu fictif de 30 CV et 9 missions. Ce sont des ordres de grandeur sur un petit
échantillon, pas des résultats de production.

## 1. Le score de matching face au jugement humain

**Protocole :**
- Un recruteur donne un avis 👍 ou 👎 sur des couples candidat–mission, notamment sur les cas limites
  (rangs 3 à 10), là où le score hésite.
- On mesure l'**AUC** : la probabilité qu'un candidat jugé pertinent soit mieux classé qu'un candidat jugé non
  pertinent.

| Méthode | AUC |
|---|---|
| **Score métier** (40 % compétences, 35 % sémantique, 15 % expérience, 10 % certifications) | **0,895** |
| Régression logistique sur les 4 composantes (validation croisée à 5 plis) | 0,859 |

**Lecture :**
- Le score explicable range correctement environ **9 paires sur 10**.
- Le modèle appris ne fait pas mieux. L'écart (−0,036) tient au hasard avec 31 avis.
- Décision : **le score transparent reste le classement officiel**. Le modèle sert de contrôle.

**Ce que révèlent les coefficients du modèle :**
- **Compétences : 1,59.** C'est ce qui pèse le plus dans le jugement du recruteur.
- **Sémantique : 0,91.**
- **Expérience : ≈ 0.** Presque tous les candidats dépassent le minimum demandé, donc ce critère ne les
  départage pas.
- **Certifications : 0.** Aucune mission n'en exigeait.

### 1 bis. Évaluation élargie : 64 CV × 12 missions Data / IA, LLM-juge

**Protocole**
- Données : 64 CV et 12 missions fictifs, spécialisés Data / IA, soit 768 couples.
- Cas difficiles ajoutés volontairement :
  - un cloud différent ;
  - une certification « A ou B obligatoire » ;
  - une surqualification ou une sous-qualification ;
  - une reconversion ;
  - une liste de mots-clés sans expérience démontrée.
- Annotation : un **LLM-juge** note chaque couple à l'aveugle (0 = non pertinent, 1 = partiel, 2 = pertinent),
  avant tout calcul de score.
- Scores : code de la plateforme inchangé (extraction par règles, Qwen3 sur GPU).

| Classement | nDCG@5 | Pertinent vs partiel (AUC) | 1er candidat pertinent |
|---|---|---|---|
| **Score hybride (produit)** | **0,965** | **0,910** | **12 / 12** |
| Sémantique seule | 0,943 | 0,840 | 12 / 12 |
| Compétences seules | 0,921 | 0,866 | 11 / 12 |
| Classement appris par paires (mission exclue) | 0,964 | 0,909 | 12 / 12 |

**Ce que montre cette évaluation**
- **Sur des profils proches, les critères explicites font la différence** : 0,910 contre 0,840 pour la
  sémantique seule. C'est l'inverse du jeu de 30 CV généralistes, donc l'avantage dépend des données.
- **La formule est au plafond.** Un modèle appris sur les mêmes quatre composantes atteint le même niveau (0,909).
  Il retrouve presque les mêmes poids : 0,72 / 0,66 / 0,22 / 0,07, contre 0,71 / 0,62 / 0,27 / 0,18 pour
  la formule (poids ramenés à la même échelle). Pour progresser, il faut de nouveaux signaux, pas un modèle plus complexe.
- **Deux défauts d'extraction mis au jour, puis corrigés** :
  - une certification « A ou B obligatoire » était ignorée ;
  - des projets universitaires étaient comptés comme expérience professionnelle.

**Nouveaux signaux testés sur des données jamais vues**
- **Signaux ajoutés** aux quatre composantes du produit :
  - compétences souhaitées ;
  - similarité des intitulés ;
  - compétences prouvées par l'expérience ;
  - surqualification.
- **Protocole** : le modèle a été entraîné, puis son code figé. Un jeu de test neuf a ensuite été créé et annoté :
  41 CV et 8 missions, de métiers absents de l'entraînement.
- **Résultat** : en validation croisée, les nouveaux signaux semblaient aider (nDCG@5 de 0,979 contre 0,965).
  **Sur le jeu neuf, le gain disparaît** : 0,980 contre 0,986 pour la formule.
- **Conclusion** : la formule explicable est conservée. Pour départager les modèles, il faut des avis humains
  réels, pas plus de critères.

**Limites**
- Annotation par un LLM, pas par des recruteurs humains.
- Données synthétiques, générées par le même modèle que le juge : les résultats sont probablement optimistes.
- Les AUC globales (≈ 0,99) ne sont pas informatives : la plupart des couples non pertinents relèvent d'un autre
  métier et sont faciles à écarter.

### 1 ter. Données réelles : 48 offres × 950 profils (Djinni Recruitment Dataset)

**Protocole**
- **Données** : offres et profils **réels et anonymisés** d'une plateforme d'emploi IT, publiés sous licence MIT
  (Djinni Recruitment Dataset, UNLP 2024). Les familles retenues sont Data Science, Data Engineer et Data Analyst,
  plus des profils voisins pour créer de vrais cas difficiles.
- **Annotation** : 1 865 couples notés de 0 à 3 par un **LLM-juge** dans le rôle d'un recruteur, à l'aveugle, selon
  une grille écrite à l'avance. Les couples sont choisis par *pooling* : les meilleurs de cinq classements
  différents, plus des tirages au hasard.
- **Fiabilité** : un second juge indépendant a ré-annoté 313 couples. Kappa pondéré : **0,895**.
- **Contre le surapprentissage** :
  - découpage figé **par offre** : 30 offres de développement et 18 offres de test ;
  - hyperparamètres choisis par validation croisée imbriquée ;
  - règle de décision écrite avant le test ;
  - test lancé **une seule fois**, avec l'empreinte du code vérifiée.

| Test : 18 offres jamais vues | nDCG@10 | Précision@5 | AUC pertinent |
|---|---|---|---|
| Score hybride actuel (formule fixe) | 0,655 | 0,70 | 0,833 |
| Sémantique seule | 0,611 | 0,60 | 0,738 |
| **Modèle linéaire appris, 10 signaux** | **0,802** | **0,82** | **0,901** |

**Lecture**
- **+0,147 de nDCG@10** sur des offres jamais vues, avec un IC à 95 % de [0,079 ; 0,215] : le gain est net.
- **Ni sur- ni sous-apprentissage.**
  - Modèle linéaire : l'écart entre entraînement et validation n'est que de 0,01.
  - Arbres boostés : ils surapprennent légèrement (écart de 0,05) sans faire mieux, donc ils sont écartés.
  - Linéaire sur les 3 seules composantes du produit : il plafonne à 0,74. Il manque des signaux, pas des données.
- **Ce qui compte sur de vraies offres** :
  - l'expérience minimale ;
  - la similarité des intitulés ;
  - le niveau d'anglais demandé.

  La pondération fixe 40/35/15/10 les sous-estime.
- Le modèle reste **explicable** : c'est une somme pondérée de 10 signaux lisibles.
- **Plafond** : le second juge, utilisé comme classement, obtient 0,911. Le modèle en atteint 88 %.

**Intégration dans l'édition locale.**
- L'application ne garde que les signaux présents dans ses fiches : sémantique, expérience, intitulé, compétences
  et couverture.
- Les poids appris remplacent 40/35/15/10. Les certifications gardent leur poids métier de 10 %, faute d'exemples.
- Les similarités sont étalonnées par modèle d'embeddings, pour que les poids restent valables sur GPU (Qwen3)
  comme sur CPU (e5-small).

Résultats en nDCG@10 :
- sur GPU (Qwen3), en validation croisée imbriquée : **0,754 contre 0,676** pour la formule ;
- sur CPU (e5-small), sur un test vierge : **0,706 contre 0,639**, soit +0,067 avec un IC à 95 % de [0,016 ; 0,123].

**Limites** :
- Annotations par un LLM, pas par des recruteurs humains. Les deux juges sont des instances du même modèle.
- Mesures calculées dans le vivier annoté.
- Compétences extraites par un dictionnaire Data / IA propre à ce banc d'essai.
- Données d'un seul marché (Ukraine, 2020–2023).

### 1 quater. Suivi des modèles dans MLflow

- **Serveur** : MLflow 3 en local, dans un conteneur Docker facultatif (base SQLite et artefacts dans un volume).
  Il ne reçoit que des paramètres, des mesures et des poids, jamais de CV.
- **Expérience `talent-score`** : un run parent par modèle, un run enfant par évaluation.
  - Modèle 1 : jeu synthétique Data / IA, jeu synthétique neuf, données réelles Djinni (référence).
  - Références sans apprentissage : sémantique seule, BM25, compétences seules.
  - Modèle 2 :
    - l'essai écarté sur données synthétiques ;
    - les trois modèles du banc Djinni, avec leurs hyperparamètres, l'écart entraînement / validation et la courbe
      d'apprentissage ;
    - la version produit.

  Chaque run porte la source de ses résultats et son empreinte SHA-256.
- **Registre `talent-score-matching`** : le score est enregistré comme un modèle MLflow (pyfunc), avec la même
  renormalisation des critères inconnus que l'application.
  - Version 1 : Modèle 1, alias `historique`.
  - Version 2 : Modèle 2, alias `production`. Ses poids sont vérifiés identiques à ceux du code avant
    l'enregistrement.
  - Le modèle rechargé depuis le registre redonne exactement le score de l'application.
- **Honnêteté du protocole** : le suivi a été ajouté après les évaluations. L'historique est relu dans les rapports
  figés. Le test Djinni n'a pas été relancé, et l'empreinte du script figé est revérifiée avant toute reprise.
- **Modèles suivants** : chaque nouveau modèle devient un run, puis une version 3, 4… du registre. L'alias
  `production` ne bouge qu'après un test sur des offres jamais vues.

![Registre MLflow](../media/screenshots/11-mlflow-registre.png)

## 2. Le choix du modèle d'embeddings

Trois modèles open source ont été comparés pour l'édition locale, sur les 30 CV et 9 missions fictifs. Mesures du
15/10/2026, sur un PC avec une NVIDIA RTX 4070 (12 Go) et un processeur à 24 threads.

**Protocole :**
- un CV est jugé pertinent pour la mission de sa famille de métier ;
- chaque modèle classe les CV pour chaque mission ;
- on mesure la qualité du classement, la finesse du modèle sur des paires de compétences et la vitesse.

| | Qwen3-Embedding-0.6B | BGE-M3 | multilingual-e5-small |
|---|---|---|---|
| Classement CV ↔ mission (nDCG@5 / MRR) | 0,875 / 1,00 | 0,859 / 1,00 | **0,906** / 1,00 |
| Compétences proches ou éloignées bien distinguées (AUC) | **0,95** | 0,78 | 0,77 |
| Requêtes anglaises sur CV français (nDCG@5) | 0,80 | 0,81 | **0,90** |
| Étendue des similarités mission ↔ CV | **0,37 – 0,87** | 0,48 – 0,88 | 0,83 – 0,94 |
| Vitesse sur GPU | 100 CV/s | **245 CV/s** | 143 CV/s |
| Vitesse sur CPU | 0,2 CV/s | 2,3 CV/s | **21 CV/s** |
| Mémoire GPU (fp16) | 2,1 Go | 1,2 Go | **0,3 Go** |
| Stabilité du clustering (ARI)* | **0,84** | 0,56 | 0,70 |
| Dimension · licence | 1024 · Apache-2.0 | 1024 · MIT | 384 · MIT |

\* Mesurée dans les conditions du banc d'essai, avec des profils extraits par règles locales. La valeur de 0,66 de
la section 3 vient de l'application réelle.

**Décision : le modèle dépend du matériel, choisi automatiquement au démarrage.**
- **Avec un GPU : Qwen3-Embedding-0.6B.** C'est le seul qui distingue nettement les compétences proches des
  compétences éloignées. Ses similarités s'étalent de 0,37 à 0,87, donc la partie sémantique du score (35 %)
  départage réellement les profils.
- **Sans GPU : multilingual-e5-small.** Qwen3 tombe à 0,2 CV/s sur processeur, soit plus d'une heure pour 1 000 CV.
  e5-small en traite 21 par seconde et classe aussi bien. Sa limite : ses similarités sont resserrées (0,83 à 0,94),
  donc la partie sémantique départage moins.
- **BGE-M3** reste disponible en option. Il est rapide sur GPU, mais il ne fait mieux que Qwen3 sur aucun critère
  de qualité.

Avec 9 missions, quelques points d'écart ne sont pas significatifs. Le banc d'essai sert à écarter un modèle
inadapté, pas à mesurer une précision réelle.

## 3. Le clustering des profils

**Méthode de sélection automatique.**

Le système compare, de façon non supervisée :
- **3 représentations des profils** : embeddings, TF-IDF des compétences, et une combinaison des deux ;
- **3 algorithmes** : k-means, k-means sphérique et classification hiérarchique cosinus ;
- **un nombre de groupes K de 2 à 9.**

Chaque partition est notée par la silhouette, combinée dans l'espace sémantique et dans l'espace des
compétences, et par sa **stabilité** : l'ARI moyen sur 5 sous-échantillons de 80 %.

Une partition est refusée si elle est instable, si sa structure est trop faible ou si ses groupes sont trop
petits. Entre deux partitions dont le score est à 5 % près, on garde la plus stable, puis la plus simple.

| Édition | Stabilité (ARI) |
|---|---|
| Locale (Qwen3-Embedding) | **0,66** |
| Cloud (text-embedding-3-large) | 0,61 |

Les groupes sont nommés automatiquement par leurs **termes distinctifs** (c-TF-IDF), par exemple
« React · TypeScript · Jest » ou « PySpark · Data Engineer · Azure Databricks ».

La carte 2D propose deux projections :
- **l'ACP**, fidèle aux distances ;
- **la LDA**, qui sépare visuellement les groupes.

Ces projections servent uniquement à l'**affichage** : elles n'influencent pas le clustering.

## 4. L'assistant IA

| Mesure | Valeur typique |
|---|---|
| Latence | 5 à 10 s |
| Coût par question | ≈ 0,01 à 0,02 $ |
| Preuves | chaque affirmation cite une preuve issue d'un outil (E1, E2…) |

**Garde-fous vérifiés par des tests automatisés :**
- preuve citée inexistante ;
- classement affirmé sans score officiel ;
- dénombrement affirmé sans recherche ;
- absence affirmée sans vérification ;
- question hors des données.

## 5. Qualité logicielle

**103 tests automatisés** sur l'édition locale :
- unitaires ;
- intégration sur une vraie base PostgreSQL ;
- tests de l'interface Streamlit.

Le LLM et les embeddings sont simulés dans les tests : ils sont reproductibles et ne coûtent rien.

## Limites connues

- **Peu de données.** 30 CV et 31 avis : les écarts de quelques points ne sont pas significatifs.
- **Équivalences de compétences écrites à la main**, par exemple « REST API » = « API REST », et « pytest »
  couvre « tests automatisés ». Une catégorie absente de la liste n'est captée que par la similarité sémantique.
- **Les avis reflètent un seul évaluateur.**
