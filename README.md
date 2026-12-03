# AuraFit : classification de styles vestimentaires par Machine Learning

Projet de Machine Learning . Le programme reconnaît le style d'une tenue (**Minimaliste, Audacieux/Motifs, Formel/Chic, Streetwear/Casual**) à partir d'une photo, avec une approche **interprétable** : chaque image est décrite par des descripteurs visuels (couleur, texture, contours, complexité), puis classée par des modèles classiques (Random Forest, SVM, XGBoost), sans réseau de neurones profond.

> Projet académique. Les images (issues de Pinterest) appartiennent à leurs auteurs : elles ne sont **pas** publiées dans ce dépôt.

## Résultat en bref

| Mesure | Valeur |
|---|---|
| Meilleur modèle | XGBoost |
| Test (78 photos jamais vues) | **48 bien classées, soit environ 61,5 %** |
| Hasard (4 classes) | 25 % |

![Matrice de confusion](docs/confusion_matrix.png)

| Style | Photos de test | Bien classées |
|---|---|---|
| streetwear_casual | 19 | 17 |
| audacieux_motifs | 19 | 15 |
| formel_chic | 20 | 9 |
| minimaliste | 20 | 7 |

Lecture : le streetwear et l'audacieux sont bien reconnus ; le formel et le minimaliste se confondent (11 photos échangées), car ils partagent des couleurs sobres et des lignes nettes. Avec 78 photos de test, une photo change le score d'environ 1,3 point : parlez de « environ 60 % ».

Importance des descripteurs : la texture, la couleur et les orientations de lignes comptent toutes, sans qu'aucune ne domine.

![Importance des features](docs/importance.png)

## Méthode

1. **Données** : photos triées par style (nom du dossier = étiquette), doublons supprimés, découpage train/test sans image en commun.
2. **Descripteurs (environ 60 par image)** :

| Famille | Mesures |
|---|---|
| Couleur | Histogramme de teinte, saturation, luminosité, pixels neutres, 4 couleurs dominantes (K-Means, espace Lab) |
| Texture | LBP, GLCM (contraste, homogénéité, énergie, corrélation), énergie haute fréquence (FFT) |
| Contours | Densité de contours (Canny), orientation des gradients (Sobel) |
| Complexité | Entropie de Shannon |

3. **Modèles** : Random Forest, SVM (noyau RBF), XGBoost, comparés par validation croisée stratifiée à 5 plis (F1 macro).
4. **Évaluation** : test final unique, matrice de confusion, permutation importance.
5. **Démo** : une photo en entrée, le style prédit et les probabilités en sortie.

## Structure du projet

```
Project_style/
├── data/                  (non versionné : images et CSV)
│   ├── split/train/<style>/   split/test/<style>/
│   └── processed/             features_train.csv, features_test.csv
├── models/                (sorties générées)
├── docs/                  (images utilisées dans ce README)
├── src/
|   ├──megre_to_raw.py
│   ├── remove_duplicates.py   supprime les doublons
│   ├── split_dataset.py       découpe en train / test (80 / 20)
│   ├── count_images.py        compte les images par style
│   ├── check_leakage.py       détecte les quasi-doublons train/test
│   ├── extract_features.py    photos -> descripteurs (CSV)
│   ├── train.py               compare les modèles, évalue, sauvegarde
│   ├── visuals.py             photo, contours et palette par style
│   └── radiography.py         images détaillées d'une tenue
├── demo.py                (démo avec fenêtre Tkinter)
├── app.py                 (démo web Streamlit, optionnelle)
├── requirements.txt
└── README.md
```

## Préparer le dataset

Les images ne sont pas fournies. Pour reconstituer un dataset :

1. Placer vos images dans `data/import/<train|val|test>/<style>/`, ou directement dans `data/raw/<style>/`.
2. `python src/merge_to_raw.py` (si vous partez de `data/import`)
3. `python src/remove_duplicates.py`
4. `python src/split_dataset.py`
5. Contrôler avec `python src/count_images.py` puis `python src/check_leakage.py` (doit afficher 0 ou presque 0).

## Utilisation

```bash
python src/extract_features.py   # crée data/processed/*.csv
python src/train.py              # entraîne, évalue, sauvegarde models/
python src/visuals.py            # models/visual_examples.png
python src/radiography.py        # models/radiographie/
python demo.py                   # démo Tkinter
python -m streamlit run app.py   # démo web (optionnelle)
```

## Bonnes pratiques appliquées

- Découpage train/test fait **avant** toute extraction ; le test n'est utilisé qu'une fois.
- Comparaison des modèles par validation croisée sur le train uniquement.
- Mise à l'échelle dans un `Pipeline` (pas de fuite de données).
- Métrique principale : F1 macro, qui traite les 4 styles à égalité.
- Une fuite de données (images présentes en train et en test, score de 100 %) a été détectée grâce à l'écart avec la validation croisée, puis corrigée par un nouveau découpage sans recouvrement.

## Limites

- Petit dataset : résultats instables.
- Étiquettes subjectives (un style est une opinion).
- Le fond de l'image influence les couleurs et les textures.
- Formel et Minimaliste se ressemblent beaucoup.

## Pistes d'amélioration

1. Agrandir le dataset et nettoyer les étiquettes ambiguës.
2. Isoler le vêtement du fond (segmentation).
3. Ajouter des descripteurs ciblés (lignes verticales, symétrie).
4. Régler les hyperparamètres (GridSearchCV) sur le train.
5. Comparer avec un réseau pré-entraîné (ResNet) et expliquer les prédictions avec SHAP.

## Technologies

Python, Pillow, NumPy, pandas, scikit-image, scikit-learn, XGBoost, matplotlib, imagehash, joblib, Tkinter, Streamlit.

## Auteurs

Ghlissi Samar


