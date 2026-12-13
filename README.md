# TP2 : détection et suivi d'une balle de tennis avec YOLOv8

Projet réalisé en binôme par Christophe Sannier et Elyse Legal, dans le cadre du cours d'IA embarquée (SE-5104A), 4e année Systèmes Embarqués, ESIEE Paris.

## Objectif

Détecter une balle de tennis dans une image ou une vidéo avec un réseau de neurones (YOLOv8 nano, Ultralytics), puis calculer la commande de suivi (dx, dy) qui indique de combien le centre de la balle est décalé par rapport au centre de l'image. L'idée est de pouvoir ensuite embarquer le modèle sur un robot (TurtleBot3 Burger).

## Contenu du dépôt

- `rapport_tp2_v2.pdf` : rapport du TP (5 pages).
- `algo1/` : notebooks d'entraînement et de détection de l'Algo 1, et son modèle exporté (`best_algo1.onnx`).
- `algo2/` : notebooks d'entraînement et de détection de l'Algo 2 (modèle retenu), ses poids (`best.pt`) et son export (`best.onnx`).

## Méthode

1. **Dataset** : photos de balles de tennis annotées avec Roboflow, divisées en train / valid, avec augmentation de données sur le train uniquement. Images en 224×224.
2. **Entraînement** : transfert d'apprentissage à partir de `yolov8n.pt` (poids pré-entraînés sur COCO), sur Google Colab.
3. **Validation** : précision, rappel, mAP50, mAP50-95 et matrice de confusion.
4. **Export** : conversion des poids en ONNX.
5. **Détection sur vidéo** : détection image par image, puis calcul de dx et dy.

Nous avons comparé deux modèles (Algo 1 et Algo 2) qui diffèrent par le dataset et les paramètres d'entraînement, puis un troisième (Algo 3) entraîné avec des images sans balle pour limiter les fausses détections.

## Résultats principaux (Algo 2, modèle retenu)

| Mesure | Valeur |
|---|---|
| Précision | 0,99 |
| Rappel | 1,00 |
| mAP50 | 1,00 |
| mAP50-95 | 0,80 |
| Inférence CPU | 34,2 ms par image |
| Inférence GPU (T4) | 5,6 ms par image |

Seuil de confiance retenu pour la détection : 0,6.

Les scores sont mesurés sur le jeu de validation, qui est petit (5 images) : ils sont donc optimistes. Les détails, les courbes et les limites (par exemple les surligneurs confondus avec la balle) sont dans le rapport.

## Utilisation

1. Ouvrir le notebook voulu dans Google Colab et choisir un GPU (T4) pour l'entraînement.
2. Monter Google Drive et ajuster les chemins des fichiers si besoin.
3. Pour récupérer le dataset, utiliser **votre propre clé API Roboflow** à la place de `"VOTRE_CLE_API"` dans le notebook. La clé n'est volontairement pas publiée dans ce dépôt.
4. Lancer les cellules dans l'ordre.

Installation locale (détection seulement) :

```
pip install ultralytics onnxruntime
```

## Références

- Documentation Ultralytics YOLOv8 : https://docs.ultralytics.com
- Roboflow : https://roboflow.com
