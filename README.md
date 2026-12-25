# Modèle de langage entraîné depuis zéro

Un petit modèle de langage français entraîné **depuis zéro** le 25 décembre 2026 sur Colab Tesla T4 : aucun modèle pré-entraîné, aucun poids téléchargé. Architecture transformer décodeur écrite à la main (PyTorch), initialisation aléatoire, tokenizer BPE byte-level (8 000 tokens) entraîné sur le corpus.

## Chiffres

- **29 512 704 paramètres**, 8 couches, 8 têtes, dimension 512, contexte 384 tokens
- Corpus : **50 livres français du domaine public** via Project Gutenberg (Hugo, Dumas, Flaubert, Proust, Verne, Zola, Voltaire, Montaigne…), 29 974 276 caractères, 8 713 029 tokens d'entraînement + 202 594 tokens de validation tenus à l'écart. Liste complète dans `resultats.json`. Licence : domaine public / licence Project Gutenberg.
- Entraînement : 40 minutes de GPU, 5 411 steps, **99 735 552 tokens vus** (environ 11 passages sur le corpus)
- Loss : 7,48 au début → **3,10** à la fin ; loss de validation 3,80, **perplexité 44,8** sur le texte tenu à l'écart

## Échantillon généré (tel quel, prompt « Le matin, »)

> Le matin, il le restait là près du boyau des poudres; il avait, dans le courant, un peu de fièvre, qu'il avait perdu, un seul coup d'eau, sur l'ancre. Les hommes montaient. Ils avaient repris leur chemin à sortir, ils s'étaient arrêtés de Montsou. Une heure s'écoula. Une trappe d'hommes avait repris les galeries, à l'ordinaire, un bruit de pansement de la grève; et la Maheude, qui était là

Avant entraînement, le même prompt donnait du charabia (« serons hyp ang appel série Ned spéc moins boirelicité… »).

## Limites honnêtes

- Français approximatif, style roman du XIXe siècle, phrases parfois incohérentes ou répétitives.
- Ce n'est **pas un chatbot**, il ne répond pas aux questions et ne fait pas de quiz : il continue du texte.
- 40 minutes d'entraînement contre des semaines pour les grands modèles : l'écart d'échelle est énorme, c'est un modèle d'apprentissage, pas un produit.

## Tester en local (CPU)

```bash
pip install torch tokenizers
python3 generate.py "Le matin, "
```

Fichiers : `modele.pt` (poids, 118 Mo), `tokenizer.json`, `train.py` (entraînement complet), `generate.py`, `resultats.json`, `train.log`.
SHA-256 de `modele.pt` : `4495d6155df6f630139992e63e5c2fc7b3e7c6954d73b607984d52dcdb43b564`

## Récupérer les poids depuis GitHub

`modele.pt` fait 118 Mo, au-dessus de la limite GitHub de 100 Mo par fichier : il est donc découpé en base64 dans `poids/modele.pt.b64.part-00` à `part-12`. Reconstruction :

```bash
cat poids/modele.pt.b64.part-* | base64 -d > modele.pt
sha256sum modele.pt
# doit donner : 4495d6155df6f630139992e63e5c2fc7b3e7c6954d73b607984d52dcdb43b564
```
