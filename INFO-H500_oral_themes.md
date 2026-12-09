# INFO-H500 – Oral : les grands thèmes

À l'oral, on te demande « tout ce que tu sais sur X ». Pour chaque thème :
- **À savoir** : le noyau que tu dois pouvoir expliquer clairement (définition, principe, formule, exemple).
- **Pour enrichir ton explication** : des mots-clés et idées à placer en une phrase. Ça montre que tu as une vue d'ensemble, même sans tout détailler.

Fréquence à l'oral (10 oraux connus) : ★★★ = très souvent, ★★ = parfois, ★ = rare.

Tout le syllabus (ch. 1 à 24) est couvert. Les chapitres jamais tombés sont rangés dans le thème auquel ils se rattachent, sous un encadré **« Lien : … »** :

| Chapitres jamais tombés | Rangés dans le thème |
| --- | --- |
| Ch. 24 Deep learning | 2. Extraction de features |
| Ch. 4 Traitement ponctuel (histogramme, LUT) | 5. Histogramme et segmentation |
| Ch. 1 Vision, ch. 3 Représentation et compression | 7. Acquisition et représentation |
| Ch. 11 Chaînes de traitement, ch. 13 Bords, ch. 15 Modèles, ch. 16–17 Exemples | 8. Segmentation : vue d'ensemble |
| Ch. 9 Opérations combinées | 10. Morphologie mathématique |

---

## 1. Filtres non linéaires / de rang (ch. 6) ★★★

**À savoir**
- Un filtre non linéaire ne calcule pas une somme pondérée des voisins (≠ convolution).
- Filtre de rang : on trie les valeurs du voisinage et on prend celle d'un rang donné.
- **Médiane** : elle prend la valeur du milieu de la liste triée. Elle est idéale contre le bruit poivre et sel, parce que les valeurs extrêmes, en bout de liste, ne sont jamais choisies. Elle garde les bords, contrairement à la moyenne qui les floute.
- **Min / max** : le min local équivaut à l'érosion et le max local à la dilatation, en niveaux de gris. Max − min donne le gradient morphologique.

**Pour enrichir ton explication**
- Histogramme local glissant : quand la fenêtre avance, on ajoute une colonne et on en retire une. C'est ce qui rend les filtres de rang rapides.
- Autres filtres basés sur le rang : égalisation locale, auto-level local, rehaussement de contraste morphologique, seuil local (utile quand l'éclairage n'est pas uniforme).
- **Bilatéral** : moyenne pondérée par deux gaussiennes, une sur la distance spatiale et une sur la différence de niveaux de gris. Il lisse sans traverser les bords. C'est LA question de suivi classique.
- **Nagao** : on prend 9 sous-régions dans une fenêtre 5x5 et on garde la moyenne de celle qui a la plus faible variance.
- **Diffusion anisotrope** (Perona-Malik) : le lissage est freiné là où le gradient est fort.
- **Non-local means** : on moyenne des pixels dont les patchs se ressemblent, même s'ils sont loin les uns des autres.
- Compromis : la médiane est plus coûteuse que la moyenne et peut arrondir les coins fins.

---

## 2. Extraction de features (ch. 20–23) ★★★

**À savoir** – structure ta réponse en 4 familles :
1. **Statistiques / spectrales** : moyenne, variance par bande. Exemple : NDVI = (NIR − R) / (NIR + R) pour mesurer la végétation.
2. **Contour** : code de chaîne de Freeman (4 ou 8 directions), périmètre, aire, compacité / circularité (4π·A / P²).
3. **Moments** : moments m_pq. Les moments centraux μ_pq sont invariants en translation et les moments normalisés en échelle. Les **7 invariants de Hu** sont invariants en translation, échelle et rotation, ce qui permet de reconnaître une forme quelle que soit sa pose.
4. **Texture** : matrice de co-occurrence (paires de niveaux de gris pour un décalage donné), d'où l'on tire contraste, énergie, homogénéité, entropie et corrélation.

**Pour enrichir ton explication**
- Pourquoi extraire des features : réduire l'image à un vecteur pour classifier ou reconnaître, et choisir des features invariantes au besoin.
- Orientation d'un objet : θ = ½·atan(2μ11 / (μ20 − μ02)).
- Aire et centroïde calculés depuis le contour (formule du lacet / shoelace).
- Approximation polygonale du contour.
- **Descripteurs de Fourier** : on voit le contour comme un signal complexe x + iy. Une fois normalisés, ils sont invariants. Les basses fréquences donnent la forme globale, les hautes les détails.
- Distance au centroïde le long du contour : constante pour un disque, avec 4 pics pour un carré.
- Convexité (aire / aire de l'enveloppe convexe), dimension fractale.
- Texture : filtres de Gabor (fréquence + orientation), coefficient de Hurst, analyse fractale.
- Ouverture vers le deep learning : un CNN apprend lui-même ses features au lieu de les concevoir à la main.

> **Lien : deep learning (ch. 24)**
> Le lien avec les features : avant, on concevait les features à la main (moments, co-occurrence, Gabor…). Un CNN les **apprend** à partir des données.
> - Les premières couches d'un CNN ressemblent aux filtres du cours (détecteurs de bords, filtres de Gabor). Ce sont des convolutions dont les noyaux sont appris.
> - Exemple du cours : reconnaissance de formes, features manuelles comparées à un petit CNN (dataset, entraînement, ce qu'on voit dans les couches).
> - Au-delà de la classification : segmentation (U-Net), détection (boîtes englobantes).
> - Tendances : vision transformers, modèles génératifs.
> - Compromis : il faut beaucoup de données annotées et de calcul, et c'est peu interprétable. Les méthodes classiques sont simples, rapides et explicables, et marchent bien avec peu de données.

---

## 3. Filtres linéaires et Fourier (ch. 5) ★★

**À savoir**
- Convolution : chaque pixel devient la somme pondérée de ses voisins, avec les poids du noyau (kernel). C'est linéaire et invariant par translation.
- Filtres : moyenne, gaussien (σ), différentiels (gradient), Laplacien.
- Bords de l'image : le noyau dépasse. On fait du zero-padding, on met une valeur constante, on réplique le bord, on fait un miroir (réflexion) ou on recadre.
- **Théorème de convolution** : une convolution dans l'espace devient une multiplication dans le domaine de Fourier. On complète le noyau par des zéros jusqu'à la taille de l'image, on multiplie les FFT, puis on fait la FFT inverse.
- Pourquoi on néglige les bords en Fourier : la DFT suppose l'image périodique (elle se répète à l'infini), donc la convolution devient circulaire.

**Pour enrichir ton explication**
- Fourier est plus rapide pour les grands noyaux (O(N log N) grâce à la FFT).
- Amplitude vs phase : la phase porte la structure. Abîmer la phase détruit l'image ; abîmer l'amplitude, beaucoup moins.
- Spectre : le centre correspond aux basses fréquences (zones lisses) et l'extérieur aux hautes fréquences (bords, bruit).
- Passe-bas = lissage, passe-haut = bords. La gaussienne reste une gaussienne dans Fourier (pas de rebonds, contrairement au filtre moyenne qui donne un sinc).
- Filtre séparable : un filtre 2D = deux filtres 1D, donc moins de calculs.
- Corrélation : comme la convolution sans retourner le noyau. Elle sert au template matching.
- Filtrage dans le spectre : supprimer un bruit périodique, corriger une image entrelacée.

---

## 4. Détection de bords (ch. 7) ★★ (souvent dans la question sur les filtres linéaires)

**À savoir**
- Gradient (Gx, Gy) : amplitude √(Gx² + Gy²), direction atan2(Gy, Gx).
- Masques :
  - **Roberts** 2x2 : [[1,0],[0,−1]] et [[0,1],[−1,0]]. Il est simple mais très sensible au bruit.
  - **Prewitt** 3x3 : [[−1,0,1],[−1,0,1],[−1,0,1]]. Il dérive dans une direction et moyenne dans l'autre.
  - **Sobel** 3x3 : [[−1,0,1],[−2,0,2],[−1,0,1]]. Il met plus de poids au centre, lisse mieux et est plus robuste au bruit.
- **Laplacien** : dérivée seconde, isotrope, [[0,1,0],[1,−4,1],[0,1,0]]. Les bords sont aux passages par zéro. Il est très sensible au bruit.

**Pour enrichir ton explication**
- Dériver amplifie le bruit, donc on lisse d'abord.
- **LoG** (gaussienne + Laplacien) ; **DoG** (différence de deux gaussiennes), une approximation du LoG utilisée dans SIFT.
- Pyramides gaussienne et laplacienne : analyse multi-échelle.
- Gradient morphologique : dilatation − érosion.
- **Canny** en 5 étapes : lissage gaussien, gradient, suppression des non-maxima, double seuil, hystérésis.

---

## 5. Histogramme et segmentation par seuillage (ch. 4, 12) ★★

> **Lien : traitement ponctuel (ch. 4)**
> L'histogramme sert d'abord à **améliorer** l'image (ch. 4), puis à la **segmenter** (ch. 12). Dans les deux cas, chaque pixel est traité seul, sans ses voisins.
> - Histogramme : nombre de pixels par niveau de gris. Normalisé, il donne des probabilités (somme = 1). Cumulé, il donne la somme progressive.
> - **LUT (look-up table)** : un tableau qui donne la nouvelle valeur pour chaque niveau, puis `g_out = lut[g_in]`. On calcule la transformation 256 fois au lieu d'une fois par pixel. Ça ne marche pas pour les images en virgule flottante (trop de valeurs possibles).
> - Exemples de LUT : négatif (255 − g), gamma, étirement de contraste (auto-level), **égalisation d'histogramme** (LUT = histogramme cumulé normalisé, qui étale les niveaux).
> - Le seuillage lui-même est une LUT : 0 sous le seuil, 1 au-dessus.

**À savoir**
- Seuil manuel : simple, mais il ne marche pas avec un éclairage non uniforme.
- **Seuil optimal** (Ridler-Calvard / isodata) : T de départ = moyenne. On sépare les pixels en deux groupes, on pose T = (m1 + m2) / 2 et on recommence jusqu'à convergence. Le seuil est au milieu des « centres de masse » des deux classes. C'est un k-means avec k = 2.
- **Otsu** : on cherche le seuil k qui maximise la variance inter-classes σB² = ω0·ω1·(μ1 − μ0)². C'est la même chose que minimiser la variance intra-classe, car la variance totale est constante.

**Pour enrichir ton explication**
- Seuil par percentile : quand on connaît la proportion d'objet (par exemple 5 % des pixels).
- Seuil par entropie (maximiser l'information des deux classes).
- Plusieurs seuils pour plusieurs classes ; seuil multispectral dans l'espace couleur.
- Corriger l'éclairage avant de seuiller : soustraction du fond, top-hat.
- Ajouter des dimensions : seuiller aussi sur la texture (entropie locale).
- Limite : on ignore la position spatiale des pixels, ce qui donne des pixels isolés. On nettoie ensuite avec de la morphologie (ouverture).

---

## 6. Transformée de Hough (ch. 19) ★★

**À savoir**
- But : retrouver des lignes même interrompues, en regroupant des pixels alignés mais pas connectés.
- La forme y = ax + b pose problème pour une verticale (pente infinie), donc on utilise **ρ = x·cos θ + y·sin θ**.
- Un point de l'image devient une sinusoïde dans l'espace (θ, ρ). Une droite devient un point, là où les sinusoïdes se croisent.
- Algorithme : on détecte les bords, chaque pixel de bord vote dans un accumulateur, puis on cherche les maxima.

**Pour enrichir ton explication**
- Lignes verticales seulement : avec cette formule, c'est θ = 0 (la normale est horizontale). θ = π/2 correspond aux lignes horizontales. Vérifie la convention du cours.
- Autres formes : **cercles** (3 paramètres xc, yc, r, donc un accumulateur 3D), ellipses, et Hough généralisée pour une forme quelconque.
- Coût : la taille de l'accumulateur et la résolution en θ / ρ jouent sur la précision et le temps.
- C'est robuste au bruit et aux occlusions.
- Application : détection du marquage routier.

---

## 7. Acquisition et représentation de l'image (ch. 1–3) ★★

**À savoir**
- **CCD** : les charges sont transférées jusqu'à un seul amplificateur, puis un ADC. Fill factor élevé, peu de bruit, uniforme, grande dynamique.
- **CMOS** : un amplificateur par pixel. Rapide, on peut lire une sous-zone, système simple. Mais les amplificateurs ne sont pas identiques, ce qui donne du bruit et une non-uniformité. Le CMOS domine aujourd'hui.
- Couleur : **filtre de Bayer** (2 verts, 1 rouge, 1 bleu, parce que l'œil est plus sensible au vert), puis démosaïçage.
- Le domaine qui utilise le plus de bandes (de « couleurs ») : les **satellites**, avec l'imagerie multispectrale.

**Pour enrichir ton explication**
- Imagerie passive (lumière ambiante) vs active (capteur + source : rayons X, CT, IRM, échographie).
- Acquisition directe (caméra) vs indirecte (reconstruction à partir de projections : CT).
- Capteur linéaire (scanner, satellite, photo-finish) vs matriciel.
- Le silicium voit le proche infrarouge, d'où le filtre IR-cut.
- Profondeur : stéréo, lumière structurée, temps de vol (ToF).
- Formats médicaux DICOM et NIfTI ; images de synthèse.

> **Lien : vision humaine (ch. 1)**
> Le capteur imite l'œil : la rétine joue le rôle du capteur, et les cônes celui des filtres couleur.
> - L'image se forme inversée sur la rétine (cornée + cristallin), puis passe par le nerf optique jusqu'au cerveau.
> - **Bâtonnets** (environ 100 millions, en périphérie) : très sensibles, maximum vers 498 nm, pour la vision nocturne, en basse résolution.
> - **Cônes S, M, L** (environ 5 à 6 millions, concentrés dans la fovéa) : couleur et acuité. M et L ont leur maximum dans le vert, d'où les 2 pixels verts du filtre de Bayer.
> - Tache aveugle : là où sort le nerf optique, sans photorécepteurs.
> - La rétine détecte déjà des motifs simples comme les bords. C'est un lien avec la détection de bords et la segmentation « bottom-up ».

> **Lien : représentation de l'image (ch. 3)**
> Une fois la lumière captée, il faut la coder en nombres.
> - **Échantillonnage spatial** (nombre de pixels) et **quantification** des niveaux (bits par pixel : 8 bits = 256 niveaux ; un CT en Hounsfield utilise beaucoup plus de niveaux).
> - Couleur : **RGB** (additif), **HSV** (teinte, saturation, valeur, pratique pour segmenter par couleur), **Lab** (perceptuellement uniforme).
> - **Information** : entropie e = −Σ pᵢ log pᵢ. Elle mesure la quantité d'information et donne la limite de la compression sans perte.
> - **Compression sans perte** : Huffman (codes courts pour les symboles fréquents), run-length (suites de valeurs identiques), pyramide d'images.
> - **Compression avec perte** : JPEG (passage en YCbCr, DCT par blocs 8x8, quantification qui supprime surtout les hautes fréquences, puis codage) ; vidéo (images clés + différences, compensation du mouvement).

---

## 8. Segmentation : vue d'ensemble et méthodes par régions (ch. 11, 13–17) ★

> **Lien : chaîne de traitement (ch. 11)**
> Commence toute question de segmentation par là, c'est le cadre de tout le cours.
> - Chaîne classique : **acquisition → prétraitement (filtres) → segmentation → extraction de features → classification / mesure**. Chaque chapitre du cours est une brique de cette chaîne.
> - Définition formelle : N régions Rᵢ qui couvrent toute l'image (∪ Rᵢ = I) et ne se recouvrent pas (Rᵢ ∩ Rⱼ = ∅). Chaque région est connexe et homogène selon un critère P (niveau de gris, couleur, texture), et deux régions voisines sont différentes.
> - C'est souvent un problème mal posé (un objet 3D vu en 2D peut être ambigu).
> - Approche **bottom-up** (grouper des pixels semblables) vs **top-down** (connaissance a priori de l'objet, par exemple la détection de visages). La vision humaine combine les deux.
> - 4 familles : par histogramme (thème 5), par bords, par régions, par modèle. Hough en est proche (thème 6).
> - Autre approche : parfois il est plus simple de **détecter** l'objet (boîte englobante) que de le segmenter.

> **Lien : segmentation par bords (ch. 13)**
> C'est l'application directe de la détection de bords (thème 4).
> - Sobel, puis un seuil sur l'amplitude du gradient. Une médiane avant le gradient réduit le bruit sans flouter les bords (lien avec le thème 1).
> - Des bords aux régions : Canny donne des bords fins et continus (hystérésis). Si un contour est fermé, on remplit l'intérieur (hole filling) pour obtenir la région.
> - **Limite principale** : un seul trou dans le contour suffit à perdre la région. Les méthodes par régions n'ont pas ce problème.

**À savoir**
- **Croissance de régions** : on part de germes et on ajoute les voisins qui respectent un critère d'homogénéité.
- **Split and merge** : on divise en 4 (quadtree) tant que la région n'est pas homogène, puis on fusionne les voisines semblables.
- **Watershed** : le gradient est vu comme un relief qu'on inonde depuis les minima. Les barrages entre bassins sont les contours.

**Pour enrichir ton explication**
- Défaut du watershed : la sur-segmentation. On la corrige avec des marqueurs ou en lissant le gradient.
- Séparer des objets qui se touchent : watershed sur la carte de distance (par exemple des cellules ou des pièces).
- Comparaison des 3 familles : par pixels (histogramme), par bords (gradient, contours souvent ouverts), par régions (connexité garantie).
- Watershed sans marqueurs : on part des minima locaux (exemple des fleurs).
- Mean-shift.

> **Lien : segmentation par modèle (ch. 15)**
> On utilise une connaissance de la forme ou du contour de l'objet (approche top-down).
> - **Live-wire** : l'utilisateur clique des points, et le contour suit le **plus court chemin** entre eux. Le coût de chaque pixel est faible là où le gradient est fort. Le chemin est calculé avec **Dijkstra** (graphe de pixels, on garde toujours le nœud de plus petite distance).
> - **Contours actifs (snakes)** : une courbe qu'on déforme pour minimiser une énergie = **énergie interne** (le contour reste lisse et régulier) + **énergie externe** (le contour est attiré par les bords, via le gradient). Elle dépend de l'initialisation.

> **Lien : exemples complets (ch. 16–17)**
> Ce sont des chaînes « prétraitement → segmentation → post-traitement » qui réutilisent tout le cours. C'est parfait pour illustrer une réponse.
> - **Texte avec éclairage inégal** : fond estimé par une médiane (grand disque), on divise l'image par le fond, puis on seuille (pixels plus sombres que 80 % du fond).
> - **Os sur une coupe CT** : seuil à 300 HU (unités Hounsfield, bien plus que 256 niveaux), ouverture contre le bruit, remplissage des trous. Limite : l'ouverture enlève aussi l'os très fin.
> - **Vaisseaux de la rétine** : filtre de « vesselness » (Sato) multi-échelle, qui détecte des tubes sombres. Application : dépistage de la rétinopathie diabétique.
> - **Cellules en contraste de phase** : deux seuils donnent des marqueurs, puis watershed. Canny échoue car les contours ne sont pas fermés.
> - **Cellule par watershed avec marqueurs** placés à la main (à automatiser en pratique).
> - **Cerveau en IRM** : Otsu, puis étiquetage pour garder la bonne composante (choisie par l'aire), puis fermeture pour lisser.

---

## 9. Détecteurs de coins – Harris (ch. 18) ★

**À savoir**
- On regarde comment l'intensité varie quand on décale une fenêtre : E(u,v) ≈ [u v] M [u v]ᵀ, où M = Σ w·[[Ix², IxIy],[IxIy, Iy²]] est le tenseur de structure.
- Valeurs propres : les deux petites = zone plate, une grande = bord, les deux grandes = coin.
- R = det(M) − k·trace(M)², donc pas besoin de calculer les valeurs propres.

**Pour enrichir ton explication**
- Harris est invariant en rotation mais **pas en échelle**.
- **Shi-Tomasi** : R = min(λ1, λ2).
- **SIFT** : espace d'échelle par DoG et descripteur fait d'histogrammes de gradients orientés. Invariant en échelle et en rotation.
- **SURF** : images intégrales, plus rapide que SIFT.
- **FAST** : test sur un cercle de 16 pixels, très rapide (temps réel).
- Précision sous-pixel ; application : alignement d'images par appariement de coins.

---

## 10. Morphologie mathématique (ch. 8–10) ★

**À savoir**
- Une image binaire est vue comme un ensemble, avec un élément structurant.
- **Érosion** : rétrécit les objets. **Dilatation** : les agrandit. Les deux sont duales.
- **Ouverture** (érosion puis dilatation) : enlève les petits objets. **Fermeture** (dilatation puis érosion) : bouche les petits trous.

**Pour enrichir ton explication**
- Ouverture et fermeture sont idempotentes : les appliquer deux fois ne change rien.
- Hit-or-miss : détecte une configuration précise de pixels.

> **Lien : opérations combinées (ch. 9)**
> En combinant érosion, dilatation et hit-or-miss, on obtient des outils qui servent ensuite en segmentation et en extraction de features.
> - **Amincissement / épaississement** : on retire (ou ajoute) les pixels qui correspondent à un motif hit-or-miss, de façon répétée.
> - **Squelette** : amincissement jusqu'à une ligne d'1 pixel d'épaisseur qui garde la topologie. Points terminaux et de branchement (application : empreintes digitales).
> - **Élagage (pruning)** : enlever les petites branches parasites du squelette.
> - **Carte de distance** : chaque pixel de l'objet reçoit sa distance au fond.
> - **Points ultimes d'érosion (UEP)** : les maxima de la carte de distance, un par objet, même si les objets se touchent. Ils servent de marqueurs au watershed.
> - **Étiquetage** : donner un numéro à chaque composante connexe, puis compter et mesurer les objets (`measure.label`).
> - **Remplissage des trous** : dilatation conditionnelle depuis le bord, puis inversion.
> - **Filtre alterné séquentiel** : ouvertures et fermetures de taille croissante, pour nettoyer progressivement.
> - **Granulométrie** : ouvertures de plus en plus grandes. Ce qui disparaît à chaque taille donne la distribution des tailles d'objets.
- Niveaux de gris : top-hat (image − ouverture) pour corriger un fond non uniforme ; filtre alterné séquentiel.

---

## Labo / partie pratique

Le déroulé est presque toujours le même :
1. **Ton projet** : tu en choisis un et tu expliques ce que tu as fait. Donne l'objectif, la chaîne de traitement étape par étape et pourquoi chaque choix.
2. **Un lab** : il te montre quelques lignes de code et demande « que fait ce code ? ». Le lab 2 est cité deux fois.
3. **Bonus** : écrire une petite fonction d'un TP, souvent en une ligne. Exemple tombé : normaliser un histogramme.

```python
h = np.bincount(img.ravel(), minlength=256)   # histogramme
h_norm = h / h.sum()                          # normalisé (somme = 1)
cdf = np.cumsum(h_norm)                       # cumulé
img_eq = (255 * cdf[img]).astype(np.uint8)    # égalisation
mask = img > filters.threshold_otsu(img)      # seuil d'Otsu
```
