# imgproc

Traitement d'images en Rust pur (aucune dépendance), implémentant les fonctions des 7 chapitres du cours :
introduction, traitements de base, convolution, transformée de Fourier, contours, segmentation, images binaires.

    cargo test                          # 77 tests unitaires
    cargo run --release -- demo out     # écrit 38 images de démonstration dans out/
    cargo run --release -- help         # liste des commandes
    ./target/release/imgproc otsu photo.pgm resultat.pgm

Le document `doc/cours_traitement_images.pdf` (source LaTeX : `doc/cours_traitement_images.tex`) explique chaque notion
et donne la correspondance cours -> fonctions (annexe A). Compilation : `cd doc && latexmk -pdf cours_traitement_images.tex`
(paquets : babel-french, lmodern, tcolorbox, listings, longtable, url).
