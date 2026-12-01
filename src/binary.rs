//! Chapitre 7 : images binaires.
//!
//! Connexité, distances discrètes, codage de Freeman, étiquetage de composantes
//! connexes, suivi de contour, seuillage par hystérésis et morphologie
//! mathématique (érosion, dilatation, ouverture, fermeture, gradients).
//! Convention : 1 = objet, 0 = fond.

use crate::image::{BinaryImage, FloatImage, LabelImage};
use std::collections::VecDeque;

// ---------------------------------------------------------------------------
// Connexité et distances
// ---------------------------------------------------------------------------

/// Connexité-4 (voisins haut, bas, gauche, droite) ou connexité-8 (avec les diagonales).
/// Conseil du cours : connexité-4 pour les régions, connexité-8 pour les contours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Connectivity {
    Four,
    Eight,
}

/// Voisinage N4 : décalages (dx, dy).
pub const N4: [(isize, isize); 4] = [(0, -1), (-1, 0), (1, 0), (0, 1)];
/// Voisinage N8.
pub const N8: [(isize, isize); 8] = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];

pub fn neighbors(c: Connectivity) -> &'static [(isize, isize)] {
    match c {
        Connectivity::Four => &N4,
        Connectivity::Eight => &N8,
    }
}

/// Distance D4 (Manhattan) : |x - s| + |y - t|. Les points à D4 <= r forment un diamant.
pub fn d4(p: (usize, usize), q: (usize, usize)) -> usize {
    p.0.abs_diff(q.0) + p.1.abs_diff(q.1)
}

/// Distance D8 (échiquier) : max(|x - s|, |y - t|). Les points à D8 <= r forment un carré.
pub fn d8(p: (usize, usize), q: (usize, usize)) -> usize {
    p.0.abs_diff(q.0).max(p.1.abs_diff(q.1))
}

/// Distance euclidienne, pour comparaison.
pub fn d_euclid(p: (usize, usize), q: (usize, usize)) -> f64 {
    (p.0.abs_diff(q.0) as f64).hypot(p.1.abs_diff(q.1) as f64)
}

// ---------------------------------------------------------------------------
// Codage de Freeman
// ---------------------------------------------------------------------------

/// Code de Freeman en connexité 8, pour un déplacement (dx, dy) en coordonnées image
/// (y vers le bas). Disposition du cours :
/// ```text
///   3 2 1
///   4 x 0
///   5 6 7
/// ```
/// 0 = est, 1 = nord-est, 2 = nord, ... Renvoie None si (dx, dy) n'est pas un voisin 8.
pub fn freeman8(dx: isize, dy: isize) -> Option<u8> {
    match (dx, dy) {
        (1, 0) => Some(0),
        (1, -1) => Some(1),
        (0, -1) => Some(2),
        (-1, -1) => Some(3),
        (-1, 0) => Some(4),
        (-1, 1) => Some(5),
        (0, 1) => Some(6),
        (1, 1) => Some(7),
        _ => None,
    }
}

/// Code de Freeman en connexité 4 (peu utilisé) : 0 = est, 1 = nord, 2 = ouest, 3 = sud.
pub fn freeman4(dx: isize, dy: isize) -> Option<u8> {
    match (dx, dy) {
        (1, 0) => Some(0),
        (0, -1) => Some(1),
        (-1, 0) => Some(2),
        (0, 1) => Some(3),
        _ => None,
    }
}

/// Chaîne de Freeman d'un contour fermé : un code par déplacement entre points
/// consécutifs, y compris le retour du dernier point au premier.
pub fn chain_code(contour: &[(usize, usize)]) -> Vec<u8> {
    let n = contour.len();
    if n < 2 {
        return Vec::new();
    }
    (0..n)
        .map(|i| {
            let (a, b) = (contour[i], contour[(i + 1) % n]);
            freeman8(b.0 as isize - a.0 as isize, b.1 as isize - a.1 as isize).expect("points non adjacents")
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Suivi de contour (Moore)
// ---------------------------------------------------------------------------

/// Les 8 voisins dans l'ordre des aiguilles d'une montre (y vers le bas) :
/// O, NO, N, NE, E, SE, S, SO.
const RING: [(isize, isize); 8] = [(-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1)];

/// Premier pixel objet en parcourant l'image ligne par ligne depuis le haut
/// (le pixel « en haut à gauche » du cours).
pub fn find_start(img: &BinaryImage) -> Option<(usize, usize)> {
    (0..img.height).flat_map(|y| (0..img.width).map(move |x| (x, y))).find(|&(x, y)| img.get(x, y))
}

/// Suit le contour extérieur d'un objet (connexité 8) dans le sens des aiguilles
/// d'une montre, en partant de `start` (qui doit avoir un fond à sa gauche, comme le
/// pixel renvoyé par `find_start`). Algorithme de Moore avec le critère d'arrêt de Jacob.
pub fn trace_contour(img: &BinaryImage, start: (usize, usize)) -> Vec<(usize, usize)> {
    let mut contour = vec![start];
    let mut cur = start;
    let mut back = 0usize; // indice dans RING du voisin « fond » d'où l'on vient
    let mut first_next: Option<(usize, usize)> = None;
    loop {
        let mut found = None;
        for i in 1..=8 {
            let d = (back + i) % 8;
            let (nx, ny) = (cur.0 as isize + RING[d].0, cur.1 as isize + RING[d].1);
            if img.is_set(nx, ny) {
                found = Some((d, (nx as usize, ny as usize)));
                break;
            }
        }
        let Some((d, next)) = found else { break }; // pixel isolé
        if cur == start && first_next == Some(next) {
            break;
        }
        if first_next.is_none() {
            first_next = Some(next);
        }
        // nouveau voisin de retour : la case examinée juste avant, vue depuis `next`
        let prev = (cur.0 as isize + RING[(d + 7) % 8].0, cur.1 as isize + RING[(d + 7) % 8].1);
        let rel = (prev.0 - next.0 as isize, prev.1 - next.1 as isize);
        back = RING.iter().position(|&r| r == rel).expect("cases adjacentes");
        contour.push(next);
        cur = next;
    }
    if contour.len() > 1 && *contour.last().unwrap() == start {
        contour.pop();
    }
    contour
}

// ---------------------------------------------------------------------------
// Étiquetage en composantes connexes
// ---------------------------------------------------------------------------

/// Renumérote les étiquettes de 1 à n dans l'ordre d'apparition (balayage ligne par ligne).
pub fn relabel_compact(labels: &LabelImage) -> LabelImage {
    let mut map = std::collections::HashMap::new();
    let mut next = 1u32;
    let mut out = LabelImage::new(labels.width, labels.height);
    for (i, &l) in labels.data.iter().enumerate() {
        if l == 0 {
            continue;
        }
        let new = *map.entry(l).or_insert_with(|| {
            let v = next;
            next += 1;
            v
        });
        out.data[i] = new;
    }
    out
}

fn forward_neighbors(c: Connectivity) -> &'static [(isize, isize)] {
    match c {
        Connectivity::Four => &[(0, -1), (-1, 0)],
        Connectivity::Eight => &[(-1, -1), (0, -1), (1, -1), (-1, 0)],
    }
}

fn backward_neighbors(c: Connectivity) -> &'static [(isize, isize)] {
    match c {
        Connectivity::Four => &[(0, 1), (1, 0)],
        Connectivity::Eight => &[(1, 1), (0, 1), (-1, 1), (1, 0)],
    }
}

fn label_at(l: &LabelImage, x: isize, y: isize) -> Option<u32> {
    if x < 0 || y < 0 || x as usize >= l.width || y as usize >= l.height {
        return None;
    }
    let v = l.get(x as usize, y as usize);
    (v != 0).then_some(v)
}

/// Étiquetage à la façon du cours (diapos 12 à 21) :
/// 1. premier parcours (haut-gauche vers bas-droite) : chaque pixel objet reçoit la plus
///    petite étiquette de ses voisins déjà vus (haut et gauche), sinon une nouvelle ;
/// 2. deuxième parcours (bas-droite vers haut-gauche) : plus petite étiquette parmi la
///    sienne et celles des voisins bas et droite ;
/// 3. on alterne les deux sens jusqu'à ce qu'aucune étiquette ne change (nécessaire
///    pour les formes en spirale). Résultat renuméroté de 1 à n.
pub fn label_two_pass(img: &BinaryImage, conn: Connectivity) -> LabelImage {
    let mut lab = LabelImage::new(img.width, img.height);
    let mut next = 1u32;
    for y in 0..img.height {
        for x in 0..img.width {
            if !img.get(x, y) {
                continue;
            }
            let best = forward_neighbors(conn)
                .iter()
                .filter_map(|&(dx, dy)| label_at(&lab, x as isize + dx, y as isize + dy))
                .min();
            lab.set(x, y, best.unwrap_or_else(|| { next += 1; next - 1 }));
        }
    }
    loop {
        let mut changed = false;
        for y in (0..img.height).rev() {
            for x in (0..img.width).rev() {
                let cur = lab.get(x, y);
                if cur == 0 {
                    continue;
                }
                let best = backward_neighbors(conn)
                    .iter()
                    .filter_map(|&(dx, dy)| label_at(&lab, x as isize + dx, y as isize + dy))
                    .fold(cur, u32::min);
                if best != cur {
                    lab.set(x, y, best);
                    changed = true;
                }
            }
        }
        for y in 0..img.height {
            for x in 0..img.width {
                let cur = lab.get(x, y);
                if cur == 0 {
                    continue;
                }
                let best = forward_neighbors(conn)
                    .iter()
                    .filter_map(|&(dx, dy)| label_at(&lab, x as isize + dx, y as isize + dy))
                    .fold(cur, u32::min);
                if best != cur {
                    lab.set(x, y, best);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    relabel_compact(&lab)
}

fn find_root(parent: &mut Vec<u32>, mut a: u32) -> u32 {
    while parent[a as usize] != a {
        parent[a as usize] = parent[parent[a as usize] as usize]; // compression de chemin
        a = parent[a as usize];
    }
    a
}

/// Étiquetage avec table d'équivalence (union-find) : un seul parcours, puis
/// résolution des équivalences. Même résultat que `label_two_pass`, plus rapide.
pub fn label_union_find(img: &BinaryImage, conn: Connectivity) -> LabelImage {
    let mut lab = LabelImage::new(img.width, img.height);
    let mut parent: Vec<u32> = vec![0];
    for y in 0..img.height {
        for x in 0..img.width {
            if !img.get(x, y) {
                continue;
            }
            let near: Vec<u32> = forward_neighbors(conn)
                .iter()
                .filter_map(|&(dx, dy)| label_at(&lab, x as isize + dx, y as isize + dy))
                .collect();
            if near.is_empty() {
                let id = parent.len() as u32;
                parent.push(id);
                lab.set(x, y, id);
            } else {
                let roots: Vec<u32> = near.iter().map(|&l| find_root(&mut parent, l)).collect();
                let m = *roots.iter().min().unwrap();
                for &r in &roots {
                    parent[r as usize] = m; // les étiquettes qui se « rencontrent » sont fusionnées
                }
                lab.set(x, y, m);
            }
        }
    }
    for i in 0..lab.data.len() {
        if lab.data[i] != 0 {
            lab.data[i] = find_root(&mut parent, lab.data[i]);
        }
    }
    relabel_compact(&lab)
}

/// Nombre de composantes connexes de l'objet.
pub fn count_components(img: &BinaryImage, conn: Connectivity) -> u32 {
    label_union_find(img, conn).max_label()
}

/// Supprime les composantes de moins de `min_area` pixels (nettoyage après segmentation :
/// « éliminer les pixels seuls, conserver les régions »).
pub fn remove_small_components(img: &BinaryImage, conn: Connectivity, min_area: usize) -> BinaryImage {
    let lab = label_union_find(img, conn);
    let mut area = vec![0usize; lab.max_label() as usize + 1];
    for &l in &lab.data {
        area[l as usize] += 1;
    }
    BinaryImage {
        width: img.width,
        height: img.height,
        data: lab.data.iter().map(|&l| (l != 0 && area[l as usize] >= min_area) as u8).collect(),
    }
}

/// Remplit les trous : tout fond qui n'est pas relié au bord de l'image (en
/// connexité 4) devient objet.
pub fn fill_holes(img: &BinaryImage) -> BinaryImage {
    let (w, h) = (img.width, img.height);
    let mut outside = vec![false; w * h];
    let mut queue = VecDeque::new();
    for y in 0..h {
        for x in 0..w {
            if (x == 0 || y == 0 || x == w - 1 || y == h - 1) && !img.get(x, y) {
                outside[y * w + x] = true;
                queue.push_back((x, y));
            }
        }
    }
    while let Some((x, y)) = queue.pop_front() {
        for &(dx, dy) in &N4 {
            let (nx, ny) = (x as isize + dx, y as isize + dy);
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let i = ny as usize * w + nx as usize;
            if !img.get(nx as usize, ny as usize) && !outside[i] {
                outside[i] = true;
                queue.push_back((nx as usize, ny as usize));
            }
        }
    }
    BinaryImage { width: w, height: h, data: outside.iter().map(|&o| (!o) as u8).collect() }
}

// ---------------------------------------------------------------------------
// Fermeture des contours : seuillage par hystérésis
// ---------------------------------------------------------------------------

/// Seuillage par hystérésis : (1) on garde les pixels >= seuil haut ; (2) on ajoute les
/// pixels >= seuil bas qui sont connectés (connexité 8) à un pixel déjà retenu.
pub fn hysteresis_threshold(mag: &FloatImage, low: f32, high: f32) -> BinaryImage {
    assert!(low <= high, "il faut seuil bas <= seuil haut");
    let (w, h) = (mag.width, mag.height);
    let mut out = BinaryImage::new(w, h);
    let mut queue = VecDeque::new();
    for y in 0..h {
        for x in 0..w {
            if mag.get(x, y) >= high {
                out.set(x, y, true);
                queue.push_back((x, y));
            }
        }
    }
    while let Some((x, y)) = queue.pop_front() {
        for &(dx, dy) in &N8 {
            let (nx, ny) = (x as isize + dx, y as isize + dy);
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let (nx, ny) = (nx as usize, ny as usize);
            if !out.get(nx, ny) && mag.get(nx, ny) >= low {
                out.set(nx, ny, true);
                queue.push_back((nx, ny));
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Morphologie mathématique
// ---------------------------------------------------------------------------

/// Élément structurant : un masque de booléens avec une origine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructuringElement {
    pub width: usize,
    pub height: usize,
    pub origin: (usize, usize),
    pub cells: Vec<bool>,
}

impl StructuringElement {
    /// Carré plein size x size (connexité-8 pour size = 3).
    pub fn square(size: usize) -> Self {
        Self { width: size, height: size, origin: (size / 2, size / 2), cells: vec![true; size * size] }
    }

    /// Croix 3x3 (connexité-4).
    pub fn cross() -> Self {
        Self {
            width: 3,
            height: 3,
            origin: (1, 1),
            cells: vec![false, true, false, true, true, true, false, true, false],
        }
    }

    /// Disque de rayon r.
    pub fn disk(r: usize) -> Self {
        let size = 2 * r + 1;
        let mut cells = Vec::with_capacity(size * size);
        for y in 0..size {
            for x in 0..size {
                let (dx, dy) = (x as isize - r as isize, y as isize - r as isize);
                cells.push(dx * dx + dy * dy <= (r * r) as isize);
            }
        }
        Self { width: size, height: size, origin: (r, r), cells }
    }

    /// Élément structurant de la connexité demandée (croix ou carré 3x3).
    pub fn from_connectivity(c: Connectivity) -> Self {
        match c {
            Connectivity::Four => Self::cross(),
            Connectivity::Eight => Self::square(3),
        }
    }

    /// Décalages (dx, dy) des cases actives par rapport à l'origine.
    fn offsets(&self) -> Vec<(isize, isize)> {
        let mut v = Vec::new();
        for y in 0..self.height {
            for x in 0..self.width {
                if self.cells[y * self.width + x] {
                    v.push((x as isize - self.origin.0 as isize, y as isize - self.origin.1 as isize));
                }
            }
        }
        v
    }
}

/// Érosion : l'origine de B appartient à l'érodé si TOUTES les cases de B tombent sur
/// l'objet. Hors de l'image, on considère que c'est du fond.
pub fn erode(img: &BinaryImage, se: &StructuringElement) -> BinaryImage {
    let offs = se.offsets();
    BinaryImage::from_fn(img.width, img.height, |x, y| {
        offs.iter().all(|&(dx, dy)| img.is_set(x as isize + dx, y as isize + dy))
    })
}

/// Dilatation : l'origine de B appartient au dilaté si B rencontre l'objet (intersection
/// non vide). Pour un élément symétrique, c'est la même chose que « un des pixels du
/// masque est objet donc le pixel central devient objet ».
pub fn dilate(img: &BinaryImage, se: &StructuringElement) -> BinaryImage {
    let offs = se.offsets();
    BinaryImage::from_fn(img.width, img.height, |x, y| {
        offs.iter().any(|&(dx, dy)| img.is_set(x as isize + dx, y as isize + dy))
    })
}

/// Ouverture = érosion puis dilatation : supprime les petits objets et lisse les contours.
pub fn open(img: &BinaryImage, se: &StructuringElement) -> BinaryImage {
    dilate(&erode(img, se), se)
}

/// Fermeture = dilatation puis érosion : bouche les petits trous et relie les fragments.
pub fn close(img: &BinaryImage, se: &StructuringElement) -> BinaryImage {
    erode(&dilate(img, se), se)
}

fn difference(a: &BinaryImage, b: &BinaryImage) -> BinaryImage {
    BinaryImage {
        width: a.width,
        height: a.height,
        data: a.data.iter().zip(&b.data).map(|(&p, &q)| p.saturating_sub(q)).collect(),
    }
}

/// Gradient interne : image originale - image érodée = contour intérieur.
pub fn gradient_internal(img: &BinaryImage, se: &StructuringElement) -> BinaryImage {
    difference(img, &erode(img, se))
}

/// Gradient externe : image dilatée - image originale = contour extérieur.
pub fn gradient_external(img: &BinaryImage, se: &StructuringElement) -> BinaryImage {
    difference(&dilate(img, se), img)
}

/// Gradient morphologique : image dilatée - image érodée.
pub fn gradient_morphological(img: &BinaryImage, se: &StructuringElement) -> BinaryImage {
    difference(&dilate(img, se), &erode(img, se))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_du_cours() {
        assert_eq!(d4((2, 2), (0, 2)), 2);
        assert_eq!(d4((2, 2), (3, 3)), 2);
        assert_eq!(d8((2, 2), (3, 3)), 1);
        assert_eq!(d8((0, 0), (2, 1)), 2);
        let diamant = (0..5).flat_map(|y| (0..5).map(move |x| (x, y))).filter(|&p| d4((2, 2), p) <= 2).count();
        assert_eq!(diamant, 13);
        assert!((d_euclid((0, 0), (3, 4)) - 5.0).abs() < 1e-12);
    }

    #[test]
    fn codes_de_freeman() {
        assert_eq!(freeman8(1, 0), Some(0));
        assert_eq!(freeman8(1, -1), Some(1));
        assert_eq!(freeman8(0, -1), Some(2));
        assert_eq!(freeman8(-1, 0), Some(4));
        assert_eq!(freeman8(0, 1), Some(6));
        assert_eq!(freeman8(1, 1), Some(7));
        assert_eq!(freeman8(2, 0), None);
        assert_eq!(freeman4(0, -1), Some(1));
    }

    #[test]
    fn contour_d_un_carre_3x3() {
        let img = BinaryImage::from_ascii(&["....", ".###", ".###", ".###", "...."]);
        let start = find_start(&img).unwrap();
        assert_eq!(start, (1, 1));
        let c = trace_contour(&img, start);
        assert_eq!(c.len(), 8);
        assert_eq!(c[1], (2, 1)); // on part vers l'est
        let code = chain_code(&c);
        assert_eq!(code, vec![0, 0, 6, 6, 4, 4, 2, 2]);
    }

    #[test]
    fn contour_cas_limites() {
        let seul = BinaryImage::from_ascii(&["...", ".#.", "..."]);
        assert_eq!(trace_contour(&seul, (1, 1)), vec![(1, 1)]);
        let deux = BinaryImage::from_ascii(&["....", ".##.", "...."]);
        assert_eq!(trace_contour(&deux, (1, 1)), vec![(1, 1), (2, 1)]);
        let l = BinaryImage::from_ascii(&["#..", "#..", "###"]);
        let c = trace_contour(&l, (0, 0));
        assert_eq!(c.len(), 7);
    }

    fn image_a_composantes() -> BinaryImage {
        BinaryImage::from_ascii(&[
            "###..##..",
            "###...#..",
            "###..##.#",
            "......#..",
            "##....#..",
            "##.......",
        ])
    }

    #[test]
    fn etiquetage_4_et_8() {
        let img = BinaryImage::from_ascii(&["#..", ".#.", "..#"]);
        assert_eq!(count_components(&img, Connectivity::Four), 3);
        assert_eq!(count_components(&img, Connectivity::Eight), 1);
        let img = image_a_composantes();
        assert_eq!(count_components(&img, Connectivity::Four), 4);
    }

    #[test]
    fn les_deux_algorithmes_donnent_le_meme_etiquetage() {
        let img = image_a_composantes();
        for c in [Connectivity::Four, Connectivity::Eight] {
            assert_eq!(label_two_pass(&img, c), label_union_find(&img, c), "{c:?}");
        }
    }

    #[test]
    fn spirale_demande_plusieurs_parcours() {
        let spirale = BinaryImage::from_ascii(&[
            "#########",
            "........#",
            "#######.#",
            "#.....#.#",
            "#.###.#.#",
            "#.#.#.#.#",
            "#.#...#.#",
            "#.#######",
            "#........",
        ]);
        assert_eq!(count_components(&spirale, Connectivity::Four), 1);
        assert_eq!(label_two_pass(&spirale, Connectivity::Four), label_union_find(&spirale, Connectivity::Four));
    }

    #[test]
    fn nettoyage_et_trous() {
        let img = image_a_composantes();
        let propre = remove_small_components(&img, Connectivity::Four, 3);
        assert_eq!(count_components(&propre, Connectivity::Four), 3); // le pixel isolé disparaît
        let anneau = BinaryImage::from_ascii(&["#####", "#...#", "#.#.#", "#...#", "#####"]);
        assert_eq!(fill_holes(&anneau).count(), 25);
    }

    #[test]
    fn hysteresis_garde_les_pixels_faibles_connectes() {
        let mut mag = FloatImage::new(6, 1);
        mag.data = vec![10.0, 60.0, 30.0, 30.0, 5.0, 30.0];
        let h = hysteresis_threshold(&mag, 25.0, 50.0);
        assert_eq!(h.data, vec![0, 1, 1, 1, 0, 0]); // le dernier 30 n'est relié à aucun fort
    }

    #[test]
    fn erosion_dilatation_ouverture_fermeture() {
        let carre = BinaryImage::from_fn(9, 9, |x, y| (2..7).contains(&x) && (2..7).contains(&y));
        let b = StructuringElement::square(3);
        assert_eq!(erode(&carre, &b).count(), 9); // 5x5 devient 3x3
        assert_eq!(dilate(&carre, &b).count(), 49); // 5x5 devient 7x7
        assert_eq!(open(&carre, &b), carre);
        assert_eq!(close(&carre, &b), carre);
        // La croix érode moins que le carré sur un coin.
        let croix = StructuringElement::cross();
        assert_eq!(dilate(&BinaryImage::from_ascii(&["...", ".#.", "..."]), &croix).count(), 5);
    }

    #[test]
    fn ouverture_supprime_le_bruit_et_fermeture_bouche_les_trous() {
        let mut img = BinaryImage::from_fn(12, 12, |x, y| (3..9).contains(&x) && (3..9).contains(&y));
        img.set(0, 0, true); // pixel de bruit
        img.set(5, 5, false); // petit trou
        let b = StructuringElement::square(3);
        let o = open(&img, &b);
        assert!(!o.get(0, 0));
        let f = close(&img, &b);
        assert!(f.get(5, 5));
    }

    #[test]
    fn gradients_morphologiques() {
        let carre = BinaryImage::from_fn(9, 9, |x, y| (2..7).contains(&x) && (2..7).contains(&y));
        let b = StructuringElement::square(3);
        assert_eq!(gradient_internal(&carre, &b).count(), 25 - 9);
        assert_eq!(gradient_external(&carre, &b).count(), 49 - 25);
        assert_eq!(gradient_morphological(&carre, &b).count(), 49 - 9);
    }

    #[test]
    fn element_disque() {
        let d = StructuringElement::disk(2);
        assert_eq!(d.cells.iter().filter(|&&c| c).count(), 13);
    }
}
