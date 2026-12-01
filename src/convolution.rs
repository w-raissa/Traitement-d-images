//! Chapitre 3 : transformations locales et convolution.
//!
//! Une transformation locale calcule la nouvelle valeur d'un pixel à partir
//! de ses voisins. La convolution numérique est une « sommation de
//! multiplications » entre une fenêtre de l'image et un masque (noyau, kernel).

use crate::image::{FloatImage, GrayImage};

// ---------------------------------------------------------------------------
// Gestion des bords
// ---------------------------------------------------------------------------

/// Que faire quand la fenêtre dépasse de l'image ? (diapo 13 : « pas de solution miracle »)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Border {
    /// Les pixels hors image valent 0.
    Zero,
    /// Le pixel du bord est répété vers l'extérieur.
    Replicate,
    /// Miroir : f(-x, y) = f(x, y).
    Mirror,
    /// Convolution partielle : on n'utilise que la portion du noyau qui tombe dans
    /// l'image, puis on renormalise.
    Partial,
}

/// Ramène un indice dans [0, n). Renvoie None si l'indice est hors image et que le
/// mode de bord ne fournit pas de pixel de remplacement (Zero et Partial).
fn resolve(i: isize, n: usize, border: Border) -> Option<usize> {
    if i >= 0 && (i as usize) < n {
        return Some(i as usize);
    }
    match border {
        Border::Zero | Border::Partial => None,
        Border::Replicate => Some(i.clamp(0, n as isize - 1) as usize),
        Border::Mirror => {
            if n == 1 {
                return Some(0);
            }
            let period = 2 * (n as isize - 1);
            let m = i.rem_euclid(period);
            let r = if m < n as isize { m } else { period - m };
            Some(r as usize)
        }
    }
}

// ---------------------------------------------------------------------------
// Noyau de convolution
// ---------------------------------------------------------------------------

/// Masque de convolution. Le point d'ancrage (le « centre ») est en
/// ((largeur-1)/2, (hauteur-1)/2).
#[derive(Clone, Debug, PartialEq)]
pub struct Kernel {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl Kernel {
    pub fn new(width: usize, height: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), width * height, "taille du noyau incohérente");
        Self { width, height, data }
    }

    pub fn from_rows(rows: &[&[f32]]) -> Self {
        let height = rows.len();
        let width = rows[0].len();
        assert!(rows.iter().all(|r| r.len() == width), "lignes de longueurs différentes");
        Self { width, height, data: rows.iter().flat_map(|r| r.iter().copied()).collect() }
    }

    #[inline]
    pub fn get(&self, u: usize, v: usize) -> f32 {
        self.data[v * self.width + u]
    }

    pub fn sum(&self) -> f32 {
        self.data.iter().sum()
    }

    pub fn scaled(&self, factor: f32) -> Kernel {
        Kernel { width: self.width, height: self.height, data: self.data.iter().map(|&v| v * factor).collect() }
    }

    /// Divise par la somme des coefficients (si elle n'est pas nulle) : la luminance
    /// globale de l'image n'est alors pas modifiée.
    pub fn normalized(&self) -> Kernel {
        let s = self.sum();
        if s.abs() < 1e-9 {
            self.clone()
        } else {
            self.scaled(1.0 / s)
        }
    }

    /// Rotation de 180 degrés (nécessaire pour passer de la corrélation à la
    /// convolution mathématique).
    pub fn flipped(&self) -> Kernel {
        Kernel { width: self.width, height: self.height, data: self.data.iter().rev().copied().collect() }
    }

    fn anchor(&self) -> (isize, isize) {
        (((self.width - 1) / 2) as isize, ((self.height - 1) / 2) as isize)
    }
}

/// Noyau séparable : produit externe d'une colonne et d'une ligne.
pub fn outer_kernel(col: &[f32], row: &[f32]) -> Kernel {
    let mut data = Vec::with_capacity(col.len() * row.len());
    for &c in col {
        for &r in row {
            data.push(c * r);
        }
    }
    Kernel::new(row.len(), col.len(), data)
}

/// Filtre moyenneur : tous les coefficients valent 1/(size x size).
pub fn mean_kernel(size: usize) -> Kernel {
    assert!(size % 2 == 1, "taille impaire attendue");
    Kernel::new(size, size, vec![1.0 / (size * size) as f32; size * size])
}

/// Filtre gaussien : poids exp(-(x^2 + y^2) / (2 sigma^2)), normalisés (somme = 1).
pub fn gaussian_kernel(size: usize, sigma: f32) -> Kernel {
    assert!(size % 2 == 1, "taille impaire attendue");
    let c = (size / 2) as f32;
    let mut data = Vec::with_capacity(size * size);
    for v in 0..size {
        for u in 0..size {
            let (dx, dy) = (u as f32 - c, v as f32 - c);
            data.push((-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp());
        }
    }
    Kernel::new(size, size, data).normalized()
}

/// Le noyau gaussien 5x5 entier donné dans le cours (diapo 19), divisé par 98.
pub fn gaussian_kernel_course_5x5() -> Kernel {
    Kernel::from_rows(&[
        &[1.0, 2.0, 3.0, 2.0, 1.0],
        &[2.0, 6.0, 8.0, 6.0, 2.0],
        &[3.0, 8.0, 10.0, 8.0, 3.0],
        &[2.0, 6.0, 8.0, 6.0, 2.0],
        &[1.0, 2.0, 3.0, 2.0, 1.0],
    ])
    .normalized()
}

// ---------------------------------------------------------------------------
// Corrélation et convolution
// ---------------------------------------------------------------------------

/// Applique le masque tel qu'il est écrit, comme dans les diapos 8 à 11 :
/// R(x,y) = somme de I(x+u-cx, y+v-cy) * K(u,v). Pas de normalisation.
pub fn correlate_float(img: &FloatImage, k: &Kernel, border: Border) -> FloatImage {
    let (cx, cy) = k.anchor();
    let total = k.sum();
    let mut out = FloatImage::new(img.width, img.height);
    for y in 0..img.height {
        for x in 0..img.width {
            let mut acc = 0.0f32;
            let mut used = 0.0f32;
            for v in 0..k.height {
                let yy = resolve(y as isize + v as isize - cy, img.height, border);
                for u in 0..k.width {
                    let xx = resolve(x as isize + u as isize - cx, img.width, border);
                    let w = k.get(u, v);
                    match (xx, yy) {
                        (Some(px), Some(py)) => {
                            acc += w * img.get(px, py);
                            used += w;
                        }
                        // Border::Zero : le pixel hors image vaut 0, il ne contribue pas.
                        // Border::Partial : on ignore le terme (renormalisation plus bas).
                        _ => {}
                    }
                }
            }
            if border == Border::Partial && total.abs() > 1e-9 && used.abs() > 1e-9 {
                acc *= total / used;
            }
            out.set(x, y, acc);
        }
    }
    out
}

/// Corrélation d'une image en niveaux de gris, résultat en réels.
pub fn correlate(img: &GrayImage, k: &Kernel, border: Border) -> FloatImage {
    correlate_float(&FloatImage::from_gray(img), k, border)
}

/// Convolution mathématique : I'(i,j) = somme_u somme_v I(i-u, j-v) * filtre(u,v).
/// C'est la corrélation avec le noyau retourné de 180 degrés. Pour un noyau
/// symétrique (moyenneur, gaussien) les deux sont identiques.
pub fn convolve(img: &GrayImage, k: &Kernel, border: Border) -> FloatImage {
    correlate(img, &k.flipped(), border)
}

/// Convolution séparable : une passe horizontale puis une passe verticale.
/// Équivaut à la convolution par outer_kernel(col, row) mais en
/// O(taille) opérations par pixel au lieu de O(taille^2).
pub fn convolve_separable(img: &FloatImage, row: &[f32], col: &[f32], border: Border) -> FloatImage {
    let kr = Kernel::new(row.len(), 1, row.to_vec());
    let kc = Kernel::new(1, col.len(), col.to_vec());
    correlate_float(&correlate_float(img, &kr, border), &kc, border)
}

/// Applique un filtre linéaire à une image et renvoie une image 8 bits : le
/// résultat est divisé par la somme des coefficients (si non nulle), arrondi et
/// tronqué dans [0,255]. L'image résultat a la même taille que l'originale.
pub fn filter_gray(img: &GrayImage, k: &Kernel, border: Border) -> GrayImage {
    correlate(img, &k.normalized(), border).to_gray_clamped()
}

// ---------------------------------------------------------------------------
// Filtres de lissage (passe-bas)
// ---------------------------------------------------------------------------

/// Filtre moyenneur size x size : remplace chaque pixel par la moyenne de ses voisins.
pub fn mean_filter(img: &GrayImage, size: usize, border: Border) -> GrayImage {
    filter_gray(img, &mean_kernel(size), border)
}

/// Filtre gaussien size x size d'écart-type sigma.
pub fn gaussian_filter(img: &GrayImage, size: usize, sigma: f32, border: Border) -> GrayImage {
    filter_gray(img, &gaussian_kernel(size, sigma), border)
}

// ---------------------------------------------------------------------------
// Filtres d'ordre (non linéaires) : médian, min, max
// ---------------------------------------------------------------------------

/// Filtre d'ordre générique : rassemble les valeurs du voisinage size x size, les
/// trie, et laisse `pick` choisir (médiane, minimum, maximum...).
pub fn rank_filter(img: &GrayImage, size: usize, border: Border, pick: impl Fn(&[u8]) -> u8) -> GrayImage {
    assert!(size % 2 == 1, "taille impaire attendue");
    let r = (size / 2) as isize;
    let mut window: Vec<u8> = Vec::with_capacity(size * size);
    GrayImage::from_fn(img.width, img.height, |x, y| {
        window.clear();
        for dy in -r..=r {
            let yy = resolve(y as isize + dy, img.height, border);
            for dx in -r..=r {
                let xx = resolve(x as isize + dx, img.width, border);
                match (xx, yy) {
                    (Some(px), Some(py)) => window.push(img.get(px, py)),
                    _ if border == Border::Zero => window.push(0),
                    _ => {} // Partial : on ignore les voisins absents
                }
            }
        }
        window.sort_unstable();
        pick(&window)
    })
}

/// Filtre médian : remplace le pixel par la valeur médiane de son voisinage.
/// Idéal contre le bruit « poivre et sel ».
pub fn median_filter(img: &GrayImage, size: usize, border: Border) -> GrayImage {
    rank_filter(img, size, border, |w| w[w.len() / 2])
}

/// Filtre minimum (érosion en niveaux de gris) : élargit les points sombres.
pub fn min_filter(img: &GrayImage, size: usize, border: Border) -> GrayImage {
    rank_filter(img, size, border, |w| w[0])
}

/// Filtre maximum (dilatation en niveaux de gris) : élargit les points clairs.
pub fn max_filter(img: &GrayImage, size: usize, border: Border) -> GrayImage {
    rank_filter(img, size, border, |w| w[w.len() - 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolution_par_un_noyau_identite() {
        let img = GrayImage::from_fn(6, 5, |x, y| (x * 20 + y * 3) as u8);
        let id = Kernel::from_rows(&[&[0.0, 0.0, 0.0], &[0.0, 1.0, 0.0], &[0.0, 0.0, 0.0]]);
        for b in [Border::Zero, Border::Replicate, Border::Mirror, Border::Partial] {
            assert_eq!(filter_gray(&img, &id, b), img, "{b:?}");
        }
    }

    #[test]
    fn calcul_manuel_r11() {
        // R(1,1) du cours : somme des 9 produits I(x,y) K(x,y) autour de (1,1).
        let img = GrayImage::from_vec(3, 3, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let k = Kernel::from_rows(&[&[1.0, 0.0, -1.0], &[2.0, 0.0, -2.0], &[1.0, 0.0, -1.0]]);
        let r = correlate(&img, &k, Border::Zero);
        let attendu = (1 - 3) + 2 * (4 - 6) + (7 - 9);
        assert_eq!(r.get(1, 1), attendu as f32);
    }

    #[test]
    fn convolution_contre_correlation() {
        let img = GrayImage::from_fn(5, 5, |x, y| (x * x + y) as u8);
        let k = Kernel::from_rows(&[&[1.0, 2.0, 3.0], &[0.0, 0.0, 0.0], &[0.0, 0.0, 0.0]]);
        let a = correlate(&img, &k.flipped(), Border::Replicate);
        let b = convolve(&img, &k, Border::Replicate);
        assert_eq!(a, b);
        // Pour un noyau symétrique, aucune différence.
        let g = gaussian_kernel_course_5x5();
        assert_eq!(correlate(&img, &g, Border::Mirror), convolve(&img, &g, Border::Mirror));
    }

    #[test]
    fn moyenneur_conserve_une_image_constante() {
        let img = GrayImage::filled(7, 7, 123);
        for b in [Border::Replicate, Border::Mirror, Border::Partial] {
            assert_eq!(mean_filter(&img, 3, b), img, "{b:?}");
        }
        // Avec des zéros à l'extérieur, les bords s'assombrissent.
        let z = mean_filter(&img, 3, Border::Zero);
        assert!(z.get(0, 0) < 123 && z.get(3, 3) == 123);
    }

    #[test]
    fn somme_du_noyau_gaussien_du_cours() {
        let sum: f32 = [1, 2, 3, 2, 1, 2, 6, 8, 6, 2, 3, 8, 10, 8, 3, 2, 6, 8, 6, 2, 1, 2, 3, 2, 1]
            .iter()
            .map(|&v| v as f32)
            .sum();
        assert_eq!(sum, 98.0);
        assert!((gaussian_kernel_course_5x5().sum() - 1.0).abs() < 1e-6);
        assert!((gaussian_kernel(7, 1.5).sum() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn mediane_elimine_le_bruit_poivre_et_sel() {
        // Exemple de la diapo 21 : voisinage 3x3 avec un pixel bruité à 250.
        let img = GrayImage::from_vec(3, 3, vec![30, 10, 20, 10, 250, 20, 25, 10, 30]);
        let med = median_filter(&img, 3, Border::Replicate);
        assert_eq!(med.get(1, 1), 20);
        let moy = mean_filter(&img, 3, Border::Replicate);
        assert_eq!(moy.get(1, 1), 45);
    }

    #[test]
    fn min_et_max() {
        let img = GrayImage::from_vec(3, 3, vec![30, 10, 20, 10, 250, 20, 25, 10, 30]);
        assert_eq!(min_filter(&img, 3, Border::Replicate).get(1, 1), 10);
        assert_eq!(max_filter(&img, 3, Border::Replicate).get(1, 1), 250);
    }

    #[test]
    fn separable_egale_non_separable() {
        let img = FloatImage::from_gray(&GrayImage::from_fn(9, 8, |x, y| ((x * 31 + y * 17) % 256) as u8));
        let (row, col) = ([1.0f32, 2.0, 1.0], [1.0f32, 2.0, 1.0]);
        let a = convolve_separable(&img, &row, &col, Border::Mirror);
        let b = correlate_float(&img, &outer_kernel(&col, &row), Border::Mirror);
        for (p, q) in a.data.iter().zip(&b.data) {
            assert!((p - q).abs() < 1e-3);
        }
    }

    #[test]
    fn miroir_des_indices() {
        assert_eq!(resolve(-1, 5, Border::Mirror), Some(1));
        assert_eq!(resolve(5, 5, Border::Mirror), Some(3));
        assert_eq!(resolve(-2, 5, Border::Replicate), Some(0));
        assert_eq!(resolve(-1, 5, Border::Zero), None);
    }
}
