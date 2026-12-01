//! Chapitre 5 : détection de contours.
//!
//! Un contour est une variation brusque d'intensité. On le repère :
//! - aux maxima de la première dérivée (gradient : Roberts, Prewitt, Sobel) ;
//! - aux passages par zéro de la seconde dérivée (Laplacien) ;
//! - globalement, par la transformée de Hough (recherche de droites).

use crate::binary::hysteresis_threshold;
use crate::convolution::{convolve_separable, correlate, correlate_float, gaussian_kernel, Border, Kernel};
use crate::image::{BinaryImage, FloatImage, GrayImage};
use std::f32::consts::PI;

// ---------------------------------------------------------------------------
// Dérivée discrète
// ---------------------------------------------------------------------------

/// Dérivée discrète 1D : dI/dx ~ I(x+1) - I(x) (différence avant). Le résultat a
/// un élément de moins que le signal.
pub fn derivative_1d(f: &[f32]) -> Vec<f32> {
    f.windows(2).map(|w| w[1] - w[0]).collect()
}

/// Dérivée centrée 1D : (I(x+1) - I(x-1)) / 2, masque [-1 0 1] du cours.
pub fn derivative_centered_1d(f: &[f32]) -> Vec<f32> {
    f.windows(3).map(|w| (w[2] - w[0]) / 2.0).collect()
}

// ---------------------------------------------------------------------------
// Masques de gradient (Roberts, Prewitt, Sobel)
// ---------------------------------------------------------------------------

/// Roberts : deux masques 2x2 pour les deux directions diagonales.
pub fn roberts_kernels() -> (Kernel, Kernel) {
    (
        Kernel::from_rows(&[&[1.0, 0.0], &[0.0, -1.0]]),
        Kernel::from_rows(&[&[0.0, 1.0], &[-1.0, 0.0]]),
    )
}

/// Prewitt : lissage (moyenneur) puis dérivée. Renvoie (Gx, Gy).
pub fn prewitt_kernels() -> (Kernel, Kernel) {
    (
        Kernel::from_rows(&[&[-1.0, 0.0, 1.0], &[-1.0, 0.0, 1.0], &[-1.0, 0.0, 1.0]]),
        Kernel::from_rows(&[&[-1.0, -1.0, -1.0], &[0.0, 0.0, 0.0], &[1.0, 1.0, 1.0]]),
    )
}

/// Sobel : lissage (type gaussien) puis dérivée. Renvoie (Gx, Gy).
pub fn sobel_kernels() -> (Kernel, Kernel) {
    (
        Kernel::from_rows(&[&[-1.0, 0.0, 1.0], &[-2.0, 0.0, 2.0], &[-1.0, 0.0, 1.0]]),
        Kernel::from_rows(&[&[-1.0, -2.0, -1.0], &[0.0, 0.0, 0.0], &[1.0, 2.0, 1.0]]),
    )
}

/// Dérivée simple en x et en y : masques [-1 1] et [-1 1]^T.
pub fn simple_kernels() -> (Kernel, Kernel) {
    (Kernel::from_rows(&[&[-1.0, 1.0]]), Kernel::from_rows(&[&[-1.0], &[1.0]]))
}

/// Gradient : dérivée en x et dérivée en y de l'image.
#[derive(Clone, Debug)]
pub struct Gradient {
    pub gx: FloatImage,
    pub gy: FloatImage,
}

impl Gradient {
    /// Norme |G| = racine(Gx^2 + Gy^2) : intensité du gradient en chaque pixel.
    pub fn magnitude(&self) -> FloatImage {
        FloatImage {
            width: self.gx.width,
            height: self.gx.height,
            data: self.gx.data.iter().zip(&self.gy.data).map(|(a, b)| a.hypot(*b)).collect(),
        }
    }

    /// Approximation rapide de la norme : |Gx| + |Gy|.
    pub fn magnitude_l1(&self) -> FloatImage {
        FloatImage {
            width: self.gx.width,
            height: self.gx.height,
            data: self.gx.data.iter().zip(&self.gy.data).map(|(a, b)| a.abs() + b.abs()).collect(),
        }
    }

    /// Direction theta = arctan(Gy / Gx), en radians dans ]-pi, pi]. On utilise atan2,
    /// qui gère Gx = 0 et distingue les quadrants.
    pub fn direction(&self) -> FloatImage {
        FloatImage {
            width: self.gx.width,
            height: self.gx.height,
            data: self.gx.data.iter().zip(&self.gy.data).map(|(a, b)| b.atan2(*a)).collect(),
        }
    }
}

/// Gradient avec deux masques (Gx, Gy) au choix.
pub fn gradient_with(img: &GrayImage, kx: &Kernel, ky: &Kernel, border: Border) -> Gradient {
    Gradient { gx: correlate(img, kx, border), gy: correlate(img, ky, border) }
}

pub fn roberts(img: &GrayImage) -> Gradient {
    let (a, b) = roberts_kernels();
    gradient_with(img, &a, &b, Border::Replicate)
}

pub fn prewitt(img: &GrayImage) -> Gradient {
    let (a, b) = prewitt_kernels();
    gradient_with(img, &a, &b, Border::Replicate)
}

pub fn sobel(img: &GrayImage) -> Gradient {
    let (a, b) = sobel_kernels();
    gradient_with(img, &a, &b, Border::Replicate)
}

/// Sobel calculé comme « lissage [1 2 1] puis dérivée [-1 0 1] » (diapo 14).
/// Donne le même résultat que `sobel` mais avec deux passes 1D.
pub fn sobel_separable(img: &GrayImage) -> Gradient {
    let f = FloatImage::from_gray(img);
    Gradient {
        gx: convolve_separable(&f, &[-1.0, 0.0, 1.0], &[1.0, 2.0, 1.0], Border::Replicate),
        gy: convolve_separable(&f, &[1.0, 2.0, 1.0], &[-1.0, 0.0, 1.0], Border::Replicate),
    }
}

/// Seuillage du gradient : pixel contour si |G| > seuil.
pub fn threshold_gradient(magnitude: &FloatImage, threshold: f32) -> BinaryImage {
    BinaryImage {
        width: magnitude.width,
        height: magnitude.height,
        data: magnitude.data.iter().map(|&v| (v > threshold) as u8).collect(),
    }
}

// ---------------------------------------------------------------------------
// Laplacien (seconde dérivée)
// ---------------------------------------------------------------------------

/// Laplacien à 4 voisins : [[0 1 0], [1 -4 1], [0 1 0]].
pub fn laplacian_kernel_4() -> Kernel {
    Kernel::from_rows(&[&[0.0, 1.0, 0.0], &[1.0, -4.0, 1.0], &[0.0, 1.0, 0.0]])
}

/// Laplacien à 8 voisins : [[1 1 1], [1 -8 1], [1 1 1]].
pub fn laplacian_kernel_8() -> Kernel {
    Kernel::from_rows(&[&[1.0, 1.0, 1.0], &[1.0, -8.0, 1.0], &[1.0, 1.0, 1.0]])
}

/// Laplacien de l'image : une seule convolution, symétrique en rotation.
pub fn laplacian(img: &GrayImage, kernel: &Kernel) -> FloatImage {
    correlate(img, kernel, Border::Replicate)
}

/// Passages par zéro d'une image Laplacien : un pixel est marqué si la valeur
/// change de signe avec son voisin de droite ou du bas, avec un saut d'au moins
/// `min_jump` (pour ignorer les petites oscillations dues au bruit). On marque
/// celui des deux pixels dont la valeur est la plus proche de zéro.
pub fn zero_crossings(lap: &FloatImage, min_jump: f32) -> BinaryImage {
    let mut out = BinaryImage::new(lap.width, lap.height);
    for y in 0..lap.height {
        for x in 0..lap.width {
            let a = lap.get(x, y);
            for (nx, ny) in [(x + 1, y), (x, y + 1)] {
                if nx >= lap.width || ny >= lap.height {
                    continue;
                }
                let b = lap.get(nx, ny);
                if a * b < 0.0 && (a - b).abs() >= min_jump {
                    if a.abs() <= b.abs() {
                        out.set(x, y, true);
                    } else {
                        out.set(nx, ny, true);
                    }
                }
            }
        }
    }
    out
}

/// Laplacien du gaussien (LoG) : on lisse d'abord (le Laplacien amplifie le bruit),
/// puis on cherche les passages par zéro.
pub fn laplacian_of_gaussian(img: &GrayImage, size: usize, sigma: f32) -> FloatImage {
    let smooth = correlate(img, &gaussian_kernel(size, sigma), Border::Replicate);
    correlate_float(&smooth, &laplacian_kernel_8(), Border::Replicate)
}

// ---------------------------------------------------------------------------
// Contours fins : suppression des non-maxima, Canny
// ---------------------------------------------------------------------------

/// Suppression des non-maxima : un contour doit faire 1 pixel d'épaisseur. On ne
/// garde un pixel que s'il est un maximum local de |G| dans la direction du
/// gradient (direction arrondie à 0, 45, 90 ou 135 degrés).
pub fn non_max_suppression(grad: &Gradient) -> FloatImage {
    let mag = grad.magnitude();
    let dir = grad.direction();
    let mut out = FloatImage::new(mag.width, mag.height);
    for y in 0..mag.height {
        for x in 0..mag.width {
            let mut angle = dir.get(x, y) * 180.0 / PI;
            if angle < 0.0 {
                angle += 180.0;
            }
            let (dx, dy): (isize, isize) = if !(22.5..157.5).contains(&angle) {
                (1, 0)
            } else if angle < 67.5 {
                (1, 1)
            } else if angle < 112.5 {
                (0, 1)
            } else {
                (-1, 1)
            };
            let at = |sx: isize, sy: isize| -> f32 {
                let (px, py) = (x as isize + sx, y as isize + sy);
                if px < 0 || py < 0 || px >= mag.width as isize || py >= mag.height as isize {
                    0.0
                } else {
                    mag.get(px as usize, py as usize)
                }
            };
            let m = mag.get(x, y);
            if m >= at(dx, dy) && m >= at(-dx, -dy) {
                out.set(x, y, m);
            }
        }
    }
    out
}

/// Détecteur de type Canny : lissage gaussien, gradient de Sobel, suppression des
/// non-maxima, puis seuillage par hystérésis (seuils bas et haut).
pub fn canny(img: &GrayImage, sigma: f32, low: f32, high: f32) -> BinaryImage {
    let size = ((sigma * 6.0).ceil() as usize | 1).max(3);
    let smooth = correlate(img, &gaussian_kernel(size, sigma), Border::Replicate).to_gray_clamped();
    let thin = non_max_suppression(&sobel(&smooth));
    hysteresis_threshold(&thin, low, high)
}

// ---------------------------------------------------------------------------
// Transformée de Hough
// ---------------------------------------------------------------------------

/// Espace de Hough (a, b) pour y = a x + b. Trop limité (b infini pour une droite
/// verticale), il sert surtout à comprendre le principe : un point (x,y) vote pour
/// toutes les droites b = -x a + y qui passent par lui.
#[derive(Clone, Debug)]
pub struct HoughAb {
    pub n_a: usize,
    pub n_b: usize,
    pub a_max: f32,
    pub b_max: f32,
    pub votes: Vec<u32>,
}

pub fn hough_ab(edges: &BinaryImage, n_a: usize, a_max: f32, n_b: usize, b_max: f32) -> HoughAb {
    let mut votes = vec![0u32; n_a * n_b];
    for y in 0..edges.height {
        for x in 0..edges.width {
            if !edges.get(x, y) {
                continue;
            }
            for ia in 0..n_a {
                let a = -a_max + 2.0 * a_max * ia as f32 / (n_a - 1) as f32;
                let b = y as f32 - a * x as f32;
                let ib = ((b + b_max) / (2.0 * b_max) * (n_b - 1) as f32).round();
                if ib >= 0.0 && (ib as usize) < n_b {
                    votes[ia * n_b + ib as usize] += 1;
                }
            }
        }
    }
    HoughAb { n_a, n_b, a_max, b_max, votes }
}

/// Espace de Hough polaire : rho = x cos(theta) + y sin(theta), sans problème pour
/// les droites verticales. Ligne = theta (0 à pi), colonne = rho + rho_max.
#[derive(Clone, Debug)]
pub struct HoughSpace {
    pub n_theta: usize,
    pub n_rho: usize,
    pub rho_max: i32,
    pub votes: Vec<u32>,
}

/// Une droite détectée : rho en pixels, theta en radians, nombre de votes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoughLine {
    pub rho: f32,
    pub theta: f32,
    pub votes: u32,
}

/// Cellules d'accumulation : chaque pixel contour vote, pour chaque angle theta,
/// pour la droite de paramètres (rho, theta) qui passe par lui.
pub fn hough_lines(edges: &BinaryImage, n_theta: usize) -> HoughSpace {
    let rho_max = (edges.width as f32).hypot(edges.height as f32).ceil() as i32;
    let n_rho = (2 * rho_max + 1) as usize;
    let mut votes = vec![0u32; n_theta * n_rho];
    let trig: Vec<(f32, f32)> =
        (0..n_theta).map(|t| { let th = PI * t as f32 / n_theta as f32; (th.cos(), th.sin()) }).collect();
    for y in 0..edges.height {
        for x in 0..edges.width {
            if !edges.get(x, y) {
                continue;
            }
            for (t, &(c, s)) in trig.iter().enumerate() {
                let rho = (x as f32 * c + y as f32 * s).round() as i32;
                votes[t * n_rho + (rho + rho_max) as usize] += 1;
            }
        }
    }
    HoughSpace { n_theta, n_rho, rho_max, votes }
}

impl HoughSpace {
    #[inline]
    pub fn get(&self, t: usize, r: usize) -> u32 {
        self.votes[t * self.n_rho + r]
    }

    /// Cherche les `n` plus forts pics (au moins `min_votes` votes). Après chaque
    /// pic retenu, les cellules à moins de `radius` cellules sont ignorées (sinon un
    /// seul pic épais donnerait des dizaines de droites quasi identiques).
    pub fn peaks(&self, n: usize, min_votes: u32, radius: usize) -> Vec<HoughLine> {
        let mut cells: Vec<(u32, usize, usize)> = Vec::new();
        for t in 0..self.n_theta {
            for r in 0..self.n_rho {
                let v = self.get(t, r);
                if v >= min_votes {
                    cells.push((v, t, r));
                }
            }
        }
        cells.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut chosen: Vec<(u32, usize, usize)> = Vec::new();
        for c in cells {
            if chosen.len() >= n {
                break;
            }
            let far = chosen.iter().all(|&(_, t, r)| c.1.abs_diff(t) > radius || c.2.abs_diff(r) > radius);
            if far {
                chosen.push(c);
            }
        }
        chosen
            .into_iter()
            .map(|(v, t, r)| HoughLine {
                rho: r as f32 - self.rho_max as f32,
                theta: PI * t as f32 / self.n_theta as f32,
                votes: v,
            })
            .collect()
    }

    /// Image des votes, mise à l'échelle 0..255 (pour visualiser les pics).
    pub fn to_gray(&self) -> GrayImage {
        let max = self.votes.iter().copied().max().unwrap_or(1).max(1) as f32;
        GrayImage::from_vec(
            self.n_rho,
            self.n_theta,
            self.votes.iter().map(|&v| (v as f32 / max * 255.0).round() as u8).collect(),
        )
    }
}

/// Trace une droite (rho, theta) sur une image binaire (pour visualiser le résultat).
pub fn draw_line(img: &mut BinaryImage, rho: f32, theta: f32) {
    let (c, s) = (theta.cos(), theta.sin());
    for y in 0..img.height {
        for x in 0..img.width {
            if (x as f32 * c + y as f32 * s - rho).abs() <= 0.5 {
                img.set(x, y, true);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn marche() -> GrayImage {
        GrayImage::from_fn(10, 6, |x, _| if x < 5 { 20 } else { 220 })
    }

    #[test]
    fn derivees_1d() {
        assert_eq!(derivative_1d(&[1.0, 4.0, 9.0, 16.0]), vec![3.0, 5.0, 7.0]);
        assert_eq!(derivative_centered_1d(&[1.0, 4.0, 9.0, 16.0]), vec![4.0, 6.0]);
    }

    #[test]
    fn sobel_trouve_une_marche_verticale() {
        let g = sobel(&marche());
        let mag = g.magnitude();
        assert_eq!(mag.get(4, 3), 800.0); // (1+2+1) x 200
        assert_eq!(mag.get(5, 3), 800.0);
        assert_eq!(mag.get(1, 3), 0.0);
        assert_eq!(g.gy.get(4, 3), 0.0);
        let bin = threshold_gradient(&mag, 100.0);
        assert!(bin.get(4, 3) && bin.get(5, 3) && !bin.get(2, 3));
    }

    #[test]
    fn prewitt_roberts_et_direction() {
        let img = marche();
        assert_eq!(prewitt(&img).magnitude().get(4, 3), 600.0);
        assert_eq!(roberts(&img).magnitude().get(4, 3), 200.0f32.hypot(200.0));
        let g = sobel(&img);
        assert!(g.direction().get(4, 3).abs() < 1e-6); // gradient horizontal : theta = 0
        assert_eq!(g.magnitude_l1().get(4, 3), 800.0);
    }

    #[test]
    fn sobel_separable_egale_sobel() {
        let img = GrayImage::from_fn(12, 9, |x, y| ((x * 37 + y * 11) % 251) as u8);
        let (a, b) = (sobel(&img), sobel_separable(&img));
        for i in 0..a.gx.data.len() {
            assert!((a.gx.data[i] - b.gx.data[i]).abs() < 1e-3);
            assert!((a.gy.data[i] - b.gy.data[i]).abs() < 1e-3);
        }
    }

    #[test]
    fn laplacien_zero_sur_zone_plate_et_passage_par_zero_sur_marche() {
        let img = marche();
        let lap = laplacian(&img, &laplacian_kernel_4());
        assert_eq!(lap.get(1, 3), 0.0);
        assert_eq!(lap.get(4, 3), 200.0);
        assert_eq!(lap.get(5, 3), -200.0);
        let z = zero_crossings(&lap, 50.0);
        assert!((z.get(4, 3) || z.get(5, 3)) && z.count() == 6); // 1 pixel par ligne
        assert_eq!(laplacian_kernel_8().sum(), 0.0);
    }

    #[test]
    fn suppression_des_non_maxima_amincit_le_contour() {
        let lisse = crate::convolution::mean_filter(&marche(), 3, Border::Replicate);
        let g = sobel(&lisse);
        let thin = non_max_suppression(&g);
        let epais = threshold_gradient(&g.magnitude(), 1.0).count();
        let fin = thin.data.iter().filter(|&&v| v > 0.0).count();
        assert!(fin < epais);
    }

    #[test]
    fn canny_trouve_la_frontiere() {
        let c = canny(&marche(), 1.0, 20.0, 60.0);
        assert!(c.count() > 0);
        for y in 1..5 {
            let colonnes: Vec<usize> = (0..10).filter(|&x| c.get(x, y)).collect();
            assert!(colonnes.iter().all(|&x| (3..=6).contains(&x)), "{colonnes:?}");
        }
    }

    #[test]
    fn hough_retrouve_une_droite_horizontale() {
        let edges = BinaryImage::from_fn(30, 30, |_, y| y == 10);
        let h = hough_lines(&edges, 180);
        let p = h.peaks(1, 10, 3);
        assert_eq!(p.len(), 1);
        assert!((p[0].theta - PI / 2.0).abs() < 1e-3, "theta = {}", p[0].theta);
        assert_eq!(p[0].rho, 10.0);
        assert_eq!(p[0].votes, 30);
    }

    #[test]
    fn hough_retrouve_une_droite_verticale_et_deux_droites() {
        let edges = BinaryImage::from_fn(40, 40, |x, y| x == 7 || y == 25);
        let h = hough_lines(&edges, 180);
        let p = h.peaks(2, 20, 5);
        assert_eq!(p.len(), 2);
        assert!(p.iter().any(|l| l.theta.abs() < 1e-3 && l.rho == 7.0));
        assert!(p.iter().any(|l| (l.theta - PI / 2.0).abs() < 1e-3 && l.rho == 25.0));
    }

    #[test]
    fn hough_ab_pic_pour_y_egal_2x_plus_1() {
        let edges = BinaryImage::from_fn(20, 50, |x, y| y == 2 * x + 1);
        let h = hough_ab(&edges, 41, 5.0, 101, 50.0);
        let (best, _) = h.votes.iter().enumerate().max_by_key(|&(_, v)| *v).unwrap();
        let (ia, ib) = (best / h.n_b, best % h.n_b);
        let a = -h.a_max + 2.0 * h.a_max * ia as f32 / (h.n_a - 1) as f32;
        let b = -h.b_max + 2.0 * h.b_max * ib as f32 / (h.n_b - 1) as f32;
        assert!((a - 2.0).abs() < 0.2 && (b - 1.0).abs() < 1.5, "a={a} b={b}");
    }
}
