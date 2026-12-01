//! Chapitre 2 (Traitements de base) : transformations ponctuelles.
//!
//! Une transformation ponctuelle remplace la valeur d'un pixel par une autre
//! valeur qui ne dépend que de ce pixel : g(x0,y0) = T[f(x0,y0)].
//! On passe par une table de correspondance (LUT, Look Up Table).

use crate::fundamentals::{dynamic_range, histogram};
use crate::image::{check_same_size, GrayImage, Result};

// ---------------------------------------------------------------------------
// Tables de correspondance (LUT)
// ---------------------------------------------------------------------------

/// Construit une LUT à partir d'une fonction niveau de gris -> niveau de gris.
pub fn build_lut(f: impl Fn(u8) -> u8) -> [u8; 256] {
    let mut lut = [0u8; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = f(i as u8);
    }
    lut
}

/// Applique une LUT : I'(i,j) = LUT[I(i,j)].
pub fn apply_lut(img: &GrayImage, lut: &[u8; 256]) -> GrayImage {
    img.map(|v| lut[v as usize])
}

// ---------------------------------------------------------------------------
// Amélioration du contraste
// ---------------------------------------------------------------------------

/// LUT de la transformation linéaire : I' = 255 * (I - min) / (max - min).
pub fn linear_stretch_lut(min: u8, max: u8) -> [u8; 256] {
    if max <= min {
        return build_lut(|v| v);
    }
    let range = (max - min) as f64;
    build_lut(|v| {
        let x = (v.saturating_sub(min)) as f64 / range;
        (255.0 * x).round().clamp(0.0, 255.0) as u8
    })
}

/// Transformation linéaire : étire la dynamique [min, max] de l'image vers [0, 255].
pub fn linear_stretch(img: &GrayImage) -> GrayImage {
    let (lo, hi) = dynamic_range(img);
    apply_lut(img, &linear_stretch_lut(lo, hi))
}

/// Transformation linéaire avec saturation :
/// I' = 255 (I - Smin) / (Smax - Smin), puis I' <= 0 donne 0 et I' >= 255 donne 255.
pub fn linear_stretch_saturated(img: &GrayImage, s_min: u8, s_max: u8) -> GrayImage {
    assert!(s_min < s_max, "il faut Smin < Smax");
    let range = (s_max - s_min) as f64;
    let lut = build_lut(|v| {
        let x = 255.0 * (v as f64 - s_min as f64) / range;
        x.round().clamp(0.0, 255.0) as u8
    });
    apply_lut(img, &lut)
}

/// Transformation linéaire par morceaux. `points` est une liste de couples
/// (entrée, sortie) triée par entrée croissante ; entre deux points on interpole
/// linéairement ; avant le premier et après le dernier la sortie est constante.
pub fn piecewise_linear(img: &GrayImage, points: &[(u8, u8)]) -> GrayImage {
    assert!(!points.is_empty(), "au moins un point de contrôle");
    assert!(points.windows(2).all(|w| w[0].0 < w[1].0), "entrées strictement croissantes");
    let lut = build_lut(|v| {
        if v <= points[0].0 {
            return points[0].1;
        }
        if v >= points[points.len() - 1].0 {
            return points[points.len() - 1].1;
        }
        let k = points.iter().position(|p| p.0 >= v).unwrap();
        let (x0, y0) = (points[k - 1].0 as f64, points[k - 1].1 as f64);
        let (x1, y1) = (points[k].0 as f64, points[k].1 as f64);
        (y0 + (y1 - y0) * (v as f64 - x0) / (x1 - x0)).round() as u8
    });
    apply_lut(img, &lut)
}

/// Correction gamma : l'écran émet I = k n^gamma, on précorrige avec n' = n^(1/gamma).
/// Les valeurs sont normalisées dans [0,1] avant l'élévation à la puissance.
pub fn gamma_correction(img: &GrayImage, gamma: f64) -> GrayImage {
    assert!(gamma > 0.0);
    let lut = build_lut(|v| (255.0 * (v as f64 / 255.0).powf(1.0 / gamma)).round().clamp(0.0, 255.0) as u8);
    apply_lut(img, &lut)
}

/// Négatif de l'image : I' = 255 - I.
pub fn negative(img: &GrayImage) -> GrayImage {
    img.map(|v| 255 - v)
}

// ---------------------------------------------------------------------------
// Égalisation d'histogramme
// ---------------------------------------------------------------------------

/// LUT d'égalisation : C(i) = somme cumulée de l'histogramme normalisé,
/// puis f'(x,y) = C(f(x,y)) x 255.
pub fn equalization_lut(img: &GrayImage) -> [u8; 256] {
    let h = histogram(img); // étape 1 : histogramme
    let n = img.data.len().max(1) as f64; // Nbp : nombre de pixels
    let mut lut = [0u8; 256];
    let mut cumulative = 0.0;
    for i in 0..256 {
        cumulative += h[i] as f64 / n; // étapes 2 et 3 : normalisation puis cumul
        lut[i] = (cumulative * 255.0).round().clamp(0.0, 255.0) as u8; // étape 4
    }
    lut
}

/// Égalisation globale de l'histogramme.
pub fn equalize(img: &GrayImage) -> GrayImage {
    apply_lut(img, &equalization_lut(img))
}

/// Égalisation locale : pour chaque pixel on calcule la fonction de répartition
/// dans la fenêtre (2r+1) x (2r+1) qui l'entoure (r = 3 donne la fenêtre 7x7 du cours).
/// Aux bords, la fenêtre est tronquée.
pub fn equalize_local(img: &GrayImage, radius: usize) -> GrayImage {
    let r = radius as isize;
    GrayImage::from_fn(img.width, img.height, |x, y| {
        let v = img.get(x, y);
        let (mut below, mut total) = (0u32, 0u32);
        for dy in -r..=r {
            for dx in -r..=r {
                let (nx, ny) = (x as isize + dx, y as isize + dy);
                if nx < 0 || ny < 0 || nx >= img.width as isize || ny >= img.height as isize {
                    continue;
                }
                total += 1;
                if img.get(nx as usize, ny as usize) <= v {
                    below += 1;
                }
            }
        }
        (below as f64 / total as f64 * 255.0).round() as u8
    })
}

// ---------------------------------------------------------------------------
// Opérations logiques et arithmétiques entre deux images
// ---------------------------------------------------------------------------

/// ET logique bit à bit, pixel à pixel.
pub fn and(a: &GrayImage, b: &GrayImage) -> Result<GrayImage> {
    combine(a, b, |p, q| p & q)
}

/// OU logique bit à bit, pixel à pixel.
pub fn or(a: &GrayImage, b: &GrayImage) -> Result<GrayImage> {
    combine(a, b, |p, q| p | q)
}

/// OU exclusif bit à bit, pixel à pixel.
pub fn xor(a: &GrayImage, b: &GrayImage) -> Result<GrayImage> {
    combine(a, b, |p, q| p ^ q)
}

/// Addition saturée : R(x,y) = Min(f(x,y) + g(x,y), 255).
pub fn add(a: &GrayImage, b: &GrayImage) -> Result<GrayImage> {
    combine(a, b, |p, q| p.saturating_add(q))
}

/// Soustraction saturée : S(x,y) = Max(f(x,y) - g(x,y), 0).
pub fn subtract(a: &GrayImage, b: &GrayImage) -> Result<GrayImage> {
    combine(a, b, |p, q| p.saturating_sub(q))
}

/// Différence absolue |f - g| (détection de défauts, de mouvements).
pub fn abs_diff(a: &GrayImage, b: &GrayImage) -> Result<GrayImage> {
    combine(a, b, |p, q| p.abs_diff(q))
}

/// Mélange alpha F + (1-alpha) G ; alpha = 0,5 donne 0,5 F + 0,5 G (diapo 30).
pub fn blend(a: &GrayImage, b: &GrayImage, alpha: f32) -> Result<GrayImage> {
    combine(a, b, |p, q| (alpha * p as f32 + (1.0 - alpha) * q as f32).round().clamp(0.0, 255.0) as u8)
}

/// Multiplication par un facteur : S(x,y) = Min(f(x,y) x ratio, 255).
///
/// Remarque : la diapo 29 écrit « Max(f x ratio ; 255) », ce qui donnerait toujours
/// 255. Il faut évidemment Min : on borne le résultat par 255 (saturation).
pub fn multiply(a: &GrayImage, ratio: f32) -> GrayImage {
    a.map(|p| (p as f32 * ratio).round().clamp(0.0, 255.0) as u8)
}

fn combine(a: &GrayImage, b: &GrayImage, f: impl Fn(u8, u8) -> u8) -> Result<GrayImage> {
    check_same_size(a.width, a.height, b.width, b.height)?;
    Ok(GrayImage {
        width: a.width,
        height: a.height,
        data: a.data.iter().zip(&b.data).map(|(&p, &q)| f(p, q)).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn etirement_lineaire_atteint_0_et_255() {
        let img = GrayImage::from_vec(3, 1, vec![50, 100, 150]);
        assert_eq!(linear_stretch(&img).data, vec![0, 128, 255]);
    }

    #[test]
    fn saturation_borne_les_valeurs() {
        let img = GrayImage::from_vec(3, 1, vec![10, 100, 200]);
        assert_eq!(linear_stretch_saturated(&img, 50, 150).data, vec![0, 128, 255]);
    }

    #[test]
    fn par_morceaux_passe_par_les_points() {
        let img = GrayImage::from_vec(4, 1, vec![0, 50, 100, 255]);
        let out = piecewise_linear(&img, &[(0, 0), (100, 200), (255, 255)]);
        assert_eq!(out.data, vec![0, 100, 200, 255]);
    }

    #[test]
    fn gamma_un_ne_change_rien() {
        let img = GrayImage::from_fn(16, 16, |x, y| (x * 16 + y) as u8);
        assert_eq!(gamma_correction(&img, 1.0), img);
        assert!(gamma_correction(&img, 2.0).get(5, 0) > img.get(5, 0)); // gamma > 1 éclaircit
    }

    #[test]
    fn egalisation_etale_vers_255() {
        let img = GrayImage::from_vec(4, 1, vec![100, 100, 110, 110]);
        let eq = equalize(&img);
        assert_eq!(eq.data, vec![128, 128, 255, 255]);
    }

    #[test]
    fn egalisation_locale_garde_la_taille() {
        let img = GrayImage::from_fn(10, 10, |x, y| (x * 10 + y) as u8);
        let out = equalize_local(&img, 1);
        assert_eq!((out.width, out.height), (10, 10));
    }

    #[test]
    fn operations_saturees() {
        let a = GrayImage::from_vec(2, 1, vec![200, 10]);
        let b = GrayImage::from_vec(2, 1, vec![100, 30]);
        assert_eq!(add(&a, &b).unwrap().data, vec![255, 40]);
        assert_eq!(subtract(&a, &b).unwrap().data, vec![100, 0]);
        assert_eq!(abs_diff(&a, &b).unwrap().data, vec![100, 20]);
        assert_eq!(multiply(&a, 1.5).data, vec![255, 15]);
        assert_eq!(blend(&a, &b, 0.5).unwrap().data, vec![150, 20]);
        assert_eq!(and(&a, &b).unwrap().data, vec![200 & 100, 10 & 30]);
    }

    #[test]
    fn tailles_differentes_refusees() {
        let a = GrayImage::new(2, 2);
        let b = GrayImage::new(3, 2);
        assert!(add(&a, &b).is_err());
    }
}
