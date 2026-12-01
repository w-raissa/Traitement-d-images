//! Chapitre 1 (Introduction) et début du chapitre 2 (Traitements de base) :
//! histogramme, dynamique, luminance, contraste, résolutions spatiale et tonale,
//! taille de stockage et profils d'intensité.

use crate::image::GrayImage;

/// Histogramme H(k) = nombre de pixels de l'image ayant la valeur k.
pub fn histogram(img: &GrayImage) -> [u32; 256] {
    let mut h = [0u32; 256];
    for &v in &img.data {
        h[v as usize] += 1;
    }
    h
}

/// Histogramme normalisé P(k) = H(k) / (nombre de pixels) ; la somme vaut 1.
pub fn normalized_histogram(img: &GrayImage) -> [f64; 256] {
    let h = histogram(img);
    let n = img.data.len().max(1) as f64;
    let mut p = [0.0; 256];
    for k in 0..256 {
        p[k] = h[k] as f64 / n;
    }
    p
}

/// Dynamique d'une image = [valeur_min, valeur_max].
pub fn dynamic_range(img: &GrayImage) -> (u8, u8) {
    let lo = img.data.iter().copied().min().unwrap_or(0);
    let hi = img.data.iter().copied().max().unwrap_or(0);
    (lo, hi)
}

/// Luminance (brillance) : moyenne de tous les pixels de l'image.
pub fn luminance(img: &GrayImage) -> f64 {
    if img.data.is_empty() {
        return 0.0;
    }
    img.data.iter().map(|&v| v as f64).sum::<f64>() / img.data.len() as f64
}

/// Contraste, définition 1 : écart-type des niveaux de gris.
pub fn contrast_std(img: &GrayImage) -> f64 {
    if img.data.is_empty() {
        return 0.0;
    }
    let m = luminance(img);
    let var = img.data.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / img.data.len() as f64;
    var.sqrt()
}

/// Contraste, définition 2 : écart entre le niveau de gris maximal et minimal.
pub fn contrast_range(img: &GrayImage) -> u8 {
    let (lo, hi) = dynamic_range(img);
    hi - lo
}

/// Nombre de niveaux L = 2^K pour K bits par pixel.
pub fn levels(bits: u32) -> u32 {
    1u32 << bits
}

/// Nombre de bits pour stocker une image : b = M x N x K.
pub fn storage_bits(width: usize, height: usize, bits_per_pixel: u32) -> u64 {
    width as u64 * height as u64 * bits_per_pixel as u64
}

/// Résolution tonale : réduit l'image à `bits` bits par pixel (1 à 8) puis
/// remet les valeurs sur l'échelle 0..255 pour pouvoir l'afficher.
pub fn quantize(img: &GrayImage, bits: u32) -> GrayImage {
    assert!((1..=8).contains(&bits), "bits doit être compris entre 1 et 8");
    let shift = 8 - bits;
    let max_level = (1u32 << bits) - 1;
    img.map(|v| (((v >> shift) as u32 * 255) / max_level) as u8)
}

/// Résolution spatiale : ne garde qu'un pixel sur `factor` dans chaque direction
/// (échantillonnage plus grossier).
pub fn subsample(img: &GrayImage, factor: usize) -> GrayImage {
    assert!(factor >= 1);
    let w = (img.width / factor).max(1);
    let h = (img.height / factor).max(1);
    GrayImage::from_fn(w, h, |x, y| img.get(x * factor, y * factor))
}

/// Profil d'intensité d'une ligne : signal 1D des pixels de la ligne `y`.
pub fn row_profile(img: &GrayImage, y: usize) -> Vec<u8> {
    (0..img.width).map(|x| img.get(x, y)).collect()
}

/// Profil d'intensité d'une colonne.
pub fn col_profile(img: &GrayImage, x: usize) -> Vec<u8> {
    (0..img.height).map(|y| img.get(x, y)).collect()
}

/// Profil d'intensité le long d'un segment quelconque (comme la ligne rouge
/// oblique de la diapo 28), échantillonné pixel par pixel.
pub fn line_profile(img: &GrayImage, from: (usize, usize), to: (usize, usize)) -> Vec<u8> {
    let (x0, y0) = (from.0 as f64, from.1 as f64);
    let (x1, y1) = (to.0 as f64, to.1 as f64);
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).max(1.0) as usize;
    (0..=steps)
        .map(|i| {
            let t = i as f64 / steps as f64;
            let x = (x0 + t * (x1 - x0)).round() as isize;
            let y = (y0 + t * (y1 - y0)).round() as isize;
            img.get_clamped(x, y)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogramme_et_statistiques() {
        let img = GrayImage::from_vec(2, 2, vec![0, 0, 100, 200]);
        let h = histogram(&img);
        assert_eq!((h[0], h[100], h[200]), (2, 1, 1));
        assert_eq!(dynamic_range(&img), (0, 200));
        assert!((luminance(&img) - 75.0).abs() < 1e-9);
        assert_eq!(contrast_range(&img), 200);
        let p: f64 = normalized_histogram(&img).iter().sum();
        assert!((p - 1.0).abs() < 1e-12);
    }

    #[test]
    fn stockage_et_niveaux() {
        assert_eq!(levels(8), 256);
        assert_eq!(storage_bits(256, 256, 8), 524_288);
    }

    #[test]
    fn quantification_un_bit_donne_noir_et_blanc() {
        let img = GrayImage::from_vec(4, 1, vec![0, 100, 130, 255]);
        assert_eq!(quantize(&img, 1).data, vec![0, 0, 255, 255]);
        assert_eq!(quantize(&img, 8), img);
    }

    #[test]
    fn profils() {
        let img = GrayImage::from_fn(4, 3, |x, y| (x + 10 * y) as u8);
        assert_eq!(row_profile(&img, 1), vec![10, 11, 12, 13]);
        assert_eq!(col_profile(&img, 2), vec![2, 12, 22]);
        assert_eq!(line_profile(&img, (0, 0), (3, 0)), vec![0, 1, 2, 3]);
    }
}
