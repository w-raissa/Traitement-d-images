//! Chapitre 2 (suite) : changement d'échelle et interpolation.
//!
//! Trois méthodes : plus proche voisin (copie de pixels), bilinéaire (4 voisins)
//! et bicubique (16 voisins). Les versions 1D reprennent exactement les formules
//! du cours (diapos 33 à 35).

use crate::image::GrayImage;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Nearest,
    Bilinear,
    Bicubic,
}

// ---------------------------------------------------------------------------
// Versions 1D (formules du cours)
// ---------------------------------------------------------------------------

/// Zoom x2 linéaire 1D : y_i = x_i et y_{i+1/2} = (x_i + x_{i+1}) / 2.
/// Pour le dernier point, on extrapole linéairement : x_N = 2 x_{N-1} - x_{N-2}.
pub fn linear_upsample2_1d(x: &[f32]) -> Vec<f32> {
    let n = x.len();
    if n < 2 {
        return x.iter().flat_map(|&v| [v, v]).collect();
    }
    let mut out = Vec::with_capacity(2 * n);
    for i in 0..n {
        out.push(x[i]);
        let next = if i + 1 < n { x[i + 1] } else { 2.0 * x[n - 1] - x[n - 2] };
        out.push((x[i] + next) / 2.0);
    }
    out
}

/// Valeur de x_i avec les extrapolations du cours aux bords :
/// parabolique à distance 1 (x_{-1} et x_N), linéaire à distance 2 (x_{N+1}).
fn extended(x: &[f32], i: isize) -> f32 {
    let n = x.len() as isize;
    if (0..n).contains(&i) {
        return x[i as usize];
    }
    if i == -1 {
        return 3.0 * x[0] - 3.0 * x[1] + x[2];
    }
    if i == n {
        return 3.0 * x[(n - 1) as usize] - 3.0 * x[(n - 2) as usize] + x[(n - 3) as usize];
    }
    if i == n + 1 {
        return 2.0 * extended(x, n) - x[(n - 1) as usize];
    }
    panic!("indice hors de la zone extrapolée");
}

/// Zoom x2 cubique 1D : y_{i+1/2} = (-x_{i-1} + 9 x_i + 9 x_{i+1} - x_{i+2}) / 16.
pub fn cubic_upsample2_1d(x: &[f32]) -> Vec<f32> {
    if x.len() < 3 {
        return linear_upsample2_1d(x);
    }
    let mut out = Vec::with_capacity(2 * x.len());
    for i in 0..x.len() as isize {
        out.push(extended(x, i));
        out.push((-extended(x, i - 1) + 9.0 * extended(x, i) + 9.0 * extended(x, i + 1) - extended(x, i + 2)) / 16.0);
    }
    out
}

/// Zoom x3 cubique 1D :
/// y_{i+1/3} = (-5 x_{i-1} + 60 x_i + 30 x_{i+1} - 4 x_{i+2}) / 81
/// y_{i+2/3} = (-4 x_{i-1} + 30 x_i + 60 x_{i+1} - 5 x_{i+2}) / 81
pub fn cubic_upsample3_1d(x: &[f32]) -> Vec<f32> {
    assert!(x.len() >= 3, "au moins 3 échantillons");
    let mut out = Vec::with_capacity(3 * x.len());
    for i in 0..x.len() as isize {
        let (a, b, c, d) = (extended(x, i - 1), extended(x, i), extended(x, i + 1), extended(x, i + 2));
        out.push(b);
        out.push((-5.0 * a + 60.0 * b + 30.0 * c - 4.0 * d) / 81.0);
        out.push((-4.0 * a + 30.0 * b + 60.0 * c - 5.0 * d) / 81.0);
    }
    out
}

// ---------------------------------------------------------------------------
// Versions 2D
// ---------------------------------------------------------------------------

/// Noyau cubique de Keys (a = -0.5). Pour t = 0,5 on retrouve les poids
/// (-1, 9, 9, -1) / 16 du cours.
fn cubic_weight(t: f32) -> f32 {
    let a = -0.5f32;
    let t = t.abs();
    if t <= 1.0 {
        (a + 2.0) * t.powi(3) - (a + 3.0) * t * t + 1.0
    } else if t < 2.0 {
        a * t.powi(3) - 5.0 * a * t * t + 8.0 * a * t - 4.0 * a
    } else {
        0.0
    }
}

/// Copie de pixels : chaque colonne et chaque rangée est répétée `k` fois.
pub fn replicate(img: &GrayImage, k: usize) -> GrayImage {
    assert!(k >= 1);
    GrayImage::from_fn(img.width * k, img.height * k, |x, y| img.get(x / k, y / k))
}

/// Change l'échelle de l'image vers `new_w` x `new_h` avec la méthode choisie.
/// Le centre du pixel (x,y) de la sortie est reporté dans l'image source par
/// sx = (x + 0,5) * largeur_source / largeur_sortie - 0,5 ; les bords sont
/// traités par réplication.
pub fn resize(img: &GrayImage, new_w: usize, new_h: usize, method: Interpolation) -> GrayImage {
    assert!(new_w > 0 && new_h > 0);
    let sx_ratio = img.width as f32 / new_w as f32;
    let sy_ratio = img.height as f32 / new_h as f32;
    GrayImage::from_fn(new_w, new_h, |x, y| {
        let sx = (x as f32 + 0.5) * sx_ratio - 0.5;
        let sy = (y as f32 + 0.5) * sy_ratio - 0.5;
        match method {
            Interpolation::Nearest => img.get_clamped((sx + 0.5).floor() as isize, (sy + 0.5).floor() as isize),
            Interpolation::Bilinear => {
                let (x0, y0) = (sx.floor(), sy.floor());
                let (fx, fy) = (sx - x0, sy - y0);
                let p = |dx: isize, dy: isize| img.get_clamped(x0 as isize + dx, y0 as isize + dy) as f32;
                let top = p(0, 0) * (1.0 - fx) + p(1, 0) * fx;
                let bottom = p(0, 1) * (1.0 - fx) + p(1, 1) * fx;
                (top * (1.0 - fy) + bottom * fy).round().clamp(0.0, 255.0) as u8
            }
            Interpolation::Bicubic => {
                let (x0, y0) = (sx.floor(), sy.floor());
                let (fx, fy) = (sx - x0, sy - y0);
                let mut acc = 0.0f32;
                for j in -1..=2isize {
                    let wy = cubic_weight(fy - j as f32);
                    for i in -1..=2isize {
                        let wx = cubic_weight(fx - i as f32);
                        acc += wx * wy * img.get_clamped(x0 as isize + i, y0 as isize + j) as f32;
                    }
                }
                acc.round().clamp(0.0, 255.0) as u8
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copie_de_pixels_comme_dans_le_cours() {
        let img = GrayImage::from_vec(2, 2, vec![12, 14, 15, 17]);
        let z = replicate(&img, 2);
        assert_eq!(
            z.data,
            vec![12, 12, 14, 14, 12, 12, 14, 14, 15, 15, 17, 17, 15, 15, 17, 17]
        );
        assert_eq!(resize(&img, 4, 4, Interpolation::Nearest), z);
    }

    #[test]
    fn lineaire_1d() {
        let y = linear_upsample2_1d(&[0.0, 10.0, 20.0]);
        assert_eq!(y, vec![0.0, 5.0, 10.0, 15.0, 20.0, 25.0]);
    }

    #[test]
    fn cubique_reproduit_une_droite() {
        // Une droite doit être interpolée exactement, extrapolations comprises.
        let x: Vec<f32> = (0..6).map(|i| 2.0 * i as f32 + 1.0).collect();
        let y = cubic_upsample2_1d(&x);
        for (k, v) in y.iter().enumerate() {
            assert!((v - (k as f32 + 1.0)).abs() < 1e-4, "k={k} v={v}");
        }
        let y3 = cubic_upsample3_1d(&x);
        for (k, v) in y3.iter().enumerate() {
            let expected = 2.0 * (k as f32 / 3.0) + 1.0;
            assert!((v - expected).abs() < 1e-3, "k={k} v={v}");
        }
    }

    #[test]
    fn poids_cubique_au_milieu() {
        assert!((cubic_weight(0.5) - 9.0 / 16.0).abs() < 1e-6);
        assert!((cubic_weight(1.5) + 1.0 / 16.0).abs() < 1e-6);
    }

    #[test]
    fn une_image_constante_reste_constante() {
        let img = GrayImage::filled(5, 4, 77);
        for m in [Interpolation::Nearest, Interpolation::Bilinear, Interpolation::Bicubic] {
            let out = resize(&img, 11, 9, m);
            assert!(out.data.iter().all(|&v| v == 77), "{m:?}");
        }
    }
}
