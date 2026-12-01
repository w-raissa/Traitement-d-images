//! Images synthétiques et bruit, pour tester les algorithmes sans fichier externe.

use crate::image::{GrayImage, RgbImage};

/// Petit générateur pseudo-aléatoire (xorshift64) : déterministe, donc reproductible.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Réel uniforme dans [0, 1).
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Loi normale centrée réduite (Box-Muller).
    pub fn gaussian(&mut self) -> f64 {
        let (u1, u2) = (self.uniform().max(1e-12), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Scène de test : fond en dégradé, un disque clair, un rectangle sombre, une barre
/// diagonale et un anneau. Contient des contours, des régions et des droites.
pub fn scene(width: usize, height: usize) -> GrayImage {
    let (w, h) = (width as f32, height as f32);
    GrayImage::from_fn(width, height, |x, y| {
        let (xf, yf) = (x as f32, y as f32);
        let mut v = 90.0 + 40.0 * xf / w; // fond : léger dégradé horizontal
        if (xf - 0.30 * w).hypot(yf - 0.35 * h) < 0.18 * h {
            v = 220.0; // disque clair
        }
        if xf > 0.55 * w && xf < 0.85 * w && yf > 0.15 * h && yf < 0.40 * h {
            v = 30.0; // rectangle sombre
        }
        let d = (xf - 0.55 * w).hypot(yf - 0.72 * h);
        if d > 0.14 * h && d < 0.2 * h {
            v = 200.0; // anneau
        }
        if (yf - 0.9 * h - 0.15 * (xf - 0.1 * w)).abs() < 2.0 && xf > 0.1 * w && xf < 0.9 * w {
            v = 250.0; // barre quasi horizontale
        }
        v as u8
    })
}

/// Bruit « poivre et sel » : une fraction `density` des pixels devient 0 ou 255.
pub fn add_salt_pepper(img: &GrayImage, density: f64, seed: u64) -> GrayImage {
    let mut rng = Rng::new(seed);
    let mut out = img.clone();
    for v in out.data.iter_mut() {
        if rng.uniform() < density {
            *v = if rng.uniform() < 0.5 { 0 } else { 255 };
        }
    }
    out
}

/// Bruit gaussien additif d'écart-type `sigma`.
pub fn add_gaussian_noise(img: &GrayImage, sigma: f64, seed: u64) -> GrayImage {
    let mut rng = Rng::new(seed);
    let mut out = img.clone();
    for v in out.data.iter_mut() {
        *v = (*v as f64 + sigma * rng.gaussian()).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// Image couleur de test : trois taches de couleurs (rouge, vert, bleu) sur fond gris.
pub fn color_scene(width: usize, height: usize) -> RgbImage {
    let mut img = RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let (xf, yf) = (x as f32 / width as f32, y as f32 / height as f32);
            let p = if (xf - 0.25).hypot(yf - 0.5) < 0.18 {
                [220, 40, 40]
            } else if (xf - 0.6).hypot(yf - 0.3) < 0.18 {
                [40, 200, 60]
            } else if (xf - 0.75).hypot(yf - 0.7) < 0.18 {
                [50, 60, 220]
            } else {
                [120, 120, 120]
            };
            img.set(x, y, p);
        }
    }
    img
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_reproductible_et_dans_l_intervalle() {
        let (mut a, mut b) = (Rng::new(7), Rng::new(7));
        for _ in 0..100 {
            let (x, y) = (a.uniform(), b.uniform());
            assert_eq!(x, y);
            assert!((0.0..1.0).contains(&x));
        }
    }

    #[test]
    fn densite_du_bruit_poivre_et_sel() {
        let img = GrayImage::filled(100, 100, 128);
        let bruite = add_salt_pepper(&img, 0.1, 42);
        let n = bruite.data.iter().filter(|&&v| v != 128).count();
        assert!((800..1200).contains(&n), "n = {n}");
    }

    #[test]
    fn scene_a_la_bonne_taille() {
        let s = scene(64, 48);
        assert_eq!((s.width, s.height, s.data.len()), (64, 48, 64 * 48));
    }
}
