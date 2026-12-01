//! Chapitre 4 : transformée de Fourier et filtrage dans le domaine fréquentiel.
//!
//! La FFT (Fast Fourier Transform) est écrite ici de zéro (algorithme de
//! Cooley-Tukey itératif, taille en puissance de 2). Le pré-traitement du cours
//! est respecté : on complète l'image avec des zéros pour que ses dimensions
//! soient des puissances de 2.

use crate::image::{FloatImage, GrayImage};
use std::f64::consts::PI;
use std::ops::{Add, Mul, Sub};

// ---------------------------------------------------------------------------
// Nombres complexes
// ---------------------------------------------------------------------------

/// Nombre complexe z = re + i im.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub const ZERO: Complex = Complex { re: 0.0, im: 0.0 };

    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    pub fn from_polar(r: f64, theta: f64) -> Self {
        Self { re: r * theta.cos(), im: r * theta.sin() }
    }

    /// Norme |z| = racine(Reel^2 + Imag^2).
    pub fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }

    pub fn scale(self, k: f64) -> Self {
        Self { re: self.re * k, im: self.im * k }
    }
}

impl Add for Complex {
    type Output = Complex;
    fn add(self, o: Complex) -> Complex {
        Complex::new(self.re + o.re, self.im + o.im)
    }
}

impl Sub for Complex {
    type Output = Complex;
    fn sub(self, o: Complex) -> Complex {
        Complex::new(self.re - o.re, self.im - o.im)
    }
}

impl Mul for Complex {
    type Output = Complex;
    fn mul(self, o: Complex) -> Complex {
        Complex::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
}

// ---------------------------------------------------------------------------
// FFT 1D et 2D
// ---------------------------------------------------------------------------

/// Plus petite puissance de 2 supérieure ou égale à n.
pub fn next_pow2(n: usize) -> usize {
    n.max(1).next_power_of_two()
}

/// FFT 1D en place (taille = puissance de 2). `inverse = true` calcule la FFT
/// inverse, avec division par n.
pub fn fft_1d(a: &mut [Complex], inverse: bool) {
    let n = a.len();
    assert!(n.is_power_of_two(), "la taille doit être une puissance de 2");
    // 1. permutation par inversion de bits
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    // 2. papillons de taille 2, 4, 8, ...
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2;
    while len <= n {
        let step = sign * 2.0 * PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let w = Complex::from_polar(1.0, step * k as f64);
                let u = a[start + k];
                let v = a[start + k + len / 2] * w;
                a[start + k] = u + v;
                a[start + k + len / 2] = u - v;
            }
        }
        len <<= 1;
    }
    if inverse {
        for x in a.iter_mut() {
            *x = x.scale(1.0 / n as f64);
        }
    }
}

/// Image complexe (partie réelle + partie imaginaire pour chaque pixel).
#[derive(Clone, Debug)]
pub struct ComplexImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<Complex>,
}

impl ComplexImage {
    pub fn new(width: usize, height: usize) -> Self {
        Self { width, height, data: vec![Complex::ZERO; width * height] }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> Complex {
        self.data[y * self.width + x]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, v: Complex) {
        self.data[y * self.width + x] = v;
    }

    /// Image de la partie réelle.
    pub fn real(&self) -> FloatImage {
        FloatImage { width: self.width, height: self.height, data: self.data.iter().map(|c| c.re as f32).collect() }
    }

    /// Image de la partie imaginaire.
    pub fn imag(&self) -> FloatImage {
        FloatImage { width: self.width, height: self.height, data: self.data.iter().map(|c| c.im as f32).collect() }
    }

    /// Image de la norme |F(u,v)|.
    pub fn magnitude(&self) -> FloatImage {
        FloatImage { width: self.width, height: self.height, data: self.data.iter().map(|c| c.norm() as f32).collect() }
    }
}

/// Pré-traitement : agrandit l'image à des dimensions en puissance de 2 en
/// remplissant avec des zéros (en bas et à droite), puis la convertit en complexes.
pub fn to_complex_padded(img: &GrayImage) -> ComplexImage {
    let (w, h) = (next_pow2(img.width), next_pow2(img.height));
    let mut out = ComplexImage::new(w, h);
    for y in 0..img.height {
        for x in 0..img.width {
            out.set(x, y, Complex::new(img.get(x, y) as f64, 0.0));
        }
    }
    out
}

/// FFT 2D : FFT de chaque ligne, puis de chaque colonne.
pub fn fft_2d(img: &ComplexImage, inverse: bool) -> ComplexImage {
    let mut out = img.clone();
    for y in 0..out.height {
        let row = &mut out.data[y * out.width..(y + 1) * out.width];
        fft_1d(row, inverse);
    }
    let mut col = vec![Complex::ZERO; out.height];
    for x in 0..out.width {
        for y in 0..out.height {
            col[y] = out.get(x, y);
        }
        fft_1d(&mut col, inverse);
        for y in 0..out.height {
            out.set(x, y, col[y]);
        }
    }
    out
}

/// Inversion des quadrants : amène la fréquence zéro (composante continue =
/// moyenne de l'image) au centre. Appliquée deux fois, elle redonne l'original.
pub fn fftshift(img: &ComplexImage) -> ComplexImage {
    let (w, h) = (img.width, img.height);
    let mut out = ComplexImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            out.set((x + w / 2) % w, (y + h / 2) % h, img.get(x, y));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Visualisation du spectre
// ---------------------------------------------------------------------------

/// Spectre de Fourier |F(u,v)| d'une image déjà centrée, mis à l'échelle 0..255.
/// Presque tout est noir (le centre écrase le reste).
pub fn magnitude_image(shifted: &ComplexImage) -> GrayImage {
    shifted.magnitude().to_gray_normalized()
}

/// Spectre rehaussé log(1 + |F(u,v)|), mis à l'échelle 0..255 : bien plus lisible.
pub fn log_spectrum_image(shifted: &ComplexImage) -> GrayImage {
    let mut f = shifted.magnitude();
    for v in f.data.iter_mut() {
        *v = (1.0 + *v).ln();
    }
    f.to_gray_normalized()
}

/// Spectre d'une image : pré-traitement, FFT, centrage, puis spectre rehaussé.
pub fn spectrum(img: &GrayImage) -> GrayImage {
    log_spectrum_image(&fftshift(&fft_2d(&to_complex_padded(img), false)))
}

// ---------------------------------------------------------------------------
// Filtrage dans le domaine fréquentiel
// ---------------------------------------------------------------------------

/// Masque de fréquences : reçoit (du, dv), le décalage par rapport au centre du
/// spectre, et renvoie un coefficient entre 0 et 1.
pub type Mask<'a> = &'a dyn Fn(f64, f64) -> f64;

/// Filtre passe-bas idéal : garde les fréquences à distance <= d0 du centre.
pub fn ideal_lowpass(d0: f64) -> impl Fn(f64, f64) -> f64 {
    move |du, dv| if du.hypot(dv) <= d0 { 1.0 } else { 0.0 }
}

/// Filtre passe-haut idéal : met à zéro les fréquences proches du centre.
pub fn ideal_highpass(d0: f64) -> impl Fn(f64, f64) -> f64 {
    move |du, dv| if du.hypot(dv) <= d0 { 0.0 } else { 1.0 }
}

/// Filtre passe-bas gaussien : pas de coupure brutale, donc pas d'anneaux.
pub fn gaussian_lowpass(d0: f64) -> impl Fn(f64, f64) -> f64 {
    move |du, dv| (-(du * du + dv * dv) / (2.0 * d0 * d0)).exp()
}

/// Filtre coupe-bande ponctuel (notch) : annule des disques de rayon `radius`
/// autour des fréquences parasites `centers` (relatives au centre du spectre) et
/// de leurs symétriques, utile contre le bruit périodique.
pub fn notch(centers: Vec<(f64, f64)>, radius: f64) -> impl Fn(f64, f64) -> f64 {
    move |du, dv| {
        for &(cu, cv) in &centers {
            if (du - cu).hypot(dv - cv) <= radius || (du + cu).hypot(dv + cv) <= radius {
                return 0.0;
            }
        }
        1.0
    }
}

/// Chaîne complète : image -> pré-traitement -> FFT -> centrage -> multiplication
/// par le masque -> décentrage -> FFT inverse -> recadrage.
/// Le résultat est un réel, éventuellement négatif (cas du passe-haut).
pub fn filter_frequency(img: &GrayImage, mask: Mask) -> FloatImage {
    let spectrum = fftshift(&fft_2d(&to_complex_padded(img), false));
    let (cw, ch) = ((spectrum.width / 2) as f64, (spectrum.height / 2) as f64);
    let mut filtered = spectrum.clone();
    for v in 0..filtered.height {
        for u in 0..filtered.width {
            let m = mask(u as f64 - cw, v as f64 - ch);
            filtered.set(u, v, spectrum.get(u, v).scale(m));
        }
    }
    let back = fft_2d(&fftshift(&filtered), true);
    let mut out = FloatImage::new(img.width, img.height);
    for y in 0..img.height {
        for x in 0..img.width {
            out.set(x, y, back.get(x, y).re as f32);
        }
    }
    out
}

/// Passe-bas par FFT : image lissée (hautes fréquences effacées).
pub fn lowpass(img: &GrayImage, d0: f64) -> GrayImage {
    filter_frequency(img, &ideal_lowpass(d0)).to_gray_clamped()
}

/// Passe-haut par FFT : il ne reste que les contours. Résultat en réels (valeurs
/// négatives possibles car la moyenne est supprimée).
pub fn highpass(img: &GrayImage, d0: f64) -> FloatImage {
    filter_frequency(img, &ideal_highpass(d0))
}

/// Rehaussement de contraste : image originale + gain x image passe-haut.
/// (L'addition marche aussi bien dans le domaine spatial que fréquentiel.)
pub fn enhance_with_highpass(img: &GrayImage, d0: f64, gain: f32) -> GrayImage {
    let hp = highpass(img, d0);
    GrayImage::from_fn(img.width, img.height, |x, y| {
        (img.get(x, y) as f32 + gain * hp.get(x, y)).round().clamp(0.0, 255.0) as u8
    })
}

/// Rayon (en pixels du spectre centré) du plus petit cercle contenant la
/// fraction `fraction` (par exemple 0,95) de l'énergie sum |F|^2 de l'image.
/// C'est le « pourcentage de l'information dans les cercles » des diapos 20 et 21.
pub fn energy_radius(img: &GrayImage, fraction: f64) -> f64 {
    let spectrum = fftshift(&fft_2d(&to_complex_padded(img), false));
    let (cw, ch) = ((spectrum.width / 2) as f64, (spectrum.height / 2) as f64);
    let mut energy: Vec<(f64, f64)> = Vec::with_capacity(spectrum.data.len());
    for v in 0..spectrum.height {
        for u in 0..spectrum.width {
            let d = (u as f64 - cw).hypot(v as f64 - ch);
            let c = spectrum.get(u, v).norm();
            energy.push((d, c * c));
        }
    }
    let total: f64 = energy.iter().map(|e| e.1).sum();
    energy.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut acc = 0.0;
    for (d, e) in energy {
        acc += e;
        if acc >= fraction * total {
            return d;
        }
    }
    0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn proche(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn fft_1d_signal_constant_et_impulsion() {
        let mut c = vec![Complex::new(3.0, 0.0); 8];
        fft_1d(&mut c, false);
        assert!(proche(c[0].re, 24.0));
        assert!(c[1..].iter().all(|z| z.norm() < 1e-9));

        let mut d = vec![Complex::ZERO; 8];
        d[0] = Complex::new(1.0, 0.0);
        fft_1d(&mut d, false);
        assert!(d.iter().all(|z| proche(z.norm(), 1.0)));
    }

    #[test]
    fn fft_1d_aller_retour() {
        let orig: Vec<Complex> = (0..16).map(|i| Complex::new((i * i % 7) as f64, 0.0)).collect();
        let mut v = orig.clone();
        fft_1d(&mut v, false);
        fft_1d(&mut v, true);
        for (a, b) in v.iter().zip(&orig) {
            assert!((a.re - b.re).abs() < 1e-9 && a.im.abs() < 1e-9);
        }
    }

    #[test]
    fn fft_1d_un_sinus_donne_deux_pics() {
        let n = 32;
        let mut s: Vec<Complex> =
            (0..n).map(|i| Complex::new((2.0 * PI * 4.0 * i as f64 / n as f64).cos(), 0.0)).collect();
        fft_1d(&mut s, false);
        for (k, z) in s.iter().enumerate() {
            let attendu = if k == 4 || k == n - 4 { n as f64 / 2.0 } else { 0.0 };
            assert!((z.norm() - attendu).abs() < 1e-8, "k={k}");
        }
    }

    #[test]
    fn composante_continue_egale_somme_des_pixels() {
        let img = GrayImage::from_fn(8, 8, |x, y| (x * 9 + y * 5) as u8);
        let f = fft_2d(&to_complex_padded(&img), false);
        let somme: f64 = img.data.iter().map(|&v| v as f64).sum();
        assert!(proche(f.get(0, 0).re, somme));
        let s = fftshift(&f);
        assert!(proche(s.get(4, 4).re, somme)); // le centre du spectre centré
    }

    #[test]
    fn fft_2d_aller_retour_et_padding() {
        let img = GrayImage::from_fn(6, 5, |x, y| (x * 40 + y * 3) as u8);
        let padded = to_complex_padded(&img);
        assert_eq!((padded.width, padded.height), (8, 8));
        let back = fft_2d(&fft_2d(&padded, false), true);
        for y in 0..5 {
            for x in 0..6 {
                assert!((back.get(x, y).re - img.get(x, y) as f64).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn fftshift_deux_fois_redonne_l_original() {
        let mut c = ComplexImage::new(4, 4);
        for i in 0..16 {
            c.data[i] = Complex::new(i as f64, 0.0);
        }
        let back = fftshift(&fftshift(&c));
        assert!(back.data.iter().zip(&c.data).all(|(a, b)| a == b));
    }

    #[test]
    fn masque_tout_a_un_ne_change_rien() {
        let img = GrayImage::from_fn(8, 8, |x, y| ((x * 31 + y * 17) % 256) as u8);
        let out = filter_frequency(&img, &|_, _| 1.0).to_gray_clamped();
        assert_eq!(out, img);
    }

    #[test]
    fn passe_bas_conserve_la_moyenne_et_passe_haut_la_supprime() {
        let img = GrayImage::from_fn(16, 16, |x, y| if (x / 4 + y / 4) % 2 == 0 { 40 } else { 200 });
        let moy: f64 = img.data.iter().map(|&v| v as f64).sum::<f64>() / 256.0;
        let lp = filter_frequency(&img, &ideal_lowpass(3.0));
        let moy_lp: f64 = lp.data.iter().map(|&v| v as f64).sum::<f64>() / 256.0;
        assert!((moy - moy_lp).abs() < 1e-3);
        let hp = highpass(&img, 1.0);
        let moy_hp: f64 = hp.data.iter().map(|&v| v as f64).sum::<f64>() / 256.0;
        assert!(moy_hp.abs() < 1e-3);
    }

    #[test]
    fn notch_supprime_un_motif_periodique() {
        // Image constante + rayures verticales de fréquence 4 (période 16 sur 64 pixels).
        let img = GrayImage::from_fn(64, 64, |x, _| (128.0 + 60.0 * (2.0 * PI * 4.0 * x as f64 / 64.0).cos()) as u8);
        let out = filter_frequency(&img, &notch(vec![(4.0, 0.0)], 1.5)).to_gray_clamped();
        let (mn, mx) = crate::fundamentals::dynamic_range(&out);
        assert!(mx - mn <= 3, "les rayures doivent avoir disparu ({mn}..{mx})");
    }

    #[test]
    fn rayon_d_energie_croit_avec_la_fraction() {
        let img = GrayImage::from_fn(32, 32, |x, y| ((x * 7 + y * 3) % 200) as u8);
        assert!(energy_radius(&img, 0.9) <= energy_radius(&img, 0.999));
    }
}
