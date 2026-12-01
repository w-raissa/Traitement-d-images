//! Types d'images de base et lecture/écriture des formats PGM et PPM.
//!
//! Chapitre 1 du cours : une image est une matrice de nombres.
//! Les formats PGM (niveaux de gris, 8 bits) et PPM (couleur RVB, 24 bits)
//! sont les formats sans compression utilisés pour les entrées/sorties.

use std::fmt;
use std::fs;
use std::path::Path;

// ---------------------------------------------------------------------------
// Erreurs
// ---------------------------------------------------------------------------

/// Erreurs possibles lors des lectures/écritures et des opérations binaires.
#[derive(Debug)]
pub enum ImgError {
    Io(std::io::Error),
    Format(String),
    Size(String),
}

impl fmt::Display for ImgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ImgError::Io(e) => write!(f, "erreur d'entrée/sortie : {e}"),
            ImgError::Format(s) => write!(f, "format invalide : {s}"),
            ImgError::Size(s) => write!(f, "dimensions incompatibles : {s}"),
        }
    }
}

impl std::error::Error for ImgError {}

impl From<std::io::Error> for ImgError {
    fn from(e: std::io::Error) -> Self {
        ImgError::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, ImgError>;

/// Vérifie que deux images ont les mêmes dimensions.
pub fn check_same_size(w1: usize, h1: usize, w2: usize, h2: usize) -> Result<()> {
    if w1 == w2 && h1 == h2 {
        Ok(())
    } else {
        Err(ImgError::Size(format!("{w1}x{h1} contre {w2}x{h2}")))
    }
}

// ---------------------------------------------------------------------------
// Lecture PNM générique
// ---------------------------------------------------------------------------

struct Pnm {
    channels: usize,
    width: usize,
    height: usize,
    samples: Vec<u8>,
}

fn next_token(bytes: &[u8], pos: &mut usize) -> Option<String> {
    loop {
        while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if *pos < bytes.len() && bytes[*pos] == b'#' {
            while *pos < bytes.len() && bytes[*pos] != b'\n' {
                *pos += 1;
            }
        } else {
            break;
        }
    }
    if *pos >= bytes.len() {
        return None;
    }
    let start = *pos;
    while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
    Some(String::from_utf8_lossy(&bytes[start..*pos]).into_owned())
}

fn parse_number(tok: Option<String>, what: &str) -> Result<usize> {
    tok.ok_or_else(|| ImgError::Format(format!("{what} manquant")))?
        .parse::<usize>()
        .map_err(|_| ImgError::Format(format!("{what} illisible")))
}

fn parse_pnm(bytes: &[u8]) -> Result<Pnm> {
    let mut pos = 0usize;
    let magic = next_token(bytes, &mut pos).ok_or_else(|| ImgError::Format("fichier vide".into()))?;
    let (channels, binary) = match magic.as_str() {
        "P2" => (1, false),
        "P5" => (1, true),
        "P3" => (3, false),
        "P6" => (3, true),
        other => return Err(ImgError::Format(format!("nombre magique inconnu : {other}"))),
    };
    let width = parse_number(next_token(bytes, &mut pos), "largeur")?;
    let height = parse_number(next_token(bytes, &mut pos), "hauteur")?;
    let maxval = parse_number(next_token(bytes, &mut pos), "valeur maximale")?;
    if maxval == 0 || maxval > 255 {
        return Err(ImgError::Format("seuls les fichiers 8 bits sont gérés".into()));
    }
    let n = width * height * channels;
    let mut samples = Vec::with_capacity(n);
    if binary {
        pos += 1; // un seul octet de séparation après la valeur maximale
        if bytes.len() < pos + n {
            return Err(ImgError::Format("données tronquées".into()));
        }
        samples.extend_from_slice(&bytes[pos..pos + n]);
    } else {
        for _ in 0..n {
            let v = parse_number(next_token(bytes, &mut pos), "échantillon")?;
            samples.push(v.min(maxval) as u8);
        }
    }
    if maxval != 255 {
        for s in samples.iter_mut() {
            *s = ((*s as usize) * 255 / maxval) as u8;
        }
    }
    Ok(Pnm { channels, width, height, samples })
}

// ---------------------------------------------------------------------------
// Image en niveaux de gris (8 bits)
// ---------------------------------------------------------------------------

/// Image en niveaux de gris : I(x,y) dans [0..255], 0 = noir, 255 = blanc.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrayImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl GrayImage {
    pub fn new(width: usize, height: usize) -> Self {
        Self { width, height, data: vec![0; width * height] }
    }

    pub fn filled(width: usize, height: usize, value: u8) -> Self {
        Self { width, height, data: vec![value; width * height] }
    }

    pub fn from_vec(width: usize, height: usize, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), width * height, "taille des données incohérente");
        Self { width, height, data }
    }

    pub fn from_fn(width: usize, height: usize, mut f: impl FnMut(usize, usize) -> u8) -> Self {
        let mut data = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                data.push(f(x, y));
            }
        }
        Self { width, height, data }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> u8 {
        self.data[y * self.width + x]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, v: u8) {
        self.data[y * self.width + x] = v;
    }

    /// Lecture avec coordonnées ramenées dans l'image (réplication des bords).
    #[inline]
    pub fn get_clamped(&self, x: isize, y: isize) -> u8 {
        let xc = x.clamp(0, self.width as isize - 1) as usize;
        let yc = y.clamp(0, self.height as isize - 1) as usize;
        self.get(xc, yc)
    }

    pub fn map(&self, f: impl Fn(u8) -> u8) -> GrayImage {
        GrayImage { width: self.width, height: self.height, data: self.data.iter().map(|&v| f(v)).collect() }
    }

    pub fn read_pgm<P: AsRef<Path>>(path: P) -> Result<GrayImage> {
        let bytes = fs::read(path)?;
        let pnm = parse_pnm(&bytes)?;
        if pnm.channels == 1 {
            Ok(GrayImage { width: pnm.width, height: pnm.height, data: pnm.samples })
        } else {
            // un PPM est converti en gris pour simplifier l'usage en ligne de commande
            Ok(RgbImage { width: pnm.width, height: pnm.height, data: pnm.samples }.to_gray())
        }
    }

    pub fn write_pgm<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let mut out = format!("P5\n{} {}\n255\n", self.width, self.height).into_bytes();
        out.extend_from_slice(&self.data);
        fs::write(path, out)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Image en virgule flottante (résultats intermédiaires : gradients, etc.)
// ---------------------------------------------------------------------------

/// Image de réels : sert aux résultats intermédiaires qui peuvent être
/// négatifs ou dépasser 255 (convolutions, gradients, Laplacien).
#[derive(Clone, Debug, PartialEq)]
pub struct FloatImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl FloatImage {
    pub fn new(width: usize, height: usize) -> Self {
        Self { width, height, data: vec![0.0; width * height] }
    }

    pub fn from_gray(img: &GrayImage) -> Self {
        Self { width: img.width, height: img.height, data: img.data.iter().map(|&v| v as f32).collect() }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, v: f32) {
        self.data[y * self.width + x] = v;
    }

    pub fn min_max(&self) -> (f32, f32) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in &self.data {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        (lo, hi)
    }

    /// Arrondit et tronque dans [0, 255].
    pub fn to_gray_clamped(&self) -> GrayImage {
        GrayImage {
            width: self.width,
            height: self.height,
            data: self.data.iter().map(|&v| v.round().clamp(0.0, 255.0) as u8).collect(),
        }
    }

    /// Valeur absolue puis troncature (pratique pour afficher un gradient).
    pub fn to_gray_abs(&self) -> GrayImage {
        GrayImage {
            width: self.width,
            height: self.height,
            data: self.data.iter().map(|&v| v.abs().round().clamp(0.0, 255.0) as u8).collect(),
        }
    }

    /// Étire linéairement [min, max] vers [0, 255] (pour la visualisation).
    pub fn to_gray_normalized(&self) -> GrayImage {
        let (lo, hi) = self.min_max();
        let range = hi - lo;
        GrayImage {
            width: self.width,
            height: self.height,
            data: self
                .data
                .iter()
                .map(|&v| if range > 0.0 { ((v - lo) / range * 255.0).round() as u8 } else { 0 })
                .collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// Image binaire
// ---------------------------------------------------------------------------

/// Image binaire : I(x,y) dans {0, 1}. Convention : 1 = objet, 0 = fond.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl BinaryImage {
    pub fn new(width: usize, height: usize) -> Self {
        Self { width, height, data: vec![0; width * height] }
    }

    pub fn from_fn(width: usize, height: usize, f: impl Fn(usize, usize) -> bool) -> Self {
        let mut data = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                data.push(f(x, y) as u8);
            }
        }
        Self { width, height, data }
    }

    /// Construit depuis un tableau de lignes de texte ('#' = objet, autre = fond).
    pub fn from_ascii(rows: &[&str]) -> Self {
        let height = rows.len();
        let width = rows.iter().map(|r| r.len()).max().unwrap_or(0);
        Self::from_fn(width, height, |x, y| rows[y].as_bytes().get(x) == Some(&b'#'))
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> bool {
        self.data[y * self.width + x] != 0
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, v: bool) {
        self.data[y * self.width + x] = v as u8;
    }

    /// Vrai si (x,y) est dans l'image et vaut 1 ; faux hors de l'image.
    #[inline]
    pub fn is_set(&self, x: isize, y: isize) -> bool {
        x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height && self.get(x as usize, y as usize)
    }

    pub fn count(&self) -> usize {
        self.data.iter().filter(|&&v| v != 0).count()
    }

    pub fn complement(&self) -> BinaryImage {
        BinaryImage { width: self.width, height: self.height, data: self.data.iter().map(|&v| 1 - v).collect() }
    }

    /// Passe en 0/255 pour sauvegarder ou afficher.
    pub fn to_gray(&self) -> GrayImage {
        GrayImage {
            width: self.width,
            height: self.height,
            data: self.data.iter().map(|&v| if v != 0 { 255 } else { 0 }).collect(),
        }
    }

    pub fn from_gray_nonzero(img: &GrayImage) -> BinaryImage {
        BinaryImage { width: img.width, height: img.height, data: img.data.iter().map(|&v| (v != 0) as u8).collect() }
    }
}

// ---------------------------------------------------------------------------
// Image d'étiquettes (composantes connexes, segmentation)
// ---------------------------------------------------------------------------

/// Image d'étiquettes : 0 = fond / non étiqueté, 1.. = numéro de région.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabelImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u32>,
}

impl LabelImage {
    pub fn new(width: usize, height: usize) -> Self {
        Self { width, height, data: vec![0; width * height] }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> u32 {
        self.data[y * self.width + x]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, v: u32) {
        self.data[y * self.width + x] = v;
    }

    pub fn max_label(&self) -> u32 {
        self.data.iter().copied().max().unwrap_or(0)
    }

    /// Image visualisable : chaque étiquette reçoit un gris distinct (0 reste noir).
    pub fn to_gray_palette(&self) -> GrayImage {
        GrayImage {
            width: self.width,
            height: self.height,
            data: self.data.iter().map(|&l| if l == 0 { 0 } else { ((l * 67) % 251 + 4) as u8 }).collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// Image couleur RVB
// ---------------------------------------------------------------------------

/// Image couleur dans l'espace RVB : trois plans I_R, I_G, I_B (données entrelacées).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: usize, height: usize) -> Self {
        Self { width, height, data: vec![0; width * height * 3] }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> [u8; 3] {
        let i = (y * self.width + x) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, p: [u8; 3]) {
        let i = (y * self.width + x) * 3;
        self.data[i..i + 3].copy_from_slice(&p);
    }

    /// Extrait un plan : 0 = rouge, 1 = vert, 2 = bleu.
    pub fn channel(&self, c: usize) -> GrayImage {
        assert!(c < 3);
        GrayImage {
            width: self.width,
            height: self.height,
            data: self.data.chunks_exact(3).map(|p| p[c]).collect(),
        }
    }

    pub fn from_channels(r: &GrayImage, g: &GrayImage, b: &GrayImage) -> Result<RgbImage> {
        check_same_size(r.width, r.height, g.width, g.height)?;
        check_same_size(r.width, r.height, b.width, b.height)?;
        let mut data = Vec::with_capacity(r.data.len() * 3);
        for i in 0..r.data.len() {
            data.extend_from_slice(&[r.data[i], g.data[i], b.data[i]]);
        }
        Ok(RgbImage { width: r.width, height: r.height, data })
    }

    /// Conversion couleur vers gris : Y = 0,299 R + 0,587 V + 0,114 B.
    pub fn to_gray(&self) -> GrayImage {
        GrayImage {
            width: self.width,
            height: self.height,
            data: self
                .data
                .chunks_exact(3)
                .map(|p| (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32).round() as u8)
                .collect(),
        }
    }

    pub fn read_ppm<P: AsRef<Path>>(path: P) -> Result<RgbImage> {
        let bytes = fs::read(path)?;
        let pnm = parse_pnm(&bytes)?;
        if pnm.channels == 3 {
            Ok(RgbImage { width: pnm.width, height: pnm.height, data: pnm.samples })
        } else {
            let mut data = Vec::with_capacity(pnm.samples.len() * 3);
            for &v in &pnm.samples {
                data.extend_from_slice(&[v, v, v]);
            }
            Ok(RgbImage { width: pnm.width, height: pnm.height, data })
        }
    }

    pub fn write_ppm<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let mut out = format!("P6\n{} {}\n255\n", self.width, self.height).into_bytes();
        out.extend_from_slice(&self.data);
        fs::write(path, out)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pgm_ascii_et_commentaires() {
        let txt = b"P2\n# commentaire\n3 2\n255\n0 10 20\n30 40 50\n";
        let pnm = parse_pnm(txt).unwrap();
        assert_eq!((pnm.width, pnm.height), (3, 2));
        assert_eq!(pnm.samples, vec![0, 10, 20, 30, 40, 50]);
    }

    #[test]
    fn aller_retour_pgm() {
        let img = GrayImage::from_fn(5, 4, |x, y| (x * 40 + y) as u8);
        let path = std::env::temp_dir().join("imgproc_test_roundtrip.pgm");
        img.write_pgm(&path).unwrap();
        assert_eq!(GrayImage::read_pgm(&path).unwrap(), img);
    }

    #[test]
    fn rvb_gris_et_plans() {
        let mut c = RgbImage::new(2, 1);
        c.set(0, 0, [255, 0, 0]);
        c.set(1, 0, [0, 0, 255]);
        assert_eq!(c.channel(0).data, vec![255, 0]);
        let rebuilt = RgbImage::from_channels(&c.channel(0), &c.channel(1), &c.channel(2)).unwrap();
        assert_eq!(rebuilt, c);
        assert_eq!(c.to_gray().data, vec![76, 29]);
    }
}
