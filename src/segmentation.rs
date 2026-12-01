//! Chapitre 6 : segmentation.
//!
//! Diviser l'image en morceaux qui correspondent aux objets. Trois familles :
//! - le seuillage (approche pixel) : global, multiple, automatique (Otsu), adaptatif ;
//! - le regroupement dans l'espace des intensités ou des couleurs : k-moyennes ;
//! - les approches régions : division-fusion (split-and-merge) et croissance de régions.

use crate::edges::sobel;
use crate::fundamentals::{dynamic_range, histogram, luminance};
use crate::image::{BinaryImage, GrayImage, LabelImage, RgbImage};
use std::collections::{HashMap, HashSet, VecDeque};

// ---------------------------------------------------------------------------
// Seuillage
// ---------------------------------------------------------------------------

/// Seuillage de base à 2 classes : g = 1 si f >= T, sinon 0.
pub fn threshold(img: &GrayImage, t: u8) -> BinaryImage {
    BinaryImage { width: img.width, height: img.height, data: img.data.iter().map(|&v| (v >= t) as u8).collect() }
}

/// Multi-seuils : n seuils (triés) séparent l'image en n+1 classes numérotées 0 à n.
/// Un pixel reçoit le nombre de seuils qu'il atteint ou dépasse.
pub fn multi_threshold(img: &GrayImage, thresholds: &[u8]) -> GrayImage {
    assert!(thresholds.windows(2).all(|w| w[0] <= w[1]), "seuils triés par ordre croissant");
    img.map(|v| thresholds.iter().filter(|&&t| v >= t).count() as u8)
}

/// Seuil = valeur moyenne des tons de gris.
pub fn threshold_mean(img: &GrayImage) -> u8 {
    luminance(img).round() as u8
}

/// Seuil = valeur à mi-chemin entre le ton maximum et le ton minimum.
pub fn threshold_midrange(img: &GrayImage) -> u8 {
    let (lo, hi) = dynamic_range(img);
    ((lo as u16 + hi as u16) / 2) as u8
}

/// Seuil qui « balance les deux sections de l'histogramme » : la médiane des pixels.
pub fn threshold_median(img: &GrayImage) -> u8 {
    let mut v = img.data.clone();
    v.sort_unstable();
    v.get(v.len() / 2).copied().unwrap_or(0)
}

/// Variance intra-classes pour un seuil T : sigma_w^2 = P1 sigma_1^2 + P2 sigma_2^2, où la
/// classe 1 regroupe les niveaux < T et la classe 2 les niveaux >= T. Chaque niveau
/// est pondéré par son nombre de pixels h(i). Renvoie None si une classe est vide.
pub fn within_class_variance(h: &[u32; 256], t: usize) -> Option<f64> {
    let stats = |range: std::ops::Range<usize>| {
        let n: f64 = range.clone().map(|i| h[i] as f64).sum();
        if n == 0.0 {
            return None;
        }
        let mean = range.clone().map(|i| i as f64 * h[i] as f64).sum::<f64>() / n;
        let var = range.map(|i| (i as f64 - mean).powi(2) * h[i] as f64).sum::<f64>() / n;
        Some((n, var))
    };
    let (n1, v1) = stats(0..t)?;
    let (n2, v2) = stats(t..256)?;
    let total = n1 + n2;
    Some((n1 / total) * v1 + (n2 / total) * v2)
}

/// Seuil d'Otsu à partir d'un histogramme : on balaie tous les seuils possibles et on
/// garde celui qui minimise la variance intra-classes.
pub fn otsu_from_histogram(h: &[u32; 256]) -> u8 {
    let mut best_t = 0usize;
    let mut best = f64::INFINITY;
    for t in 1..256 {
        if let Some(sw) = within_class_variance(h, t) {
            if sw < best {
                best = sw;
                best_t = t;
            }
        }
    }
    if best.is_finite() {
        best_t as u8
    } else {
        // image constante : aucun seuil ne sépare deux classes
        h.iter().position(|&c| c > 0).unwrap_or(0) as u8
    }
}

/// Seuil d'Otsu d'une image.
pub fn otsu_threshold(img: &GrayImage) -> u8 {
    otsu_from_histogram(&histogram(img))
}

/// Seuillage adaptatif par sous-images : l'image est découpée en tuiles ; une tuile dont
/// la variance est inférieure à `min_variance` n'a pas besoin d'être segmentée (elle est
/// mise à 0, fond) ; sinon elle est seuillée avec son propre seuil d'Otsu.
pub fn adaptive_threshold_tiles(img: &GrayImage, tile_w: usize, tile_h: usize, min_variance: f64) -> BinaryImage {
    assert!(tile_w > 0 && tile_h > 0);
    let mut out = BinaryImage::new(img.width, img.height);
    for ty in (0..img.height).step_by(tile_h) {
        for tx in (0..img.width).step_by(tile_w) {
            let (x1, y1) = ((tx + tile_w).min(img.width), (ty + tile_h).min(img.height));
            let mut h = [0u32; 256];
            let (mut sum, mut sum2, mut n) = (0.0f64, 0.0f64, 0.0f64);
            for y in ty..y1 {
                for x in tx..x1 {
                    let v = img.get(x, y);
                    h[v as usize] += 1;
                    sum += v as f64;
                    sum2 += (v as f64) * (v as f64);
                    n += 1.0;
                }
            }
            let var = sum2 / n - (sum / n).powi(2);
            if var < min_variance {
                continue;
            }
            let t = otsu_from_histogram(&h);
            for y in ty..y1 {
                for x in tx..x1 {
                    out.set(x, y, img.get(x, y) >= t);
                }
            }
        }
    }
    out
}

/// Seuillage local adaptatif : un seuil par pixel, égal à la moyenne du voisinage
/// (2r+1)x(2r+1) moins `c`. Corrige les problèmes d'éclairage non uniforme.
/// Calculé avec une image intégrale : coût constant par pixel, quelle que soit r.
pub fn adaptive_threshold_mean(img: &GrayImage, radius: usize, c: f64) -> BinaryImage {
    let (w, h) = (img.width, img.height);
    let mut integral = vec![0.0f64; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row = 0.0;
        for x in 0..w {
            row += img.get(x, y) as f64;
            integral[(y + 1) * (w + 1) + x + 1] = integral[y * (w + 1) + x + 1] + row;
        }
    }
    BinaryImage::from_fn(w, h, |x, y| {
        let (x0, y0) = (x.saturating_sub(radius), y.saturating_sub(radius));
        let (x1, y1) = ((x + radius + 1).min(w), (y + radius + 1).min(h));
        let sum = integral[y1 * (w + 1) + x1] - integral[y0 * (w + 1) + x1] - integral[y1 * (w + 1) + x0]
            + integral[y0 * (w + 1) + x0];
        let mean = sum / ((x1 - x0) * (y1 - y0)) as f64;
        img.get(x, y) as f64 > mean - c
    })
}

// ---------------------------------------------------------------------------
// k-moyennes
// ---------------------------------------------------------------------------

/// Résultat des k-moyennes : étiquette de chaque point, centres, nombre d'itérations.
#[derive(Clone, Debug)]
pub struct KMeans<const D: usize> {
    pub labels: Vec<usize>,
    pub centers: Vec<[f64; D]>,
    pub iterations: usize,
}

fn dist2<const D: usize>(a: &[f64; D], b: &[f64; D]) -> f64 {
    (0..D).map(|i| (a[i] - b[i]).powi(2)).sum()
}

/// Algorithme des k-moyennes sur des points de dimension D (D = 1 : intensité, D = 3 :
/// couleur RVB). Initialisation déterministe : le premier point, puis à chaque fois le
/// point le plus éloigné des centres déjà choisis. Ensuite on répète :
/// affecter chaque point au centre le plus proche, puis recalculer les centres ;
/// arrêt quand plus aucune affectation ne change.
pub fn kmeans<const D: usize>(points: &[[f64; D]], k: usize, max_iter: usize) -> KMeans<D> {
    assert!(k >= 1 && !points.is_empty());
    let mut centers: Vec<[f64; D]> = vec![points[0]];
    while centers.len() < k {
        let far = points
            .iter()
            .max_by(|a, b| {
                let da = centers.iter().map(|c| dist2(a, c)).fold(f64::INFINITY, f64::min);
                let db = centers.iter().map(|c| dist2(b, c)).fold(f64::INFINITY, f64::min);
                da.partial_cmp(&db).unwrap()
            })
            .unwrap();
        centers.push(*far);
    }
    let mut labels = vec![usize::MAX; points.len()];
    let mut iterations = 0;
    for _ in 0..max_iter {
        iterations += 1;
        let mut changed = false;
        for (i, p) in points.iter().enumerate() {
            let best = (0..k)
                .min_by(|&a, &b| dist2(p, &centers[a]).partial_cmp(&dist2(p, &centers[b])).unwrap())
                .unwrap();
            if labels[i] != best {
                labels[i] = best;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        let mut sums = vec![[0.0f64; D]; k];
        let mut counts = vec![0usize; k];
        for (p, &l) in points.iter().zip(&labels) {
            for d in 0..D {
                sums[l][d] += p[d];
            }
            counts[l] += 1;
        }
        for c in 0..k {
            if counts[c] > 0 {
                for d in 0..D {
                    centers[c][d] = sums[c][d] / counts[c] as f64;
                }
            }
        }
    }
    KMeans { labels, centers, iterations }
}

/// k-moyennes sur l'intensité : renvoie l'image où chaque pixel prend la valeur du
/// centre de son groupe, et le détail du résultat.
pub fn kmeans_gray(img: &GrayImage, k: usize, max_iter: usize) -> (GrayImage, KMeans<1>) {
    let pts: Vec<[f64; 1]> = img.data.iter().map(|&v| [v as f64]).collect();
    let km = kmeans(&pts, k, max_iter);
    let out = GrayImage {
        width: img.width,
        height: img.height,
        data: km.labels.iter().map(|&l| km.centers[l][0].round() as u8).collect(),
    };
    (out, km)
}

/// k-moyennes sur la couleur (espace RVB).
pub fn kmeans_color(img: &RgbImage, k: usize, max_iter: usize) -> (RgbImage, KMeans<3>) {
    let pts: Vec<[f64; 3]> = img.data.chunks_exact(3).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
    let km = kmeans(&pts, k, max_iter);
    let mut out = RgbImage::new(img.width, img.height);
    for (i, &l) in km.labels.iter().enumerate() {
        let c = km.centers[l];
        out.data[i * 3..i * 3 + 3].copy_from_slice(&[c[0].round() as u8, c[1].round() as u8, c[2].round() as u8]);
    }
    (out, km)
}

// ---------------------------------------------------------------------------
// Division-fusion (split-and-merge)
// ---------------------------------------------------------------------------

/// Prédicat d'homogénéité d'un bloc ou d'une région.
#[derive(Clone, Copy, Debug)]
pub enum Homogeneity {
    /// max - min <= seuil
    Range(f64),
    /// variance <= seuil
    Variance(f64),
}

#[derive(Clone, Copy, Debug)]
struct Stats {
    n: f64,
    sum: f64,
    sum2: f64,
    min: f64,
    max: f64,
}

impl Stats {
    fn of_block(img: &GrayImage, x: usize, y: usize, w: usize, h: usize) -> Stats {
        let mut s = Stats { n: 0.0, sum: 0.0, sum2: 0.0, min: f64::INFINITY, max: f64::NEG_INFINITY };
        for yy in y..y + h {
            for xx in x..x + w {
                let v = img.get(xx, yy) as f64;
                s.n += 1.0;
                s.sum += v;
                s.sum2 += v * v;
                s.min = s.min.min(v);
                s.max = s.max.max(v);
            }
        }
        s
    }

    fn merged(a: &Stats, b: &Stats) -> Stats {
        Stats { n: a.n + b.n, sum: a.sum + b.sum, sum2: a.sum2 + b.sum2, min: a.min.min(b.min), max: a.max.max(b.max) }
    }

    fn homogeneous(&self, p: Homogeneity) -> bool {
        match p {
            Homogeneity::Range(t) => self.max - self.min <= t,
            Homogeneity::Variance(t) => (self.sum2 / self.n - (self.sum / self.n).powi(2)) <= t,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Block {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

/// Étape de division : on subdivise récursivement en 4 tout bloc non homogène
/// (quadtree). Un bloc de côté <= `min_size` n'est plus divisé.
fn split_blocks(img: &GrayImage, pred: Homogeneity, min_size: usize) -> Vec<Block> {
    let mut leaves = Vec::new();
    let mut stack = vec![Block { x: 0, y: 0, w: img.width, h: img.height }];
    while let Some(b) = stack.pop() {
        let small = b.w <= min_size.max(1) && b.h <= min_size.max(1);
        if small || Stats::of_block(img, b.x, b.y, b.w, b.h).homogeneous(pred) {
            leaves.push(b);
            continue;
        }
        let xs: Vec<(usize, usize)> =
            if b.w > 1 { vec![(b.x, b.w / 2), (b.x + b.w / 2, b.w - b.w / 2)] } else { vec![(b.x, b.w)] };
        let ys: Vec<(usize, usize)> =
            if b.h > 1 { vec![(b.y, b.h / 2), (b.y + b.h / 2, b.h - b.h / 2)] } else { vec![(b.y, b.h)] };
        for &(y, h) in ys.iter().rev() {
            for &(x, w) in xs.iter().rev() {
                stack.push(Block { x, y, w, h });
            }
        }
    }
    leaves
}

fn find(parent: &mut Vec<usize>, mut a: usize) -> usize {
    while parent[a] != a {
        parent[a] = parent[parent[a]];
        a = parent[a];
    }
    a
}

/// Division-fusion. Division : quadtree selon le prédicat. Fusion : on regroupe les blocs
/// adjacents dont la réunion reste homogène. Renvoie l'image des régions (étiquettes 1..n).
/// L'ordre de fusion suit l'ordre de balayage, donc le résultat dépend de cet ordre.
pub fn split_and_merge(img: &GrayImage, pred: Homogeneity, min_size: usize) -> LabelImage {
    let leaves = split_blocks(img, pred, min_size);
    // Carte pixel -> bloc, pour trouver les blocs voisins sans comparer toutes les paires.
    let mut owner = vec![0usize; img.width * img.height];
    for (i, b) in leaves.iter().enumerate() {
        for y in b.y..b.y + b.h {
            for x in b.x..b.x + b.w {
                owner[y * img.width + x] = i;
            }
        }
    }
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut seen = HashSet::new();
    for y in 0..img.height {
        for x in 0..img.width {
            let a = owner[y * img.width + x];
            for (nx, ny) in [(x + 1, y), (x, y + 1)] {
                if nx < img.width && ny < img.height {
                    let b = owner[ny * img.width + nx];
                    if a != b && seen.insert((a.min(b), a.max(b))) {
                        pairs.push((a.min(b), a.max(b)));
                    }
                }
            }
        }
    }
    let mut parent: Vec<usize> = (0..leaves.len()).collect();
    let mut stats: Vec<Stats> = leaves.iter().map(|b| Stats::of_block(img, b.x, b.y, b.w, b.h)).collect();
    for (a, b) in pairs {
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        if ra == rb {
            continue;
        }
        let m = Stats::merged(&stats[ra], &stats[rb]);
        if m.homogeneous(pred) {
            parent[rb] = ra;
            stats[ra] = m;
        }
    }
    let mut ids: HashMap<usize, u32> = HashMap::new();
    let mut out = LabelImage::new(img.width, img.height);
    for y in 0..img.height {
        for x in 0..img.width {
            let r = find(&mut parent, owner[y * img.width + x]);
            let next = ids.len() as u32 + 1;
            out.set(x, y, *ids.entry(r).or_insert(next));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Croissance de régions
// ---------------------------------------------------------------------------

/// Croissance de régions à partir de germes. Chaque région grandit en absorbant les pixels
/// voisins (connexité 4) dont le niveau de gris diffère de la moyenne COURANTE de la
/// région d'au plus `tolerance` (prédicat dynamique). Les germes sont traités dans
/// l'ordre ; un pixel déjà pris par une région n'est pas repris. Les pixels jamais
/// atteints gardent l'étiquette 0.
pub fn region_growing(img: &GrayImage, seeds: &[(usize, usize)], tolerance: f64) -> LabelImage {
    let mut out = LabelImage::new(img.width, img.height);
    let mut label = 0u32;
    for &(sx, sy) in seeds {
        if out.get(sx, sy) != 0 {
            continue;
        }
        label += 1;
        out.set(sx, sy, label);
        let mut sum = img.get(sx, sy) as f64;
        let mut count = 1.0;
        let mut queue = VecDeque::from([(sx, sy)]);
        while let Some((x, y)) = queue.pop_front() {
            for &(dx, dy) in &[(0isize, -1isize), (-1, 0), (1, 0), (0, 1)] {
                let (nx, ny) = (x as isize + dx, y as isize + dy);
                if nx < 0 || ny < 0 || nx >= img.width as isize || ny >= img.height as isize {
                    continue;
                }
                let (nx, ny) = (nx as usize, ny as usize);
                if out.get(nx, ny) != 0 {
                    continue;
                }
                let v = img.get(nx, ny) as f64;
                if (v - sum / count).abs() <= tolerance {
                    out.set(nx, ny, label);
                    sum += v;
                    count += 1.0;
                    queue.push_back((nx, ny));
                }
            }
        }
    }
    out
}

/// Choix automatique de germes en évitant les zones de fort contraste : on prend les
/// pixels de plus faible gradient (Sobel), en imposant une distance D8 minimale entre
/// deux germes pour qu'ils ne tombent pas tous dans la même zone.
pub fn auto_seeds(img: &GrayImage, n: usize, min_dist: usize) -> Vec<(usize, usize)> {
    let mag = sobel(img).magnitude();
    let mut idx: Vec<usize> = (0..mag.data.len()).collect();
    idx.sort_by(|&a, &b| mag.data[a].partial_cmp(&mag.data[b]).unwrap().then(a.cmp(&b)));
    let mut seeds: Vec<(usize, usize)> = Vec::new();
    for i in idx {
        if seeds.len() >= n {
            break;
        }
        let p = (i % img.width, i / img.width);
        if seeds.iter().all(|&s| crate::binary::d8(s, p) >= min_dist) {
            seeds.push(p);
        }
    }
    seeds
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deux_zones() -> GrayImage {
        GrayImage::from_fn(16, 16, |x, _| if x < 8 { 40 } else { 200 })
    }

    #[test]
    fn seuillage_simple_et_multiple() {
        let img = GrayImage::from_vec(5, 1, vec![0, 99, 100, 150, 255]);
        assert_eq!(threshold(&img, 100).data, vec![0, 0, 1, 1, 1]);
        assert_eq!(multi_threshold(&img, &[100, 200]).data, vec![0, 0, 1, 1, 2]);
    }

    #[test]
    fn seuils_simples() {
        let img = GrayImage::from_vec(4, 1, vec![10, 10, 90, 250]);
        assert_eq!(threshold_mean(&img), 90);
        assert_eq!(threshold_midrange(&img), 130);
        assert_eq!(threshold_median(&img), 90);
    }

    #[test]
    fn otsu_separe_deux_modes() {
        let img = GrayImage::from_fn(20, 20, |x, y| if (x + y) % 3 == 0 { 70 + (x % 5) as u8 } else { 180 + (y % 7) as u8 });
        let t = otsu_threshold(&img);
        assert!((75..=180).contains(&t), "t = {t}");
        let b = threshold(&img, t);
        for y in 0..20 {
            for x in 0..20 {
                assert_eq!(b.get(x, y), (x + y) % 3 != 0);
            }
        }
    }

    #[test]
    fn otsu_image_constante() {
        assert_eq!(otsu_threshold(&GrayImage::filled(4, 4, 90)), 90);
    }

    #[test]
    fn adaptatif_gere_un_eclairage_non_uniforme() {
        // Texte sombre sur fond dont l'éclairage varie de 100 à 230 : un seuil global échoue.
        let img = GrayImage::from_fn(64, 32, |x, y| {
            let fond = 100.0 + 130.0 * x as f32 / 63.0;
            let encre = (x / 4 + y / 4) % 2 == 0 && y >= 8 && y < 24;
            if encre { (fond - 60.0) as u8 } else { fond as u8 }
        });
        let local = adaptive_threshold_mean(&img, 8, 10.0);
        let attendu = |x: usize, y: usize| !((x / 4 + y / 4) % 2 == 0 && (8..24).contains(&y));
        let bons = (0..32).flat_map(|y| (0..64).map(move |x| (x, y))).filter(|&(x, y)| local.get(x, y) == attendu(x, y)).count();
        assert!(bons as f64 / 2048.0 > 0.9, "bons = {bons}");
    }

    #[test]
    fn adaptatif_par_tuiles_ignore_les_zones_plates() {
        let mut img = GrayImage::filled(32, 32, 50);
        for y in 8..24 {
            for x in 8..24 {
                img.set(x, y, if x < 16 { 30 } else { 220 });
            }
        }
        let b = adaptive_threshold_tiles(&img, 16, 16, 100.0);
        assert!(!b.get(0, 0) && !b.get(31, 31)); // tuiles plates : non traitées
        assert!(!b.get(10, 10) && b.get(20, 20)); // tuile contrastée : seuil d'Otsu local
    }

    #[test]
    fn kmeans_gray_trouve_trois_groupes() {
        let img = GrayImage::from_fn(30, 3, |x, _| match x / 10 { 0 => 10, 1 => 120, _ => 240 });
        let (seg, km) = kmeans_gray(&img, 3, 50);
        assert_eq!(seg, img);
        let mut c: Vec<f64> = km.centers.iter().map(|c| c[0]).collect();
        c.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(c, vec![10.0, 120.0, 240.0]);
        assert!(km.iterations <= 5);
    }

    #[test]
    fn kmeans_couleur() {
        let mut img = RgbImage::new(4, 1);
        img.set(0, 0, [250, 10, 10]);
        img.set(1, 0, [255, 0, 0]);
        img.set(2, 0, [0, 10, 250]);
        img.set(3, 0, [10, 0, 255]);
        let (out, km) = kmeans_color(&img, 2, 20);
        assert_eq!(km.labels[0], km.labels[1]);
        assert_ne!(km.labels[1], km.labels[2]);
        assert_eq!(out.get(0, 0), out.get(1, 0));
    }

    #[test]
    fn division_fusion_retrouve_deux_regions() {
        let reg = split_and_merge(&deux_zones(), Homogeneity::Range(10.0), 1);
        assert_eq!(reg.max_label(), 2);
        assert_eq!(reg.get(0, 0), reg.get(7, 15));
        assert_ne!(reg.get(7, 0), reg.get(8, 0));
        let reg2 = split_and_merge(&deux_zones(), Homogeneity::Variance(5.0), 1);
        assert_eq!(reg2.max_label(), 2);
    }

    #[test]
    fn division_fusion_dimensions_quelconques() {
        let img = GrayImage::from_fn(13, 7, |x, y| if x + y < 9 { 20 } else { 230 });
        let reg = split_and_merge(&img, Homogeneity::Range(5.0), 1);
        assert_eq!(reg.max_label(), 2);
        assert!(reg.data.iter().all(|&l| l > 0));
    }

    #[test]
    fn croissance_de_regions() {
        let img = deux_zones();
        let reg = region_growing(&img, &[(2, 2), (12, 5)], 10.0);
        assert_eq!(reg.max_label(), 2);
        assert!((0..16).all(|y| (0..8).all(|x| reg.get(x, y) == 1)));
        assert!((0..16).all(|y| (8..16).all(|x| reg.get(x, y) == 2)));
        // Un seul germe : l'autre zone reste non étiquetée.
        let seule = region_growing(&img, &[(2, 2)], 10.0);
        assert_eq!(seule.get(12, 5), 0);
    }

    #[test]
    fn germes_automatiques_evitent_les_contours() {
        let img = deux_zones();
        let seeds = auto_seeds(&img, 2, 8);
        assert_eq!(seeds.len(), 2);
        assert!(seeds.iter().all(|&(x, _)| x != 7 && x != 8));
        let reg = region_growing(&img, &seeds, 10.0);
        assert_eq!(reg.max_label(), 2);
    }
}
