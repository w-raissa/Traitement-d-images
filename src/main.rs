//! Interface en ligne de commande : applique une opération du cours à une image PGM.
//!
//! Exemples :
//!   imgproc demo out/                       génère une scène de test et tous les résultats
//!   imgproc info photo.pgm                  statistiques de base
//!   imgproc sobel photo.pgm contours.pgm
//!   imgproc gaussian photo.pgm flou.pgm 5 1.2

use imgproc::binary::{self, Connectivity, StructuringElement};
use imgproc::convolution::{self, Border};
use imgproc::edges;
use imgproc::fourier;
use imgproc::fundamentals as fu;
use imgproc::image::{BinaryImage, GrayImage};
use imgproc::interpolation::{resize, Interpolation};
use imgproc::point_ops as po;
use imgproc::segmentation::{self as seg, Homogeneity};
use imgproc::synth;
use std::path::Path;
use std::process::exit;

const USAGE: &str = "\
Usage : imgproc <commande> <entrée.pgm> <sortie.pgm> [paramètres]
        imgproc info <entrée.pgm>
        imgproc demo <dossier>

Chapitre 1-2 : stretch | stretch-sat smin smax | gamma g | negative | equalize | equalize-local r
               quantize bits | resize w h (nearest|bilinear|bicubic) | profile y
Chapitre 3   : mean taille | gaussian taille sigma | median taille | min taille | max taille
Chapitre 4   : spectrum | lowpass d0 | highpass d0 | enhance d0 gain
Chapitre 5   : sobel | prewitt | roberts | laplacian | zerocross seuil | canny sigma bas haut
               hough n_droites   (écrit l'espace de Hough)
Chapitre 6   : threshold t | otsu | adaptive rayon c | tiles largeur hauteur variance
               kmeans k | splitmerge seuil | grow tolérance n_germes
Chapitre 7   : erode | dilate | open | close | boundary | label | clean aire | fill
               (les opérations binaires seuillent d'abord l'image avec Otsu)";

fn fail(msg: &str) -> ! {
    eprintln!("erreur : {msg}\n\n{USAGE}");
    exit(2);
}

fn param<T: std::str::FromStr>(args: &[String], i: usize, default: T) -> T {
    match args.get(i) {
        None => default,
        Some(s) => s.parse().unwrap_or_else(|_| fail(&format!("paramètre illisible : {s}"))),
    }
}

fn to_binary(img: &GrayImage) -> BinaryImage {
    // Une image déjà binaire (0/255) est conservée ; sinon on seuille avec Otsu.
    if img.data.iter().all(|&v| v == 0 || v == 255) {
        BinaryImage::from_gray_nonzero(img)
    } else {
        seg::threshold(img, seg::otsu_threshold(img))
    }
}

fn run(cmd: &str, img: &GrayImage, a: &[String]) -> GrayImage {
    let b = Border::Replicate;
    match cmd {
        // --- chapitres 1 et 2
        "stretch" => po::linear_stretch(img),
        "stretch-sat" => po::linear_stretch_saturated(img, param(a, 0, 50), param(a, 1, 200)),
        "gamma" => po::gamma_correction(img, param(a, 0, 2.2)),
        "negative" => po::negative(img),
        "equalize" => po::equalize(img),
        "equalize-local" => po::equalize_local(img, param(a, 0, 3)),
        "quantize" => fu::quantize(img, param(a, 0, 3)),
        "resize" => {
            let m = match a.get(2).map(String::as_str).unwrap_or("bilinear") {
                "nearest" => Interpolation::Nearest,
                "bilinear" => Interpolation::Bilinear,
                "bicubic" => Interpolation::Bicubic,
                other => fail(&format!("méthode inconnue : {other}")),
            };
            resize(img, param(a, 0, img.width * 2), param(a, 1, img.height * 2), m)
        }
        // --- chapitre 3
        "mean" => convolution::mean_filter(img, param(a, 0, 3), b),
        "gaussian" => convolution::gaussian_filter(img, param(a, 0, 5), param(a, 1, 1.0), b),
        "median" => convolution::median_filter(img, param(a, 0, 3), b),
        "min" => convolution::min_filter(img, param(a, 0, 3), b),
        "max" => convolution::max_filter(img, param(a, 0, 3), b),
        // --- chapitre 4
        "spectrum" => fourier::spectrum(img),
        "lowpass" => fourier::lowpass(img, param(a, 0, 30.0)),
        "highpass" => fourier::highpass(img, param(a, 0, 10.0)).to_gray_abs(),
        "enhance" => fourier::enhance_with_highpass(img, param(a, 0, 10.0), param(a, 1, 1.0)),
        // --- chapitre 5
        "sobel" => edges::sobel(img).magnitude().to_gray_clamped(),
        "prewitt" => edges::prewitt(img).magnitude().to_gray_clamped(),
        "roberts" => edges::roberts(img).magnitude().to_gray_clamped(),
        "laplacian" => edges::laplacian(img, &edges::laplacian_kernel_8()).to_gray_abs(),
        "zerocross" => edges::zero_crossings(&edges::laplacian_of_gaussian(img, 7, 1.4), param(a, 0, 8.0)).to_gray(),
        "canny" => edges::canny(img, param(a, 0, 1.4), param(a, 1, 20.0), param(a, 2, 60.0)).to_gray(),
        "hough" => {
            let e = edges::canny(img, 1.4, 20.0, 60.0);
            let h = edges::hough_lines(&e, 180);
            for l in h.peaks(param(a, 0, 5), 20, 6) {
                println!("droite : rho = {:.0}, theta = {:.1} degrés, {} votes", l.rho, l.theta.to_degrees(), l.votes);
            }
            h.to_gray()
        }
        // --- chapitre 6
        "threshold" => seg::threshold(img, param(a, 0, 128)).to_gray(),
        "otsu" => {
            let t = seg::otsu_threshold(img);
            println!("seuil d'Otsu : {t}");
            seg::threshold(img, t).to_gray()
        }
        "adaptive" => seg::adaptive_threshold_mean(img, param(a, 0, 15), param(a, 1, 5.0)).to_gray(),
        "tiles" => seg::adaptive_threshold_tiles(img, param(a, 0, 32), param(a, 1, 32), param(a, 2, 100.0)).to_gray(),
        "kmeans" => seg::kmeans_gray(img, param(a, 0, 3), 100).0,
        "splitmerge" => seg::split_and_merge(img, Homogeneity::Range(param(a, 0, 30.0)), 2).to_gray_palette(),
        "grow" => {
            let seeds = seg::auto_seeds(img, param(a, 1, 4), 20);
            seg::region_growing(img, &seeds, param(a, 0, 15.0)).to_gray_palette()
        }
        // --- chapitre 7
        "erode" => binary::erode(&to_binary(img), &StructuringElement::square(3)).to_gray(),
        "dilate" => binary::dilate(&to_binary(img), &StructuringElement::square(3)).to_gray(),
        "open" => binary::open(&to_binary(img), &StructuringElement::square(3)).to_gray(),
        "close" => binary::close(&to_binary(img), &StructuringElement::square(3)).to_gray(),
        "boundary" => binary::gradient_internal(&to_binary(img), &StructuringElement::cross()).to_gray(),
        "label" => {
            let l = binary::label_union_find(&to_binary(img), Connectivity::Four);
            println!("{} composante(s) connexe(s)", l.max_label());
            l.to_gray_palette()
        }
        "clean" => binary::remove_small_components(&to_binary(img), Connectivity::Four, param(a, 0, 20)).to_gray(),
        "fill" => binary::fill_holes(&to_binary(img)).to_gray(),
        other => fail(&format!("commande inconnue : {other}")),
    }
}

fn info(img: &GrayImage) {
    let (lo, hi) = fu::dynamic_range(img);
    println!("dimensions       : {} x {} pixels", img.width, img.height);
    println!("stockage (8 bits): {} bits", fu::storage_bits(img.width, img.height, 8));
    println!("dynamique        : [{lo}, {hi}]");
    println!("luminance        : {:.2}", fu::luminance(img));
    println!("contraste (écart-type): {:.2}", fu::contrast_std(img));
    println!("seuil d'Otsu     : {}", seg::otsu_threshold(img));
}

/// Génère une scène de test et enregistre le résultat de (presque) chaque fonction du cours.
fn demo(dir: &Path) -> imgproc::image::Result<()> {
    std::fs::create_dir_all(dir)?;
    let save = |name: &str, img: &GrayImage| -> imgproc::image::Result<()> {
        img.write_pgm(dir.join(format!("{name}.pgm")))
    };
    let b = Border::Replicate;
    let scene = synth::scene(256, 192);
    let sel = synth::add_salt_pepper(&scene, 0.05, 1);
    let bruit = synth::add_gaussian_noise(&scene, 12.0, 2);
    let faible = scene.map(|v| 70 + v / 4); // image peu contrastée

    save("01_scene", &scene)?;
    save("02_quantize_3bits", &fu::quantize(&scene, 3))?;
    save("03_subsample_x4", &fu::subsample(&scene, 4))?;
    save("04_faible_contraste", &faible)?;
    save("05_etirement_lineaire", &po::linear_stretch(&faible))?;
    save("06_egalisation", &po::equalize(&faible))?;
    save("07_egalisation_locale", &po::equalize_local(&faible, 3))?;
    save("08_gamma_2_2", &po::gamma_correction(&scene, 2.2))?;
    let petite = fu::subsample(&scene, 4);
    save("09_zoom_plus_proche_voisin", &resize(&petite, 256, 192, Interpolation::Nearest))?;
    save("10_zoom_bilineaire", &resize(&petite, 256, 192, Interpolation::Bilinear))?;
    save("11_zoom_bicubique", &resize(&petite, 256, 192, Interpolation::Bicubic))?;
    save("12_poivre_sel", &sel)?;
    save("13_moyenne_3x3", &convolution::mean_filter(&sel, 3, b))?;
    save("14_mediane_3x3", &convolution::median_filter(&sel, 3, b))?;
    save("15_gaussien_5x5", &convolution::gaussian_filter(&bruit, 5, 1.2, b))?;
    save("16_spectre", &fourier::spectrum(&scene))?;
    save("17_passe_bas_FFT", &fourier::lowpass(&scene, 20.0))?;
    save("18_passe_haut_FFT", &fourier::highpass(&scene, 10.0).to_gray_abs())?;
    save("19_rehaussement_FFT", &fourier::enhance_with_highpass(&scene, 10.0, 1.5))?;
    save("20_sobel", &edges::sobel(&scene).magnitude().to_gray_clamped())?;
    save("21_laplacien_zero_crossing", &edges::zero_crossings(&edges::laplacian_of_gaussian(&scene, 7, 1.4), 8.0).to_gray())?;
    let contours = edges::canny(&scene, 1.4, 20.0, 60.0);
    save("22_canny", &contours.to_gray())?;
    let hough = edges::hough_lines(&contours, 180);
    save("23_hough_espace", &hough.to_gray())?;
    let mut droites = BinaryImage::new(scene.width, scene.height);
    for l in hough.peaks(3, 60, 6) {
        edges::draw_line(&mut droites, l.rho, l.theta);
    }
    save("24_hough_droites", &droites.to_gray())?;
    let t = seg::otsu_threshold(&scene);
    save("25_otsu", &seg::threshold(&scene, t).to_gray())?;
    save("26_adaptatif", &seg::adaptive_threshold_mean(&scene, 15, 5.0).to_gray())?;
    save("27_kmeans_3", &seg::kmeans_gray(&scene, 4, 100).0)?;
    save("28_division_fusion", &seg::split_and_merge(&scene, Homogeneity::Range(30.0), 2).to_gray_palette())?;
    let seeds = seg::auto_seeds(&scene, 5, 25);
    save("29_croissance_regions", &seg::region_growing(&scene, &seeds, 15.0).to_gray_palette())?;
    let masque = seg::threshold(&bruit, seg::otsu_threshold(&bruit));
    let (c4, c8) = (StructuringElement::cross(), StructuringElement::square(3));
    save("30_masque_bruite", &masque.to_gray())?;
    save("31_ouverture", &binary::open(&masque, &c4).to_gray())?;
    save("32_fermeture", &binary::close(&masque, &c8).to_gray())?;
    let propre = binary::remove_small_components(&masque, Connectivity::Four, 30);
    save("33_nettoyage_composantes", &propre.to_gray())?;
    save("34_etiquetage", &binary::label_union_find(&propre, Connectivity::Four).to_gray_palette())?;
    save("35_gradient_morphologique", &binary::gradient_morphological(&propre, &c8).to_gray())?;
    save("36_trous_remplis", &binary::fill_holes(&propre).to_gray())?;
    if let Some(start) = binary::find_start(&propre) {
        let contour = binary::trace_contour(&propre, start);
        println!("contour de l'objet en {:?} : {} points, début de la chaîne de Freeman : {:?}",
            start, contour.len(), &binary::chain_code(&contour)[..contour.len().min(16)]);
    }
    let c = synth::color_scene(128, 96);
    c.write_ppm(dir.join("37_couleur.ppm"))?;
    seg::kmeans_color(&c, 4, 50).0.write_ppm(dir.join("38_couleur_kmeans.ppm"))?;
    println!("{} images écrites dans {}", 38, dir.display());
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        println!("{USAGE}");
        return;
    }
    let result = match args[0].as_str() {
        "demo" => demo(Path::new(args.get(1).map(String::as_str).unwrap_or("out"))),
        "info" => {
            let path = args.get(1).unwrap_or_else(|| fail("fichier d'entrée manquant"));
            GrayImage::read_pgm(path).map(|img| info(&img))
        }
        "profile" => {
            let path = args.get(1).unwrap_or_else(|| fail("fichier d'entrée manquant"));
            GrayImage::read_pgm(path).map(|img| {
                let y: usize = param(&args, 2, img.height / 2);
                println!("{:?}", fu::row_profile(&img, y.min(img.height - 1)));
            })
        }
        cmd => {
            if args.len() < 3 {
                fail("il faut un fichier d'entrée et un fichier de sortie");
            }
            GrayImage::read_pgm(&args[1]).and_then(|img| run(cmd, &img, &args[3..]).write_pgm(&args[2]))
        }
    };
    if let Err(e) = result {
        eprintln!("erreur : {e}");
        exit(1);
    }
}
