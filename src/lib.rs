//! # imgproc : traitement d'images en Rust pur
//!
//! Implémentation des fonctions du cours, chapitre par chapitre. Aucune dépendance externe.
//!
//! | Chapitre | Module | Contenu |
//! |---|---|---|
//! | 1 Introduction | [`image`], [`fundamentals`] | images, PGM/PPM, histogramme, quantification, profils |
//! | 2 Traitements de base | [`fundamentals`], [`point_ops`], [`interpolation`] | luminance, contraste, LUT, égalisation, opérations, interpolation |
//! | 3 Convolution | [`convolution`] | noyaux, bords, moyenneur, gaussien, médian, min, max |
//! | 4 Fourier | [`fourier`] | FFT 1D/2D, spectre, filtres passe-bas, passe-haut, notch |
//! | 5 Contours | [`edges`] | Roberts, Prewitt, Sobel, Laplacien, Canny, Hough |
//! | 6 Segmentation | [`segmentation`] | seuillage, Otsu, k-moyennes, division-fusion, croissance de régions |
//! | 7 Images binaires | [`binary`] | connexité, Freeman, étiquetage, hystérésis, morphologie |

pub mod binary;
pub mod convolution;
pub mod edges;
pub mod fourier;
pub mod fundamentals;
pub mod image;
pub mod interpolation;
pub mod point_ops;
pub mod segmentation;
pub mod synth;

pub use image::{BinaryImage, FloatImage, GrayImage, ImgError, LabelImage, RgbImage};
