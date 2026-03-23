//! Quantification des poids pour efficacité énergétique

use crate::Float;

/// Configuration de quantification
#[derive(Debug, Clone)]
pub struct QuantizationConfig {
    /// Bits de quantification (8, 4, ou 2)
    pub bits: u8,
    /// Mode de quantification
    pub mode: QuantizationMode,
    /// Calibration sur N échantillons
    pub calibration_samples: usize,
}

#[derive(Debug, Clone, Copy)]
pub enum QuantizationMode {
    /// Symétrique: [-max, max]
    Symmetric,
    /// Asymétrique: [min, max]
    Asymmetric,
    /// Par canal
    PerChannel,
}

impl Default for QuantizationConfig {
    fn default() -> Self {
        Self {
            bits: 8,
            mode: QuantizationMode::Symmetric,
            calibration_samples: 100,
        }
    }
}

/// Poids quantifiés
#[derive(Debug, Clone)]
pub struct QuantizedWeights {
    /// Poids quantifiés
    pub data: Vec<i8>,
    /// Échelle de déquantification
    pub scale: Float,
    /// Zéro point (pour asymétrique)
    pub zero_point: i8,
    /// Forme originale
    pub shape: Vec<usize>,
}

impl QuantizedWeights {
    /// Quantifie des poids float
    pub fn quantize(weights: &[Float], config: &QuantizationConfig) -> Self {
        let (min_val, max_val) = weights.iter()
            .fold((Float::INFINITY, Float::NEG_INFINITY), |(min, max), &w| {
                (min.min(w), max.max(w))
            });
        
        let (scale, zero_point) = match config.mode {
            QuantizationMode::Symmetric => {
                let max_abs = min_val.abs().max(max_val.abs());
                let scale = max_abs / 127.0;
                (scale.max(1e-8), 0)
            }
            QuantizationMode::Asymmetric => {
                let scale = (max_val - min_val) / 255.0;
                let zero_point = ((-min_val / scale.max(1e-8)) - 128.0).round() as i8;
                (scale.max(1e-8), zero_point.clamp(-128, 127))
            }
            QuantizationMode::PerChannel => {
                let max_abs = min_val.abs().max(max_val.abs());
                let scale = max_abs / 127.0;
                (scale.max(1e-8), 0)
            }
        };
        
        let data: Vec<i8> = weights.iter()
            .map(|&w| {
                let q = (w / scale).round() as i32 + zero_point as i32;
                q.clamp(-128, 127) as i8
            })
            .collect();
        
        Self {
            data,
            scale,
            zero_point,
            shape: vec![weights.len()],
        }
    }
    
    /// Déquantifie vers float
    pub fn dequantize(&self) -> Vec<Float> {
        self.data.iter()
            .map(|&q| (q as Float - self.zero_point as Float) * self.scale)
            .collect()
    }
    
    /// Taille en bytes
    pub fn size_bytes(&self) -> usize {
        self.data.len()
    }
    
    /// Ratio de compression vs float32
    pub fn compression_ratio(&self) -> Float {
        4.0  // float32 = 4 bytes, int8 = 1 byte
    }
}

/// Statistiques de quantification
#[derive(Debug, Clone, Default)]
pub struct QuantizationStats {
    pub original_size: usize,
    pub quantized_size: usize,
    pub compression_ratio: Float,
    pub quantization_error: Float,
}

impl QuantizationStats {
    pub fn report(&self) -> String {
        format!(
            "Quantification: {}KB → {}KB (ratio: {:.2}x, erreur: {:.6})",
            self.original_size / 1024,
            self.quantized_size / 1024,
            self.compression_ratio,
            self.quantization_error
        )
    }
}
