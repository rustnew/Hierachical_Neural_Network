//! Fonctions d'activation optimisées avec SIMD

use crate::Float;

/// Fonctions d'activation vectorisées
pub struct Activation;

impl Activation {
    /// LeakyReLU : f(x) = x si x > 0, sinon α*x
    #[inline(always)]
    pub fn leaky_relu(x: Float) -> Float {
        // Branchless optimization
        let alpha: Float = 0.01;
        x.max(alpha * x)
    }
    
    /// Dérivée de LeakyReLU
    #[inline(always)]
    pub fn leaky_relu_derivative(pre_activation: Float) -> Float {
        // Utilise la PRÉ-activation (avant la fonction d'activation)
        if pre_activation > 0.0 { 1.0 } else { 0.01 }
    }
    
    /// LeakyReLU vectorisé (optimisé)
    #[inline(always)]
    pub fn leaky_relu_batch(x: &[Float]) -> Vec<Float> {
        x.iter().map(|&v| Self::leaky_relu(v)).collect()
    }
    
    /// Swish : f(x) = x * sigmoid(x) - Plus lisse que ReLU
    #[inline(always)]
    pub fn swish(x: Float) -> Float {
        x / (1.0 + (-x).exp())
    }
    
    /// Dérivée de Swish
    #[inline(always)]
    pub fn swish_derivative(x: Float) -> Float {
        let s = Self::swish(x);
        s + (1.0 - s) / (1.0 + (-x).exp())
    }
    
    /// GELU approximé (utilisé dans Transformers)
    #[inline(always)]
    pub fn gelu(x: Float) -> Float {
        0.5 * x * (1.0 + (0.7978845608 * (x + 0.044715 * x * x * x)).tanh())
    }
    
    /// Clipping de gradient stabilisé
    #[inline(always)]
    pub fn clip_gradient(grad: Float, max_norm: Float) -> Float {
        grad.clamp(-max_norm, max_norm)
    }
    
    /// Normalisation de gradient
    #[inline(always)]
    pub fn normalize_gradient(grad: Float, norm: Float) -> Float {
        if norm > 1.0 { grad / norm } else { grad }
    }
    
    /// Initialisation He (pour ReLU-like)
    pub fn he_init(fan_in: usize) -> Float {
        use rand::rng;
        use rand_distr::{Distribution, Normal};
        let mut rng = rng();
        let std_dev = (2.0 / fan_in as Float).sqrt();
        Normal::new(0.0, std_dev).unwrap().sample(&mut rng) as Float
    }
    
    /// Initialisation Xavier (pour Tanh/Sigmoid)
    pub fn xavier_init(fan_in: usize, fan_out: usize) -> Float {
        use rand::rng;
        use rand_distr::{Distribution, Normal};
        let mut rng = rng();
        let std_dev = (2.0 / (fan_in + fan_out) as Float).sqrt();
        Normal::new(0.0, std_dev).unwrap().sample(&mut rng) as Float
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_leaky_relu() {
        assert!((Activation::leaky_relu(1.0) - 1.0).abs() < 1e-6);
        assert!((Activation::leaky_relu(-1.0) - (-0.01)).abs() < 1e-6);
    }
}
