use rand::rng;
use rand_distr::{Distribution, Normal};

pub type Float = f64;

/// Fonctions d'activation avec initialisation optimisée
pub struct Activation;

impl Activation {
    /// ReLU avec fuite pour éviter les neurones morts
    pub fn leaky_relu(x: Float) -> Float {
        if x > 0.0 { x } else { 0.01 * x }
    }
    
    /// Dérivée de Leaky ReLU
    pub fn leaky_relu_derivative(x: Float) -> Float {
        if x > 0.0 { 1.0 } else { 0.01 }
    }
    
    /// Sigmoid pour la stabilité
    pub fn sigmoid(x: Float) -> Float {
        1.0 / (1.0 + (-x).exp())
    }
    
    /// Dérivée de Sigmoid
    pub fn sigmoid_derivative(x: Float) -> Float {
        let s = Self::sigmoid(x);
        s * (1.0 - s)
    }
    
    /// Tanh pour des sorties centrées
    pub fn tanh(x: Float) -> Float {
        x.tanh()
    }
    
    /// Dérivée de Tanh
    pub fn tanh_derivative(x: Float) -> Float {
        1.0 - x.tanh().powi(2)
    }
    
    /// Initialisation He (optimale pour ReLU)
    pub fn he_init(fan_in: usize) -> Float {
        let mut rng = rng();
        let std_dev = (2.0 / fan_in as Float).sqrt();
        let normal = Normal::new(0.0, std_dev).unwrap();
        normal.sample(&mut rng) as Float
    }
    
    /// Initialisation Xavier (optimale pour Tanh/Sigmoid)
    pub fn xavier_init(fan_in: usize, fan_out: usize) -> Float {
        let mut rng = rng();
        let std_dev = (2.0 / (fan_in + fan_out) as Float).sqrt();
        let normal = Normal::new(0.0, std_dev).unwrap();
        normal.sample(&mut rng) as Float
    }
    
    /// Clipping de gradient pour la stabilité
    pub fn clip_gradient(grad: Float, max_norm: Float) -> Float {
        grad.clamp(-max_norm, max_norm)
    }
    
    /// Normalisation de gradient
    pub fn normalize_gradient(grad: Float, norm: Float) -> Float {
        if norm > 1.0 { grad / norm } else { grad }
    }
}