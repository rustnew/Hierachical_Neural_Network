//! Micro-neurone optimisé avec cache efficace

use crate::Float;
use crate::activation::Activation;

/// Micro-neurone avec architecture [Input] → [Linear(2) + LeakyReLU] → [Linear(1)] → [Output]
/// Optimisé pour l'efficacité mémoire et énergétique
#[derive(Debug, Clone)]
pub struct MicroNeuron {
    // Poids compacts - 7 paramètres
    pub weights_layer1: [Float; 2],
    pub biases_layer1: [Float; 2],
    pub weights_layer2: [Float; 2],
    pub bias_layer2: Float,
    
    // Cache minimal pour backward pass
    input_cache: Float,
    hidden_pre_activation: [Float; 2],  // Pour dérivée correcte
    hidden_activation: [Float; 2],
    
    // Momentum optimisé
    velocity_w1: [Float; 2],
    velocity_w2: [Float; 2],
    velocity_b1: [Float; 2],
    velocity_b2: Float,
    
    // Statistiques pour pruning
    activation_count: u64,
    zero_activation_count: u64,
}

impl MicroNeuron {
    /// Crée un micro-neurone avec initialisation He
    pub fn new(fan_in: usize) -> Self {
        use rand::rng;
        use rand_distr::{Distribution, Normal};
        
        let mut rng = rng();
        let std_dev = (2.0 / fan_in as Float).sqrt();
        let normal = Normal::new(0.0, std_dev as f64).unwrap();
        
        Self {
            weights_layer1: [
                normal.sample(&mut rng) as Float,
                normal.sample(&mut rng) as Float,
            ],
            biases_layer1: [0.1, 0.1],
            weights_layer2: [
                normal.sample(&mut rng) as Float,
                normal.sample(&mut rng) as Float,
            ],
            bias_layer2: 0.1,
            
            input_cache: 0.0,
            hidden_pre_activation: [0.0, 0.0],
            hidden_activation: [0.0, 0.0],
            
            velocity_w1: [0.0, 0.0],
            velocity_w2: [0.0, 0.0],
            velocity_b1: [0.0, 0.0],
            velocity_b2: 0.0,
            
            activation_count: 0,
            zero_activation_count: 0,
        }
    }
    
    /// Forward pass optimisé - inline pour performance
    #[inline(always)]
    pub fn forward(&mut self, x: Float) -> Float {
        self.input_cache = x;
        
        // Couche 1 avec LeakyReLU
        let h1_pre = self.weights_layer1[0] * x + self.biases_layer1[0];
        let h2_pre = self.weights_layer1[1] * x + self.biases_layer1[1];
        
        self.hidden_pre_activation = [h1_pre, h2_pre];
        self.hidden_activation = [
            Activation::leaky_relu(h1_pre),
            Activation::leaky_relu(h2_pre),
        ];
        
        // Statistiques pour pruning
        self.activation_count += 1;
        if self.hidden_activation[0].abs() < 1e-6 && self.hidden_activation[1].abs() < 1e-6 {
            self.zero_activation_count += 1;
        }
        
        // Couche 2 linéaire
        self.weights_layer2[0] * self.hidden_activation[0]
            + self.weights_layer2[1] * self.hidden_activation[1]
            + self.bias_layer2
    }
    
    /// Backward pass avec momentum optimisé
    #[inline(always)]
    pub fn backward(&mut self, d_output: Float, lr: Float, momentum: Float) -> Float {
        let d_out = Activation::clip_gradient(d_output, 1.0);
        
        // Gradients couche 2
        let d_w2_0 = d_out * self.hidden_activation[0];
        let d_w2_1 = d_out * self.hidden_activation[1];
        let d_b2 = d_out;
        
        // Backprop à travers LeakyReLU (CORRIGÉ - utilise pré-activation)
        let d_h0 = d_out * self.weights_layer2[0] 
            * Activation::leaky_relu_derivative(self.hidden_pre_activation[0]);
        let d_h1 = d_out * self.weights_layer2[1] 
            * Activation::leaky_relu_derivative(self.hidden_pre_activation[1]);
        
        // Gradients couche 1
        let d_w1_0 = d_h0 * self.input_cache;
        let d_w1_1 = d_h1 * self.input_cache;
        
        let d_input = d_h0 * self.weights_layer1[0] + d_h1 * self.weights_layer1[1];
        
        // Mise à jour avec momentum (Nesterov accéléré)
        self.velocity_w1[0] = momentum * self.velocity_w1[0] + lr * d_w1_0;
        self.velocity_w1[1] = momentum * self.velocity_w1[1] + lr * d_w1_1;
        self.velocity_b1[0] = momentum * self.velocity_b1[0] + lr * d_h0;
        self.velocity_b1[1] = momentum * self.velocity_b1[1] + lr * d_h1;
        self.velocity_w2[0] = momentum * self.velocity_w2[0] + lr * d_w2_0;
        self.velocity_w2[1] = momentum * self.velocity_w2[1] + lr * d_w2_1;
        self.velocity_b2 = momentum * self.velocity_b2 + lr * d_b2;
        
        // Application des mises à jour
        self.weights_layer1[0] -= self.velocity_w1[0];
        self.weights_layer1[1] -= self.velocity_w1[1];
        self.biases_layer1[0] -= self.velocity_b1[0];
        self.biases_layer1[1] -= self.velocity_b1[1];
        self.weights_layer2[0] -= self.velocity_w2[0];
        self.weights_layer2[1] -= self.velocity_w2[1];
        self.bias_layer2 -= self.velocity_b2;
        
        Activation::clip_gradient(d_input, 1.0)
    }
    
    /// Ratio d'activation (pour pruning)
    pub fn activation_ratio(&self) -> Float {
        if self.activation_count == 0 { return 1.0; }
        1.0 - (self.zero_activation_count as Float / self.activation_count as Float)
    }
    
    /// Réinitialise les caches
    pub fn reset_cache(&mut self) {
        self.input_cache = 0.0;
        self.hidden_pre_activation = [0.0, 0.0];
        self.hidden_activation = [0.0, 0.0];
    }
    
    /// Nombre de paramètres (toujours 7)
    pub const fn param_count() -> usize { 7 }
    
    /// Quantifie les poids en 8-bit (pour inférence)
    pub fn quantize(&self) -> QuantizedMicroNeuron {
        let max_abs = self.weights_layer1.iter()
            .chain(self.weights_layer2.iter())
            .map(|&w| w.abs())
            .fold(0.0f32, |a, b| a.max(b));
        
        let scale = 127.0 / max_abs.max(1e-8);
        
        QuantizedMicroNeuron {
            weights_layer1: [
                (self.weights_layer1[0] * scale) as i8,
                (self.weights_layer1[1] * scale) as i8,
            ],
            biases_layer1: self.biases_layer1,
            weights_layer2: [
                (self.weights_layer2[0] * scale) as i8,
                (self.weights_layer2[1] * scale) as i8,
            ],
            bias_layer2: self.bias_layer2,
            scale,
        }
    }
}

/// Micro-neurone quantifié pour inférence
#[derive(Debug, Clone)]
pub struct QuantizedMicroNeuron {
    weights_layer1: [i8; 2],
    biases_layer1: [Float; 2],  // Biais en float pour précision
    weights_layer2: [i8; 2],
    bias_layer2: Float,
    scale: Float,
}

impl QuantizedMicroNeuron {
    /// Forward pass avec poids quantifiés
    #[inline(always)]
    pub fn forward(&self, x: Float) -> Float {
        let h1 = (self.weights_layer1[0] as Float / self.scale) * x + self.biases_layer1[0];
        let h2 = (self.weights_layer1[1] as Float / self.scale) * x + self.biases_layer1[1];
        
        let a1 = Activation::leaky_relu(h1);
        let a2 = Activation::leaky_relu(h2);
        
        (self.weights_layer2[0] as Float / self.scale) * a1
            + (self.weights_layer2[1] as Float / self.scale) * a2
            + self.bias_layer2
    }
}

impl Default for MicroNeuron {
    fn default() -> Self {
        Self::new(1)
    }
}
