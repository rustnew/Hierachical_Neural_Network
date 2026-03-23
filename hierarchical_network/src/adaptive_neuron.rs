//! Neurone adaptatif amélioré - Plus expressif que MicroNeuron

use crate::Float;
use crate::activation::Activation;

/// Neurone adaptatif avec capacité variable
/// Architecture: [Input] → [Linear(N) + Activation] → [Linear(M) + Activation] → [Output]
#[derive(Debug, Clone)]
pub struct AdaptiveNeuron {
    // Couche 1: input -> hidden1
    pub weights1: Vec<Float>,
    pub bias1: Float,
    
    // Couche 2: hidden1 -> hidden2  
    pub weights2: Vec<Float>,
    pub biases2: Vec<Float>,
    
    // Couche 3: hidden2 -> output
    pub weights3: Vec<Float>,
    pub bias3: Float,
    
    // Cache
    input_cache: Float,
    hidden1_pre: Float,
    hidden1_act: Float,
    hidden2_pre: Vec<Float>,
    hidden2_act: Vec<Float>,
    
    // Momentum
    velocity_w1: Vec<Float>,
    velocity_w2: Vec<Float>,
    velocity_w3: Vec<Float>,
    velocity_b1: Float,
    velocity_b2: Vec<Float>,
    velocity_b3: Float,
    
    // Configuration
    hidden_size: usize,
    activation_fn: ActivationType,
}

#[derive(Debug, Clone, Copy)]
pub enum ActivationType {
    LeakyReLU,
    Swish,
    GELU,
    Tanh,
}

impl AdaptiveNeuron {
    /// Crée un neurone avec capacité configurable
    pub fn new(hidden_size: usize, activation: ActivationType) -> Self {
        use rand::rng;
        use rand_distr::{Distribution, Normal};
        
        let mut rng = rng();
        let std_dev = (2.0 / (1 + hidden_size) as Float).sqrt();
        let normal = Normal::new(0.0, std_dev as f64).unwrap();
        
        Self {
            weights1: (0..hidden_size).map(|_| normal.sample(&mut rng) as Float).collect(),
            bias1: 0.1,
            weights2: (0..hidden_size).map(|_| normal.sample(&mut rng) as Float).collect(),
            biases2: vec![0.1; hidden_size],
            weights3: (0..hidden_size).map(|_| normal.sample(&mut rng) as Float).collect(),
            bias3: 0.1,
            
            input_cache: 0.0,
            hidden1_pre: 0.0,
            hidden1_act: 0.0,
            hidden2_pre: vec![0.0; hidden_size],
            hidden2_act: vec![0.0; hidden_size],
            
            velocity_w1: vec![0.0; hidden_size],
            velocity_w2: vec![0.0; hidden_size],
            velocity_w3: vec![0.0; hidden_size],
            velocity_b1: 0.0,
            velocity_b2: vec![0.0; hidden_size],
            velocity_b3: 0.0,
            
            hidden_size,
            activation_fn: activation,
        }
    }
    
    /// Active la fonction choisie
    #[inline(always)]
    fn activate(&self, x: Float) -> Float {
        match self.activation_fn {
            ActivationType::LeakyReLU => Activation::leaky_relu(x),
            ActivationType::Swish => Activation::swish(x),
            ActivationType::GELU => Activation::gelu(x),
            ActivationType::Tanh => x.tanh(),
        }
    }
    
    /// Dérivée de la fonction d'activation
    #[inline(always)]
    fn activate_derivative(&self, pre_activation: Float) -> Float {
        match self.activation_fn {
            ActivationType::LeakyReLU => {
                if pre_activation > 0.0 { 1.0 } else { 0.01 }
            }
            ActivationType::Swish => Activation::swish_derivative(pre_activation),
            ActivationType::GELU => {
                // Approximation de la dérivée GELU
                let x = pre_activation;
                0.5 * (1.0 + (0.7978845608 * (x + 0.044715 * x * x * x)).tanh()) +
                0.5 * x * (1.0 - (0.7978845608 * (x + 0.044715 * x * x * x)).tanh().powi(2)) * 
                0.7978845608 * (1.0 + 0.134145 * x * x)
            }
            ActivationType::Tanh => {
                let t = pre_activation.tanh();
                1.0 - t * t
            }
        }
    }
    
    /// Forward pass
    #[inline(always)]
    pub fn forward(&mut self, x: Float) -> Float {
        self.input_cache = x;
        
        // Couche 1: input -> hidden1 (agrégation)
        self.hidden1_pre = self.bias1;
        for i in 0..self.hidden_size {
            self.hidden1_pre += self.weights1[i] * x;
        }
        self.hidden1_act = self.activate(self.hidden1_pre);
        
        // Couche 2: hidden1 -> hidden2 (expansion)
        for i in 0..self.hidden_size {
            self.hidden2_pre[i] = self.biases2[i] + self.weights2[i] * self.hidden1_act;
            self.hidden2_act[i] = self.activate(self.hidden2_pre[i]);
        }
        
        // Couche 3: hidden2 -> output (agrégation)
        let mut output = self.bias3;
        for i in 0..self.hidden_size {
            output += self.weights3[i] * self.hidden2_act[i];
        }
        
        output
    }
    
    /// Backward pass avec momentum
    pub fn backward(&mut self, d_output: Float, lr: Float, momentum: Float) -> Float {
        let d_out = d_output.clamp(-5.0, 5.0);
        
        // Gradients couche 3
        for i in 0..self.hidden_size {
            let grad = d_out * self.hidden2_act[i];
            self.velocity_w3[i] = momentum * self.velocity_w3[i] + lr * grad;
            self.weights3[i] -= self.velocity_w3[i];
        }
        self.velocity_b3 = momentum * self.velocity_b3 + lr * d_out;
        self.bias3 -= self.velocity_b3;
        
        // Backprop couche 2
        let mut d_hidden2 = vec![0.0; self.hidden_size];
        for i in 0..self.hidden_size {
            d_hidden2[i] = d_out * self.weights3[i] * self.activate_derivative(self.hidden2_pre[i]);
            
            let grad = d_hidden2[i] * self.hidden1_act;
            self.velocity_w2[i] = momentum * self.velocity_w2[i] + lr * grad;
            self.weights2[i] -= self.velocity_w2[i];
            
            self.velocity_b2[i] = momentum * self.velocity_b2[i] + lr * d_hidden2[i];
            self.biases2[i] -= self.velocity_b2[i];
        }
        
        // Backprop couche 1
        let mut d_hidden1 = 0.0;
        for i in 0..self.hidden_size {
            d_hidden1 += d_hidden2[i] * self.weights2[i];
        }
        d_hidden1 *= self.activate_derivative(self.hidden1_pre);
        
        let mut d_input = 0.0;
        for i in 0..self.hidden_size {
            let grad = d_hidden1 * self.input_cache;
            self.velocity_w1[i] = momentum * self.velocity_w1[i] + lr * grad;
            self.weights1[i] -= self.velocity_w1[i];
            d_input += d_hidden1 * self.weights1[i];
        }
        
        self.velocity_b1 = momentum * self.velocity_b1 + lr * d_hidden1;
        self.bias1 -= self.velocity_b1;
        
        d_input
    }
    
    /// Nombre de paramètres
    pub fn param_count(&self) -> usize {
        self.hidden_size * 3 +  // weights1, weights2, weights3
        self.hidden_size +      // biases2
        2                       // bias1, bias3
    }
}

impl Default for AdaptiveNeuron {
    fn default() -> Self {
        Self::new(4, ActivationType::Swish)
    }
}
