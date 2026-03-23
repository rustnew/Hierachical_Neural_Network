use rand::rng;
use rand_distr::{Distribution, Normal};
use crate::activation::{Activation, Float};

///  Neurone Complexe Amélioré avec stabilisation
#[derive(Debug, Clone)]
pub struct MicroNeuron {
    // Architecture: [Input] → [Linear(2) + LeakyReLU] → [Linear(1)] → [Output]
    pub weights_layer1: [Float; 2],
    pub biases_layer1: [Float; 2],
    pub weights_layer2: [Float; 2],
    pub bias_layer2: Float,
    
    // Cache avec historiques pour momentum
    pub input_cache: Float,
    pub hidden_pre_activation_cache: [Float; 2],  // Pré-activation pour dérivée
    pub hidden_activation_cache: [Float; 2],
    pub output_cache: Float,
    
    // Momentum pour stabilisation
    pub velocity_w1: [Float; 2],
    pub velocity_w2: [Float; 2],
    pub velocity_b1: [Float; 2],
    pub velocity_b2: Float,
}

impl MicroNeuron {
    pub fn new(fan_in: usize) -> Self {
        let mut rng = rng();
        
        // Initialisation He optimisée
        let std_dev = (2.0 / fan_in as Float).sqrt();
        let normal = Normal::new(0.0, std_dev).unwrap();
        
        MicroNeuron {
            weights_layer1: [
                normal.sample(&mut rng) as Float,
                normal.sample(&mut rng) as Float,
            ],
            biases_layer1: [0.1, 0.1], // Bias positif pour éviter les neurones morts
            weights_layer2: [
                normal.sample(&mut rng) as Float,
                normal.sample(&mut rng) as Float,
            ],
            bias_layer2: 0.1,
            
            input_cache: 0.0,
            hidden_pre_activation_cache: [0.0, 0.0],
            hidden_activation_cache: [0.0, 0.0],
            output_cache: 0.0,
            
            // Initialisation momentum
            velocity_w1: [0.0, 0.0],
            velocity_w2: [0.0, 0.0],
            velocity_b1: [0.0, 0.0],
            velocity_b2: 0.0,
        }
    }
    
    pub fn forward(&mut self, x: Float) -> Float {
        self.input_cache = x;
        
        // Couche 1 avec Leaky ReLU
        let hidden1 = self.weights_layer1[0] * x + self.biases_layer1[0];
        let hidden2 = self.weights_layer1[1] * x + self.biases_layer1[1];
        
        // Stocker les pré-activations pour la dérivée
        self.hidden_pre_activation_cache[0] = hidden1;
        self.hidden_pre_activation_cache[1] = hidden2;
        
        self.hidden_activation_cache[0] = Activation::leaky_relu(hidden1);
        self.hidden_activation_cache[1] = Activation::leaky_relu(hidden2);
        
        // Couche 2 linéaire
        let output = self.weights_layer2[0] * self.hidden_activation_cache[0] 
                   + self.weights_layer2[1] * self.hidden_activation_cache[1] 
                   + self.bias_layer2;
        
        self.output_cache = output;
        output
    }
    
    pub fn backward(&mut self, d_output: Float, learning_rate: Float, momentum: Float) -> Float {
        // Clipping du gradient d'entrée
        let d_output = Activation::clip_gradient(d_output, 1.0);
        
        // Rétropropagation couche 2
        let d_weights2_0 = d_output * self.hidden_activation_cache[0];
        let d_weights2_1 = d_output * self.hidden_activation_cache[1];
        let d_bias2 = d_output;
        
        let d_hidden0 = d_output * self.weights_layer2[0];
        let d_hidden1 = d_output * self.weights_layer2[1];
        
        // Rétropropagation à travers Leaky ReLU (utiliser la pré-activation!)
        let d_hidden0_pre_activation = d_hidden0 * Activation::leaky_relu_derivative(self.hidden_pre_activation_cache[0]);
        let d_hidden1_pre_activation = d_hidden1 * Activation::leaky_relu_derivative(self.hidden_pre_activation_cache[1]);
        
        // Rétropropagation couche 1
        let d_weights1_0 = d_hidden0_pre_activation * self.input_cache;
        let d_weights1_1 = d_hidden1_pre_activation * self.input_cache;
        let d_bias1_0 = d_hidden0_pre_activation;
        let d_bias1_1 = d_hidden1_pre_activation;
        
        let d_input = d_hidden0_pre_activation * self.weights_layer1[0] 
                    + d_hidden1_pre_activation * self.weights_layer1[1];
        
        // Mise à jour avec momentum
        self.velocity_w1[0] = momentum * self.velocity_w1[0] + learning_rate * d_weights1_0;
        self.velocity_w1[1] = momentum * self.velocity_w1[1] + learning_rate * d_weights1_1;
        self.velocity_b1[0] = momentum * self.velocity_b1[0] + learning_rate * d_bias1_0;
        self.velocity_b1[1] = momentum * self.velocity_b1[1] + learning_rate * d_bias1_1;
        self.velocity_w2[0] = momentum * self.velocity_w2[0] + learning_rate * d_weights2_0;
        self.velocity_w2[1] = momentum * self.velocity_w2[1] + learning_rate * d_weights2_1;
        self.velocity_b2 = momentum * self.velocity_b2 + learning_rate * d_bias2;
        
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
    
    pub fn reset_cache(&mut self) {
        self.input_cache = 0.0;
        self.hidden_pre_activation_cache = [0.0, 0.0];
        self.hidden_activation_cache = [0.0, 0.0];
        self.output_cache = 0.0;
    }
}

impl Default for MicroNeuron {
    fn default() -> Self {
        Self::new(1)
    }
}