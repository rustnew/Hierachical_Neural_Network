//! Réseau compétitif simplifié et efficace

use crate::Float;
use crate::activation::Activation;

/// Couche dense simple avec activation
#[derive(Debug, Clone)]
pub struct DenseLayer {
    pub weights: Vec<Vec<Float>>,
    pub biases: Vec<Float>,
    pub inputs: usize,
    pub outputs: usize,
    use_activation: bool,
    
    // Cache
    input_cache: Vec<Float>,
    pre_activation: Vec<Float>,
    output_cache: Vec<Float>,
    
    // Adam state
    m_w: Vec<Vec<Float>>,
    v_w: Vec<Vec<Float>>,
    m_b: Vec<Float>,
    v_b: Vec<Float>,
}

impl DenseLayer {
    pub fn new(inputs: usize, outputs: usize, use_activation: bool) -> Self {
        use rand::rng;
        use rand_distr::{Distribution, Normal};
        
        let mut rng = rng();
        let std_dev = (2.0 / inputs as Float).sqrt();
        let normal = Normal::new(0.0, std_dev as f64).unwrap();
        
        Self {
            weights: (0..outputs)
                .map(|_| (0..inputs)
                    .map(|_| normal.sample(&mut rng) as Float)
                    .collect())
                .collect(),
            biases: vec![0.1; outputs],
            inputs,
            outputs,
            use_activation,
            input_cache: vec![0.0; inputs],
            pre_activation: vec![0.0; outputs],
            output_cache: vec![0.0; outputs],
            m_w: vec![vec![0.0; inputs]; outputs],
            v_w: vec![vec![0.0; inputs]; outputs],
            m_b: vec![0.0; outputs],
            v_b: vec![0.0; outputs],
        }
    }
    
    #[inline]
    pub fn forward(&mut self, input: &[Float]) -> Vec<Float> {
        self.input_cache.copy_from_slice(input);
        
        for i in 0..self.outputs {
            let mut sum = self.biases[i];
            for j in 0..self.inputs {
                sum += self.weights[i][j] * input[j];
            }
            self.pre_activation[i] = sum;
            self.output_cache[i] = if self.use_activation {
                Activation::swish(sum)
            } else {
                sum
            };
        }
        
        self.output_cache.clone()
    }
    
    pub fn backward(&mut self, d_outputs: &[Float], lr: Float, t: usize) -> Vec<Float> {
        let mut d_inputs = vec![0.0; self.inputs];
        
        for i in 0..self.outputs {
            // Dérivée de Swish
            let d_act = if self.use_activation {
                Activation::swish_derivative(self.pre_activation[i])
            } else {
                1.0
            };
            
            let d_pre = d_outputs[i] * d_act;
            
            for j in 0..self.inputs {
                d_inputs[j] += d_pre * self.weights[i][j];
                
                let grad = d_pre * self.input_cache[j];
                
                // Adam
                self.m_w[i][j] = 0.9 * self.m_w[i][j] + 0.1 * grad;
                self.v_w[i][j] = 0.999 * self.v_w[i][j] + 0.001 * grad * grad;
                let m_hat = self.m_w[i][j] / (1.0 - 0.9_f32.powi(t as i32));
                let v_hat = self.v_w[i][j] / (1.0 - 0.999_f32.powi(t as i32));
                self.weights[i][j] -= lr * m_hat / (v_hat.sqrt() + 1e-8);
            }
            
            // Adam pour biais
            self.m_b[i] = 0.9 * self.m_b[i] + 0.1 * d_pre;
            self.v_b[i] = 0.999 * self.v_b[i] + 0.001 * d_pre * d_pre;
            let m_hat = self.m_b[i] / (1.0 - 0.9_f32.powi(t as i32));
            let v_hat = self.v_b[i] / (1.0 - 0.999_f32.powi(t as i32));
            self.biases[i] -= lr * m_hat / (v_hat.sqrt() + 1e-8);
        }
        
        d_inputs
    }
    
    pub fn param_count(&self) -> usize {
        self.inputs * self.outputs + self.outputs
    }
}

/// Réseau compétitif avec couches denses et Adam optimizer
#[derive(Debug, Clone)]
pub struct CompetitiveNetwork {
    pub layers: Vec<DenseLayer>,
    pub learning_rate: Float,
    
    // Métriques
    best_loss: Float,
    patience_counter: usize,
    total_params: usize,
    t: usize,
}

impl CompetitiveNetwork {
    pub fn new(layer_sizes: &[usize]) -> Self {
        let layers: Vec<DenseLayer> = layer_sizes.windows(2)
            .map(|w| {
                let is_last = w[1] == *layer_sizes.last().unwrap();
                DenseLayer::new(w[0], w[1], !is_last)  // Pas d'activation sur dernière couche
            })
            .collect();
        
        let total_params: usize = layers.iter().map(|l| l.param_count()).sum();
        
        Self {
            layers,
            learning_rate: 0.01,
            best_loss: Float::INFINITY,
            patience_counter: 0,
            total_params,
            t: 0,
        }
    }
    
    /// Forward pass
    #[inline]
    pub fn forward(&mut self, input: Float) -> Float {
        let mut current = vec![input];
        
        for layer in &mut self.layers {
            current = layer.forward(&current);
        }
        
        current[0]
    }
    
    /// Prédiction
    pub fn predict(&mut self, input: Float) -> Float {
        self.forward(input)
    }
    
    /// Backward pass avec Adam optimizer
    pub fn backward(&mut self, input: Float, target: Float) -> Float {
        let output = self.forward(input);
        let error = output - target;
        let loss = error * error;
        
        self.t += 1;
        let d_loss = (2.0 * error).clamp(-10.0, 10.0);
        
        let mut d_outputs = vec![d_loss];
        
        for layer in self.layers.iter_mut().rev() {
            d_outputs = layer.backward(&d_outputs, self.learning_rate, self.t);
        }
        
        loss
    }
    
    /// Entraînement avec mini-batch
    pub fn train(
        &mut self,
        data: &[(Float, Float)],
        epochs: usize,
        patience: usize,
        batch_size: usize,
    ) -> (Vec<Float>, usize) {
        use rand::seq::SliceRandom;
        use rand::rng;
        
        let mut rng = rng();
        let mut losses = Vec::new();
        self.best_loss = Float::INFINITY;
        self.patience_counter = 0;
        
        for epoch in 0..epochs {
            let mut shuffled = data.to_vec();
            shuffled.shuffle(&mut rng);
            
            let mut epoch_loss = 0.0;
            let mut n_samples = 0;
            
            for batch in shuffled.chunks(batch_size) {
                for &(input, target) in batch {
                    epoch_loss += self.backward(input, target);
                    n_samples += 1;
                }
            }
            
            let avg_loss = epoch_loss / n_samples as Float;
            losses.push(avg_loss);
            
            // Learning rate decay
            if epoch > 0 && epoch % 100 == 0 {
                self.learning_rate *= 0.9;
            }
            
            // Early stopping
            if avg_loss < self.best_loss * 0.999 {
                self.best_loss = avg_loss;
                self.patience_counter = 0;
            } else {
                self.patience_counter += 1;
            }
            
            if self.patience_counter >= patience {
                return (losses, epoch);
            }
            
            if epoch % 100 == 0 {
                println!("   Epoch {}: Loss={:.6}", epoch, avg_loss);
            }
        }
        
        (losses, epochs)
    }
    
    /// Évaluation
    pub fn evaluate(&mut self, data: &[(Float, Float)]) -> Float {
        let total_error: Float = data.iter()
            .map(|&(x, y)| {
                let pred = self.predict(x);
                (pred - y).powi(2)
            })
            .sum();
        total_error / data.len() as Float
    }
    
    pub fn param_count(&self) -> usize {
        self.total_params
    }
    
    pub fn report(&self) -> String {
        format!(
            "Architecture Compétitive: {} couches, {} paramètres, Adam optimizer",
            self.layers.len(),
            self.total_params
        )
    }
}

impl Default for CompetitiveNetwork {
    fn default() -> Self {
        Self::new(&[1, 16, 16, 1])
    }
}
