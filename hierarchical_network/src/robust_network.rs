//! Réseau robuste avec techniques avancées : Skip connections, LayerNorm, Dropout, Ensemble

use crate::Float;
use crate::activation::Activation;

/// Couche avec skip connection et layer normalization
#[derive(Debug, Clone)]
pub struct RobustLayer {
    // Poids principaux
    weights: Vec<Vec<Float>>,
    biases: Vec<Float>,
    
    // Skip connection (projection si dimensions différentes)
    skip_weights: Option<Vec<Float>>,
    
    // Layer Normalization
    ln_gamma: Vec<Float>,
    ln_beta: Vec<Float>,
    ln_mean: Float,
    ln_var: Float,
    
    // Configuration
    inputs: usize,
    outputs: usize,
    use_activation: bool,
    dropout_rate: Float,
    
    // Cache
    input_cache: Vec<Float>,
    pre_activation: Vec<Float>,
    normalized: Vec<Float>,
    output_cache: Vec<Float>,
    skip_input: Vec<Float>,
    
    // Adam state
    m_w: Vec<Vec<Float>>,
    v_w: Vec<Vec<Float>>,
    m_b: Vec<Float>,
    v_b: Vec<Float>,
    m_sw: Option<Vec<Float>>,
    v_sw: Option<Vec<Float>>,
    m_gamma: Vec<Float>,
    v_gamma: Vec<Float>,
    m_beta: Vec<Float>,
    v_beta: Vec<Float>,
    
    // Training mode
    training: bool,
}

impl RobustLayer {
    pub fn new(inputs: usize, outputs: usize, use_activation: bool, dropout_rate: Float) -> Self {
        use rand::rng;
        use rand_distr::{Distribution, Normal};
        
        let mut rng = rng();
        let std_dev = (2.0 / inputs as Float).sqrt();
        let normal = Normal::new(0.0, std_dev as f64).unwrap();
        
        // Skip connection si même dimension
        let skip_weights = if inputs != outputs {
            Some((0..outputs).map(|_| normal.sample(&mut rng) as Float * 0.1).collect())
        } else {
            None
        };
        
        let m_sw = skip_weights.as_ref().map(|_| vec![0.0; outputs]);
        let v_sw = skip_weights.as_ref().map(|_| vec![0.0; outputs]);
        
        Self {
            weights: (0..outputs)
                .map(|_| (0..inputs)
                    .map(|_| normal.sample(&mut rng) as Float)
                    .collect())
                .collect(),
            biases: vec![0.0; outputs],
            skip_weights: skip_weights,
            ln_gamma: vec![1.0; outputs],
            ln_beta: vec![0.0; outputs],
            ln_mean: 0.0,
            ln_var: 1.0,
            inputs,
            outputs,
            use_activation,
            dropout_rate,
            input_cache: vec![0.0; inputs],
            pre_activation: vec![0.0; outputs],
            normalized: vec![0.0; outputs],
            output_cache: vec![0.0; outputs],
            skip_input: vec![0.0; inputs],
            m_w: vec![vec![0.0; inputs]; outputs],
            v_w: vec![vec![0.0; inputs]; outputs],
            m_b: vec![0.0; outputs],
            v_b: vec![0.0; outputs],
            m_sw,
            v_sw,
            m_gamma: vec![0.0; outputs],
            v_gamma: vec![0.0; outputs],
            m_beta: vec![0.0; outputs],
            v_beta: vec![0.0; outputs],
            training: true,
        }
    }
    
    /// Forward avec skip connection, layer norm et dropout
    #[inline]
    pub fn forward(&mut self, input: &[Float]) -> Vec<Float> {
        self.input_cache.copy_from_slice(input);
        self.skip_input = input.to_vec();
        
        // Calcul principal
        for i in 0..self.outputs {
            let mut sum = self.biases[i];
            for j in 0..self.inputs {
                sum += self.weights[i][j] * input[j];
            }
            self.pre_activation[i] = sum;
        }
        
        // Layer Normalization
        let mean: Float = self.pre_activation.iter().sum::<Float>() / self.outputs as Float;
        let var: Float = self.pre_activation.iter()
            .map(|x| (x - mean).powi(2))
            .sum::<Float>() / self.outputs as Float;
        
        self.ln_mean = mean;
        self.ln_var = var;
        
        let eps = 1e-6;
        for i in 0..self.outputs {
            self.normalized[i] = (self.pre_activation[i] - mean) / (var + eps).sqrt();
            self.normalized[i] = self.ln_gamma[i] * self.normalized[i] + self.ln_beta[i];
        }
        
        // Activation
        if self.use_activation {
            for i in 0..self.outputs {
                self.output_cache[i] = Activation::swish(self.normalized[i]);
            }
        } else {
            self.output_cache.copy_from_slice(&self.normalized);
        }
        
        // Dropout (uniquement en training)
        if self.training && self.dropout_rate > 0.0 {
            use rand::rng;
            use rand::Rng;
            let mut rng = rng();
            let scale = 1.0 / (1.0 - self.dropout_rate);
            for i in 0..self.outputs {
                if rng.random::<Float>() < self.dropout_rate {
                    self.output_cache[i] = 0.0;
                } else {
                    self.output_cache[i] *= scale;
                }
            }
        }
        
        // Skip connection
        if let Some(ref sw) = self.skip_weights {
            // Projection si dimensions différentes
            for i in 0..self.outputs {
                let mut skip = 0.0;
                for j in 0..self.inputs {
                    skip += sw[i] * self.skip_input[j];
                }
                self.output_cache[i] += skip;
            }
        } else if self.inputs == self.outputs {
            // Identité si même dimension
            for i in 0..self.outputs {
                self.output_cache[i] += self.skip_input[i];
            }
        }
        
        self.output_cache.clone()
    }
    
    /// Backward avec skip connection et layer norm
    pub fn backward(&mut self, d_outputs: &[Float], lr: Float, t: usize, weight_decay: Float) -> Vec<Float> {
        let mut d_inputs = vec![0.0; self.inputs];
        let eps = 1e-6;
        
        // Gradient à travers skip connection
        let mut d_skip = vec![0.0; self.outputs];
        if self.inputs != self.outputs {
            // Projection skip connection
            if let Some(ref sw) = self.skip_weights {
                for i in 0..self.outputs {
                    d_skip[i] = d_outputs[i];
                    for j in 0..self.inputs {
                        d_inputs[j] += d_outputs[i] * sw[i];
                    }
                }
            }
        } else if self.inputs == self.outputs {
            // Identité skip connection
            for i in 0..self.outputs {
                d_skip[i] = d_outputs[i];
                d_inputs[i] += d_outputs[i];
            }
        }
        
        // Update skip weights separately
        if let (Some(ref sw), Some(ref mut m_sw), Some(ref mut v_sw)) = 
            (&self.skip_weights, &mut self.m_sw, &mut self.v_sw) {
            for i in 0..self.outputs {
                for j in 0..self.inputs {
                    let grad = d_outputs[i] * self.skip_input[j] + weight_decay * sw[i];
                    m_sw[i] = 0.9 * m_sw[i] + 0.1 * grad;
                    v_sw[i] = 0.999 * v_sw[i] + 0.001 * grad * grad;
                }
            }
        }
        
        // Apply skip weight updates
        if let Some(ref mut sw) = self.skip_weights {
            if let Some(ref m_sw) = self.m_sw {
                if let Some(ref v_sw) = self.v_sw {
                    for i in 0..self.outputs {
                        let m_hat = m_sw[i] / (1.0 - 0.9_f32.powi(t as i32));
                        let v_hat = v_sw[i] / (1.0 - 0.999_f32.powi(t as i32));
                        sw[i] -= lr * m_hat / (v_hat.sqrt() + 1e-8);
                    }
                }
            }
        }
        
        // Gradient à travers activation
        let mut d_normalized = vec![0.0; self.outputs];
        for i in 0..self.outputs {
            let d_act = if self.use_activation {
                Activation::swish_derivative(self.normalized[i])
            } else {
                1.0
            };
            d_normalized[i] = (d_outputs[i] - d_skip[i]) * d_act;
        }
        
        // Gradient Layer Normalization
        let mut d_pre = vec![0.0; self.outputs];
        let n = self.outputs as Float;
        let std_dev = (self.ln_var + eps).sqrt();
        
        // Gradients pour gamma et beta
        for i in 0..self.outputs {
            let d_gamma = d_normalized[i] * self.normalized[i];
            let d_beta = d_normalized[i];
            
            self.m_gamma[i] = 0.9 * self.m_gamma[i] + 0.1 * d_gamma;
            self.v_gamma[i] = 0.999 * self.v_gamma[i] + 0.001 * d_gamma * d_gamma;
            self.m_beta[i] = 0.9 * self.m_beta[i] + 0.1 * d_beta;
            self.v_beta[i] = 0.999 * self.v_beta[i] + 0.001 * d_beta * d_beta;
            
            let m_hat_g = self.m_gamma[i] / (1.0 - 0.9_f32.powi(t as i32));
            let v_hat_g = self.v_gamma[i] / (1.0 - 0.999_f32.powi(t as i32));
            let m_hat_b = self.m_beta[i] / (1.0 - 0.9_f32.powi(t as i32));
            let v_hat_b = self.v_beta[i] / (1.0 - 0.999_f32.powi(t as i32));
            
            self.ln_gamma[i] -= lr * m_hat_g / (v_hat_g.sqrt() + 1e-8);
            self.ln_beta[i] -= lr * m_hat_b / (v_hat_b.sqrt() + 1e-8);
        }
        
        // Gradient à travers la normalisation
        let d_norm_sum: Float = d_normalized.iter().zip(self.ln_gamma.iter())
            .map(|(d, g)| d * g).sum();
        let d_norm_centered_sum: Float = d_normalized.iter().zip(self.ln_gamma.iter())
            .zip(self.normalized.iter())
            .map(|((d, g), n)| d * g * n).sum();
        
        for i in 0..self.outputs {
            d_pre[i] = self.ln_gamma[i] * d_normalized[i] / std_dev
                - d_norm_sum / (n * std_dev)
                - self.normalized[i] * d_norm_centered_sum / (n * std_dev * std_dev);
        }
        
        // Gradients pour weights et biases
        for i in 0..self.outputs {
            for j in 0..self.inputs {
                d_inputs[j] += d_pre[i] * self.weights[i][j];
                
                let grad = d_pre[i] * self.input_cache[j] + weight_decay * self.weights[i][j];
                
                self.m_w[i][j] = 0.9 * self.m_w[i][j] + 0.1 * grad;
                self.v_w[i][j] = 0.999 * self.v_w[i][j] + 0.001 * grad * grad;
                
                let m_hat = self.m_w[i][j] / (1.0 - 0.9_f32.powi(t as i32));
                let v_hat = self.v_w[i][j] / (1.0 - 0.999_f32.powi(t as i32));
                
                self.weights[i][j] -= lr * m_hat / (v_hat.sqrt() + 1e-8);
            }
            
            self.m_b[i] = 0.9 * self.m_b[i] + 0.1 * d_pre[i];
            self.v_b[i] = 0.999 * self.v_b[i] + 0.001 * d_pre[i] * d_pre[i];
            
            let m_hat = self.m_b[i] / (1.0 - 0.9_f32.powi(t as i32));
            let v_hat = self.v_b[i] / (1.0 - 0.999_f32.powi(t as i32));
            
            self.biases[i] -= lr * m_hat / (v_hat.sqrt() + 1e-8);
        }
        
        d_inputs
    }
    
    pub fn param_count(&self) -> usize {
        let mut count = self.inputs * self.outputs + self.outputs; // weights + biases
        count += self.outputs * 2; // gamma + beta
        if let Some(ref sw) = self.skip_weights {
            count += sw.len();
        }
        count
    }
    
    pub fn set_training(&mut self, training: bool) {
        self.training = training;
    }
}

/// Réseau robuste avec ensemble de modèles
#[derive(Debug, Clone)]
pub struct RobustNetwork {
    pub layers: Vec<RobustLayer>,
    pub learning_rate: Float,
    pub weight_decay: Float,
    pub dropout_rate: Float,
    
    // Métriques
    best_loss: Float,
    patience_counter: usize,
    total_params: usize,
    t: usize,
    training: bool,
}

impl RobustNetwork {
    pub fn new(layer_sizes: &[usize], dropout_rate: Float) -> Self {
        let layers: Vec<RobustLayer> = layer_sizes.windows(2)
            .map(|w| {
                let is_last = w[1] == *layer_sizes.last().unwrap();
                RobustLayer::new(w[0], w[1], !is_last, if is_last { 0.0 } else { dropout_rate })
            })
            .collect();
        
        let total_params: usize = layers.iter().map(|l| l.param_count()).sum();
        
        Self {
            layers,
            learning_rate: 0.005,
            weight_decay: 0.001,
            dropout_rate,
            best_loss: Float::INFINITY,
            patience_counter: 0,
            total_params,
            t: 0,
            training: true,
        }
    }
    
    pub fn set_training(&mut self, training: bool) {
        self.training = training;
        for layer in &mut self.layers {
            layer.set_training(training);
        }
    }
    
    #[inline]
    pub fn forward(&mut self, input: Float) -> Float {
        let mut current = vec![input];
        
        for layer in &mut self.layers {
            current = layer.forward(&current);
        }
        
        current[0]
    }
    
    pub fn predict(&mut self, input: Float) -> Float {
        let was_training = self.training;
        self.set_training(false);
        let result = self.forward(input);
        self.set_training(was_training);
        result
    }
    
    pub fn backward(&mut self, input: Float, target: Float) -> Float {
        let output = self.forward(input);
        let error = output - target;
        let loss = error * error;
        
        self.t += 1;
        let d_loss = (2.0 * error).clamp(-10.0, 10.0);
        
        let mut d_outputs = vec![d_loss];
        
        for layer in self.layers.iter_mut().rev() {
            d_outputs = layer.backward(&d_outputs, self.learning_rate, self.t, self.weight_decay);
        }
        
        loss
    }
    
    /// Entraînement avec techniques avancées
    pub fn train(
        &mut self,
        data: &[(Float, Float)],
        epochs: usize,
        patience: usize,
        batch_size: usize,
    ) -> (Vec<Float>, usize) {
        use rand::seq::SliceRandom;
        use rand::rng;
        
        self.set_training(true);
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
            
            // Cosine annealing learning rate avec warm restarts
            let cycle_length = 100;
            let cycle_progress = (epoch % cycle_length) as Float / cycle_length as Float;
            let min_lr = 0.0001;
            let max_lr = 0.01;
            self.learning_rate = min_lr + 0.5 * (max_lr - min_lr) * 
                (1.0 + (std::f32::consts::PI * cycle_progress).cos());
            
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
                println!("   Epoch {}: Loss={:.6}, LR={:.6}", epoch, avg_loss, self.learning_rate);
            }
        }
        
        self.set_training(false);
        (losses, epochs)
    }
    
    pub fn evaluate(&mut self, data: &[(Float, Float)]) -> Float {
        let was_training = self.training;
        self.set_training(false);
        
        let total_error: Float = data.iter()
            .map(|&(x, y)| {
                let pred = self.forward(x);
                (pred - y).powi(2)
            })
            .sum();
        
        self.set_training(was_training);
        total_error / data.len() as Float
    }
    
    pub fn param_count(&self) -> usize {
        self.total_params
    }
    
    pub fn report(&self) -> String {
        format!(
            "Réseau Robuste: {} couches, {} paramètres\n\
             Skip connections: OUI, LayerNorm: OUI, Dropout: {:.1}%\n\
             Weight decay: {:.4}, Cosine LR scheduling",
            self.layers.len(),
            self.total_params,
            self.dropout_rate * 100.0,
            self.weight_decay
        )
    }
}

/// Ensemble de réseaux pour robustesse maximale
#[derive(Debug, Clone)]
pub struct EnsembleNetwork {
    pub networks: Vec<RobustNetwork>,
    pub learning_rate: Float,
}

impl EnsembleNetwork {
    pub fn new(n_models: usize, layer_sizes: &[usize], dropout_rate: Float) -> Self {
        let networks = (0..n_models)
            .map(|_| RobustNetwork::new(layer_sizes, dropout_rate))
            .collect();
        
        Self {
            networks,
            learning_rate: 0.005,
        }
    }
    
    /// Prédiction par moyenne des modèles
    pub fn predict(&mut self, input: Float) -> Float {
        let sum: Float = self.networks.iter_mut()
            .map(|net| net.predict(input))
            .sum();
        sum / self.networks.len() as Float
    }
    
    /// Entraînement de tous les modèles
    pub fn train(
        &mut self,
        data: &[(Float, Float)],
        epochs: usize,
        patience: usize,
        batch_size: usize,
    ) -> (Vec<Float>, usize) {
        let mut all_losses = vec![0.0; epochs];
        let mut min_epochs = epochs;
        let n_models = self.networks.len();
        
        for (i, net) in self.networks.iter_mut().enumerate() {
            println!("   📊 Entraînement modèle {}/{}", i + 1, n_models);
            let (losses, epochs_used) = net.train(data, epochs, patience, batch_size);
            min_epochs = min_epochs.min(epochs_used);
            
            for (j, &loss) in losses.iter().enumerate() {
                if j < all_losses.len() {
                    all_losses[j] += loss;
                }
            }
        }
        
        let n = n_models as Float;
        for loss in &mut all_losses {
            *loss /= n;
        }
        
        (all_losses, min_epochs)
    }
    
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
        self.networks.iter().map(|n| n.param_count()).sum()
    }
    
    pub fn report(&self) -> String {
        format!(
            "Ensemble: {} modèles, {} paramètres totaux\n\
             Robustesse: Variance réduite par averaging",
            self.networks.len(),
            self.param_count()
        )
    }
}

impl Default for RobustNetwork {
    fn default() -> Self {
        Self::new(&[1, 32, 32, 1], 0.1)
    }
}
