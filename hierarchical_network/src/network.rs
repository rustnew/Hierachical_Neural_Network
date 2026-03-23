//! Réseau hiérarchique production-ready avec mini-batch training

use crate::{Float, layer::Layer, stability::HierarchicalStability, optimizer::{Optimizer, OptimizerConfig}, NetworkConfig};

/// Réseau neuronal hiérarchique optimisé
#[derive(Debug, Clone)]
pub struct HierarchicalNetwork {
    /// Couches du réseau
    pub layers: Vec<Layer>,
    /// Analyseur de stabilité λ
    pub stability: HierarchicalStability,
    /// Configuration
    pub config: NetworkConfig,
    /// Optimiseur
    optimizer: Optimizer,
    /// Meilleure loss (pour early stopping)
    best_loss: Float,
    patience_counter: usize,
}

impl HierarchicalNetwork {
    /// Crée un réseau avec configuration
    pub fn new(config: NetworkConfig) -> Self {
        let stability = HierarchicalStability::new(
            config.internal_depth,
            config.global_depth
        );
        
        let layer_sizes = Self::compute_architecture(
            config.internal_depth,
            config.global_depth
        );
        
        let layers: Vec<Layer> = layer_sizes.windows(2)
            .map(|w| Layer::new(w[0], w[1]))
            .collect();
        
        let optimizer = Optimizer::new(OptimizerConfig {
            learning_rate: config.learning_rate,
            momentum: config.momentum,
            ..Default::default()
        });
        
        Self {
            layers,
            stability,
            config,
            optimizer,
            best_loss: Float::INFINITY,
            patience_counter: 0,
        }
    }
    
    /// Architecture par défaut basée sur λ
    fn compute_architecture(d: usize, L: usize) -> Vec<usize> {
        let width = 8 * d;  // Largeur proportionnelle à d
        let mut sizes = vec![1];  // Entrée
        
        for _ in 0..L {
            sizes.push(width);
        }
        sizes.push(1);  // Sortie
        
        sizes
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
    
    /// Prédiction (alias de forward)
    pub fn predict(&mut self, input: Float) -> Float {
        self.forward(input)
    }
    
    /// Backward pass avec retour des gradients
    pub fn backward(&mut self, input: Float, target: Float) -> (Float, Vec<Float>) {
        let output = self.forward(input);
        let error = output - target;
        let loss = error * error;
        
        let mut d_loss = 2.0 * error;
        d_loss = d_loss.clamp(-self.config.learning_rate * 10.0, self.config.learning_rate * 10.0);
        
        let mut all_grads = Vec::new();
        let mut d_outputs = vec![d_loss];
        
        for layer in self.layers.iter_mut().rev() {
            d_outputs = layer.backward(&d_outputs, self.optimizer.lr(), self.config.momentum);
            all_grads.extend(d_outputs.clone());
        }
        
        // Monitoring de stabilité
        self.stability.monitor_gradient_flow(&all_grads);
        
        (loss, all_grads)
    }
    
    /// Entraînement par mini-batch optimisé
    pub fn train_batch(
        &mut self,
        data: &[(Float, Float)],
        epochs: usize,
        patience: usize,
    ) -> (Vec<Float>, usize) {
        let mut losses = Vec::with_capacity(epochs);
        let batch_size = if self.config.batch_size > 0 { 
            self.config.batch_size 
        } else { 
            data.len() 
        };
        
        self.best_loss = Float::INFINITY;
        self.patience_counter = 0;
        
        for epoch in 0..epochs {
            // Shuffle des données
            let mut shuffled: Vec<_> = data.to_vec();
            shuffle_vec(&mut shuffled);
            
            let mut epoch_loss = 0.0;
            let mut n_batches = 0;
            
            // Mini-batch training
            for batch in shuffled.chunks(batch_size) {
                let mut batch_loss = 0.0;
                
                for &(input, target) in batch {
                    let (loss, _) = self.backward(input, target);
                    batch_loss += loss;
                }
                
                epoch_loss += batch_loss / batch.len() as Float;
                n_batches += 1;
            }
            
            let avg_loss = epoch_loss / n_batches as Float;
            losses.push(avg_loss);
            
            // Early stopping
            if avg_loss < self.best_loss * 0.999 {
                self.best_loss = avg_loss;
                self.patience_counter = 0;
            } else {
                self.patience_counter += 1;
            }
            
            // Optimiseur step
            self.optimizer.step();
            
            // Pruning périodique
            if self.config.pruning_threshold > 0.0 && epoch % 100 == 0 && epoch > 0 {
                let pruned: usize = self.layers.iter_mut()
                    .map(|l| l.prune_inactive(self.config.pruning_threshold))
                    .sum();
                if pruned > 0 {
                    println!("Epoch {}: Pruned {} neurons", epoch, pruned);
                }
            }
            
            if self.patience_counter >= patience {
                println!("Early stopping at epoch {}", epoch);
                return (losses, epoch);
            }
            
            if epoch % 100 == 0 {
                println!("Epoch {}: Loss={:.6}, λ={:.4} ({})", 
                    epoch, avg_loss, self.stability.lambda, self.stability.stability_class());
            }
        }
        
        (losses, epochs)
    }
    
    /// Évaluation sur un dataset
    pub fn evaluate(&mut self, data: &[(Float, Float)]) -> Float {
        let total_error: Float = data.iter()
            .map(|&(x, y)| {
                let pred = self.predict(x);
                (pred - y).powi(2)
            })
            .sum();
        
        total_error / data.len() as Float
    }
    
    /// Nombre total de paramètres
    pub fn param_count(&self) -> usize {
        self.layers.iter().map(|l| l.param_count()).sum()
    }
    
    /// Rapport d'architecture
    pub fn report(&self) -> String {
        format!(
            "Architecture: {} couches, {} paramètres\n\
             λ = {:.4} ({})\n\
             Profondeur: d={}, L={}",
            self.layers.len(),
            self.param_count(),
            self.stability.lambda,
            self.stability.stability_class(),
            self.config.internal_depth,
            self.config.global_depth
        )
    }
}

/// Réseau quantifié pour inférence
#[derive(Debug, Clone)]
pub struct QuantizedNetwork {
    layers: Vec<crate::layer::QuantizedLayer>,
    stability: HierarchicalStability,
}

impl QuantizedNetwork {
    /// Forward pass avec poids quantifiés
    pub fn forward(&self, input: Float) -> Float {
        let mut current = vec![input];
        
        for layer in &self.layers {
            current = layer.forward(&current);
        }
        
        current[0]
    }
    
    /// Taille approximative en mémoire
    pub fn memory_size(&self) -> usize {
        self.layers.iter()
            .map(|l| l.outputs * 7 + l.inputs * l.outputs + l.outputs)
            .sum()
    }
}

/// Shuffle Fisher-Yates
fn shuffle_vec<T>(v: &mut Vec<T>) {
    use rand::seq::SliceRandom;
    use rand::rng;
    let mut rng = rng();
    v.shuffle(&mut rng);
}

impl Default for HierarchicalNetwork {
    fn default() -> Self {
        Self::new(NetworkConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_network_creation() {
        let config = NetworkConfig::default();
        let net = HierarchicalNetwork::new(config);
        assert!(net.layers.len() > 0);
    }
    
    #[test]
    fn test_forward_pass() {
        let mut net = HierarchicalNetwork::default();
        let output = net.forward(0.5);
        assert!(output.is_finite());
    }
}
