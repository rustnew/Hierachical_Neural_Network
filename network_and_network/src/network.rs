use crate::layer::Layer;
use crate::activation::Float;

/// 🌐 Réseau Hiérarchique Stabilisé et Compétitif
#[derive(Debug)]
pub struct HierarchicalNetwork {
    pub layers: Vec<Layer>,
    pub learning_rate: Float,
    pub momentum: Float,
    pub best_loss: Float,
    pub patience_counter: usize,
    pub gradient_clip: Float,
}

impl HierarchicalNetwork {
    pub fn new(learning_rate: Float, momentum: Float) -> Self {
        // Architecture adaptative selon la complexité
        let layer_sizes = if learning_rate < 0.0008 {
            // Problème complexe → architecture plus large
            vec![1, 16, 16, 16, 1]
        } else {
            // Problème modéré → architecture standard
            vec![1, 12, 12, 12, 1]
        };
        
        let mut layers = Vec::new();
        for i in 0..layer_sizes.len() - 1 {
            layers.push(Layer::new(layer_sizes[i], layer_sizes[i + 1]));
        }
        
        HierarchicalNetwork {
            layers,
            learning_rate,
            momentum,
            best_loss: Float::INFINITY,
            patience_counter: 0,
            gradient_clip: 1.0, // Clipping adaptatif
        }
    }
    
    pub fn forward(&mut self, input: Float) -> Float {
        let mut current_output = vec![input];
        
        for layer in &mut self.layers {
            current_output = layer.forward(&current_output);
        }
        
        current_output[0]
    }
    
    pub fn predict(&mut self, input: Float) -> Float {
        self.forward(input)
    }
    
    pub fn backward(&mut self, input: Float, target: Float) -> Float {
        let output = self.forward(input);
        let error = output - target;
        let loss = error * error;
        
        // Clipping adaptatif de l'erreur
        let d_loss = 2.0 * error;
        let d_loss = if d_loss.abs() > self.gradient_clip {
            d_loss.signum() * self.gradient_clip
        } else {
            d_loss
        };
        
        let mut d_outputs = vec![d_loss];
        
        for layer in self.layers.iter_mut().rev() {
            d_outputs = layer.backward(&d_outputs, self.learning_rate, self.momentum);
            
            // Ajustement dynamique du clipping
            let grad_norm: Float = d_outputs.iter().map(|&g| g * g).sum::<Float>().sqrt();
            if grad_norm > 2.0 {
                self.gradient_clip *= 0.9;
            } else if grad_norm < 0.5 {
                self.gradient_clip *= 1.1;
            }
            self.gradient_clip = self.gradient_clip.clamp(0.1, 5.0);
        }
        
        loss
    }
    
    pub fn train_with_early_stopping(
        &mut self, 
        data: &[(Float, Float)], 
        validation_data: &[(Float, Float)],
        max_epochs: usize,
        patience: usize
    ) -> (Vec<Float>, Vec<Float>) {
        let mut train_losses = Vec::new();
        let mut val_losses = Vec::new();
        
        for epoch in 0..max_epochs {
            // Mélange des données (simple shuffle)
            use rand::seq::SliceRandom;
            use rand::rng;
            let mut rng = rng();
            let mut shuffled_data = data.to_vec();
            shuffled_data.shuffle(&mut rng);
            
            // Entraînement sur batch mélangé
            let mut total_train_loss = 0.0;
            for &(input, target) in &shuffled_data {
                let loss = self.backward(input, target);
                total_train_loss += loss;
            }
            let avg_train_loss = total_train_loss / data.len() as Float;
            train_losses.push(avg_train_loss);
            
            // Validation
            let mut total_val_loss = 0.0;
            for &(input, target) in validation_data {
                let output = self.forward(input);
                let error = output - target;
                total_val_loss += error * error;
            }
            let avg_val_loss = total_val_loss / validation_data.len() as Float;
            val_losses.push(avg_val_loss);
            
            // Early stopping amélioré
            if avg_val_loss < self.best_loss * 0.999 {
                self.best_loss = avg_val_loss;
                self.patience_counter = 0;
            } else {
                self.patience_counter += 1;
            }
            
            // Logging adaptatif
            if epoch % 200 == 0 || epoch < 10 {
                println!("Epoch {:4}: Train Loss = {:.6}, Val Loss = {:.6}, Clip = {:.3}", 
                         epoch, avg_train_loss, avg_val_loss, self.gradient_clip);
            }
            
            if self.patience_counter >= patience {
                println!(" Early stopping à l'epoch {}", epoch);
                break;
            }
            
            // Réduction dynamique du learning rate
            if epoch > 0 && epoch % 400 == 0 {
                self.learning_rate *= 0.7;
                println!(" Learning rate réduit à: {:.6}", self.learning_rate);
            }
            
            self.reset_cache();
        }
        
        (train_losses, val_losses)
    }
    
    pub fn reset_cache(&mut self) {
        for layer in &mut self.layers {
            layer.reset_cache();
        }
    }
    
    pub fn print_architecture(&self) {
        println!(" ARCHITECTURE RÉSEAU HIÉRARCHIQUE STABILISÉE");
        println!("==============================================");
        println!("Learning Rate: {:.4}, Momentum: {:.2}", self.learning_rate, self.momentum);
        println!("----------------------------------------------");
        
        for (i, layer) in self.layers.iter().enumerate() {
            println!("Couche {}: {} → {} ({} micro-neurones)", 
                     i, layer.inputs, layer.outputs, layer.outputs);
        }
        
        let total_params = self.calculate_total_parameters();
        println!("----------------------------------------------");
        println!("Total paramètres: {}", total_params);
        println!("==============================================\n");
    }
    
    fn calculate_total_parameters(&self) -> usize {
        let mut total = 0;
        for layer in &self.layers {
            // Paramètres des micro-neurones
            total += layer.outputs * 7; // 7 paramètres par micro-neurone
            
            // Paramètres des connexions entre couches
            total += layer.inputs * layer.outputs; // poids
            total += layer.outputs; // biais
        }
        total
    }
}