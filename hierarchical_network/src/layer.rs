//! Couche optimisée avec cache efficace

use crate::{Float, micro_neuron::MicroNeuron, micro_neuron::QuantizedMicroNeuron, activation::Activation};

/// Couche de micro-neurones optimisée
#[derive(Debug, Clone)]
pub struct Layer {
    /// Micro-neurones
    pub neurons: Vec<MicroNeuron>,
    /// Poids inter-couches
    pub weights: Vec<Vec<Float>>,
    /// Biais
    pub biases: Vec<Float>,
    
    /// Dimensions
    pub inputs: usize,
    pub outputs: usize,
    
    /// Cache optimisé
    input_cache: Vec<Float>,
    output_cache: Vec<Float>,
    pre_activation_cache: Vec<Float>,
    
    /// Momentum
    velocity_weights: Vec<Vec<Float>>,
    velocity_biases: Vec<Float>,
    
    /// Gradients courants
    gradients_cache: Vec<Float>,
    
    /// Taux d'apprentissage de la couche
    pub learning_rate: Float,
}

impl Layer {
    /// Crée une couche avec initialisation Xavier
    pub fn new(inputs: usize, outputs: usize) -> Self {
        use rand::rng;
        use rand_distr::{Distribution, Normal};
        
        let mut rng = rng();
        let std_dev = (2.0 / (inputs + outputs) as Float).sqrt();
        let normal = Normal::new(0.0, std_dev as f64).unwrap();
        
        let weights: Vec<Vec<Float>> = (0..outputs)
            .map(|_| (0..inputs)
                .map(|_| normal.sample(&mut rng) as Float)
                .collect())
            .collect();
        
        let velocity_weights = vec![vec![0.0; inputs]; outputs];
        let velocity_biases = vec![0.0; outputs];
        
        Self {
            neurons: (0..outputs).map(|_| MicroNeuron::new(inputs)).collect(),
            weights,
            biases: vec![0.1; outputs],
            inputs,
            outputs,
            input_cache: vec![0.0; inputs],
            output_cache: vec![0.0; outputs],
            pre_activation_cache: vec![0.0; outputs],
            velocity_weights,
            velocity_biases,
            gradients_cache: Vec::new(),
            learning_rate: 0.001,
        }
    }
    
    /// Forward pass optimisé
    #[inline]
    pub fn forward(&mut self, input: &[Float]) -> Vec<Float> {
        debug_assert_eq!(input.len(), self.inputs);
        
        self.input_cache.copy_from_slice(input);
        self.gradients_cache.clear();
        
        // Parallélisation pour grandes couches
        if self.outputs >= 16 {
            // Version simplifiée sans rayon
            for i in 0..self.outputs {
                let pre_act = self.biases[i] + 
                    (0..self.inputs)
                        .map(|j| self.weights[i][j] * input[j])
                        .sum::<Float>();
                
                self.pre_activation_cache[i] = pre_act;
                self.output_cache[i] = self.neurons[i].forward(pre_act);
            }
        } else {
            // Séquentiel pour petites couches
            for i in 0..self.outputs {
                let pre_act = self.biases[i] + 
                    (0..self.inputs)
                        .map(|j| self.weights[i][j] * input[j])
                        .sum::<Float>();
                
                self.pre_activation_cache[i] = pre_act;
                self.output_cache[i] = self.neurons[i].forward(pre_act);
            }
        }
        
        self.output_cache.clone()
    }
    
    /// Backward pass optimisé
    #[inline]
    pub fn backward(&mut self, d_outputs: &[Float], lr: Float, momentum: Float) -> Vec<Float> {
        debug_assert_eq!(d_outputs.len(), self.outputs);
        
        let mut d_inputs = vec![0.0; self.inputs];
        
        for i in 0..self.outputs {
            // Rétropropagation à travers le micro-neurone
            let d_pre = self.neurons[i].backward(d_outputs[i], lr, momentum);
            self.gradients_cache.push(d_pre);
            
            // Gradients pour les poids de la couche
            for j in 0..self.inputs {
                d_inputs[j] += d_pre * self.weights[i][j];
                
                let grad = d_pre * self.input_cache[j];
                self.gradients_cache.push(grad);
                
                // Mise à jour avec momentum
                self.velocity_weights[i][j] = momentum * self.velocity_weights[i][j] + lr * grad;
                self.weights[i][j] -= self.velocity_weights[i][j];
            }
            
            // Mise à jour des biais
            self.velocity_biases[i] = momentum * self.velocity_biases[i] + lr * d_pre;
            self.biases[i] -= self.velocity_biases[i];
        }
        
        // Clipping des gradients
        d_inputs.iter_mut().for_each(|g| *g = Activation::clip_gradient(*g, 1.0));
        d_inputs
    }
    
    /// Applique le pruning aux neurones inactifs
    pub fn prune_inactive(&mut self, threshold: Float) -> usize {
        let mut pruned = 0;
        
        for neuron in &mut self.neurons {
            let ratio = neuron.activation_ratio();
            if ratio < threshold {
                // Neurone inactif - réduire les poids
                neuron.weights_layer1[0] *= 0.1;
                neuron.weights_layer1[1] *= 0.1;
                neuron.weights_layer2[0] *= 0.1;
                neuron.weights_layer2[1] *= 0.1;
                pruned += 1;
            }
        }
        
        pruned
    }
    
    /// Quantifie la couche pour l'inférence
    pub fn quantize(&self) -> QuantizedLayer {
        QuantizedLayer {
            neurons: self.neurons.iter().map(|n| n.quantize()).collect(),
            weights: self.weights.clone(),
            biases: self.biases.clone(),
            inputs: self.inputs,
            outputs: self.outputs,
        }
    }
    
    /// Réinitialise les caches
    pub fn reset_cache(&mut self) {
        self.input_cache.fill(0.0);
        self.output_cache.fill(0.0);
        self.pre_activation_cache.fill(0.0);
        self.gradients_cache.clear();
        for neuron in &mut self.neurons {
            neuron.reset_cache();
        }
    }
    
    /// Nombre total de paramètres
    pub fn param_count(&self) -> usize {
        self.outputs * 7 +  // Micro-neurones
        self.inputs * self.outputs +  // Poids
        self.outputs  // Biais
    }
}

/// Couche quantifiée pour inférence
#[derive(Debug, Clone)]
pub struct QuantizedLayer {
    pub neurons: Vec<QuantizedMicroNeuron>,
    pub weights: Vec<Vec<Float>>,
    pub biases: Vec<Float>,
    pub inputs: usize,
    pub outputs: usize,
}

impl QuantizedLayer {
    /// Forward pass avec poids quantifiés
    pub fn forward(&self, input: &[Float]) -> Vec<Float> {
        (0..self.outputs)
            .map(|i| {
                let pre_act = self.biases[i] + 
                    (0..self.inputs)
                        .map(|j| self.weights[i][j] * input[j])
                        .sum::<Float>();
                self.neurons[i].forward(pre_act)
            })
            .collect()
    }
}
