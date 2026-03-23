use rand::rng;
use rand_distr::{Distribution, Normal};
use crate::micro_neuron::MicroNeuron;
use crate::activation::{Activation, Float};

///  Couche Améliorée avec connexions complètes
#[derive(Debug, Clone)]
pub struct Layer {
    pub neurons: Vec<MicroNeuron>,
    pub weights: Vec<Vec<Float>>,  // Matrice de poids [outputs][inputs]
    pub biases: Vec<Float>,        // Biais pour chaque neurone
    pub inputs: usize,
    pub outputs: usize,
    
    // Cache amélioré
    pub input_cache: Vec<Float>,
    pub output_cache: Vec<Float>,
    pub pre_activation_cache: Vec<Float>,
    
    // Momentum pour la couche
    pub velocity_weights: Vec<Vec<Float>>,
    pub velocity_biases: Vec<Float>,
}

impl Layer {
    pub fn new(inputs: usize, outputs: usize) -> Self {
        let mut rng = rng();
        let std_dev = (2.0 / (inputs + outputs) as Float).sqrt();
        let normal = Normal::new(0.0, std_dev).unwrap();
        
        // Initialisation des poids de la couche
        let mut weights = Vec::new();
        let mut velocity_weights = Vec::new();
        
        for _ in 0..outputs {
            let neuron_weights: Vec<Float> = (0..inputs)
                .map(|_| normal.sample(&mut rng) as Float)
                .collect();
            weights.push(neuron_weights.clone());
            velocity_weights.push(vec![0.0; inputs]);
        }
        
        let biases: Vec<Float> = (0..outputs)
            .map(|_| 0.1) // Bias positif
            .collect();
            
        let velocity_biases = vec![0.0; outputs];
        
        Layer {
            neurons: (0..outputs).map(|_| MicroNeuron::new(inputs)).collect(),
            weights,
            biases,
            inputs,
            outputs,
            input_cache: vec![0.0; inputs],
            output_cache: vec![0.0; outputs],
            pre_activation_cache: vec![0.0; outputs],
            velocity_weights,
            velocity_biases,
        }
    }
    
    pub fn forward(&mut self, input: &[Float]) -> Vec<Float> {
        assert_eq!(input.len(), self.inputs, "Dimension d'entrée incorrecte");
        
        self.input_cache = input.to_vec();
        self.output_cache = vec![0.0; self.outputs];
        self.pre_activation_cache = vec![0.0; self.outputs];
        
        for i in 0..self.outputs {
            // Calcul de la pré-activation (combinaison linéaire des entrées)
            let mut pre_activation = self.biases[i];
            for j in 0..self.inputs {
                pre_activation += self.weights[i][j] * input[j];
            }
            self.pre_activation_cache[i] = pre_activation;
            
            // Passage à travers le micro-neurone
            self.output_cache[i] = self.neurons[i].forward(pre_activation);
        }
        
        self.output_cache.clone()
    }
    
    pub fn backward(&mut self, d_outputs: &[Float], learning_rate: Float, momentum: Float) -> Vec<Float> {
        assert_eq!(d_outputs.len(), self.outputs, "Dimension de sortie incorrecte");
        
        let mut d_inputs = vec![0.0; self.inputs];
        let mut d_pre_activations = vec![0.0; self.outputs];
        
        // 1. Rétropropagation à travers les micro-neurones
        for i in 0..self.outputs {
            d_pre_activations[i] = self.neurons[i].backward(
                d_outputs[i], 
                learning_rate, 
                momentum
            );
        }
        
        // 2. Calcul des gradients pour les poids de la couche
        for j in 0..self.inputs {
            for i in 0..self.outputs {
                d_inputs[j] += d_pre_activations[i] * self.weights[i][j];
                
                // Mise à jour avec momentum
                let grad = d_pre_activations[i] * self.input_cache[j];
                self.velocity_weights[i][j] = momentum * self.velocity_weights[i][j] + learning_rate * grad;
                self.weights[i][j] -= self.velocity_weights[i][j];
            }
        }
        
        // 3. Mise à jour des biais de la couche
        for i in 0..self.outputs {
            self.velocity_biases[i] = momentum * self.velocity_biases[i] + learning_rate * d_pre_activations[i];
            self.biases[i] -= self.velocity_biases[i];
        }
        
        // Clipping des gradients de sortie
        d_inputs.iter_mut().for_each(|x| *x = Activation::clip_gradient(*x, 1.0));
        d_inputs
    }
    
    pub fn reset_cache(&mut self) {
        self.input_cache = vec![0.0; self.inputs];
        self.output_cache = vec![0.0; self.outputs];
        self.pre_activation_cache = vec![0.0; self.outputs];
        for neuron in &mut self.neurons {
            neuron.reset_cache();
        }
    }
}