//! Hierarchical Neural Network - Production Ready
//! 
//! Architecture innovante avec paramètre de stabilité λ
//! Optimisé pour l'efficacité énergétique et l'intelligence

pub mod activation;
pub mod micro_neuron;
pub mod layer;
pub mod network;
pub mod stability;
pub mod optimizer;
pub mod quantization;
pub mod benchmark;
pub mod adaptive_neuron;
pub mod competitive_network;
pub mod robust_network;

pub use network::HierarchicalNetwork;
pub use stability::HierarchicalStability;
pub use optimizer::{Optimizer, OptimizerConfig};
pub use benchmark::{BenchmarkSuite, StandardMLP, TestResult};
pub use adaptive_neuron::{AdaptiveNeuron, ActivationType};
pub use competitive_network::CompetitiveNetwork;
pub use robust_network::{RobustNetwork, EnsembleNetwork};

/// Type de précision configurable
pub type Float = f32;  // f32 par défaut pour efficacité (vs f64)

/// Configuration globale du réseau
#[derive(Debug, Clone)]
pub struct NetworkConfig {
    /// Profondeur interne des micro-neurones (d)
    pub internal_depth: usize,
    /// Profondeur globale du réseau (L)
    pub global_depth: usize,
    /// Taux d'apprentissage de base
    pub learning_rate: Float,
    /// Momentum pour l'optimisation
    pub momentum: Float,
    /// Taille des mini-batches (0 = sample par sample)
    pub batch_size: usize,
    /// Seuil de pruning (0 = désactivé)
    pub pruning_threshold: Float,
}

impl Default for NetworkConfig {
    fn default() -> Self {
        Self {
            internal_depth: 2,
            global_depth: 4,
            learning_rate: 0.001,
            momentum: 0.9,
            batch_size: 32,
            pruning_threshold: 0.01,
        }
    }
}

impl NetworkConfig {
    /// Calcule le paramètre λ optimal
    pub fn calculate_lambda(&self) -> Float {
        stability::HierarchicalStability::calculate_optimal_lambda(
            self.internal_depth, 
            self.global_depth
        )
    }
}
