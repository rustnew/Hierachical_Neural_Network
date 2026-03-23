//! Paramètre de stabilité hiérarchique λ

use crate::Float;

/// Analyseur de stabilité avec paramètre λ
#[derive(Debug, Clone)]
pub struct HierarchicalStability {
    /// Paramètre de stabilité λ = 1/√(d×L)
    pub lambda: Float,
    /// Profondeur interne des micro-neurones (d)
    pub internal_depth: usize,
    /// Profondeur globale du réseau (L)
    pub global_depth: usize,
    /// Historique des gradients (fenêtre glissante)
    gradient_history: Vec<Float>,
    /// Métriques de stabilité
    pub metrics: StabilityMetrics,
}

#[derive(Debug, Clone, Default)]
pub struct StabilityMetrics {
    /// Norme moyenne des gradients
    pub gradient_norm_mean: Float,
    /// Variance des gradients
    pub gradient_norm_variance: Float,
    /// Score de stabilité [0, 1]
    pub stability_score: Float,
    /// Efficacité du paramètre λ
    pub lambda_efficiency: Float,
}

impl HierarchicalStability {
    /// Crée un analyseur avec calcul automatique de λ
    pub fn new(internal_depth: usize, global_depth: usize) -> Self {
        let lambda = Self::calculate_optimal_lambda(internal_depth, global_depth);
        
        Self {
            lambda,
            internal_depth,
            global_depth,
            gradient_history: Vec::with_capacity(100),
            metrics: StabilityMetrics::default(),
        }
    }
    
    /// Calcule le λ optimal selon la formule théorique
    pub fn calculate_optimal_lambda(d: usize, L: usize) -> Float {
        let base_lambda = 1.0 / ((d * L) as Float).sqrt();
        
        // Ajustement empirique selon la taille
        if d <= 2 && L <= 4 {
            base_lambda * 2.5
        } else if d <= 4 && L <= 8 {
            base_lambda * 2.0
        } else {
            base_lambda * 1.5
        }
    }
    
    /// Surveille le flux de gradient et retourne le score de stabilité
    pub fn monitor_gradient_flow(&mut self, gradients: &[Float]) -> Float {
        let norm: Float = gradients.iter()
            .map(|g| g * g)
            .sum::<Float>()
            .sqrt();
        
        // Fenêtre glissante de 100 éléments
        if self.gradient_history.len() >= 100 {
            self.gradient_history.remove(0);
        }
        self.gradient_history.push(norm);
        
        self.update_metrics();
        self.metrics.stability_score
    }
    
    /// Met à jour les métriques de stabilité
    fn update_metrics(&mut self) {
        if self.gradient_history.len() < 2 {
            return;
        }
        
        let n = self.gradient_history.len();
        let mean: Float = self.gradient_history.iter().sum::<Float>() / n as Float;
        let variance: Float = self.gradient_history.iter()
            .map(|g| (g - mean).powi(2))
            .sum::<Float>() / n as Float;
        
        // Score de stabilité basé sur la variance
        let stability = (-variance * 0.05).exp().min(1.0);
        
        // Efficacité de λ
        let ln_lambda = self.lambda.ln().abs();
        let efficiency = if ln_lambda < 1.2 {
            1.0
        } else if ln_lambda < 2.0 {
            0.7
        } else {
            0.3
        };
        
        self.metrics = StabilityMetrics {
            gradient_norm_mean: mean,
            gradient_norm_variance: variance,
            stability_score: stability,
            lambda_efficiency: efficiency,
        };
    }
    
    /// Vérifie si le réseau est stable
    pub fn is_stable(&self) -> bool {
        self.lambda.ln().abs() < 1.5
    }
    
    /// Retourne les taux d'apprentissage adaptatifs
    pub fn adaptive_learning_rates(&self, base_lr: Float) -> (Float, Float) {
        let micro_lr = base_lr * self.lambda;
        let macro_lr = base_lr / self.lambda;
        (micro_lr, macro_lr)
    }
    
    /// Classification de stabilité
    pub fn stability_class(&self) -> &'static str {
        let ln_lambda = self.lambda.ln().abs();
        
        if ln_lambda < 0.8 {
            "TRÈS_STABLE"
        } else if ln_lambda < 1.2 {
            "STABLE"
        } else if ln_lambda < 2.0 {
            "MODÉRÉ"
        } else {
            "INSTABLE"
        }
    }
    
    /// Rapport de stabilité
    pub fn report(&self) -> String {
        format!(
            "λ={:.4} ({}) | Stabilité={:.3} | Efficacité={:.3} | GradMean={:.6}",
            self.lambda,
            self.stability_class(),
            self.metrics.stability_score,
            self.metrics.lambda_efficiency,
            self.metrics.gradient_norm_mean
        )
    }
}
