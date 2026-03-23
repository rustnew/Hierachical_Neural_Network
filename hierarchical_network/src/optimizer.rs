//! Optimiseurs avancés pour l'entraînement

use crate::Float;

/// Configuration de l'optimiseur
#[derive(Debug, Clone)]
pub struct OptimizerConfig {
    /// Type d'optimiseur
    pub optimizer_type: OptimizerType,
    /// Taux d'apprentissage de base
    pub learning_rate: Float,
    /// Momentum (pour SGD)
    pub momentum: Float,
    /// Beta1 pour Adam
    pub beta1: Float,
    /// Beta2 pour Adam
    pub beta2: Float,
    /// Epsilon pour stabilité numérique
    pub epsilon: Float,
    /// Decay du poids (L2 regularization)
    pub weight_decay: Float,
    /// Gradient clipping
    pub gradient_clip: Float,
    /// Scheduler de learning rate
    pub scheduler: LearningRateScheduler,
}

#[derive(Debug, Clone, Copy)]
pub enum OptimizerType {
    SGD,
    Momentum,
    Nesterov,
    Adam,
    AdamW,
    RMSprop,
}

#[derive(Debug, Clone)]
pub enum LearningRateScheduler {
    Constant,
    Step { step_size: usize, gamma: Float },
    Exponential { gamma: Float },
    CosineAnnealing { t_max: usize },
    Warmup { warmup_epochs: usize, target_lr: Float },
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            optimizer_type: OptimizerType::Adam,
            learning_rate: 0.001,
            momentum: 0.9,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.0001,
            gradient_clip: 1.0,
            scheduler: LearningRateScheduler::Constant,
        }
    }
}

/// Optimiseur avec état adaptatif
#[derive(Debug, Clone)]
pub struct Optimizer {
    config: OptimizerConfig,
    current_lr: Float,
    epoch: usize,
    // États Adam
    m: Vec<Float>,  // Premier moment
    v: Vec<Float>,  // Second moment
    t: usize,       // Time step
}

impl Optimizer {
    pub fn new(config: OptimizerConfig) -> Self {
        Self {
            current_lr: config.learning_rate,
            epoch: 0,
            m: Vec::new(),
            v: Vec::new(),
            t: 0,
            config,
        }
    }
    
    /// Met à jour le learning rate selon le scheduler
    pub fn step(&mut self) {
        self.epoch += 1;
        self.current_lr = self.compute_lr();
    }
    
    fn compute_lr(&self) -> Float {
        match &self.config.scheduler {
            LearningRateScheduler::Constant => self.config.learning_rate,
            
            LearningRateScheduler::Step { step_size, gamma } => {
                let steps = self.epoch / step_size;
                self.config.learning_rate * gamma.powi(steps as i32)
            }
            
            LearningRateScheduler::Exponential { gamma } => {
                self.config.learning_rate * gamma.powi(self.epoch as i32)
            }
            
            LearningRateScheduler::CosineAnnealing { t_max } => {
                let cos_val = (std::f32::consts::PI * self.epoch as Float / *t_max as Float).cos();
                self.config.learning_rate * 0.5 * (1.0 + cos_val)
            }
            
            LearningRateScheduler::Warmup { warmup_epochs, target_lr } => {
                if self.epoch < *warmup_epochs {
                    self.config.learning_rate + 
                        (*target_lr - self.config.learning_rate) * self.epoch as Float / *warmup_epochs as Float
                } else {
                    *target_lr
                }
            }
        }
    }
    
    /// Applique l'optimisation sur un gradient
    pub fn update(&mut self, param: &mut Float, gradient: Float, param_id: usize) {
        let g = self.config.gradient_clip.min(gradient.abs()) * gradient.signum();
        
        // Weight decay
        let g = g + self.config.weight_decay * *param;
        
        match self.config.optimizer_type {
            OptimizerType::SGD => {
                *param -= self.current_lr * g;
            }
            
            OptimizerType::Momentum => {
                self.ensure_capacity(param_id);
                self.m[param_id] = self.config.momentum * self.m[param_id] + g;
                *param -= self.current_lr * self.m[param_id];
            }
            
            OptimizerType::Nesterov => {
                self.ensure_capacity(param_id);
                let v_prev = self.m[param_id];
                self.m[param_id] = self.config.momentum * self.m[param_id] + g;
                *param -= self.current_lr * (self.config.momentum * v_prev + g);
            }
            
            OptimizerType::Adam | OptimizerType::AdamW => {
                self.ensure_capacity(param_id);
                self.t += 1;
                
                self.m[param_id] = self.config.beta1 * self.m[param_id] + (1.0 - self.config.beta1) * g;
                self.v[param_id] = self.config.beta2 * self.v[param_id] + (1.0 - self.config.beta2) * g * g;
                
                // Bias correction
                let m_hat = self.m[param_id] / (1.0 - self.config.beta1.powi(self.t as i32));
                let v_hat = self.v[param_id] / (1.0 - self.config.beta2.powi(self.t as i32));
                
                *param -= self.current_lr * m_hat / (v_hat.sqrt() + self.config.epsilon);
                
                if matches!(self.config.optimizer_type, OptimizerType::AdamW) {
                    *param -= self.current_lr * self.config.weight_decay * *param;
                }
            }
            
            OptimizerType::RMSprop => {
                self.ensure_capacity(param_id);
                self.v[param_id] = self.config.beta2 * self.v[param_id] + (1.0 - self.config.beta2) * g * g;
                *param -= self.current_lr * g / (self.v[param_id].sqrt() + self.config.epsilon);
            }
        }
    }
    
    fn ensure_capacity(&mut self, id: usize) {
        if self.m.len() <= id {
            self.m.resize(id + 1, 0.0);
            self.v.resize(id + 1, 0.0);
        }
    }
    
    /// Retourne le learning rate actuel
    pub fn lr(&self) -> Float {
        self.current_lr
    }
    
    /// Réinitialise l'état
    pub fn reset(&mut self) {
        self.epoch = 0;
        self.t = 0;
        self.m.clear();
        self.v.clear();
        self.current_lr = self.config.learning_rate;
    }
}
