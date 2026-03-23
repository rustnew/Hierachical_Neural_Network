//! Benchmark comparatif entre architectures neuronales

use crate::{Float, HierarchicalNetwork, NetworkConfig, activation::Activation};
use std::time::Instant;

/// Résultats d'un test
#[derive(Debug, Clone)]
pub struct TestResult {
    pub name: String,
    pub epochs: usize,
    pub final_train_loss: Float,
    pub final_val_loss: Float,
    pub training_time_ms: u128,
    pub param_count: usize,
    pub convergence_rate: Float,  // Loss reduction per epoch
    pub stability_score: Float,
    pub gradient_variance: Float,
    pub generalization_gap: Float,  // Val - Train loss
}

/// Réseau MLP standard pour comparaison
#[derive(Debug, Clone)]
pub struct StandardMLP {
    weights: Vec<Vec<Vec<Float>>>,
    biases: Vec<Vec<Float>>,
    cache: Vec<Vec<Float>>,
    learning_rate: Float,
    momentum: Float,
    velocity_w: Vec<Vec<Vec<Float>>>,
    velocity_b: Vec<Vec<Float>>,
}

impl StandardMLP {
    pub fn new(layer_sizes: &[usize]) -> Self {
        use rand::rng;
        use rand_distr::{Distribution, Normal};
        
        let mut rng = rng();
        let mut weights = Vec::new();
        let mut biases = Vec::new();
        let mut velocity_w = Vec::new();
        let mut velocity_b = Vec::new();
        
        for i in 0..layer_sizes.len() - 1 {
            let fan_in = layer_sizes[i];
            let fan_out = layer_sizes[i + 1];
            let std_dev = (2.0 / (fan_in + fan_out) as Float).sqrt();
            let normal = Normal::new(0.0, std_dev as f64).unwrap();
            
            let layer_weights: Vec<Vec<Float>> = (0..fan_out)
                .map(|_| (0..fan_in)
                    .map(|_| normal.sample(&mut rng) as Float)
                    .collect())
                .collect();
            
            weights.push(layer_weights);
            biases.push(vec![0.1; fan_out]);
            velocity_w.push(vec![vec![0.0; fan_in]; fan_out]);
            velocity_b.push(vec![0.0; fan_out]);
        }
        
        Self {
            weights,
            biases,
            cache: layer_sizes.iter().map(|&s| vec![0.0; s]).collect(),
            learning_rate: 0.001,
            momentum: 0.9,
            velocity_w,
            velocity_b,
        }
    }
    
    pub fn forward(&mut self, input: Float) -> Float {
        self.cache[0][0] = input;
        
        for i in 0..self.weights.len() {
            for j in 0..self.weights[i].len() {
                let mut sum = self.biases[i][j];
                for k in 0..self.weights[i][j].len() {
                    sum += self.weights[i][j][k] * self.cache[i][k];
                }
                // LeakyReLU pour toutes les couches sauf la dernière
                if i < self.weights.len() - 1 {
                    self.cache[i + 1][j] = Activation::leaky_relu(sum);
                } else {
                    self.cache[i + 1][j] = sum;  // Linéaire en sortie
                }
            }
        }
        
        let last_layer = self.cache.len() - 1;
        self.cache[last_layer][0]
    }
    
    pub fn backward(&mut self, target: Float) -> Float {
        let output = self.cache.last().unwrap()[0];
        let error = output - target;
        let loss = error * error;
        
        let mut d_output = 2.0 * error;
        d_output = d_output.clamp(-1.0, 1.0);
        
        // Backpropagation
        for i in (0..self.weights.len()).rev() {
            let mut d_inputs = vec![0.0; self.weights[i][0].len()];
            
            for j in 0..self.weights[i].len() {
                // Dérivée de LeakyReLU (si pas dernière couche)
                let d_activation = if i < self.weights.len() - 1 {
                    let pre_act = self.cache[i + 1][j];
                    if pre_act > 0.0 { 1.0 } else { 0.01 }
                } else {
                    1.0
                };
                
                let d_neuron = d_output * d_activation;
                
                for k in 0..self.weights[i][j].len() {
                    d_inputs[k] += d_neuron * self.weights[i][j][k];
                    
                    let grad = d_neuron * self.cache[i][k];
                    self.velocity_w[i][j][k] = self.momentum * self.velocity_w[i][j][k] + self.learning_rate * grad;
                    self.weights[i][j][k] -= self.velocity_w[i][j][k];
                }
                
                self.velocity_b[i][j] = self.momentum * self.velocity_b[i][j] + self.learning_rate * d_neuron;
                self.biases[i][j] -= self.velocity_b[i][j];
            }
            
            d_output = d_inputs[0];  // Simplifié pour 1D
        }
        
        loss
    }
    
    pub fn train(&mut self, data: &[(Float, Float)], epochs: usize, patience: usize) -> (Vec<Float>, usize) {
        let mut losses = Vec::new();
        let mut best_loss = Float::INFINITY;
        let mut patience_counter = 0;
        
        use rand::seq::SliceRandom;
        use rand::rng;
        let mut rng = rng();
        
        for epoch in 0..epochs {
            let mut shuffled = data.to_vec();
            shuffled.shuffle(&mut rng);
            
            let mut total_loss = 0.0;
            for &(input, target) in &shuffled {
                self.forward(input);
                total_loss += self.backward(target);
            }
            
            let avg_loss = total_loss / data.len() as Float;
            losses.push(avg_loss);
            
            if avg_loss < best_loss * 0.999 {
                best_loss = avg_loss;
                patience_counter = 0;
            } else {
                patience_counter += 1;
            }
            
            if patience_counter >= patience {
                return (losses, epoch);
            }
        }
        
        (losses, epochs)
    }
    
    pub fn evaluate(&mut self, data: &[(Float, Float)]) -> Float {
        let total_error: Float = data.iter()
            .map(|&(x, y)| {
                let pred = self.forward(x);
                (pred - y).powi(2)
            })
            .sum();
        total_error / data.len() as Float
    }
    
    pub fn param_count(&self) -> usize {
        let mut count = 0;
        for i in 0..self.weights.len() {
            count += self.weights[i].len() * self.weights[i][0].len();  // Weights
            count += self.biases[i].len();  // Biases
        }
        count
    }
}

/// Suite de tests rigoureuse
pub struct BenchmarkSuite {
    pub results: Vec<TestResult>,
}

impl BenchmarkSuite {
    pub fn new() -> Self {
        Self { results: Vec::new() }
    }
    
    /// Test sur une fonction avec les deux architectures
    pub fn compare_on_function<F>(
        &mut self,
        func_name: &str,
        func: F,
        start: Float,
        end: Float,
        n_train: usize,
        n_val: usize,
        max_epochs: usize,
        patience: usize,
    ) where
        F: Fn(Float) -> Float + Copy,
    {
        println!("\n{}", "=".repeat(70));
        println!("🔬 TEST COMPARATIF: {}", func_name);
        println!("{}", "=".repeat(70));
        
        // Génération des données
        let train_data: Vec<(Float, Float)> = (0..n_train)
            .map(|i| {
                let x = start + (end - start) * i as Float / n_train as Float;
                (x, func(x))
            })
            .collect();
        
        let val_data: Vec<(Float, Float)> = (0..n_val)
            .map(|i| {
                let x = start + (end - start) * i as Float / n_val as Float;
                (x, func(x))
            })
            .collect();
        
        // === Test 1: Réseau Hiérarchique ===
        println!("\n📊 Test 1: Réseau Hiérarchique (λ + MicroNeurons)");
        let config = NetworkConfig {
            internal_depth: 2,
            global_depth: 4,
            learning_rate: 0.001,
            momentum: 0.9,
            batch_size: 32,
            pruning_threshold: 0.0,
        };
        
        let mut hierarchical = HierarchicalNetwork::new(config);
        let h_params = hierarchical.param_count();
        println!("   Paramètres: {}", h_params);
        
        let start_time = Instant::now();
        let (h_losses, h_epochs) = hierarchical.train_batch(&train_data, max_epochs, patience);
        let h_time = start_time.elapsed().as_millis();
        
        let h_train_loss = *h_losses.last().unwrap_or(&0.0);
        let h_val_loss = hierarchical.evaluate(&val_data);
        let h_initial_loss = h_losses.first().unwrap_or(&1.0);
        let h_convergence = (h_initial_loss - h_train_loss) / h_epochs.max(1) as Float;
        let h_gen_gap = h_val_loss - h_train_loss;
        
        println!("   Epochs: {}, Train Loss: {:.6}, Val Loss: {:.6}", 
            h_epochs, h_train_loss, h_val_loss);
        println!("   Temps: {}ms, Convergence: {:.6}/epoch", h_time, h_convergence);
        
        self.results.push(TestResult {
            name: format!("Hierarchical_{}", func_name),
            epochs: h_epochs,
            final_train_loss: h_train_loss,
            final_val_loss: h_val_loss,
            training_time_ms: h_time,
            param_count: h_params,
            convergence_rate: h_convergence,
            stability_score: hierarchical.stability.metrics.stability_score,
            gradient_variance: hierarchical.stability.metrics.gradient_norm_variance,
            generalization_gap: h_gen_gap,
        });
        
        // === Test 2: MLP Standard ===
        println!("\n📊 Test 2: MLP Standard (même architecture)");
        let layer_sizes = vec![1, 16, 16, 16, 16, 1];  // ~même profondeur
        let mut mlp = StandardMLP::new(&layer_sizes);
        let mlp_params = mlp.param_count();
        println!("   Paramètres: {}", mlp_params);
        
        let start_time = Instant::now();
        let (mlp_losses, mlp_epochs) = mlp.train(&train_data, max_epochs, patience);
        let mlp_time = start_time.elapsed().as_millis();
        
        let mlp_train_loss = *mlp_losses.last().unwrap_or(&0.0);
        let mlp_val_loss = mlp.evaluate(&val_data);
        let mlp_initial_loss = mlp_losses.first().unwrap_or(&1.0);
        let mlp_convergence = (mlp_initial_loss - mlp_train_loss) / mlp_epochs.max(1) as Float;
        let mlp_gen_gap = mlp_val_loss - mlp_train_loss;
        
        println!("   Epochs: {}, Train Loss: {:.6}, Val Loss: {:.6}", 
            mlp_epochs, mlp_train_loss, mlp_val_loss);
        println!("   Temps: {}ms, Convergence: {:.6}/epoch", mlp_time, mlp_convergence);
        
        self.results.push(TestResult {
            name: format!("MLP_Standard_{}", func_name),
            epochs: mlp_epochs,
            final_train_loss: mlp_train_loss,
            final_val_loss: mlp_val_loss,
            training_time_ms: mlp_time,
            param_count: mlp_params,
            convergence_rate: mlp_convergence,
            stability_score: 0.0,  // Pas de monitoring
            gradient_variance: 0.0,
            generalization_gap: mlp_gen_gap,
        });
        
        // === Test 3: MLP Compact (même nombre de paramètres) ===
        println!("\n📊 Test 3: MLP Compact (~même paramètres)");
        let compact_sizes = vec![1, 36, 36, 1];  // ~1320 params
        let mut mlp_compact = StandardMLP::new(&compact_sizes);
        let compact_params = mlp_compact.param_count();
        println!("   Paramètres: {}", compact_params);
        
        let start_time = Instant::now();
        let (compact_losses, compact_epochs) = mlp_compact.train(&train_data, max_epochs, patience);
        let compact_time = start_time.elapsed().as_millis();
        
        let compact_train_loss = *compact_losses.last().unwrap_or(&0.0);
        let compact_val_loss = mlp_compact.evaluate(&val_data);
        let compact_initial_loss = compact_losses.first().unwrap_or(&1.0);
        let compact_convergence = (compact_initial_loss - compact_train_loss) / compact_epochs.max(1) as Float;
        let compact_gen_gap = compact_val_loss - compact_train_loss;
        
        println!("   Epochs: {}, Train Loss: {:.6}, Val Loss: {:.6}", 
            compact_epochs, compact_train_loss, compact_val_loss);
        println!("   Temps: {}ms, Convergence: {:.6}/epoch", compact_time, compact_convergence);
        
        self.results.push(TestResult {
            name: format!("MLP_Compact_{}", func_name),
            epochs: compact_epochs,
            final_train_loss: compact_train_loss,
            final_val_loss: compact_val_loss,
            training_time_ms: compact_time,
            param_count: compact_params,
            convergence_rate: compact_convergence,
            stability_score: 0.0,
            gradient_variance: 0.0,
            generalization_gap: compact_gen_gap,
        });
    }
    
    /// Génère un rapport comparatif détaillé
    pub fn generate_report(&self) -> String {
        let mut report = String::new();
        
        report.push_str("\n");
        report.push_str(&"=".repeat(80));
        report.push_str("\n");
        report.push_str("📊 RAPPORT COMPARATIF DÉTAILLÉ\n");
        report.push_str(&"=".repeat(80));
        report.push_str("\n\n");
        
        // Tableau récapitulatif
        report.push_str("┌─────────────────────────────┬──────────┬────────────┬────────────┬───────────┬──────────────┬────────────┐\n");
        report.push_str("│ Architecture                │ Params   │ Epochs     │ Train Loss │ Val Loss   │ Temps (ms)   │ Conv Rate  │\n");
        report.push_str("├─────────────────────────────┼──────────┼────────────┼────────────┼───────────┼──────────────┼────────────┤\n");
        
        for result in &self.results {
            report.push_str(&format!(
                "│ {:27} │ {:8} │ {:10} │ {:10.6} │ {:9.6} │ {:12} │ {:10.6} │\n",
                result.name.chars().take(27).collect::<String>(),
                result.param_count,
                result.epochs,
                result.final_train_loss,
                result.final_val_loss,
                result.training_time_ms,
                result.convergence_rate
            ));
        }
        
        report.push_str("└─────────────────────────────┴──────────┴────────────┴────────────┴───────────┴──────────────┴────────────┘\n\n");
        
        // Analyse par métrique
        report.push_str("📈 ANALYSE PAR MÉTRIQUE\n");
        report.push_str(&"-".repeat(80));
        report.push_str("\n\n");
        
        // Meilleur par catégorie
        let mut best_train = (&self.results[0].name, self.results[0].final_train_loss);
        let mut best_val = (&self.results[0].name, self.results[0].final_val_loss);
        let mut fastest = (&self.results[0].name, self.results[0].training_time_ms);
        let mut best_conv = (&self.results[0].name, self.results[0].convergence_rate);
        
        for result in &self.results {
            if result.final_train_loss < best_train.1 {
                best_train = (&result.name, result.final_train_loss);
            }
            if result.final_val_loss < best_val.1 {
                best_val = (&result.name, result.final_val_loss);
            }
            if result.training_time_ms < fastest.1 {
                fastest = (&result.name, result.training_time_ms);
            }
            if result.convergence_rate > best_conv.1 {
                best_conv = (&result.name, result.convergence_rate);
            }
        }
        
        report.push_str(&format!("🏆 Meilleure loss d'entraînement: {} ({:.6})\n", best_train.0, best_train.1));
        report.push_str(&format!("🏆 Meilleure loss de validation: {} ({:.6})\n", best_val.0, best_val.1));
        report.push_str(&format!("🏆 Plus rapide: {} ({}ms)\n", fastest.0, fastest.1));
        report.push_str(&format!("🏆 Meilleure convergence: {} ({:.6}/epoch)\n", best_conv.0, best_conv.1));
        
        // Analyse hiérarchique vs MLP
        report.push_str("\n📊 ANALYSE HIÉRARCHIQUE vs MLP\n");
        report.push_str(&"-".repeat(80));
        report.push_str("\n\n");
        
        let h_results: Vec<_> = self.results.iter()
            .filter(|r| r.name.contains("Hierarchical"))
            .collect();
        let mlp_results: Vec<_> = self.results.iter()
            .filter(|r| r.name.contains("MLP"))
            .collect();
        
        if !h_results.is_empty() && !mlp_results.is_empty() {
            let h_avg_train: Float = h_results.iter().map(|r| r.final_train_loss).sum::<Float>() / h_results.len() as Float;
            let mlp_avg_train: Float = mlp_results.iter().map(|r| r.final_train_loss).sum::<Float>() / mlp_results.len() as Float;
            
            let h_avg_val: Float = h_results.iter().map(|r| r.final_val_loss).sum::<Float>() / h_results.len() as Float;
            let mlp_avg_val: Float = mlp_results.iter().map(|r| r.final_val_loss).sum::<Float>() / mlp_results.len() as Float;
            
            let h_avg_time: u128 = h_results.iter().map(|r| r.training_time_ms).sum::<u128>() / h_results.len() as u128;
            let mlp_avg_time: u128 = mlp_results.iter().map(|r| r.training_time_ms).sum::<u128>() / mlp_results.len() as u128;
            
            report.push_str(&format!("Loss Train moyenne - Hiérarchique: {:.6}, MLP: {:.6}\n", h_avg_train, mlp_avg_train));
            report.push_str(&format!("Loss Val moyenne   - Hiérarchique: {:.6}, MLP: {:.6}\n", h_avg_val, mlp_avg_val));
            report.push_str(&format!("Temps moyen        - Hiérarchique: {}ms, MLP: {}ms\n", h_avg_time, mlp_avg_time));
            
            let train_diff = ((h_avg_train - mlp_avg_train) / mlp_avg_train) * 100.0;
            let val_diff = ((h_avg_val - mlp_avg_val) / mlp_avg_val) * 100.0;
            
            report.push_str(&format!("\nDifférence Train: {:.1}{} (négatif = meilleur)\n", train_diff, "%"));
            report.push_str(&format!("Différence Val:   {:.1}{} (négatif = meilleur)\n", val_diff, "%"));
        }
        
        report
    }
    
    /// Score global
    pub fn compute_global_score(&self) -> (Float, Float, Float) {
        let h_results: Vec<_> = self.results.iter()
            .filter(|r| r.name.contains("Hierarchical"))
            .collect();
        let mlp_results: Vec<_> = self.results.iter()
            .filter(|r| r.name.contains("MLP_Standard"))
            .collect();
        let compact_results: Vec<_> = self.results.iter()
            .filter(|r| r.name.contains("MLP_Compact"))
            .collect();
        
        let avg_score = |results: &[&TestResult]| -> Float {
            if results.is_empty() { return 0.0; }
            let loss_score: Float = results.iter().map(|r| 1.0 / (1.0 + r.final_val_loss)).sum::<Float>() / results.len() as Float;
            let time_score: Float = results.iter().map(|r| 1.0 / (1.0 + r.training_time_ms as Float / 1000.0)).sum::<Float>() / results.len() as Float;
            let conv_score: Float = results.iter().map(|r| r.convergence_rate.max(0.0)).sum::<Float>() / results.len() as Float;
            (loss_score * 0.5 + time_score * 0.3 + conv_score * 0.2) * 100.0
        };
        
        (avg_score(&h_results), avg_score(&mlp_results), avg_score(&compact_results))
    }
}

impl Default for BenchmarkSuite {
    fn default() -> Self {
        Self::new()
    }
}
