//! Benchmark comparatif rigoureux entre architectures

use hierarchical_network::{BenchmarkSuite, CompetitiveNetwork, RobustNetwork, EnsembleNetwork, Float};
use std::time::Instant;

fn main() {
    println!("🔬 BENCHMARK COMPARATIF RIGOUREUX - VERSION AMÉLIORÉE");
    println!("======================================================\n");
    
    let mut suite = BenchmarkSuite::new();
    let start_total = Instant::now();
    
    // Test 1: Fonction exponentielle
    suite.compare_on_function(
        "exp(x)",
        |x| x.exp(),
        -2.0, 2.0,
        300, 100,
        500, 50
    );
    
    // Test 2: Fonction sinus
    suite.compare_on_function(
        "sin(x)",
        |x| x.sin(),
        -std::f32::consts::PI, std::f32::consts::PI,
        300, 100,
        500, 50
    );
    
    // Test 3: Fonction polynomiale
    suite.compare_on_function(
        "x³-x²+x",
        |x| x*x*x - x*x + x,
        -1.5, 1.5,
        300, 100,
        500, 50
    );
    
    // Test 4: Fonction logarithme
    suite.compare_on_function(
        "ln(x+2)",
        |x| (x + 2.0).ln(),
        0.1, 3.0,
        300, 100,
        500, 50
    );
    
    // Test 5: Fonction sigmoïde
    suite.compare_on_function(
        "sigmoid(2x)",
        |x| 1.0 / (1.0 + (-2.0 * x).exp()),
        -3.0, 3.0,
        300, 100,
        500, 50
    );
    
    // Test 6: Fonction valeur absolue
    suite.compare_on_function(
        "|x|",
        |x| x.abs(),
        -2.0, 2.0,
        300, 100,
        500, 50
    );
    
    let total_time = start_total.elapsed();
    
    // Génération du rapport
    println!("\n{}", suite.generate_report());
    
    // Score global
    let (h_score, mlp_score, compact_score) = suite.compute_global_score();
    println!("\n🏆 SCORES GLOBAUX (0-100)");
    println!("{}", "-".repeat(50));
    println!("   Réseau Hiérarchique:  {:.2}", h_score);
    println!("   MLP Standard:        {:.2}", mlp_score);
    println!("   MLP Compact:         {:.2}", compact_score);
    
    // === TEST DU RÉSEAU ROBUSTE ===
    println!("\n\n🚀 TEST DU RÉSEAU ROBUSTE (Skip + LayerNorm + Dropout)");
    println!("{}", "=".repeat(60));
    
    test_robust_network();
    
    // === TEST DE L'ENSEMBLE ===
    println!("\n\n🚀 TEST DE L'ENSEMBLE (3 modèles)");
    println!("{}", "=".repeat(60));
    
    test_ensemble();
    
    println!("\n⏱️  Temps total: {:?}", total_time);
}

fn test_robust_network() {
    println!("\n📊 Configuration: [1, 32, 32, 16, 1] avec Dropout 10%");
    let mut net = RobustNetwork::new(&[1, 32, 32, 16, 1], 0.1);
    println!("   {}", net.report());
    
    let test_functions: [(&str, Box<dyn Fn(Float) -> Float>, Float, Float); 4] = [
        ("exp(x)", Box::new(|x| x.exp()), -2.0, 2.0),
        ("sin(x)", Box::new(|x| x.sin()), -std::f32::consts::PI, std::f32::consts::PI),
        ("x³-x²+x", Box::new(|x| x*x*x - x*x + x), -1.5, 1.5),
        ("|x|", Box::new(|x| x.abs()), -2.0, 2.0),
    ];
    
    println!("\n{}", "=".repeat(60));
    println!("📊 RÉSULTATS RÉSEAU ROBUSTE");
    println!("{}", "=".repeat(60));
    
    for (name, func, start, end) in &test_functions {
        let train_data: Vec<(Float, Float)> = (0..300)
            .map(|i| {
                let x = start + (end - start) * i as Float / 300.0;
                (x, func(x))
            })
            .collect();
        
        let val_data: Vec<(Float, Float)> = (0..100)
            .map(|i| {
                let x = start + (end - start) * i as Float / 100.0;
                (x, func(x))
            })
            .collect();
        
        let start_time = std::time::Instant::now();
        let (losses, epochs) = net.train(&train_data, 500, 50, 32);
        let time_ms = start_time.elapsed().as_millis();
        
        let train_loss = losses.last().unwrap();
        let val_loss = net.evaluate(&val_data);
        
        println!("\n   {}:", name);
        println!("      Epochs: {}, Train Loss: {:.6}, Val Loss: {:.6}", epochs, train_loss, val_loss);
        println!("      Temps: {}ms", time_ms);
    }
}

fn test_ensemble() {
    println!("\n📊 Configuration: 3 modèles [1, 16, 16, 1]");
    let mut ensemble = EnsembleNetwork::new(3, &[1, 16, 16, 1], 0.1);
    println!("   {}", ensemble.report());
    
    let test_functions: [(&str, Box<dyn Fn(Float) -> Float>, Float, Float); 4] = [
        ("exp(x)", Box::new(|x| x.exp()), -2.0, 2.0),
        ("sin(x)", Box::new(|x| x.sin()), -std::f32::consts::PI, std::f32::consts::PI),
        ("x³-x²+x", Box::new(|x| x*x*x - x*x + x), -1.5, 1.5),
        ("|x|", Box::new(|x| x.abs()), -2.0, 2.0),
    ];
    
    println!("\n{}", "=".repeat(60));
    println!("📊 RÉSULTATS ENSEMBLE (3 modèles)");
    println!("{}", "=".repeat(60));
    
    for (name, func, start, end) in &test_functions {
        let train_data: Vec<(Float, Float)> = (0..300)
            .map(|i| {
                let x = start + (end - start) * i as Float / 300.0;
                (x, func(x))
            })
            .collect();
        
        let val_data: Vec<(Float, Float)> = (0..100)
            .map(|i| {
                let x = start + (end - start) * i as Float / 100.0;
                (x, func(x))
            })
            .collect();
        
        let start_time = std::time::Instant::now();
        let (_, epochs) = ensemble.train(&train_data, 300, 30, 32);
        let time_ms = start_time.elapsed().as_millis();
        
        let val_loss = ensemble.evaluate(&val_data);
        
        println!("\n   {}:", name);
        println!("      Epochs: {}, Val Loss: {:.6}", epochs, val_loss);
        println!("      Temps: {}ms", time_ms);
    }
}
