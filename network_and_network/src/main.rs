mod activation;
mod micro_neuron;
mod layer;
mod network;

use network::HierarchicalNetwork;
use std::f64::consts::{PI, E};

fn main() {
    println!(" RÉSEAU HIÉRARCHIQUE - NOUVELLE BATTERIE DE TESTS");
    
    // 1. TESTS FONCTIONS MATHÉMATIQUES NON-PÉRIODIQUES
    test_function("Fonction exponentielle", |x| x.exp(), -2.0, 2.0);
    test_function("Logarithme naturel", |x| if x > 0.0 { x.ln() } else { -10.0 }, 0.1, 5.0);
    test_function("Fonction sigmoïde", |x| 1.0 / (1.0 + (-x).exp()), -5.0, 5.0);
    test_function("Gaussienne", |x| (-x * x).exp(), -3.0, 3.0);
    test_function("Fonction tanh", |x| x.tanh(), -3.0, 3.0);
    
    // 2. TESTS FONCTIONS ALGÉBRIQUES
    test_function("Polynôme degré 3", |x| x*x*x - 2.0*x*x + x - 1.0, -3.0, 3.0);
    test_function("Fonction rationnelle", |x| (x + 1.0) / (x*x + 1.0), -4.0, 4.0);
    test_function("Racine carrée", |x| x.sqrt(), 0.0, 10.0);
    test_function("Fonction valeur absolue", |x| x.abs(), -4.0, 4.0);
    
    // 3. TESTS FONCTIONS COMPOSÉES COMPLEXES
    test_function("exp(sin(x))", |x| x.sin().exp(), 0.0, 4.0 * PI);
    test_function("sin(exp(x))", |x| x.exp().sin(), -2.0, 2.0);
    test_function("x * sin(1/x)", |x| if x == 0.0 { 0.0 } else { x * (1.0/x).sin() }, -1.0, 1.0);
    
    // 4. TESTS PROBLÈMES RÉELS
    test_function("Croissance logistique", |x| 1.0 / (1.0 + (-2.0 * x).exp()), -3.0, 3.0);
    test_function("Décroissance radioactive", |x| (-x).exp(), 0.0, 5.0);
    test_function("Onde stationnaire", |x| x.sin() * x.cos(), 0.0, 4.0 * PI);
    
    println!("\n NOUVELLE BATTERIE DE TESTS TERMINÉE !");
}

fn test_function<F>(name: &str, func: F, start: f64, end: f64) 
where 
    F: Fn(f64) -> f64,
{
    println!("\n TEST: {}", name);
    println!("{}", "=".repeat(50));
    
    // Configuration adaptée aux nouvelles fonctions
    let (learning_rate, momentum) = match name {
        s if s.contains("exp") && s.contains("sin") => (0.0003, 0.95),
        s if s.contains("Logarithme") => (0.0005, 0.9),
        s if s.contains("rationnelle") => (0.0004, 0.92),
        s if s.contains("absolue") => (0.001, 0.85),
        _ => (0.0008, 0.9),
    };
    
    let mut network = HierarchicalNetwork::new(learning_rate, momentum);
    
    // Génération de données adaptée
    let training_data = generate_adaptive_data(300, start, end, &func);
    let validation_data = generate_adaptive_data(80, start, end, &func);
    
    println!("Domaine: [{:.2}, {:.2}]", start, end);
    println!(" Données: {} train, {} validation", training_data.len(), validation_data.len());
    println!("  Config: LR={:.4}, Momentum={:.2}", learning_rate, momentum);
    
    // Entraînement avec monitoring amélioré
    let (train_losses, val_losses) = network.train_with_early_stopping(
        &training_data,
        &validation_data,
        2000,  // Réduction du nombre d'epochs
        100    // Patience réduite
    );
    
    // Évaluation détaillée
    let test_results = evaluate_performance(&mut network, start, end, &func, 25);
    
    // Analyse des résultats
    print_detailed_analysis(name, &test_results, &train_losses, &func, start, end);
}

// Génération de données adaptative
fn generate_adaptive_data<F>(num_points: usize, start: f64, end: f64, func: &F) -> Vec<(f64, f64)>
where 
    F: Fn(f64) -> f64,
{
    let mut data = Vec::new();
    
    // Points réguliers (60%)
    for i in 0..num_points * 3 / 5 {
        let x = start + (i as f64 / (num_points * 3 / 5) as f64) * (end - start);
        let y = func(x);
        data.push((x, y));
    }
    
    // Points concentrés aux zones de variation (20%)
    let critical_points = identify_critical_regions(start, end, func, num_points / 5);
    for &x in &critical_points {
        let y = func(x);
        data.push((x, y));
    }
    
    // Points aléatoires (20%)
    use rand::Rng;
    let mut rng = rand::rng();
    for _ in 0..num_points / 5 {
        let x = start + rng.random::<f64>() * (end - start);
        let y = func(x);
        data.push((x, y));
    }
    
    data
}

// Identification des régions critiques (fortes variations)
fn identify_critical_regions<F>(start: f64, end: f64, func: &F, num_points: usize) -> Vec<f64>
where 
    F: Fn(f64) -> f64,
{
    let mut critical_points = Vec::new();
    let step = (end - start) / 100.0;
    
    // Calcul approximatif de la dérivée
    for i in 1..99 {
        let x1 = start + (i as f64) * step;
        let x2 = x1 + step;
        let y1 = func(x1);
        let y2 = func(x2);
        let derivative = (y2 - y1) / step;
        
        // Points où la dérivée est importante
        if derivative.abs() > 1.0 {
            critical_points.push(x1);
        }
    }
    
    // Si pas assez de points critiques, ajouter des points uniformes
    while critical_points.len() < num_points {
        let ratio = critical_points.len() as f64 / num_points as f64;
        let x = start + ratio * (end - start);
        critical_points.push(x);
    }
    
    critical_points.into_iter().take(num_points).collect()
}

// Structure pour résultats détaillés
#[derive(Debug)]
struct TestResults {
    mean_error: f64,
    max_error: f64,
    critical_points: Vec<TestPoint>,
    domain_coverage: f64, // Couverture du domaine
    stability_score: f64, // Score de stabilité
}

#[derive(Debug, Clone)]
struct TestPoint {
    x: f64,
    expected: f64,
    predicted: f64,
    error: f64,
    region_type: String, // "plat", "variation", "singulier"
}

fn evaluate_performance<F>(
    network: &mut HierarchicalNetwork, 
    start: f64, 
    end: f64, 
    func: &F,
    num_points: usize
) -> TestResults 
where 
    F: Fn(f64) -> f64,
{
    let mut total_error = 0.0;
    let mut max_error: f64 = 0.0;
    let mut critical_points = Vec::new();
    let mut good_coverage = 0;
    
    for i in 0..num_points {
        let x = start + (i as f64 / (num_points - 1) as f64) * (end - start);
        let expected = func(x);
        let predicted = network.predict(x);
        let error = (predicted - expected).abs();
        
        total_error += error;
        max_error = max_error.max(error);
        
        // Classification des régions
        let region_type = classify_region(x, start, end, func);
        
        // Compter les bonnes prédictions
        if error < 0.1 * expected.abs().max(1.0) {
            good_coverage += 1;
        }
        
        // Garder les points problématiques pour analyse
        if error > 0.1 * expected.abs().max(1.0) {
            critical_points.push(TestPoint {
                x,
                expected,
                predicted,
                error,
                region_type,
            });
        }
    }
    
    let domain_coverage = good_coverage as f64 / num_points as f64;
    let stability_score = calculate_stability_score(&critical_points);
    
    TestResults {
        mean_error: total_error / num_points as f64,
        max_error,
        critical_points,
        domain_coverage,
        stability_score,
    }
}

fn classify_region<F>(x: f64, start: f64, end: f64, func: &F) -> String 
where 
    F: Fn(f64) -> f64,
{
    let step = (end - start) / 100.0;
    let x1 = (x - step).max(start);
    let x2 = (x + step).min(end);
    
    if x1 == x2 {
        return "bord".to_string();
    }
    
    let y1 = func(x1);
    let y2 = func(x2);
    let derivative = (y2 - y1) / (x2 - x1);
    
    if derivative.abs() < 0.1 {
        "plat".to_string()
    } else if derivative.abs() > 2.0 {
        "raide".to_string()
    } else if x.abs() < 0.01 && func(0.0).is_nan() {
        "singulier".to_string()
    } else {
        "variation".to_string()
    }
}

fn calculate_stability_score(critical_points: &[TestPoint]) -> f64 {
    if critical_points.is_empty() {
        return 1.0;
    }
    
    let mut stability = 1.0;
    for point in critical_points {
        // Pénalité pour les grandes erreurs
        if point.error > 1.0 {
            stability *= 0.5;
        }
        // Pénalité pour les régions singulières
        if point.region_type == "singulier" && point.error > 0.5 {
            stability *= 0.7;
        }
    }
    
    stability
}

fn print_detailed_analysis<F>(
    name: &str, 
    results: &TestResults, 
    train_losses: &[f64],
    func: &F,
    start: f64,
    end: f64,
) where 
    F: Fn(f64) -> f64,
{
    println!("\n ANALYSE DÉTAILLÉE: {}", name);
    println!("{}", "-".repeat(40));
    
    // Métriques principales
    println!("Erreur moyenne: {:.6}", results.mean_error);
    println!("Erreur maximale: {:.6}", results.max_error);
    println!("Couverture du domaine: {:.1}%", results.domain_coverage * 100.0);
    println!("Score de stabilité: {:.2}/1.0", results.stability_score);
    
    // Performance relative
    let range = calculate_function_range(func, start, end);
    let relative_error = results.mean_error / range;
    println!("Erreur relative: {:.2}%", relative_error * 100.0);
    
    // Analyse de convergence
    if let (Some(first), Some(last)) = (train_losses.first(), train_losses.last()) {
        let improvement = (first - last) / first * 100.0;
        println!("Amélioration: {:.1}%", improvement);
        
        // Classification de la performance
        let performance = classify_performance(results.mean_error, relative_error, improvement);
        println!("Performance: {}", performance);
    }
    
    // Analyse des points critiques
    if !results.critical_points.is_empty() {
        println!("\n POINTS CRITIQUES (top 3):");
        let mut by_region = std::collections::HashMap::new();
        for point in &results.critical_points {
            *by_region.entry(&point.region_type).or_insert(0) += 1;
        }
        
        for (region, count) in by_region {
            println!("  - {}: {} points", region, count);
        }
        
        // Afficher les pires prédictions
        let mut worst_points = results.critical_points.clone();
        worst_points.sort_by(|a, b| b.error.partial_cmp(&a.error).unwrap());
        
        for point in worst_points.iter().take(3) {
            println!("  {:.3} → Attendu: {:7.3}, Prédit: {:7.3}, Erreur: {:.3} ({})", 
                     point.x, point.expected, point.predicted, point.error, point.region_type);
        }
    } else {
        println!("\n Excellente couverture sur tout le domaine!");
    }
    
    // Recommandations
    print_recommendations(results, name);
}

fn calculate_function_range<F>(func: &F, start: f64, end: f64) -> f64 
where 
    F: Fn(f64) -> f64,
{
    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    
    for i in 0..100 {
        let x = start + (i as f64 / 99.0) * (end - start);
        let y = func(x);
        if y.is_finite() {
            min_val = min_val.min(y);
            max_val = max_val.max(y);
        }
    }
    
    (max_val - min_val).max(1.0) // Éviter la division par zéro
}

fn classify_performance(mean_error: f64, relative_error: f64, improvement: f64) -> String {
    if mean_error < 0.01 && relative_error < 0.05 && improvement > 90.0 {
        " EXCELLENT".to_string()
    } else if mean_error < 0.05 && relative_error < 0.1 && improvement > 80.0 {
        " TRÈS BON".to_string()
    } else if mean_error < 0.1 && relative_error < 0.2 && improvement > 60.0 {
        " CORRECT".to_string()
    } else if mean_error < 0.2 && relative_error < 0.4 && improvement > 40.0 {
        " MOYEN".to_string()
    } else {
        " INSUFFISANT".to_string()
    }
}

fn print_recommendations(results: &TestResults, function_name: &str) {
    println!("\n RECOMMANDATIONS:");
    
    if results.mean_error > 0.2 {
        println!("  - Architecture potentiellement insuffisante");
        println!("  - Essayer plus de neurones par couche");
    }
    
    if results.domain_coverage < 0.7 {
        println!("  - Données d'entraînement insuffisantes");
        println!("  - Augmenter l'échantillonnage dans les zones critiques");
    }
    
    if results.stability_score < 0.5 {
        println!("  - Problèmes de stabilité détectés");
        println!("  - Vérifier l'initialisation et le clipping des gradients");
    }
    
    if function_name.contains("exp") || function_name.contains("log") {
        println!("  - Fonction à croissance rapide détectée");
        println!("  - Learning rate plus petit recommandé");
    }
}

// Fonction utilitaire pour visualisation
fn print_function_comparison<F>(network: &mut HierarchicalNetwork, func: &F, start: f64, end: f64)
where 
    F: Fn(f64) -> f64,
{
    println!("\n COMPARAISON FONCTION RÉELLE vs PRÉDITE:");
    let points = 10;
    for i in 0..points {
        let x = start + (i as f64 / (points - 1) as f64) * (end - start);
        let expected = func(x);
        let predicted = network.predict(x);
        let error = (predicted - expected).abs();
        
        println!("  x={:5.2} | Réel: {:7.3} | Prédit: {:7.3} | Err: {:.3}", 
                 x, expected, predicted, error);
    }
}