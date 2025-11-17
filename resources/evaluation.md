# Evaluation Frameworks for Mechanistic Interpretability

## Overview

How do we know if our interpretability findings are correct? This document outlines methods to evaluate and validate interpretability research.

## Core Evaluation Principles

### 1. Ground Truth Validation
When possible, compare to known ground truth

### 2. Causal Validation
Test predictions through interventions

### 3. Consistency Validation
Check if findings are consistent across methods/models

### 4. Predictive Validation
Use interpretability findings to predict behavior

---

## Evaluation Methods by Research Area

## Circuit Discovery Evaluation

### 1. Causal Necessity Test
**Question**: Is the circuit necessary for the behavior?

**Method**:
```python
def evaluate_circuit_necessity(model, circuit, behavior, test_set):
    """
    Measure how much behavior degrades when circuit is removed
    """
    # Baseline: intact model
    baseline_score = measure_behavior(model, behavior, test_set)

    # Ablated: circuit removed
    ablated_model = ablate_circuit(model, circuit)
    ablated_score = measure_behavior(ablated_model, behavior, test_set)

    # Compute necessity
    necessity = (baseline_score - ablated_score) / baseline_score

    return {
        'necessity_score': necessity,
        'significant': necessity > 0.5,  # Threshold
        'baseline': baseline_score,
        'ablated': ablated_score
    }
```

**Success Criteria**:
- Necessity score > 0.5: Circuit is important
- Necessity score > 0.8: Circuit is critical
- Statistical significance (p < 0.05)

---

### 2. Causal Sufficiency Test
**Question**: Is the circuit sufficient for the behavior?

**Method**:
```python
def evaluate_circuit_sufficiency(model, circuit, behavior, test_set):
    """
    Test if circuit alone can reproduce behavior
    """
    # Isolate circuit
    isolated_model = isolate_circuit(model, circuit)

    # Measure behavior in isolation
    isolated_score = measure_behavior(isolated_model, behavior, test_set)

    # Compare to full model
    full_score = measure_behavior(model, behavior, test_set)

    sufficiency = isolated_score / full_score

    return {
        'sufficiency_score': sufficiency,
        'sufficient': sufficiency > 0.7,
        'isolated': isolated_score,
        'full': full_score
    }
```

**Success Criteria**:
- Sufficiency score > 0.7: Circuit captures most of behavior
- Sufficiency score > 0.9: Circuit is nearly complete

---

### 3. Specificity Test
**Question**: Does the circuit only affect the claimed behavior?

**Method**:
```python
def evaluate_circuit_specificity(model, circuit, target_behavior, other_behaviors):
    """
    Test if circuit is specific to target behavior
    """
    # Ablate circuit
    ablated = ablate_circuit(model, circuit)

    # Measure impact on target
    target_impact = measure_impact(model, ablated, target_behavior)

    # Measure impact on other behaviors
    other_impacts = [
        measure_impact(model, ablated, behavior)
        for behavior in other_behaviors
    ]

    # Circuit is specific if it mainly affects target
    specificity = target_impact / (target_impact + sum(other_impacts))

    return {
        'specificity_score': specificity,
        'specific': specificity > 0.7,
        'target_impact': target_impact,
        'other_impacts': other_impacts
    }
```

---

### 4. Cross-Model Validation
**Question**: Does the circuit appear in other models?

**Method**:
```python
def cross_model_validation(circuit_description, models):
    """
    Test if circuit generalizes across models
    """
    found_in = []

    for model in models:
        # Try to find analogous circuit
        candidate = find_analogous_circuit(model, circuit_description)

        if candidate is not None:
            # Validate it implements same function
            if validates(candidate, circuit_description.function):
                found_in.append(model.name)

    generalization = len(found_in) / len(models)

    return {
        'generalization_score': generalization,
        'found_in_models': found_in,
        'universal': generalization > 0.8
    }
```

---

## Feature Analysis Evaluation

### 1. Interpretability Score
**Question**: How interpretable is a feature?

**Method**:
```python
def evaluate_feature_interpretability(feature, model, dataset):
    """
    Score feature interpretability
    """
    # Get maximally activating examples
    max_examples = find_max_activating(feature, model, dataset, k=20)

    # Compute coherence
    coherence = measure_semantic_coherence(max_examples)

    # Test human interpretability
    human_score = get_human_rating(max_examples)

    # Compute selectivity
    selectivity = measure_selectivity(feature, model, dataset)

    # Aggregate
    interpretability = (coherence + human_score + selectivity) / 3

    return {
        'interpretability_score': interpretability,
        'coherence': coherence,
        'human_rating': human_score,
        'selectivity': selectivity
    }
```

**Metrics**:
- **Coherence**: Do max-activating examples share semantic properties?
- **Human rating**: Can humans understand what feature detects?
- **Selectivity**: Does feature activate narrowly or broadly?

---

### 2. Polysemanticity Score
**Question**: How polysemantic is a neuron?

**Method**:
```python
def evaluate_polysemanticity(neuron, model, dataset):
    """
    Measure degree of polysemanticity
    """
    # Get diverse max-activating examples
    max_examples = find_diverse_max_activating(neuron, model, dataset, k=100)

    # Cluster by semantics
    clusters = cluster_by_semantics(max_examples)

    # Number of distinct clusters = number of features
    n_features = estimate_n_clusters(clusters)

    # Compute polysemanticity
    polysemanticity = n_features / expected_monosemantic_features  # Usually 1

    return {
        'polysemanticity_score': polysemanticity,
        'n_features': n_features,
        'monosemantic': polysemanticity < 1.5,
        'highly_polysemantic': polysemanticity > 3
    }
```

---

### 3. Decomposition Quality
**Question**: How well does decomposition recover features?

**Method**:
```python
def evaluate_decomposition(original_activations, decomposed_features):
    """
    Evaluate quality of feature decomposition
    """
    # Reconstruction error
    reconstructed = reconstruct_from_features(decomposed_features)
    reconstruction_error = mse(original_activations, reconstructed)

    # Sparsity (are features actually sparse?)
    sparsity = measure_sparsity(decomposed_features)

    # Interpretability improvement
    original_interp = measure_interpretability(original_activations)
    decomposed_interp = measure_interpretability(decomposed_features)

    improvement = decomposed_interp - original_interp

    return {
        'reconstruction_error': reconstruction_error,
        'sparsity': sparsity,
        'interpretability_improvement': improvement,
        'quality_score': combine_metrics(
            reconstruction_error,
            sparsity,
            improvement
        )
    }
```

---

## Training Dynamics Evaluation

### 1. Circuit Formation Detection
**Question**: Did we correctly identify when a circuit formed?

**Method**:
```python
def evaluate_formation_detection(detected_step, ground_truth_checkpoints):
    """
    Validate detected circuit formation timing
    """
    # Test circuit at detected step
    circuit_at_detected = get_circuit_at_step(detected_step)
    strength_at_detected = measure_circuit_strength(circuit_at_detected)

    # Test slightly before
    circuit_before = get_circuit_at_step(detected_step - 1000)
    strength_before = measure_circuit_strength(circuit_before)

    # Test slightly after
    circuit_after = get_circuit_at_step(detected_step + 1000)
    strength_after = measure_circuit_strength(circuit_after)

    # Should see jump at detected step
    has_jump = (strength_at_detected > strength_before * 1.5) and \
               (strength_after >= strength_at_detected * 0.9)

    return {
        'valid_detection': has_jump,
        'strength_before': strength_before,
        'strength_at': strength_at_detected,
        'strength_after': strength_after
    }
```

---

### 2. Phase Transition Detection
**Question**: Did we correctly identify a phase transition?

**Method**:
```python
def evaluate_phase_transition(detected_transition, metric_timeline):
    """
    Validate detected phase transition
    """
    # Extract metric values before, during, after
    before_window = metric_timeline[detected_transition-1000:detected_transition]
    after_window = metric_timeline[detected_transition:detected_transition+1000]

    # Measure change
    before_mean = np.mean(before_window)
    after_mean = np.mean(after_window)

    # Effect size
    effect_size = (after_mean - before_mean) / np.std(before_window)

    # Should see large effect
    is_significant = effect_size > 2.0  # 2 standard deviations

    return {
        'valid_transition': is_significant,
        'effect_size': effect_size,
        'before_mean': before_mean,
        'after_mean': after_mean
    }
```

---

## Automated Interpretability Evaluation

### 1. Explanation Quality
**Question**: How good are automated explanations?

**Method**:
```python
def evaluate_explanation_quality(explanation, neuron, test_set):
    """
    Score quality of automated neuron explanation
    """
    # Predictive accuracy
    predictions = predict_from_explanation(explanation, test_set)
    actual = get_neuron_activations(neuron, test_set)
    accuracy = correlation(predictions, actual)

    # Human agreement
    human_explanations = get_human_explanations(neuron)
    human_agreement = measure_agreement(explanation, human_explanations)

    # Testability
    testability = measure_testability(explanation)

    quality = (accuracy + human_agreement + testability) / 3

    return {
        'quality_score': quality,
        'predictive_accuracy': accuracy,
        'human_agreement': human_agreement,
        'testability': testability
    }
```

---

### 2. Hypothesis Validation
**Question**: Is automatically generated hypothesis correct?

**Method**:
```python
def evaluate_hypothesis(hypothesis, model):
    """
    Validate automatically generated hypothesis
    """
    # Generate tests from hypothesis
    tests = generate_tests_from_hypothesis(hypothesis)

    # Run tests
    results = run_tests(tests, model)

    # Measure success rate
    success_rate = sum(results) / len(results)

    # Compare to alternative hypotheses
    alternatives = generate_alternative_hypotheses(hypothesis)
    alternative_scores = [
        test_hypothesis(alt, model) for alt in alternatives
    ]

    # Hypothesis is good if it beats alternatives
    beats_alternatives = success_rate > max(alternative_scores)

    return {
        'success_rate': success_rate,
        'beats_alternatives': beats_alternatives,
        'test_results': results
    }
```

---

## Meta-Evaluation

### Evaluating Evaluation Methods

**Question**: Are our evaluation methods reliable?

**Method**:
```python
def meta_evaluate(evaluation_method, synthetic_examples):
    """
    Test evaluation method on synthetic examples with known ground truth
    """
    results = []

    for example in synthetic_examples:
        # example.ground_truth is known
        # example.model is synthetic model

        # Apply evaluation method
        evaluation_result = evaluation_method(example.model)

        # Compare to ground truth
        correct = (evaluation_result == example.ground_truth)

        results.append({
            'correct': correct,
            'evaluation_result': evaluation_result,
            'ground_truth': example.ground_truth
        })

    # Compute metrics
    accuracy = sum(r['correct'] for r in results) / len(results)

    return {
        'evaluation_accuracy': accuracy,
        'reliable': accuracy > 0.9,
        'detailed_results': results
    }
```

---

## Statistical Rigor

### Multiple Testing Correction
When testing many hypotheses, correct for multiple comparisons:

```python
from statsmodels.stats.multitest import multipletests

def correct_multiple_testing(p_values, method='fdr_bh'):
    """
    Apply multiple testing correction
    """
    # Benjamini-Hochberg FDR control
    rejected, corrected_p, _, _ = multipletests(
        p_values,
        alpha=0.05,
        method=method
    )

    return {
        'original_p': p_values,
        'corrected_p': corrected_p,
        'significant': rejected
    }
```

---

### Effect Size Reporting
Always report effect sizes, not just p-values:

```python
def compute_effect_size(baseline, intervention):
    """
    Compute Cohen's d effect size
    """
    mean_diff = np.mean(intervention) - np.mean(baseline)
    pooled_std = np.sqrt((np.var(baseline) + np.var(intervention)) / 2)

    cohens_d = mean_diff / pooled_std

    interpretation = {
        'small': cohens_d > 0.2,
        'medium': cohens_d > 0.5,
        'large': cohens_d > 0.8
    }

    return {
        'effect_size': cohens_d,
        'interpretation': interpretation
    }
```

---

### Confidence Intervals
Report uncertainty in estimates:

```python
def compute_confidence_interval(data, confidence=0.95):
    """
    Bootstrap confidence interval
    """
    bootstrap_means = []

    for _ in range(1000):
        sample = np.random.choice(data, size=len(data), replace=True)
        bootstrap_means.append(np.mean(sample))

    lower = np.percentile(bootstrap_means, (1 - confidence) / 2 * 100)
    upper = np.percentile(bootstrap_means, (1 + confidence) / 2 * 100)

    return {
        'mean': np.mean(data),
        'ci_lower': lower,
        'ci_upper': upper,
        'confidence': confidence
    }
```

---

## Reporting Standards

### Minimal Reporting Requirements

When publishing interpretability findings, include:

1. **Method Description**
   - Exact procedure used
   - All hyperparameters
   - Software versions

2. **Validation Results**
   - Multiple validation methods
   - Statistical significance
   - Effect sizes
   - Confidence intervals

3. **Limitations**
   - Known failure modes
   - Assumptions made
   - Generalization boundaries

4. **Reproducibility**
   - Code availability
   - Random seeds
   - Computational requirements

### Checklist
```python
INTERPRETABILITY_REPORTING_CHECKLIST = {
    'method': {
        'description': 'Detailed method description',
        'hyperparameters': 'All parameters specified',
        'software': 'Versions documented'
    },
    'validation': {
        'causal_tests': 'Ablation/intervention results',
        'statistics': 'p-values and effect sizes',
        'cross_validation': 'Multiple test sets',
        'alternative_methods': 'Compared to alternatives'
    },
    'transparency': {
        'failures': 'Failure cases documented',
        'limitations': 'Limitations stated',
        'assumptions': 'Assumptions explicit'
    },
    'reproducibility': {
        'code': 'Code available',
        'data': 'Data accessible',
        'seeds': 'Random seeds fixed',
        'hardware': 'Compute requirements stated'
    }
}
```

---

## Common Pitfalls

### 1. Over-Interpreting Correlations
**Problem**: Observing correlation, claiming causation

**Solution**: Always validate with interventions

### 2. Cherry-Picking Examples
**Problem**: Showing only positive examples

**Solution**: Report systematic metrics on full test sets

### 3. Ignoring Null Results
**Problem**: Only reporting successful findings

**Solution**: Document what didn't work

### 4. Insufficient Statistical Power
**Problem**: Small test sets, unreliable conclusions

**Solution**: Power analysis, adequate sample sizes

### 5. No Baselines
**Problem**: Can't tell if results are meaningful

**Solution**: Compare to random, simple baselines

---

## Validation Workflow

```python
class InterpretabilityValidation:
    """
    Standard validation workflow for interpretability findings
    """

    def __init__(self, finding, model, dataset):
        self.finding = finding
        self.model = model
        self.dataset = dataset

    def validate(self):
        """
        Run full validation pipeline
        """
        results = {}

        # 1. Causal validation
        results['causal'] = self.causal_validation()

        # 2. Statistical validation
        results['statistical'] = self.statistical_validation()

        # 3. Cross-model validation
        results['cross_model'] = self.cross_model_validation()

        # 4. Predictive validation
        results['predictive'] = self.predictive_validation()

        # Aggregate
        overall_confidence = self.compute_confidence(results)

        return {
            'results': results,
            'confidence': overall_confidence,
            'validated': overall_confidence > 0.8
        }

    def causal_validation(self):
        """Intervention-based validation"""
        # Implement causal tests
        pass

    def statistical_validation(self):
        """Statistical significance testing"""
        # Implement statistical tests
        pass

    def cross_model_validation(self):
        """Test on different models"""
        # Implement cross-model tests
        pass

    def predictive_validation(self):
        """Test predictions from finding"""
        # Implement predictive tests
        pass

    def compute_confidence(self, results):
        """Aggregate validation results into confidence score"""
        # Weight different validation methods
        weights = {
            'causal': 0.4,
            'statistical': 0.2,
            'cross_model': 0.2,
            'predictive': 0.2
        }

        confidence = sum(
            weights[k] * results[k]['score']
            for k in weights.keys()
        )

        return confidence
```

---

## Conclusion

Good evaluation is what separates interpretability science from interpretability storytelling. Always validate claims rigorously before accepting them as fact.
