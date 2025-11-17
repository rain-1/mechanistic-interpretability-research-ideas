# Causal Interventions Research Ideas

## Overview

Observing correlations in neural networks is insufficient - we need causal evidence to validate mechanistic claims. Causal interventions allow us to test "if we change X, does Y change as predicted?" This research area focuses on developing principled intervention methods and using them to validate interpretability hypotheses.

## Research Ideas

### 1. Activation Steering

**Motivation**: If we understand what features or circuits do, we should be able to control model behavior by directly manipulating activations. This both validates our understanding and provides practical control mechanisms.

**Research Proposal**:
- Develop precise methods to steer model behavior via activation manipulation
- Understand what kinds of steering are possible and impossible
- Build safety applications (steering away from harmful outputs)
- Create tools for targeted model editing

**Methodology**:

**Basic Activation Steering**:
```python
def steer_model_behavior(model, steering_vector, layer, strength=1.0):
    """
    Modify model activations to steer behavior
    """
    def steering_hook(module, input, output):
        # Add steering vector to activations
        return output + strength * steering_vector

    # Register hook
    handle = model.layers[layer].register_forward_hook(steering_hook)

    return model, handle

def find_steering_vector(model, target_behavior, source_behavior, layer):
    """
    Find activation vector that steers from source to target behavior
    """
    # Collect activations for target behavior
    target_activations = collect_activations(
        model, layer, examples_of(target_behavior)
    )

    # Collect activations for source behavior
    source_activations = collect_activations(
        model, layer, examples_of(source_behavior)
    )

    # Compute difference (simple approach)
    steering_vector = target_activations.mean(0) - source_activations.mean(0)

    # Could also use more sophisticated methods:
    # - PCA to find direction of maximum difference
    # - Classifier-based methods
    # - Optimization-based approaches

    return steering_vector
```

**Advanced Steering Techniques**:

**1. Multi-Layer Steering**
```python
def multi_layer_steering(model, target_behavior, layers, optimization_steps=100):
    """
    Optimize steering vectors across multiple layers simultaneously
    """
    # Initialize steering vectors
    steering_vectors = {
        layer: torch.randn(model.layer_dims[layer]) for layer in layers
    }

    optimizer = torch.optim.Adam(steering_vectors.values())

    for step in range(optimization_steps):
        # Apply steering
        steered_model = apply_multi_layer_steering(model, steering_vectors)

        # Measure how well we achieve target behavior
        loss = measure_behavior_distance(
            steered_model,
            target_behavior
        )

        # Optimize
        loss.backward()
        optimizer.step()

    return steering_vectors
```

**2. Conditional Steering**
```python
def conditional_steering(model, condition, target_behavior):
    """
    Steer only when specific conditions are met
    """
    def conditional_hook(module, input, output):
        # Check if condition is satisfied
        if satisfies_condition(input, condition):
            return output + steering_vector
        else:
            return output

    return model
```

**3. Fine-Grained Steering**
```python
def neuron_level_steering(model, neuron_manipulations):
    """
    Precisely control individual neurons
    """
    # neuron_manipulations: {(layer, neuron_idx): target_value}

    def precise_hook(module, input, output):
        modified_output = output.clone()

        for (layer, neuron), value in neuron_manipulations.items():
            if module.name == layer:
                # Set specific neuron to target value
                modified_output[:, neuron] = value

        return modified_output

    return model
```

**Applications**:

**Safety: Steering Away from Harmful Outputs**
```python
def safety_steering(model, harmful_behavior):
    """
    Modify model to avoid harmful behaviors
    """
    # Find activation patterns associated with harmful behavior
    harmful_activations = collect_activations_for(model, harmful_behavior)

    # Find steering direction that moves away from these
    safety_vector = -harmful_activations.mean(0)

    # Apply steering
    safe_model = steer_model_behavior(model, safety_vector, layer='middle')

    # Validate
    test_harmful_examples = generate_test_cases(harmful_behavior)
    success_rate = measure_avoidance(safe_model, test_harmful_examples)

    return safe_model, success_rate
```

**Debugging: Fixing Specific Errors**
```python
def fix_specific_error(model, error_pattern, correct_pattern):
    """
    Use steering to fix specific model errors
    """
    # Identify where error pattern differs from correct
    error_acts = get_activations(model, error_pattern)
    correct_acts = get_activations(model, correct_pattern)

    # Find correction vector
    correction = correct_acts - error_acts

    # Apply targeted correction
    fixed_model = apply_correction(model, correction)

    return fixed_model
```

**Key Research Questions**:
- How precisely can we control model behavior through steering?
- What behaviors can/cannot be steered?
- How does steering interact with model capabilities?
- Can steering be made robust across inputs?

**Expected Outcomes**:
- Toolkit for precise model behavior control
- Understanding of steering limitations
- Safety applications
- Model editing techniques

---

### 2. Counterfactual Circuit Analysis

**Motivation**: To prove a circuit implements a specific computation, we need to show what happens when we remove or modify it. Counterfactual analysis - "what would happen if we changed X?" - provides rigorous causal evidence.

**Research Proposal**:
- Develop comprehensive frameworks for circuit ablation studies
- Create methods to test circuit sufficiency and necessity
- Build tools for automated counterfactual testing
- Understand how circuits interact and compensate

**Methodology**:

**Circuit Ablation Framework**:
```python
class CircuitAblationStudy:
    def __init__(self, model, circuit, claimed_function):
        self.model = model
        self.circuit = circuit
        self.function = claimed_function

    def test_necessity(self, test_examples):
        """
        Test if circuit is necessary for function
        """
        # Baseline: intact model
        intact_performance = self.model(test_examples)
        function_present = evaluate_function(
            intact_performance,
            self.function
        )

        # Intervention: ablate circuit
        ablated_model = self.ablate_circuit()
        ablated_performance = ablated_model(test_examples)
        function_after_ablation = evaluate_function(
            ablated_performance,
            self.function
        )

        # Measure impact
        necessity_score = function_present - function_after_ablation

        return {
            'necessary': necessity_score > threshold,
            'necessity_score': necessity_score,
            'function_before': function_present,
            'function_after': function_after_ablation
        }

    def test_sufficiency(self, test_examples):
        """
        Test if circuit alone is sufficient for function
        """
        # Extract only this circuit
        isolated_model = self.isolate_circuit()

        # Test if isolated circuit reproduces function
        isolated_performance = isolated_model(test_examples)
        function_in_isolation = evaluate_function(
            isolated_performance,
            self.function
        )

        # Compare to full model
        full_performance = self.model(test_examples)
        function_in_full = evaluate_function(
            full_performance,
            self.function
        )

        sufficiency_score = function_in_isolation / function_in_full

        return {
            'sufficient': sufficiency_score > threshold,
            'sufficiency_score': sufficiency_score,
            'isolated_function': function_in_isolation,
            'full_function': function_in_full
        }

    def ablate_circuit(self):
        """
        Create model with circuit removed
        """
        # Multiple ablation strategies
        strategies = {
            'zero_ablation': self.zero_ablate(),
            'mean_ablation': self.mean_ablate(),
            'resample_ablation': self.resample_ablate(),
            'noising_ablation': self.noising_ablate()
        }

        return strategies

    def zero_ablate(self):
        """Set circuit activations to zero"""
        model = copy.deepcopy(self.model)

        def ablation_hook(module, input, output):
            output = output.clone()
            for neuron in self.circuit.neurons:
                output[:, neuron] = 0
            return output

        register_hooks(model, ablation_hook)
        return model

    def mean_ablate(self):
        """Replace circuit activations with mean values"""
        # Compute mean activations
        mean_acts = compute_mean_activations(self.model, self.circuit)

        def ablation_hook(module, input, output):
            output = output.clone()
            for neuron in self.circuit.neurons:
                output[:, neuron] = mean_acts[neuron]
            return output

        model = copy.deepcopy(self.model)
        register_hooks(model, ablation_hook)
        return model
```

**Advanced Counterfactual Methods**:

**1. Activation Patching**
```python
def activation_patching(model, circuit, clean_input, corrupted_input):
    """
    Patch activations from clean run into corrupted run
    to identify critical components
    """
    # Run on clean input, save activations
    clean_activations = {}

    def save_hook(name):
        def hook(module, input, output):
            clean_activations[name] = output.clone()
        return hook

    # Register hooks to save clean activations
    handles = register_save_hooks(model, save_hook)

    with torch.no_grad():
        clean_output = model(clean_input)

    # Remove save hooks
    remove_hooks(handles)

    # Now patch in clean activations during corrupted run
    def patch_hook(name):
        def hook(module, input, output):
            # Replace corrupted activations with clean ones
            return clean_activations[name]
        return hook

    # Test patching each component
    patching_results = {}

    for component in circuit.components:
        # Patch just this component
        handle = register_patch_hook(model, component, patch_hook)

        # Run on corrupted input
        patched_output = model(corrupted_input)

        # Measure recovery of clean behavior
        recovery = measure_recovery(patched_output, clean_output)

        patching_results[component] = recovery

        # Remove patch hook
        handle.remove()

    return patching_results
```

**2. Causal Tracing**
```python
def causal_tracing(model, input_position, circuit):
    """
    Trace causal pathways from input to output through circuit
    """
    # Create corrupted input (e.g., replace token at position)
    clean_input = input
    corrupted_input = corrupt_at_position(input, input_position)

    # Patch activations at different layers
    layers = model.get_all_layers()

    tracing_matrix = np.zeros((len(layers), len(circuit.components)))

    for layer_idx, layer in enumerate(layers):
        for comp_idx, component in enumerate(circuit.components):
            # Patch just this component at this layer
            recovery = patch_and_measure_recovery(
                model,
                layer,
                component,
                clean_input,
                corrupted_input
            )

            tracing_matrix[layer_idx, comp_idx] = recovery

    # Visualize causal flow
    visualize_causal_trace(tracing_matrix)

    return tracing_matrix
```

**3. Counterfactual Circuit Combination**
```python
def test_circuit_combination(model, circuit_a, circuit_b, joint_function):
    """
    Test how two circuits interact
    """
    # Test circuits individually
    result_a = test_circuit_alone(model, circuit_a)
    result_b = test_circuit_alone(model, circuit_b)

    # Test circuits together
    result_both = test_circuits_together(model, circuit_a, circuit_b)

    # Test different combinations
    tests = {
        'additive': result_both == result_a + result_b,
        'multiplicative': result_both == result_a * result_b,
        'independent': result_both == independent_combination(result_a, result_b),
        'interfering': result_both < min(result_a, result_b),
        'synergistic': result_both > result_a + result_b
    }

    interaction_type = identify_interaction_type(tests)

    return {
        'interaction_type': interaction_type,
        'individual_results': (result_a, result_b),
        'joint_result': result_both
    }
```

**Expected Outcomes**:
- Rigorous validation methods for circuit hypotheses
- Understanding of circuit interactions
- Tools for automated counterfactual testing
- Best practices for causal interpretability research

---

### 3. Gradient-Based Causal Tracing

**Motivation**: Gradients naturally encode causal relationships - they tell us how output changes when we change input. Leveraging gradients can make causal analysis more efficient and scalable.

**Research Proposal**:
- Develop gradient-based methods for causal tracing
- Create efficient alternatives to activation patching
- Build tools for large-scale causal analysis
- Understand when gradients accurately reflect causality

**Methodology**:

**Gradient-Based Attribution**:
```python
def gradient_attribution(model, input, output_neuron):
    """
    Use gradients to identify causally important components
    """
    # Enable gradient tracking
    input.requires_grad = True

    # Forward pass
    output = model(input)

    # Compute gradient of output neuron w.r.t. all activations
    gradients = {}

    for name, layer in model.named_modules():
        if hasattr(layer, 'activations'):
            grad = torch.autograd.grad(
                output[:, output_neuron],
                layer.activations,
                create_graph=True
            )[0]

            gradients[name] = grad

    # Identify high-gradient components
    important_components = find_high_gradient_components(gradients)

    return important_components
```

**Integrated Gradients for Circuits**:
```python
def integrated_gradients_circuit_analysis(model, circuit, input, baseline):
    """
    Use integrated gradients to measure circuit importance
    """
    # Create interpolation path from baseline to input
    alphas = torch.linspace(0, 1, steps=50)

    integrated_grads = 0

    for alpha in alphas:
        # Interpolated input
        interpolated_input = baseline + alpha * (input - baseline)
        interpolated_input.requires_grad = True

        # Forward pass
        output = model(interpolated_input)

        # Backward pass through circuit
        circuit_output = extract_circuit_output(model, circuit)

        # Gradient
        grad = torch.autograd.grad(
            circuit_output,
            interpolated_input
        )[0]

        integrated_grads += grad

    # Average and scale
    integrated_grads = integrated_grads * (input - baseline) / len(alphas)

    # Measure attribution
    attribution = integrated_grads.sum()

    return attribution
```

**Gradient-Based Circuit Discovery**:
```python
def discover_circuits_via_gradients(model, behavior, examples):
    """
    Use gradient flow to identify circuits for behavior
    """
    # Measure gradient flow through model
    gradient_flow = measure_gradient_flow(model, behavior, examples)

    # Identify high-gradient pathways
    candidate_circuits = []

    for layer in model.layers:
        # Find neurons with high gradient flow
        high_gradient_neurons = find_high_gradient_neurons(
            gradient_flow, layer, threshold=0.8
        )

        # Trace connections
        circuit = trace_circuit_from_neurons(
            model, high_gradient_neurons
        )

        # Validate with ablation
        if validate_circuit(model, circuit, behavior):
            candidate_circuits.append(circuit)

    return candidate_circuits
```

**Comparing Gradient and Intervention Methods**:
```python
def compare_causal_methods(model, circuit, behavior):
    """
    Compare gradient-based and intervention-based causal analysis
    """
    # Gradient-based importance
    gradient_importance = gradient_attribution(model, circuit, behavior)

    # Intervention-based importance
    intervention_importance = ablation_importance(model, circuit, behavior)

    # Compare
    correlation = compute_correlation(
        gradient_importance,
        intervention_importance
    )

    agreement = compute_agreement(
        gradient_importance,
        intervention_importance
    )

    return {
        'correlation': correlation,
        'agreement': agreement,
        'gradient_ranking': rank_components(gradient_importance),
        'intervention_ranking': rank_components(intervention_importance)
    }
```

**Key Research Questions**:
- When do gradients accurately reflect causal importance?
- Can gradients replace expensive interventions?
- What are failure modes of gradient-based causal analysis?
- How to combine gradients and interventions optimally?

**Expected Outcomes**:
- Fast gradient-based causal tracing tools
- Understanding of gradient-causality relationship
- Hybrid methods combining gradients and interventions
- Scalable causal analysis for large models

---

### 4. Interchange Interventions

**Motivation**: If we understand what a circuit computes, we should be able to swap it with another circuit computing the same function. Interchange interventions test whether our understanding generalizes.

**Research Proposal**:
- Develop methods to swap circuit components between models
- Test if circuits are truly modular and interchangeable
- Understand what determines interchangeability
- Build libraries of reusable circuit components

**Methodology**:

**Basic Circuit Interchange**:
```python
def interchange_circuits(model_a, model_b, circuit_type):
    """
    Swap circuits between two models
    """
    # Identify circuit in model A
    circuit_a = identify_circuit(model_a, circuit_type)

    # Identify corresponding circuit in model B
    circuit_b = identify_circuit(model_b, circuit_type)

    # Create hybrid models
    model_a_with_b_circuit = replace_circuit(model_a, circuit_a, circuit_b)
    model_b_with_a_circuit = replace_circuit(model_b, circuit_b, circuit_a)

    # Test functionality
    results = {
        'model_a_performance': test_model(model_a, circuit_type),
        'model_b_performance': test_model(model_b, circuit_type),
        'model_a_with_b': test_model(model_a_with_b_circuit, circuit_type),
        'model_b_with_a': test_model(model_b_with_a_circuit, circuit_type)
    }

    # Measure interchange success
    interchange_success = (
        results['model_a_with_b'] >= results['model_a_performance'] * 0.9 and
        results['model_b_with_a'] >= results['model_b_performance'] * 0.9
    )

    return results, interchange_success
```

**Feature-Level Interchange**:
```python
def interchange_features(model, feature_a, feature_b, test_input):
    """
    Swap feature representations and observe effect
    """
    # Run on test input normally
    normal_output = model(test_input)

    # Swap feature activations
    def interchange_hook(module, input, output):
        output = output.clone()

        # Swap activation values
        temp = output[:, feature_a].clone()
        output[:, feature_a] = output[:, feature_b]
        output[:, feature_b] = temp

        return output

    # Run with interchange
    handle = register_hook(model, interchange_hook)
    swapped_output = model(test_input)
    handle.remove()

    # Analyze effect
    effect = analyze_output_change(normal_output, swapped_output)

    return effect
```

**Cross-Architecture Interchange**:
```python
def cross_architecture_interchange(transformer_model, cnn_model, function):
    """
    Test if circuits implementing same function can interchange across architectures
    """
    # Find circuit in transformer
    transformer_circuit = find_circuit(transformer_model, function)

    # Find circuit in CNN
    cnn_circuit = find_circuit(cnn_model, function)

    # Attempt to create functional equivalent in opposite architecture
    transformer_to_cnn = translate_circuit(
        transformer_circuit,
        source_arch='transformer',
        target_arch='cnn'
    )

    # Test if translation works
    success = test_circuit_equivalence(
        cnn_circuit,
        transformer_to_cnn,
        function
    )

    return success
```

**Applications**:

**Model Surgery**
```python
def surgical_model_improvement(model, better_circuit, function):
    """
    Improve model by transplanting better circuit
    """
    # Find model's current circuit for function
    current_circuit = identify_circuit(model, function)

    # Replace with better circuit
    improved_model = replace_circuit(model, current_circuit, better_circuit)

    # Validate improvement
    performance_before = evaluate(model, function)
    performance_after = evaluate(improved_model, function)

    improvement = performance_after - performance_before

    return improved_model, improvement
```

**Circuit Debugging**
```python
def debug_via_interchange(broken_model, working_model, broken_behavior):
    """
    Identify broken circuit by interchanging with working version
    """
    # Try swapping different circuits
    for circuit_type in all_circuit_types:
        # Swap this circuit
        test_model = interchange_circuits(
            broken_model,
            working_model,
            circuit_type
        )

        # Check if this fixes the issue
        if is_fixed(test_model, broken_behavior):
            return {
                'broken_circuit': circuit_type,
                'fix': 'replace with working version'
            }

    return None
```

**Expected Outcomes**:
- Understanding of circuit modularity
- Methods for circuit transplantation
- Libraries of reusable circuits
- Model improvement through circuit surgery

---

## Cross-Cutting Infrastructure

**Validation Framework**: All intervention methods need rigorous validation
**Statistical Power**: Need sufficient test cases for reliable conclusions
**Reproducibility**: Interventions must be precisely described and reproducible
**Safety**: Interventions can break models - need safeguards

## Best Practices

1. **Always compare multiple ablation methods** (zero, mean, resample)
2. **Use large test sets** for statistical power
3. **Report effect sizes** not just significance
4. **Validate assumptions** (e.g., that gradients reflect causality)
5. **Document interventions** precisely for reproduction

## Implementation Timeline

**Months 1-2**: Core infrastructure (hooks, ablation utilities)
**Months 3-4**: Basic intervention methods
**Months 5-6**: Advanced techniques (patching, interchange)
**Months 7-8**: Validation and comparison studies
**Months 9-12**: Applications to real research questions

## Tools and Resources

**Essential Libraries**:
- PyTorch hooks for interventions
- TransformerLens for transformer analysis
- Captum for attribution
- Custom intervention utilities

**Compute**: Moderate - interventions are cheaper than training
**Best Models to Start**: GPT-2, small vision models
**Documentation**: Detailed intervention protocols essential
