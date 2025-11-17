# Feature Analysis Research Ideas

## Overview

Features are the basic units of representation in neural networks - the properties and patterns that neurons detect and encode. Understanding features is fundamental to mechanistic interpretability, but features are often distributed, entangled, and polysemantic, making them challenging to study.

## Research Ideas

### 1. Polysemantic Neuron Decomposition

**Motivation**: Many neurons respond to multiple unrelated features (polysemanticity), making them hard to interpret. This likely arises from superposition - networks representing more features than they have neurons. Decomposing polysemantic neurons into their constituent features is critical for interpretability.

**Research Proposal**:
- Develop methods to identify and separate multiple features within single neurons
- Understand the conditions that lead to polysemanticity
- Create techniques to measure the degree of polysemanticity
- Build models that are structurally less polysemantic

**Theoretical Foundation**:

Polysemanticity emerges when networks compress information. If a network needs to represent N features with M < N neurons, features must overlap. The key questions:
- Which features get superposed together?
- How does the network disambiguate at readout?
- Can we recover the "true" features from superposed representations?

**Methodology**:

**Approach 1: Dictionary Learning**
```python
# Learn sparse decomposition of neuron activations
def decompose_polysemantic_neurons(model, dataset):
    """
    Use sparse dictionary learning to find monosemantic features
    that combine to produce polysemantic neuron activations
    """
    # Collect activation data
    activations = collect_activations(model, dataset)  # [n_samples, n_neurons]

    # Learn overcomplete dictionary
    # activations ≈ features @ dictionary
    # where features is sparse
    dictionary, features = sparse_dictionary_learning(
        activations,
        n_components=n_neurons * expansion_factor,  # overcomplete
        sparsity_penalty=lambda_sparse
    )

    # Interpret learned features
    for feature_idx in range(len(features)):
        # Find inputs that activate this feature
        max_activating = find_max_activating_inputs(
            feature_idx, features, dataset
        )

        # Generate hypothesis about feature meaning
        interpretation = interpret_feature(max_activating)

    return dictionary, features, interpretations
```

**Approach 2: Activation Clustering**
- Cluster inputs by which neurons activate
- Each cluster potentially corresponds to one "pure" feature
- Neurons that activate across clusters are polysemantic

**Approach 3: Causal Intervention**
- Identify contexts where neuron responds to feature A vs feature B
- Use targeted interventions to separate features
- Build context-dependent feature representations

**Key Experiments**:

**Experiment 1: Measure Polysemanticity**
```python
def measure_polysemanticity(neuron, model, dataset):
    """
    Quantify how many distinct features a neuron encodes
    """
    # Find diverse maximally activating inputs
    max_activating = find_diverse_max_activating(neuron, model, dataset, k=100)

    # Cluster by semantic similarity
    clusters = cluster_by_semantics(max_activating)

    # Estimate number of distinct features
    n_features = estimate_cluster_count(clusters)

    # Compute polysemanticity score
    polysemanticity = compute_polysemanticity_metric(clusters)

    return {
        'n_features': n_features,
        'polysemanticity_score': polysemanticity,
        'feature_descriptions': describe_clusters(clusters)
    }
```

**Experiment 2: Reduce Polysemanticity**
Test training interventions:
- Sparsity regularization
- Larger models (more neurons → less pressure for superposition)
- Architectural constraints (attention mechanisms, routing)
- Auxiliary losses that encourage monosemanticity

**Experiment 3: Synthetic Validation**
- Create synthetic tasks with known polysemanticity
- Test decomposition methods on ground truth
- Measure recovery accuracy

**Expected Outcomes**:
- Quantitative understanding of polysemanticity across models
- Tools to decompose polysemantic neurons
- Training methods that reduce polysemanticity
- Theoretical insights about superposition in neural networks

**Success Metrics**:
- Can we recover known features from synthetic polysemantic models?
- Do decomposed features have more coherent interpretations?
- Do different decomposition methods agree?
- Can we predict which neurons will be polysemantic?

---

### 2. Feature Geometry

**Motivation**: Features are not isolated - they exist in a geometric structure. Understanding this geometry reveals how networks organize knowledge, how features relate to each other, and how computation flows through feature space.

**Research Proposal**:
- Map the geometric structure of feature spaces
- Understand what different geometric properties mean computationally
- Study how geometry changes across layers and during training
- Connect geometry to model capabilities and failures

**Key Geometric Properties to Study**:

**1. Feature Dimensionality**
- What is the intrinsic dimensionality of feature spaces?
- Does it match neuron count or is there redundancy/superposition?
- How does dimensionality change across layers?

**2. Feature Topology**
- Are feature spaces continuous or clustered?
- Are there "holes" or disconnected regions?
- What do topological features reveal about computation?

**3. Feature Metrics**
- What distance metrics best capture feature similarity?
- Do networks use Euclidean geometry or something else?
- How do metrics change across layers?

**4. Feature Manifolds**
- Do features lie on lower-dimensional manifolds?
- What are the shapes of these manifolds?
- How do manifolds relate to data structure?

**Methodology**:

**Analysis 1: Dimensionality**
```python
def analyze_feature_dimensionality(model, layer, dataset):
    """
    Measure intrinsic dimensionality of feature representations
    """
    # Collect activations
    activations = collect_layer_activations(model, layer, dataset)

    # Estimate intrinsic dimension
    intrinsic_dim = estimate_intrinsic_dimension(
        activations,
        methods=['PCA', 'MLE', 'correlation_dimension']
    )

    # Participation ratio (how many dimensions are "used")
    pr = compute_participation_ratio(activations)

    # Compare to neuron count
    n_neurons = activations.shape[1]

    return {
        'intrinsic_dimension': intrinsic_dim,
        'participation_ratio': pr,
        'n_neurons': n_neurons,
        'dimension_efficiency': intrinsic_dim / n_neurons
    }
```

**Analysis 2: Geometric Structure**
```python
def analyze_feature_geometry(activations, labels):
    """
    Understand geometric organization of features
    """
    # Compute distance matrix
    distances = pairwise_distances(activations)

    # Test for clustering
    clustering_coefficient = compute_clustering_coefficient(distances)

    # Test for manifold structure
    manifold_dim = estimate_manifold_dimension(activations)

    # Test for hierarchical structure
    dendrogram = hierarchical_clustering(distances)

    # Test for metric properties
    metric_analysis = {
        'triangle_inequality': check_triangle_inequality(distances),
        'symmetry': check_symmetry(distances),
        'isotropy': measure_isotropy(activations)
    }

    # Relate geometry to semantics
    if labels is not None:
        geometric_semantic_correlation = measure_geo_sem_correlation(
            distances, labels
        )

    return {
        'clustering': clustering_coefficient,
        'manifold_dim': manifold_dim,
        'hierarchy': dendrogram,
        'metric_properties': metric_analysis,
        'geo_sem_correlation': geometric_semantic_correlation
    }
```

**Analysis 3: Geometric Transformations**
```python
def analyze_layer_transformations(model, dataset):
    """
    Study how geometry changes across layers
    """
    layers = get_all_layers(model)
    geometries = []

    for layer in layers:
        acts = collect_layer_activations(model, layer, dataset)
        geom = analyze_feature_geometry(acts)
        geometries.append(geom)

    # Analyze geometric evolution
    results = {
        'dimensionality_evolution': [g['manifold_dim'] for g in geometries],
        'clustering_evolution': [g['clustering'] for g in geometries],
        'geometric_complexity': compute_complexity_trajectory(geometries)
    }

    # Identify critical layers (where geometry changes significantly)
    critical_layers = identify_geometric_transitions(geometries)

    return results, critical_layers
```

**Key Research Questions**:
- Do transformer attention layers increase or decrease dimensionality?
- Are there "universal" geometric structures across different models?
- How does feature geometry relate to model capabilities?
- Can we predict model behavior from geometry?

**Applications**:

**Debugging**
- Geometric anomalies might indicate training issues
- Sudden geometric changes could reveal phase transitions
- Dimension collapse could indicate mode collapse

**Improvement**
- Design architectures that maintain desired geometric properties
- Regularize geometry during training
- Use geometric insights for better initialization

**Understanding**
- Geometry reveals how networks organize knowledge
- Geometric structure constrains what computations are possible
- Cross-model geometric comparison reveals shared structure

**Expected Outcomes**:
- Comprehensive maps of feature geometry in common models
- Understanding of how geometry relates to capabilities
- Tools for geometric analysis
- Insights for architecture design

---

### 3. Compositional Feature Semantics

**Motivation**: Neural networks compose simple features into complex concepts. Understanding this composition is key to understanding how networks build sophisticated representations from basic building blocks.

**Research Proposal**:
- Identify compositional structure in feature representations
- Understand composition rules (how do features combine?)
- Study whether composition is systematic or idiosyncratic
- Build predictive models of feature composition

**Theoretical Framework**:

Features compose in multiple ways:
- **Conjunction**: Feature C = Feature A AND Feature B (e.g., "red car" = "red" AND "car")
- **Disjunction**: Feature C = Feature A OR Feature B (e.g., "vehicle" = "car" OR "truck")
- **Negation**: Feature C = NOT Feature A (e.g., "unlocked" = NOT "locked")
- **Composition**: Feature C = f(Feature A, Feature B) for some function f

**Key Questions**:
- Which composition operations do networks use?
- Is composition learned or hardwired by architecture?
- Are composition rules consistent across instances?
- Can we predict complex features from their components?

**Methodology**:

**Approach 1: Feature Algebra**
```python
def discover_feature_composition_rules(model, dataset):
    """
    Find algebraic relationships between features
    """
    # Identify basic features (low-level, interpretable)
    basic_features = identify_basic_features(model, dataset)

    # Identify complex features (high-level, compositional)
    complex_features = identify_complex_features(model, dataset)

    # For each complex feature, find composition rule
    composition_rules = {}

    for complex_feat in complex_features:
        # Test various composition hypotheses
        best_rule = None
        best_score = -inf

        for rule_type in ['AND', 'OR', 'XOR', 'LINEAR', 'NONLINEAR']:
            # Find best combination of basic features
            rule = fit_composition_rule(
                complex_feat,
                basic_features,
                rule_type
            )

            # Validate rule
            score = validate_composition_rule(rule, dataset)

            if score > best_score:
                best_score = score
                best_rule = rule

        composition_rules[complex_feat] = best_rule

    return composition_rules
```

**Approach 2: Intervention-Based Composition Discovery**
```python
def test_feature_composition(model, feature_a, feature_b, hypothesized_composite):
    """
    Use causal interventions to test compositional hypotheses
    """
    # Find inputs that activate feature_a but not feature_b
    inputs_a = find_specific_activating_inputs(model, feature_a, not_feature_b)

    # Find inputs that activate feature_b but not feature_a
    inputs_b = find_specific_activating_inputs(model, feature_b, not_feature_a)

    # Find inputs that activate both
    inputs_both = find_specific_activating_inputs(model, [feature_a, feature_b])

    # Measure composite feature activation
    activation_a_only = measure_feature_activation(model, hypothesized_composite, inputs_a)
    activation_b_only = measure_feature_activation(model, hypothesized_composite, inputs_b)
    activation_both = measure_feature_activation(model, hypothesized_composite, inputs_both)

    # Test composition hypotheses
    is_conjunction = (activation_both > activation_a_only) and \
                     (activation_both > activation_b_only)

    is_disjunction = (activation_a_only > threshold) and \
                     (activation_b_only > threshold)

    # ... other tests

    return {
        'is_conjunction': is_conjunction,
        'is_disjunction': is_disjunction,
        'composition_type': infer_composition_type(
            activation_a_only, activation_b_only, activation_both
        )
    }
```

**Approach 3: Compositional Generalization Testing**
```python
def test_compositional_generalization(model, known_compositions):
    """
    Test if compositional rules generalize to new features
    """
    # Split features into train/test
    train_features, test_features = split_features(known_compositions)

    # Learn composition rules from train set
    learned_rules = learn_composition_grammar(train_features)

    # Predict compositions for test features
    predictions = apply_composition_rules(learned_rules, test_features)

    # Validate predictions
    accuracy = validate_predictions(predictions, test_features, model)

    return {
        'generalization_accuracy': accuracy,
        'learned_grammar': learned_rules,
        'composition_systematicity': measure_systematicity(learned_rules)
    }
```

**Key Experiments**:

**Experiment 1: Composition Catalog**
- Systematically identify compositional relationships in a model
- Build a "grammar" of feature composition
- Test if grammar is consistent across the model

**Experiment 2: Cross-Model Composition**
- Do different models use the same composition strategies?
- Are some composition types universal?
- How does architecture affect composition?

**Experiment 3: Compositional Training**
- Can we train models to use more systematic composition?
- Does compositional structure improve generalization?
- Can we transfer compositional knowledge between models?

**Expected Outcomes**:
- Taxonomy of compositional strategies in neural networks
- Understanding of which compositions are learned vs architectural
- Tools to predict complex features from simple ones
- Insights for building more compositional models

---

### 4. Cross-Layer Feature Tracking

**Motivation**: Features transform as they flow through network layers. Understanding these transformations reveals how networks progressively build complex representations from simple inputs.

**Research Proposal**:
- Track how specific features evolve across layers
- Identify transformation patterns (refinement, combination, decomposition)
- Understand which features are preserved vs transformed
- Build models of information flow through networks

**Methodology**:

**Approach 1: Feature Correspondence**
```python
def track_feature_across_layers(model, input_feature, dataset):
    """
    Follow a feature's representation through the network
    """
    layers = get_all_layers(model)
    feature_evolution = []

    for layer_idx, layer in enumerate(layers):
        # Find neurons in this layer most related to input feature
        layer_activations = collect_layer_activations(model, layer, dataset)
        input_activations = get_feature_activations(input_feature, dataset)

        # Compute correlation/mutual information
        correspondences = compute_feature_correspondence(
            input_activations,
            layer_activations
        )

        # Find best matching neurons
        top_neurons = find_top_correspondences(correspondences, k=10)

        # Characterize how feature is represented
        representation = {
            'layer': layer_idx,
            'neurons': top_neurons,
            'distribution': 'distributed' if len(top_neurons) > 5 else 'localized',
            'strength': measure_feature_strength(top_neurons, layer_activations)
        }

        feature_evolution.append(representation)

    # Analyze evolution pattern
    pattern = classify_evolution_pattern(feature_evolution)

    return feature_evolution, pattern
```

**Evolution Patterns to Identify**:
- **Refinement**: Feature becomes more specific/precise
- **Abstraction**: Feature becomes more general/abstract
- **Combination**: Feature merges with other features
- **Decomposition**: Feature splits into sub-features
- **Preservation**: Feature maintains same representation
- **Disappearance**: Feature information is lost

**Approach 2: Information Flow Analysis**
```python
def analyze_information_flow(model, dataset):
    """
    Measure how information flows between layers
    """
    layers = get_all_layers(model)
    flow_matrix = np.zeros((len(layers), len(layers)))

    for i, layer_i in enumerate(layers):
        acts_i = collect_layer_activations(model, layer_i, dataset)

        for j, layer_j in enumerate(layers[i+1:], start=i+1):
            acts_j = collect_layer_activations(model, layer_j, dataset)

            # Measure information flow
            flow = compute_mutual_information(acts_i, acts_j)
            flow_matrix[i, j] = flow

    # Identify critical pathways
    critical_paths = find_critical_pathways(flow_matrix)

    # Identify bottlenecks
    bottlenecks = find_information_bottlenecks(flow_matrix)

    return {
        'flow_matrix': flow_matrix,
        'critical_paths': critical_paths,
        'bottlenecks': bottlenecks
    }
```

**Key Research Questions**:
- Do all features follow similar evolution patterns?
- Are there "feature highways" that preserve information?
- Where do features get combined/decomposed?
- Can we predict which features will be preserved?

**Applications**:
- **Architecture Design**: Place computational resources where features transform most
- **Debugging**: Identify where important features are lost
- **Compression**: Preserve critical feature pathways, prune others
- **Transfer Learning**: Understand which layers to freeze/fine-tune

**Expected Outcomes**:
- Maps of feature flow through common architectures
- Understanding of layer-wise computation
- Insights for architecture design
- Tools for visualizing feature evolution

---

## Integration Across Research Ideas

These four research directions are deeply interconnected:

1. **Polysemanticity ↔ Geometry**: Polysemantic neurons might have specific geometric signatures
2. **Composition ↔ Cross-Layer**: Features compose as they flow through layers
3. **Geometry ↔ Composition**: Geometric structure constrains possible compositions
4. **All ↔ Practical Impact**: Understanding features enables better models

## Implementation Resources

**Key Tools**:
- TransformerLens: Activation collection and analysis
- Scikit-learn: Dimension reduction, clustering
- NetworkX: Graph analysis for feature relationships
- Plotly/Matplotlib: Visualization

**Datasets**:
- ImageNet: Visual features
- C4/Pile: Language features
- Synthetic tasks: Ground truth features

**Compute**:
- Feature analysis: 1-4 GPUs
- Large-scale geometry: 8-16 GPUs
- Cross-model studies: Multi-node clusters
