# Circuit Discovery Research Ideas

## Overview

Circuits are the fundamental computational units within neural networks - sets of neurons and connections that implement specific algorithms or detect particular features. Discovering and understanding these circuits is central to mechanistic interpretability.

## Research Ideas

### 1. Hierarchical Circuit Decomposition

**Motivation**: Current circuit discovery methods often treat circuits as flat structures, but neural networks likely implement hierarchical computations where high-level circuits are composed of lower-level sub-circuits.

**Research Proposal**:
- Develop methods to automatically identify circuit hierarchies at multiple scales
- Create a "circuit grammar" that describes how simple circuits compose into complex ones
- Build tools to visualize and navigate circuit hierarchies interactively

**Methodology**:
1. Start with known high-level behaviors (e.g., "entity tracking in language models")
2. Use activation patching to identify critical components
3. Recursively decompose each component into sub-circuits
4. Identify reusable circuit motifs across different high-level behaviors
5. Validate by reconstructing high-level behavior from composed sub-circuits

**Expected Outcomes**:
- Library of reusable circuit primitives
- Understanding of which computational patterns are fundamental vs. derived
- More efficient circuit discovery through composition
- Insights into how networks modularize computation

**Success Metrics**:
- Can we predict behavior of new circuits from their component sub-circuits?
- Do identified sub-circuits appear across different models and tasks?
- Can we synthesize new behaviors by composing known sub-circuits?

**Related Work**:
- "In-context Learning and Induction Heads" (Anthropic, 2022)
- "Toy Models of Superposition" (Anthropic, 2022)
- Modular networks and compositionality in neural systems

---

### 2. Cross-Model Circuit Transfer

**Motivation**: If circuits represent fundamental algorithms, similar circuits should emerge across different models trained on similar tasks. Understanding which circuits transfer and which don't reveals what's universal vs. model-specific.

**Research Proposal**:
- Systematically compare circuits across models of different:
  - Architectures (transformers, CNNs, RNNs, state-space models)
  - Sizes (from tiny to frontier models)
  - Training procedures (different datasets, objectives, hyperparameters)
- Develop metrics for circuit similarity beyond simple weight comparison
- Investigate whether circuits can be "transplanted" between models

**Methodology**:
1. Identify well-understood circuits in one model (e.g., induction heads)
2. Develop architecture-agnostic circuit representations
3. Search for analogous circuits in different models using:
   - Behavioral signatures (input-output patterns)
   - Activation pattern matching
   - Causal intervention profiles
4. Quantify circuit similarity using multiple metrics
5. Test functional equivalence through intervention experiments

**Key Questions**:
- Do GPT and LLaMA models implement the same circuits differently?
- Are there universal circuit motifs across all language models?
- How do architectural constraints shape circuit implementation?
- Can we predict which circuits will appear in a new architecture?

**Expected Outcomes**:
- Taxonomy of universal vs. model-specific circuits
- Understanding of how architectural biases affect circuit formation
- Transfer learning insights from a mechanistic perspective
- Better initialization strategies based on circuit knowledge

**Implementation Approach**:
```python
# Pseudocode for circuit comparison
def compare_circuits(model_a, model_b, task):
    # Extract circuit from model A
    circuit_a = discover_circuit(model_a, task)

    # Find candidate circuits in model B
    candidates = find_circuit_candidates(model_b, task)

    # Compare using multiple metrics
    similarities = {
        'behavioral': compare_io_patterns(circuit_a, candidates),
        'activation': compare_activation_patterns(circuit_a, candidates),
        'causal': compare_intervention_effects(circuit_a, candidates),
        'geometric': compare_representation_geometry(circuit_a, candidates)
    }

    return rank_candidates(similarities)
```

---

### 3. Temporal Circuit Evolution

**Motivation**: Circuits don't appear fully formed - they develop during training. Understanding this developmental process could reveal:
- Why certain architectures work better for certain tasks
- How to improve training efficiency
- What interventions could steer networks toward more interpretable circuits

**Research Proposal**:
- Track circuit formation throughout training at high temporal resolution
- Identify critical periods when circuits crystallize
- Understand how random initialization affects circuit formation
- Develop interventions to encourage interpretable circuit development

**Methodology**:
1. Train models while saving checkpoints at multiple frequencies:
   - Dense early (every 100 steps)
   - Medium middle (every 1000 steps)
   - Sparse late (every 10000 steps)
2. At each checkpoint, measure:
   - Presence/strength of known circuit types
   - Emergence of new circuits via automated discovery
   - Circuit connectivity patterns
   - Activation statistics and feature properties
3. Identify phase transitions and critical periods
4. Test interventions (e.g., regularization, architectural changes) to shape circuit development

**Key Phenomena to Study**:
- **Circuit birthing**: When do specific circuits first appear?
- **Circuit competition**: Do multiple proto-circuits compete, with one eventually dominating?
- **Circuit refinement**: How do circuits become more precise/specialized over time?
- **Circuit death**: Do circuits that form early sometimes disappear later?
- **Circuit relationships**: How does the formation of one circuit enable/prevent others?

**Expected Outcomes**:
- Predictive models of circuit development
- Training curricula optimized for interpretable circuit formation
- Understanding of lottery ticket phenomena from a circuit perspective
- Methods to detect when models have "learned" specific capabilities

**Experimental Design**:
```python
# Training loop with circuit tracking
for step in training_steps:
    # Normal training
    loss = train_step(model, batch)

    # Periodic circuit analysis
    if step in checkpoint_steps:
        checkpoint = save_model(model)

        # Analyze circuit presence
        circuits = {
            'induction_heads': detect_induction_heads(model),
            'copy_suppression': detect_copy_suppression(model),
            'entity_tracking': detect_entity_tracking(model),
            # ... other known circuits
        }

        # Measure circuit strength
        for circuit_name, circuit_components in circuits.items():
            strength = measure_circuit_strength(model, circuit_components)
            log_metric(f"circuit/{circuit_name}/strength", strength, step)

        # Discover new circuits
        new_circuits = automated_circuit_discovery(model)
        track_circuit_emergence(new_circuits, step)
```

---

### 4. Sparse Circuit Probing

**Motivation**: Current circuit discovery often requires extensive ablation studies. More efficient methods would enable:
- Scaling to larger models
- Real-time circuit analysis during training
- Practical tools for everyday ML practitioners

**Research Proposal**:
- Develop gradient-based methods to identify circuit components in one pass
- Use attention pattern analysis as a fast circuit discovery heuristic
- Create learned "circuit detector" models that can quickly identify known circuit types
- Build sparse probing methods that identify circuits with minimal interventions

**Methodology**:

**Approach 1: Gradient-Based Circuit Attribution**
- Compute gradients of target behavior with respect to all activations
- Use gradient magnitude/patterns to identify critical components
- Validate with targeted ablations only on high-gradient components

**Approach 2: Attention Pattern Fingerprinting**
- Build library of attention patterns for known circuits
- Use pattern matching to quickly identify circuit candidates
- Verify with lightweight behavioral tests

**Approach 3: Meta-Learning Circuit Detectors**
- Train neural networks to recognize circuit patterns
- Input: Model activations and weights
- Output: Probability distribution over circuit types
- Train on synthetic data from many small models with known circuits

**Key Advantages**:
- 10-100x faster than exhaustive ablation
- Enables circuit discovery at scale
- Could run during training for real-time monitoring
- More accessible to practitioners without deep expertise

**Validation**:
- Compare to gold-standard ablation studies on known circuits
- Measure precision/recall of circuit detection
- Test on novel circuits not seen during method development
- Benchmark computational efficiency

**Expected Impact**:
- Democratization of circuit discovery
- Real-time interpretability dashboards during training
- Faster iteration on interpretability research
- Early warning systems for undesired circuit formation

---

## Cross-Cutting Challenges

### Scalability
All circuit discovery methods must scale to frontier models (100B+ parameters). This requires:
- Efficient algorithms (sublinear in model size where possible)
- Distributed computation strategies
- Smart sampling of circuit candidates
- Hierarchical analysis approaches

### Validation
How do we know a discovered circuit is real? Need robust validation:
- Causal interventions (ablation, activation patching)
- Behavioral predictions (circuit should explain specific I/O patterns)
- Cross-model verification (does it appear in similar models?)
- Synthetic verification (can we build a minimal model with just this circuit?)

### Completeness
- How do we know we've found all important circuits?
- What fraction of model computation do discovered circuits explain?
- How to measure "circuit coverage" of model behavior?

---

## Implementation Roadmap

### Phase 1: Foundation (Months 1-3)
- Implement baseline circuit discovery methods
- Create synthetic test cases with known circuits
- Build evaluation framework for circuit discovery methods

### Phase 2: Method Development (Months 4-9)
- Develop and test new circuit discovery approaches
- Compare methods on standardized benchmarks
- Iterate based on empirical results

### Phase 3: Scaling (Months 10-12)
- Apply best methods to larger models
- Optimize for computational efficiency
- Build user-friendly tools

### Phase 4: Applications (Months 12+)
- Use circuit discovery for model debugging
- Apply to safety-relevant behaviors
- Transfer insights to training procedures

---

## Resources and Tools

**Key Libraries**:
- TransformerLens: For transformer analysis and circuit discovery
- Captum: For attribution and gradient-based methods
- Graphviz: For circuit visualization

**Datasets**:
- Pile: General language modeling
- Code datasets: For studying algorithmic circuits
- Synthetic tasks: For controlled circuit analysis

**Computational Requirements**:
- Small models (GPT-2 small): Single GPU
- Medium models (GPT-2 XL): 4-8 GPUs
- Large models (LLaMA 7B+): Multi-node GPU cluster

**Starting Points**:
- Replicate induction head discovery on GPT-2
- Extend to other known circuits (copy suppression, entity tracking)
- Develop new methods using known circuits as ground truth
