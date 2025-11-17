"""
Circuit Discovery Template

A template for discovering and analyzing circuits in neural networks.
Customize this for your specific research needs.
"""

import torch
import numpy as np
from transformer_lens import HookedTransformer
from typing import List, Dict, Callable, Optional
import matplotlib.pyplot as plt
from dataclasses import dataclass


@dataclass
class CircuitComponent:
    """Represents a component of a circuit"""
    layer: int
    component_type: str  # 'attention', 'mlp', 'neuron'
    index: Optional[int] = None  # For specific neurons/heads
    strength: float = 0.0


class CircuitDiscovery:
    """
    Template for circuit discovery experiments
    """

    def __init__(self, model_name: str = "gpt2-small"):
        """
        Initialize circuit discovery

        Args:
            model_name: Name of model to analyze
        """
        self.model = HookedTransformer.from_pretrained(model_name)
        self.model.eval()

    def identify_circuit(
        self,
        behavior: Callable,
        test_examples: List[str],
        method: str = "activation_patching"
    ) -> List[CircuitComponent]:
        """
        Identify circuit responsible for a behavior

        Args:
            behavior: Function that measures target behavior
            test_examples: Examples demonstrating behavior
            method: Discovery method to use

        Returns:
            List of circuit components
        """
        if method == "activation_patching":
            return self._activation_patching_discovery(behavior, test_examples)
        elif method == "gradient_based":
            return self._gradient_based_discovery(behavior, test_examples)
        else:
            raise ValueError(f"Unknown method: {method}")

    def _activation_patching_discovery(
        self,
        behavior: Callable,
        test_examples: List[str]
    ) -> List[CircuitComponent]:
        """
        Use activation patching to identify circuit
        """
        circuit_components = []

        # Prepare clean and corrupted inputs
        clean_examples = test_examples
        corrupted_examples = self._corrupt_examples(test_examples)

        # Collect clean activations
        _, clean_cache = self.model.run_with_cache(clean_examples[0])

        # Test each component
        for layer in range(self.model.cfg.n_layers):
            # Test attention heads
            for head in range(self.model.cfg.n_heads):
                importance = self._test_component_importance(
                    layer, 'attention', head,
                    clean_examples, corrupted_examples,
                    behavior
                )

                if importance > 0.1:  # Threshold
                    circuit_components.append(CircuitComponent(
                        layer=layer,
                        component_type='attention',
                        index=head,
                        strength=importance
                    ))

            # Test MLP
            importance = self._test_component_importance(
                layer, 'mlp', None,
                clean_examples, corrupted_examples,
                behavior
            )

            if importance > 0.1:
                circuit_components.append(CircuitComponent(
                    layer=layer,
                    component_type='mlp',
                    strength=importance
                ))

        # Sort by importance
        circuit_components.sort(key=lambda x: x.strength, reverse=True)

        return circuit_components

    def _test_component_importance(
        self,
        layer: int,
        component_type: str,
        index: Optional[int],
        clean_examples: List[str],
        corrupted_examples: List[str],
        behavior: Callable
    ) -> float:
        """
        Test importance of specific component via patching
        """
        # Get baseline behavior on corrupted input
        corrupted_output = self.model(corrupted_examples[0])
        baseline_score = behavior(corrupted_output)

        # Collect clean activations
        _, clean_cache = self.model.run_with_cache(clean_examples[0])

        # Patch this component
        def patch_hook(activations, hook):
            # Replace with clean activations
            hook_name = hook.name
            if hook_name in clean_cache:
                return clean_cache[hook_name]
            return activations

        # Construct hook name
        if component_type == 'attention':
            hook_name = f"blocks.{layer}.attn.hook_result"
        elif component_type == 'mlp':
            hook_name = f"blocks.{layer}.mlp.hook_post"

        # Run with patch
        patched_output = self.model.run_with_hooks(
            corrupted_examples[0],
            fwd_hooks=[(hook_name, patch_hook)]
        )

        patched_score = behavior(patched_output)

        # Importance = how much patching recovers behavior
        importance = abs(patched_score - baseline_score)

        return importance

    def _gradient_based_discovery(
        self,
        behavior: Callable,
        test_examples: List[str]
    ) -> List[CircuitComponent]:
        """
        Use gradients to identify important components
        """
        # Enable gradients
        for param in self.model.parameters():
            param.requires_grad = True

        circuit_components = []

        # Run forward pass
        output = self.model(test_examples[0])

        # Compute behavior score
        score = behavior(output)

        # Backward pass
        score.backward()

        # Analyze gradients
        for layer in range(self.model.cfg.n_layers):
            # Check attention gradient magnitudes
            attn_grads = self.model.blocks[layer].attn.W_Q.grad
            if attn_grads is not None:
                importance = torch.norm(attn_grads).item()

                if importance > 0.1:
                    circuit_components.append(CircuitComponent(
                        layer=layer,
                        component_type='attention',
                        strength=importance
                    ))

            # Check MLP gradient magnitudes
            mlp_grads = self.model.blocks[layer].mlp.W_in.grad
            if mlp_grads is not None:
                importance = torch.norm(mlp_grads).item()

                if importance > 0.1:
                    circuit_components.append(CircuitComponent(
                        layer=layer,
                        component_type='mlp',
                        strength=importance
                    ))

        return circuit_components

    def validate_circuit(
        self,
        circuit: List[CircuitComponent],
        behavior: Callable,
        test_examples: List[str]
    ) -> Dict:
        """
        Validate discovered circuit

        Args:
            circuit: Circuit to validate
            behavior: Behavior function
            test_examples: Test cases

        Returns:
            Validation metrics
        """
        results = {}

        # Test necessity (ablation)
        results['necessity'] = self._test_necessity(
            circuit, behavior, test_examples
        )

        # Test sufficiency (isolation)
        results['sufficiency'] = self._test_sufficiency(
            circuit, behavior, test_examples
        )

        return results

    def _test_necessity(
        self,
        circuit: List[CircuitComponent],
        behavior: Callable,
        test_examples: List[str]
    ) -> float:
        """
        Test if circuit is necessary (ablation test)
        """
        # Baseline
        baseline_output = self.model(test_examples[0])
        baseline_score = behavior(baseline_output)

        # Ablate circuit
        def ablation_hook(activations, hook):
            # Zero out
            return torch.zeros_like(activations)

        # Create hooks for all circuit components
        hooks = []
        for component in circuit:
            if component.component_type == 'attention':
                hook_name = f"blocks.{component.layer}.attn.hook_result"
            else:
                hook_name = f"blocks.{component.layer}.mlp.hook_post"

            hooks.append((hook_name, ablation_hook))

        # Run with ablation
        ablated_output = self.model.run_with_hooks(
            test_examples[0],
            fwd_hooks=hooks
        )

        ablated_score = behavior(ablated_output)

        # Necessity = degradation in performance
        necessity = (baseline_score - ablated_score) / baseline_score

        return necessity

    def _test_sufficiency(
        self,
        circuit: List[CircuitComponent],
        behavior: Callable,
        test_examples: List[str]
    ) -> float:
        """
        Test if circuit is sufficient
        Note: True sufficiency testing requires isolating circuit,
        which is complex. This is a simplified version.
        """
        # For now, return necessity as proxy
        # In practice, would need to build minimal model with just circuit
        return self._test_necessity(circuit, behavior, test_examples)

    def visualize_circuit(
        self,
        circuit: List[CircuitComponent],
        save_path: Optional[str] = None
    ):
        """
        Visualize circuit structure
        """
        # Create visualization
        fig, ax = plt.subplots(figsize=(10, 6))

        # Group by layer
        layers = {}
        for component in circuit:
            if component.layer not in layers:
                layers[component.layer] = []
            layers[component.layer].append(component)

        # Plot
        for layer_idx, components in layers.items():
            y = layer_idx
            for i, component in enumerate(components):
                x = i
                size = component.strength * 1000

                if component.component_type == 'attention':
                    color = 'blue'
                    label = f"L{layer_idx}H{component.index}"
                else:
                    color = 'red'
                    label = f"L{layer_idx}MLP"

                ax.scatter(x, y, s=size, c=color, alpha=0.6)
                ax.text(x, y, label, fontsize=8)

        ax.set_ylabel("Layer")
        ax.set_xlabel("Component Index")
        ax.set_title("Circuit Visualization")
        ax.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path)
        else:
            plt.show()

    def _corrupt_examples(self, examples: List[str]) -> List[str]:
        """
        Create corrupted versions of examples
        Override this for your specific task
        """
        # Simple corruption: random token replacement
        # Implement task-specific corruption
        return examples


# Example usage
if __name__ == "__main__":
    # Define behavior to study
    def measure_behavior(output):
        """
        Define what behavior you're looking for
        """
        # Example: measure probability of specific token
        target_token_id = 1234  # Replace with your target
        probs = torch.softmax(output[0, -1], dim=-1)
        return probs[target_token_id].item()

    # Initialize discovery
    discovery = CircuitDiscovery("gpt2-small")

    # Test examples demonstrating behavior
    test_examples = [
        "When Mary and John went to the store, John gave a drink to",
        # Add more examples
    ]

    # Discover circuit
    print("Discovering circuit...")
    circuit = discovery.identify_circuit(
        behavior=measure_behavior,
        test_examples=test_examples,
        method="activation_patching"
    )

    # Print results
    print(f"\nFound {len(circuit)} circuit components:")
    for comp in circuit[:10]:  # Top 10
        print(f"  Layer {comp.layer} {comp.component_type} "
              f"(index={comp.index}) strength={comp.strength:.3f}")

    # Validate circuit
    print("\nValidating circuit...")
    validation = discovery.validate_circuit(
        circuit=circuit[:5],  # Test top 5 components
        behavior=measure_behavior,
        test_examples=test_examples
    )

    print(f"Necessity: {validation['necessity']:.3f}")
    print(f"Sufficiency: {validation['sufficiency']:.3f}")

    # Visualize
    discovery.visualize_circuit(circuit[:10])
