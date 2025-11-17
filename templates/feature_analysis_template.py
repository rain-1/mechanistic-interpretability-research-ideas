"""
Feature Analysis Template

A template for analyzing learned features in neural networks.
Includes methods for finding maximally activating examples,
measuring polysemanticity, and decomposing features.
"""

import torch
import numpy as np
from transformer_lens import HookedTransformer
from typing import List, Dict, Tuple, Optional
from sklearn.decomposition import SparseCoding
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class Feature:
    """Represents a discovered feature"""
    layer: int
    neuron_id: int
    description: str = ""
    max_activating_examples: List[str] = None
    polysemanticity_score: float = 0.0


class FeatureAnalyzer:
    """
    Template for feature analysis experiments
    """

    def __init__(self, model_name: str = "gpt2-small"):
        """
        Initialize feature analyzer

        Args:
            model_name: Name of model to analyze
        """
        self.model = HookedTransformer.from_pretrained(model_name)
        self.model.eval()

    def find_max_activating_examples(
        self,
        layer: int,
        neuron: int,
        dataset: List[str],
        k: int = 20
    ) -> List[Tuple[str, float]]:
        """
        Find examples that maximally activate a neuron

        Args:
            layer: Layer index
            neuron: Neuron index
            dataset: Dataset to search
            k: Number of examples to return

        Returns:
            List of (example, activation) tuples
        """
        activations_list = []

        # Collect activations for all examples
        for example in dataset:
            _, cache = self.model.run_with_cache(example)

            # Get MLP neuron activations
            mlp_acts = cache[f"blocks.{layer}.mlp.hook_post"]

            # Get activation for this neuron
            activation = mlp_acts[0, :, neuron].max().item()

            activations_list.append((example, activation))

        # Sort by activation
        activations_list.sort(key=lambda x: x[1], reverse=True)

        return activations_list[:k]

    def analyze_neuron_polysemanticity(
        self,
        layer: int,
        neuron: int,
        max_activating_examples: List[Tuple[str, float]],
        n_clusters: int = None
    ) -> Dict:
        """
        Measure polysemanticity of a neuron

        Args:
            layer: Layer index
            neuron: Neuron index
            max_activating_examples: Maximally activating examples
            n_clusters: Number of semantic clusters (auto-detect if None)

        Returns:
            Polysemanticity analysis
        """
        # Extract just the examples
        examples = [ex[0] for ex in max_activating_examples]

        # Get embeddings for clustering
        # (In practice, use a proper embedding model)
        embeddings = self._get_text_embeddings(examples)

        # Cluster examples
        if n_clusters is None:
            # Auto-detect number of clusters
            n_clusters = self._estimate_n_clusters(embeddings)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = kmeans.fit_predict(embeddings)

        # Analyze clusters
        cluster_examples = defaultdict(list)
        for example, cluster_id in zip(examples, clusters):
            cluster_examples[cluster_id].append(example)

        # Polysemanticity score = number of distinct semantic clusters
        polysemanticity = n_clusters

        return {
            'polysemanticity_score': polysemanticity,
            'n_clusters': n_clusters,
            'clusters': dict(cluster_examples),
            'monosemantic': polysemanticity <= 1,
            'highly_polysemantic': polysemanticity >= 3
        }

    def decompose_polysemantic_neuron(
        self,
        layer: int,
        neuron: int,
        dataset: List[str],
        n_components: int = 5
    ) -> Dict:
        """
        Decompose polysemantic neuron into constituent features
        using sparse coding

        Args:
            layer: Layer index
            neuron: Neuron index
            dataset: Dataset for collecting activations
            n_components: Number of features to extract

        Returns:
            Decomposition results
        """
        # Collect activation patterns
        activation_patterns = []

        for example in dataset[:1000]:  # Use subset for efficiency
            _, cache = self.model.run_with_cache(example)

            # Get context where neuron activates
            mlp_acts = cache[f"blocks.{layer}.mlp.hook_post"]
            neuron_acts = mlp_acts[0, :, neuron]

            # Find positions where neuron activates
            active_positions = (neuron_acts > neuron_acts.mean()).nonzero()

            for pos in active_positions:
                # Get activation vector at this position
                # (use surrounding context or other neurons)
                context_acts = mlp_acts[0, pos, :]
                activation_patterns.append(context_acts.cpu().numpy())

        if len(activation_patterns) == 0:
            return {'error': 'No activations found'}

        activation_patterns = np.array(activation_patterns)

        # Sparse coding to find components
        sparse_coder = SparseCoding(
            n_components=n_components,
            alpha=0.1,
            random_state=42
        )

        # Fit sparse dictionary
        sparse_coder.fit(activation_patterns)

        # Get components
        components = sparse_coder.components_

        return {
            'n_components': n_components,
            'components': components,
            'explanation': 'Each component represents a distinct feature'
        }

    def measure_feature_geometry(
        self,
        layer: int,
        dataset: List[str]
    ) -> Dict:
        """
        Analyze geometric properties of feature space

        Args:
            layer: Layer to analyze
            dataset: Dataset for collecting activations

        Returns:
            Geometric analysis
        """
        # Collect activations
        all_activations = []

        for example in dataset[:500]:  # Use subset
            _, cache = self.model.run_with_cache(example)
            mlp_acts = cache[f"blocks.{layer}.mlp.hook_post"]

            # Collect all position activations
            for pos in range(mlp_acts.shape[1]):
                all_activations.append(mlp_acts[0, pos, :].cpu().numpy())

        all_activations = np.array(all_activations)

        # Compute geometric properties
        geometry = {}

        # 1. Intrinsic dimensionality (via PCA)
        from sklearn.decomposition import PCA

        pca = PCA()
        pca.fit(all_activations)

        # Compute participation ratio
        eigenvalues = pca.explained_variance_
        participation_ratio = (np.sum(eigenvalues) ** 2) / np.sum(eigenvalues ** 2)

        geometry['intrinsic_dimension'] = participation_ratio
        geometry['explained_variance'] = pca.explained_variance_ratio_[:10].tolist()

        # 2. Clustering coefficient
        # (Simplified version)
        geometry['mean_activation'] = np.mean(all_activations)
        geometry['std_activation'] = np.std(all_activations)

        # 3. Sparsity
        sparsity = np.mean(all_activations < 0.1)
        geometry['sparsity'] = sparsity

        return geometry

    def track_feature_across_layers(
        self,
        feature_identifier: callable,
        dataset: List[str]
    ) -> Dict:
        """
        Track how a feature evolves across layers

        Args:
            feature_identifier: Function that identifies feature in activations
            dataset: Dataset to analyze

        Returns:
            Feature evolution across layers
        """
        evolution = {}

        for layer in range(self.model.cfg.n_layers):
            # Collect activations for this layer
            layer_activations = []

            for example in dataset[:100]:
                _, cache = self.model.run_with_cache(example)
                acts = cache[f"blocks.{layer}.mlp.hook_post"]
                layer_activations.append(acts)

            # Identify feature in this layer
            feature_strength = feature_identifier(layer_activations)

            evolution[layer] = {
                'strength': feature_strength,
                'layer': layer
            }

        return evolution

    def visualize_feature_activations(
        self,
        layer: int,
        neuron: int,
        examples: List[Tuple[str, float]],
        save_path: Optional[str] = None
    ):
        """
        Visualize feature activations

        Args:
            layer: Layer index
            neuron: Neuron index
            examples: Examples with activations
            save_path: Path to save figure
        """
        # Extract activations
        texts = [ex[0] for ex in examples[:20]]
        activations = [ex[1] for ex in examples[:20]]

        # Create visualization
        fig, ax = plt.subplots(figsize=(12, 6))

        # Plot activation strengths
        ax.barh(range(len(activations)), activations)
        ax.set_yticks(range(len(texts)))
        ax.set_yticklabels([t[:50] + '...' if len(t) > 50 else t for t in texts],
                          fontsize=8)
        ax.set_xlabel('Activation Strength')
        ax.set_title(f'Layer {layer} Neuron {neuron} - Top Activating Examples')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
        else:
            plt.show()

    def _get_text_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Get embeddings for texts (for clustering)
        """
        # Simplified: use model's embeddings
        embeddings = []

        for text in texts:
            tokens = self.model.to_tokens(text)
            with torch.no_grad():
                embeds = self.model.embed(tokens)
                # Mean pooling
                embedding = embeds.mean(dim=1).squeeze()
                embeddings.append(embedding.cpu().numpy())

        return np.array(embeddings)

    def _estimate_n_clusters(self, embeddings: np.ndarray) -> int:
        """
        Estimate number of clusters using elbow method
        """
        inertias = []
        max_k = min(10, len(embeddings) - 1)

        for k in range(1, max_k):
            kmeans = KMeans(n_clusters=k, random_state=42)
            kmeans.fit(embeddings)
            inertias.append(kmeans.inertia_)

        # Find elbow (simplified)
        if len(inertias) < 2:
            return 1

        # Use rate of change
        changes = np.diff(inertias)
        elbow = np.argmax(changes < np.mean(changes)) + 1

        return max(1, elbow)


# Example usage
if __name__ == "__main__":
    # Initialize analyzer
    analyzer = FeatureAnalyzer("gpt2-small")

    # Example dataset
    dataset = [
        "The cat sat on the mat.",
        "Dogs are great pets.",
        "Python is a programming language.",
        "Machine learning is fascinating.",
        # Add many more examples for real analysis
    ]

    # Analyze a specific neuron
    layer = 5
    neuron = 100

    print(f"Analyzing Layer {layer} Neuron {neuron}")

    # Find maximally activating examples
    print("\nFinding max activating examples...")
    max_examples = analyzer.find_max_activating_examples(
        layer=layer,
        neuron=neuron,
        dataset=dataset,
        k=20
    )

    print(f"\nTop 5 activating examples:")
    for i, (example, activation) in enumerate(max_examples[:5]):
        print(f"{i+1}. [{activation:.3f}] {example}")

    # Analyze polysemanticity
    print("\nAnalyzing polysemanticity...")
    poly_analysis = analyzer.analyze_neuron_polysemanticity(
        layer=layer,
        neuron=neuron,
        max_activating_examples=max_examples
    )

    print(f"Polysemanticity score: {poly_analysis['polysemanticity_score']}")
    print(f"Number of clusters: {poly_analysis['n_clusters']}")
    print(f"Monosemantic: {poly_analysis['monosemantic']}")

    # Analyze feature geometry
    print("\nAnalyzing feature geometry...")
    geometry = analyzer.measure_feature_geometry(
        layer=layer,
        dataset=dataset
    )

    print(f"Intrinsic dimension: {geometry['intrinsic_dimension']:.2f}")
    print(f"Sparsity: {geometry['sparsity']:.3f}")

    # Visualize
    print("\nGenerating visualization...")
    analyzer.visualize_feature_activations(
        layer=layer,
        neuron=neuron,
        examples=max_examples
    )

    print("\nAnalysis complete!")
