# Mechanistic Interpretability Tools and Libraries

## Core Libraries

### TransformerLens
**Purpose**: The most comprehensive library for mechanistic interpretability of transformer models

**Key Features**:
- Easy access to model internals (activations, attention patterns, etc.)
- Hook system for interventions
- Built-in utilities for common analyses
- Support for many popular models (GPT-2, LLaMA, etc.)

**Installation**:
```bash
pip install transformer-lens
```

**Basic Usage**:
```python
from transformer_lens import HookedTransformer

# Load a model
model = HookedTransformer.from_pretrained("gpt2-small")

# Access activations
logits, cache = model.run_with_cache("Hello, world!")

# Get specific activations
attn_patterns = cache["pattern", 0]  # Layer 0 attention patterns
mlp_output = cache["mlp_out", 5]     # Layer 5 MLP output

# Run interventions
def ablation_hook(activations, hook):
    activations[:, 10] = 0  # Zero out neuron 10
    return activations

ablated_logits = model.run_with_hooks(
    "Hello, world!",
    fwd_hooks=[("blocks.0.mlp.hook_post", ablation_hook)]
)
```

**Resources**:
- [Documentation](https://transformerlensorg.github.io/TransformerLens/)
- [GitHub](https://github.com/neelnanda-io/TransformerLens)
- [Tutorial Notebooks](https://github.com/neelnanda-io/TransformerLens/tree/main/demos)

---

### Captum
**Purpose**: Model interpretability library from Meta

**Key Features**:
- Attribution methods (integrated gradients, saliency, etc.)
- Layer-wise relevance propagation
- Neuron importance
- Concept-based explanations

**Installation**:
```bash
pip install captum
```

**Basic Usage**:
```python
from captum.attr import IntegratedGradients, LayerConductance

# Integrated Gradients
ig = IntegratedGradients(model)
attributions = ig.attribute(inputs, target=target_class)

# Layer importance
lc = LayerConductance(model, model.layer3)
importance = lc.attribute(inputs, target=target_class)
```

**Resources**:
- [Documentation](https://captum.ai/)
- [Tutorials](https://captum.ai/tutorials/)

---

### SAELens
**Purpose**: Sparse Autoencoder training and analysis for feature decomposition

**Key Features**:
- Train sparse autoencoders on neural network activations
- Decompose polysemantic neurons
- Feature analysis and visualization
- Integration with TransformerLens

**Installation**:
```bash
pip install sae-lens
```

**Basic Usage**:
```python
from sae_lens import SparseAutoencoder

# Train SAE on activations
sae = SparseAutoencoder(
    n_inputs=768,  # GPT-2 small dimension
    n_hidden=4096,  # Overcomplete representation
    sparsity_coef=0.01
)

# Train on collected activations
sae.train(activations)

# Analyze learned features
features = sae.encode(activations)
reconstructed = sae.decode(features)
```

**Resources**:
- [GitHub](https://github.com/jbloomAus/SAELens)

---

### Circuits Explorer
**Purpose**: Interactive visualization of neural network circuits

**Key Features**:
- Visual circuit diagrams
- Interactive exploration
- Integration with common models
- Export capabilities

**Installation**:
```bash
pip install circuits-explorer
```

---

### PyTorch Hooks
**Purpose**: Built-in PyTorch functionality for accessing/modifying model internals

**Key Features**:
- Forward hooks (intercept forward pass)
- Backward hooks (intercept gradients)
- Full hooks (modify inputs/outputs)

**Basic Usage**:
```python
import torch.nn as nn

# Forward hook to save activations
activations = {}

def save_activation(name):
    def hook(module, input, output):
        activations[name] = output.detach()
    return hook

# Register hook
model.layer1.register_forward_hook(save_activation('layer1'))

# Run forward pass
output = model(input)

# Access saved activations
layer1_acts = activations['layer1']
```

---

## Specialized Tools

### Neuroscope
**Purpose**: Interactive neuron visualization

**Features**:
- Visualize what individual neurons detect
- Find maximally activating examples
- Dataset visualization overlays

**Installation**:
```bash
pip install neuroscope
```

---

### CircuitVis
**Purpose**: Visualization library for circuits and attention patterns

**Features**:
- Attention head visualizations
- Circuit diagrams
- Token-level analysis
- Interactive HTML outputs

**Installation**:
```bash
pip install circuitvis
```

---

### Inseq
**Purpose**: Interpretability for sequence models

**Features**:
- Feature attribution for transformers
- Multiple attribution methods
- Support for various architectures
- Easy-to-use API

**Installation**:
```bash
pip install inseq
```

---

## Analysis Tools

### Scikit-learn
**Purpose**: General machine learning tools useful for interpretability

**Relevant Features**:
- Dimensionality reduction (PCA, t-SNE, UMAP)
- Clustering (k-means, hierarchical)
- Manifold learning
- Statistical analysis

**Installation**:
```bash
pip install scikit-learn
```

---

### UMAP
**Purpose**: Advanced dimensionality reduction for visualization

**Usage**:
```python
import umap

# Reduce activation dimensions for visualization
reducer = umap.UMAP(n_components=2)
embedding = reducer.fit_transform(activations)
```

**Installation**:
```bash
pip install umap-learn
```

---

### NetworkX
**Purpose**: Graph analysis for circuit structures

**Usage**:
```python
import networkx as nx

# Build circuit graph
G = nx.DiGraph()
G.add_edges_from(circuit_connections)

# Analyze structure
centrality = nx.betweenness_centrality(G)
communities = nx.community.greedy_modularity_communities(G)
```

**Installation**:
```bash
pip install networkx
```

---

## Visualization Tools

### Plotly
**Purpose**: Interactive visualizations

**Features**:
- 3D plots for feature spaces
- Interactive dashboards
- Heatmaps for attention patterns
- Exportable HTML

**Installation**:
```bash
pip install plotly
```

---

### Matplotlib/Seaborn
**Purpose**: Static publication-quality visualizations

**Installation**:
```bash
pip install matplotlib seaborn
```

---

### Weights & Biases
**Purpose**: Experiment tracking and visualization

**Features**:
- Track interpretability experiments
- Log metrics and visualizations
- Compare across runs
- Share results

**Installation**:
```bash
pip install wandb
```

---

## Development Tools

### Jupyter/JupyterLab
**Purpose**: Interactive development environment

**Why it's useful**:
- Iterative exploration
- Inline visualizations
- Easy experimentation
- Shareable notebooks

**Installation**:
```bash
pip install jupyterlab
```

---

### VS Code + Python Extensions
**Purpose**: Full-featured IDE for larger projects

**Recommended Extensions**:
- Python
- Jupyter
- PyLance
- Python Debugger

---

## Model Repositories

### Hugging Face Hub
**Purpose**: Access to pre-trained models

**Usage**:
```python
from transformers import AutoModel, AutoTokenizer

model = AutoModel.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")
```

**Installation**:
```bash
pip install transformers
```

---

## Utility Libraries

### Einops
**Purpose**: Readable tensor operations

**Features**:
- Clear dimension manipulation
- Less error-prone than reshape
- Better documentation through code

**Installation**:
```bash
pip install einops
```

**Usage**:
```python
from einops import rearrange, reduce

# Rearrange dimensions clearly
output = rearrange(tensor, 'batch seq dim -> seq batch dim')

# Reduce with clear semantics
avg = reduce(tensor, 'batch seq dim -> dim', 'mean')
```

---

### Fancy Einsum
**Purpose**: Clearer Einstein summation

**Installation**:
```bash
pip install opt-einsum
```

---

## Datasets and Benchmarks

### Hugging Face Datasets
**Purpose**: Easy access to datasets

**Installation**:
```bash
pip install datasets
```

**Usage**:
```python
from datasets import load_dataset

dataset = load_dataset("openwebtext")
```

---

## Compute Infrastructure

### PyTorch with CUDA
**Setup for GPU computing**:
```bash
# Install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Accelerate
**Purpose**: Multi-GPU and distributed training

**Installation**:
```bash
pip install accelerate
```

---

## Creating Your Interpretability Environment

### Recommended Setup

**Option 1: Conda Environment**
```bash
conda create -n mech-interp python=3.10
conda activate mech-interp

# Core tools
pip install transformer-lens
pip install captum
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Analysis tools
pip install scikit-learn umap-learn networkx

# Visualization
pip install plotly matplotlib seaborn

# Development
pip install jupyterlab ipywidgets

# Utilities
pip install einops tqdm pandas numpy
```

**Option 2: pip requirements.txt**
```txt
transformer-lens>=1.0.0
captum>=0.6.0
torch>=2.0.0
torchvision>=0.15.0
transformers>=4.30.0
datasets>=2.12.0
scikit-learn>=1.3.0
umap-learn>=0.5.3
networkx>=3.1
plotly>=5.14.0
matplotlib>=3.7.0
seaborn>=0.12.0
jupyterlab>=4.0.0
einops>=0.6.1
tqdm>=4.65.0
pandas>=2.0.0
numpy>=1.24.0
wandb>=0.15.0
```

```bash
pip install -r requirements.txt
```

---

## Community Resources

### Forums and Communities
- [Alignment Forum](https://www.alignmentforum.org/) - Research discussions
- [TransformerLens Slack](https://join.slack.com/t/transformerlens/shared_invite/) - Technical help
- [EleutherAI Discord](https://discord.gg/eleutherai) - General ML interpretability

### Paper Repositories
- [Transformer Circuits Thread](https://transformer-circuits.pub/)
- [Anthropic Research](https://www.anthropic.com/research)
- [Interpretable ML Papers](https://github.com/jphall663/awesome-machine-learning-interpretability)

### Tutorial Resources
- [Neel Nanda's MI Explainer](https://www.neelnanda.io/mechanistic-interpretability/quickstart)
- [Arena - Alignment Research Engineering Accelerator](https://www.arena.education/)
- [Redwood Research Interpretability](https://www.redwoodresearch.org/)

---

## Tool Selection Guide

**For beginners**:
- Start with TransformerLens + Jupyter
- Use pre-built attribution methods from Captum
- Visualize with Matplotlib/Plotly

**For circuit discovery**:
- TransformerLens (primary tool)
- NetworkX (circuit structure)
- CircuitVis (visualization)

**For feature analysis**:
- SAELens (sparse autoencoders)
- Scikit-learn (clustering, dimensionality reduction)
- UMAP (visualization)

**For large-scale studies**:
- Accelerate (distributed computing)
- Weights & Biases (experiment tracking)
- Efficient data loading with Datasets

**For publication**:
- Matplotlib/Seaborn (figures)
- Plotly (interactive demos)
- Jupyter notebooks (supplementary material)
