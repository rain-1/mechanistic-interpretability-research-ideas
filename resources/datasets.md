# Datasets for Mechanistic Interpretability Research

## Overview

Choosing the right dataset is crucial for interpretability research. Different datasets serve different purposes - from controlled synthetic tasks to naturalistic data that reveals emergent behaviors.

## Synthetic Datasets

### Modular Arithmetic
**Purpose**: Study algorithmic learning and grokking

**Description**: Simple tasks like addition, multiplication mod N

**Why useful**:
- Ground truth algorithms known
- Can verify if model learns "correct" algorithm
- Studies grokking phenomenon
- Controlled complexity

**Example**:
```python
def create_modular_arithmetic_dataset(operation='add', mod=113, train_fraction=0.3):
    """
    Create dataset of modular arithmetic problems
    """
    data = []

    for a in range(mod):
        for b in range(mod):
            if operation == 'add':
                result = (a + b) % mod
            elif operation == 'multiply':
                result = (a * b) % mod

            data.append({
                'input': f"{a} {operation} {b}",
                'output': result,
                'a': a,
                'b': b
            })

    # Split into train/test
    random.shuffle(data)
    split_idx = int(len(data) * train_fraction)

    return {
        'train': data[:split_idx],
        'test': data[split_idx:]
    }
```

**Research applications**:
- Circuit discovery for arithmetic
- Training dynamics and phase transitions
- Compositional generalization
- Grokking studies

---

### Synthetic Language Tasks
**Purpose**: Controlled linguistic phenomena

**Examples**:
- **Bracket matching**: `(()())` → valid/invalid
- **Copy tasks**: `abc` → `abc`
- **Reverse tasks**: `abc` → `cba`
- **Pattern completion**: `abab` → `ab`

**Why useful**:
- Clear success criteria
- Known algorithmic solutions
- Isolate specific capabilities
- Fast to train

**Example**:
```python
def create_bracket_matching_dataset(max_depth=5, n_samples=10000):
    """
    Create balanced bracket sequences
    """
    data = []

    for _ in range(n_samples):
        # Generate random valid bracket sequence
        depth = random.randint(1, max_depth)
        sequence = generate_balanced_brackets(depth)

        data.append({
            'input': sequence,
            'output': 'valid',
            'label': 1
        })

        # Generate invalid sequence
        invalid = corrupt_brackets(sequence)

        data.append({
            'input': invalid,
            'output': 'invalid',
            'label': 0
        })

    return data
```

---

### Toy Vision Tasks
**Purpose**: Study visual feature learning

**Examples**:
- **MNIST**: Handwritten digits (simple baseline)
- **Colored MNIST**: MNIST with color (study spurious correlations)
- **Synthetic shapes**: Circles, squares, triangles
- **Textured shapes**: Study texture vs shape bias

**Why useful**:
- Interpretable features (edges, corners, etc.)
- Fast training
- Can control exactly what patterns exist

**Example**:
```python
def create_synthetic_shapes(n_samples=1000, image_size=28):
    """
    Create simple shape classification task
    """
    shapes = ['circle', 'square', 'triangle']
    data = []

    for _ in range(n_samples):
        shape = random.choice(shapes)
        image = draw_shape(shape, image_size)

        # Add noise
        image += np.random.normal(0, 0.1, image.shape)

        data.append({
            'image': image,
            'label': shapes.index(shape),
            'shape': shape
        })

    return data
```

---

## Language Datasets

### OpenWebText
**Purpose**: Large-scale language modeling (GPT-2 scale)

**Description**: Open-source recreation of WebText used to train GPT-2

**Size**: ~40GB of text

**Why useful**:
- Standard benchmark
- Naturalistic data
- Diverse domains
- Replicates GPT-2 training

**Access**:
```python
from datasets import load_dataset

dataset = load_dataset("openwebtext")
```

**Research applications**:
- Circuit discovery in language models
- Feature analysis across domains
- Training dynamics studies

---

### The Pile
**Purpose**: Diverse large-scale pretraining

**Description**: 825GB dataset with 22 diverse sources

**Components**:
- Books (Books3, BookCorpus)
- Code (GitHub)
- Academic (ArXiv, PubMed)
- Web (Common Crawl)
- Dialogue (Ubuntu IRC, HackerNews)

**Why useful**:
- High diversity
- Domain-specific analysis possible
- Standard for many models
- Comprehensive

**Access**:
```python
from datasets import load_dataset

# Load full pile
pile = load_dataset("EleutherAI/pile")

# Load specific component
arxiv = load_dataset("EleutherAI/pile", "arxiv")
```

**Research applications**:
- Cross-domain feature analysis
- Circuit universality studies
- Domain-specific capability emergence

---

### C4 (Colossal Clean Crawled Corpus)
**Purpose**: Clean web text for training

**Description**: Cleaned Common Crawl data

**Size**: ~750GB

**Why useful**:
- Cleaner than raw Common Crawl
- Used by T5, many other models
- Standard benchmark

**Access**:
```python
from datasets import load_dataset

c4 = load_dataset("c4", "en")
```

---

### TinyStories
**Purpose**: Small-scale language modeling with simple concepts

**Description**: Stories using limited vocabulary, written for children

**Why useful**:
- Smaller models can learn it well
- Simpler concepts to interpret
- Faster iteration
- Good for initial experiments

**Access**:
```python
from datasets import load_dataset

tinystories = load_dataset("roneneldan/TinyStories")
```

**Research applications**:
- Prototype interpretability methods
- Study story understanding
- Fast experiments

---

### Code Datasets

#### The Stack
**Purpose**: Code understanding and generation

**Description**: 6TB of permissively licensed code

**Why useful**:
- Study algorithmic circuits
- More structured than natural language
- Can verify correctness
- Multiple programming languages

**Access**:
```python
from datasets import load_dataset

# Load specific language
python_code = load_dataset("bigcode/the-stack", data_dir="data/python")
```

#### CodeParrot
**Purpose**: Python code specifically

**Research applications**:
- Algorithmic circuit discovery
- Code completion interpretability
- Bug detection circuits

---

## Vision Datasets

### ImageNet
**Purpose**: Standard image classification benchmark

**Description**: 1000 classes, ~1.2M training images

**Why useful**:
- Standard benchmark
- Well-studied
- Diverse visual concepts
- Pre-trained models available

**Research applications**:
- Visual feature analysis
- Hierarchical feature learning
- Transfer learning interpretability

---

### CIFAR-10/CIFAR-100
**Purpose**: Smaller image classification

**Description**:
- CIFAR-10: 10 classes, 60K 32x32 images
- CIFAR-100: 100 classes, 60K 32x32 images

**Why useful**:
- Faster than ImageNet
- Still meaningful
- Good for prototyping

**Access**:
```python
from torchvision import datasets

cifar10 = datasets.CIFAR10(root='./data', train=True, download=True)
```

---

## Specialized Interpretability Datasets

### IOI (Indirect Object Identification)
**Purpose**: Study specific linguistic circuit

**Description**: Sentences like "When Mary and John went to the store, John gave a drink to Mary"

**Why useful**:
- Designed for interpretability research
- Clear success criteria
- Tests specific capability
- Well-studied circuit

**Example**:
```python
def create_ioi_dataset(n_samples=1000):
    """
    Create Indirect Object Identification examples
    """
    names = ['Mary', 'John', 'Sarah', 'Bob', 'Alice']
    templates = [
        "When {A} and {B} went to the {place}, {B} gave a {item} to",
        "After {A} and {B} finished lunch, {B} handed the {item} to",
        # ... more templates
    ]

    data = []

    for _ in range(n_samples):
        template = random.choice(templates)
        A, B = random.sample(names, 2)
        place = random.choice(['store', 'park', 'office'])
        item = random.choice(['drink', 'book', 'pen'])

        sentence = template.format(A=A, B=B, place=place, item=item)

        data.append({
            'text': sentence,
            'answer': A,  # Expect indirect object (A, not B)
            'subject': B,
            'indirect_object': A
        })

    return data
```

**Research applications**:
- Circuit discovery
- Attention head analysis
- Compositional understanding

---

### Greater-Than Task
**Purpose**: Study numerical reasoning

**Description**: Compare two numbers

**Why useful**:
- Clear algorithmic solution
- Tests feature composition
- Multiple difficulty levels

**Example**:
```python
def create_greater_than_dataset(max_digits=3):
    """
    Create number comparison task
    """
    data = []

    for _ in range(10000):
        a = random.randint(0, 10**max_digits - 1)
        b = random.randint(0, 10**max_digits - 1)

        text = f"{a} {b}"
        answer = ">" if a > b else ("=" if a == b else "<")

        data.append({
            'input': text,
            'output': answer,
            'a': a,
            'b': b
        })

    return data
```

---

## Benchmark Datasets

### GLUE/SuperGLUE
**Purpose**: Language understanding benchmarks

**Tasks**:
- Sentiment analysis
- Natural language inference
- Question answering
- Coreference resolution

**Why useful**:
- Standard evaluation
- Multiple capabilities
- Well-studied

**Access**:
```python
from datasets import load_dataset

glue_cola = load_dataset("glue", "cola")
superglue_boolq = load_dataset("super_glue", "boolq")
```

---

### BIG-bench
**Purpose**: Beyond the Imitation Game benchmark

**Description**: 200+ diverse tasks

**Why useful**:
- Test capability emergence
- Diverse capabilities
- Identify phase transitions
- Scale studies

**Access**:
```python
from datasets import load_dataset

bigbench = load_dataset("bigbench", "logical_deduction")
```

---

## Choosing a Dataset

### For Initial Exploration
**Recommended**: Synthetic tasks (modular arithmetic, brackets)
- Fast iteration
- Known ground truth
- Easy to verify understanding

### For Circuit Discovery
**Recommended**: IOI, Greater-Than, specific synthetic tasks
- Clear behaviors to explain
- Manageable model size
- Well-defined success

### For Feature Analysis
**Recommended**: ImageNet (vision), OpenWebText (language)
- Rich feature spaces
- Naturalistic
- Standard benchmarks

### For Training Dynamics
**Recommended**: Modular arithmetic (grokking), TinyStories
- Can afford many training runs
- Clear phase transitions
- Interpretable outcomes

### For Large-Scale Studies
**Recommended**: The Pile, C4, ImageNet
- Comprehensive coverage
- Used by production models
- Generalizable findings

---

## Creating Custom Datasets

### Design Principles

**1. Clear Success Criteria**
```python
def verify_solution(model_output, ground_truth):
    """
    Unambiguous correctness check
    """
    return model_output == ground_truth
```

**2. Controlled Complexity**
```python
def create_curriculum(difficulty_levels):
    """
    Progressive difficulty for studying learning dynamics
    """
    datasets = []

    for level in difficulty_levels:
        dataset = generate_examples(complexity=level)
        datasets.append(dataset)

    return datasets
```

**3. Interpretable Features**
- Use features humans understand
- Enable validation of learned representations
- Support qualitative analysis

**4. Sufficient Diversity**
```python
def ensure_diversity(dataset):
    """
    Check dataset covers feature space adequately
    """
    feature_coverage = analyze_feature_distribution(dataset)

    assert feature_coverage > threshold, "Dataset too narrow"
```

---

## Data Preprocessing

### Text Preprocessing
```python
def preprocess_text(text, tokenizer):
    """
    Standard text preprocessing for interpretability
    """
    # Tokenize
    tokens = tokenizer.encode(text)

    # Track token-to-text mapping for interpretability
    token_text_mapping = tokenizer.convert_ids_to_tokens(tokens)

    return {
        'tokens': tokens,
        'token_strings': token_text_mapping,
        'original_text': text
    }
```

### Image Preprocessing
```python
def preprocess_image(image, track_transforms=True):
    """
    Preprocess while maintaining interpretability
    """
    original = image.copy()

    # Normalize
    normalized = (image - mean) / std

    if track_transforms:
        return {
            'preprocessed': normalized,
            'original': original,
            'transforms_applied': ['normalize']
        }

    return normalized
```

---

## Dataset Documentation

When using datasets for interpretability, document:
- **Source**: Where data came from
- **Preprocessing**: Exact steps applied
- **Statistics**: Size, distribution, coverage
- **Known biases**: What patterns might mislead interpretability
- **Version**: Dataset version for reproducibility

Example:
```python
dataset_metadata = {
    'name': 'IOI-v1',
    'source': 'synthetic_generation',
    'n_samples': 10000,
    'preprocessing': ['tokenize', 'pad_to_length'],
    'known_biases': ['limited vocabulary', 'template-based'],
    'created': '2024-01-15',
    'version': '1.0'
}
```
