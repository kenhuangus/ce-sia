# CE-SIA: Context Engineering for Self-Improving Agents

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

A complete implementation of the CE-SIA (Context Engineering for Self-Improving Agents) framework, demonstrating how to treat context as a first-class state variable in agentic systems.

## 📄 Table of Contents

- [Overview](#-overview)
- [The CE-SIA Paper](#-the-ce-sia-paper)
- [Architecture](#-architecture)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Running Experiments](#-running-experiments)
- [Code Structure](#-code-structure)
- [Key Features](#-key-features)
- [Results](#-results)
- [Implications for Agentic AI](#-implications-for-agentic-ai)
- [Contributing](#-contributing)
- [License](#-license)

## 🔬 Overview

CE-SIA redefines context engineering as a control problem rather than prompt formatting. Instead of treating context as static text, CE-SIA models context as an evolving state variable with:

- **Contextual MDP Framework**: Context evolves under explicit dynamics with information-theoretic objectives
- **Potential Field Evolution**: Graph-based diffusion with reward-driven updates
- **Byzantine-Resistant Aggregation**: Secure consensus for multi-agent context updates
- **Pareto-Optimal Trade-offs**: Balancing utility and bandwidth constraints
- **LLM Integration**: Real-time decision making with advanced language models

## 📚 The CE-SIA Paper

### Core Innovation

Traditional context engineering treats context as prompt text. CE-SIA treats context as **state** in an augmented Markov Decision Process:

```
(s_t, C_t) → a_t → (s_{t+1}, C_{t+1})
```

Where:
- `s_t`: Environment state (observations, tool outputs)
- `C_t`: Context state (knowledge fragments with potentials)
- `a_t`: Agent actions (tool calls, memory retrieval)

### Mathematical Framework

**Context Fragment Structure:**
```
c_i = (x_i, b_i, φ_i, τ_i, v_i)
```
- `x_i`: Semantic embedding (64D hash-based)
- `b_i`: Provenance Bloom filter
- `φ_i`: Potential (utility proxy)
- `τ_i`: Decay factor (freshness)
- `v_i`: Trust vector (reliability, authority, PII exposure)

**Potential Dynamics:**
```
dφ/dt = λLφ + ηg - ρφ⋅τ
```
Graph Laplacian diffusion with source terms and decay.

**Information-Theoretic Objective:**
```
J = E[Σ γ^t (R(s,a,C) + λ_info ⋅ InfoGain(C_t, C_{t+1}))]
```

**Security Invariants:**
```
C_safe = {C : ∀i A⋅v_i ≤ b}  // Trust bounds
C_safe = {C : ∀i provenance_policies_satisfied}
```

### Key Contributions

1. **State-Augmented MDP**: Context as first-class state variable
2. **Convex Energy Minimization**: Potential field evolution with convergence guarantees
3. **Byzantine-Resistant Updates**: Weighted median aggregation under adversarial conditions
4. **Pareto Frontier Analysis**: Information-to-bandwidth optimization
5. **Empirical Validation**: LLM-powered agents demonstrating theoretical claims

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Environment   │────│     CE-SIA       │────│     Agent       │
│   (Toy Tasks)   │    │   Framework      │    │   (LLM-based)   │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │
                    ┌───────────┼───────────┐
                    │           │           │
            ┌─────────────┐ ┌─────────┐ ┌─────────────┐
            │  Context    │ │Security │ │   LLM       │
            │  Evolution  │ │Features │ │Integration │
            │  (Graph     │ │(Bloom   │ │(Ollama)    │
            │   Diffusion)│ │ Filters,│ │            │
            │             │ │ Trust    │ │            │
            └─────────────┘ │ Vectors) │ └─────────────┘
                            └─────────┘
```

### Core Components

- **Context Space (C)**: Multiset of fragments with embeddings and potentials
- **Evolution Operator (F)**: Graph diffusion + source terms + decay
- **Selection Rule (P)**: Top-K under token budget with safety gates
- **Security Layer**: Byzantine aggregation + provenance tracking
- **LLM Integration**: Real-time decision making via Ollama

## 🚀 Installation

### Prerequisites
- Python 3.9+
- Ollama server running locally or remotely
- `qwen3-vl:32b-instruct` model loaded in Ollama

### Setup
```bash
# Clone repository
git clone <repository-url>
cd ce-sia

# Create virtual environment
python -m venv ce-sia-env

# Activate environment
ce-sia-env\Scripts\activate.bat  # Windows
# or
source ce-sia-env/bin/activate   # Linux/Mac

# Install dependencies
pip install -r requirements.txt
# or manually:
pip install numpy cryptography ollama

# Ensure Ollama is running with the model
ollama serve  # In another terminal
ollama pull qwen3-vl:32b-instruct  # If not already loaded
```

### Ollama Configuration

**Local Setup:**
```bash
# Start Ollama server
ollama serve

# Pull required model
ollama pull qwen3-vl:32b-instruct

# Verify model is available
ollama list
```

**Remote Setup:**
If running Ollama on a different machine, update the host in the code:
```python
agent = CESIAAgent(ctx=ctx, ollama_host="http://your-server-ip:11434")
```

## 🏃 Quick Start

### Basic Demo
```bash
# Run the LLM integration demo (5 episodes)
python llm_demo.py

# Expected output shows LLM choosing TOOL initially, then MEMORY
```

### Full Experiment
```bash
# Run complete 240-episode experiment with per-episode logging
ce-sia-env\Scripts\activate.bat && python run_demo.py
```

### Test Ollama Connection
```bash
# Verify Ollama setup
python test_ollama.py
```

## 🧪 Running Experiments

### Experiment Scripts

1. **`llm_demo.py`**: Quick 5-episode demo showing LLM decision making
2. **`run_demo.py`**: Full 240-episode experiment with detailed logging
3. **`test_ollama.py`**: Ollama connectivity verification

### Model Configuration

**Important**: All experiments in this codebase were conducted using the `qwen3-vl:32b-instruct` model via Ollama. Configure your `.env` file accordingly:

```bash
# .env file
OLLAMA_HOST=http://192.168.1.164:11434
OLLAMA_MODEL=qwen3-vl:32b-instruct
```

The results and performance metrics documented throughout this README are specifically validated with this model configuration.

### Configuration Options

```python
# Customize experiment parameters
env = ToyTaskEnv(
    n_tasks=60,        # Number of unique tasks
    poison_rate=0.18,  # Adversarial poisoning probability
    rng_seed=123       # Reproducibility
)

ctx = CESIAContext(
    embed_dim=64,          # Embedding dimension
    token_budget=700,      # Max tokens per context
    top_k=20,             # Max fragments to select
    anomaly_threshold=3.2, # Quarantine threshold
    tool_authority_max=0.8 # Trust bounds
)

agent = CESIAAgent(
    ctx=ctx,
    ollama_host="http://192.168.1.164:11434",  # Ollama server
    model="qwen3-vl:32b-instruct"              # LLM model
)
```

### Output Interpretation

**Per-Episode Logging:**
```
Episode 7: Task 52 | MEMORY | SUCCESS | 18 tokens | Context: 4
```
- **Episode**: Episode number
- **Task**: Task ID being solved
- **Action**: TOOL (query external) or MEMORY (retrieve from context)
- **Result**: SUCCESS/FAILED based on ground truth matching
- **Tokens**: Context token cost
- **Context**: Total stored fragments

**Summary Statistics:**
```
Episodes=240 | Success=87.5% | Tool=169 Memory=71 | AvgContextTokens≈104.2
```
- **Memory Actions (71)**: Proof of LLM context retrieval working
- **87.5% Success Rate**: High performance with intelligent decisions
- **Context Fragments**: Knowledge base growth over time

## 📁 Code Structure

```
ce-sia/
├── __init__.py          # Package exports
├── core.py              # CESIAContext - Main context management
├── agent.py             # CESIAAgent - LLM-powered decision making
├── environment.py       # ToyTaskEnv - Benchmark environment
├── bloom.py             # BloomFilter, HierarchicalBloom - Provenance
├── security.py          # weighted_median - Byzantine aggregation
└── utils.py             # hash_embedding, cosine_sim - Utilities

├── run_demo.py          # Main experiment runner
├── llm_demo.py          # Quick LLM demonstration
├── test_ollama.py       # Connectivity testing
├── requirements.txt     # Dependencies
└── README.md           # This file
```

### Key Classes

- **`CESIAContext`**: Manages context fragments, evolution, selection
- **`CESIAAgent`**: LLM-powered agent with decision making
- **`ContextFragment`**: Individual knowledge pieces with metadata
- **`ToyTaskEnv`**: Deterministic task environment with poisoning

### LLM Integration Points

1. **Decision Making**: `CESIAAgent.act()` - Choose TOOL vs MEMORY
2. **Context Search**: LLM parses knowledge base for answers
3. **Intelligent Retrieval**: Uses embeddings + provenance for selection

## ✨ Key Features

### 🔬 Research Features
- **Contextual MDP**: State-augmented decision processes
- **Potential Fields**: Graph diffusion with convergence guarantees
- **Information Theory**: Entropy and JSD-based objectives
- **Security**: Byzantine-resistant aggregation
- **Scalability**: Token-budgeted selection

### 🤖 LLM Integration
- **Real-time Decisions**: Ollama API integration
- **Intelligent Parsing**: Context understanding and retrieval
- **Fallback Logic**: Graceful degradation if LLM fails
- **Retry Mechanisms**: Network resilience

### 🛡️ Security & Robustness
- **Cryptographic Signatures**: RSA-PSS fragment authentication
- **Provenance Tracking**: Hierarchical Bloom filters
- **Trust Vectors**: Multi-dimensional reliability assessment
- **Anomaly Detection**: Z-score based quarantine

### 📊 Experimental Validation
- **Per-episode Logging**: Detailed progress tracking
- **Performance Metrics**: Success rates, memory usage, token costs
- **Scalability Testing**: Large context bases with efficient selection
- **Ablation Support**: Configurable components for comparison

## 📈 Results

### Performance Metrics

**Full 240-Episode Experiment:**
- **Success Rate**: 87.5%
- **Memory Retrievals**: 71 actions (30% of decisions)
- **Context Growth**: 57 fragments accumulated
- **Security**: 32 safe, 25 quarantined fragments
- **Token Efficiency**: 104.2 average tokens per episode

### LLM Decision Making

**Pattern Observed:**
1. **Early Episodes**: TOOL actions to build knowledge base
2. **Mid Episodes**: Mix of TOOL and MEMORY as context grows
3. **Late Episodes**: Predominantly MEMORY for learned tasks
4. **Intelligent Choice**: LLM correctly identifies when answers exist in context

**Example Episode Log:**
```
Episode 7: Task 52 | MEMORY | SUCCESS | 18 tokens | Context: 4
Episode 27: Task 34 | MEMORY | SUCCESS | 77 tokens | Context: 18
Episode 41: Task 7 | MEMORY | SUCCESS | 105 tokens | Context: 28
```

### Security Validation

- **Byzantine Resistance**: Weighted median aggregation withstands poisoning
- **Provenance Integrity**: Cryptographic attestations prevent tampering
- **Anomaly Detection**: Automatic quarantine of suspicious fragments
- **Trust Dynamics**: Adaptive reliability assessment

## 🔮 Implications for Agentic AI Development

### Paradigm Shift: Context as State

CE-SIA represents a fundamental shift from **context-as-text** to **context-as-state**:

**Traditional Approach:**
```
Prompt = Static_Text + Query
```

**CE-SIA Approach:**
```
State = (Environment_State, Context_State)
Context_State evolves via learned dynamics
```

### Key Breakthroughs

1. **Mathematical Rigor**: Context evolution with convergence guarantees
2. **Security by Design**: Byzantine resistance built into the framework
3. **Scalability**: Token-budgeted selection for real-world constraints
4. **LLM Integration**: Leveraging advanced language models for reasoning

### Future Directions

1. **Multi-Agent Systems**: Distributed context consensus across agents
2. **Long-Term Memory**: Hierarchical context organization
3. **Cross-Modal Context**: Beyond text to include images, code, data
4. **Meta-Learning**: Context evolution strategies that adapt to tasks
5. **Production Deployment**: Integration with existing agent frameworks

### Real-World Applications

- **Code Generation**: Context-aware code completion and debugging
- **Research Assistance**: Knowledge accumulation across sessions
- **Conversational AI**: Long-term relationship building
- **Autonomous Systems**: Experience accumulation and transfer
- **Educational AI**: Personalized learning progression

### Development Impact

CE-SIA provides a **blueprint for self-improving agents** that:
- Learn continuously from experience
- Maintain knowledge securely
- Scale to complex reasoning tasks
- Adapt to new domains efficiently

This framework establishes context engineering as a core competency for advanced AI systems, moving beyond prompt engineering to systematic knowledge management.

## 🤝 Contributing

Contributions welcome! Areas of interest:
- Additional benchmark environments
- Alternative LLM integrations
- Security enhancements
- Performance optimizations
- Documentation improvements

Please open issues for bugs or feature requests.

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

## 📚 References

- **CE-SIA Paper**: Context Engineering for Self-Improving Agents
- **Ollama**: Local LLM serving infrastructure
- **Qwen3-VL**: Vision-language model for decision making
- **Related Work**: ACE, Reflexion, TracLLM frameworks

---

**Built with ❤️ for advancing agentic AI through principled context engineering**
