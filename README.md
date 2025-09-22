# Text2Graph: Scalable Symbolic Reasoning with Graphs

## Overview

This project explores a new paradigm for symbolic reasoning over natural text.  
Traditional **symbolic regression** struggles to scale to open-domain text because:

- Converting text into discrete symbols requires predefined ontologies.  
- Defining symbolic rules or validators is brittle and domain-specific.  

We propose **graph-based symbolization** as a scalable alternative:

- **Text → Graph**: Natural text is converted into entity–relation graphs.  
- **Validation via Paths**: Correctness is learned statistically from observed graph paths, not from hard-coded rules.  
- **Graph → Text**: Graphs can be converted back to text, ensuring interpretability.  
- **Evaluation**: Semantic similarity checks and graph statistics validate information preservation.  

This creates a **closed-loop system** that bridges neural embeddings (semantic richness) and symbolic graphs (interpretability).

---

## Key Features

- **Text → Graph conversion** using LLMs (e.g. GPT-5-mini).  
- **Graph → Text reconstruction** to test round-trip fidelity.  
- **Semantic similarity evaluation** with Qwen3 embeddings.  
- **Graph analysis reports** (PDFs) with statistics, centrality, community detection, degree distribution, and visualizations.  
- **Threaded pipeline tests** for processing multiple texts in parallel.  
- **Validator framework** to learn correctness from graph paths.  

---

## Example
Input text:
```
Researchers from the University of Luxembourg conducted a controlled experiment with GPT-5, using the Malliavin–Stein method to extend existing qualitative fourth-moment theorems to quantitative formulations in both Gaussian and Poisson settings. The study revealed that GPT-5 functioned as a highly competent executor of mathematical tasks under continuous human guidance and correction, leading to new explicit convergence rates and a crucial counterexample in probability theory.
```
Graph output:
![](./graph_example.png)

## Project Structure

```

.
├── text2graph.py                # Convert text to graph (GEXF, CSVs)
├── text2graph\_graph\_only.py     # Convert text to graph (GEXF only)
├── text\_to\_graph\_loop.py        # Full loop: text → graph → text → similarity
├── llm\_call.py                  # LLM interface (via Replicate API)
├── llm\_answer\_to\_graph.py       # JSON → Gephi-compatible graph files
├── text\_similarity.py           # Embedding-based similarity metrics
├── graph\_report.py              # Generate PDF reports with graph analysis
├── test\_pipeline.py             # Test the pipeline with example texts
├── text\_to\_graph\_system\_prompt.txt   # System prompt for text→graph
├── graph\_to\_text\_system\_prompt.txt   # System prompt for graph→text
└── README.md

````

---

## Installation

### Requirements
- Python 3.10+
- [PyTorch](https://pytorch.org/)
- [sentence-transformers](https://www.sbert.net/)
- [networkx](https://networkx.org/)
- [pandas](https://pandas.pydata.org/)
- [matplotlib](https://matplotlib.org/)
- [replicate](https://replicate.com/)
- [python-dotenv](https://pypi.org/project/python-dotenv/)

### Setup
```bash
git clone https://github.com/yourusername/text2graph.git
cd text2graph
pip install -r requirements.txt
````

Make sure you configure your Replicate API key in a `.env` file:

```
REPLICATE_API_TOKEN=your_api_key_here
```

---

## Usage

### 1. Text → Graph

```bash
python text2graph.py
```

This will take an input paragraph, call the LLM, and produce:

* `graph.gexf`
* `graph-nodes.csv`
* `graph-edges.csv`

### 2. Graph → Text Loop with Similarity

```bash
python text_to_graph_loop.py
```

Runs:

* Text → Graph
* Graph → Text
* Embedding-based similarity scoring

Outputs similarity scores and prints both the LLM graph JSON and the reconstructed text.

### 3. Graph Analysis Reports

```bash
python graph_report.py
```

Generates a multi-page PDF report with:

* Graph statistics
* Centrality rankings
* Degree distributions
* Community structure
* Visualization of largest component

### 4. Pipeline Test

```bash
python test_pipeline.py
```

Processes a batch of sample texts in parallel and saves graphs + a results CSV.

---

## Example

Input text:

```
Albert Einstein was a German-born theoretical physicist who developed the theory of relativity. 
He also contributed to quantum theory and received the 1921 Nobel Prize in Physics.
```

Produces graph:

* Nodes: `Einstein`, `theory of relativity`, `quantum theory`, `Nobel Prize`
* Edges: `Einstein → developed → relativity`, `Einstein → contributed to → quantum theory`, etc.

Graph report highlights:

* 12 nodes, 15 edges
* Communities split between "Einstein’s biography" and "physics concepts"
* Highest PageRank node: `Einstein`

---

## Why Graphs?

* **Symbolic regression** struggles with text due to unbounded symbolization and rule explosion.
* **Graphs** provide:

  * Dynamic symbolization (entities and relations extracted on the fly).
  * Path-based validation instead of brittle hand-coded rules.
  * Integration with pretrained text embeddings for semantic grounding.
* This makes the system **scalable, interpretable, and domain-agnostic**.

---

## Future Work

* Train large-scale **path validators** on datasets of valid graphs.
* Explore **Graph Neural Networks** for path embeddings.
* Scale to **millions of documents** for open-domain symbolic reasoning.
* Apply to **scientific discovery** and knowledge graph induction.

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Citation

If you use this project in your research, please cite:

```
@article{bonilla2025text2graph,
  title={Graphs as Scalable Symbolic Structures for Natural Text: From Symbolic Regression to Path-Based Validation},
  author={Bonilla Salvador, Diego},
  year={2025}
}
```

```