🧠 Patent Function Modelling & Analysis (PFMA)



📖 Table of Contents
Overview
Key Features
System Architecture
Technical Workflow
Installation
Usage Guide
Example Workflow
Core Methodology
Research Background
Future Scope
Contributors
License
Acknowledgments
🚀 Overview
Patent Function Modelling & Analysis (PFMA) is an AI-driven framework designed to analyze, model, and compare patents based on their functional mechanisms.
The system automates the process of extracting functions from patent claims and descriptions, comparing them to prior-art patents, and identifying novel functional advancements using Natural Language Processing (NLP) and semantic similarity models.
This project bridges functional modelling theory (as pioneered by Dr. Anuj Grover) with modern AI techniques for automated prior-art search and inventive step assessment.
🧩 Key Features
🧠 AI-Driven Function Modelling: Automatically identifies actions, components, and relationships from patent texts.
🔍 Prior Art Analysis: Detects overlapping or derivative functions from existing patents.
📊 Visual Function Mapping: Generates interactive function graphs to illustrate innovation paths.
💡 Novelty Highlighting: Differentiates new, modified, and reused technical elements.
⚙️ Explainable NLP: Uses interpretable embeddings and clustering to ensure traceable insights.
🏗️ System Architecture
📦 Patent-Function-Modelling-Analysis/
│
├── data/
│   ├── input/                  # Proposed and prior-art patent documents
│   ├── processed/              # Tokenized and structured patent data
│   └── outputs/                # Function models, reports, and graphs
│
├── src/
│   ├── data_extraction.py      # Patent parsing and preprocessing
│   ├── function_modelling.py   # Function extraction via NLP pipelines
│   ├── prior_art_matching.py   # Similarity computation and novelty detection
│   ├── visualizer.py           # Visualization of function relationships
│   └── utils/                  # Shared helper modules
│
├── models/                     # Pre-trained embeddings and similarity models
├── notebooks/                  # Research experiments and model evaluation
├── app/                        # (Optional) Web-based interface (Streamlit/Flask)
├── requirements.txt            # Project dependencies
└── README.md                   # Documentation
🔄 Technical Workflow
graph LR
A[Patent Input] --> B[Text Preprocessing]
B --> C[Function Extraction (NLP)]
C --> D[Semantic Embedding (BERT/SciBERT)]
D --> E[Prior Art Comparison]
E --> F[Novelty Detection]
F --> G[Function Graph Visualization]
G --> H[Reports & Insights]
⚙️ Installation
# Clone the repository
git clone https://github.com/Hrithik7869/Patent-Function-Modelling-Analysis.git
cd Patent-Function-Modelling-Analysis

# Create a virtual environment
python -m venv venv
source venv/bin/activate       # (Linux/Mac)
venv\Scripts\activate          # (Windows)

# Install dependencies
pip install -r requirements.txt
💻 Usage Guide
Step 1: Prepare Input
Place:
current_patent.txt → /data/input/
prior-art files → /data/prior_art/
Step 2: Run Function Extraction
python src/function_modelling.py
Step 3: Run Prior Art Matching
python src/prior_art_matching.py
Step 4: Generate Visualizations
python src/visualizer.py
Outputs are saved in /data/outputs/ as:
function_model.json
comparison_report.csv
innovation_summary.txt
🧮 Example Workflow
Stage	Process	Output
1️⃣	Patent text parsing	Cleaned and tokenized text
2️⃣	Function extraction	Verb–object functional pairs
3️⃣	Embedding generation	Sentence-BERT vector set
4️⃣	Prior art similarity	Semantic comparison matrix
5️⃣	Novelty analysis	Ranked novelty scores
6️⃣	Visualization	Interactive function network
🧠 Core Methodology
Language Model: Sentence-BERT / SciBERT for semantic embedding
NLP Pipeline: Tokenization, POS tagging, dependency parsing
Similarity Measure: Cosine distance between embedding vectors
Graph Modelling: NetworkX / PyVis for relationship mapping
Visualization: Matplotlib + interactive HTML output
🧬 Research Background
This project operationalizes functional modelling theory from TRIZ and patent analytics — enabling machine interpretation of what a system does, rather than how it looks.
Inspired by Dr. Anuj Grover’s academic contributions, the system leverages AI to automate prior-art mapping and inventive-step analysis, accelerating R&D intelligence.
🔭 Future Scope
Integration with USPTO / WIPO APIs for real-time prior-art retrieval
Advanced graph neural networks (GNNs) for relational reasoning
Inclusion of non-textual data (drawings, block diagrams)
Deployment as a web dashboard using Streamlit or FastAPI
Support for multilingual patent corpora (EN/JP/CN/DE)
👥 Contributors
Name	Role	GitHub
Prabhakar Singhour	Lead Developer & Researcher	—
Hrithik Shyam Mulik	AI Developer & Patent Analyst	@Hrithik7869
Priyanshu Gupta	Data & Visualization Engineer	—
📜 License
This project is licensed under the MIT License.
You are free to use, modify, and distribute it for both research and educational purposes.
🌟 Acknowledgments
Dr. Anuj Grover, for pioneering the concept of Function Modelling in patents.
Open-source NLP community — Hugging Face, spaCy, NLTK.
Research support and collaboration by the PFMA Development Team.
🧩 Citation
If you use this framework in your research or publication, please cite:
@misc{pfma2025,
  title  = {Patent Function Modelling & Analysis (PFMA)},
  author = {Singhour, Prabhakar and Mulik, Hrithik Shyam and Gupta, Priyanshu},
  year   = {2025},
  url    = {https://github.com/Hrithik7869/Patent-Function-Modelling-Analysis},
  note   = {AI-powered Patent Comparison and Function Extraction Framework}
}
