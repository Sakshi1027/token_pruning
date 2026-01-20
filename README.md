# 📉 Financial Token Pruner

A high-performance, AI-driven tool designed to optimize financial transcripts by intelligently pruning less informative tokens while preserving critical data, entities, and sentiment.

![Demo](https://img.shields.io/badge/Status-Active-brightgreen)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-ff4b4b)
![NLP](https://img.shields.io/badge/NLP-DistilBERT-yellow)

## 🚀 Overview

Financial transcripts are often dense and filled with conversational "fluff." This project provides a specialized solution to extract the core information density from earnings calls, financial reports, and meeting notes. By combining **DistilBERT embeddings** with a custom **MLP-based importance ranker**, the tool identifies and preserves high-value tokens while reducing overall length.

---

## ✨ Key Features

- **🧠 AI Importance Ranking**: Uses a custom-trained Multi-Layer Perceptron (MLP) on top of DistilBERT to score the informational value of every token.
- **🛡️ Financial Guardrails**: Integrated regex heuristics ensure that "Must-Keep" items—such as currency values, percentages, years, quarters, and key financial terms—are never pruned.
- **🎭 Sentiment Preservation**: Automatically monitors the sentiment of the text before and after pruning to ensure the original message's tone remains intact.
- **🔥 Importance Heatmap**: Visualizes the AI's decision-making process by highlighting preserved tokens in green and striking through pruned ones.
- **📉 Information Volatility Map**: A dynamic area chart that tracks information density throughout the transcript, helping you identify data-heavy "peaks" and conversational "valleys."
- **📝 Multi-Format Export**: Download your results as clean `.txt` files or structured `.csv` reports.

---

## 🛠️ Tech Stack

- **Core Logic**: Python, PyTorch
- **Embeddings**: Hugging Face Transformers (DistilBERT)
- **Sentiment Analysis**: DistilBERT-SST-2
- **Frontend**: Streamlit
- **Data Handling**: NumPy, Pandas, Regex
- **Visualization**: HTML/CSS Heatmaps, Streamlit Charts

---

## ⚙️ Installation & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/Sakshi1027/token_pruning.git
cd token_pruning
```

### 2. Install Dependencies
```bash
pip install torch transformers streamlit numpy pandas
```

### 3. Run the Application
```bash
streamlit run app.py
```

---

## 🔬 How It Works

1. **Embedding**: The input text is passed through **DistilBERT** to generate contextualized embeddings for each token.
2. **Scoring**: A custom **MLP (PrunerMLP)** takes these embeddings and outputs an importance score for each token.
3. **Filtering**: 
    - Tokens are filtered based on a user-defined threshold.
    - **Heuristics** override the filter to protect critical financial entities (e.g., "$100M", "Q3", "Revenue").
4. **Validation**: The tool compares the sentiment of the pruned output against the original to verify semantic health.

---

## 📂 Project Structure

- `app.py`: The main Streamlit dashboard and pruning logic.
- `pruner_ckpt/`: Contains the pre-trained weights (`pruner.pth`) for the MLP ranker.
- `aiml.ipynb`: Research and training notebook for model development.
- `artifacts/`: (Optional) Pickle files containing training data and complexity scores.

---

## 🤝 Contributing

Contributions are welcome! If you'd like to improve the model or add features:
1. Fork the repo.
2. Create your feature branch (`git checkout -b feature/AmazingFeature`).
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4. Push to the branch (`git push origin feature/AmazingFeature`).
5. Open a Pull Request.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---
*Created with ❤️ for the 5th Sem AIML Lab Project.*
