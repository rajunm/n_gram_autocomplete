# N-Gram Language Model for Autocomplete

An N-gram based natural language processing (NLP) model that predicts the most likely next word in a sequence. This project was developed as a practical application of concepts learned during the **Coursera Natural Language Processing Specialization** by DeepLearning.AI.

## 🚀 Overview
This project implements a statistical language model using N-grams. By analyzing a corpus of text, the model calculates the probability of a word occurring based on the preceding $n-1$ words. 

**Example:**
* **Input:** `['I', 'am']`
* **Prediction:** `going` (based on the highest probability in the training data)

---

## ✨ Features
* **N-gram Generation:** Supports Bigrams, Trigrams, and higher-order N-grams.
* **Probability Estimation:** Calculates maximum likelihood estimates for word sequences.
* **Smoothing:** Implements $k$-smoothing (Laplace smoothing) to handle out-of-vocabulary (OOV) words and zero-count sequences.
<!-- * **Perplexity Calculation:** Evaluates model performance by calculating the perplexity score on a test set. -->

---

## 🛠️ Mathematical Foundation
The model estimates the probability of a word $w_t$ given its history $h$:

$$P(w_t | w_{t-n+1}, \dots, w_{t-1}) = \frac{C(w_{t-n+1}, \dots, w_t)}{C(w_{t-n+1}, \dots, w_{t-1})}$$

Where $C$ represents the count of the specific sequence in the training corpus. To avoid the "zero-probability" problem, we apply **Laplace Smoothing**:

$$P(w_n | w_{1}^{n-1}) = \frac{C(w_{1}^{n}) + k}{C(w_{1}^{n-1}) + k|V|}$$

---

## 📂 Project Structure
```text
├── data/               # Text data files (.txt)
├── src/                # Source code
│   ├── data_utils.py   # Data cleaning and tokenization
│   ├── n_gram.py       # N-gram count and probability logic
│   └── prediction.py   # Autocomplete prediction functions
├── main.py             # Entry point for the application
├── .gitignore          # Files to exclude from version control
├── requirements.txt    # Project dependencies
└── README.md           # Project documentation
```
## Running the Application
1. Clone the repository:
```bash
git clone https://github.com/rajunm/n_gram_autocomplete.git
cd n_gram_autocomplete
```
2. Create a virtual environment (optional but recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```
3. Install dependencies:
```bash
pip install -r requirements.txt
```
4. Run the application:
```bash
streamlit run main.py
```