# Amazon Alexa Sentiment Analysis

A Machine Learning and Natural Language Processing (NLP) project that analyzes customer reviews and feedback for Amazon Alexa products to perform sentiment classification.

## 📌 Project Overview
This project processes customer reviews of various Amazon Alexa product variations (e.g., Echo Dot, Charcoal Fabric, Walnut Finish) to classify user sentiment. By utilizing text preprocessing, tokenization, feature extraction (TF-IDF / Count Vectorization), and Machine Learning classifiers, the model effectively predicts whether a customer review expresses positive or negative sentiment.

---

## 📊 Dataset Information
- **Source File:** `amazon_alexa.tsv` (Tab-Separated Values)
- **Total Records:** 3,150 customer reviews
- **Columns:**
  - `rating`: Customer rating (1 to 5 stars)
  - `date`: Review date
  - `variation`: Alexa product variation/model type
  - `verified_reviews`: Raw text review submitted by the customer
  - `feedback`: Target sentiment label (`1` for positive sentiment, `0` for negative sentiment)

---

## 🛠️ Key Pipeline & Techniques
1. **Exploratory Data Analysis (EDA):**
   - Rating distributions & variation counts visualisations using `seaborn` and `matplotlib`.
   - Review length calculation and distribution analysis.
   - WordCloud visualisations for positive vs. negative feedback.
2. **Text Preprocessing & NLP:**
   - Cleaning text (removing punctuation, special characters, and numbers using `re`).
   - Converting text to lowercase and tokenizing.
   - Removing English stop words (`nltk.corpus.stopwords`).
   - Stemming words (`PorterStemmer`).
3. **Feature Engineering & Vectorization:**
   - Transforming text into numerical features using `CountVectorizer` / `TfidfVectorizer`.
4. **Model Training & Evaluation:**
   - Splitting dataset into training and testing sets (`train_test_split`).
   - Classifier training (Random Forest Classifier, Decision Trees, Naive Bayes).
   - Evaluation via Confusion Matrix, Classification Report, Precision, Recall, and Accuracy score.

---

## 📁 Repository Structure
```
Alexa-sentiment-analysis/
│
├── amazonalexa.ipynb      # Main Jupyter Notebook containing EDA, NLP pipeline & ML models
├── amazon_alexa.tsv       # Dataset containing Amazon Alexa product reviews & ratings
├── requirements.txt       # Dependencies for running the project locally
├── .gitignore             # Git ignore file
└── README.md              # Project documentation
```

---

## ⚙️ Installation & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/MV13-tech/Alexa-sentiment-analysis.git
cd Alexa-sentiment-analysis
```

### 2. Install Required Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch Jupyter Notebook
```bash
jupyter notebook amazonalexa.ipynb
```
Or open `amazonalexa.ipynb` in VS Code / Google Colab / JupyterLab.

---

## 📜 Dependencies
- Python 3.x
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- NLTK
- WordCloud

---

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check out the repository and open an issue or pull request.
