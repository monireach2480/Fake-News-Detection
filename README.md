# 📰 Fake News Detector

A machine learning-powered web application that classifies news articles as **Reliable** or **Unreliable** using natural language processing and decision tree classification.

## 🌟 Features

- **Real-time Classification**: Instantly analyze news articles for reliability
- **Clean Web Interface**: User-friendly Streamlit-based UI
- **Text Preprocessing**: Advanced NLP preprocessing with stemming and stop-word removal
- **High Accuracy**: Achieved 88.9% accuracy on test data
- **Responsive Design**: Works seamlessly across different screen sizes

## 🛠️ Technology Stack

- **Backend**: Python
- **Machine Learning**: scikit-learn (Decision Tree Classifier)
- **Text Vectorization**: TF-IDF (Term Frequency-Inverse Document Frequency)
- **NLP Processing**: NLTK (Porter Stemmer, Stop Words)
- **Web Framework**: Streamlit
- **Model Persistence**: Pickle

## 📊 Model Performance

- **Algorithm**: Decision Tree Classifier
- **Vectorization**: TF-IDF with 98,668 features
- **Test Accuracy**: 88.9%
- **Dataset Size**: 20,800 news articles
- **Train-Test Split**: 80-20

## 🚀 Quick Start

### Prerequisites

```bash
pip install streamlit scikit-learn nltk pickle pandas numpy
```

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/fake-news-detector.git
   cd fake-news-detector
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download NLTK data** (if not already present)
   ```python
   import nltk
   nltk.download('stopwords')
   ```

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

5. **Open your browser** and navigate to `http://localhost:8501`

## 📱 Application Interface

### Reliable News Detection
![Reliable News Screenshot](images/reliable_news.png)
*When news is classified as reliable, users see a green success message with checkmark*

### Unreliable News Detection
![Unreliable News Screenshot](images/unreliable_news.png)
*When news is classified as unreliable, users see a red warning message with alert icon*

## 🔧 Project Structure

```
fake-news-detector/
│
├── Model_Training.ipynb    # Jupyter notebook for model training
├── app.py                 # Streamlit web application
├── model.pkl             # Trained decision tree model
├── vector.pkl            # TF-IDF vectorizer
├── data.csv              # Training dataset (not included)
├── requirements.txt      # Python dependencies
├── images/              # Screenshots for README
│   ├── reliable_news.png
│   └── unreliable_news.png
└── README.md            # Project documentation
```

## 💡 How It Works

1. **Text Preprocessing**:
   - Remove non-alphabetic characters
   - Convert to lowercase
   - Remove stop words
   - Apply Porter stemming

2. **Feature Extraction**:
   - Convert preprocessed text to TF-IDF vectors
   - Generate numerical features for machine learning

3. **Classification**:
   - Use trained Decision Tree model for prediction
   - Output: 0 (Reliable) or 1 (Unreliable)

## 📈 Model Training Process

The model was trained using the following pipeline:

1. **Data Loading**: 20,800 news articles with labels
2. **Data Cleaning**: Handle missing values and text preprocessing
3. **Feature Engineering**: TF-IDF vectorization
4. **Model Training**: Decision Tree Classifier
5. **Evaluation**: 88.9% accuracy on test set
6. **Model Persistence**: Save model and vectorizer using pickle

## 🎯 Usage Example

```python
from app import fake_news

# Example news text
news_text = "Breaking: Scientists discover new species..."

# Get prediction
result = fake_news(news_text)

if result == [0]:
    print("This news is Reliable")
else:
    print("This news is Unreliable")
```

## ⚙️ Configuration

### Customize Model Parameters

To retrain the model with different parameters, modify the following in `Model_Training.ipynb`:

```python
# Decision Tree parameters
model = DecisionTreeClassifier(
    criterion='gini',        # or 'entropy'
    max_depth=None,          # or specific depth
    min_samples_split=2,     # minimum samples to split
    random_state=42          # for reproducibility
)

# TF-IDF parameters
vectorizer = TfidfVectorizer(
    max_features=10000,      # limit vocabulary size
    ngram_range=(1, 2),      # use unigrams and bigrams
    min_df=2,                # ignore rare terms
    max_df=0.95              # ignore common terms
)
```

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🚨 Disclaimer

This tool is designed for educational and research purposes. While it achieves good accuracy on the training dataset, it should not be the sole method for determining news reliability. Always cross-reference with multiple trusted sources and use critical thinking when evaluating news content.

## 📞 Contact

- **Author**: Len Monireach
- **Email**: lenmonireach123@gmail.com
- **GitHub**: [@monireach2480](https://github.com/monireach2480)
- **LinkedIn**: [Len Monireach](https://www.linkedin.com/in/len-monireach/)

## 🙏 Acknowledgments

- Dataset providers for news article data
- scikit-learn and NLTK communities for excellent documentation
- Streamlit team for the intuitive web framework

---

**⭐ If you found this project helpful, please consider giving it a star!**