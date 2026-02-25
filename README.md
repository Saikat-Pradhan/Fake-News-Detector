# 📰 Fake News Detection System  

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-102230?style=for-the-badge&logo=scikitlearn&logoColor=orange)
![NLP](https://img.shields.io/badge/NLP-Natural%20Language%20Processing-blueviolet?style=for-the-badge)

A smart Machine Learning–based web application that detects whether a news article is Real or Fake using Natural Language Processing and ensemble learning techniques. The app analyzes user-input news text and provides an instant prediction with confidence score.

---

## 🔗 Live Demo

👉 Try the deployed web app here: https://fake-news-detector-by-saikat-pradhan.streamlit.app/

---

## 🚀 Project Overview

- This project demonstrates how Machine Learning and NLP can be used to combat misinformation by automatically classifying news articles.
- The system uses TF-IDF vectorization and an ensemble of multiple ML models to improve prediction reliability.
- Users can simply paste any news content and instantly get:
   Real or Fake prediction
   Confidence score

---

## Features
- ⚡ Fast inference via Streamlit UI
- 🎯 Application Features
- 🧠 NLP-based text preprocessing
- 📊 TF-IDF feature extraction
- 🤖 Ensemble learning (Max Voting)
- ⚡ Real-time prediction
- 🌐 Interactive Streamlit interface
- 📉 Confidence score display
- 🚀 Deployed on Streamlit Cloud

---

## 🧠 Technologies Used

- Python 🐍
- Streamlit 🌐
- Scikit-learn ⚙️
- Pandas 📊
- NumPy 📐
- Natural Language Processing (NLP) 🧠
- TF-IDF Vectorizer 🔤
- Pickle 📦

---

## 📊 Dataset

Dataset used for training:

👉 https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

### 📁 Dataset Files

The dataset contains two separate CSV files:

- Fake.csv — contains fake news articles
- True.csv — contains real news articles

### 🧾 Dataset Columns

Each file includes:

- Title
- Text
- Subject
- Date

This dataset helps the model learn linguistic patterns of fake vs real news.

---

## 🔄 Data Preparation

Before training, both datasets were:

- Loaded separately
- Assigned labels (Fake = 0, Real = 1)
- Merged into a single dataset
- Shuffled to remove ordering bias
- Cleaned and preprocessed for NLP

This combined dataset was then used to train the machine learning models.

---

## 🏗️ Model Training

### Model development notebook: Fake_News_Detection_System.ipynb

### Training Pipeline

- Data Loading
- Data Cleaning
- Text Preprocessing
- TF-IDF Vectorization
- Model Training
- Ensemble Voting Setup
- Model Evaluation
- Saving models using Pickle

## 🤖 Models Used

The system uses an ensemble (max voting) of:

- Logistic Regression
- Decision Tree Classifier
- Gradient Boosting Classifier

This improves robustness compared to a single model.

## 🧠 How the App Works

- User enters news text.
- Text is cleaned and preprocessed.
- TF-IDF vectorizer transforms text into numerical features.
- Three ML models make predictions.
- Max voting decides final label.
- Average probability gives confidence score.
- Result is displayed in Streamlit UI.

## 📁 Project Structure
```
Fake-News-Detector
│
├── app.py
├── LogisticRegression.pkl
├── DecisionTreeClassifier.pkl
├── GradientBoostingClassifier.pkl
├── TfidfVectorizer.pkl
├── requirements.txt
├── Fake_News_Detection_System.ipynb
└── README.md
```

## ⚙️ Setup Guide (Run Locally)
### 1️⃣ Clone the Repository
```
git clone https://github.com/Saikat-Pradhan/Fake-News-Detector.git
cd Fake-News-Detector
```
### 2️⃣ Install Dependencies
```
pip install -r requirements.txt
```
### 3️⃣ Run the Streamlit App
```
streamlit run app.py
```

### Then open in browser:
```
http://localhost:8501
```

---

## 📉 Example Output

The application provides:

- Real vs Fake classification
- Confidence percentage
- Fast interactive prediction

---

## 🌍 Deployment

 Successfully deployed using Streamlit Cloud

---

## ⭐ Support

- If you like this project, please give it a star ⭐ on GitHub.

- It motivates me to build more AI & ML projects 🚀

---

## 👨‍💻 Author

Saikat Pradhan

🔗 GitHub: https://github.com/Saikat-Pradhan

🔗 Project Repo: https://github.com/Saikat-Pradhan/Fake-News-Detector
