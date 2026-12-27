# 🩺 AI-Based Disease Prediction System
> **Live Demo:** [AI-Based Disease Prediction System](https://ai-based-disease-prediction-system-fdtugvptn4hjw79mvobunv.streamlit.app/)

## 📌 Project Description

The **AI-Based Disease Prediction System** is a machine learning-based educational project designed to demonstrate how artificial intelligence can analyze selected symptoms and generate a predicted output using trained machine learning models.

The system allows users to select symptoms such as fever, cough, headache, fatigue, body pain, sore throat, runny nose, nausea, rash, and breathlessness. Based on the selected symptoms, the trained machine learning model generates a prediction.

The project uses three machine learning algorithms:

- Decision Tree Classifier
- Random Forest Classifier
- Gaussian Naive Bayes Classifier

The models are evaluated using the weighted F1-score, and the best-performing model is saved as a pickle file for future predictions.

A user-friendly web interface is developed using Streamlit to make the system easy to use.

**Note:** This project currently uses synthetic demonstration labels (Demo Pattern A, Demo Pattern B, and Demo Pattern C). It is an educational prototype and is not intended for real medical diagnosis or treatment.

---

## 🎯 Project Objectives

- To demonstrate the application of machine learning in symptom-based prediction.
- To train and compare different machine learning algorithms.
- To select the best-performing model based on evaluation results.
- To develop an interactive web application using Streamlit.
- To maintain a history of previous predictions.

---

## ✨ Key Features

- Interactive and attractive Streamlit user interface.
- Selection of multiple symptoms.
- Machine learning-based prediction.
- Comparison of three classification algorithms.
- Best model selection using weighted F1-score.
- Model score visualization, when supported by the model.
- Prediction history management.
- Downloadable prediction history in CSV format.
- Information about the project and its workflow.

---

## 🛠️ Technologies Used

| Technology       | Purpose                                |
| ---------------- | -------------------------------------- |
| Python           | Main programming language              |
| Jupyter Notebook | Model development and training         |
| Pandas           | Data handling                          |
| NumPy            | Numerical operations                   |
| Scikit-learn     | Machine learning algorithms            |
| Joblib           | Saving and loading trained models      |
| Streamlit        | Web application development            |
| CSV              | Dataset and prediction history storage |

---

## 🤖 Machine Learning Algorithms

1. **Decision Tree Classifier:** Uses decision rules to classify input symptom patterns.
2. **Random Forest Classifier:** Combines multiple decision trees to generate predictions.
3. **Gaussian Naive Bayes:** Uses probability-based classification.

The models are compared using the weighted F1-score, and the best-performing model is saved for use in the Streamlit application.

---

## 📂 Project Structure

```text
AI-Based Disease Prediction System/
│
├── app.py                         # Streamlit application
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
├── .gitignore                     # Git ignore rules
│
├── models/
│   └── disease_prediction_model.pkl
│
├── data/
│   └── prediction_history.csv     # Generated prediction history
│
├── dataset/
│   ├── Training.csv
│   └── Testing.csv
│
└── notebooks/
    └── Disease_Prediction.ipynb   # Model training notebook
    
```

---

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/codeash007/Machine-Learning-Projects.git
```

Or download and extract the project folder.

### Step 2: Open the Project Folder

```bash
cd Machine-Learning-Projects/AI-Based\ Disease\ Prediction\ System
```

### Step 3: Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

---

## 🚀 How to Use the Application

1. Open the AI-Based Disease Prediction System.
2. Enter your profile name.
3. Navigate to the Disease Prediction section.
4. Select the symptoms from the available list.
5. Click the Predict button.
6. View the generated model output.
7. Check the model scores, if available.
8. Visit the Prediction History section to view previous records.
9. Download prediction history as a CSV file if required.

---

## 📊 Project Workflow

```text
Input Dataset
      ↓
Data Preprocessing
      ↓
Feature Selection
      ↓
Model Training
      ↓
Model Evaluation
      ↓
Best Model Selection
      ↓
Save Trained Model (.pkl)
      ↓
Streamlit Web Application
      ↓
User Selects Symptoms
      ↓
Model Generates Prediction
      ↓
Display Output and Save History
```

---

## 🔮 Future Enhancements

- Integration of a verified real-world medical dataset.
- Addition of more symptoms and validated disease categories.
- Secure user registration and login.
- Database integration for prediction history.
- Improved model evaluation and validation.
- Deployment of the application on a cloud platform.

---

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes only. It uses synthetic demonstration labels and is not a clinically validated disease prediction system. Its outputs must not be used for medical diagnosis, treatment, or healthcare decisions. Always consult a qualified healthcare professional for medical advice.

---

## 👨‍💻 Project Owner

**Name:** Ashish Dubey  
**Contact:** [ashishdubey766488@gmial.com](mailto:ashishdubey766488@gmial.com)

> This project is intended for educational and demonstration purposes. It is not a substitute for professional medical advice, diagnosis, or treatment.
