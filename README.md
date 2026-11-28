# 🏏 PSL Batter Dismissal-Risk Analysis System

### A Machine Learning-Based Cricket Analytics Project

<p align="center">

**Analyzing Ball-by-Ball PSL Data to Estimate Batter Dismissal Risk**

[![Python](https://img.shields.io/badge/Python-Programming-blue?logo=python)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red?logo=streamlit)](https://streamlit.io/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-yellow?logo=scikitlearn)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Project-Academic%20Prototype-success)]()

</p>

---

## 🚀 Live Demo

**Try the deployed application:**

🔗 https://psl-analytics.streamlit.app

**GitHub Repository:**

💻 https://github.com/danishzamurd-coder/psl

---

## 📌 Project Overview

The **PSL Batter Dismissal-Risk Analysis System** is an academic Machine Learning project designed to analyze ball-by-ball cricket data from the Pakistan Super League (PSL).

The system uses historical match information, batter performance, bowler information, innings context, and previous performance features to estimate the likelihood of a batter being dismissed.

The project combines data preprocessing, feature engineering, machine learning model development, model evaluation, and interactive data visualization in a Streamlit web application.

The main objective is to explore how Machine Learning can support cricket performance analysis through historical data.

## 🎯 Project Objectives

- Analyze historical PSL ball-by-ball cricket data.
- Identify relevant batter, bowler, and match-related features.
- Perform data preprocessing and feature engineering.
- Develop Machine Learning models for dismissal-risk estimation.
- Compare Random Forest and Logistic Regression models.
- Evaluate model performance using suitable classification metrics.
- Develop an interactive web application for cricket analytics.

## 📊 Dataset Information

The processed dataset contains:

| Dataset Attribute | Value |
|---|---:|
| Total delivery records | 83,799 |
| Total matches | 357 |
| Total innings | 719 |
| Unique batters | 420 |
| Unique bowlers | 300 |
| Teams represented | 8 |
| Dataset date range | February 2016 – May 2026 |
| Target variable | batter_dismissed |

### Target Distribution

The target variable represents whether a batter was dismissed on a delivery.

| Class | Records | Percentage |
|---|---:|---:|
| Not dismissed (0) | 79,460 | 94.82% |
| Dismissed (1) | 4,339 | 5.18% |
| Total | 83,799 | 100% |

The dataset has an imbalanced target distribution, making precision, recall, F1-score, and Precision-Recall AUC important evaluation metrics.

## ⚙️ Methodology

The project follows a structured Machine Learning workflow:

1. **Data Collection:** Obtaining historical PSL match data in JSON format.
2. **Data Processing:** Extracting and organizing ball-by-ball delivery records.
3. **Data Preprocessing:** Cleaning, validating, and preparing the dataset.
4. **Feature Engineering:** Creating historical batter and match-performance features.
5. **Data Splitting:** Applying chronological, match-aware training and testing splits.
6. **Model Development:** Training Random Forest and Logistic Regression classifiers.
7. **Model Evaluation:** Comparing models using classification metrics.
8. **Application Development:** Integrating the selected model into a Streamlit interface.

## 🧠 Machine Learning Models

Two classification algorithms were developed and evaluated:

### 1. Random Forest Classifier

The Random Forest model uses multiple decision trees to estimate the probability of batter dismissal.

Selected configuration:

- Number of estimators: 200
- Maximum depth: 20
- Minimum samples split: 10
- Minimum samples leaf: 5
- Class weight: Balanced
- Random state: 42
- Selected decision threshold: 0.55

### 2. Logistic Regression

Logistic Regression was implemented as a baseline classification model to compare its performance with Random Forest.

## 📈 Model Evaluation Results

The following results were obtained on the chronological test dataset:

| Evaluation Metric | Random Forest | Logistic Regression |
|---|---:|---:|
| Precision | 0.0907 | 0.0674 |
| Recall | 0.2731 | 0.3910 |
| F1-Score | 0.1362 | 0.1150 |
| PR-AUC | 0.0787 | 0.0652 |

### Evaluation Notes

- Random Forest achieved a higher Precision-Recall AUC and F1-score than the Logistic Regression baseline.
- Logistic Regression achieved higher recall in the reported test evaluation.
- The positive dismissal class represents only 5.18% of the processed records.
- The Random Forest decision threshold was selected using validation data before final test evaluation.

**Important:** The displayed risk estimates are model-generated scores and should not be interpreted as calibrated probabilities or guaranteed predictions.

## ✨ Key Features

- Interactive PSL analytics dashboard.
- Batter-focused analysis.
- Bowler selection and analysis.
- Batter and bowler performance context.
- Historical performance features.
- Machine Learning-based dismissal-risk estimation.
- Random Forest model integration.
- Model information and evaluation results.
- Interactive visualizations using Plotly.
- User-friendly Streamlit interface.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data processing and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Random Forest | Main classification model |
| Logistic Regression | Baseline classification model |
| Plotly | Interactive visualizations |
| Streamlit | Web application |
| Joblib | Model serialization |
| Git & GitHub | Version control and project hosting |

## 📂 Project Structure

```text
Batter-Dismissal-Risk-Analysis-PSL/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── psl_json/
│   └── processed/
│       └── psl_model_dataset.csv
│
├── models/
│   ├── final_random_forest.joblib
│   └── final_logistic_regression.joblib
│
├── notebooks/
│
├── reports/
│
├── src/
│
├── .streamlit/
│   └── config.toml
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 💻 Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/danishzamurd-coder/psl.git
```

### 2. Navigate to the Project Directory

```bash
cd psl
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
python -m streamlit run app/app.py
```

The application should open in your default web browser.

**Note:** Use a compatible Python version and ensure that the required dataset and model artifacts are available in their expected project directories.

## 🔍 Limitations

- The system is an academic Machine Learning prototype.
- Predictions depend on the quality and coverage of historical data.
- The dataset contains an imbalanced target distribution.
- The model does not guarantee actual match outcomes or future dismissals.
- Model-generated scores are not claimed to be calibrated probabilities.
- The current application and training pipeline have limitations in historical feature consistency.
- The system does not replace professional cricket analysis or decision-making.

## 🔮 Future Improvements

Potential future enhancements include:

- Expanding the dataset with additional cricket seasons.
- Improving historical feature consistency between training and application inference.
- Exploring additional Machine Learning algorithms.
- Improving model evaluation and probability calibration.
- Adding more advanced batter and bowler performance analytics.
- Enhancing interactive visualizations.
- Improving the application interface and user experience.

## 👨‍💻 Author

**Danish Zamurd**

BS Computer Science Student

Pir Mehr Ali Shah Arid Agriculture University Rawalpindi  
Sub Campus Attock, Pakistan

**Academic Supervisor:** Shafqat Ali

### Connect & Explore

- **GitHub:** https://github.com/danishzamurd-coder
- **Project Repository:** https://github.com/danishzamurd-coder/psl
- **Live Application:** https://psl-analytics.streamlit.app

---

## 🙏 Acknowledgment

I would like to express my gratitude to my academic supervisor, Shafqat Ali, for his guidance and support throughout this project.

This project represents an academic learning experience in Machine Learning, data analytics, and software application development.

---

<p align="center">

**Built with Python, Machine Learning, and Streamlit**

*Learning • Building • Innovating*

</p>
