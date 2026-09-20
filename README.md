# Telecom Customer Churn Prediction System

A machine learning project for predicting whether a telecom customer is likely to **churn** based on customer demographics, account information, services, and billing-related attributes.

The project covers the complete workflow from **data preprocessing and exploratory analysis to model training, evaluation, and comparison**.

---

## 📌 Project Overview

Customer churn is a major challenge for telecom companies because retaining existing customers is often more practical than acquiring new ones.

This project uses the **Telco Customer Churn dataset** to build and compare multiple machine learning classification models that predict whether a customer will leave the service.

The workflow includes:

* Dataset loading and validation
* Data cleaning and preprocessing
* Feature encoding
* Train/test splitting
* Feature scaling
* Machine learning model training
* Model evaluation
* Confusion matrix analysis
* Performance comparison

---

## 🎯 Objectives

The main objectives of this project are to:

1. Understand the factors associated with customer churn.
2. Prepare and clean the telecom customer dataset.
3. Convert categorical information into machine-learning-compatible features.
4. Prevent data leakage during preprocessing.
5. Train multiple classification models.
6. Evaluate models using consistent performance metrics.
7. Compare model performance to understand their relative behavior.

---

## 🧠 Machine Learning Models

The project evaluates multiple classification algorithms:

| Model                  | Purpose                        |
| ---------------------- | ------------------------------ |
| Logistic Regression    | Linear classification baseline |
| Random Forest          | Ensemble of decision trees     |
| Support Vector Machine | Margin-based classification    |
| AdaBoost               | Boosting-based ensemble model  |
| XGBoost                | Gradient boosting framework    |

Using multiple models allows their performance to be evaluated under the same preprocessing and test-set conditions.

---

## 🔄 Machine Learning Workflow

```text
Raw Telecom Dataset
        │
        ▼
Data Loading
        │
        ▼
Data Validation
        │
        ▼
Data Cleaning
        │
        ▼
Categorical Feature Encoding
        │
        ▼
Feature / Target Separation
        │
        ▼
Stratified Train-Test Split
        │
        ├───────────────┐
        ▼               ▼
   Training Data     Test Data
        │               │
        ▼               │
 Fit MinMaxScaler       │
        │               │
        ▼               ▼
 Transform Training   Transform Test
        │               │
        └───────┬───────┘
                ▼
        Model Training
                │
                ▼
          Model Evaluation
                │
                ▼
       Model Comparison
```

---

## 🧹 Data Preprocessing

The preprocessing pipeline prepares the raw dataset for machine learning.

### Dataset Validation

The dataset is checked for:

* Missing values
* Duplicate customer IDs
* Duplicate rows
* Target-class distribution
* Invalid numerical values

### Total Charges

`TotalCharges` is converted into a numeric format. Invalid or blank values are converted to `NaN` and handled explicitly before model training.

### Categorical Features

Categorical variables are converted into numerical representations using one-hot encoding.

### Customer ID

The `customerID` column is removed because it identifies individual customers rather than providing a predictive feature.

---

## ⚠️ Data Leakage Prevention

An important part of the preprocessing pipeline is ensuring that information from the test set does not influence training.

The dataset is first divided into training and testing sets:

```text
80% Training
20% Testing
```

The `MinMaxScaler` is then:

```text
Fit → Training Data
Transform → Training Data
Transform → Test Data
```

Instead of fitting the scaler on the complete dataset.

This prevents test-set information from influencing the preprocessing parameters used during training.

---

## 📊 Model Evaluation

The models are evaluated using a consistent test split and multiple classification metrics.

### Evaluation Metrics

* **Accuracy** — proportion of correctly classified observations.
* **Precision** — proportion of predicted positive cases that are actually positive.
* **Recall** — proportion of actual positive cases correctly identified.
* **F1-Score** — harmonic mean of precision and recall.
* **ROC-AUC** — measures the model's ability to distinguish between the two classes.

### Additional Evaluation

The project also uses:

* Classification reports
* Confusion matrices
* Metric comparison visualizations

These provide a broader view of model behavior instead of relying only on accuracy.

---

## 📁 Project Structure

```text
Telecom-Customer-Churn-Prediction-System/
│
├── Telecom-Customer-Churn-Prediction.ipynb
├── Telco_Customer_Churn.csv
├── README.md
└── .gitignore
```

### Main Files

**`Telecom-Customer-Churn-Prediction.ipynb`**

Contains the complete machine learning workflow, including preprocessing, exploratory analysis, model training, evaluation, and comparison.

**`Telco_Customer_Churn.csv`**

Contains the telecom customer data used by the notebook.

**`README.md`**

Project documentation and usage information.

---

## 🛠️ Technologies Used

* Python
* Jupyter Notebook
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* XGBoost

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Yash-Agarwal-4a5h/Telecom-Customer-Churn-Prediction-System.git
```

### 2. Move into the project directory

```bash
cd Telecom-Customer-Churn-Prediction-System
```

### 3. Install the required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
Telecom-Customer-Churn-Prediction.ipynb
```

### 5. Run the notebook

Execute the notebook cells from top to bottom to reproduce the preprocessing, training, evaluation, and comparison workflow.

---

## 📈 Results

The notebook generates several outputs for evaluating the trained models, including:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Classification reports
* Confusion matrices
* Model comparison visualization

The results can be used to understand how different classification algorithms perform on the customer churn prediction task.

> Model performance should be interpreted using multiple metrics because churn prediction can involve a trade-off between correctly identifying customers who churn and avoiding incorrect churn predictions.

---

## 🔍 Key Learning Outcomes

This project demonstrates practical machine learning concepts including:

* Data cleaning
* Missing-value handling
* Categorical feature encoding
* Feature scaling
* Stratified train/test splitting
* Data leakage prevention
* Classification algorithms
* Ensemble learning
* Model evaluation
* Confusion matrix analysis
* Comparative model evaluation

---

## 🔮 Future Improvements

Potential extensions include:

* Hyperparameter optimization for all models
* Feature importance analysis
* Cross-validation
* Handling class imbalance using appropriate techniques
* ROC and Precision-Recall curve comparison
* Model explainability using SHAP or similar methods
* Saving the best-performing model for deployment
* Building a web interface for real-time churn prediction

---

## 👥 Contributors

This project was developed as a machine learning project for telecom customer churn prediction.

Contributions to the repository include improvements to:

* Data preprocessing
* Data leakage prevention
* Model evaluation
* Model comparison
* Project documentation

---

## 📄 License

This project is intended for educational and project-development purposes.
