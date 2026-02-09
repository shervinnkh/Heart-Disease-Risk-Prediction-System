# Heart Disease Risk Prediction System

A **heart disease risk prediction** system built using **Python** and **Machine Learning**,
designed for real-world clinical datasets where medical decision-making prioritizes recall and risk sensitivity over raw accuracy.

==> Project Focused On **Preprocessing Using Pipelines** <==

## Dataset

- **Online Retail Dataset**
- Source: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset

rows:
- `age`
- `sex`
- `chest pain type (4 values)`
- `resting blood pressure`
- `serum cholestoral in mg/dl`
- `fasting blood sugar > 120 mg/dl`
- `resting electrocardiographic results (values 0,1,2)`
- `maximum heart rate achieved`
- `exercise induced angina`
- `oldpeak = ST depression induced by exercise relative to rest`
- `the slope of the peak exercise ST segment`
- `number of major vessels (0-3) colored by flourosopy`
- `thal: 0 = normal; 1 = fixed defect; 2 = reversable defect`

## Project Pipeline

1_Data LookUp & Preprocessing
        ↓
2_Model Selection
        ↓
3_Tunning Best Model
        ↓
4_Precision-Recall Analysis
        ↓
5_Ensemble Models
        ↓
6_Threshold Calibration & Final Prediction


### 🔹 1_Data LookUp & Preprocessing

At this stage , the main goal is deep data understanding and professional preprocessing:
- **Dataset Strduture** – Inspect dataset structure using info() and head()
- **Missing Values Analyze** – Analyze missing values and their percentages
- **Target Distribution** - Visualize target distribution
- **Numeric Data Distribution** - Explore numerical feature distributions
- **Design Pipelines** - Design column-specific preprocessing pipelines
- **Build and Save a ColumnTransformer** 

Some categorical features are ordinal, while others are nominal.
Some numerical features are skewed and require binning, scaling, or transformation.
Therefore, each column is handled with its own dedicated pipeline.

### 🔹 2_Model Selection

Different baseline models are trained using default hyperparameters to identify promising candidates.
Evaluation includes:
- **Accuracy** 
- **Cross-Validation Mean & Std**
- **Roc Curve** 

This step is used only for model screening, not final decision-making.

### 🔹 3_Tunning Best Model

After selecting the most suitable model, hyperparameter tuning is performed using **GridSearchCV**.

Scoring metric: Average Precision
Reason: Directly optimizing for recall during hyperparameter tuning often leads to overly aggressive models that classify most samples as positive.

### 🔹 4_Precision-Recall Analysis

In medical prediction tasks, missing a high-risk patient is unacceptable.

Therefore:
Precision–Recall curves are analyzed
A custom decision threshold is selected to achieve high recall
Model performance is re-evaluated after threshold adjustment

### 🔹 5_Ensemble Models 

To explore further improvements:
- **VotingClassifier** 
- **ExtraTreesClassifier**

Ensemble methods are evaluated and compared with the tuned Logistic Regression model.
The ExtraTrees model shows stronger performance, especially after threshold calibration.

### 🔹 6_Threshold Calibration & Final Prediction

A final decision threshold is selected for the ExtraTrees model, resulting in improved recall and balanced precision.

- The final model
- Preprocessing pipeline
- Decision threshold
are all saved for consistent and reproducible predictions.

You can now test your health using **predict_disease.py** 😄

## Models

### Classic ML
- Logistic Regression
- Linear SVC
- SVC
- Gaussian Naive Bayes
- Decision Tree
- KNN
- SGDClassifier

## 👤 Author

**Shervin**  
Computer Science Student  
Focused on **Machine Learning** and **Data Science** 
