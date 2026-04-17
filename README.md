# Credit Risk Classification (E8)

A machine learning project that predicts credit risk levels using classification algorithms with advanced feature engineering and dimensionality reduction.

## 📊 Dataset

- **Source**: Credit risk dataset (train.csv, test.csv)
- **Target**: Credit_Score (categorical classification)
- **Features**: Multiple numeric and categorical features including:
  - Age
  - Annual Income
  - Number of Loans
  - Changed Credit Limit
  - Outstanding Debt
  - Amount Invested Monthly
  - Monthly Balance
  - Various categorical features

## 🎯 Objective

Build an effective machine learning model to classify credit risk levels and compare multiple algorithms for credit assessment prediction.

## 🏗️ Project Structure

```
E8 CreditRisk/
├── CreditRisk.py                  # Main script
├── train.csv                       # Training dataset
├── test.csv                        # Test dataset
├── CreditRisk/                     # Subdirectory with data copies
│   ├── train.csv
│   └── test.csv
└── README.md                       # This file
```

## 🔧 Technologies Used

- **Libraries**: scikit-learn, pandas, numpy, matplotlib, seaborn
- **Python**: 3.7+

## 📈 Models Implemented

1. **Logistic Regression** - Linear classification with max_iter=1000
2. **Random Forest** - Ensemble with 100 estimators
3. **Gradient Boosting** - Boosting classifier with 100 estimators
4. **Support Vector Machine (SVM)** - RBF kernel with probability estimates
5. **K-Nearest Neighbors (KNN)** - k=5 neighbors

## 🔄 Workflow

### 1. Data Loading & Exploration
- Load training dataset from CSV
- Display dataset shape, first few rows, and statistics
- Identify numeric and categorical columns
- Print missing values summary

### 2. Data Cleaning
- Convert numeric columns using `pd.to_numeric()` with error handling
- **Numeric columns**: Age, Annual_Income, Num_of_Loan, Changed_Credit_Limit, Outstanding_Debt, Amount_invested_monthly, Monthly_Balance
- Remove rows with missing values using `dropna()`

### 3. Exploratory Data Analysis (EDA)
- **Credit Score Distribution**: Bar chart showing target variable distribution
- **Correlation Heatmap**: Heatmap of numeric feature correlations
- Saved visualizations as PNG files

### 4. Feature Engineering & Preprocessing
- **Label Encoding**: Encode categorical variables (except target)
- **Standardization**: StandardScaler normalization for all features
- **Dimensionality Reduction**: PCA (Principal Component Analysis)
  - Determine optimal components for 95% variance retention
  - Apply PCA to reduce feature dimensionality
  - Analyze and visualize explained variance

### 5. Data Splitting
- 80/20 train-test split
- Stratified split to maintain class distribution
- Random state = 42 for reproducibility

### 6. Model Training & Evaluation
Train all 5 classifiers on PCA-transformed features with the following metrics:
- **Accuracy**: Overall correctness of predictions
- **Precision**: Weighted precision across classes
- **Recall**: Weighted recall across classes
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the Receiver Operating Characteristic curve (One-vs-Rest)
- **Classification Report**: Per-class metrics for detailed analysis

## 📊 Expected Output

### Console Output
- Dataset shape and exploratory statistics
- Missing values summary
- Credit score distribution
- Number of PCA components for 95% variance
- Individual model metrics (accuracy, precision, recall, F1, ROC-AUC)
- Classification reports for each model
- Comparative results table

### Generated Visualizations
1. **credit_score_distribution.png** - Bar chart of target variable distribution
2. **correlation_heatmap.png** - Heatmap of feature correlations
3. **pca_variance.png** - Cumulative explained variance by PCA components
4. **model_comparison.png** - Bar chart comparing all metrics across models

## 🚀 Running the Project

```bash
# Navigate to the project directory
cd "E8 CreditRisk"

# Ensure virtual environment is activated
# On Windows PowerShell:
..\..\\.venv\Scripts\Activate.ps1

# Run the script
python CreditRisk.py
```

## 🔑 Key Features

- **Comprehensive Preprocessing**: Handles both numeric and categorical features
- **Advanced Feature Engineering**: Uses PCA for dimensionality reduction
- **Multi-Model Comparison**: Evaluates 5 different algorithms
- **Robust Metrics**: Uses accuracy, precision, recall, F1-score, and ROC-AUC
- **Stratified Splitting**: Maintains class balance in train/test sets
- **Visualizations**: Multiple charts for EDA and model performance comparison
- **Detailed Reporting**: Per-class metrics for understanding model behavior

## 💡 How PCA Helps

- **Reduces Overfitting**: Fewer features reduce model complexity
- **Improves Training Speed**: Faster computation with fewer dimensions
- **Maintains Variance**: Retains 95% of information while reducing features
- **Visualization**: Easier to understand model behavior with fewer dimensions
- **Fair Comparison**: All models trained on same feature set

## 🔍 Analysis Tips

1. **Check PCA Performance**: Review how many components are needed for 95% variance
2. **Compare Metrics**: Look at accuracy, precision, recall, and F1-score together
3. **Review Classification Reports**: Examine per-class performance to identify problem areas
4. **Analyze Correlations**: Use correlation heatmap to understand feature relationships
5. **Model Selection**: Consider ROC-AUC for imbalanced datasets; combine metrics for decisions

## 📋 Credit Score Classification

The target variable "Credit_Score" is encoded into numeric classes representing different risk levels. The model learns to predict these risk categories based on financial features.

## ✅ Success Criteria

- All data cleaning steps complete without errors
- PCA successfully reduces dimensionality while retaining 95% variance
- All 5 models train and predict successfully
- Metrics are computed for each classifier
- Visualizations are generated and saved
- Comparative results table shows clear performance differences
- Classification reports provide insights into per-class performance
