# 🌍 India Air Quality Index (AQI) Prediction Using Machine Learning

### An End-to-End Machine Learning Pipeline for Air Quality Classification Across Indian Cities

<p align="center">
  <strong>Data Analysis • Feature Engineering • Supervised Learning • Model Evaluation • Environmental Insights</strong>
</p>

<p align="center">
  <a href="https://github.com/ShivakumarSindolli/AQI-Prediction-ML_Project">GitHub Repository</a> •
  <a href="https://github.com/ShivakumarSindolli/AQI-Prediction-ML_Project/blob/main/India_AirQuality_ML_v2.ipynb">Jupyter Notebook</a> •
  <a href="https://github.com/ShivakumarSindolli">GitHub Profile</a>
</p>

---

## 📌 Overview

Air pollution is one of the major environmental and public health challenges in India. Monitoring and predicting air quality is essential for understanding pollution patterns and identifying areas experiencing unhealthy environmental conditions.

This project develops a machine learning-based classification system to predict the **Air Quality Index (AQI) category** using historical air pollution measurements collected from monitoring stations across India.

The project uses real-world air quality datasets sourced from the Central Pollution Control Board (CPCB) and evaluates multiple supervised machine learning algorithms to identify the most effective classification model.

The primary objective is to learn relationships between atmospheric pollutants, geographical context, seasonal patterns, and AQI categories.

The complete workflow includes data integration, exploratory data analysis, missing-value treatment, feature engineering, model training, performance evaluation, and environmental interpretation.

## 🎯 Project Objectives

- Predict AQI categories using pollutant measurements.
- Analyze historical air pollution patterns across Indian cities.
- Integrate station-level and city-level air quality information.
- Perform exploratory data analysis to understand pollution trends.
- Engineer meaningful temporal, geographical, and pollutant-based features.
- Handle missing values and class imbalance.
- Compare multiple supervised machine learning algorithms.
- Evaluate model performance using classification metrics.
- Identify the most influential features affecting AQI classification.

---

## 📊 Dataset Description

The project uses three datasets containing historical Indian air quality information.

**Data sources:** Central Pollution Control Board (CPCB) air quality data, publicly available through Kaggle.

### 1. Station-Level Dataset — `station_day.csv`

Contains daily air quality measurements collected from individual monitoring stations.

Important parameters include:

- PM2.5
- PM10
- NO
- NO2
- NOx
- NH3
- CO
- SO2
- O3
- Benzene
- Toluene
- Xylene
- AQI
- AQI_Bucket

After filtering records without an AQI category, **87,025 usable records** were retained.

### 2. Station Metadata — `stations.csv`

Contains information about individual monitoring stations.

Important fields:

- Station ID
- Station Name
- City
- State
- Station Status

This dataset connects station-level pollution measurements with their geographical locations.

### 3. City-Level Dataset — `city_day.csv`

Contains daily city-level average AQI and pollutant measurements.

It provides geographical context and supports the creation of the `City_Avg_AQI` feature.

### Dataset Summary

| Dataset | Purpose |
|---|---|
| station_day.csv | Primary training data |
| stations.csv | Station-to-city and state mapping |
| city_day.csv | City-level pollution context |

The historical city-level dataset covers approximately January 2015 to July 2020.

---

## 🌡️ AQI Classification Categories

The target variable is `AQI_Bucket`, which represents the air quality category.

The project considers six classification categories based on India's AQI scale.

| AQI Range | Category | General Health Impact |
|---|---|---|
| 0–50 | Good | Minimal impact |
| 51–100 | Satisfactory | Minor discomfort to sensitive individuals |
| 101–200 | Moderate | Breathing discomfort for sensitive groups |
| 201–300 | Poor | Breathing discomfort on prolonged exposure |
| 301–400 | Very Poor | Increased respiratory health risks |
| 401+ | Severe | Serious health concerns |

The task is formulated as a six-class supervised classification problem.

---

## ⚙️ Machine Learning Workflow

The project follows a structured machine learning pipeline.

```mermaid
flowchart TD
    A[Raw Air Quality Datasets] --> B[Data Loading]

    B --> C[Dataset Integration]
    C --> D[Data Cleaning]

    D --> E[Exploratory Data Analysis]
    E --> F[Missing Value Analysis]

    F --> G[Feature Engineering]
    G --> H[Data Imputation]

    H --> I[Target Encoding]
    I --> J[Stratified Train-Test Split]

    J --> K[Feature Scaling]

    K --> L[Model Training]

    L --> M[Decision Tree]
    L --> N[K-Nearest Neighbors]
    L --> O[Logistic Regression]
    L --> P[Random Forest]

    M --> Q[Model Evaluation]
    N --> Q
    O --> Q
    P --> Q

    Q --> R[Performance Comparison]
    R --> S[Feature Importance]
    S --> T[Environmental Insights]
```

### 1. Data Integration

The three datasets are combined to create a unified station-level dataset.

- `station_day.csv` is merged with `stations.csv` using `StationId`.
- `city_day.csv` is merged using `City` and `Date`.
- City-level average AQI information is incorporated as contextual information.

### 2. Data Cleaning

- Remove records with missing target labels.
- Identify columns with excessive missing values.
- Remove redundant and unsuitable features.
- Handle missing numerical values using median imputation.

### 3. Exploratory Data Analysis (EDA)

EDA is performed to understand:

- Pollutant distributions.
- AQI category distribution.
- Missing-value patterns.
- City-wise pollution differences.
- Seasonal pollution trends.
- Relationships between pollutant concentrations.

### 4. Feature Engineering

Additional features are generated to improve classification performance.

| Feature | Description |
|---|---|
| Month | Month extracted from the observation date |
| Season | Seasonal classification |
| City_enc | Encoded city information |
| State_enc | Encoded state information |
| PM_ratio | Ratio-based particulate matter feature |
| City_Avg_AQI | City-level daily average AQI context |

The raw AQI column is excluded because it directly determines the AQI category, which would introduce target leakage.

### 5. Missing Value Treatment

The project uses `SimpleImputer` with median imputation for numerical features.

Columns with excessive missing information, such as Xylene, are removed.

### 6. Train-Test Splitting

The dataset is divided using stratified sampling.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 69,620 | 80% |
| Testing | 17,405 | 20% |
| Total | 87,025 | 100% |

Stratification preserves the distribution of AQI categories across training and testing datasets.

### 7. Feature Scaling

`StandardScaler` is applied to:

- K-Nearest Neighbors
- Logistic Regression

Decision Tree and Random Forest are trained without feature scaling.

Scaling parameters are fitted using training data only to avoid preprocessing leakage.

---

## 🤖 Machine Learning Models

Four supervised machine learning algorithms are implemented and evaluated.

### 1. Decision Tree Classifier

A tree-based classification algorithm that learns decision rules from pollutant measurements and contextual features.

Configuration:
- Maximum depth: 10

### 2. K-Nearest Neighbors (KNN)

A distance-based classification algorithm that predicts AQI categories based on the nearest observations.

Configuration:
- Number of neighbors: 5
- StandardScaler applied.

### 3. Logistic Regression

A linear classification algorithm used as a baseline model for comparison.

Configuration:
- Multiclass classification
- StandardScaler applied.

### 4. Random Forest Classifier

An ensemble learning algorithm that combines multiple decision trees to improve classification performance.

Configuration:
- Number of estimators: 200
- Minimum samples per leaf: 3

Random Forest also provides feature importance scores for understanding the contribution of different input variables.

---

## 📈 Model Performance and Results

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Train-test accuracy gap

### Model Comparison

| Model | Train Accuracy | Test Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 83.39% | 80.59% | 80.45% | 80.59% | 80.45% |
| KNN | 84.63% | 77.22% | 77.15% | 77.22% | 77.15% |
| Logistic Regression | 75.75% | 75.50% | 75.36% | 75.50% | 75.36% |
| Random Forest | 95.75% | **84.35%** | 84.30% | 84.35% | **84.30%** |

*Precision, recall, and F1-score are weighted averages.*

### 🏆 Best Performing Model: Random Forest

Random Forest achieved the highest test accuracy among the evaluated models.

<details>
<summary>Random Forest performance details</summary>

- Training Accuracy: 95.75%
- Testing Accuracy: 84.35%
- Weighted Precision: 84.30%
- Weighted Recall: 84.35%
- Weighted F1-score: 84.30%
- Number of Trees: 200

</details>

### Model Generalization

The Decision Tree achieved the smallest train-test accuracy gap of 2.8 percentage points.

Logistic Regression had a nearly identical training and testing accuracy, with a gap of just 0.3 percentage points, although its overall predictive performance was lower.

Random Forest achieved the highest predictive performance but showed a larger train-test gap, indicating some overfitting.

---

## 🔍 Feature Importance Analysis

Random Forest feature importance is used to identify which variables contribute most to AQI classification.

The most influential features observed were:

| Feature | Approximate Importance |
|---|---:|
| City_Avg_AQI | 0.35 |
| PM2.5 | 0.22 |
| PM10 | 0.10 |
| SO2 | 0.07 |
| CO | 0.06 |

### Key Observations

- City-level AQI context was the strongest feature.
- PM2.5 was the most influential raw pollutant measurement.
- PM10 also contributed significantly to classification.
- SO2 and CO provided additional information about pollution characteristics.

These findings demonstrate the importance of combining pollutant measurements with geographical context.

---

## 🌏 Environmental Insights

The exploratory analysis provides several observations about air pollution patterns across India.

1. **Regional Variation:** Northern Indian cities such as Delhi, Patna, and Ahmedabad frequently exhibit higher pollution levels than several southern and northeastern cities.

2. **Seasonal Variation:** Winter months (November–January) generally show poorer air quality.

3. **Monsoon Effect:** Monsoon months (June–August) generally show improved air quality, partly due to rainfall.

4. **PM2.5 Contribution:** PM2.5 is an important pollutant associated with AQI classification.

5. **Class Overlap:** Adjacent AQI categories can have overlapping pollutant distributions, making classification more challenging.

These are observations from the historical dataset, not universal predictions for every city or year.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Evaluation | Accuracy, Precision, Recall, F1-score |
| Development Environment | Jupyter Notebook |
| Dataset Source | CPCB / Kaggle |

---

## 📁 Project Structure

```text
AQI-Prediction-ML_Project/
│
├── India_AirQuality_ML_v2.ipynb
│   └── Complete ML pipeline and analysis
│
├── Project_Summary_AirQuality_ML.txt
│   └── Project documentation and results
│
├── station_day.csv
│   └── Station-level daily air quality data
│
├── stations.csv
│   └── Monitoring station metadata
│
├── city_day.csv
│   └── City-level daily air quality data
│
└── README.md
    └── Project documentation
```

---

## 🚀 Installation and Execution

### Prerequisites

- Python 3.9+
- Jupyter Notebook or JupyterLab
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/ShivakumarSindolli/AQI-Prediction-ML_Project.git

cd AQI-Prediction-ML_Project
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5. Run the Project

Open:

```text
India_AirQuality_ML_v2.ipynb
```

Execute the notebook cells sequentially to reproduce the data preprocessing, exploratory analysis, feature engineering, model training, and evaluation.

---

## ⚠️ Important Considerations

- The project uses historical air quality observations rather than live sensor readings.
- Model predictions depend on the availability and quality of pollutant measurements.
- AQI categories can overlap in their pollutant distributions.
- Random Forest exhibits some train-test performance gap.
- City-level contextual features should be checked carefully for target leakage when applying the pipeline to future or unseen observations.
- The reported results apply to the experimental dataset and split used in this project.

This implementation is a historical AQI classification study, not a real-time pollution forecasting system.

---

## 🔮 Future Improvements

- Integrate real-time air quality data from CPCB or other supported APIs.
- Develop a time-series forecasting model for future AQI estimation.
- Build an interactive dashboard for city-wise AQI monitoring.
- Improve generalization using cross-validation and hyperparameter tuning.
- Explore XGBoost, LightGBM, and other ensemble methods.
- Apply explainable AI techniques such as SHAP.
- Evaluate performance on geographically unseen cities.
- Deploy the trained model through a REST API.

---

## 👨‍💻 Author

**Shivakumar Sindolli**

Computer Science & Engineering

- GitHub: [@ShivakumarSindolli](https://github.com/ShivakumarSindolli)
- Portfolio: [Personal Portfolio](https://shivakumarsportfolio.vercel.app/)

---

## ⭐ Support

If you find this project useful or interesting, consider giving the repository a star!

<p align="center">
  <strong>Understanding Air Quality Through Data and Machine Learning 🌍</strong>
</p>
