# India Air Quality Prediction Using Machine Learning

This project predicts the AQI bucket for Indian cities using machine learning classification models trained on real-world air quality data. The goal is to classify air quality into categories such as Good, Satisfactory, Moderate, Poor, Very Poor, and Severe based on pollutant measurements and contextual features.

## Project Overview

Air pollution is a major public health concern in India. This project uses historical pollutant readings from monitoring stations across the country to build a classification model that can estimate the AQI category for a given location and date.

## Dataset

The project uses three datasets:

- station_day.csv — primary daily station-level air quality data
- stations.csv — metadata mapping stations to city and state
- city_day.csv — city-level daily average AQI and pollutant data

These datasets were sourced from the Central Pollution Control Board (CPCB) and are publicly available through Kaggle.

## Objectives

- Predict the AQI bucket for a given station/date combination
- Use pollutant and spatial context features for better classification
- Compare multiple supervised learning models
- Handle missing values and class imbalance in a realistic ML pipeline

## Workflow

The notebook includes the following steps:

1. Data loading and merging of station and city-level datasets
2. Exploratory Data Analysis (EDA)
3. Missing value analysis and preprocessing
4. Feature engineering such as month, season, city/state encoding, and PM ratio
5. Train-test splitting with stratification
6. Model training and comparison using classification algorithms

## Models Explored

The project evaluates multiple classification approaches, including:

- Decision Tree
- Random Forest
- Logistic Regression
- K-Nearest Neighbors

## Project Files

- India_AirQuality_ML_v2.ipynb — main notebook containing the full analysis and model workflow
- city_day.csv — city-level AQI dataset
- station_day.csv — station-level AQI dataset
- stations.csv — station metadata
- Project_Summary_AirQuality_ML.txt — project summary and presentation notes

## Requirements

The project is implemented in Python using common data science libraries such as:

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

## How to Run

1. Clone the repository
2. Install the required Python packages
3. Open the notebook in Jupyter Notebook or JupyterLab
4. Run the cells sequentially to reproduce the analysis

## Notes

The project uses practical preprocessing choices to reduce leakage and improve generalization, including feature selection, imputation strategies, and stratified model evaluation.
