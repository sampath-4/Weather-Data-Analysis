# Weather Data Analysis and Rain Prediction

## Project Overview

This project focuses on analyzing daily weather data using Python and machine learning. It explores weather patterns, identifies relationships between different weather conditions, and builds a classification model to predict whether it will rain the following day (`RainTomorrow`).

The project uses Pandas and NumPy for data processing, Matplotlib for visualizations, and Scikit-learn to build and evaluate a Logistic Regression model.

## Objectives

- Clean and preprocess the weather dataset.
- Handle missing values.
- Perform Exploratory Data Analysis (EDA).
- Identify relationships between weather variables.
- Create new features from existing weather measurements.
- Visualize weather patterns and rainfall relationships.
- Build a machine learning model to predict next-day rainfall.
- Evaluate model performance using classification metrics.

## Technologies and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Dataset

**File:** `weather.csv`

The dataset contains daily weather observations, including:

- Minimum and maximum temperature
- Rainfall
- Sunshine
- Wind speed and direction
- Humidity
- Atmospheric pressure
- Cloud measurements
- RainToday
- RainTomorrow

The target variable is `RainTomorrow`, which indicates whether it rained the following day.

*Note: Add the original dataset source and download link here before publishing your repository.*

## Project Workflow

### 1. Data Loading and Inspection

- Loaded the dataset using Pandas.
- Checked dataset dimensions and initial records.
- Examined data types and descriptive statistics.
- Identified missing values.

### 2. Data Cleaning

Handled missing values using:

- Mean imputation for numerical columns:
  - Sunshine
  - WindGustSpeed
  - WindSpeed9am
- Forward filling for wind direction columns:
  - WindGustDir
  - WindDir9am
  - WindDir3pm

### 3. Feature Engineering

Created three additional features:

| Feature | Description |
|---|---|
| TempRange | Difference between maximum and minimum temperature |
| PressureChange | Difference between pressure at 3 PM and 9 AM |
| HumidityChange | Difference between humidity at 3 PM and 9 AM |

### 4. Exploratory Data Analysis

Compared weather conditions on rainy and non-rainy days.

Analyzed:
- Average humidity, cloud cover, sunshine, and rainfall.
- Pressure changes and temperature ranges.
- Rain probability based on afternoon wind direction.
- The relationship between today's rainfall and tomorrow's rainfall.

### 5. Data Visualization

Created the following visualizations:

- Boxplots comparing afternoon humidity and sunshine against `RainTomorrow`.
- Correlation heatmap showing relationships between numerical weather variables.
- Stacked percentage bar chart showing the relationship between `RainToday` and `RainTomorrow`.

### 6. Machine Learning

Built a Logistic Regression classification model.

**Target variable:** `RainTomorrow`

**Input features:** Temperature, rainfall, evaporation, sunshine, wind speed, humidity, pressure, cloud measurements, and `RainToday`.

The `RISK_MM` column was excluded to avoid target leakage.

The model workflow includes:

1. Removing rows with missing target values.
2. Encoding Yes/No values as 1/0.
3. Splitting the data into training and testing sets (80:20).
4. Imputing remaining missing numerical values.
5. Scaling numerical features.
6. Training the Logistic Regression model.
7. Predicting rainfall on the test dataset.

### 7. Model Evaluation

Evaluated the model using:

- Accuracy
- ROC-AUC score
- Confusion matrix
- Classification report
- Precision
- Recall
- F1-score

The evaluation results are printed when the Python script is executed.

## How to Run the Project

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Step 3: Place the Dataset

Place `weather.csv` in the same folder as `Weather_Data_Analysis.py`.

### Step 4: Run the Python Script

```bash
python Weather_Data_Analysis.py
```

The script will display dataset information, model evaluation results, and visualizations.

## Project Structure

```text
Weather-Data-Analysis/
│
├── Weather_Data_Analysis.py
├── weather.csv
├── README.md
└── images/
    ├── humidity_sunshine_boxplots.png
    ├── correlation_heatmap.png
    └── rain_probability_chart.png
```

*The images folder is optional. Add saved visualization images if you want them displayed in your GitHub README.*

## Key Learnings

Through this project, I gained practical experience in:

- Python programming for data analysis.
- Data manipulation using Pandas and NumPy.
- Handling missing values.
- Exploratory Data Analysis.
- Feature engineering.
- Data visualization.
- Classification using Logistic Regression.
- Model evaluation using Scikit-learn.

Here are the BI Screenshots-
<img width="1116" height="630" alt="Screenshot 2026-12-11 212820" src="https://github.com/user-attachments/assets/330fac20-7bca-447a-b3d5-f7f447a60092" />
<img width="1495" height="698" alt="Screenshot 2026-12-11 214339" src="https://github.com/user-attachments/assets/ae8a2742-f205-4153-ae7b-7432ad59dfe7" />
<img width="1246" height="778" alt="Screenshot 2026-12-11 214359" src="https://github.com/user-attachments/assets/576f45e3-9bfe-45ae-9de4-00c53ffee41e" />
<img width="862" height="693" alt="Screenshot 2026-12-11 214412" src="https://github.com/user-attachments/assets/6c2d0e2b-0a7d-4c01-90ca-f9bd571d5859" />

## Conclusion

This project demonstrates how weather data can be analyzed to identify patterns associated with rainfall and how machine learning can be used to predict next-day rainfall.

It provided practical experience with the complete data analysis workflow, from loading and cleaning data to visualization, model training, and evaluation.

## Author

**Your Name**

Data Analytics and Machine Learning Internship Project
