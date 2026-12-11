import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv('weather.csv')
print(df.shape)
print(df.head(5))
print(df.info)
print(df.describe())

print(df.isnull().sum())
df.dropna(how='all',inplace=True)
df['Sunshine']=df['Sunshine'].fillna(df['Sunshine'].mean())
df['WindGustDir']=df['WindGustDir'].ffill()
df['WindGustSpeed']=df['WindGustSpeed'].fillna(df['WindGustSpeed'].mean())
df['WindDir9am']=df['WindDir9am'].ffill()
df['WindDir3pm']=df['WindDir3pm'].ffill()
df['WindSpeed9am']=df['WindSpeed9am'].fillna(df['WindSpeed9am'].mean())
print(df.isnull().sum())
df.to_csv("CleanedData.csv", index=False)


# Daily temperature swing
df['TempRange'] = df['MaxTemp'] - df['MinTemp']
# Pressure drop from 9am to 3pm
df['PressureChange'] = df['Pressure3pm'] - df['Pressure9am']
# Humidity jump from 9am to 3pm
df['HumidityChange'] = df['Humidity3pm'] - df['Humidity9am']

df.groupby('RainTomorrow')[['Humidity3pm', 'Cloud3pm', 'Sunshine', 'Rainfall']].mean()
df.groupby('RainTomorrow')[['Pressure3pm', 'PressureChange', 'TempRange', 'Evaporation']].mean()
# Check rain probability by dominant afternoon wind direction
pd.crosstab(df['WindDir3pm'], df['RainTomorrow'], normalize='index').sort_values('Yes', ascending=False)
# Percentage breakdown of RainTomorrow based on RainToday
pd.crosstab(df['RainToday'], df['RainTomorrow'], normalize='index') * 100



fig, axes = plt.subplots(1, 2, figsize=(12, 5))
features = ['Humidity3pm', 'Sunshine']
titles = ['Afternoon Humidity (3pm) vs. RainTomorrow', 'Sunshine Hours vs. RainTomorrow']
ylabels = ['Humidity (%)', 'Sunshine (Hours)']

for i, col in enumerate(features):
    no_rain = df[df['RainTomorrow'] == 'No'][col].dropna()
    yes_rain = df[df['RainTomorrow'] == 'Yes'][col].dropna()

    axes[i].boxplot([no_rain, yes_rain], tick_labels=['No', 'Yes'], patch_artist=True,
                    boxprops=dict(facecolor='#8172B3', alpha=0.7),
                    medianprops=dict(color='yellow', linewidth=2))

    axes[i].set_title(titles[i])
    axes[i].set_xlabel('RainTomorrow')
    axes[i].set_ylabel(ylabels[i])
    axes[i].grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()


from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

# 1. Prepare data (drop rows with missing target and exclude RISK_MM)
clf_data = df.dropna(subset=['RainTomorrow']).copy()

# Encode Yes/No columns to 1/0
clf_data['RainTomorrow'] = clf_data['RainTomorrow'].map({'No': 0, 'Yes': 1})
clf_data['RainToday'] = clf_data['RainToday'].map({'No': 0, 'Yes': 1})

num_features = [
    'MinTemp', 'MaxTemp', 'Rainfall', 'Evaporation', 'Sunshine',
    'WindGustSpeed', 'WindSpeed9am', 'WindSpeed3pm',
    'Humidity9am', 'Humidity3pm', 'Pressure9am', 'Pressure3pm',
    'Cloud9am', 'Cloud3pm', 'Temp9am', 'Temp3pm', 'RainToday'
]

X = clf_data[num_features]
y = clf_data['RainTomorrow']

# 2. Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Build a pipeline: Impute missing values -> Scale features -> Train Logistic Regression
pipeline = make_pipeline(
    SimpleImputer(strategy='mean'),
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

pipeline.fit(X_train, y_train)

# 4. Predict and evaluate
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

print("--- Classification Model Evaluation (Predicting RainTomorrow) ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC:  {roc_auc_score(y_test, y_prob):.4f}\n")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=['No Rain', 'Rain']))



import numpy as np

# Select key numeric columns (excluding RISK_MM to avoid target leakage focus)
cols = ['MinTemp', 'MaxTemp', 'Rainfall', 'Evaporation', 'Sunshine',
        'WindGustSpeed', 'Humidity3pm', 'Pressure3pm', 'Cloud3pm', 'Temp3pm']

corr = df[cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
cax = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
fig.colorbar(cax, label='Correlation Coefficient')

# Set ticks and labels
ax.set_xticks(np.arange(len(cols)))
ax.set_yticks(np.arange(len(cols)))
ax.set_xticklabels(cols, rotation=45, ha='right')
ax.set_yticklabels(cols)

# Annotate correlation values inside each cell
for i in range(len(cols)):
    for j in range(len(cols)):
        val = corr.iloc[i, j]
        color = 'white' if abs(val) > 0.5 else 'black'
        ax.text(j, i, f'{val:.2f}', ha='center', va='center', color=color, fontsize=9)

ax.set_title('Correlation Matrix of Key Weather Features', pad=15)
plt.tight_layout()
plt.show()




# Calculate row-wise percentages
ct = pd.crosstab(df['RainToday'], df['RainTomorrow'], normalize='index') * 100

ax = ct.plot(kind='bar', stacked=True, figsize=(7, 5), color=['#55A868', '#C44E52'], width=0.5)

plt.title('Probability of RainTomorrow Given RainToday')
plt.xlabel('Did it rain today? (RainToday)')
plt.ylabel('Percentage (%)')
plt.xticks(rotation=0)
plt.legend(title='RainTomorrow', loc='upper right')

# Add percentage labels inside bars
for container in ax.containers:
    ax.bar_label(container, fmt='%.1f%%', label_type='center', color='white', fontweight='bold')

plt.tight_layout()
plt.show()