import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --------------------------
# CONFIG
# --------------------------
DATA_PATH = "data/raw/insurance_data.csv"  # change if needed
REPORT_DIR = "reports/"
os.makedirs(REPORT_DIR, exist_ok=True)

# --------------------------
# LOAD DATA
# --------------------------
df = pd.read_csv(DATA_PATH)
print("Data Loaded")
print(df.info())
print(df.head())

# --------------------------
# DATA UNDERSTANDING
# --------------------------
# Descriptive stats
num_cols = ['TotalPremium', 'TotalClaims', 'CustomValueEstimate']
desc_stats = df[num_cols].describe()
desc_stats.to_csv(os.path.join(REPORT_DIR, "descriptive_stats.csv"))
print(desc_stats)

# Missing values
missing = df.isnull().sum()
missing.to_csv(os.path.join(REPORT_DIR, "missing_values.csv"))
print("Missing values:\n", missing)

# --------------------------
# LOSS RATIO
# --------------------------
df['LossRatio'] = df['TotalClaims'] / df['TotalPremium']

overall_loss_ratio = df['LossRatio'].mean()
print(f"Overall Loss Ratio: {overall_loss_ratio:.2f}")

loss_by_province = df.groupby('Province')['LossRatio'].mean().sort_values(ascending=False)
loss_by_vehicle = df.groupby('VehicleType')['LossRatio'].mean().sort_values(ascending=False)
loss_by_gender = df.groupby('Gender')['LossRatio'].mean().sort_values(ascending=False)

loss_by_province.to_csv(os.path.join(REPORT_DIR, "loss_by_province.csv"))
loss_by_vehicle.to_csv(os.path.join(REPORT_DIR, "loss_by_vehicle.csv"))
loss_by_gender.to_csv(os.path.join(REPORT_DIR, "loss_by_gender.csv"))

# --------------------------
# UNIVARIATE ANALYSIS
# --------------------------
# Histograms for numerical columns
for col in num_cols:
    plt.figure(figsize=(8,4))
    sns.histplot(df[col], kde=True, bins=30)
    plt.title(f'Distribution of {col}')
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, f"hist_{col}.png"))
    plt.close()

# Bar charts for categorical variables
cat_cols = ['Province', 'VehicleType', 'Gender']
for col in cat_cols:
    plt.figure(figsize=(8,4))
    sns.countplot(y=df[col], order=df[col].value_counts().index)
    plt.title(f'Count of {col}')
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, f"bar_{col}.png"))
    plt.close()

# --------------------------
# BIVARIATE ANALYSIS
# --------------------------
# Correlation matrix
corr = df[num_cols].corr()
plt.figure(figsize=(6,5))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "correlation_matrix.png"))
plt.close()

# Scatter: TotalPremium vs TotalClaims by Province
plt.figure(figsize=(10,6))
sns.scatterplot(x='TotalPremium', y='TotalClaims', hue='Province', data=df)
plt.title('TotalPremium vs TotalClaims by Province')
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "scatter_premium_claims_province.png"))
plt.close()

# --------------------------
# TIME TREND
# --------------------------
df['TransactionMonth'] = pd.to_datetime(df['TransactionMonth'])
monthly = df.groupby(df['TransactionMonth'].dt.to_period('M'))[['TotalPremium','TotalClaims']].sum()
monthly['LossRatio'] = monthly['TotalClaims'] / monthly['TotalPremium']

plt.figure(figsize=(10,5))
monthly['LossRatio'].plot(marker='o')
plt.title('Monthly Loss Ratio Trend')
plt.ylabel("Loss Ratio")
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "monthly_loss_ratio.png"))
plt.close()

# --------------------------
# OUTLIER DETECTION
# --------------------------
plt.figure(figsize=(8,4))
sns.boxplot(x=df['TotalClaims'])
plt.title("Boxplot of Total Claims")
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "box_total_claims.png"))
plt.close()

# --------------------------
# TOP/BOTTOM VEHICLE MAKES BY CLAIM
# --------------------------
vehicle_risk = df.groupby(['Make','Model'])['TotalClaims'].mean().sort_values(ascending=False)
vehicle_risk.head(10).to_csv(os.path.join(REPORT_DIR, "top10_vehicles_claims.csv"))
vehicle_risk.tail(10).to_csv(os.path.join(REPORT_DIR, "lowest10_vehicles_claims.csv"))

print("EDA Completed. Reports saved in:", REPORT_DIR)
