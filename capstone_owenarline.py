import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/capstone_finance.csv")

# Inspect dataset
print("Dataset dimensions:", df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nSummary statistics:")
print(df.describe())

print("\nDuplicate rows:")
print(df.duplicated().sum())
# -----------------------------
# DATA CLEANING
# -----------------------------

# Standardize column names
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove duplicate loan records
df = df.drop_duplicates()

# Convert application dates and remove invalid dates
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)
df = df.dropna(subset=["application_date"])

# Convert currency strings into numerical values
df["loan_amount"] = df["loan_amount"].str.replace(
    r"[$,]", "", regex=True
).astype(float)

df["profit"] = df["profit"].str.replace(
    r"[$,]", "", regex=True
).astype(float)

# Retain negative profits because they represent financial losses

# Standardize industry names and correct spelling errors
df["industry"] = df["industry"].str.strip().str.title()

df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})

# Label missing regions as Unknown
df["region"] = df["region"].fillna("Unknown")

# Leave missing credit scores blank to avoid inventing scores
# Exclude them from credit score analysis later

# Remove suspected placeholder employee counts
df = df[df["employees"] != 9999].copy()

# Inspect cleaned dataset
print("\n--- CLEANED DATASET ---")
print("Clean dimensions:", df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum())

print("\nIndustry categories:")
print(df["industry"].value_counts())

print("\nSummary statistics:")
print(df.describe())

print("\nRemaining duplicates:")
print(df.duplicated().sum())
# -----------------------------
# DERIVED COLUMNS
# -----------------------------

# Create a binary indicator for loan defaults
df["default_flag"] = (df["loan_status"] == "Default").astype(int)

# Group borrowers by credit score
df["credit_score_group"] = pd.cut(
    df["credit_score"],
    bins=[299, 579, 669, 739, 799, 850],
    labels=["Poor", "Fair", "Good", "Very Good", "Exceptional"]
)

# Calculate profit as a percentage of the loan amount
df["profit_margin"] = (df["profit"] / df["loan_amount"]) * 100

# Extract application month
df["application_month"] = df["application_date"].dt.to_period("M")

# Inspect derived columns
print("\n--- DERIVED COLUMNS ---")

print(df[["default_flag", "credit_score_group",
          "profit_margin", "application_month"]].head())

print("\nCredit score groups:")
print(df["credit_score_group"].value_counts())

print("\nDefault counts:")
print(df["default_flag"].value_counts())

print("\nDataset dimensions:", df.shape)
# -----------------------------
# BUSINESS QUESTION 1
# Which industries generate the most profit?
# -----------------------------

industry_profit = df.groupby("industry")["profit"].sum()
industry_profit = industry_profit.sort_values(ascending=False)

print("\n--- QUESTION 1: PROFIT BY INDUSTRY ---")
print(industry_profit.round(2))

plt.figure(figsize=(10, 6))
industry_profit.plot(kind="bar", color="steelblue")
plt.title("Total Loan Profit by Industry")
plt.xlabel("Industry")
plt.ylabel("Total Profit ($)")
plt.axhline(0, color="black")
plt.xticks(rotation=45, ha="right")
plt.ticklabel_format(style="plain", axis="y")
plt.tight_layout()
plt.savefig("charts/industry_profit.png", dpi=150,
            bbox_inches="tight")
plt.close()

# Technology generated $1.92 million in profit, while
# restaurants experienced $4.56 million in losses.


# -----------------------------
# BUSINESS QUESTION 2
# How do default rates differ by credit score?
# -----------------------------

default_rates = df.groupby(
    "credit_score_group", observed=True
)["default_flag"].mean() * 100

print("\n--- QUESTION 2: DEFAULT RATES ---")
print(default_rates.round(2))

plt.figure(figsize=(9, 6))
default_rates.plot(kind="bar", color="indianred")
plt.title("Loan Default Rate by Credit Score Group")
plt.xlabel("Credit Score Group")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/credit_default_rates.png", dpi=150,
            bbox_inches="tight")
plt.close()

# Borrowers with poor credit had a 27.45% default rate,
# compared with 0.93% for exceptional credit borrowers.


# -----------------------------
# BUSINESS QUESTION 3
# Which regions have the highest average loan amounts?
# -----------------------------

# Exclude records without a known region
regional_data = df[df["region"] != "Unknown"]

regional_loans = regional_data.groupby("region")["loan_amount"].mean()
regional_loans = regional_loans.sort_values(ascending=False)

print("\n--- QUESTION 3: REGIONAL LOAN AMOUNTS ---")
print(regional_loans.round(2))

plt.figure(figsize=(9, 6))
regional_loans.plot(kind="bar", color="seagreen")
plt.title("Average Loan Amount by Region")
plt.xlabel("Region")
plt.ylabel("Average Loan Amount ($)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("charts/regional_loan_amounts.png", dpi=150,
            bbox_inches="tight")
plt.close()

# South Florida had the highest average loan amount
# at $103,605.30, compared with $99,099.50 in Tampa Bay.

print("\nAll three charts saved successfully.")