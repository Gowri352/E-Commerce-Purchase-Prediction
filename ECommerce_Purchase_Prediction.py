
# ============================================================
# PROJECT: MULTI-CHART ANALYSIS OF E-COMMERCE CUSTOMER BEHAVIOUR
# CLASSIFICATION ALGORITHM: RANDOM FOREST
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# STEP 1: LOAD DATASET

file_path = r"C:\Users\subha\Downloads\online+shoppers+purchasing+intention+dataset\online_shoppers_intention.csv"

data = pd.read_csv(file_path)

print("=" * 60)
print(" E-COMMERCE CUSTOMER BEHAVIOUR ANALYSIS")
print("=" * 60)

print("\nDATASET INFORMATION")
print("Total records:", data.shape[0])
print("Total columns:", data.shape[1])
print("Missing values:", data.isnull().sum().sum())
print("Duplicate records:", data.duplicated().sum())

print("\nPURCHASE DISTRIBUTION")
print(data["Revenue"].value_counts())

sns.set_theme(style="whitegrid")

# STEP 2: CHART 1 - PURCHASE DISTRIBUTION

plt.figure(figsize=(8, 5))

sns.countplot(
    data=data,
    x="Revenue",
    hue="Revenue",
    order=[False, True],
    palette=["#FF6384", "#36CFC9"],
    legend=False
)

plt.title("Customer Purchase Distribution",
          fontsize=15, fontweight="bold")
plt.xlabel("Purchase Status")
plt.ylabel("Number of Shopping Sessions")
plt.xticks([0, 1], ["No Purchase", "Purchase"])
plt.tight_layout()
plt.show()

# STEP 3: CHART 2 - MONTHLY SHOPPING SESSIONS

month_order = [
    "Feb", "Mar", "May", "June", "Jul",
    "Aug", "Sep", "Oct", "Nov", "Dec"
]

monthly = data.groupby("Month").size()
monthly = monthly.reindex(
    [month for month in month_order if month in monthly.index]
)

plt.figure(figsize=(9, 5))
plt.bar(
    monthly.index,
    monthly.values,
    color=sns.color_palette("husl", len(monthly))
)

plt.title("Monthly E-Commerce Shopping Sessions",
          fontsize=15, fontweight="bold")
plt.xlabel("Month")
plt.ylabel("Number of Sessions")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# STEP 4: CHART 3 - PRODUCT PAGES AND PURCHASE STATUS

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=data,
    x="Revenue",
    y="ProductRelated",
    hue="Revenue",
    palette=["#A78BFA", "#34D399"],
    legend=False
)

plt.title("Product Page Visits vs Purchase Status",
          fontsize=14, fontweight="bold")
plt.xlabel("Purchase Status")
plt.ylabel("Product-Related Pages Visited")
plt.xticks([0, 1], ["No Purchase", "Purchase"])
plt.tight_layout()
plt.show()

# STEP 5: PREPARE DATA FOR CLASSIFICATION

X = data.drop(columns=["Revenue"])
y = data["Revenue"].astype(int)

# Convert text categories into numeric columns
X = pd.get_dummies(X, drop_first=True, dtype=int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING RECORDS:", len(X_train))
print("TESTING RECORDS:", len(X_test))

# STEP 6: TRAIN RANDOM FOREST MODEL

model = RandomForestClassifier(
    n_estimators=150,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print("       CLASSIFICATION RESULTS")
print("=" * 50)

print("\nMODEL ACCURACY:", round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["No Purchase", "Purchase"],
        zero_division=0
    )
)

# STEP 7: CONFUSION MATRIX

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="mako",
    linewidths=2,
    xticklabels=["No Purchase", "Purchase"],
    yticklabels=["No Purchase", "Purchase"]
)

plt.title("Random Forest - Confusion Matrix",
          fontsize=15, fontweight="bold")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.show()

# STEP 8: FEATURE IMPORTANCE ANALYSIS

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nTOP 10 IMPORTANT FEATURES")
print(importance.head(10).round(4))

top_features = importance.head(10).sort_values()

plt.figure(figsize=(10, 6))

plt.barh(
    top_features.index,
    top_features.values,
    color=sns.color_palette("husl", 10),
    edgecolor="black"
)

plt.title("Top 10 Factors Used by the Model",
          fontsize=14, fontweight="bold")
plt.xlabel("Feature Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

# STEP 9: INTERACTIVE CUSTOMER PURCHASE PREDICTION

print("\n" + "=" * 50)
print("       CUSTOMER PURCHASE PREDICTION")
print("=" * 50)

print("\nEnter the customer shopping details:")

try:
    administrative = int(
        input("Administrative pages visited: ")
    )

    informational = int(
        input("Informational pages visited: ")
    )

    product_related = int(
        input("Product-related pages visited: ")
    )

    page_values = float(
        input("Page value (example: 0.0): ")
    )

    bounce_rate = float(
        input("Bounce rate (0 to 1): ")
    )

    exit_rate = float(
        input("Exit rate (0 to 1): ")
    )

    # Validate the input values
    if min(administrative, informational, product_related) < 0:
        raise ValueError("Page counts cannot be negative.")

    if page_values < 0:
        raise ValueError("Page value cannot be negative.")

    if not 0 <= bounce_rate <= 1:
        raise ValueError("Bounce rate must be between 0 and 1.")

    if not 0 <= exit_rate <= 1:
        raise ValueError("Exit rate must be between 0 and 1.")

    # Start with the dataset's median numeric values
    customer = data.drop(
        columns=["Revenue"]
    ).median(numeric_only=True).to_frame().T

    # Set the entered customer values
    customer["Administrative"] = administrative
    customer["Informational"] = informational
    customer["ProductRelated"] = product_related
    customer["PageValues"] = page_values
    customer["BounceRates"] = bounce_rate
    customer["ExitRates"] = exit_rate

    # Set default categorical values
    customer["Month"] = "Nov"
    customer["VisitorType"] = "Returning_Visitor"
    customer["Weekend"] = False

    # Convert categorical columns into model-compatible columns
    customer = pd.get_dummies(
        customer,
        drop_first=True,
        dtype=int
    )

    # Match the exact training feature columns
    customer = customer.reindex(
        columns=X.columns,
        fill_value=0
    )

    prediction = model.predict(customer)[0]
    probabilities = model.predict_proba(customer)[0]

    print("\n" + "-" * 45)

    if prediction == 1:
        print("PREDICTION: PURCHASE")
    else:
        print("PREDICTION: NO PURCHASE")

    print(
        "Estimated purchase probability:",
        round(probabilities[1] * 100, 2),
        "%"
    )

    print("-" * 45)

except ValueError as error:
    print("\nInvalid input:", error)

print("\nPROJECT EXECUTION COMPLETED!")
