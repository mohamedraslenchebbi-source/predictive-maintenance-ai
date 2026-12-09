
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline


# 1. Load dataset
df = pd.read_csv("data/raw/ai4i2020.csv")

# 2. Remove identifiers and failure-mode indicators
df = df.drop(columns=[
    "UDI", "Product ID",
    "TWF", "HDF", "PWF", "OSF", "RNF"
])

# 3. Separate features and target
X = df.drop(columns=["Machine failure"])
y = df["Machine failure"]

# 4. Split: 70% train, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# 5. Split temporary data: 15% validation, 15% test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# 6. Define preprocessing
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 7. Fit ONLY on training data
X_train_processed = preprocessor.fit_transform(X_train)

X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# 8. Save preprocessing and datasets
os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

joblib.dump(preprocessor, "models/preprocessor.pkl")

for name, data in [
    ("X_train", X_train_processed),
    ("X_val", X_val_processed),
    ("X_test", X_test_processed),
    ("y_train", y_train),
    ("y_val", y_val),
    ("y_test", y_test)
]:
    joblib.dump(data, f"data/processed/{name}.pkl")

# 9. Display results
print("========== DATA SPLIT ==========")
print("Training:", X_train_processed.shape)
print("Validation:", X_val_processed.shape)
print("Testing:", X_test_processed.shape)

print("\nFailure distribution:")
print("Training:", y_train.value_counts().to_dict())
print("Validation:", y_val.value_counts().to_dict())
print("Testing:", y_test.value_counts().to_dict())

print("\nPreprocessing completed successfully!")
