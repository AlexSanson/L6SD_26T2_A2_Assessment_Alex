import os
import pandas as pd
import seaborn as sea
import matplotlib.pyplot as mpl
import numpy as np
import joblib

# Data formatting
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Models
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

# Settings
FILE_NAME = "Net_Worth_Data-1.xlsx"
TARGET_COLUMN = "Net Worth"
DROP_COLUMNS = ["Client Name", "Client e-mail", "Country", "Profession", "Education"]
TEST_SIZE = 0.5  # Percentage of data to use for testing (Example: 0.1 for 10%)
RANDOM_STATE = 42
GRAPHS_PER_ROW = 2
MODEL_FILE_NAME = "best_net_worth_model.pkl"
SCALER_FILE_NAME = "net_worth_scaler.pkl"

DISPLAY_GRAPH = 0 # 1 = Display || 0 = Hide feature graphs
DISPLAY_PERFORMANCE = 0 # 1 = Display || 0 = Hide model performance graph
DUMP = 1 # 1 = Dump model and scaler || 0 = Don't dump


def load_dataset(file_path):
    file_type = os.path.splitext(file_path)[1].lower()

    if file_type == ".csv":
        return pd.read_csv(file_path)

    if file_type in [".xlsx", ".xls"]:
        return pd.read_excel(file_path)

    raise ValueError(f"Unsupported file type: {file_type}")


def drop_existing_columns(data, columns):
    columns_to_drop = [column for column in columns if column in data.columns]
    missing_columns = [column for column in columns if column not in data.columns]

    if missing_columns:
        print(f"\nColumns not found and skipped: {missing_columns}")

    return data.drop(columns=columns_to_drop)


def oh_encoder():
    try:
        return OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    except TypeError:
        return OneHotEncoder(drop="first", sparse=False, handle_unknown="ignore")


def fit_encode_features(features):
    encoded = features.copy()
    text_columns = encoded.select_dtypes(include=["object", "string", "category", "bool"]).columns
    label_cols = {}
    label_encoders = {}
    one_hot_cols = []

    for column in text_columns:
        encoded[column] = encoded[column].astype(str)
        unique_count = encoded[column].nunique()

        if unique_count <= 2:
            label = LabelEncoder()
            encoded[column] = label.fit_transform(encoded[column])
            label_encoders[column] = label
            label_cols[column] = {
                class_name: int(value)
                for class_name, value in zip(label.classes_, label.transform(label.classes_))
            }
        else:
            one_hot_cols.append(column)

    one_hot = None
    if one_hot_cols:
        one_hot = oh_encoder()
        encoded_values = one_hot.fit_transform(encoded[one_hot_cols])

        try:
            encoded_columns = one_hot.get_feature_names_out(one_hot_cols)
        except AttributeError:
            encoded_columns = one_hot.get_feature_names(one_hot_cols)

        encoded_data = pd.DataFrame(encoded_values, columns=encoded_columns, index=encoded.index)
        encoded = encoded.drop(columns=one_hot_cols)
        encoded = pd.concat([encoded, encoded_data], axis=1)

    if label_cols:
        print("\n--- Label Encoded Columns ---")
        for column, mapping in label_cols.items():
            print(f"{column}: {mapping}")

    if one_hot_cols:
        print("\n--- One-Hot Encoded Columns ---")
        print(one_hot_cols)

    encoders = {
        "label": label_encoders,
        "one_hot": one_hot,
        "one_hot_cols": one_hot_cols,
        "encoded_columns": list(encoded.columns),
    }

    return encoded, encoders


def plot_model_performance(results):
    graph_data = results.sort_values(by="Test R2", ascending=False)
    best_score = graph_data["Test R2"].max()
    bar_colors = [
        "#1f7a5c" if score == best_score else "#6f8fa6"
        for score in graph_data["Test R2"]
    ]

    figure, axis = mpl.subplots(figsize=(10, 6))
    bars = axis.bar(graph_data["Model"], graph_data["Test R2"], color=bar_colors)

    axis.axhline(0, color="#2f3a45", linewidth=1)
    axis.set_title("Model Performance by Test R2")
    axis.set_xlabel("Model")
    axis.set_ylabel("Test R2 Score (higher is better)")
    axis.tick_params(axis="x", rotation=30)

    y_min = min(0, graph_data["Test R2"].min())
    y_max = max(1, graph_data["Test R2"].max())
    padding = max((y_max - y_min) * 0.08, 0.05)
    axis.set_ylim(y_min - padding, y_max + padding)

    for bar in bars:
        score = bar.get_height()
        if score >= 0:
            text_y = score + (padding * 0.15)
            vertical_align = "bottom"
        else:
            text_y = score - (padding * 0.15)
            vertical_align = "top"

        axis.text(
            bar.get_x() + bar.get_width() / 2,
            text_y,
            f"{score:.3f}",
            va=vertical_align,
            ha="center",
        )

    mpl.tight_layout()
    mpl.show()


# Load dataset
file_path = os.path.join(os.path.dirname(__file__), FILE_NAME)
dataset = load_dataset(file_path)

print("\n--- First 5 Rows ---")
print(dataset.head().to_string(index=False))

# Data shape (Rows, columns)
print("\n--- Dataset Shape ---")
print("Rows and columns:", dataset.shape)

# Data summary
print("\n--- Dataset Info ---")
dataset.info()

# Null values
print("\n--- Null Values In Each Column ---")
print(dataset.isnull().sum())

rows_before_drop = len(dataset)
dataset = dataset.dropna()
rows_dropped = rows_before_drop - len(dataset)
print(f"\nDropped {rows_dropped} rows containing null values.")

# Duplicated rows
print("\n--- Duplicate Rows ---")
print(dataset.duplicated().sum())

# Numerical columns
numerical_cols = dataset.select_dtypes(include=['int64', 'float64']).columns
print("\n--- Numerical Columns ---")
print(numerical_cols)

if TARGET_COLUMN not in dataset.columns:
    raise ValueError(f"Target column '{TARGET_COLUMN}' was not found. Available columns: {list(dataset.columns)}")

# Remove unwanted data
dataset = drop_existing_columns(dataset, DROP_COLUMNS)

x = dataset.drop(columns=[TARGET_COLUMN])
y = dataset[TARGET_COLUMN]
original_features = x.copy()

# Graphing
plot_rows = (len(x.columns) + GRAPHS_PER_ROW - 1) // GRAPHS_PER_ROW
fig, axes = mpl.subplots(plot_rows, GRAPHS_PER_ROW, figsize=(15, 4 * plot_rows), squeeze=False)
axes = axes.flatten()

for index, column in enumerate(x.columns):
    if pd.api.types.is_numeric_dtype(dataset[column]):
        sea.scatterplot(data=dataset, x=column, y=TARGET_COLUMN, ax=axes[index], alpha=0.5)
    else:
        sea.boxplot(data=dataset, x=column, y=TARGET_COLUMN, ax=axes[index])
        axes[index].tick_params(axis="x", rotation=30)

    axes[index].set_title(f"{column} vs {TARGET_COLUMN}")

for index in range(len(x.columns), len(axes)):
    axes[index].set_visible(False)

if DISPLAY_GRAPH == 1:
    mpl.tight_layout()
    mpl.show()
else:
    mpl.close(fig)

# Convert text columns if any

x, encoders = fit_encode_features(x)

original_columns = list(original_features.columns)
number_columns = original_features.select_dtypes(include=[np.number]).columns.tolist()
text_columns = [column for column in original_columns if column not in number_columns]
feature_ranges = original_features[number_columns].agg(["min", "max"]).to_dict()
feature_options = {
    column: sorted(original_features[column].astype(str).unique())
    for column in text_columns
}

# Data pre-processing
X_train, X_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    "AdaBoost": AdaBoostRegressor(random_state=RANDOM_STATE),
    "SVR": SVR(),
    "KNN": KNeighborsRegressor()
}

results = []

baseline_prediction = y_train.mean()
baseline_train_pred = np.full(len(y_train), baseline_prediction)
baseline_test_pred = np.full(len(y_test), baseline_prediction)
baseline_mse = mean_squared_error(y_test, baseline_test_pred)

results.append({
    "Model": "Baseline Mean",
    "MAE": mean_absolute_error(y_test, baseline_test_pred),
    "MSE": baseline_mse,
    "RMSE": np.sqrt(baseline_mse),
    "Train R2": r2_score(y_train, baseline_train_pred),
    "Test R2": r2_score(y_test, baseline_test_pred)
})

for model_name, model in models.items():
    model.fit(X_train_scaled, y_train)

    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)

    mse = mean_squared_error(y_test, y_test_pred)

    results.append({
        "Model": model_name,
        "MAE": mean_absolute_error(y_test, y_test_pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "Train R2": r2_score(y_train, y_train_pred),
        "Test R2": r2_score(y_test, y_test_pred)
    })

results_df = pd.DataFrame(results).sort_values(by="Test R2", ascending=False)

print("\n--- Model Results ---")
print(results_df.to_string(index=False))

if DISPLAY_PERFORMANCE == 1:
    plot_model_performance(results_df)

best_model = results_df.iloc[0]
print(f"\nBest model: {best_model['Model']} with a Test R2 of {best_model['Test R2']:.4f}")

best_model_name = best_model["Model"]
model_location = os.path.join(os.path.dirname(__file__), MODEL_FILE_NAME)
scaler_location = os.path.join(os.path.dirname(__file__), SCALER_FILE_NAME)

if DUMP == 1:
    model_package = {
        "model": models[best_model_name],
        "model_name": best_model_name,
        "encoders": encoders,
        "original_columns": original_columns,
        "number_columns": number_columns,
        "text_columns": text_columns,
        "feature_ranges": feature_ranges,
        "feature_options": feature_options,
    }

    joblib.dump(model_package, model_location)
    joblib.dump(scaler, scaler_location)
