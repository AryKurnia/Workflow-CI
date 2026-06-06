# from preprocess import preprocess_data
from sklearn.datasets import load_iris
import pandas as pd
import mlflow
from sklearn.ensemble import RandomForestClassifier # Algoritma dapat disesuaikan
from sklearn.model_selection import GridSearchCV # Optimasi dapat disesuaikan
from sklearn.model_selection import train_test_split


# Memuat dataset
X_train = pd.read_csv('mobile-price-classification_preprocessing/X_train_processed.csv')
y_train = pd.read_csv('mobile-price-classification_preprocessing/y_train_processed.csv')

# Split train dan temp (gabungan test + val) — 80% train, 20% sisanya
X_train, X_test, y_train, y_test = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

# Set MLflow Tracking URI
mlflow.set_tracking_uri("http://127.0.0.1:5000/")
 
# Create a new MLflow Experiment
mlflow.set_experiment("Submission Membangun Sistem Mechin Learning")

with mlflow.start_run():
    mlflow.autolog()

    # Initialize RandomForestClassifier
    rf = RandomForestClassifier(random_state=42)
 
    rf.fit(X_train, y_train)
 
    # Mendapatkan Parameter dan Model Terbaik
    val_accuracy = rf.score(X_test, y_test)

    # Log metrik validasi secara manual agar lebih mudah dibaca di dashboard
    mlflow.log_metric("val_accuracy", val_accuracy)

    # Mengambil 5 baris pertama dari X_train sebagai contoh input
    input_example = X_train.iloc[:5]
 
    # Logging model
    mlflow.sklearn.log_model(
        sk_model=rf,
        artifact_path="model",
        input_example=input_example
    )
 
    # Evaluate the model on the test set and log accuracy
    accuracy = rf.score(X_test, y_test)
