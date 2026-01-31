import numpy as np
import os
import joblib
from keras.src.saving.saving_api import load_model
from sklearn.preprocessing import StandardScaler
import json
import csv
import warnings
warnings.filterwarnings('ignore')

def calculate_custom_metrics(labels_test, y_pred_test, max_tags=9):
    metrics = []
    true_counts = np.sum(labels_test == 1, axis=1)
    for j in range(1, max_tags + 1):
        P_j_sum = 0
        C_j_sum = 0
        for k in range(j, max_tags + 1):
            valid_base_samples = true_counts >= k
            match_counts = np.sum((labels_test == 1) & (y_pred_test == 1), axis=1)
            P_k = np.sum((match_counts >= j) & valid_base_samples)
            C_k = np.sum(valid_base_samples)
            P_j_sum += P_k
            C_j_sum += C_k
        MR_j = P_j_sum / C_j_sum if C_j_sum > 0 else 0
        metrics.append(MR_j)
    return metrics

def absolute_false(Pre_Labels, test_target):
    miss_pairs = np.sum(Pre_Labels != test_target)
    absolute_False = miss_pairs / (test_target.shape[1] * test_target.shape[0])
    return absolute_False

def absolute_true(y_hat, y):
    n, m = y_hat.shape
    correct_count = 0
    for v in range(n):
        if np.array_equal(y_hat[v], y[v]):
            correct_count += 1
    return correct_count / n

def accuracy(Pre_Labels, test_target):
    temp = 0
    for i in range(test_target.shape[0]):
        size_y = np.sum(test_target[i] == 1)
        size_z = np.sum(Pre_Labels[i] == 1)
        intersection = np.sum((Pre_Labels[i] == 1) & (test_target[i] == 1))
        if size_y != 0 and size_z != 0:
            temp += intersection / (size_y + size_z - intersection)
    accuracy = temp / test_target.shape[0]
    return accuracy

def aiming(Pre_Labels, test_target):
    temp = 0
    for i in range(test_target.shape[0]):
        size_z = np.sum(Pre_Labels[i] == 1)
        intersection = np.sum((Pre_Labels[i] == 1) & (test_target[i] == 1))
        if size_z != 0:
            temp += intersection / size_z
    aiming = temp / test_target.shape[0]
    return aiming

def coverage(Pre_Labels, test_target):
    temp = 0
    for i in range(test_target.shape[0]):
        size_y = np.sum(test_target[i] == 1)
        intersection = np.sum((Pre_Labels[i] == 1) & (test_target[i] == 1))
        if size_y != 0:
            temp += intersection / size_y
    coverage = temp / test_target.shape[0]
    return coverage

def load_test_data(test_data_dir):
    print("Step 1: Loading test data...")
    test_data_list = []
    test_label_list = []
    sample_name_list = []
    
    class_labels = [
        [1, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 1, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 1, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 1, 0, 0, 1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 1, 0, 0],
        [1, 1, 0, 0, 0, 0, 1, 1, 0],
        [1, 1, 1, 1, 0, 1, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 1, 0, 0],
        [1, 1, 1, 1, 0, 1, 1, 0, 0],
        [1, 1, 1, 1, 0, 0, 1, 1, 0],
        [1, 1, 1, 1, 0, 0, 1, 0, 1],
        [1, 1, 1, 1, 0, 1, 1, 1, 0],
        [1, 1, 1, 1, 0, 1, 1, 0, 1],
        [1, 1, 1, 1, 0, 1, 1, 1, 1],
    ]
    
    for file_name in os.listdir(test_data_dir):
        if file_name.endswith(".npz"):
            file_path = os.path.join(test_data_dir, file_name)
            data = np.load(file_path)
            embeddings = data['embeddings']
          
            if 'names' in data.files:
                names = [str(x) for x in data['names'].tolist()]
            else:
                names = [f"{file_name}|sample_{i}" for i in range(len(embeddings))]
            
            class_id = int(file_name.split('_')[1].split('.')[0])
            labels = np.array([class_labels[class_id - 1]] * len(embeddings))
            
            test_data_list.append(embeddings)
            test_label_list.append(labels)
            sample_name_list.extend(names)
    
    X_test = np.concatenate(test_data_list, axis=0)
    y_test = np.concatenate(test_label_list, axis=0)
    X_test = X_test.reshape(X_test.shape[0], -1)
    
    print(f"Test data shape: X_test={X_test.shape}, y_test={y_test.shape}")
    return X_test, y_test, sample_name_list

def load_final_model(model_dir):
    print(f"Step 2: Loading final model from {model_dir}...")
    
    mlpc_model = joblib.load(os.path.join(model_dir, "final_mlpc_model.pkl"))
    keras_model = load_model(os.path.join(model_dir, "final_keras_model.h5"))
    scaler = joblib.load(os.path.join(model_dir, "final_scaler.pkl"))
    optimal_weights = np.load(os.path.join(model_dir, "optimal_weights.npy"))
    
    with open(os.path.join(model_dir, "model_info.json"), 'r') as f:
        model_info = json.load(f)
    
    with open(os.path.join(model_dir, "cv_metrics.json"), 'r') as f:
        cv_metrics = json.load(f)
    
    print("Model loaded successfully!")
    print(f"Optimal weights: MLPC={optimal_weights[0]:.4f}, Keras={optimal_weights[1]:.4f}")
    print(f"Model type: {model_info['model_type']}")
    print(f"Training dataset: {model_info['dataset']}")
    
    return mlpc_model, keras_model, scaler, optimal_weights, model_info, cv_metrics

def final_model_predict(mlpc_model, keras_model, weights, scaler, X):
    X_scaled = scaler.transform(X)
    n_labels = len(mlpc_model.estimators_)
    mlpc_proba = np.zeros((X.shape[0], n_labels))
    
    for i, estimator in enumerate(mlpc_model.estimators_):
        proba = estimator.predict_proba(X_scaled)
        if proba.shape[1] == 2:
            mlpc_proba[:, i] = proba[:, 1]
        else:
            mlpc_proba[:, i] = proba[:, 0]
    
    keras_proba = keras_model.predict(X, verbose=0)
    
    ensemble_proba = weights[0] * mlpc_proba + weights[1] * keras_proba
    
    y_pred = (ensemble_proba > 0.5).astype(int)
    
    return y_pred, ensemble_proba, mlpc_proba, keras_proba

def analyze_prediction_confidence(y_pred, ensemble_proba, y_test):
    print("\nStep 4: Prediction confidence analysis...")
    
    mean_confidence = np.mean(np.max(ensemble_proba, axis=1))
    min_confidence = np.min(np.max(ensemble_proba, axis=1))
    max_confidence = np.max(np.max(ensemble_proba, axis=1))
    
    print(f"Prediction confidence statistics:")
    print(f"  Mean confidence: {mean_confidence:.4f}")
    print(f"  Min confidence: {min_confidence:.4f}")
    print(f"  Max confidence: {max_confidence:.4f}")
    
    confidence_bins = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
    max_confidences = np.max(ensemble_proba, axis=1)
    
    print(f"Confidence distribution:")
    for lower, upper in confidence_bins:
        count = np.sum((max_confidences >= lower) & (max_confidences < upper))
        percentage = count / len(max_confidences) * 100
        print(f"  [{lower:.1f}, {upper:.1f}): {count:4d} samples ({percentage:5.1f}%)")
    
    return mean_confidence

def display_cross_validation_results(cv_metrics):
    print("\n" + "="*60)
    print("Cross-validation training results:")
    print("="*60)
    
    print("Cross-validation mean metrics:")
    for key, value in cv_metrics.items():
        if key.startswith("MR"):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value:.4f}")

def test_final_model(test_data_dir="NT_testdata", model_dir="Trained_Models/Final_MLPC_Keras_DEAP_Model"):
    print("="*60)
    print("Final DEAP Genetic Algorithm Optimized Model Testing")
    print("="*60)
    
    X_test, y_test, sample_names = load_test_data(test_data_dir)
    
    mlpc_model, keras_model, scaler, optimal_weights, model_info, cv_metrics = load_final_model(model_dir)
    
    display_cross_validation_results(cv_metrics)
    
    print(f"\nStep 3: Using final model for prediction...")
    y_pred, ensemble_proba, mlpc_proba, keras_proba = final_model_predict(
        mlpc_model, keras_model, optimal_weights, scaler, X_test
    )
    
    mean_confidence = analyze_prediction_confidence(y_pred, ensemble_proba, y_test)
    
    print(f"\nStep 5: Calculating test set metrics...")
    mr = calculate_custom_metrics(y_test, y_pred)
    abs_false = absolute_false(y_pred, y_test)
    abs_true = absolute_true(y_pred, y_test)
    acc = accuracy(y_pred, y_test)
    aim = aiming(y_pred, y_test)
    cov = coverage(y_pred, y_test)
    
    print("\n" + "="*60)
    print("Final model test set results:")
    print("="*60)
    print(f"Model type: {model_info['model_type']}")
    print(f"Training dataset: {model_info['dataset']}")
    print(f"Optimal weights: MLPC={optimal_weights[0]:.4f}, Keras={optimal_weights[1]:.4f}")
    print(f"Mean prediction confidence: {mean_confidence:.4f}")
    print("-"*60)
    print("Multi-label retrieval metrics (MR1-MR9):")
    for i, mr_value in enumerate(mr):
        print(f"  MR{i+1}: {mr_value:.4f}")
    print("-"*60)
    print("Other evaluation metrics:")
    print(f"  Absolute False: {abs_false:.4f}")
    print(f"  Absolute True:  {abs_true:.4f}")
    print(f"  Accuracy:       {acc:.4f}")
    print(f"  Aiming:         {aim:.4f}")
    print(f"  Coverage:       {cov:.4f}")
    print("="*60)
    
    results_dir = "Final_Model_Results"
    os.makedirs(results_dir, exist_ok=True)
    
    np.save(os.path.join(results_dir, "final_predictions.npy"), y_pred)
    np.save(os.path.join(results_dir, "ensemble_probabilities.npy"), ensemble_proba)
    np.save(os.path.join(results_dir, "mlpc_probabilities.npy"), mlpc_proba)
    np.save(os.path.join(results_dir, "keras_probabilities.npy"), keras_proba)
    
    csv_path = os.path.join(results_dir, "sample_predictions.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        header = [
            "sample_name",
            *[f"pred_label_{i}" for i in range(y_pred.shape[1])],
            *[f"prob_{i}" for i in range(y_pred.shape[1])],
            "best_index",
            "best_score",
        ]
        writer.writerow(header)
        for i, name in enumerate(sample_names):
            row = [
                name,
                *y_pred[i].tolist(),
                *[float(x) for x in (ensemble_proba[i].tolist())],
                int(np.argmax(ensemble_proba[i])),
                float(np.max(ensemble_proba[i]))
            ]
            writer.writerow(row)

    print("\nSample names and prediction results (first 5 records):")
    preview_n = min(5, len(sample_names))
    for i in range(preview_n):
        print(f"  {i+1}. {sample_names[i]} -> best={int(np.argmax(ensemble_proba[i]))}, score={float(np.max(ensemble_proba[i])):.4f}")

    test_results = {
        "model_info": model_info,
        "optimal_weights": optimal_weights.tolist(),
        "test_metrics": {
            f"MR{i+1}": mr[i] for i in range(9)
        },
        "test_metrics_other": {
            "Absolute_False": abs_false,
            "Absolute_True": abs_true,
            "Accuracy": acc,
            "Aiming": aim,
            "Coverage": cov,
            "Mean_Confidence": mean_confidence
        },
        "cross_validation_metrics": cv_metrics,
        "results_dir": results_dir,
        "csv_file": os.path.basename(csv_path),
    }
    
    with open(os.path.join(results_dir, "final_test_results.json"), 'w') as f:
        json.dump(test_results, f, indent=4)
    
    print(f"\nPrediction results saved to: {results_dir}/")
    print("Saved files include:")
    print("- final_predictions.npy: Final prediction labels")
    print("- ensemble_probabilities.npy: Ensemble model probabilities")
    print("- mlpc_probabilities.npy: MLPC model probabilities")
    print("- keras_probabilities.npy: Keras model probabilities")
    print("- final_test_results.json: Test results summary")
    
    return test_results

if __name__ == "__main__":
    try:
        results = test_final_model()
        print("\nTesting completed!")
    except Exception as e:
        print(f"\nError occurred during testing: {e}")
        import traceback
        traceback.print_exc()
