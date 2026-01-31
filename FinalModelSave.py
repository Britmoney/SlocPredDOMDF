import numpy as np
import os
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
import joblib
import random
import warnings
import tensorflow as tf
from keras.src.models import Sequential
from keras.src.layers import Dense, Dropout
from keras.src.optimizers import Adam
import deap
from deap import base, creator, tools, algorithms
import json
warnings.filterwarnings('ignore')


num_classes = 18
input_dir = "NT_aftersampling_data"
SEED = 42


POPULATION_SIZE = 50
GENERATIONS = 100
MUTATION_RATE = 0.1
CROSSOVER_RATE = 0.8
ELITE_SIZE = 5


def set_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

set_seed(SEED)


def load_data(input_dir):
    print("Step 1: Loading data...")
    data_list = []
    label_list = []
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
    for i in range(1, num_classes + 1):
        file_path = os.path.join(input_dir, f"class_{i}.npz")
        data = np.load(file_path)
        embeddings = data['embeddings']
        labels = np.array([class_labels[i - 1]] * len(embeddings))
        data_list.append(embeddings)
        label_list.append(labels)
    X = np.concatenate(data_list, axis=0)
    y = np.concatenate(label_list, axis=0)
    X = X.reshape(X.shape[0], -1)
    return X, y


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

# MLPC model
def create_mlp_model():
    base_mlp = MLPClassifier(
        hidden_layer_sizes=(100,),
        activation='relu',
        solver='adam',
        max_iter=500,
        random_state=SEED,
        early_stopping=True,
        validation_fraction=0.1
    )
    model = OneVsRestClassifier(base_mlp)
    return model

# Keras model
def create_keras_model(input_shape, num_outputs, seed):
    tf.keras.utils.set_random_seed(seed)
    model = Sequential([
        Dense(512, activation='relu', input_shape=(input_shape,), kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed)),
        Dropout(0.5, seed=seed),
        Dense(256, activation='relu', kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed+1)),
        Dropout(0.5, seed=seed + 1),
        Dense(128, activation='relu', kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed + 2)),
        Dense(num_outputs, activation='sigmoid', kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed + 3))
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def setup_deap_ga(mlpc_proba, keras_proba, y_true):
      
    if hasattr(creator, "FitnessMax"):
        del creator.FitnessMax
    if hasattr(creator, "Individual"):
        del creator.Individual

    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    
    def create_individual():
        weights = np.random.random(2)
        weights = weights / np.sum(weights)
        return creator.Individual(weights)
    
    toolbox.register("individual", create_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual, n=POPULATION_SIZE)
    
    def evaluate(individual):
        weights = np.array(individual)
        weights = np.clip(weights, 0, 1)
        weights = weights / np.sum(weights)
        ensemble_proba = weights[0] * mlpc_proba + weights[1] * keras_proba

        ensemble_proba = np.nan_to_num(ensemble_proba, nan=0.5, posinf=1.0, neginf=0.0)

        eps = 1e-8
        loss = log_loss(y_true, np.clip(ensemble_proba, eps, 1 - eps))
        return (-loss,) 
    
    toolbox.register("evaluate", evaluate)

    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.1, indpb=0.2)
    toolbox.register("select", tools.selTournament, tournsize=3)
    
    return toolbox

def optimize_weights_deap(mlpc_proba, keras_proba, y_true):
    
    toolbox = setup_deap_ga(mlpc_proba, keras_proba, y_true)
    pop = toolbox.population()
    
  
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    stats.register("min", np.min)
    stats.register("max", np.max)
    
  
    best_fitness_history = []
    
   
    for generation in range(GENERATIONS):
       
        offspring = map(toolbox.clone, toolbox.select(pop, len(pop)))
        offspring = list(offspring)
        
       
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < CROSSOVER_RATE:
                toolbox.mate(child1, child2)
                del child1.fitness.values
                del child2.fitness.values
        
       
        for mutant in offspring:
            if random.random() < MUTATION_RATE:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        
        
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = map(toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit
        
        
        pop[:] = offspring
        
       
        best_fitness = max([ind.fitness.values[0] for ind in pop])
        best_fitness_history.append(best_fitness)
        
        if generation % 20 == 0:
            print(f"Generation {generation}: Best Fitness = {best_fitness:.6f}")
    
   
    best_individual = tools.selBest(pop, 1)[0]
    best_weights = np.array(best_individual)
    best_weights = best_weights / np.sum(best_weights)
    
    return best_weights, best_fitness_history

    """Five-fold cross-validation to find optimal weights"""
    print("Starting five-fold cross-validation to find optimal parameters...")
    
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_weights = []
    fold_metrics = []
    
    for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
        print(f"\nFold {fold + 1} {'-' * 30}")
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        mlpc_model = create_mlp_model()
        mlpc_model.fit(X_train_scaled, y_train)
        mlpc_proba = np.zeros((X_test.shape[0], y.shape[1]))
        for i, estimator in enumerate(mlpc_model.estimators_):
            mlpc_proba[:, i] = estimator.predict_proba(X_test_scaled)[:, 1]
        
       
        keras_model = create_keras_model(X_train.shape[1], y_train.shape[1], SEED)
        keras_model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)
        keras_proba = keras_model.predict(X_test)
        
        # DEAP genetic algorithm for weight optimization
        print("Starting DEAP genetic algorithm for weight optimization...")
        best_weights, fitness_history = optimize_weights_deap(mlpc_proba, keras_proba, y_test)
        
        print(f"Fold {fold + 1} Best weights: {best_weights}")
        print(f"Fold {fold + 1} Final fitness: {fitness_history[-1]:.6f}")
        
        # Ensemble prediction
        ensemble_proba = best_weights[0] * mlpc_proba + best_weights[1] * keras_proba
        y_pred_ensemble = (ensemble_proba > 0.5).astype(int)
        
        
        mr = calculate_custom_metrics(y_test, y_pred_ensemble)
        abs_false = absolute_false(y_pred_ensemble, y_test)
        abs_true = absolute_true(y_pred_ensemble, y_test)
        acc = accuracy(y_pred_ensemble, y_test)
        aim = aiming(y_pred_ensemble, y_test)
        cov = coverage(y_pred_ensemble, y_test)
        
        fold_metrics.append({
            "MR": mr,
            "Absolute_False": abs_false,
            "Absolute_True": abs_true,
            "Accuracy": acc,
            "Aiming": aim,
            "Coverage": cov
        })
        
        fold_weights.append(best_weights)
        
        print(f"\nFold {fold + 1} Results:")
        print(f"MR1-MR9: {[f'{x:.4f}' for x in mr]}")
        print(f"Absolute False: {abs_false:.4f}")
        print(f"Absolute True: {abs_true:.4f}")
        print(f"Accuracy: {acc:.4f}")
        print(f"Aiming: {aim:.4f}")
        print(f"Coverage: {cov:.4f}")
    
  
    optimal_weights = np.mean(fold_weights, axis=0)
    

    mr_matrix = np.array([m["MR"] for m in fold_metrics])
    mean_mr = np.mean(mr_matrix, axis=0)
    mean_metrics = {
        **{f"MR{i + 1}": mean_mr[i] for i in range(9)},
        "Absolute_False": np.mean([m["Absolute_False"] for m in fold_metrics]),
        "Absolute_True": np.mean([m["Absolute_True"] for m in fold_metrics]),
        "Accuracy": np.mean([m["Accuracy"] for m in fold_metrics]),
        "Aiming": np.mean([m["Aiming"] for m in fold_metrics]),
        "Coverage": np.mean([m["Coverage"] for m in fold_metrics])
    }
    
    print("\nFive-fold Cross-validation Results Summary:")
    print(f"Optimal weights (average): {optimal_weights}")
    print("\nCross-validation Average Metrics:")
    for key, value in mean_metrics.items():
        print(f"{key}: {value:.4f}")
    
    return optimal_weights, fold_weights, mean_metrics

def train_final_model(X, y, optimal_weights):
    
    print("\n" + "="*50)
    print("Starting to train final model...")
    
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    mlpc_model = create_mlp_model()
    mlpc_model.fit(X_scaled, y)
    
    keras_model = create_keras_model(X.shape[1], y.shape[1], SEED)
    keras_model.fit(X, y, epochs=50, batch_size=32, verbose=1)
    
    print("Final model training complete!")
    
    return mlpc_model, keras_model, scaler

def save_final_models_and_params(mlpc_model, keras_model, scaler, optimal_weights, fold_weights, cv_metrics):

    print("\nSaving final models and parameters...")
    
    
    final_model_dir = "Trained_Models/Final_MLPC_Keras_DEAP_Model"
    os.makedirs(final_model_dir, exist_ok=True)
    
    
    joblib.dump(mlpc_model, os.path.join(final_model_dir, "final_mlpc_model.pkl"))
    keras_model.save(os.path.join(final_model_dir, "final_keras_model.h5"))
    joblib.dump(scaler, os.path.join(final_model_dir, "final_scaler.pkl"))
    
    
    np.save(os.path.join(final_model_dir, "optimal_weights.npy"), optimal_weights)
    
    
    np.save(os.path.join(final_model_dir, "all_fold_weights.npy"), np.array(fold_weights))
    
    
    with open(os.path.join(final_model_dir, "cv_metrics.json"), 'w') as f:
        json.dump(cv_metrics, f, indent=4)
    
    
    model_info = {
        "model_type": "MLPC + Keras Ensemble with DEAP GA Weight Optimization",
        "dataset": "NT_aftersampling_data",
        "cv_folds": 5,
        "optimal_weights": optimal_weights.tolist(),
        "seed": SEED,
        "deap_params": {
            "population_size": POPULATION_SIZE,
            "generations": GENERATIONS,
            "mutation_rate": MUTATION_RATE,
            "crossover_rate": CROSSOVER_RATE,
            "elite_size": ELITE_SIZE
        }
    }
    
    with open(os.path.join(final_model_dir, "model_info.json"), 'w') as f:
        json.dump(model_info, f, indent=4)
    
    print(f"All files saved to: {final_model_dir}")
    print("Saved files include:")
    print("- final_mlpc_model.pkl: Final MLPC model")
    print("- final_keras_model.h5: Final Keras model")
    print("- final_scaler.pkl: Data scaler")
    print("- optimal_weights.npy: Optimal fusion weights")
    print("- all_fold_weights.npy: All folds weights")
    print("- cv_metrics.json: Cross-validation metrics")
    print("- model_info.json: Model information")

# Main workflow
if __name__ == "__main__":
  
    X, y = load_data(input_dir)
    print(f"Data shape: X={X.shape}, y={y.shape}")
    
    
    optimal_weights, fold_weights, cv_metrics = cross_validation_optimization(X, y)
    
    
    final_mlpc_model, final_keras_model, final_scaler = train_final_model(X, y, optimal_weights)
    
    
    save_final_models_and_params(
        final_mlpc_model, final_keras_model, final_scaler, 
        optimal_weights, fold_weights, cv_metrics
    )
    
    print("\n" + "="*50)
    print("Workflow complete!")
    print("1. Five-fold cross-validation to find optimal weights")
    print("2. Train final model with all data")
    print("3. Save all models and parameters")
    print(f"Final optimal weights: {optimal_weights}")
