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
    """计算自定义MR指标"""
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
    """计算绝对错误率"""
    miss_pairs = np.sum(Pre_Labels != test_target)
    absolute_False = miss_pairs / (test_target.shape[1] * test_target.shape[0])
    return absolute_False

def absolute_true(y_hat, y):
    """计算绝对准确率"""
    n, m = y_hat.shape
    correct_count = 0
    for v in range(n):
        if np.array_equal(y_hat[v], y[v]):
            correct_count += 1
    return correct_count / n

def accuracy(Pre_Labels, test_target):
    """计算Jaccard准确率"""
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
    """计算瞄准率"""
    temp = 0
    for i in range(test_target.shape[0]):
        size_z = np.sum(Pre_Labels[i] == 1)
        intersection = np.sum((Pre_Labels[i] == 1) & (test_target[i] == 1))
        if size_z != 0:
            temp += intersection / size_z
    aiming = temp / test_target.shape[0]
    return aiming

def coverage(Pre_Labels, test_target):
    """计算覆盖率"""
    temp = 0
    for i in range(test_target.shape[0]):
        size_y = np.sum(test_target[i] == 1)
        intersection = np.sum((Pre_Labels[i] == 1) & (test_target[i] == 1))
        if size_y != 0:
            temp += intersection / size_y
    coverage = temp / test_target.shape[0]
    return coverage

def load_test_data(test_data_dir):
   
    print("步骤1: 加载测试数据...")
    test_data_list = []
    test_label_list = []
    sample_name_list = []
    
    # 类别标签定义（与训练时保持一致）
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
    
    print(f"测试数据形状: X_test={X_test.shape}, y_test={y_test.shape}")
    return X_test, y_test, sample_name_list

def load_final_model(model_dir):
    """加载最终训练的模型和权重"""
    print(f"步骤2: 加载最终模型从 {model_dir}...")
    
    # 加载模型组件
    mlpc_model = joblib.load(os.path.join(model_dir, "final_mlpc_model.pkl"))
    keras_model = load_model(os.path.join(model_dir, "final_keras_model.h5"))
    scaler = joblib.load(os.path.join(model_dir, "final_scaler.pkl"))
    optimal_weights = np.load(os.path.join(model_dir, "optimal_weights.npy"))
    
    # 加载模型信息
    with open(os.path.join(model_dir, "model_info.json"), 'r') as f:
        model_info = json.load(f)
    
    # 加载交叉验证指标
    with open(os.path.join(model_dir, "cv_metrics.json"), 'r') as f:
        cv_metrics = json.load(f)
    
    print("模型加载完成!")
    print(f"最优权重: MLPC={optimal_weights[0]:.4f}, Keras={optimal_weights[1]:.4f}")
    print(f"模型类型: {model_info['model_type']}")
    print(f"训练数据集: {model_info['dataset']}")
    
    return mlpc_model, keras_model, scaler, optimal_weights, model_info, cv_metrics

def final_model_predict(mlpc_model, keras_model, weights, scaler, X):
    """使用最终模型进行预测"""
    # MLPC预测
    X_scaled = scaler.transform(X)
    n_labels = len(mlpc_model.estimators_)
    mlpc_proba = np.zeros((X.shape[0], n_labels))
    
    for i, estimator in enumerate(mlpc_model.estimators_):
        proba = estimator.predict_proba(X_scaled)
        if proba.shape[1] == 2:
            mlpc_proba[:, i] = proba[:, 1]
        else:
            mlpc_proba[:, i] = proba[:, 0]
    
    # Keras预测
    keras_proba = keras_model.predict(X, verbose=0)
    
    # 加权融合
    ensemble_proba = weights[0] * mlpc_proba + weights[1] * keras_proba
    
    # 二值化预测
    y_pred = (ensemble_proba > 0.5).astype(int)
    
    return y_pred, ensemble_proba, mlpc_proba, keras_proba

def analyze_prediction_confidence(y_pred, ensemble_proba, y_test):
    """分析预测置信度"""
    print("\n步骤4: 预测置信度分析...")
    
    # 计算平均置信度
    mean_confidence = np.mean(np.max(ensemble_proba, axis=1))
    min_confidence = np.min(np.max(ensemble_proba, axis=1))
    max_confidence = np.max(np.max(ensemble_proba, axis=1))
    
    print(f"预测置信度统计:")
    print(f"  平均置信度: {mean_confidence:.4f}")
    print(f"  最小置信度: {min_confidence:.4f}")
    print(f"  最大置信度: {max_confidence:.4f}")
    
    
    confidence_bins = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
    max_confidences = np.max(ensemble_proba, axis=1)
    
    print(f"置信度分布:")
    for lower, upper in confidence_bins:
        count = np.sum((max_confidences >= lower) & (max_confidences < upper))
        percentage = count / len(max_confidences) * 100
        print(f"  [{lower:.1f}, {upper:.1f}): {count:4d} 样本 ({percentage:5.1f}%)")
    
    return mean_confidence

def display_cross_validation_results(cv_metrics):
    """显示交叉验证结果"""
    print("\n" + "="*60)
    print("交叉验证训练结果回顾:")
    print("="*60)
    
    print("交叉验证平均指标:")
    for key, value in cv_metrics.items():
        if key.startswith("MR"):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value:.4f}")

def test_final_model(test_data_dir="NT_testdata", model_dir="Trained_Models/Final_MLPC_Keras_DEAP_Model"):
    """测试最终模型"""
    print("="*60)
    print("最终DEAP遗传算法优化模型测试")
    print("="*60)
    
   
    X_test, y_test, sample_names = load_test_data(test_data_dir)
    
   
    mlpc_model, keras_model, scaler, optimal_weights, model_info, cv_metrics = load_final_model(model_dir)
    
  
    display_cross_validation_results(cv_metrics)
    
    
    print(f"\n步骤3: 使用最终模型进行预测...")
    y_pred, ensemble_proba, mlpc_proba, keras_proba = final_model_predict(
        mlpc_model, keras_model, optimal_weights, scaler, X_test
    )
    
 
    mean_confidence = analyze_prediction_confidence(y_pred, ensemble_proba, y_test)
    
   
    print(f"\n步骤5: 计算测试集指标...")
    mr = calculate_custom_metrics(y_test, y_pred)
    abs_false = absolute_false(y_pred, y_test)
    abs_true = absolute_true(y_pred, y_test)
    acc = accuracy(y_pred, y_test)
    aim = aiming(y_pred, y_test)
    cov = coverage(y_pred, y_test)
    
   
    print("\n" + "="*60)
    print("最终模型测试集结果:")
    print("="*60)
    print(f"模型类型: {model_info['model_type']}")
    print(f"训练数据集: {model_info['dataset']}")
    print(f"最优权重: MLPC={optimal_weights[0]:.4f}, Keras={optimal_weights[1]:.4f}")
    print(f"平均预测置信度: {mean_confidence:.4f}")
    print("-"*60)
    print("多标签检索指标 (MR1-MR9):")
    for i, mr_value in enumerate(mr):
        print(f"  MR{i+1}: {mr_value:.4f}")
    print("-"*60)
    print("其他评估指标:")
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

   
    print("\n样本名称与预测结果（前5条）：")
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
    
    print(f"\n预测结果已保存到: {results_dir}/")
    print("保存的文件包括:")
    print("- final_predictions.npy: 最终预测标签")
    print("- ensemble_probabilities.npy: 融合模型概率")
    print("- mlpc_probabilities.npy: MLPC模型概率")
    print("- keras_probabilities.npy: Keras模型概率")
    print("- final_test_results.json: 测试结果汇总")
    
    return test_results

if __name__ == "__main__":

    try:
        results = test_final_model()
        print("\n测试完成!")
    except Exception as e:
        print(f"\n测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
