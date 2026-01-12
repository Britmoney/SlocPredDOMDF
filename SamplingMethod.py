import numpy as np
import os
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


num_classes = 18  # 类别总数
average_size = 1275  # 目标样本数量（平均值）
input_dir = "NT_traindata"  # 输入目录
output_dir = "NT_aftersampling_data"  # 输出目录


class_labels = [
    [1, 0, 0, 0, 0, 0, 0, 0, 0],  # class 1
    [0, 1, 0, 0, 0, 0, 0, 0, 0],  # class 2
    [0, 0, 0, 0, 1, 0, 0, 0, 0],  # class 3
    [1, 1, 0, 0, 0, 0, 0, 0, 0],  # class 4
    [1, 0, 0, 1, 0, 0, 0, 0, 0],  # class 5
    [1, 0, 0, 0, 0, 0, 1, 0, 0],  # class 6
    [1, 0, 0, 0, 0, 0, 0, 0, 1],  # class 7
    [1, 1, 0, 0, 1, 0, 0, 0, 0],  # class 8
    [1, 1, 0, 0, 0, 0, 1, 0, 0],  # class 9
    [1, 1, 0, 0, 0, 0, 1, 1, 0],  # class 10
    [1, 1, 1, 1, 0, 1, 0, 0, 0],  # class 11
    [1, 1, 1, 1, 0, 0, 1, 0, 0],  # class 12
    [1, 1, 1, 1, 0, 1, 1, 0, 0],  # class 13
    [1, 1, 1, 1, 0, 0, 1, 1, 0],  # class 14
    [1, 1, 1, 1, 0, 0, 1, 0, 1],  # class 15
    [1, 1, 1, 1, 0, 1, 1, 1, 0],  # class 16
    [1, 1, 1, 1, 0, 1, 1, 0, 1],  # class 17
    [1, 1, 1, 1, 0, 1, 1, 1, 1],  # class 18
]

os.makedirs(output_dir, exist_ok=True)

# 1. 加载所有类别的原始数据并统计样本分布

print("步骤1: 加载原始数据...")
raw_data = []  
raw_names = [] 
raw_labels = []  
class_sizes = []  

for i in range(1, num_classes + 1):
    file_path = os.path.join(input_dir, f"class_{i}.npz")
    data = np.load(file_path)
    names = data['names']  
    embeddings = data['embeddings']  
    labels = np.array([class_labels[i - 1]] * len(embeddings))  
    raw_data.append(embeddings)
    raw_names.append(names)
    raw_labels.append(labels)
    class_sizes.append(len(embeddings))
    print(f"类别 {i}: 原始样本数 = {len(embeddings)}")

print("\n原始样本分布:", class_sizes)


# 2. 对多数类进行 ENN 下采样（>1275的类别）

def enn_downsample(data, labels, target_size):

    nn = NearestNeighbors(n_neighbors=3)
    nn.fit(data)

    misclassified = []
    for i, sample in enumerate(data):
        neighbors = nn.kneighbors([sample], return_distance=False)[0]
        neighbor_labels = labels[neighbors]
        if not np.array_equal(labels[i], np.mean(neighbor_labels, axis=0).round()):
            misclassified.append(i)

    cleaned_data = np.delete(data, misclassified, axis=0)
    cleaned_labels = np.delete(labels, misclassified, axis=0)


    if len(cleaned_data) > target_size:
        indices = np.random.choice(len(cleaned_data), target_size, replace=False)
        cleaned_data = cleaned_data[indices]
        cleaned_labels = cleaned_labels[indices]
        selected_indices = indices 
    else:
        selected_indices = np.arange(len(cleaned_data))  

    return cleaned_data, cleaned_labels, selected_indices

print("\n步骤2: 对多数类进行 ENN 下采样...")
downsampled_data = []  
downsampled_names = []  
downsampled_labels = []  

for target_class in range(num_classes):
    embeddings = raw_data[target_class]
    names = raw_names[target_class]
    labels = raw_labels[target_class]
    current_size = len(embeddings)

    if current_size > average_size:
        # 应用 ENN 下采样
        downsampled_embeddings, downsampled_labels_class, selected_indices = enn_downsample(
            embeddings, labels, average_size
        )
        downsampled_names_class = names[selected_indices]  # 使用下采样后的索引提取名称

        # 存储下采样后的数据
        downsampled_data.append(downsampled_embeddings)
        downsampled_names.append(downsampled_names_class)
        downsampled_labels.append(downsampled_labels_class)
    else:
        downsampled_data.append(embeddings)
        downsampled_names.append(names)
        downsampled_labels.append(labels)

    print(f"类别 {target_class + 1}: 下采样后样本数 = {len(downsampled_data[target_class])}")

#3.对少数类样本进行上采样


def adasyn_multilabel(data, labels, target_size, n_neighbors=5, beta=1.0, random_state=None):
    np.random.seed(random_state)
    n_samples, n_labels = labels.shape

    resampled_data = data.copy()
    resampled_labels = labels.copy()

    for label_idx in range(n_labels):
        minority_indices = np.where(labels[:, label_idx] == 1)[0]
        majority_indices = np.where(labels[:, label_idx] == 0)[0]

        if len(minority_indices) == 0:
            print(f"警告: 标签 {label_idx} 的少数类样本数为 0，跳过该标签的样本生成。")
            continue  

        minority_data = data[minority_indices]
        majority_data = data[majority_indices]

        n_minority = len(minority_data)
        n_majority = len(majority_data)

        
        G = max(1, int((n_majority - n_minority) * beta))

        if G <= 0:
            continue  

       
        nn = NearestNeighbors(n_neighbors=n_neighbors)
        nn.fit(data)
        neighbors = nn.kneighbors(minority_data, return_distance=False)

        distribution_ratio = np.zeros(n_minority)
        for i in range(n_minority):
            num_majority_neighbors = sum(labels[neighbors[i][1:], label_idx] == 0)
            distribution_ratio[i] = num_majority_neighbors / n_neighbors

       
        if np.sum(distribution_ratio) == 0:
            distribution_ratio = np.ones(n_minority) / n_minority  
        else:
            distribution_ratio /= np.sum(distribution_ratio)

      
        synthetic_samples = []
        synthetic_labels = []
        for i in range(n_minority):
            num_synthetic_samples = max(1, int(G * (distribution_ratio[i] if not np.isnan(distribution_ratio[i]) else 0)))
            for _ in range(num_synthetic_samples):
                neighbor_index = np.random.choice(neighbors[i][1:])
                diff = data[neighbor_index] - minority_data[i]
                synthetic_sample = minority_data[i] + np.random.rand() * diff

                
                noise = np.random.normal(0, 0.05, synthetic_sample.shape)
                synthetic_sample += noise

                synthetic_samples.append(synthetic_sample)

                
                synthetic_label = labels[minority_indices[i]].copy()
                synthetic_labels.append(synthetic_label)

        if len(synthetic_samples) > 0:
            synthetic_samples = np.array(synthetic_samples)
            synthetic_labels = np.array(synthetic_labels)

           
            resampled_data = np.vstack([resampled_data, synthetic_samples])
            resampled_labels = np.vstack([resampled_labels, synthetic_labels])

   
    while len(resampled_data) < target_size:
        num_additional_samples = target_size - len(resampled_data)
        minority_indices = np.where(labels[:, label_idx] == 1)[0]
        minority_data = data[minority_indices]

        if len(minority_data) == 0:
            print(f"警告: 标签 {label_idx} 的少数类样本数为 0，无法生成额外样本。")
            break  

        for _ in range(num_additional_samples):
            sample_indices = np.random.choice(len(minority_data), 2, replace=True)
            new_sample = (minority_data[sample_indices[0]] + minority_data[sample_indices[1]]) / 2
            new_label = labels[minority_indices[sample_indices[0]]].copy()

           
            noise = np.random.normal(0, 0.05, new_sample.shape)
            new_sample += noise

            resampled_data = np.vstack([resampled_data, [new_sample]])
            resampled_labels = np.vstack([resampled_labels, [new_label]])

   
    if len(resampled_data) > target_size:
        indices = np.random.choice(len(resampled_data), target_size, replace=False)
        resampled_data = resampled_data[indices]
        resampled_labels = resampled_labels[indices]

    return resampled_data, resampled_labels


def check_and_fill_samples(data, labels, target_size):
    
    current_size = len(data)
    if current_size < target_size:
        num_additional_samples = target_size - current_size
        minority_indices = np.where(labels[:, 0] == 1)[0]  # 假设第一个标签是少数类
        minority_data = data[minority_indices]

        if len(minority_data) == 0:
            print("警告: 少数类样本数为 0，无法生成额外样本。")
            return data, labels

       
        for _ in range(num_additional_samples):
            sample_index = np.random.choice(len(minority_data))
            new_sample = minority_data[sample_index]
            new_label = labels[minority_indices[sample_index]]

            
            noise = np.random.normal(0, 0.1, new_sample.shape)
            new_sample += noise

            data = np.vstack([data, [new_sample]])
            labels = np.vstack([labels, [new_label]])

    return data, labels


print("\n步骤3: 对少数类进行多标签 ADASYN 上采样...")
final_data = []  
final_names = []  
final_labels = []  

for target_class in range(num_classes):
    current_data = downsampled_data[target_class]
    current_names = downsampled_names[target_class]
    current_labels = downsampled_labels[target_class]
    current_size = len(current_data)

    if current_size < average_size:
      
        augmented_data, augmented_labels = adasyn_multilabel(
            current_data, current_labels, average_size, n_neighbors=10, beta=1.0
        )
       
        augmented_data, augmented_labels = check_and_fill_samples(augmented_data, augmented_labels, average_size)
        final_data.append(augmented_data)
        final_names.append(current_names)  
        final_labels.append(augmented_labels)
    else:
        final_data.append(current_data)
        final_names.append(current_names)
        final_labels.append(current_labels)

    print(f"类别 {target_class + 1}: 最终样本数 = {len(final_data[target_class])}")


# 4. 对数据进行正则化

print("\n步骤4: 对数据进行正则化...")
scaler = StandardScaler()  
for i in range(num_classes):
    final_data[i] = scaler.fit_transform(final_data[i])  


# 5. 验证并保存处理后的数据

print("\n步骤5: 验证并保存数据...")
for i in range(num_classes):
    assert len(final_data[i]) == average_size, f"类别 {i + 1} 样本数不符!"
    output_path = os.path.join(output_dir, f"class_{i + 1}.npz")
    np.savez(output_path, names=final_names[i], embeddings=final_data[i], labels=final_labels[i])

print("\n处理完成! 所有类别样本数均为1275.")
