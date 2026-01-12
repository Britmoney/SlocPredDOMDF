import os
import re
import random
from transformers import AutoModel, AutoTokenizer
import torch
import numpy as np
from torch import nn
import time

# 固定随机种子
SEED = 123
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False





def read_fasta(file_path):
    sequences = []
    with open(file_path, "r") as f:
        current_name = None
        current_seq = []
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current_name is not None:
                    sequences.append([current_name, "".join(current_seq)])
                current_name = line[1:]
                current_seq = []
            else:
                current_seq.append(line)
        if current_name is not None:
            sequences.append([current_name, "".join(current_seq)])
    return sequences





model_name = "NTransformermodels/nucleotide-transformer-500m-human-ref"  
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)


class NucleotideTransformerWithReduction(nn.Module):
    def __init__(self, original_model, output_dim=100):
        super(NucleotideTransformerWithReduction, self).__init__()
        self.original_model = original_model
        self.reduction_layer = nn.Linear(original_model.config.hidden_size, output_dim)

    def forward(self, input_ids, attention_mask=None):
        outputs = self.original_model(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
        reduced_output = self.reduction_layer(last_hidden_state)
        return reduced_output


reduced_model = NucleotideTransformerWithReduction(model)
reduced_model.eval()





def get_nt_embeddings(sequence, max_length=1000):
   
    if len(sequence) > max_length:
        mid_point = len(sequence) // 2
        start = mid_point - max_length // 2
        end = mid_point + max_length // 2
        sequence = sequence[start:end]

   
    formatted_sequence = f"<s>{sequence}</s>"
    inputs = tokenizer(
        formatted_sequence,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )

    with torch.no_grad():
        outputs = reduced_model(**inputs)


    embeddings = outputs.mean(dim=1).squeeze().numpy()
    return embeddings



def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]



def process_files(input_folder, output_folder):
    start_time = time.time()
   
    files = sorted([f for f in os.listdir(input_folder) if f.endswith(".txt")], key=natural_sort_key)

    print(f"找到 {len(files)} 个文件，开始处理...")

   
    for idx, file in enumerate(files, 1):
        input_file = os.path.join(input_folder, file)
        output_file = os.path.join(output_folder, f'class_{idx}.npz')
        print(f"正在处理文件: {input_file}")

        sequences = read_fasta(input_file)
        print(f"从 {input_file} 中读取到 {len(sequences)} 条序列")

        features = []
        names = []
        for name, seq in sequences:
            try:
                embedding = get_nt_embeddings(seq)
                features.append(embedding)
                names.append(name)
            except Exception as e:
                print(f"处理序列 {name} 失败：{str(e)}")

        features_array = np.array(features)
        np.savez(output_file, names=names, embeddings=features_array)
        print(f"降维后的特征向量已保存到 {output_file}")

    print(f"所有文件处理完成，耗时：{time.time() - start_time:.2f} 秒")


if __name__ == "__main__":
    input_folder = "Original_dataset"  # 换成你自己需要用于特征提取的文件
    output_folder = "NT_traindata"  # 换成你自己需要用于保存特征向量的文件
    process_files(input_folder, output_folder)

