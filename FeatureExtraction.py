import os
import re
import random
from transformers import AutoModel, AutoTokenizer
import torch
import numpy as np
from torch import nn
import time

# Fix random seed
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

    print(f"Found {len(files)} files, starting processing...")

   
    for idx, file in enumerate(files, 1):
        input_file = os.path.join(input_folder, file)
        output_file = os.path.join(output_folder, f'class_{idx}.npz')
        print(f"Processing file: {input_file}")

        sequences = read_fasta(input_file)
        print(f"Read {len(sequences)} sequences from {input_file}")

        features = []
        names = []
        for name, seq in sequences:
            try:
                embedding = get_nt_embeddings(seq)
                features.append(embedding)
                names.append(name)
            except Exception as e:
                print(f"Failed to process sequence {name}: {str(e)}")

        features_array = np.array(features)
        np.savez(output_file, names=names, embeddings=features_array)
        print(f"Reduced feature vectors saved to {output_file}")

    print(f"All files processed, time elapsed: {time.time() - start_time:.2f} seconds")


if __name__ == "__main__":
    input_folder = "Original_dataset"
    output_folder = "NT_traindata"
    process_files(input_folder, output_folder)

