## **SlocPredDOMDF: Multi-label subcellular localization prediction system based on Nucleotide Transformer feature extraction combined with DEAP-Optimized MLP and DNN Fusion**

## Abstract

mRNA subcellular localization, as an important direction in molecular biology research, demonstrates its scientific value in three dimensions: First, it reveals the spatiotemporal specificity of gene expression regulation, providing molecular-level explanations for understanding fundamental life processes such as cell differentiation and embryonic development. Second, this research elucidates the pathogenic mechanisms of numerous major diseases (such as malignant tumors and neurodegenerative diseases), more crucially, it opens innovative pathways for developing novel nucleic acid therapeutics and precision diagnosis and treatment strategies.

Currently, this field faces three major technical bottlenecks: First, the extraction of sequence features by traditional algorithms is inadequate. Second, models exhibit limited generalization in multi-label prediction scenarios; Third, severe sample class imbalance significantly constrains model performance. To address these challenges, this study innovatively developed the SlocPredDOMDF prediction system. By leveraging Nucleotide Transformer (NT) for deep feature extraction and integrating a novel dual-stage sampling mechanism with the multi-label multi-layer perceptron(MLP) with deep neural network(DNN) classifier ensemble learning architecture called DOMDF (DEAP-Optimized MLP and DNN Fusion), the system achieves precise prediction of mRNA localization across multiple subcellular compartments. Specifically, the synergistic combination of ADASYN oversampling and ENN undersampling effectively balanced the data distribution, while the deeply optimized MLP and DNN fusion architecture significantly enhanced the model's prediction performance. Experimental validation demonstrates that the SlocPredDOMDF model exhibits excellent performance in both five-fold cross-validation and independent testing, with its innovative algorithm design providing a breakthrough solution for multi-label mRNA subcellular localization research.

Notably, this study is the first to introduce DeepLift (Deep Learning Important FeaTures) deep feature attribution technology, enabling the transformation of model decision logic into specific K-mer sequence patterns. Systematic analysis reveals that the model not only leverages the synergistic effects of multi-dimensional features but also precisely captures key sequence fragments with biological significance. It intuitively illuminates the sequence coding rules driving mRNA localization, providing a novel research perspective for elucidating localization mechanisms from a computational standpoint. Meanwhile, the related code and datasets for this study can be obtained at the following locations: [https://github.com/*******.](https://github.com/*******.)

## Keywords

Nucleotide Transformer; Multi-label Multi-layer Perceptron; Deep Neural Network Classifier; Dual-stage Sampling Mechanism; DeepLift Feature Attribution


## Run Code

### Environment Requirements

Please ensure that Python 3.8 or higher is installed. Install all required dependency packages:

**Bash**

```
pip install -r requirements.txt
```

 **Key Dependencies** :

* `numpy`: Numerical computing
* `scikit-learn`: Machine learning tools
* `tensorflow>=2.13.0`: Deep learning framework
* `keras>=2.13.0`: High-level neural network API
* `transformers>=4.40.0`: Hugging Face Transformers library (for Nucleotide Transformer)
* `torch>=2.1.0`: PyTorch deep learning framework
* `deap`: Genetic algorithm optimization library
* `matplotlib`, `seaborn`: Data visualization
* `pandas`: Data processing
* `tqdm`: Progress bar display
* `joblib`: Model serialization
* `deeplift`: DeepLift interpretability analysis (optional)
* `flask>=2.3.0`: Web application framework (for PredictApp.py)

### Data Preparation

 **Important Notes** :

* `NT_traindata/`: Stores feature-extracted training data (`.npz` format, containing embeddings and names).
* `NT_testdata/`: Stores feature-extracted test data (`.npz` format, containing embeddings and names).
* The data in these directories consists of feature vectors extracted from raw FASTA files via `FeatureExtraction.py`.

 **Data Flow** :

1. Raw FASTA format training data → `Original_dataset/` directory.
2. Raw FASTA format test data → `Original_testdata/` directory.
3. Run feature extraction → Generates `NT_traindata/` and `NT_testdata/` directories (feature-extracted data).

### Step 1: Feature Extraction

 **If you do not have the feature-extracted data yet, you need to run this step first** :

Use the Nucleotide Transformer model to extract feature vectors from raw sequences:

**Bash**

```
python FeatureExtraction.py
```

This script will:

* Read FASTA format training files from `your training data folder` and generate `NT_traindata/` (or customized name) containing feature-extracted training/test data.
* Use Nucleotide Transformer (500m-human-ref) to extract sequence features.
* Generate one `.npz` file per class (e.g., `class_1.npz`, `class_2.npz`, etc.), containing:
  * `names`: List of sequence names
  * `embeddings`: Feature vector array (100 dimensions)

**Configuration Parameters** (Modify in `FeatureExtraction.py`):

* `input_folder`: Input folder path (containing FASTA files)
* `output_folder`: Output folder path (to save feature vectors)
* `max_length`: Maximum sequence length (default: 1000)
* `output_dim`: Feature vector dimension (default: 100)

 **Note** : If the `NT_traindata/` and `NT_testdata/` directories already exist and contain feature-extracted data, you can skip this step and proceed directly to reproducing the project.

 **Cross-validation Random Seed** : 123

### Step 2: Data Sampling (Optional)

If you need to perform balanced sampling on the data:

**Bash**

```
python SamplingMethod.py
```

This script will:

* Read feature-extracted data (`.npz` files) from `NT_traindata/`.
* Use ENN (Edited Nearest Neighbors) undersampling for majority classes.
* Use Multi-label ADASYN oversampling for minority classes.
* Balance the sample count of all classes to a target number (default: 1275).
* Save the sampled data to the `NT_aftersampling_data/` directory.

 **Configuration Parameters** :

* `num_classes`: Total number of classes (default: 18)
* `average_size`: Target sample quantity (default: 1275)
* `input_dir`: Input directory
* `output_dir`: Output directory

### Step 3: Model Training

Train the final model using ensemble learning methods and the DEAP genetic algorithm:

**Bash**

```
python FinalModelSave.py
```

This script will:

1. Load feature data.
2. Perform 5-fold cross-validation, using the DEAP genetic algorithm to optimize fusion weights for MLPC and Keras models.
3. Train the final model using all data and the optimal weights.
4. Save the model to the `Trained_Models/Final_MLPC_Keras_DEAP_Model/` directory.

 **Model Parameters** :

* `num_classes`: Number of classes (18)
* `SEED`: Random seed (42)
* `POPULATION_SIZE`: DEAP genetic algorithm population size (50)
* `GENERATIONS`: DEAP genetic algorithm iterations (100)
* `MUTATION_RATE`: Mutation rate (0.1)
* `CROSSOVER_RATE`: Crossover rate (0.8)

 **Cross-validation Random Seed** : 42

### Step 4: Model Testing

Test the trained model:

**Bash**

```
python FinalModelTest.py
```

This script will:

* Load feature-extracted test data (`.npz` files) from `NT_testdata/`.
* Load the trained model and optimal weights.
* Use the ensemble model to make predictions and calculate various evaluation metrics.
* Save prediction results to the `Final_Model_Results/` directory.

 **Evaluation Metrics** :

* MR1-MR9: Multi-label retrieval metrics
* Absolute False: Absolute false rate
* Absolute True: Absolute true rate
* Accuracy: Jaccard accuracy
* Aiming: Aiming rate
* Coverage: Coverage rate

### Step 5: Web Application Interface (Optional)

Provide a user-friendly prediction interface using a Flask Web application:

**Bash**

```
python PredictApp.py
```

 **Function of PredictApp.py** :

* Provides a Web-based user interface for users to perform sequence predictions.
* Supports inputting or uploading FASTA format sequence files via the browser.
* Automatically performs feature extraction (using Nucleotide Transformer) and model prediction.
* Displays prediction results, including probabilities for each label and the best predicted class.
* Supports multi-sequence batch prediction.

 **Instructions** :

1. Run `python PredictApp.py` to start the Web server.
2. Visit the displayed address in your browser (Default: [http://127.0.0.1:5000](http://127.0.0.1:5000)).
3. Input or upload FASTA format sequences on the webpage.
4. View prediction results, including:
   * Predicted probability for each label
   * Best predicted class index and confidence
   * Model information and cross-validation metrics

 **Environment Variables** :

* `PORT`: Specify port number (default: 5000)
* `FLASK_DEBUG`: Enable/disable debug mode (default: True)

 **Notes** :

* Loading the model automatically upon first use may take some time.
* Ensure the model has been trained (Run Step 3 and Step 4).
* Ensure the Nucleotide Transformer model has been downloaded.

### Step 6: Interpretability Analysis (Optional)

#### 6.1 DeepLift Attribution Analysis

Use the DeepLift method to analyze the basis of the model's predictions:

**Bash**

```
python ExplainationAnalysisCode/DeepLiftExplainabilityAnalysis_NT.py
```

This script will:

* Perform DeepLift attribution analysis on the Keras neural network model.
* Map attribution scores back to original sequence positions.
* Generate instance-level and global-level visualizations.
* Save analysis results to the `DeepLift_Results_NT/` directory.

 **Output Files** :

* `deeplift_explanation_sample_*.png`: Sample-level attribution visualization
* `deeplift_sequence_explanation_sample_*.png`: Sequence-level attribution visualization
* `deeplift_global_importance.png`: Global feature importance visualization
* `global_feature_importance.npy`: Global feature importance data
* `feature_importance_std.npy`: Feature importance standard deviation
* `deeplift_nt_analysis_summary.json`: Analysis results summary

#### 6.2 Sequence Backtrace Analysis

Map model attention back to the original sequence:

**Bash**

```
python ExplainationAnalysisCode/Explain_Sequence_Backtrace_NT.py
```

#### 6.3 Motif Discovery

Discover important sequence patterns from attribution scores:

**Bash**

```
python ExplainationAnalysisCode/Explain_Motif_Discovery_NT.py
```

#### 6.4 Positive Sample Analysis

Analyze the characteristics of positive samples:

**Bash**

```
python ExplainationAnalysisCode/Analyze_ST_Positive_NT.py
```

## Model Architecture

### Feature Extraction Layer

* **Model** : Nucleotide Transformer (500m-human-ref)
* **Input** : FASTA format nucleotide sequences
* **Output** : 100-dimensional feature vectors

### Classification Layer

* **Model 1** : MLPClassifier (OneVsRest)
* Hidden Layer: (100,)
* Activation Function: ReLU
* Optimizer: Adam
* **Model 2** : Keras Neural Network
* Layer Structure: 512 -> 256 -> 128 -> 9
* Activation Function: ReLU (Hidden layers) + Sigmoid (Output layer)
* Dropout: 0.5
* Optimizer: Adam (learning_rate=0.001)

### Ensemble Strategy

* **Method** : Weighted Fusion
* **Weight Optimization** : DEAP Genetic Algorithm
* **Optimization Objective** : Minimize Cross-Entropy Loss

## Dataset

* **Number of Classes** : 18
* **Number of Labels** : 9 (Multi-label classification, each sample may have multiple labels)
* **Raw Data Format** : FASTA format text files (`.txt`)
* **Feature-Extracted Format** : NumPy compressed format (`.npz`), each file contains:
* `names`: Sequence name array
* `embeddings`: Feature vector array (Shape: [Number of samples, Feature dimension])
* `labels`: Multi-label array (if included)

 **Data Directory Explanation** :

* `Original_testdata/`: Test data for interpretability analysis and final model testing (FASTA format).
* `NT_traindata/`: **Feature-extracted training data** (`.npz` format, generated by `FeatureExtraction.py`).
* `NT_testdata/`: **Feature-extracted test data** (`.npz` format, generated by `FeatureExtraction.py`).
* `NT_aftersampling_data/`: Sample-balanced training data (`.npz` format, generated by `SamplingMethod.py`).

## Result Files

### Training Results

* `Trained_Models/Final_MLPC_Keras_DEAP_Model/`
  * `final_mlpc_model.pkl`: Final MLPC model
  * `final_keras_model.h5`: Final Keras model
  * `final_scaler.pkl`: Data scaler
  * `optimal_weights.npy`: Optimal fusion weights
  * `all_fold_weights.npy`: Weights for all folds
  * `cv_metrics.json`: Cross-validation metrics
  * `model_info.json`: Model information

### Test Results

* `Final_Model_Results/` (or `Final_Model_Results5/`)
  * `final_predictions.npy`: Final predicted labels
  * `ensemble_probabilities.npy`: Ensemble model probabilities
  * `mlpc_probabilities.npy`: MLPC model probabilities
  * `keras_probabilities.npy`: Keras model probabilities
  * `final_test_results.json`: Test results summary
  * `sample_predictions.csv`: Detailed sample predictions (contains mapping of sample names to results)

### Interpretability Analysis Results

* `DeepLift_Results_NT/`
  * Various visualization images
  * Feature importance analysis files
  * Motif analysis results

## Notes

1. **Model Preparation** : Ensure the Nucleotide Transformer model is downloaded to the `NTransformermodels/nucleotide-transformer-500m-human-ref/` directory. If not, please download it from this link: "[https://huggingface.co/InstaDeepAI/nucleotide-transformer-500m-human-ref](https://huggingface.co/InstaDeepAI/nucleotide-transformer-500m-human-ref)".
2. **Data Format** :

* Files in `NT_traindata/` and `NT_testdata/` directories must be in feature-extracted `.npz` format.
* File naming format: `class_1.npz`, `class_2.npz`, ..., `class_18.npz`.
* Each `.npz` file must contain `names` and `embeddings` fields.

1. **Feature Extraction** :

* If you are using already extracted feature data, you can skip Step 1 (Feature Extraction).
* If you need to re-extract features, ensure raw FASTA files are in `Original_dataset/` and `Original_testdata/` directories.

1. **Reproducibility** : Random seeds during training and testing are fixed (SEED=42) to ensure results are reproducible.
2. **Dependency Installation** :

* Basic functions: Install all packages in `requirements.txt`.
* Interpretability analysis: Requires additional installation of the `deeplift` library (included in requirements.txt).

1. **Data Sampling** :

* If using `NT_aftersampling_data/` for training, you need to run `SamplingMethod.py` first.
* If using raw `NT_traindata/` for training, you can skip Step 2 (Data Sampling).

1. **Memory Requirements** : Feature extraction and model training may require significant memory; at least 8GB RAM is recommended.

## License

[License Information]
