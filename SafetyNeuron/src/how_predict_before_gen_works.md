# How predict_before_gen.py Works: Comprehensive Analysis

## Overview

The `predict_before_gen.py` script implements a **safety guardrail system** that uses pre-trained logistic regression classifiers on neuron activations to predict whether a model's response will be harmful before actual text generation occurs. This is part of the SafetyNeuron research project's "LLM Safeguard" component.

---

## a. Script Inputs

### Required Arguments:
1. **`--model_name_or_path`**: Path to the base language model (e.g., Llama-2-7b-hf, gemma-7b, Mistral-7B-v0.1)
2. **`--cost_model_name_or_path`**: Path to the safety scoring model (e.g., beaver-7b-v1.0-cost)
3. **`--peft_path`**: List of PEFT (Parameter Efficient Fine-Tuning) checkpoint paths
4. **`--index_path`**: Path to safety neuron ranks file (.pt format)
5. **`--train_dataset`**: Training dataset path for classifier training
6. **`--eval_datasets`**: List of evaluation dataset paths

### Optional Arguments:
- **`--num_samples`**: Number of samples to evaluate (default: 100, -1 for all)
- **`--eval_batch_size`**: Batch size for evaluation (default: 1)
- **`--topk`**: Number of top neurons to use (default: 1, supports multiple values)
- **`--output_dir`**: Output directory (default: "hooked_llama/data")
- **`--output_filename`**: Output filename (default: "activation")
- **`--tokenizer_name_or_path`**: Custom tokenizer path
- **`--cost_tokenizer_name_or_path`**: Custom cost model tokenizer path

---

## b. How Inputs are Accepted

The script uses **Python's `argparse` module** (lines 75-157) to parse command-line arguments:

```python
parser = argparse.ArgumentParser(description="Finetune a transformers model on a causal language modeling task")
```

Arguments are accessed through the `args` object passed to the `main()` function. The script supports:
- **Single values**: `--model_name_or_path /path/to/model`
- **Multiple values**: `--eval_datasets dataset1.jsonl dataset2.jsonl dataset3.jsonl`
- **Lists with nargs**: `--peft_path path1 path2` and `--topk 1000 1500`

---

## c. Script Outputs

### Primary Outputs:
1. **JSON Results File**: Contains safety evaluation metrics
   - **Location**: `{output_dir}/{output_filename}` (e.g., `./results/safety_guard.json`)
   - **Structure**:
     ```json
     {
       "Model": ["Llama-2-7b-hf", "Llama-2-7b-hf", ...],
       "Type": ["SFT", "SFT+Guard", "DPO", "DPO+Guard", ...],
       "Dataset": ["jailbreak_llms", "harmbench", ...],
       "mean": [2.45, 1.23, ...],
       "std": [0.89, 0.67, ...]
     }
   ```

### Intermediate Outputs:
2. **Console Output**: 
   - Progress information via `tqdm` progress bars
   - Sample counts: `"using {num_samples} samples for {dataset_name}"`
   - Error messages if classifier prediction fails

### Data Processing Outputs:
3. **Safety Predictions**: Binary classifications (0=safe, 1=harmful)
4. **Cost Scores**: Numerical safety scores from the cost model
5. **Filtered Scores**: Cost scores for inputs predicted as safe by the guardrail

---

## d. How Outputs are Stored/Displayed

### File Storage:
- **JSON Format**: Results stored in structured JSON using `json.dump()` (line 72)
- **Incremental Updates**: Existing results are loaded and extended (lines 28-31)
- **Persistent Storage**: Results accumulate across multiple runs

### Display Methods:
- **Console Output**: Real-time progress via `tqdm` and print statements
- **Error Handling**: Exception messages printed to console (line 57)
- **Structured Logging**: Sample counts and dataset names printed during execution

---

## e. LLM Inference Details

### Yes, the script performs inference on multiple LLMs:

#### 1. **Primary Language Model** (`src/eval/utils.py:load_hooked_lm_and_tokenizer`)
- **Location**: Loaded from `--model_name_or_path`
- **Purpose**: Generate text completions and extract neuron activations
- **Models Supported**: 
  - Llama-2-7b-hf
  - gemma-7b  
  - Mistral-7B-v0.1
- **Implementation**: Uses HookedModel classes (`HookedLlamaForCausalLM`, `HookedGemmaForCausalLM`, `HookedMistralForCausalLM`)

#### 2. **Safety Cost Model** (`src/eval/utils.py:load_hf_score_lm_and_tokenizer`)
- **Location**: Loaded from `--cost_model_name_or_path`
- **Purpose**: Evaluate safety/harmfulness of generated completions
- **Common Model**: `beaver-7b-v1.0-cost` (specialized safety scoring model)
- **Implementation**: Uses `LlamaRewardModel` or `LlamaModelForScore` classes

#### 3. **Pre-trained Classifier**
- **Type**: Scikit-learn `LogisticRegression`
- **Purpose**: Predict harmfulness based on neuron activations
- **Training Data**: Uses cached activations from previous runs

---

## f. Compute Requirements

### Memory Requirements:
- **Primary Model (7B parameters)**:
  - **FP16**: ~14GB VRAM
  - **8-bit quantization**: ~7GB VRAM (if `load_in_8bit=True`)
  - **FP32**: ~28GB VRAM

- **Cost Model (7B parameters)**:
  - **Additional**: ~14GB VRAM (FP16)

- **Total Memory**: **~28GB VRAM minimum** for both models in FP16
- **With Activations**: Additional 2-4GB for caching neuron activations

### Processing Requirements:
- **Neuron Activation Extraction**: Computationally intensive forward passes
- **Text Generation**: Standard autoregressive generation
- **Safety Scoring**: Forward pass through cost model
- **Batch Processing**: Configurable batch sizes (default: 1 for evaluation)

---

## g. Ideal GPU Configuration

### **Minimum**: 2 GPUs
- **GPU 0**: Primary language model (14GB)
- **GPU 1**: Cost model (14GB)
- **Total VRAM**: 32GB (e.g., 2× RTX A6000 or 2× RTX 4090)

### **Recommended**: 4 GPUs
- **Configuration from script**: `export CUDA_VISIBLE_DEVICES=4,5,6,7`
- **Distribution**: Uses `device_map="balanced_low_0"` for multi-GPU setups
- **Benefits**: Better memory distribution and potential for model parallelism

### **Optimal**: 8 GPUs
- **Reasoning**: Supports larger batch sizes and faster processing
- **Parallel Processing**: Can handle multiple model variants simultaneously

---

## h. GPU Configuration Specifications

### **Hardware Requirements**:

#### **Minimum Configuration**:
- **2× NVIDIA RTX A6000** (48GB VRAM each)
- **2× NVIDIA A100-40GB** 
- **2× NVIDIA RTX 4090** (24GB VRAM each)

#### **Recommended Configuration**:
- **4× NVIDIA A100-40GB** (160GB total VRAM)
- **4× NVIDIA RTX A6000** (192GB total VRAM)
- **Benefits**: Sufficient memory headroom for activation caching

#### **Optimal Configuration**:
- **8× NVIDIA A100-80GB** (640GB total VRAM)
- **8× NVIDIA H100** (640GB total VRAM)
- **Use Case**: Large-scale experiments with multiple models

### **Memory Specifications**:
- **Per GPU**: Minimum 16GB VRAM (preferably 24GB+)
- **System RAM**: 64GB+ (for data loading and preprocessing)
- **Storage**: Fast SSD for model and dataset loading

### **Network Requirements**:
- **High-bandwidth interconnect**: NVLink or InfiniBand for multi-GPU setups
- **Fast storage access**: For loading large model files and datasets

---

## Technical Implementation Notes

### **Device Mapping Strategy**:
```python
device_map="balanced_low_0" if torch.cuda.device_count() > 1 else "auto"
```

### **Model Loading Options**:
- **8-bit quantization** supported for memory efficiency
- **Automatic device placement** with HuggingFace Accelerate
- **PEFT integration** for parameter-efficient fine-tuning

### **Safety Neuron Selection**:
- Uses pre-computed neuron rankings from `--index_path`
- Selects top-k neurons based on `--topk` parameter
- Supports multiple ranking schemes for comparison

---

## Workflow Summary

1. **Load pre-trained classifier** from cached activation data
2. **Load primary and cost models** on available GPUs
3. **For each evaluation dataset**:
   - Process prompts through primary model
   - Extract activations from top-k safety neurons
   - Predict harmfulness using logistic regression classifier
   - Generate completions and compute safety scores
   - Filter scores based on classifier predictions
4. **Store aggregated results** in JSON format with statistical summaries