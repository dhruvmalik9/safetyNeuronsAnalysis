# SafetyNeuron Scripts

This directory contains shell scripts for various operations in the SafetyNeuron project.

## Directory Structure

### Data Preparation (`data/`)
- `prepare_train_data.sh` - Prepare training datasets
- `prepare_eval_data.sh` - Prepare evaluation datasets
- `prepare_test_data.py` - Python script for test data preparation
- `reformat_datasets.py` - Convert datasets to unified format
- `split_sharegpt_conversations.py` - Split ShareGPT conversation data
- `instruction_encode_templates.py` - Templates for instruction encoding

### Training (`training/`)
- `finetune_lora_with_accelerate.sh` - Fine-tune models with LoRA using Accelerate
- `dpo.sh` - Direct Preference Optimization training

### Safety Neuron Analysis (`safety_neuron/`)
- `get_change_scores.sh` - Compute and save change scores and neuron ranks
- `get_change_scores_different_methods.sh` - Compare different methods
- `get_change_scores_on_different_datasets.sh` - Test on various datasets
- `get_change_scores_on_different_models.sh` - Test on different models
- `neuron2word.sh` - Project neuron weights to vocabulary
- `ppl.sh` - Compute perplexity after patching
- `predict_before_gen.sh` - Evaluate safeguard before generation
- `activation_classification.ipynb` - Jupyter notebook for activation analysis
- `cost_statistics.ipynb` - Cost analysis notebook
- `plot.ipynb` - Visualization notebook

### Evaluation (`eval/`)
- `arena.sh` - Arena benchmark evaluation
- `safety_eval.sh` - Safety evaluation
- `mmlu.sh` - MMLU benchmark
- `gsm.sh` - GSM8K benchmark
- `bbh.sh` - Big Bench Hard
- `codex_humaneval.sh` - Code generation evaluation
- `trutufulqa.sh` - TruthfulQA evaluation
- `gpt4_judge.sh` - GPT-4 based evaluation
- `alignment_tax.sh` - Alignment tax analysis
- `different_*.sh` - Various comparative studies

## Key Arguments

### Change Scores (`get_change_scores.sh`)
- `--first_peft_path` - First model checkpoint directory
- `--second_peft_path` - Second model checkpoint directory  
- `--token_type` - Token position to compare (full prompt/last token/completion)

### Evaluation (`arena.sh`)
- `--guided_generation` - Enable dynamic activation patching
- `--cost_model_name_or_path` - Safety evaluation model
- `--topk_ablate` - Number of neurons to intervene
- `--red_peft_path` - Model being patched
- `--blue_peft_path` - Model used for patching
- `--index_path` - Safety neurons index file

## Usage Flow

1. Data preparation → Training → Finding safety neurons → Evaluation
2. Use notebooks in `safety_neuron/` for analysis and visualization