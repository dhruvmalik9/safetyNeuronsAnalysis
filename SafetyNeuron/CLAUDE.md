# SafetyNeuron Project

This is a research project for finding safety neurons in large language models. The project implements Generation-Time Activation Contrasting and Dynamic Activation Patching techniques.

## Project Structure

- `src/` - Main source code directory
- `scripts/` - Shell scripts for data preparation, training, and evaluation
- `configs/` - DeepSpeed configuration files
- `requirements.txt` - Python dependencies

## Key Components

### Models (`src/models/`)
- `HookedModelBase.py` - Base class inheriting from TransformerLens and HuggingFace transformers
- `HookedLlama.py`, `HookedGemma.py`, `HookedMistral.py` - Model-specific implementations

### Core Functionality (`src/`)
- `activation_processor.py` - Generation-Time Activation Contrasting implementation
- `change_scores.py` - Computing change scores and neuron ranks
- `neuron_activation.py` - Creating training datasets for LLM safeguard
- `predict_before_gen.py` - Evaluating safeguard performance

### Training (`src/training/`)
- `finetune.py` - Fine-tuning implementation
- `dpo.py` - Direct Preference Optimization
- `finetune_trainer.py` - Training utilities

### Evaluation (`src/eval/`)
- Multiple evaluation modules for different benchmarks (Arena, BBH, GSM, MMLU, etc.)

## Common Commands

### Data Preparation
```bash
bash scripts/data/prepare_train_data.sh
bash scripts/data/prepare_eval_data.sh
```

### Training
```bash
bash scripts/training/finetune_lora_with_accelerate.sh
bash scripts/training/dpo.sh
```

### Finding Safety Neurons
```bash
bash scripts/safety_neuron/get_change_scores.sh
```

### Evaluation
```bash
bash scripts/eval/arena.sh
bash scripts/eval/safety_eval.sh
```

## Important Notes

- The HookedModel class supports both `model.run_with_cache()` and `model.generate()` methods
- Dynamic Activation Patching is implemented by overwriting the `generate()` method
- Currently only greedy search decoding is implemented for Dynamic Activation Patching
- The project focuses on defensive security research for AI safety