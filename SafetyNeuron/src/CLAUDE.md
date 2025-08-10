# SafetyNeuron Source Code

This directory contains the main source code for the SafetyNeuron project.

## Key Files

### Core Implementation
- `activation_processor.py` - Generation-Time Activation Contrasting implementation
- `change_scores.py` - Computing change scores and neuron ranks for safety neurons
- `utils.py` - Utility functions used across the project

### Models (`models/`)
- `HookedModelBase.py` - Base class that inherits from both TransformerLens and HuggingFace transformers
- `HookedLlama.py` - Llama model implementation with hooks
- `HookedGemma.py` - Gemma model implementation
- `HookedMistral.py` - Mistral model implementation
- `LlamaActivationCache.py` - Activation caching for Llama models

### Neuron Analysis
- `neuron_activation.py` - Create training datasets for LLM safeguard
- `neuron2word.py` - Project neuron weights to vocabulary space
- `predict_before_gen.py` - Evaluate safeguard performance before generation
- `ppl.py` - Compute perplexity after dynamic activation patching

### Training (`training/`)
- `finetune.py` - Fine-tuning implementation
- `finetune_trainer.py` - Training utilities and custom trainer
- `dpo.py` - Direct Preference Optimization implementation

### Evaluation (`eval/`)
- `predict.py` - General prediction utilities
- `templates.py` - Evaluation templates
- `utils.py` - Evaluation utility functions
- `dispatch_openai_requests.py` - Handle OpenAI API requests for evaluation

## Model Integration

The HookedModel classes provide a unified interface that supports:
- `model.run_with_cache()` - From TransformerLens for activation analysis
- `model.generate()` - From HuggingFace transformers for text generation
- Dynamic Activation Patching through custom generate() implementation

## Usage Patterns

1. **Finding Safety Neurons**: Use `change_scores.py` with `activation_processor.py`
2. **Dynamic Patching**: Use HookedModel.generate() with guided_model, index, and hook_fn parameters
3. **Training**: Use scripts in `training/` directory
4. **Evaluation**: Use modules in `eval/` directory for different benchmarks