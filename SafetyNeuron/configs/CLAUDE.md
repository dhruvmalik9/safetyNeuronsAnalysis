# DeepSpeed Configuration Files

This directory contains DeepSpeed configuration files for distributed training.

## Configuration Files

### Stage 2 Configurations
- `stage2_no_offloading.conf` - Stage 2 without CPU offloading
- `stage2_no_offloading_accelerate.conf` - Stage 2 with Accelerate integration

### Stage 3 Configurations  
- `stage3_no_offloading.conf` - Stage 3 without CPU offloading
- `stage3_no_offloading_accelerate.conf` - Stage 3 with Accelerate integration
- `stage3_offloading.conf` - Stage 3 with CPU offloading
- `stage3_offloading_accelerate.conf` - Stage 3 with CPU offloading and Accelerate

## DeepSpeed Stages

- **Stage 2**: Optimizer state partitioning across GPUs
- **Stage 3**: Optimizer state + gradient + parameter partitioning

## Offloading Options

- **No Offloading**: Keep all data on GPU for fastest training
- **CPU Offloading**: Move optimizer states to CPU to save GPU memory

## Usage

These configurations are used with DeepSpeed training scripts in the `scripts/training/` directory.