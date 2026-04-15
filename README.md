# LLMjax: MiniGPT with JAX, Flax, and Gradio

## Overview
This repository implements a minimal GPT-like language model using JAX and Flax (nnx), with utilities for training, evaluation, and a Gradio-based demo for story generation. The project demonstrates data loading, model building, training, checkpointing, and interactive inference.

## File Structure
- `jaxllm.ipynb`, `jaxllm1.ipynb`, `jaxllm2.ipynb`: Notebooks for model development, training, and experimentation. Each notebook explores different aspects:
  - **jaxllm.ipynb**: Initial model prototyping, embedding, and transformer block implementation.
  - **jaxllm1.ipynb**: Data loading, tokenization, and dataset preparation.
  - **jaxllm2.ipynb**: Full training loop, checkpointing, and evaluation.
- `finalmini.ipynb`: Final notebook integrating model, training, and a Gradio demo for interactive story generation.
- `model.py`: Contains the MiniGPT model, embedding, and transformer block classes.
- `helper.py`: Utility functions for batching, training steps, and text generation.
- `dataset.py`: Dataset class for loading and processing stories.
- `test.py`: Simple tests and utility checks.
- `TinyStories-1000.txt`: Sample dataset of short stories.
- `small_checkpoint.orbax/`: Directory for model checkpoints.

## Libraries Used
- **jax**: Core numerical computation and automatic differentiation.
- **jax.numpy (jnp)**: NumPy-like API for JAX arrays.
- **flax.nnx**: Neural network layers and model definition.
- **optax**: Optimizer library for JAX (AdamW, learning rate schedules).
- **tiktoken**: Tokenizer compatible with GPT-2.
- **gradio**: Web UI for interactive model demos.
- **matplotlib**: Visualization (loss curves, etc.).
- **numpy**: General numerical utilities.
- **datasets**: (Optional) For loading external datasets.
- **orbax**: Checkpointing utilities.

### Key Parameters
- **MiniGPT model**: `vocab_size`, `maxlen`, `embed_dim`, `num_heads`, `feed_forward_dim`, `num_transformer_blocks`, `rngs`.
- **Training**: `batch_size`, `num_epochs`, learning rate schedule (warmup, cosine decay), optimizer (AdamW).
- **Gradio demo**: `Temperature` (controls randomness), `Max Tokens` (output length).

## Achievements
- Built a minimal GPT-like transformer from scratch.
- Trained on TinyStories dataset.
- Implemented checkpointing and evaluation.
- Provided an interactive Gradio demo for story generation.

## Usage
1. Run the notebooks in order for stepwise development and training.
2. Use `finalmini.ipynb` for the complete workflow and demo.

---

## .gitignore (updated)
```
venv/
__pycache__/
*.pyc
.ipynb_checkpoints/
small_checkpoint.orbax/
*.ckpt
*.log
.DS_Store
.env
```
