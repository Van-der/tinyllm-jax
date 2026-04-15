import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
import optax


# ----------------------
# Batching
# ----------------------
def get_batch(dataset, batch_size):
    idxs = np.random.randint(0, len(dataset), size=batch_size)
    batch = [dataset[i] for i in idxs]

    x = jnp.stack([b[0] for b in batch])
    y = jnp.stack([b[1] for b in batch])

    return x, y


# ----------------------
# Loss
# ----------------------
def loss_fn(model, x, y):
    logits = model(x)

    loss = optax.softmax_cross_entropy_with_integer_labels(
        logits, y
    )

    return loss.mean()


# ----------------------
# Train step
# ----------------------
@jax.jit
def train_step(model, optimizer, opt_state, x, y):
    loss, grads = jax.value_and_grad(loss_fn)(model, x, y)

    updates, opt_state = optimizer.update(grads, opt_state)
    model = optax.apply_updates(model, updates)

    return model, opt_state, loss


# ----------------------
# Text generation
# ----------------------
def generate_text(model, tokenizer, prompt, max_new_tokens=50):
    tokens = tokenizer.encode(prompt)

    for _ in range(max_new_tokens):
        x = jnp.array(tokens)[None, :]  # batch dim

        logits = model(x)
        next_token_logits = logits[0, -1]

        next_token = int(jnp.argmax(next_token_logits))
        tokens.append(next_token)

    return tokenizer.decode(tokens)

import jax.nn as jnn
import jax.random as jr

def generate_story(model, tokenizer, prompt, max_new_tokens=50, temperature=1.0, key=jr.PRNGKey(0)):
    tokens = tokenizer.encode(prompt)

    for i in range(max_new_tokens):
        x = jnp.array(tokens)[None, :]

        logits = model(x)
        logits = logits[0, -1] / temperature

        probs = jnn.softmax(logits)

        key, subkey = jr.split(key)
        next_token = int(jr.choice(subkey, len(probs), p=probs))

        tokens.append(next_token)

    return tokenizer.decode(tokens)