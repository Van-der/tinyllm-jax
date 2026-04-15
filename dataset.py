import jax
import jax.numpy as jnp
import grain.python as grain

import tiktoken
from pathlib import Path

from datasets import load_dataset



class StoryDataset:
    
    def __init__(self,stories,maxlen,tokenizer):
        self.stories=stories
        self.maxlen=maxlen
        self.tokenizer=tokenizer
        self.end_token=tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]

    def __len__(self):
        return len(self.stories)
    
    def __getitem__(self, idx):
        story = self.stories[idx]

        tokens = self.tokenizer.encode(
            story, allowed_special={'<|endoftext|>'}
        )

        # add end token
        tokens.append(self.end_token)

        # truncate
        if len(tokens) > self.maxlen:
            tokens = tokens[:self.maxlen]

        # pad
        pad_token = self.end_token
        tokens.extend([pad_token] * (self.maxlen - len(tokens)))

        # shift
        x = tokens[:-1]
        y = tokens[1:]

        return jnp.array(x), jnp.array(y)