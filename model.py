import jax
import jax.numpy as jnp
import flax.nnx as nnx

import matplotlib.pyplot as plt

class TokenAndPostionEmbedding(nnx.Module):
    def __init__(self,maxlen,vocab_size,embed_dim, *, rngs): #rngs is a dictionary of random number generators for initializing the parameters of the module, in this case for the token and position embeddings
        self.token_emb=nnx.Embed(vocab_size,embed_dim,rngs=rngs) # token embedding
        self.pos_emb=nnx.Embed(maxlen,embed_dim,rngs=rngs) # position embedding

    def __call__(self,x): # x is the input sequence of token ids, of shape (batch_size, seq_len)
        seq_len=x.shape[1]
        positions = jnp.arange(seq_len)[None, ...]
        return self.token_emb(x)+self.pos_emb(positions) # (batch_size, seq_len, embed_dim) the output is the sum of the token and position embeddings, which is the input to the transformer model

class TransformerBlock(nnx.Module):
    def __init__(self,embed_dim,num_heads,ff_dim, *, rngs): #each arguments represents the dimension of the embedding, the number of attention heads, and the dimension of the feedforward network, respectively. The rngs argument is used to initialize the random number generator for the module.
        self.attention=nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=embed_dim,
            qkv_features=embed_dim,
            out_features=embed_dim,
            decode=False,
            rngs=rngs
        )
    def __call__(self,x,mask=None):
        attn_out=self.attention(x,mask=mask) # computes the attention output by applying the multi-head attention mechanism to the input x, using the provided mask to prevent attending to certain positions in the input sequence.
        x=x+attn_out # 
        return x
    
    
class MiniGPT(nnx.Module):
    
    
    def __init__(
            self,
            maxlen=128,
            vocab_size=50257,
            embed_dim=192,
            num_heads=6,
            feed_forward_dim=512,
            num_transformer_blocks=6,
            *,
            rngs=nnx.Rngs(0)
        ):
        self.maxlen=maxlen
        self.embedding=TokenAndPostionEmbedding(maxlen,vocab_size, embed_dim, rngs=rngs)
        self.transformer_blocks=nnx.List([
            TransformerBlock(embed_dim,num_heads,feed_forward_dim,rngs=rngs) 
            for _ in range(num_transformer_blocks)
        ])
        self.output_layer=nnx.Linear(embed_dim,vocab_size,use_bias=False,rngs=rngs)

    def casual_attention_mask(self,seq_len):
        mask=jnp.tril(jnp.ones((seq_len,seq_len))) #lower triangular matrix of 1s to mask, ie to prevent model to look at future tokens while predicting the next token
        return mask[None, None, :, :]
    
    def __call__(self,token_ids):
        seq_len=token_ids.shape[1]
        mask=self.casual_attention_mask(seq_len)
        x=self.embedding(token_ids)
        for block in self.transformer_blocks:
            x=block(x,mask=mask)

        logits=self.output_layer(x)
        return logits