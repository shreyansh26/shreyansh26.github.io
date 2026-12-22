---
layout: post
title: "Implementing Speculative Decoding with CUDA Graphs"
date: 2026-12-22
author: "Shreyansh Singh"
description: "A walkthrough of speculative sampling in PyTorch, keeping two KV caches in sync and measuring how much CUDA Graphs help on an H100."
thumbnail: /assets/img/posts_images/speculative_decoding/cache.svg
tags: llms gpu mlsys
categories: ["LLMs", "MLSys"]
giscus_comments: true
related_posts: false
permalink: "post/2026-12-22_speculative-decoding-cuda-graphs/"
featured: false
toc:
  sidebar: left
pretty_table: true
_styles: |
  .post-content h2 { padding-top: 0; }
  #markdown-content > table, .post-content .bootstrap-table { margin-bottom: 1.5em; }
---

*The source code for this post is available on [GitHub](https://github.com/shreyansh26/Speculative-Sampling).*

{% assign src = "https://github.com/shreyansh26/Speculative-Sampling/blob/6ecb4a52478c8be0b9a62f9a6b913e8232f254a5" %}

---

Let’s start with the naive implementation of speculative sampling. To generate 3 draft tokens given a prompt of length 1000, we pass 1000, 1001 and 1002 tokens through the draft model and then all 1003 tokens through the target model. Of course, this defeats the whole purpose of trying to speed up decoding :)

You can find this version in [examples/]({{ src }}/examples/speculative_sampling.py). If you're reading the code for speculative decoding the first time, this is a good place to start.

Once we add KV caching, there's a slightly annoying detail. Say we proposed 3 tokens and the target model accepted all 3. We can also sample a 4th token from the target model for free. How many of these 4 tokens are in the KV cache of the draft model?

**Only 2.** And this is the case where we didn't reject anything!

We'll see how to handle every rejection case with the same set of forward passes, capture the draft, verify and append steps as CUDA Graphs and measure what we gain from replay. The [CUDA implementation]({{ src }}/qwen3_cache.py#L31-L73) is for a single sequence at a time, using full-attention Qwen3 models with the default rotary embeddings.

## Speculative decoding

Consider the following sequence of tokens. We'll use a letter to denote a single token throughout this post.

```text
A B C
```

For greedy decoding, we pass `A B C` through the model, take the argmax of the logits corresponding to `C` and get, say, `D`. To get the next token we need `D` and so on. With KV caching, we only have to pass `D` through the model in the next step. We still have to read the model weights for each of these steps.

At batch size 1, multiplying a weight matrix of shape `[H, H]` by a single row of shape `[1, H]` involves reading $$H^2$$ weights to do roughly $$2H^2$$ FLOPs. If we had 4 rows instead, we could reuse the same weights across the 4 rows. For a memory bandwidth bound operation, doing 4x the arithmetic can take considerably less than 4x the time.

But where do we get the other 3 rows from? This is precisely what the **draft model** gives us. We use a smaller model with the same token IDs to autoregressively generate `D E F`. Now the larger model (the **target**) can process all of `A B C D E F` in one go.

### Which logits do we use?

Let's say the target gives us the following argmaxes.

```text
Input token             A   B   C   D   E   F
Target prediction       -   -   D   X   F   G
Draft proposal                  D   E   F
                                ✓   ✗   ✓
```

The logits at `C` score the first proposal (`D`). The logits at `D` score the second proposal (`E`), but the target's argmax there is `X`. This explains the `- 1` in the [original implementation]({{ src }}/examples/speculative_sampling.py#L43-L60).

```python
target_logits = target_model(draft_tokens, use_cache=False).logits[:, prefix_len - 1:, :]
```

With a causal mask, the prediction at `D` can only depend on `A B C D`, even though we passed `E F` as well. So, we accept `D`, replace `E` with `X` and end up with `A B C D X`.

Why throw away `F`? The target did predict `F`, but it did so given `A B C D E`. We now want the prediction given `A B C D X`. We haven't computed this yet.

If all 3 predictions matched, we could directly use `G` as well, assuming we still have room in the output. This is the *bonus token*. Free here just means that we don't need another target forward pass.

## What if we are sampling?

Suppose the draft and target have exactly the same distribution over the vocabulary. If we sample independently from both and compare tokens, we'll still reject quite a few of them. For a uniform distribution over 100 tokens, we'd accept only 1% of the time, when ideally we should accept everything.

Let's fix the prefix to `A B C` and sample the **next token** 100 times. Each time we start afresh from `A B C`. Say there are only 3 possible next tokens, `D`, `E` and `F`.

We'll use $$q$$ for the draft distribution and $$p$$ for the target distribution. The draft assigns probabilities 0.6, 0.3 and 0.1 to these tokens respectively. The target assigns 0.3, 0.4 and 0.3. How many of the draft samples can we keep and still get the distribution we want?

| Token | Draft proposes | Target expects | Keep | Still need |
|:---|---:|---:|---:|---:|
| D | 60 | 30 | 30 | 0 |
| E | 30 | 40 | 30 | 10 |
| F | 10 | 30 | 10 | 20 |
| **Total** | **100** | **100** | **70** | **30** |

These are expected counts. Let's consider a single proposal. If the draft proposes `D`, we toss a fair coin to decide whether to keep it (30/60 = 1/2). If it proposes `E` or `F`, we always keep it. Even after accepting every `E` and `F`, we have fewer of each than we'd like.

### Why can't we just sample from the target on a rejection?

We've accepted 70 tokens so far. Suppose we sample the remaining 30 directly from the target. Since the target assigns a probability of 0.3 to `D`, we'd get another 30 × 0.3 = 9 occurrences of `D` on average. We now have **39 instead of 30**. We've already accounted for the entire probability of `D` while accepting draft tokens!

So what should we sample when we reject a `D`? Look at the last column. We need 10 more `E`s and 20 more `F`s. We only get **30 chances** to make up this difference. Hence, given a rejection, we should sample `E` with probability **10/30 = 1/3** and `F` with probability **20/30 = 2/3**.

{% include speculative-mass.html %}

### What's the probability of getting E?

Let's draw out the tree for the same 100 trials. As before, the numbers are expected counts.

```text
100 proposals
├── 60 D
│   ├── 30 accepted → D
│   └── 30 rejected
│       ├── 10 corrected to E
│       └── 20 corrected to F
├── 30 E → all 30 accepted
└── 10 F → all 10 accepted
```

Follow the two paths that end in `E`. The shorter one is easy. The draft proposes `E` with probability 0.3 and we always accept it. So this path contributes 0.3 × 1 = 0.3.

For the other path, we first need to reject a proposal. Only `D` can be rejected here. Why did we use a fair coin for `D`? The draft proposes it 60 times on average and the target wants 30. So we need to keep 30 out of those 60 proposals.

```text
P(accept | propose D) = p(D) / q(D)
                      = 0.3 / 0.6 = 0.5
P(reject | propose D) = 1 - 0.5 = 0.5
```

The two outcomes happen to be equally likely in this example. If the target wanted only 15 of those 60, we'd accept 25% and reject 75%.

Coming back to our example, we reject half of the proposals **given that the draft proposed D**. How often do we reject across all proposals?

```text
P(reject) = P(propose D) × P(reject | propose D)
          = 0.6 × 0.5 = 0.3
```

The easy thing to miss here is the denominator. **1/3 of the 30 rejected proposals** get corrected to `E`. That's what the conditioning in `P(correct to E | reject)` means. To express this as a fraction of *all* 100 trials, we use the multiplication rule $$P(A \cap B) = P(A)P(B \mid A)$$.

$$
\underbrace{\frac{30}{100}}_{\text{reject}}
\times
\underbrace{\frac{10}{30}}_{\text{correct to E given rejection}}
= \frac{10}{100} = 0.1
$$

A proposal can't be both accepted and rejected, so the two paths are mutually exclusive. We **multiply along each path and add across the two paths**.

```text
P(output E) = P(propose E) × P(accept | propose E)
            + P(reject)    × P(correct to E | reject)
            = 0.3 × 1 + 0.3 × (1/3)
            = 0.3 + 0.1 = 0.4
```

That's 30 accepted `E`s and 10 more from corrections, exactly the 40 we wanted.

### Generalizing to the entire vocabulary

For a proposal $$x \sim q$$, we accept with probability

$$
a(x) = \min\left(1,\frac{p(x)}{q(x)}\right).
$$

The probability of proposing **and** accepting $$x$$ is $$q(x)a(x) = \min(p(x),q(x))$$. The remaining probability mass we need to assign to $$x$$ is therefore

$$
p(x) - \min(p(x),q(x)) = \max(p(x)-q(x),0).
$$

These are the entries in the last column divided by 100. In our example the residual weights are `[0, 0.1, 0.2]`. They sum to 0.3, the probability of rejection. Dividing by this sum gives us the correction distribution `[0, 1/3, 2/3]`. If the distributions are identical, we always accept and never need to normalize a zero residual. Otherwise, the probability of rejection cancels the normalizing constant when we multiply along the correction path. Adding the accepted and corrected probabilities gives us $$p(x)$$. Since this holds for each prefix, we can apply the same procedure at every step. This is the modified rejection sampling used in [Chen et al., Algorithm 2](https://arxiv.org/abs/2302.01318).

For multiple proposals, we apply the same rule up to the first rejection. Once we sample a correction, all later proposals were conditioned on the wrong prefix. If we accept everything, we sample the bonus directly from the target.

One implementation detail worth pointing out here is that we only need the probability of the proposed token to decide whether to accept it. To sample the correction we need the **entire distribution** at the rejected position. This is why the draft step saves the softmax outputs even after sampling the tokens.

## Managing the two KV caches

Let's come back to the question at the beginning of the post. At each attention layer, we save the keys (K) and values (V) for the tokens the model was **given as input**. This lets the next query attend to those tokens without recomputing them. The token sampled from the last row of logits hasn't gone through the model yet. Each model computes its own K and V, even for the same token.

Say our prompt is `A B`. We prefill the target and sample `C`. If we only wanted one new token, we'd be done. Otherwise we also prefill the draft on `A B`, skipping the LM head since we already have `C`. For now, assume we rewind the draft cache by one position, i.e. only `A` is valid. We'll see the reason for this shortly.

{% include speculative-cache.html %}

### All proposals are accepted

The draft processes `B C` and predicts `D`. It then processes `D` to predict `E` and `E` to predict `F`. At this point its KV cache contains `A B C D E`. We never fed `F` to the draft.

The target already has `A B` cached. So we feed it `C D E F` and get logits of shape `[1, 4, vocab_size]`. We accept `D E F` and sample `G` from the last row.

```text
Tokens       A B C D E F G      L = 7
Target KV    A B C D E F        L - 1
Draft KV     A B C D E          L - 2
```

For the next round, the draft has to process `F G` together. We only need the logits at `G`.

### One proposal is accepted

Now consider the earlier example where we rejected `E`. At the end of verification the physical contents of the two caches are exactly the same as above. Once we append the accepted token and the correction, the committed sequence is `A B C D X`.

```text
Tokens       A B C D X          L = 5
Target KV    A B C D | E F
Draft KV     A B C | D E
```

The `|` marks the end of the valid prefix. Clearly we need to discard the KV for `E F` in the target. But **the KV for D in the draft is perfectly valid**. Why discard it?

We could retain it and pass just `X` in the next draft call. We'd then have to handle two cases depending on whether we accepted all the proposals in the previous round. In one case the input shape would be `[1, 2]` and in the other `[1, 1]`.

Instead, we recompute `D` along with `X`. This gives us a very convenient invariant. At the start of every round, for a committed length $$L$$, the target cache has length $$L-1$$ and the draft cache has length $$L-2$$. This is also why [prefill]({{ src }}/speculative_sampling.py#L87-L108) rewinds the draft by one. The first round looks exactly like every other round.

For a lookahead of 3, the draft query lengths are always **2, 1, 1** and the target query length is always **4**.

### Where does X go?

Set the accepted count to 0 in the [animation](#sd-kv) and pause at step 5. We rejected `D`. So why does the target KV cache still contain `D E F`? And where is `X`?

We fed `C D E F` to the target. By the time we look at the logits at `C` and decide to replace `D` with `X`, the target has already written the KV for all 4 inputs. [verify()]({{ src }}/speculative_sampling.py#L170-L172) writes the **token ID** for `X` to `commit_tokens[0, 0]` (the **Commit** row). We haven't computed its key or value yet.

Click **Next** to see `append()` write the buffer to `tokens`. Since we accepted 0 proposals, only the correction counts. Our sequence is now `A B C X`, so we rewind the target cursor to `L - 1 = 3`. Index 3 is precisely where `D` was written.

```text
Index                 0 1 2 3 4 5 6
Target KV on verify   A B C D E F
After rewind          A B C|D E F
Next target input           X P Q R
Target KV after       A B C X P Q R
```

In the next round, the draft processes `C X` together and proposes, say, `P Q R` over 3 forwards. At this point only the **draft** has KV for `X`. The target gets `X P Q R` in its usual verification call. Starting at index 3, it overwrites `D E F` with `X P Q` and writes `R` at index 6. We get the KV for `X` and the logits to verify `P` in the same forward pass. There's no extra call to fix the cache.

## Making this work with CUDA Graphs

In eager mode, each time we call the model, the CPU has to dispatch the operations for all the layers. With small inputs, the GPU can finish executing a kernel before the CPU has submitted the next one. Multiply this by the number of kernels in a forward pass and the number of forward passes per generated token.

With [CUDA Graphs](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs), we record the GPU work once and replay it with a single graph launch. The kernels still execute. The Python code that issued them doesn't run again on replay.

{% include speculative-timeline.html %}

Look at the gap after kernel 1. The CPU started working on the second launch as soon as it submitted the first one. By the time the GPU finished kernel 1, the CPU was only halfway through submitting kernel 2. With replay, the GPU already knows what to run next.

Now select **Longer kernels**. In this example, the CPU takes exactly as long as before, but it manages to submit kernel 2 by the time kernel 1 finishes. We've saved CPU work with replay. How much earlier does the GPU finish in this case? It doesn't.

So what do we need to change in the decoder to be able to replay the same work? Consider the following two ways of getting the last two tokens.

```python
# A tempting eager-only version
end = self.length.item()
inputs = self.tokens[:, end - 2:end]

# What the decoder uses in both modes
torch.gather(self.tokens, 1, self.length + self.catchup_offsets,
             out=self.draft_input)
```

In both cases the shape is `[1, 2]`. So why bother with the `gather`?

Firstly, `.item()` needs the value on the CPU and synchronizes with the GPU, which isn't allowed during capture. Even if we somehow knew `end` on the CPU during capture, slicing would give us a view pointing at a **particular offset** in `self.tokens`. Replaying the graph would keep reading those same two positions.

In the second case, `self.catchup_offsets` is `[[-2, -1]]`. The addresses of the buffers are fixed. The values of the indices computed on the GPU change from `[[1, 2]]` to `[[3, 4]]` when we go from `A B C` to `A B C D X`.

{% include speculative-replay.html %}

We split the [decoder]({{ src }}/speculative_sampling.py) into 3 graphs. We allocate the token and probability buffers in [`__init__`]({{ src }}/speculative_sampling.py#L62-L84) and keep them alive across replays. This is why you'll see `self.block[:, :1].copy_(...)` below. Reassigning `self.block` to a new tensor in Python wouldn't change the address the verify graph reads from.

### 1. Draft

After the `gather`, we copy the pending token `C` to the first position of `self.block`. The rest of the block is filled one token at a time.

```python
# Greedy path, simplified
self.block[:, :1].copy_(self.draft_input[:, -1:])
for step in range(self.lookahead):
    inputs = self.draft_input if step == 0 else self.draft_input[:, -1:]
    logits = self.proposer.forward(inputs)[:, -1, :]
    token = logits.argmax(dim=-1, keepdim=True)
    self.block[:, step + 1:step + 2].copy_(token)
    self.draft_input[:, -1:].copy_(token)
```

There's a Python loop and an `if` here. Both are fine. `lookahead` is fixed for a decoder and `step` is known during capture. We end up recording all 3 forwards in **one graph**. The second forward still depends on the token generated by the first.

### 2. Verify

We run the target on `self.block` and retain all 4 rows of logits. At temperature 0, we compare the first 3 argmaxes with the proposals. At a positive temperature we apply `softmax(logits.float() / temperature)` to both models' logits. We gather the probability of each proposed token from the corresponding row of each distribution. Both `target_weights` and `draft_weights` have shape `[1, 3]`. Unlike the loop in `examples/`, we can do all 3 acceptance tests in parallel.

```python
matches = torch.rand_like(target_weights) * draft_weights < target_weights
self.accepted.copy_(matches.long().cumprod(dim=-1).sum())
```

The first line just rewrites $$u < p(x)/q(x)$$ as $$u\,q(x) < p(x)$$ for $$u \sim U[0,1)$$. The second line is common to both cases. We need the number of **consecutive** matches from the beginning.

```text
matches      1 0 1
cumprod      1 0 0     sum = 1
```

We can now use this count as a row index. For greedy decoding, row 1 gives us `X`. If all proposals matched, row 3 gives us `G`.

There's a neat way to do the same thing for sampling. Allocate `draft_probs` with shape `[1, 4, V]` and fill only the first 3 rows. Leave the last row as zeros.

```python
next_position = self.accepted.view(1)
residual = (target_probs.index_select(1, next_position)
            - draft_probs.index_select(1, next_position))
replacement = sample_probabilities(residual[:, 0, :].clamp_min(0))
```

The index stays on the GPU. We select one row from each tensor, giving us a residual of shape `[1, 1, V]` where `V` is the vocabulary size. If all 3 proposals pass, we are sampling from $$p - 0 = p$$. The bonus token falls out of the same code.

The [sampling function]({{ src }}/utils.py) draws independent unit exponential random variables $$e_i$$ and returns $$\arg\max_i w_i/e_i$$. Equivalently, among tokens with positive weight we pick the smallest $$e_i/w_i$$, an exponential race with rates $$w_i$$. Each token wins with probability $$w_i/\sum_j w_j$$, so we can pass the unnormalized residual directly.

### 3. Append

Verification copies `D E F` to a 4-slot buffer and scatters the correction or bonus at index `accepted`. For one accepted token the buffer now looks like `[D, X, F, _]`. Only the first two entries matter. Here's how we place `X` without reading the index back into Python.

```python
self.commit_tokens[:, :-1].copy_(proposals)
self.commit_tokens.scatter_(1, self.accepted.view(1, 1), replacement)
```

The append graph uses `block_offsets = [[0, 1, 2, 3]]` to write the block starting at the current length.

```python
self.tokens.scatter_(1, self.length + self.block_offsets, self.commit_tokens)
self.length.add_(self.accepted + 1).clamp_(max=self.stop_length)
self.target.rewind(self.length - 1)
self.proposer.rewind(self.length - 2)
```

We write **all 4 slots**. Only the prefix up to the new length is valid. If there's another round, its append will overwrite the unused entries. `length`, `accepted` and `stop_length` are all CUDA tensors.

There's a possible out-of-bounds write here if we allocate exactly `max_seq_len` slots. Say we have a capacity of 100 and the current length is 99. We write to indices 99, 100, 101 and 102 *before* clamping the length to 100. Hence the extra `lookahead` slots in the allocation for the tokens and both KV caches. We can run the same graphs even when there's just one token left to generate.

## What happens inside attention?

Preallocating the KV cache solves the problem of changing addresses. But if we allocate space for 32K tokens and have a 100 token prompt, we definitely don't want to compute attention over 32K positions at each step.

If you look at [Qwen3Cache.forward]({{ src }}/qwen3_cache.py#L118-L146), you'll see `use_cache=False` here as well. So where is the caching happening? We disable the default Transformers cache and pass our own cache to a [custom attention implementation]({{ src }}/qwen3_cache.py#L153-L206) registered via `AttentionInterface`. On the first prefill, each layer allocates separate K and V tensors of shape `[1, num_kv_heads, capacity, head_dim]`. Prefill uses `flash_attn_func` on the prompt. During decode we use FlashAttention-3's `flash_attn_with_kvcache`. The transposes below give it sequence-major views.

```python
pre_append_length = qwen3_cache.valid_length
output = qwen3_cache.kernel.flash_attn_with_kvcache(
    query.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2),
    k=key.transpose(1, 2), v=value.transpose(1, 2),
    cache_seqlens=pre_append_length, causal=True,
    softmax_scale=scaling, num_splits=qwen3_cache.num_splits,
)
```

Take the target forward with `A B` cached. `cache_seqlens` contains 2. The new K and V for `C D E F` are written starting at index 2. With causal attention, the query for `C` sees 3 keys, the one for `D` sees 4 and so on. The unused capacity costs memory, but we don't have to materialize a mask of width 32K.

Two things are easy to mess up here.

* **Position IDs.** For RoPE, the positions of `C D E F` are `[2, 3, 4, 5]`. We add the current valid length to `arange(query_length)` on the GPU. In the one-accepted example, after rejecting `E`, `X` must get position 4, even though we have already written KV up to position 5.
* **When to increment the length.** Layer 0 writes starting at 2. Layer 1 also writes starting at 2 in its own cache. We increment the shared cursor by 4 once the entire forward is done. Rewinding it to 4 after verification is just a tensor update. No KV needs to be copied or zeroed out.

### How many graphs do we need?

One more parameter affects the launches. For small query lengths and long contexts, we can split the KV sequence across multiple thread blocks and combine the partial attention outputs using their softmax statistics. We used these [isolated kernel benchmarks]({{ src }}/outputs/kv_split_benchmark.csv) to pick the split counts below.

`num_splits` is a Python integer in the call above. We choose it once based on the initial prompt length and cache a set of graphs per split count.

| Prompt length | Splits |
|:---|---:|
| 1–511 | 1 |
| 512–4095 | 4 |
| 4096 onwards | 16 |

This is a heuristic based on the H100 runs. A 500-token prompt continues using 1 split even after crossing 512 tokens. Assuming we allocated enough capacity, a subsequent request with 800 tokens uses another set of graphs. Going back to a 100-token prompt reuses the first set. The requests use the same buffers and are served sequentially.

## Capturing and replaying

The [capture helper]({{ src }}/cuda_graphs.py) is fairly short. The part to be careful about is that doing a warmup of a decoder actually **generates tokens**.

We save the CUDA RNG state, run 3 warmup rounds on a side stream and restore the length and cache cursors after each round. The writes beyond those cursors can be ignored. We then capture each stage separately, with its own graph memory pool, restore the cursors and reset the RNG state to what it was before warmup. Warmup consumes random numbers when sampling. Restoring the RNG once here keeps the first request reproducible. Each subsequent replay advances the RNG as usual.

Here's the [capture loop]({{ src }}/cuda_graphs.py#L39-L51). `stages` maps each name to a bound method on the decoder.

```python
graphs = {}
for name, stage in stages.items():
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        stage()
    graphs[name] = graph
```

Prefill stays eager. On replay, the three launches are ordered on the same stream, so verify sees the block written by draft and append sees the result of verify. The [decode loop]({{ src }}/speculative_sampling.py#L250-L260) effectively becomes

```python
while length < target_len:
    graphs["draft"].replay()
    graphs["verify"].replay()
    graphs["append"].replay()
    length = int(self.length.item())
```

There is still one CPU-GPU synchronization per round to check for completion. We don't synchronize after every proposal or read back the acceptance count to decide which kernels to launch. Also, we could capture the three stages together. Keeping them separate makes it easy to time each of them.

### Checking correctness

One useful [correctness check]({{ src }}/tests/test_cuda_graphs.py) is to run a long prompt followed by a short one on the same decoder. A fresh allocation for every test can very conveniently hide a stale cache bug. The [replay check]({{ src }}/benchmarks/benchmark.py#L105-L165) compares token IDs and CUDA RNG state after running the same decoder eagerly and with graphs from the same seed. It also checks that the buffer addresses stay the same. For sampling, [checking the output frequencies]({{ src }}/tests/test_sampling.py#L196-L221) and checking that eager and replay consume the same RNG state test two different things. Speculative and target-only sampling needn't generate the same string given the same seed.

The [replay checks]({{ src }}/README.md#timing-and-validation) passed, but greedy speculative decoding matched target-only decoding exactly on 9 of 18 requests in each short-prompt benchmark (6 prompts × 3 repetitions at temperature 0), with or without graphs. In one traced case, two logits tied in the target-only run and differed slightly with the verifier's KV history. With FP8 quantization, different kernel shapes can introduce small rounding differences that accumulate in the KV cache and eventually change the argmax.

## How much do CUDA Graphs help?

We ran this on a single H100 80GB with Qwen3-14B-FP8 as the target, a lookahead of 3 and batch size 1. Here are the numbers for greedy speculative decoding on 6 short prompts (6–23 tokens), generating 64 tokens each, with 3 repetitions.

| Qwen3-1.7B draft | Eager (tok/s) | CUDA Graphs (tok/s) | Speedup |
|:---|---:|---:|---:|
| BF16 | 21.38 | 67.29 | **3.15×** |
| FP8 | 13.71 | 58.53 | **4.27×** |

Both columns use the same KV cache implementation and FlashAttention-3. The timed runs differ in whether we enable `--cuda-graphs`. For each row we divide speculative throughput with graphs by speculative throughput in eager mode. For example, the FP8 runs generated 6 × 3 × 64 = 1,152 tokens in 84.01 s (eager) and 19.68 s (graphs). These are end-to-end numbers including prefill on a warmed up decoder. If you construct a new decoder for every request, you will also pay the capture cost.

Let's look at the FP8 draft step. In a separate profiling run, the 3 draft forwards along with sampling took **120.3 ms per round in eager mode and 20.6 ms with graphs**. The average number of accepted proposals stayed at 1.484. The CUDA event timings include gaps between kernels, so this doesn't imply that the individual kernels ran 6x faster.

The [CSV]({{ src }}/outputs/benchmark.csv) also includes longer prompts. Its `speedup` column compares speculative decoding with target-only decoding. For the table above we used `spec_tokens_per_s` from the two matching rows instead.

## Trying it out

From the [repo](https://github.com/shreyansh26/Speculative-Sampling), the full-prefix example runs on the CPU with two tiny randomly initialized models.

```bash
uv run --locked python -m examples.speculative_sampling
```

For the [GPU benchmark]({{ src }}/README.md#setup-and-generation), use a supported CUDA GPU. Run the following command once as shown and once without `--cuda-graphs --check-graphs`, changing the second output path to `/tmp/short_eager.csv`. The replay checks run before timing.

```bash
TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR=1 uv run --locked --extra fp8 \
  python -m benchmarks.benchmark --cuda-graphs --check-graphs \
  --output /tmp/short_graphs.csv
```

If you are implementing this yourself, try forcing the first rejection at each of the 3 positions and then accepting everything. Compare the logits of the **next** forward with the full-prefix version. You can get all the tokens in the current round right and still have an incorrect KV cache for the next one.

## Further reading

- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)
- [Ragged CUDA Graphs](https://meta-pytorch.org/attention-gym/guides/ragged-cuda-graphs/)

---

<div class="text-center my-4">
  <a class="subscribe-button" href="https://mc.us4.list-manage.com/subscribe?u=0b10ac14f50d7f4e7d11cf26a&amp;id=667a1bb3da">Subscribe to my posts!</a>
</div>

Follow me on [Twitter](https://twitter.com/shreyansh_26), [GitHub](https://github.com/shreyansh26) or connect on [LinkedIn](https://www.linkedin.com/in/shreyansh26/).
