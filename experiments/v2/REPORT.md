# EdgeText v2 | Speed, memory and retrieval

## Recommendation

The native 4-bit model is the preferred constrained-device option. It uses 2.46 MB including its tokenizer, produces normalized 128-dimensional embeddings and preserves most of the measured similarity performance. Use ONNX for a simpler runtime integration. For scientific retrieval where accuracy dominates latency, the Google reference was substantially better.

## What changed

The v1 sentence embedding was the normalized sum of learned vectors. It lost every distinction based solely on word order. The new model learns two numbers for each of 24,576 subwords. These determine how much that token affects the weight of its left and right neighbors. Each token vector receives a multiplier equal to one plus the right-facing gate of its predecessor and the left-facing gate of its successor. Padding contributes zero. The model sums these adjusted vectors and normalizes once.

The selected model has 3,194,880 trainable parameters. Each of the 128 content channels shares the same directional gate. The context window is local and the computation is linear in input length. The C++ path accumulates values directly from packed rows and uses fixed-size scratch space. It avoids materializing a float matrix for every token. The Python single-query path also avoids redundant normalization and batch preparation.

## Training on the T4

All candidates started from the first 128 channels of the folded EdgeText v1 weights. This is continued contrastive training. Google weights were used only for the reference evaluation. The previous custom BPE vocabulary was retained.

Each candidate received 2,400 optimizer steps with 384 query pairs per step, or 921,600 main examples sampled with replacement. The same seed and batch schedule were used. Training mixed seven v1 sources with 119,987 filtered [MS MARCO hard-negative triples](https://huggingface.co/datasets/sentence-transformers/msmarco-co-condenser-margin-mse-sym-mnrl-mean-v1) and an auxiliary role-swap loss every fourth step. The loss included 128- and 64-dimensional prefixes. AdamW used warmup and cosine decay. Peak PyTorch allocation was approximately 1.04 GB across the trials.

| Candidate | STS-B dev Spearman | NQ dev MRR | Mean swap distance |
|---|---:|---:|---:|
| Unordered | .82750 | .84624 | .00000 |
| One gate per direction | .82720 | .84850 | .01771 |
| Eight gates per direction | .82962 | .84833 | .02997 |

Selection used 55% development correlation and 45% development MRR and required an order-sensitive representation. The eight-group model narrowly won the composite. The single-group model was within the .002 tolerance and saved 344,064 quantized gate bytes. NQ development used 1,500 held-out Natural Questions passages. These are one-seed comparisons.

## Matched encoder timing

Median latency in milliseconds at 64 input positions, without tokenization or device transfer. Outputs retained their native widths. All models used PyTorch eager inference. The CPU was a single Intel Xeon thread in FP32. The T4 used CUDA autocast with FP16 where supported, with synchronization before and after each timed call. Timing used eight warmups, 50 CPU samples and 80 GPU samples. Shared host load makes absolute CPU timings especially variable.

| Model | CPU batch 1 | T4 batch 1 | T4 batch 32 |
|---|---:|---:|---:|
| [EmbeddingGemma 2 text](https://huggingface.co/google/embeddinggemma-2), 768 dimensions | 332.247 | 72.124 | 103.674 |
| v1 folded lookup, 192 dimensions | .056 | .227 | .194 |
| v2 directional, 128 dimensions | .190 | .520 | .452 |

At batch one on the T4, the Google configuration took about 139 times as long as v2. The comparison applies to this software stack and short sequences. It cannot predict the performance of an optimized Google mobile runtime. The additional context computation costs more than folded v1 in PyTorch.

## Deployment latency

Separate randomized, interleaved CPU runs used the same 300 SciFact queries and 300 passages, one warm pass and four measured passes per input. These include Python overhead and tokenization through a 64-token cap. Values below are median / p95 milliseconds. They exclude startup and search.

| Implementation | Query | Passage |
|---|---:|---:|
| v1 original wrapper | .259 / .420 | 1.027 / 1.725 |
| v1 streamlined single-query wrapper | .167 / .298 | .939 / 1.608 |
| v2 native INT8 | .135 / .245 | .897 / 1.543 |
| v2 native 4-bit | .136 / .247 | .908 / 1.518 |
| v2 ONNX INT8 | .195 / .339 | .959 / 1.588 |

The 4-bit path reduced median query latency by 47% versus the original v1 wrapper and 19% versus the streamlined v1 path. The improvement reflects both the implementation and the smaller width. In a separate paired test of 600 longer documents, the optional word cache cut median encoding time from .904 ms to .289 ms. Query p95 increased with caching. Prefer the standard path for short queries. Cached token IDs agreed with reference tokenization on 12,205 inputs.

## Quality at 64 tokens

The models used their own tokenizers. The reference used the published prompts. Scores below use exact cosine retrieval, with no lexical reranker. STS-B excludes two v1 source overlaps, leaving 1,377 test pairs. The additional hard-negative data was also checked for matching tokenized STS-B pairs. This cannot rule out semantic overlap or overlap with the reference model's pretraining.

| Model | STS-B Spearman | SciFact nDCG@10 | NFCorpus nDCG@10 |
|---|---:|---:|---:|
| EmbeddingGemma 2 | .87457 | .73857 | .34458 |
| EdgeText v1 INT8 | .77716 | .33885 | .22513 |
| EdgeText v2 FP32 | .77830 | .32525 | .22322 |
| EdgeText v2 INT8 | .77786 | .32253 | .22279 |
| EdgeText v2 native 4-bit | .77694 | .32458 | .22510 |
| v2 INT8 with corpus weighting and INT8 index | — | .33192 | .23051 |

[SciFact](https://huggingface.co/datasets/mteb/scifact) uses 300 queries against 5,183 documents. [NFCorpus](https://huggingface.co/datasets/mteb/nfcorpus) uses 323 queries against 3,633 documents with linear relevance gains. Corpus weighting uses square-root smoothed inverse document frequency without relevance labels. It helped both v2 retrieval scores at 64 tokens. At 512 tokens this index scored .45889 on SciFact and .22261 on NFCorpus. Results for different token budgets are separate.

The synthetic role-swap probe counted ties as half correct. The original model scored 50%, v2 INT8 scored 81.5%, and v2 4-bit scored 81.25%. Subjects and verbs differed from the auxiliary training examples, but the templates were related. This measures one narrow capability. More complex word order and long-distance meaning remain limitations.

## Verification

Across a separate test of lengths from 1 through 512, INT8 native and ONNX output differed by at most 3.28e-7 in any component. Independent 4-bit unpacking, padding invariance and invalid-input checks passed. Mean cosine to the unquantized v2 checkpoint across all STS-B sentences was .99997 for INT8 and .99378 for 4-bit. There was no physical Pixel, energy, thermal, full MTEB or multilingual test. Review source dataset terms before commercial use or redistribution.
