# EdgeText 192 v1  ·  Model card

**Intended use**  Offline English sentence similarity and small text search indexes on constrained devices. Choose the 192-dimensional model for retrieval, or 128 dimensions when storage is tight. These are research weights. They are independent of the Google model and require a separate index.

## Design and selection

Google's [EmbeddingGemma 2](https://developers.googleblog.com/en/embeddinggemma-2-the-developer-guide/) uses an adapted Gemma 4 text tower. The [text encoder](https://huggingface.co/docs/transformers/model_doc/embedding_gemma2) combines bidirectional sliding and global attention, per-layer embeddings, a projection and masked mean pooling. The reference checkpoint loaded here has 24 blocks and 271,002,624 text parameters. It produces 768 dimensions and supports shortened embeddings. Its published context is far longer than the budget tested here.

This project trained two original candidates from random weights. Both used a newly trained 24,576-entry BPE tokenizer, 192-wide features, masked mean pooling, a shared bias-free projection and L2 normalization. The contextual candidate added two pre-normalized attention blocks, three heads, learned positions and 384-wide GELU feed-forward layers. The other candidate used independent subword vectors and LayerNorm. No language model weights, teacher targets or precomputed embeddings were imported for training.

| Checkpoint | Parameters | STS-B dev ρ | NQ dev R@1 | NQ dev R@10 |
|---|---:|---:|---:|---:|
| Mean pooling pilot | 4,755,840 | .7832 | .5520 | .7680 |
| Transformer pilot | 5,360,640 | .7880 | .4913 | .7220 |
| Base | 4,755,840 | .8156 | .5853 | .8273 |
| News | 4,755,840 | .8233 | .6253 | .8573 |
| Passage | 4,755,840 | .8263 | .7847 | .9387 |
| Final QA | 4,755,840 | .8294 | .7967 | .9447 |

Pilots used 750 steps each on the same three sources. The simpler candidate won on retrieval and inference cost. Longer training or different hyperparameters might change this choice. One training seed was tested. The NQ development task ranks 1,500 Natural Questions passages for 1,500 queries, using the corresponding row as the single target. The held-out rows start at offset 95,000. Repeated or equivalent passages can affect this diagnostic. It is separate from the official test benchmarks.

## Training

The final run started fresh. Its four stages took 4,500, 2,250, 2,500 and 3,000 steps, with the best 192-dimensional STS-B validation checkpoint passed to the next stage. The final selected step was 3,000. Sampling with replacement produced 4,704,000 pair presentations across 12,250 steps. The input pool contained 1,458,788 usable rows, with possible duplicates. Pilots are excluded from those totals.

Training ran on a single Tesla T4. The objective was bidirectional in-batch contrastive cross-entropy at temperature .055 with a batch of 384 pairs. Prefix losses for 192, 128 and 64 dimensions had weights .60, .25 and .15. Training used AdamW, warmup, cosine decay, 2.5% token dropout, gradient clipping and mixed precision. The training objective directly learns retrieval embeddings. There is no generative or masked-language pretraining stage.

| Training source | Usable pair rows |
|---|---:|
| [AllNLI](https://huggingface.co/datasets/sentence-transformers/all-nli) | 313,585 |
| [Quora duplicates](https://huggingface.co/datasets/sentence-transformers/quora-duplicates) | 149,125 |
| [Stack Exchange duplicates](https://huggingface.co/datasets/sentence-transformers/stackexchange-duplicates) | 304,033 |
| [Simple Wiki](https://huggingface.co/datasets/sentence-transformers/simple-wiki) | 102,167 |
| [AG News](https://huggingface.co/datasets/sentence-transformers/agnews) | 349,878 |
| [Natural Questions](https://huggingface.co/datasets/sentence-transformers/natural-questions) | 90,000 |
| [GooAQ](https://huggingface.co/datasets/sentence-transformers/gooaq) | 150,000 |

Data comes from public research collections. Only subsets of larger sources were used. The tokenizer learned from the first 18,000 eligible pairs per source. Source-specific terms and attribution requirements should be reviewed before redistribution or commercial use. No training corpora or third-party model weights are bundled.

## Held-out results

Both systems ran remotely. For the main comparison, each input was right-truncated at 64 of that model's own tokens. The [Google checkpoint](https://huggingface.co/google/embeddinggemma-2) used its published prompts for sentence similarity, queries and documents, masked mean pooling and normalization. EdgeText used plain text. The tokenizers and prompt overhead differ. This is a local comparison under a short-input budget, not a full MTEB run.

| System | [STS-B](https://huggingface.co/datasets/sentence-transformers/stsb) filtered ρ | [SciFact](https://huggingface.co/datasets/mteb/scifact) nDCG@10 | Recall@10 |
|---|---:|---:|---:|
| EmbeddingGemma 2, 768 | .87457 | .73857 | .84633 |
| EmbeddingGemma 2, first 128 | .86859 | .65603 | .76678 |
| EdgeText FP32, 192 | .77729 | .33807 | .44883 |
| EdgeText INT8, 192 | .77716 | .33885 | .45217 |
| EdgeText INT8, 128 | .77391 | .32985 | .44817 |
| EdgeText INT8, 64 | .75448 | .25860 | .34306 |

The STS-B test split contained 1,379 pairs. Two pairs matched AllNLI after tokenization and source-length truncation, in either order. The table excludes those two for both systems. On all 1,379 pairs, Spearman correlation was .77777 for EdgeText INT8 192 and .87493 for Google. The check covers exact encoded pairs only. It cannot rule out paraphrases, individual sentence overlap, or overlap with Google's training data.

SciFact used all 300 test queries against 5,183 scientific titles and abstracts, ranked by exact cosine similarity. The no-position encoder struggles on scientific terminology and longer evidence. At a separate 512-token cap, EdgeText reached .46346 nDCG@10 and .61244 recall@10. Full-document SQLite FTS5 BM25 scored .68743 and .82450. Combining max-normalized BM25 with 0.65 times the dense score gave .69526 and .82628. The keyword component contributes most of the gain. This hybrid system uses a different input and indexing budget from the 64-token comparison.

## Deployment and validation

LayerNorm and the linear projection were folded into one table before quantization. The model gathers signed INT8 rows, rescales them per token in float32, sums and normalizes. The final normalization removes the need to divide by length. Padding contributes zero. No attention matrices or dense neural layers run during inference.

The 192-dimensional graph is 4,817,427 bytes. The compact tokenizer is 735,846 bytes. Across 2,758 STS-B sentences the mean cosine between FP32 and quantized outputs was .999976, with minimum .999949. The separately exported 128- and 64-dimensional graphs matched re-normalized prefixes within 9e-8 maximum absolute error on a synthetic test. The 128- and 64-dimensional benchmark rows use the corresponding prefixes.

On the remote Intel Xeon CPU, one-text inference including tokenization took 0.292 ms median and 0.423 ms p95 over 1,000 warm calls with median length 19 tokens. Graph-only inference at 64 tokens took 0.050 ms median. ONNX Runtime used one thread. These measurements exclude model load, document indexing and retrieval. A physical Android device has yet to be tested.

**Limitations**  Token order is discarded. Opposite claims with similar terms may score highly. The training mix is English-heavy and can reflect dataset bias. There is no multimodal support, multilingual validation, privacy audit, mobile battery measurement or claim of parity with EmbeddingGemma 2.
