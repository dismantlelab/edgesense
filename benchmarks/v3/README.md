# EdgeText v3 benchmark records

The original release and its independent replay on a Tesla T4 used a 512-token cap, including prompts, and model-specific tokenization and pooling. These records predate the repository reorganization. See the [three-page report](../../docs/EdgeText-v3-Benchmarks.pdf) for the comparison.

| Record | Contents |
| --- | --- |
| [scores3.json](scores3.json) | Seven encoder configurations and five datasets |
| [ci3.json](ci3.json) | Paired 95% bootstrap intervals for v3 minus EmbeddingGemma 2 |
| [sts.json](sts.json) and [retrieval.json](retrieval.json) | Selected fusion checkpoints and branch weights |
| [train3.log](train3.log) and [solo.log](solo.log) | Training progress and validation scores |
| [hybrid3.json](hybrid3.json) | Original v3 and Google comparison with 7.5% BM25 |
| [adapt3.json](adapt3.json) | Follow-up centering and equal-blend keyword experiments |
| [latency3.json](latency3.json) | Batch-one timings after 12 warm-ups, across 100 queries |
| [max_absolute_delta.json](max_absolute_delta.json) | Maximum absolute differences in the replayed results and learned tensors |
| [check_smoke.log](check_smoke.log) | Sample inference comparisons against saved evaluation vectors |
| [verified_assets.log](verified_assets.log) | Restored external weights and data checks |

In the JSON files, `test` means STS-B, `data` means SciFact and `nf` means NFCorpus. Use `rho` for the filtered similarity score. The STS-B evaluation excluded 17 overlapping pairs, leaving 1,362. Retrieval used 300 SciFact queries against 5,183 documents and 323 NFCorpus queries against 3,633 documents.

The paired intervals use 1,000 resamples. They favor v3 on STS-B, SICK-R and NFCorpus and favor Google on SciFact. The BIOSSES interval crosses zero. The intervals do not adjust for multiple comparisons or estimate training-seed variability.

The equal blend with 5% BM25 scored 0.7772 on SciFact and 0.4086 on NFCorpus. These are exploratory ranking results. The benchmark collections had already been inspected when these experiments were designed. Centering reduced the scores on both collections and is disabled in the public API.
