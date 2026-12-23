# EdgeText v3 model card

EdgeText produces English sentence and document representations. It is designed for similarity ranking and search. Cosine scores do not estimate a probability of truth or entailment.

## Architecture

The first EdgeText encoder learned a subword vocabulary and embedding table from scratch. V2 initializes from that table, learns a 128-dimensional representation and uses neighboring subwords to change token weights. The project includes the learned v2 backbone and its tokenizer.

V3 adds two frozen 1,024-dimensional pretrained encoders. Each task has its own learned transformation. The model subtracts a scaled training mean, normalizes each encoder block, weights the blocks, concatenates them and applies per-coordinate gains and a rank-64 residual projection. A final normalization produces a 2,176-dimensional vector. Most of the measured quality gain over v2 comes from the pretrained encoders. Only the small task heads were retrained for v3.

The independent option uses the original EdgeText backbone with the independent heads. Its retrieval head selected the identity mapping. The equal option concatenates two normalized pretrained embeddings and divides by the square root of two. It bypasses the independently trained branch and learned heads. Hybrid search combines the equal option with SQLite BM25 after separately standardizing both scores over the candidate set.

## Training and scope

The similarity head used 5,749 STS-B training pairs with ranking and correlation losses. The retrieval head used 3,072 MS MARCO triples and hard negatives. Validation used STS-B and 1,500 Natural Questions examples. Training details and selected hyperparameters are in [the run records](../benchmarks/v3).

The current package supports text. Long documents should be segmented before indexing. The evaluation covers English and a single training seed. The training histories of third-party encoders may overlap public benchmarks. Domain shifts, negation and rare scientific terminology warrant further testing. Phone latency, battery consumption and mobile memory use have not been measured.

## Model and dataset sources

- [Mixedbread mxbai-embed-large-v1](https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1) and [E5 large v2](https://huggingface.co/intfloat/e5-large-v2) supply frozen features.
- [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) is used for the benchmark only.
- Training and validation use [STS-B](https://huggingface.co/datasets/sentence-transformers/stsb), [MS MARCO hard triplets](https://huggingface.co/datasets/sentence-transformers/msmarco-co-condenser-margin-mse-sym-mnrl-mean-v1) and [Natural Questions](https://huggingface.co/datasets/sentence-transformers/natural-questions).
- Evaluation also uses [SICK-R](https://huggingface.co/datasets/mteb/sickr-sts), [BIOSSES](https://huggingface.co/datasets/mteb/biosses-sts), [SciFact](https://huggingface.co/datasets/mteb/scifact) and [NFCorpus](https://huggingface.co/datasets/mteb/nfcorpus).

See the [v1 model card](../experiments/v1/MODEL_CARD.md) and [v2 report](../experiments/v2/REPORT.md) for earlier data and objectives. Revision IDs are in [download.py](../src/edgesense/download.py). Source checksums are in [assets.sha256](../src/edgesense/assets.sha256). Review upstream terms for your deployment.
