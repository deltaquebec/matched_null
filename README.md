# Matched-null testing

This repository accompanies the paper:

> **Matched-null testing of word embedding geometry**
> Daniel Quigley
> [arXiv link](https://arxiv.org/abs/2611.40144)

## Overview

Work on word embeddings characterizes their geometry by intrinsic dimension, curvature, hyperbolicity, and kNN degree. [Khrulkov et al. (2020)](https://arxiv.org/abs/1904.02239), for instance, argue a low ratio of Gromov δ to diameter as evidence that data suit hyperbolic embeddings. On Gaussian samples with an embedding's covariance, these statistics already return values that would count as structure, through distance concentration and anisotropy.

Following the surrogate-data testing of [Theiler et al. (1992)](https://doi.org/10.1016/0167-2789(92)90102-S), the paper compares each statistic with its distribution over Gaussian draws with the embedding's covariance, and reports the difference in standard deviations of that null. Crediting a surviving difference to the training corpus takes a second comparison, against skip-gram and GloVe retrained on token-shuffled copies of a Wikipedia slice, as in [Valentini et al. (2022)](https://doi.org/10.18653/v1/2022.findings-emnlp.373). Shuffling preserves each word's frequency and destroys its contexts.

Laconically, the tldr:

- The problem of interest is when the value of a geometric statistic on an embedding supports a claim of structure, and when the training corpus accounts for that structure.
- We compared each statistic with three cloud-based nulls and with retrained embeddings, in standard deviations of each null.
- We show that GloVe and Word2Vec on the sphere have lower local dimension and greater neighborhood overlap than their covariance-matched nulls, and that δ/diameter and the maximum kNN degree track those nulls. Shuffling the corpus removes most of the local dimension deficit. Shuffled skip-gram reproduces the curvature excess through hubs; the source of that excess is undetermined.

## Repository contents

Note: needs the GloVe and Word2Vec embeddings, and the GloVe toolkit for retraining GloVe.

```

├── reproduce.py        every stage in order
├── check.py            checks on data of known geometry
├── point.py            suite against three nulls on 2000 stratified rows
├── clusters.py         within-cluster, centroid, listing, removal, and sweep analyses
├── calibrate.py        estimators against sample size, and the shrunk null
├── corpus.py           Wikipedia slice and three token-shuffled copies
├── train.py            skip-gram or GloVe on one corpus
├── paper.py            table bodies and figures of the paper
├── estimators.py       statistics of the suite
├── nulls.py            matched nulls and excess tables
├── embeddings.py       loaders and stratified subsets
├── runs.py             run folders and logs
├── outputs/            run records, one family per script
├── requirements.txt    packages
└── README.md
```

## Data

Place the embeddings in `embeddings/`, or pass paths.

- `dolma_300_2024_1.2M.100_combined.txt`, the GloVe 2024 Dolma vectors from `glove.2024.dolma.300d.zip` on the [GloVe page](https://nlp.stanford.edu/projects/glove/).
- `GoogleNews-vectors-negative300.bin`, the Word2Vec Google News vectors from the [word2vec page](https://code.google.com/archive/p/word2vec/), after `gunzip`.
- `corpus.py` streams English Wikipedia (`wikimedia/wikipedia`, configuration `20231101.en`) through `datasets`.
- For retraining GloVe, the [GloVe toolkit](https://github.com/stanfordnlp/GloVe), built with `make`, or with `make CPU_ARCHITECTURE_FLAGS=` where `-march=native` fails.

## Reproducibility

`G.txt` and `W.bin` stand for the GloVe and Word2Vec files.

```
conda create -n matched-null python=3.12
conda activate matched-null
pip install -r requirements.txt
python reproduce.py --stages check --glove-bin ~/GloVe/build
python reproduce.py --stages point,clusters,calibrate --glove G.txt --word2vec W.bin
python reproduce.py --stages corpus,train,shuffled --glove-bin ~/GloVe/build
python reproduce.py --stages paper
```

Training on several threads varies from run to run. On another machine, statistics can move in their last digits, and clusterings can change where distances nearly tie.

## Citation
```bibtex
@misc{quigley2026matchednulltestingwordembedding,
      title={Matched-null testing of word embedding geometry}, 
      author={Daniel Quigley},
      year={2026},
      eprint={2611.40144},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2611.40144}, 
}
```
