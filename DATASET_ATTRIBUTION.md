# Training dataset attribution

FreeAI combines two training sources:

1. The WikiText-2 raw training split, downloaded on first run. It is derived from Wikipedia and provided by Salesforce AI Research under the Creative Commons Attribution-ShareAlike license (CC BY-SA). The downloaded corpus is kept in the local, Git-ignored `data/` folder and is not committed to this repository.
2. Ten small packs in `datasets/coding_*.txt`, a set of original educational examples authored for this project. They are included in the repository under the repository's MIT license.

Dataset: [Salesforce WikiText](https://huggingface.co/datasets/Salesforce/wikitext), configuration `wikitext-2-raw-v1`.

Paper: Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher, “Pointer Sentinel Mixture Models,” 2016. [arXiv:1609.07843](https://arxiv.org/abs/1609.07843).

The dataset card identifies `wikitext-2-raw-v1` as CC BY-SA 3.0. The current training split is fetched from its published Parquet file. The repository's MIT license applies to the original coding examples and project code; it does not replace WikiText's terms.
