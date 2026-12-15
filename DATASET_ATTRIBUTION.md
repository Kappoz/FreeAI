# Training dataset attribution

FreeAI downloads the WikiText-2 raw training split at first run. The dataset is derived from Wikipedia and provided by Salesforce AI Research under the Creative Commons Attribution-ShareAlike license (CC BY-SA). The downloaded corpus is kept in the local, Git-ignored `data/` folder and is not committed to this repository.

Dataset: [Salesforce WikiText](https://huggingface.co/datasets/Salesforce/wikitext), configuration `wikitext-2-raw-v1`.

Paper: Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher, “Pointer Sentinel Mixture Models,” 2016. [arXiv:1609.07843](https://arxiv.org/abs/1609.07843).

The dataset card identifies `wikitext-2-raw-v1` as CC BY-SA 3.0. The current training split is fetched from its published Parquet file. This repo provides a separate MIT license for its own code; that license does not replace the dataset's terms.
