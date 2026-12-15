# Training dataset attribution

FreeAI combines these training sources:

1. The WikiText-2 raw training split, downloaded on first run. It is derived from Wikipedia and provided by Salesforce AI Research under the Creative Commons Attribution-ShareAlike license (CC BY-SA). The downloaded corpus is kept in the local, Git-ignored `data/` folder and is not committed to this repository.
2. Ten small packs in `datasets/coding_*.txt`, a set of original educational examples authored for this project. They are included in the repository under the repository's MIT license.
3. A filtered subset of [BrainboxAI/code-training-il](https://huggingface.co/datasets/BrainboxAI/code-training-il), downloaded from the pinned revision `0a3d26cb06ff546557ebfb5f2b8edb682f18d4e2`. The raw file is about 48 MB and stays in the local, Git-ignored `data/` folder. Asteria keeps 11,079 user/assistant pairs whose combined formatted length is at most 512 characters (about 3.59 million characters total) to better fit its short context window.
4. The 2,255-row `code_dataset_large.jsonl` file from [TGPRO32/Paragon-coding](https://huggingface.co/datasets/TGPRO32/Paragon-coding), pinned to revision `3a38682`. Asteria filters this to 2,048 rows that fit its short context. Its dataset card describes MIT-licensed, original examples across Python, JavaScript, Node.js, Java, C, C++, and Rust. It focuses on sorting, data structures, and string manipulation; many rows are generated variations, so it supplements rather than replaces broader coding material. The 1.37 MB file and formatted copy stay in the local, Git-ignored `data/` folder.

Dataset: [Salesforce WikiText](https://huggingface.co/datasets/Salesforce/wikitext), configuration `wikitext-2-raw-v1`.

Paper: Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher, “Pointer Sentinel Mixture Models,” 2016. [arXiv:1609.07843](https://arxiv.org/abs/1609.07843).

The dataset card identifies `wikitext-2-raw-v1` as CC BY-SA 3.0. The current training split is fetched from its published Parquet file. The repository's MIT license applies to the original coding examples and project code; it does not replace WikiText's terms.

The Code-Training-IL dataset card declares Apache-2.0 and says the set includes filtered examples from NVIDIA OpenCodeInstruct and a TypeScript source set, with upstream terms preserved at record level. NVIDIA OpenCodeInstruct is CC BY 4.0. Keep this attribution and review the linked dataset card and upstream terms before redistributing the data or model weights commercially. The raw dataset itself is not committed to this repository.

The filtered Code-Training-IL examples currently include far more TypeScript prompts than other languages. Asteria's training sampler therefore draws half of its coding sequences from the new multi-language corpus and half from the existing coding corpus. Instruction fine-tuning also limits how many examples it takes from the TypeScript-heavy file.
