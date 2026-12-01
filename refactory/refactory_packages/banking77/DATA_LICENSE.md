# Banking77 data attribution

**Source:** Banking77 dataset, PolyAI Ltd.
Repository: https://github.com/PolyAI-LDN/task-specific-datasets

**Paper:** Casanueva et al. (2020), "Efficient Intent Detection with Dual
Sentence Encoders", arXiv:2003.04807.

**License:** Creative Commons Attribution 4.0 International (CC BY 4.0),
https://creativecommons.org/licenses/by/4.0/

**Modifications:** All 480 items (40 per intent, 12 intents) from the
original test split were selected and converted from CSV to JSONL, with an
added `qid` per item (`tools/make_subset.py` reproduces the file). The message
texts and their labels are unchanged.
