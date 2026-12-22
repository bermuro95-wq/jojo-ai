# JOJO AI - Dataset Information

## Dataset

- Name: WikiText-2 Raw
- Repository: Salesforce/wikitext
- Configuration: wikitext-2-raw-v1
- Downloaded split: train
- Rows saved: 23767
- Download date: 2026-12-20 19:41:58 UTC

## Source

Official Hugging Face dataset:
https://huggingface.co/datasets/Salesforce/wikitext

Original research paper:
Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher.
Pointer Sentinel Mixture Models (2016).
https://arxiv.org/abs/1609.07843

## License

Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0).

Source material includes Wikipedia articles. Attribution and applicable
ShareAlike requirements must be respected when using or distributing
derived material.

## Purpose in JOJO AI

This dataset is being used for initial language-model training pipeline
experiments and technical validation.

It contains English Wikipedia-derived text. It is NOT a conversational
instruction dataset and does not teach JOJO how to follow user instructions
or behave like a conversational assistant.

## Dataset split handling

Only the official training split was saved to this directory.

The official validation and test splits were not included. JOJO's training
engine will create its own training and validation split from this file.

## Local file

- train.txt

