# DBD-KD

Dual-Branch Disentangled Knowledge Distillation for Efficient Crack Classification.

## Overview

This repository provides the implementation of DBD-KD, a lightweight knowledge distillation framework for concrete crack classification.

The proposed framework consists of two complementary distillation branches:

- **Frequency-aware branch**: uses frequency-guided feature reweighting to emphasize fine-grained crack appearance and local variations.
- **Spatial-aware branch**: uses spatial masking and feature reconstruction to encourage the student network to learn spatial structures and contextual information.
- **Multi-scale feature adaptation**: aligns teacher and student features with unified spatial resolution and channel dimensions.

The additional distillation modules are used during training and can be removed during inference, allowing the original lightweight student network to be deployed without additional inference overhead.

## Repository Structure

```text
DBD-KD/
├── train_dbdkd.py
├── dataset_utils.py
├── multi_scale_feature.py
├── util.py
├── models/
│   ├── resnet.py
│   ├── mobilenet.py
    └── ...
