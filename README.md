# Segmentation Transformer (SETR) implementation

## Overview

- Paper: https://arxiv.org/abs/2012.15840 (2020)
- Implementation in Kaggle notebook: https://www.kaggle.com/code/thaimeuu/segmentation-transformer-setr

## Description

- Goal: Implement SETR in PyTorch (make sure everything works correctly, with or without high performance)
- Dataset: CamVid
- Metric: mIOU

![alt text](images/camvid.png)

Figure: CamVid dataset

## Result

- SGD + momentum 0.9 (tried AdamW but didn't work)
- Cross Entropy Loss
- Architectural choices
    - img_size=480,
    - patch_size=16,
    - in_chans=3,
    - num_classes=32,
    - embed_dim=256,
    - depth=4,
    - num_heads=8
- Params: 5,957,408
- mIOU: 34%

![alt text](images/epoch10.png)

Figure: epoch 10 prediction

![alt text](images/epoch40.png)

Figure: epoch 40 prediction

![alt text](images/epoch70.png)

Figure: epoch 70 prediction

![alt text](images/epoch100.png)

Figure: epoch 100 prediction

![alt text](images/stronger.png)

Figure: Some example prediction