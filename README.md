# Graph Convolutional Networks (GCN) from Scratch

A PyTorch reimplementation of the paper **Semi-Supervised Classification with Graph Convolutional Networks** by Thomas N. Kipf and Max Welling (ICLR 2017).

- [Original Paper](https://arxiv.org/abs/1609.02907)
- [Official Implementation](https://github.com/tkipf/gcn)

## Overview

This project aims to reproduce the original GCN architecture and investigate its effectiveness in semi-supervised node classification.

The model is implemented from scratch using PyTorch, without relying on predefined graph convolutional layers such as `GCNConv`. PyTorch Geometric is used for dataset loading.

## Model Architecture

The two-layer GCN follows the propagation rule introduced in the original paper:

$$Z = \mathrm{softmax}(\hat{A}\,\mathrm{ReLU}(\hat{A}XW^{(0)})W^{(1)})$$

The normalized adjacency matrix is defined as:

$$\hat{A}=\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$$

where $\tilde{A}=A+I$.

## Implementation

- Custom Graph Convolution layers
- Symmetric adjacency matrix normalization
- Row-wise feature normalization
- Xavier weight initialization
- Sparse matrix multiplication
- Masked Cross-Entropy Loss
- Masked Accuracy
- First-layer L2 Regularization
- Full-batch training with the Adam optimizer
- Early stopping and best-model restoration
- CPU and CUDA support

## Installation

Install the required dependencies:

```bash
pip install torch torch-geometric numpy matplotlib networkx
```

## Reference

```bibtex
@inproceedings{kipf2017gcn,
  title={Semi-Supervised Classification with Graph Convolutional Networks},
  author={Kipf, Thomas N. and Welling, Max},
  booktitle={International Conference on Learning Representations},
  year={2017}
}
```
