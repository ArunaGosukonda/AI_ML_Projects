# Fashion-MNIST Generative Models using PyTorch

## Problem Statement
This project demonstrates the implementation of several deep generative models using the **Fashion-MNIST** dataset in PyTorch. The objective is to understand different approaches to image reconstruction, probabilistic latent space learning, adversarial image generation, and style transfer.

## How to Run
- 1. Install dependencies: 
- ```bash
- pip install -r requirements.txt
- 2. Open `Fashion_MNIST_Generative_Modelling` and run all cells sequentially.

## Dataset
- Fashion-MNIST
The dataset is loaded directly using PyTorch.

```python
from torchvision.datasets import FashionMNIST
```
### Fashion-MNIST Classes

| Label | Class |
|------:|----------------|
|0|T-shirt/Top|
|1|Trouser|
|2|Pullover|
|3|Dress|
|4|Coat|
|5|Sandal|
|6|Shirt|
|7|Sneaker|
|8|Bag|
|9|Ankle Boot|

## Workflow
– Setup & Data Preparation
– Denoising Autoencoder
– Variational Autoencoder
– Conditional GAN
– StyleGAN-lite (AdaIN)
- Results
- Key Observations
- Takeaways

## Models USed

- DAE
- VAE
- CGAN
- AdaIN

Best model is selected quality of the generated Picture. StyleGAN-lite(AdaIN) is the best model.

## Evaluation Metrics

- Learning Rate
- Epochs
- Batch Size

## Output
- figure1_denoising_autoencoder
- figure2_random_samples
- figure3_latent_interpolation
- figure4_latent_traversal
- figure5_cgan_per_class
- figure6_cgan_diversity
- figure7_stylegan_adain_demo