# Deep learning image classifier in PyTorch

A small CNN trained on FashionMNIST, 10 clothing classes, 60,000 training images. Two convolution blocks, dropout, Adam, cross-entropy, five epochs, test accuracy measured on the held-out 10,000 image test set every epoch.

Runs on Apple Silicon GPU through MPS when available, CPU otherwise. Dataset downloads free on first run.

Run: pip install -r requirements.txt, then python train.py. The trained weights save to fashion_cnn.pt.

Trained 26 December 2026 on Apple Silicon MPS, five epochs, test accuracy 0.9126.
