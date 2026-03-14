import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lenet import LeNet
from mlp import MLP
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

os.environ["KERAS_BACKEND"] = "torch"
import keras

# --- data setup ---
BATCH_SIZE = 64

cnn_transform_train = transforms.Compose(
    [
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.1307,), std=(0.3081,)),
    ]
)

cnn_transform_test = transforms.Compose(
    [
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.1325,), std=(0.3105,)),
    ]
)

cnn_mnist_pytorch_training = datasets.MNIST(
    root="./data", train=True, download=True, transform=cnn_transform_train
)
cnn_mnist_pytorch_testing = datasets.MNIST(
    root="./data", train=False, download=True, transform=cnn_transform_test
)

cnn_train_loader = torch.utils.data.DataLoader(
    cnn_mnist_pytorch_training, batch_size=BATCH_SIZE
)
cnn_test_loader = torch.utils.data.DataLoader(
    cnn_mnist_pytorch_testing, batch_size=BATCH_SIZE
)

# ---

mlp_transform_train = transforms.Compose(
    [
        transforms.ToTensor(),
    ]
)


mlp_transform_test = transforms.Compose(
    [
        transforms.ToTensor(),
    ]
)

mlp_mnist_pytorch_training = datasets.MNIST(
    root="./data", train=True, download=True, transform=mlp_transform_train
)
mlp_mnist_pytorch_testing = datasets.MNIST(
    root="./data", train=False, download=True, transform=mlp_transform_test
)

mlp_train_loader = torch.utils.data.DataLoader(
    mlp_mnist_pytorch_training, batch_size=BATCH_SIZE
)
mlp_test_loader = torch.utils.data.DataLoader(
    mlp_mnist_pytorch_testing, batch_size=BATCH_SIZE
)


# --- training and testing loops ---
def train_loop(dataloader, model, batch_size, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss, current = loss.item(), batch * batch_size + len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")


def test_loop(dataloader, model, loss_fn):
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0

    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size
    print(
        f"Test Error: \n Accuracy: {(100 * correct):>0.1f}%, Avg loss: {test_loss:>8f} \n"
    )
    return 100 * correct


def train_loop_pbar_keras(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    n_batches = len(dataloader)
    pbar = keras.utils.Progbar(target=n_batches)
    model.train()
    for batch, (X, y) in enumerate(dataloader, 0):
        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        correct = (pred.argmax(1) == y).type(torch.float).sum().item()
        correct /= len(y)

        pbar.update(batch, values=[("loss", loss), ("acc", correct)])

        if batch + 1 == n_batches:
            pbar.update(n_batches, values=None)


def test_loop_pbar_keras(dataloader, model, loss_fn):
    model.eval()
    n_batches = len(dataloader)
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    pbar = keras.utils.Progbar(target=n_batches)
    test_loss, correct = 0, 0

    with torch.no_grad():
        for batch, (X, y) in enumerate(dataloader, 0):
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

            pbar.update(batch, values=[("loss", test_loss), ("acc", correct)])

            if batch + 1 == n_batches:
                pbar.update(n_batches, values=None)

    test_loss /= num_batches
    correct /= size
    print(
        f"Test Error: \n Accuracy: {(100 * correct):>0.1f}%, Avg loss: {test_loss:>8f} \n"
    )


def train_loop_pbar_tqdm(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for _, (X, y) in tqdm(
        enumerate(dataloader, 0), unit="batch", total=len(dataloader)
    ):
        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()


def test_loop_pbar_tqdm(dataloader, model, loss_fn):
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0

    with torch.no_grad():
        for batch, (X, y) in tqdm(
            enumerate(dataloader, 0), unit="batch", total=len(dataloader)
        ):
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size
    print(
        f"Test Error: \n Accuracy: {(100 * correct):>0.1f}%, Avg loss: {test_loss:>8f} \n"
    )


if __name__ == "__main__":
    # Re-instantiate model
    mlp_model = MLP()
    cnn_model = LeNet()

    # Train the model with progress bar
    loss_fn = nn.CrossEntropyLoss()
    optimizer_mlp = torch.optim.Adam(mlp_model.parameters(), lr=1e-3)
    optimizer_cnn = torch.optim.Adam(cnn_model.parameters(), lr=1e-3)

    epochs = 3

    print("--- MLP ---")
    for t in range(epochs):
        print(f"Epoch {t + 1}/{epochs}")
        train_loop_pbar_tqdm(mlp_train_loader, mlp_model, loss_fn, optimizer_mlp)
        test_loop_pbar_tqdm(mlp_test_loader, mlp_model, loss_fn)

    # print("--- CNN ---")
    # for t in range(epochs):
    #     print(f"Epoch {t + 1}/{epochs}")
    #     train_loop_pbar_keras(cnn_train_loader, cnn_model, loss_fn, optimizer_cnn)
    #     test_loop_pbar_keras(cnn_test_loader, cnn_model, loss_fn)
