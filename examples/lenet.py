"""
From: From: https://en.wikipedia.org/wiki/LeNet

LeNet:
  Image: 28 (height) x 28 (width) x 1 (channel)
                        |
                        v
                     Sigmoid
                        |
                        v
  Convolution: 5x5 kernel, 2 padding: 28x28x6
                        |
                        v
  Avg. Pool: 2x2 kernel, 2 stride: 14x14x6
                        |
                        v
  Convolution: 5x5 kernel, no padding: 10x10x16
                        |
                        v
                     Sigmoid
                        |
                        v
  Avg Pool: 2x2 kernel, 2 stride: 5x5x16
                        |
                        v
                     Flatten
                        |
                        v
  Dense: 120 fully connected neurons
                        |
                        v
                     Sigmoid
                        |
                        v
  Dense: 84 fully connected neurons
                        |
                        v
                     Sigmoid
                        |
                        v
  Dense: 10 fully connected neurons
                        |
                        v
                     Softmax
                        |
                        v
  Output: 1 of 10 classes
"""

# print(f"Epoch {t + 1}\n-------------------------------")
# print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")
# print(f"Test Error: \n Accuracy: {(100 * correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")
