# Yet Another Neural Network

A small neural network that learns to read handwritten digits - written from the ground up in Python without 
NumPy or PyTorch. It's pretty slow, but every step is visible, and building it was a great exercise.

The network itself is a 2-layer MLP trained with SGD on a cross-entropy loss: ` 784 pixels -> 32 hidden neurons (sigmoid) -> 10 outputs (softmax) `.

### Data

The data used is the MNIST dataset in .csv format, downloaded from [here](https://pjreddie.com/projects/mnist-in-csv/) . For this project,
it's put in a `data/` folder. 

Each of the rows are a label followed by the pixel values (0 - 255) for a given 28x28 image.

### Training

Only Python 3 is needed

```
python train.py
```
This trains on 1,000 images for 3 epochs then tests on 500 images the network has never seen, taking around 20 seconds.
```
before training: test accuracy 0.084
epoch 1 | train accuracy 0.778 | test accuracy 0.674
epoch 2 | train accuracy 0.869 | test accuracy 0.786
epoch 3 | train accuracy 0.912 | test accuracy 0.794
```
Before training, the network's only guessing, so it gets about 10% right. After 3 epochs it correctly reads ~79% of digits it hasn't seen before.

The starting weights use a fixed seed `rnd.seed(0)`, so these numbers can be reproduced exactly - in my tests other seeds landed somewhere between 77% and 80%. 

By epoch 3 train accuracy climbs but the test accuracy almost stops improving - so it's starting to overfit. The next stage is to train it on a larger portion of the dataset!



