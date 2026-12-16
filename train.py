import random as rnd
import nn
from util import load_data
import json
 
rnd.seed(0)   # same 'random' starting weights every run so results are reproducible


n_hidden = 32 # num of hidden neurons

w1 = [[rnd.uniform(-0.1, 0.1) for _ in range(784)] for _ in range(n_hidden)]
w2 = [[rnd.uniform(-0.1, 0.1) for _ in range(n_hidden)] for _ in range(10)]
b1 = [0.0] * n_hidden
b2 = [0.0] * 10


def forward(image):
    hidden = nn.layer(w1, image, b1)
    scores = nn.scores_layer(w2, hidden, b2)
    return nn.softmax(scores)


def backward(image, label):
    # forward pass again
    hidden = nn.layer(w1, image, b1)
    p = nn.softmax(nn.scores_layer(w2, hidden, b2))

    # backward pass - start at loss and pass blame back 
    og = nn.output_grad(p, label)
    hg = nn.hidden_grad(og, w2, hidden)
    gw1 = nn.weight_grads(hg, image)
    gw2 = nn.weight_grads(og, hidden)

    return gw1, hg, gw2, og    # gw1, gb1, gw2, gb2 


def predict(image):
    output = forward(image)
    return output.index(max(output))


def accuracy(images, labels):
    correct = 0
    for image, label in zip(images, labels):
        if predict(image) == label:
            correct += 1
    return correct / len(images)


# --- run ---


train_images, train_labels = load_data("data/mnist_train.csv", 10000)
test_images, test_labels = load_data("data/mnist_test.csv", 1000)
learning_rate = 0.1

print("before training: test accuracy", accuracy(test_images, test_labels))

for epoch in range(3):
    for image, label in zip(train_images, train_labels):
        gw1, gb1, gw2, gb2 = backward(image, label)
        # nudge every weight and bias a small step downhill
        nn.upd_matrix(w1, gw1, learning_rate)
        nn.upd_vector(b1, gb1, learning_rate)
        nn.upd_matrix(w2, gw2, learning_rate)
        nn.upd_vector(b2, gb2, learning_rate)

    print("epoch", epoch + 1,
          "| train accuracy", accuracy(train_images, train_labels),
          "| test accuracy", accuracy(test_images, test_labels))

with open("parameters.json", "w") as f:
    json.dump({"w1": w1, "b1": b1, "w2": w2, "b2": b2}, f)
print("saved parameters.json")
