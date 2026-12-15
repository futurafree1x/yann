import math

# --- forward pass --- 

def sigmoid(x):
    return 1 / (1 + math.exp(-x)) 

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def layer(w, inputs, biases):
    return [sigmoid(dot(row, inputs) + b) for row, b in zip(w, biases)]

def scores_layer(w, inputs, biases):
    return [dot(row, inputs) + b for row, b in zip(w, biases)]

def softmax(scores):
    exp_scores = [math.exp(s) for s in scores]
    total = sum(exp_scores)
    return [e / total for e in exp_scores]

def loss(p, label):
    return -math.log(p[label])


# --- backprop ---


def output_grad(p, label):
    out = []
    for i in range(len(p)):
        if i == label:
            out.append(p[i] - 1)
        else:
            out.append(p[i])
    return out

def hidden_grad(out_grad, w2, hidden):
    grads = []
    for j in range(len(hidden)):
        blame = 0
        for k in range(len(out_grad)):
            blame += out_grad[k] * w2[k][j]   # down column j of w2
        slope = hidden[j] * (1 - hidden[j])   # sigmoids slope at this neuron
        grads.append(blame * slope)
    return grads

def weight_grads(neuron_grads, inputs):
    return [[g * x for x in inputs] for g in neuron_grads]


# --- gradient descent ---


def upd_matrix(w, gw, lr):
    for i in range(len(w)):
        for j in range(len(w[i])):
            w[i][j] -= lr * gw[i][j]

def upd_vector(b, gb, lr):
    for i in range(len(b)):
        b[i] -= lr * gb[i]

