import numpy as np
import matplotlib.pyplot as plt
import os

# UCITAVANJE I PRIPREMA PODATAKA

train_data = np.loadtxt("data/mnist_train.csv.gz", delimiter=",", skiprows=1)
test_data = np.loadtxt("data/mnist_test.csv.gz", delimiter=",", skiprows=1)

# Odvajanje labela (prva kolona) od piksela (ostalih 784 kolona)
Y_train = train_data[:, 0]
X_train = train_data[:, 1:]

Y_test = test_data[:, 0]
X_test = test_data[:, 1:]

# Normalizacija piksela iz opsega [0, 255] u [0, 1]
X_train = X_train / 255.0
X_test = X_test / 255.0

# Transponovanje: svaka kolona postaje jedna slika 
X_train = X_train.T
X_test = X_test.T


def one_hot(Y):
    """Pretvara vektor labela (npr. [5, 0, 3]) u one-hot matricu oblika (10, broj_primera)."""
    one_hot_Y = np.zeros((Y.size, 10))
    one_hot_Y[np.arange(Y.size), Y.astype(int)] = 1
    return one_hot_Y.T


Y_train_onehot = one_hot(Y_train)

# 2. INICIJALIZACIJA PARAMETARA MREZE
# Arhitektura: 784 (ulaz) -> 128 (skriveni sloj, ReLU) -> 10 (izlaz, softmax)

np.random.seed(1)


def init_params():
    """He inicijalizacija tezina (pogodna za ReLU); biasi krecu od nule."""
    W1 = np.random.randn(128, 784) * np.sqrt(2.0 / 784)
    b1 = np.zeros((128, 1))

    W2 = np.random.randn(10, 128) * np.sqrt(2.0 / 128)
    b2 = np.zeros((10, 1))

    return W1, b1, W2, b2


# 3. FORWARD PROPAGATION

def relu(Z):
    return np.maximum(0, Z)


def softmax(Z):
    expZ = np.exp(Z - np.max(Z, axis=0, keepdims=True))  # radi numericke stabilnosti
    return expZ / np.sum(expZ, axis=0, keepdims=True)


def forward_prop(W1, b1, W2, b2, X):
    Z1 = W1.dot(X) + b1
    A1 = relu(Z1)
    Z2 = W2.dot(A1) + b2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2



# 4. FUNKCIJA GRESKE I METRIKE

def compute_loss(A2, Y_onehot):
    """Cross-entropy loss."""
    m = Y_onehot.shape[1]
    epsilon = 1e-8  # sprecava log(0)
    return -np.sum(Y_onehot * np.log(A2 + epsilon)) / m


def get_predictions(A2):
    """Za svaki primer vraca indeks klase sa najvecom verovatnocom (predvidjenu cifru)."""
    return np.argmax(A2, axis=0)


def get_accuracy(predictions, Y):
    return np.sum(predictions == Y) / Y.size



# 5. BACKWARD PROPAGATION


def relu_derivative(Z):
    return (Z > 0).astype(float)


def backward_prop(Z1, A1, A2, W2, X, Y_onehot):
    m = X.shape[1]

    # Gradijent izlaznog sloja (softmax + cross-entropy se lepo pojednostavi)
    dZ2 = A2 - Y_onehot
    dW2 = (1 / m) * dZ2.dot(A1.T)
    db2 = (1 / m) * np.sum(dZ2, axis=1, keepdims=True)

    # Prosledjivanje greske unazad kroz W2 do skrivenog sloja
    dA1 = W2.T.dot(dZ2)
    dZ1 = dA1 * relu_derivative(Z1)

    dW1 = (1 / m) * dZ1.dot(X.T)
    db1 = (1 / m) * np.sum(dZ1, axis=1, keepdims=True)

    return dW1, db1, dW2, db2



# 6. GRADIENT DESCENT I TRENING PETLJA


def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, learning_rate):
    W1 = W1 - learning_rate * dW1
    b1 = b1 - learning_rate * db1
    W2 = W2 - learning_rate * dW2
    b2 = b2 - learning_rate * db2
    return W1, b1, W2, b2


def gradient_descent(X, Y, Y_onehot, iterations, learning_rate):
    W1, b1, W2, b2 = init_params()

    loss_history = []
    accuracy_history = []

    for i in range(iterations):
        Z1, A1, Z2, A2 = forward_prop(W1, b1, W2, b2, X)
        dW1, db1, dW2, db2 = backward_prop(Z1, A1, A2, W2, X, Y_onehot)
        W1, b1, W2, b2 = update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, learning_rate)

        if i % 10 == 0:
            loss = compute_loss(A2, Y_onehot)
            predictions = get_predictions(A2)
            accuracy = get_accuracy(predictions, Y)

            loss_history.append(loss)
            accuracy_history.append(accuracy)

            print(f"Iteracija {i}: Loss = {loss:.4f}, Tacnost = {accuracy:.4f}")

    return W1, b1, W2, b2, loss_history, accuracy_history


# 7. TRENIRANJE MODELA

MODEL_PATH = "trained_model.npz"

if os.path.exists(MODEL_PATH):
    print("Pronadjen sacuvan model, ucitavanje umesto treniranja...")
    saved = np.load(MODEL_PATH)
    W1, b1, W2, b2 = saved["W1"], saved["b1"], saved["W2"], saved["b2"]
    loss_history = saved["loss_history"]
    accuracy_history = saved["accuracy_history"]
else:
    print("Nema sacuvanog modela, treniranje...")
    W1, b1, W2, b2, loss_history, accuracy_history = gradient_descent(X_train, Y_train, Y_train_onehot, iterations=500, learning_rate=0.5)
    np.savez(MODEL_PATH, W1=W1, b1=b1, W2=W2, b2=b2, loss_history=loss_history, accuracy_history=accuracy_history)


# 8. EVALUACIJA NA TEST SKUPU


def make_predictions(X, W1, b1, W2, b2):
    _, _, _, A2 = forward_prop(W1, b1, W2, b2, X)
    return get_predictions(A2)


test_predictions = make_predictions(X_test, W1, b1, W2, b2)
test_accuracy = get_accuracy(test_predictions, Y_test)
print("Tacnost na test skupu:", test_accuracy)



# 9. VIZUALIZACIJA REZULTATA


iterations_axis = np.arange(len(loss_history)) * 10  # belezi na svakih 10 iteracija

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(iterations_axis, loss_history)
plt.xlabel("Iteracija")
plt.ylabel("Loss")
plt.title("Kriva greske tokom treninga")

plt.subplot(1, 2, 2)
plt.plot(iterations_axis, accuracy_history)
plt.xlabel("Iteracija")
plt.ylabel("Tacnost")
plt.title("Tacnost kroz trening")

plt.tight_layout()
plt.show()


def show_predictions(X, Y, predictions, indices, title=""):
    plt.figure(figsize=(15, 6))
    for plot_i, idx in enumerate(indices):
        plt.subplot(2, 5, plot_i + 1)
        image = X[:, idx].reshape(28, 28)
        plt.imshow(image, cmap='gray')

        predicted = predictions[idx]
        actual = int(Y[idx])
        color = "green" if predicted == actual else "red"

        plt.title(f"P: {predicted}, T: {actual}", color=color)
        plt.axis('off')

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(predictions, Y, num_classes=10):
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for true_label, pred_label in zip(Y.astype(int), predictions):
        matrix[true_label, pred_label] += 1

    accuracy = get_accuracy(predictions, Y)
    num_wrong = np.sum(predictions != Y)
    num_total = Y.size

    plt.figure(figsize=(8, 7))
    plt.imshow(matrix, cmap="Blues")
    plt.colorbar(label="Broj primera")
    plt.xlabel("Predvidjena cifra")
    plt.ylabel("Tacna cifra")
    plt.title(
        f"Konfuziona matrica\n"
        f"Tacnost: {accuracy * 100:.2f}%   |   Greske: {num_wrong}/{num_total} ({100 * num_wrong / num_total:.2f}%)"
    )
    plt.xticks(range(num_classes))
    plt.yticks(range(num_classes))

    for i in range(num_classes):
        for j in range(num_classes):
            text_color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            plt.text(j, i, matrix[i, j], ha="center", va="center", color=text_color)

    plt.show()

plot_confusion_matrix(test_predictions, Y_test)

show_predictions(X_test, Y_test, test_predictions, range(10), title="Primeri predikcija")

wrong_indices = np.where(test_predictions != Y_test)[0]
print(f"Broj pogresnih predikcija: {len(wrong_indices)} od {len(Y_test)} ({100 * len(wrong_indices) / len(Y_test):.2f}% greske)")
show_predictions(X_test, Y_test, test_predictions, wrong_indices[:10], title="Pogresno klasifikovani primeri")
