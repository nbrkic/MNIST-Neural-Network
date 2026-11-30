# MNIST-Neural-Network

Prepoznavanje rukom pisanih cifara (0–9) pomoću neuronske mreže napisane od nule u NumPy-ju, bez biblioteka za mašinsko učenje. Projekat iz predmeta Inteligentni sistemi.

## Podaci

Skup [MNIST](https://en.wikipedia.org/wiki/MNIST_database) u CSV formatu: 60.000 slika za trening i 10.000 za test. Svaka slika je 28 × 28 piksela u nijansama sive. Prva kolona je tačna cifra, a ostale 784 kolone su pikseli.

Fajlovi su kompresovani (`.csv.gz`) zbog GitHub ograničenja veličine. Ne treba ih raspakivati, jer ih `np.loadtxt` čita direktno.

## Arhitektura

| Sloj     | Broj neurona | Aktivacija |
|----------|--------------|------------|
| Ulazni   | 784          | –          |
| Skriveni | 128          | ReLU       |
| Izlazni  | 10           | Softmax    |

Ukupno 101.770 parametara.

## Trening

- Normalizacija piksela na opseg [0, 1]
- He inicijalizacija težina, biasi kreću od nule, `seed = 1`
- Funkcija greške: cross-entropy
- Batch gradient descent: 500 iteracija, learning rate 0,5

Propagacija unapred i unazad implementirane su ručno.

## Rezultati

| Skup    | Tačnost | Greške          |
|---------|---------|-----------------|
| Trening | 96,54%  | 2.076 od 60.000 |
| Test    | 96,13%  | 387 od 10.000   |

Mreža najčešće meša cifre 4 i 9.

## Pokretanje

Potrebni su Python 3, NumPy i Matplotlib.

```bash
git clone https://github.com/nbrkic/MNIST-Neural-Network.git
cd MNIST-Neural-Network
pip install numpy matplotlib
python neural_network.py
```

Skript se pokreće iz foldera projekta, jer koristi relativne putanje.

Program ispisuje tačnost na test skupu i redom prikazuje:

1. grešku i tačnost tokom treninga,
2. konfuzionu matricu,
3. primere predikcija,
4. pogrešno klasifikovane primere.

Sledeći grafikon se pojavljuje kada se prethodni prozor zatvori.

## Ponovno treniranje

Ako postoji `trained_model.npz`, model se samo učitava. Za novi trening obrišite ili preimenujte taj fajl, pa ponovo pokrenite skript.

## Struktura projekta

```
├── neural_network.py        # ceo kod: podaci, mreža, trening, evaluacija, grafikoni
├── trained_model.npz        # istrenirani parametri
└── data/
    ├── mnist_train.csv.gz
    └── mnist_test.csv.gz
```

## Moguća poboljšanja

- Mini-batch gradient descent
- Validacioni skup za izbor hiperparametara
- Regularizacija
- Konvoluciona neuronska mreža
