# ELEC 425 Labs

Lab work for ELEC 425: classic machine learning methods and a small neural network built from scratch.

**[LABS.md](LABS.md)** explains what each lab does, with diagrams and results.

| Lab | Topic | State |
|-----|-------|-------|
| [Lab 1](lab1-knn-perceptron/) | k-nearest neighbours, perceptron | Python complete |
| [Lab 2](lab2-kmeans/) | k-means clustering | Python and MATLAB complete |
| [Lab 3](lab3-neural-net/) | Feedforward network and backpropagation | Python complete |

## Setup

```bash
pip install -r requirements.txt
```

## Run

Run each script from inside its lab folder, because data files are loaded by relative path.

```bash
cd lab1-knn-perceptron
python knn_demo.py          # k-NN on handwritten digits (k = 10)
python knn_validation.py    # choose k on a validation set, then test
python perceptron_demo.py   # animated perceptron training

cd ../lab2-kmeans
python k_means.py           # animated k-means (k = 3)

cd ../lab3-neural-net
python feedforward_net_sigmoid.py   # train the network, live plot
```

## Layout

```
├── lab1-knn-perceptron/
│   ├── knn.py, knn_demo.py, knn_validation.py
│   ├── perceptron.py, perceptron_demo.py
│   ├── *.m                  MATLAB versions (*_incomplete.m are unfinished starters)
│   └── *.mat                datasets (a1distribs.mat is not used by these scripts)
├── lab2-kmeans/             k_means.py, k_means.m, k_means_main.m, data.mat
├── lab3-neural-net/         network script and one file per building block
├── docs/images/             figures used in LABS.md
├── LABS.md
└── requirements.txt
```

## Notes

- Starter code and datasets were provided by the course.
