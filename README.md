# Week 2: Deep Learning Models

This repository contains the work completed during **Week 2 of the AI/ML Internship Program**. The focus of this week was understanding neural networks, building models with PyTorch, reducing overfitting through regularization, and applying transfer learning using Hugging Face Transformers.

Three main deep learning model projects were completed:

1. Titanic Survival Neural Network
2. Regularized Titanic Neural Networks
3. Hugging Face Sentiment Classification Model

---

## Technologies Used

- Python
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Hugging Face Transformers
- Hugging Face Datasets
- TensorBoard
- Google Colab
- Jupyter Notebook

---

# Model 1: Titanic Survival Neural Network

## Objective

The objective of this model was to predict whether a passenger survived the Titanic disaster using a feed-forward neural network built with PyTorch.

This is a binary classification problem:

- `0` = Passenger did not survive
- `1` = Passenger survived

## Dataset Features

The model uses passenger information such as:

- Passenger class
- Sex
- Age
- Number of siblings or spouses
- Number of parents or children
- Fare
- Port of embarkation

The target variable is:

```text
Survived
```

## Data Preprocessing

The preprocessing steps included:

- Removing unnecessary columns
- Handling missing values
- Encoding categorical variables
- Converting the processed data into tensors
- Splitting the data into training and testing sets
- Scaling numerical features

## Neural Network Architecture

The Titanic neural network contains:

```text
Input Layer
    ↓
Linear Layer: input features → 16 neurons
    ↓
ReLU Activation
    ↓
Linear Layer: 16 → 8 neurons
    ↓
ReLU Activation
    ↓
Linear Layer: 8 → 1 neuron
    ↓
Sigmoid Activation
```

The model was implemented using PyTorch:

```python
class TitanicNN(nn.Module):
    def __init__(self, input_size):
        super(TitanicNN, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)
```

## Training Configuration

- Loss function: Binary Cross-Entropy Loss
- Optimizer: Adam
- Learning rate: `0.001`
- Task type: Binary classification

```python
criterion = nn.BCELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)
```

## Evaluation Metrics

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1 score
- Training loss
- Test loss

The initial Titanic neural network achieved approximately:

| Metric | Score |
|---|---:|
| Accuracy | 0.7989 |
| Precision | 0.7895 |
| Recall | 0.6522 |
| F1 Score | 0.7143 |

## Generated Files

```text
results/
├── titanic_nn_metrics.csv
└── titanic_nn_loss_curve.png
```

### `titanic_nn_metrics.csv`

Contains the evaluation metrics produced by the Titanic neural network.

### `titanic_nn_loss_curve.png`

Displays how the training loss changed across epochs.

---

# Model 2: Regularized Titanic Neural Networks

## Objective

The objective of this experiment was to understand overfitting and compare different neural-network regularization techniques.

Several versions of the Titanic neural network were trained using the same dataset and preprocessing steps.

## Models Compared

### 1. Basic Neural Network

The baseline model contains fully connected layers and ReLU activation functions without any additional regularization.

```text
Input
  ↓
Linear Layer
  ↓
ReLU
  ↓
Linear Layer
  ↓
ReLU
  ↓
Output
```

This model provides a baseline against which the improved models can be compared.

### 2. Dropout Neural Network

Dropout randomly disables a percentage of neurons during training.

```python
nn.Dropout(0.3)
```

This prevents the model from becoming overly dependent on individual neurons and can improve its ability to generalize to unseen data.

### 3. Batch-Normalization Neural Network

Batch normalization normalizes the values passing through hidden layers.

```python
nn.BatchNorm1d(32)
```

Its benefits include:

- More stable training
- Faster convergence
- Reduced sensitivity to weight initialization
- Improved gradient flow

### 4. Dropout and Batch-Normalization Neural Network

This model combines both techniques:

```text
Linear Layer
    ↓
Batch Normalization
    ↓
ReLU
    ↓
Dropout
```

The purpose was to determine whether combining dropout and batch normalization improves test performance.

## Model Classes

The regularization experiment compared:

```text
BasicNN
DropoutNN
BatchNormNN
DropoutBatchNormNN
```

## Comparison Metrics

Each model was compared using:

- Training accuracy
- Validation accuracy
- Test accuracy
- Precision
- Recall
- F1 score
- Training loss
- Validation loss
- Generalization performance

## Generated File

```text
results/
└── regularization_metrics_comparison.csv
```

### `regularization_metrics_comparison.csv`

This file contains the performance of all regularization models in a single table, making it easier to compare the baseline model with the improved models.

## Key Learning

A model with the highest training accuracy is not always the best model.

A better model should perform well on both:

- Training data
- Unseen validation or test data

Dropout and batch normalization can help reduce the difference between training and validation performance.

---

# Model 3: Hugging Face Sentiment Classification

## Objective

The objective of this model was to classify text reviews as either positive or negative using a pretrained Transformer model from Hugging Face.

The model predicts:

```text
0 = NEGATIVE
1 = POSITIVE
```

## Dataset

The sentiment model uses movie-review text containing:

- Review text
- Sentiment label

Each review is classified as either positive or negative.

## Pretrained Model

The project uses:

```text
distilbert/distilbert-base-uncased
```

DistilBERT is a smaller and faster version of BERT that retains much of BERT's language-understanding ability.

Instead of training a language model completely from the beginning, the pretrained DistilBERT model was fine-tuned for sentiment classification.

## Tokenization

Text cannot be passed directly into a Transformer model. The tokenizer converts sentences into numerical tokens.

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert/distilbert-base-uncased"
)
```

The tokenizer performs:

- Text splitting
- Token-to-ID conversion
- Padding
- Truncation
- Attention-mask creation

## Dynamic Padding

A data collator was used to dynamically pad the text in each batch.

```python
from transformers import DataCollatorWithPadding

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)
```

Dynamic padding reduces unnecessary computation by padding each batch only to the length of its longest sentence.

## Model Configuration

```python
id2label = {
    0: "NEGATIVE",
    1: "POSITIVE"
}

label2id = {
    "NEGATIVE": 0,
    "POSITIVE": 1
}
```

The classification model was loaded using:

```python
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert/distilbert-base-uncased",
    num_labels=2,
    id2label=id2label,
    label2id=label2id
)
```

## Transfer Learning

The sentiment classifier demonstrates transfer learning.

DistilBERT was already trained on a large collection of English text. The pretrained knowledge was then adapted to the smaller sentiment dataset.

This approach provides several advantages:

- Less training data is required
- Training is faster
- Better language understanding
- Better performance than training from scratch

## Evaluation Metrics

The sentiment classifier was evaluated using:

- Accuracy
- Precision
- Recall
- F1 score
- Training loss
- Validation loss

## Example Prediction

Input:

```text
This movie was excellent and the performances were amazing.
```

Expected result:

```text
POSITIVE
```

Input:

```text
The movie was boring and the story was disappointing.
```

Expected result:

```text
NEGATIVE
```

## Model Storage

The trained Hugging Face model can generate a large folder or ZIP file, such as:

```text
huggingface_sentiment_model/
huggingface_sentiment_model.zip
```

The ZIP file may exceed GitHub's regular file-size limit. Therefore, large trained-model files are excluded from the repository through `.gitignore`.

The model can be recreated by running the sentiment-analysis notebook.

---

# Notebook Description

## `01_pytorch_basics.ipynb`

Introduces the main PyTorch concepts:

- Tensors
- Tensor shapes
- Mathematical operations
- Gradients
- Automatic differentiation
- Neural-network modules
- Forward propagation
- Loss calculation
- Optimizers

## `02_titanic_neural_network.ipynb`

Builds and evaluates the main Titanic survival neural network.

Main tasks:

- Dataset preprocessing
- Tensor conversion
- Neural-network construction
- Training loop
- Prediction
- Metric calculation
- Loss visualization

## `03_overfitting_regularization_experiments.ipynb`

Compares different approaches for reducing overfitting:

- Basic neural network
- Dropout
- Batch normalization
- Dropout with batch normalization

## `04_huggingface_sentiment_analysis.ipynb`

Builds a Transformer-based sentiment classifier using:

- Hugging Face datasets
- DistilBERT tokenizer
- Dynamic padding
- Transformer fine-tuning
- Sentiment predictions

---
