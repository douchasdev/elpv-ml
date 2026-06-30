# Projeto ELPV — LBP + SVM

Este projeto implementa uma abordagem clássica de Visão Computacional para classificação de células fotovoltaicas do dataset ELPV, utilizando pré-processamento de imagens, extração de atributos com LBP e classificação com SVM.

Este README contém apenas as instruções necessárias para instalar e executar o projeto.

---

## Estrutura esperada do projeto

Antes de executar, confira se a estrutura principal está organizada assim:

```text
Projeto-ELPV/
│
├── dataset/
│   ├── images/
│   └── labels.csv
│
├── src/
│   ├── preprocessing.py
│   ├── features.py
│   ├── model.py
│   ├── evaluation.py
│   └── utils.py
│
├── outputs/
│   ├── correct_predictions/
│   └── wrong_predictions/
│
├── main.py
├── requirements.txt
└── README.md
```

A pasta `dataset/images/` deve conter as imagens do dataset ELPV, e o arquivo `dataset/labels.csv` deve conter os rótulos das imagens.

---

## Requisitos

Para executar o projeto, é necessário ter instalado:

- Python 3.10 ou superior;
- pip;
- ambiente virtual, recomendado.

---

## Como executar o projeto

### 1. Abrir o terminal na pasta do projeto

Entre na pasta principal do projeto:

```bash
cd Projeto-ELPV
```

---

### 2. Criar um ambiente virtual

No Windows:

```bash
python -m venv .venv
```

No Linux ou macOS:

```bash
python3 -m venv .venv
```

---

### 3. Ativar o ambiente virtual

No Windows:

```bash
.venv\Scripts\activate
```

No Linux ou macOS:

```bash
source .venv/bin/activate
```

---

### 4. Instalar as dependências

Com o ambiente virtual ativado, execute:

```bash
pip install -r requirements.txt
```

---

### 5. Executar o projeto

Execute o arquivo principal:

```bash
python main.py
```

No Linux ou macOS, caso `python` não funcione, utilize:

```bash
python3 main.py
```

---

## Saídas geradas

Após a execução, os resultados serão salvos na pasta `outputs/`.

A estrutura esperada é:

```text
outputs/
├── confusion_matrix.png
├── metrics.txt
├── correct_predictions/
└── wrong_predictions/
```

Onde:

- `confusion_matrix.png`: matriz de confusão gerada pelo modelo;
- `metrics.txt`: arquivo com Accuracy, Precision, Recall e F1-score;
- `correct_predictions/`: exemplos classificados corretamente;
- `wrong_predictions/`: exemplos classificados incorretamente.

---

## Como verificar os resultados

Depois de rodar o projeto, abra o arquivo:

```text
outputs/metrics.txt
```

Nesse arquivo estarão as principais métricas do modelo:

- Accuracy;
- Precision;
- Recall;
- F1-score.

Também é possível visualizar a matriz de confusão abrindo:

```text
outputs/confusion_matrix.png
```

---
