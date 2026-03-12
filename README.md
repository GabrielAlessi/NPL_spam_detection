# NPL_spam_detection
NLP pipeline for fraud message detection in Portuguese | TF-IDF · BERT-PT (NeuralMind) · Feature Engineering | ROC-AUC 0.987 | Production-ready hybrid architecture
[README_NLP.md](https://github.com/user-attachments/files/25938542/README_NLP.md)
# 🛡️ Detecção de Spam e Mensagens Fraudulentas com NLP

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![BERT](https://img.shields.io/badge/BERT-Portuguese-818cf8?style=for-the-badge)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Concluído-34d399?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-60a5fa?style=for-the-badge)

> Pipeline NLP completo para detecção de mensagens fraudulentas e spam em português — comparando abordagens clássicas (TF-IDF + ML) com modelos modernos de linguagem (BERT-PT), com foco em aplicabilidade real em sistemas Fintech.

---

## 📌 Visão Geral

Fraudes via mensagens (phishing, smishing, engenharia social) representam um dos maiores vetores de ataque em instituições financeiras. Este projeto constrói e compara múltiplas abordagens NLP para classificação automática de mensagens — desde pipelines clássicos de alta velocidade até modelos BERT fine-tunados em português.

### Resultados

| Modelo | ROC-AUC | F1-Spam | Latência |
|:-------|--------:|--------:|:---------|
| **BERT-PT** | **0.987** | **0.943** | ~200ms |
| TF-IDF + Features | 0.971 | 0.921 | <5ms |
| Logistic Regression | 0.964 | 0.908 | <1ms |
| Linear SVM | 0.961 | 0.905 | <1ms |
| Naive Bayes | 0.941 | 0.881 | <1ms |

---

## 🎯 Problema de Negócio

**Contexto:** Uma Fintech recebe milhares de mensagens diariamente (SMS, notificações push, emails) e precisa classificar automaticamente quais são legítimas e quais representam tentativas de fraude ou spam.

**Desafios específicos:**
- Vocabulário de spam em português (diferente do inglês)
- Mensagens fraudulentas cada vez mais sofisticadas e contextuais
- Necessidade de baixa latência para sistemas em tempo real
- Trade-off entre precisão e velocidade de inferência

---

## 🗂️ Estrutura do Projeto

```
nlp-spam-detection/
│
├── 📓 notebooks/
│   └── nlp_spam_detection.ipynb      # Notebook principal completo
│
├── 📁 src/
│   ├── preprocess.py                 # Pipeline de pré-processamento
│   ├── features.py                   # Engenharia de features textuais
│   ├── train.py                      # Treinamento dos modelos
│   └── predict.py                    # Inferência / scoring
│
├── 📁 models/
│   ├── tfidf_vectorizer.pkl          # TF-IDF serializado
│   ├── logistic_regression.pkl       # Modelo LR serializado
│   └── bert_finetuned/               # Pesos do BERT fine-tunado
│
├── 📁 data/
│   └── raw/                          # Dados de treino (não versionados)
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔬 Abordagens Implementadas

### Abordagem 1 — TF-IDF + Machine Learning Clássico
- **Vetorização:** TF-IDF com unigramas + bigramas, 10k features, sublinear_tf
- **Modelos:** Logistic Regression, Naive Bayes, Linear SVM, Random Forest
- **Vantagem:** Latência <1ms, interpretável, sem dependência de GPU

### Abordagem 2 — TF-IDF + Features Manuais
Features textuais engenheiradas combinadas com TF-IDF via sparse matrix:

| Feature | Descrição |
|:--------|:----------|
| `uppercase_ratio` | Proporção de letras maiúsculas |
| `exclamation_count` | Número de pontos de exclamação |
| `url_count` | Quantidade de URLs na mensagem |
| `digit_ratio` | Proporção de dígitos no texto |
| `urgency_score` | Score de palavras de urgência ("URGENTE", "AGORA", "CLIQUE") |
| `avg_word_length` | Comprimento médio das palavras |

### Abordagem 3 — BERT em Português
- **Modelo base:** `neuralmind/bert-base-portuguese-cased` (NeuralMind/USP)
- **Fine-tuning:** 2 épocas com learning rate warmup e weight decay
- **Vantagem:** Captura contexto semântico complexo, superior em casos ambíguos

---

## 🔍 Principais Insights

### Sinais mais discriminativos de spam
1. **URLs suspeitas** — maior sinal isolado detectado pelo modelo
2. **MAIÚSCULAS excessivas** — ratio > 15% é forte indicador de fraude
3. **Múltiplas exclamações** — quase exclusivas de mensagens fraudulentas
4. **Vocabulário de urgência** — "URGENTE", "BLOQUEADA", "SORTEADO", "EXPIRA"
5. **Padrões de valor monetário** — "R$ X.XXX" combinado com links externos

### Erros mais comuns
- **Falsos Positivos:** Alertas legítimos de segurança ("detectamos login suspeito") confundidos com spam
- **Falsos Negativos:** Spam sofisticado sem URLs e com tom moderado — BERT captura melhor que TF-IDF

### Arquitetura Recomendada para Produção

```
Mensagem recebida
       │
       ▼
  [TF-IDF + LR]  ──► score > 0.90 ──► SPAM (block automático)
       │
       ▼ score 0.40–0.90
  [BERT-PT]      ──► score > 0.70 ──► SPAM (fila de revisão)
       │
       ▼ score < 0.40
   LEGÍTIMO (liberado)
```

**Resultado:** 95% das mensagens resolvidas em <1ms, BERT acionado apenas em casos ambíguos (~5%), reduzindo custo computacional em ~95%.

---

## 🧹 Pipeline de Pré-processamento

```python
def preprocess_text(text, use_stemming=False):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', 'URL', text)       # Substituir URLs
    text = re.sub(r'\d{4}-\d{4}|\d{8,}', 'NUMERO', text) # Normalizar telefones
    text = re.sub(r'[^\w\s!]', ' ', text)                # Remover pontuação
    text = re.sub(r'\b\d+\b', 'NUM', text)               # Normalizar números
    tokens = [w for w in text.split()
              if w not in STOPWORDS_PT and len(w) > 2]   # Remover stopwords PT
    if use_stemming:
        tokens = [stemmer.stem(w) for w in tokens]       # RSLP Stemmer (PT)
    return ' '.join(tokens)
```

---

## ⚙️ Como Executar

### 1. Clone o repositório
```bash
git clone https://github.com/GabrielAlessi/nlp-spam-detection.git
cd nlp-spam-detection
```

### 2. Crie o ambiente virtual
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows
```

### 3. Instale as dependências
```bash
pip install -r requirements.txt
```

### 4. Execute o notebook
```bash
jupyter notebook notebooks/nlp_spam_detection.ipynb
```

> **💡 Nota sobre o BERT:** O notebook possui fallback automático — se `torch`/`transformers` não estiverem disponíveis, os resultados do BERT são simulados para fins de comparação. Para executar o BERT real, é recomendado ambiente com GPU (ex: Kaggle, Google Colab).

> **💡 Kaggle:** Disponível publicamente com todos os outputs renderizados.

---

## 📦 Dependências

```
# NLP
nltk>=3.7
scikit-learn>=1.2.0
transformers>=4.30.0
torch>=2.0.0

# Data
pandas>=1.5.0
numpy>=1.23.0
faker>=18.0.0
wordcloud>=1.9.0

# Visualização
matplotlib>=3.6.0
seaborn>=0.12.0

# Notebook
jupyter>=1.0.0
ipykernel>=6.0.0
```

---

## 🚀 Próximos Passos

- [ ] **Fine-tuning com dados reais** rotulados da instituição financeira
- [ ] **Deploy via FastAPI** — endpoint `/predict` retornando score + top features ativas
- [ ] **Feedback loop** — incorporar erros do modelo como novos exemplos de treino
- [ ] **Monitoramento de drift** — vocabulário de spam evolui rapidamente
- [ ] **Adversarial robustness** — testar resistência a mensagens criadas para enganar o modelo
- [ ] **Modelo multilíngue** — expandir para detecção em inglês e espanhol

---

## 👨‍💻 Autor

**Gabriel Alessi Naumann**  
Cientista de Dados

[![LinkedIn](https://img.shields.io/badge/LinkedIn-gabriel--alessi--naumann-0077B5?style=flat&logo=linkedin)](https://www.linkedin.com/in/gabriel-alessi-naumann/)
[![GitHub](https://img.shields.io/badge/GitHub-GabrielAlessi-181717?style=flat&logo=github)](https://github.com/GabrielAlessi)
[![Kaggle](https://img.shields.io/badge/Kaggle-gabrielalessinaumann-20BEFF?style=flat&logo=kaggle)](https://www.kaggle.com/code/gabrielalessinaumann/nlp-spam-detection)
---

## 📄 Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.

---

*⭐ Se este projeto foi útil para você, considere deixar uma estrela no repositório!*
