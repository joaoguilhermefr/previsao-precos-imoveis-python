# **Projeto: Previsão de Preços de Imóveis**

Este é um projeto de Machine Learning de ponta a ponta (end-to-end) focado na previsão de preços de imóveis. O objetivo é construir, treinar e avaliar um modelo de regressão capaz de estimar o valor de um imóvel com base em suas características.

O projeto foi desenvolvido seguindo as melhores práticas de MLOps, utilizando **ZenML** para orquestrar e versionar pipelines de treinamento e implantação, e **MLflow** para o rastreamento de experimentos.

## **Funcionalidades**

* **Pipeline de Dados:** Um pipeline completo para ingestão, validação e pré-processamento dos dados.  
* **Treinamento de Modelo:** Treinamento de um modelo de regressão (ex: Random Forest, XGBoost).  
* **Avaliação de Modelo:** Cálculo de métricas de regressão (RMSE, R², MAE).  
* **Orquestração com ZenML:** Uso do ZenML para definir, executar e gerenciar pipelines de ML complexos de forma reprodutível.  
* **Rastreamento de Experimentos:** Uso do [MLflow](https://mlflow.org/) para registrar parâmetros, métricas e artefatos de cada execução.  
* **Implantação Contínua (CI/CD):** Um pipeline de implantação (continuous\_deployment\_pipeline) que serve o modelo treinado como uma API REST.

## **Estrutura do Projeto**

A estrutura do projeto é baseada em um template profissional de MLOps, separando a lógica de negócios das definições do pipeline.

price-prediction/  
├── data/  
│   ├── raw/            \# Dados brutos (ex: archive.zip)  
│   └── processed/      \# Dados limpos e transformados  
├── mlruns/             \# Pasta de saída do MLflow com os experimentos  
├── pipelines/          \# Definição dos pipelines ZenML (training, deployment)  
├── src/                \# Código fonte principal  
│   ├── steps/          \# Definições das etapas do pipeline ZenML  
│   ├── data\_splitter.py        \# Lógica para divisão dos dados  
│   ├── feature\_engineering.py  \# Lógica para engenharia de features  
│   ├── handle\_missing\_values.py \# Lógica para tratar dados faltantes  
│   ├── ingest\_data.py          \# Lógica para ingestão de dados  
│   ├── model\_building.py       \# Lógica para construção do modelo  
│   ├── model\_evaluator.py      \# Lógica para avaliação do modelo  
│   ├── outlier\_detection.py    \# Lógica para detecção de outliers  
│   └── ...  
├── tests/              \# Testes unitários e de integração  
├── venv/               \# Ambiente virtual  
├── config.yaml         \# Arquivo de configuração central do projeto  
├── main.py             \# Script principal (pode ser usado para inicializar o ZenML)  
├── run\_pipeline.py     \# Script para executar o pipeline de TREINAMENTO  
├── run\_deployment.py   \# Script para executar o pipeline de IMPLANTAÇÃO  
├── sample\_predict.py   \# Script de exemplo para consumir a API  
├── requirements.txt    \# Dependências do projeto  
└── README.md           \# Este arquivo

## **Tecnologias Utilizadas**

* **Python 3.10+**  
* **ZenML:** Para orquestração e gerenciamento dos pipelines de MLOps.  
* **MLflow:** Para gerenciamento do ciclo de vida e rastreamento de experimentos.  
* **Pandas & NumPy:** Para manipulação e análise de dados.  
* **Scikit-learn:** Para pré-processamento e modelagem.  
* **FastAPI / Flask:** O servidor de modelo do MLflow (iniciado pelo ZenML) usa um desses frameworks para criar a API.

## **Configuração e Execução**

Siga estes passos para configurar o ambiente e executar o projeto.

### **1\. Pré-requisitos (Instalação e Configuração)**

Antes de executar os pipelines, seu ambiente precisa estar configurado corretamente.

**a. Clone o repositório:**

git clone \<url-do-seu-repositorio\>  
cd price-prediction

b. Instale o ZenML:  
A orquestração do projeto depende do ZenML.  
pip install zenml

* Para mais detalhes, veja a [documentação oficial do ZenML](https://docs.zenml.io/getting-started/installation).\*

c. Crie e ative um ambiente virtual:  
É altamente recomendado usar um ambiente virtual.  
python \-m venv venv  
source venv/bin/activate  \# No Windows: venv\\Scripts\\activate

*(Guia em vídeo para criar ambientes virtuais: [https://youtu.be/GZbeL5AcTgw?si=uj7B8-10kbyEytKo](https://youtu.be/GZbeL5AcTgw?si=uj7B8-10kbyEytKo))*

d. Instale as dependências:  
Com o ambiente ativado, instale os pacotes necessários:  
pip install \-r requirements.txt

e. Instale e Configure a Stack ZenML com MLflow:  
Este projeto requer o mlflow como rastreador de experimentos e implantador de modelo.  
\# Instala a integração  
zenml integration install mlflow \-y

\# Registra o rastreador de experimentos  
zenml experiment-tracker register mlflow\_tracker \--flavor=mlflow

\# Registra o implantador de modelo  
zenml model-deployer register mlflow \--flavor=mlflow

\# Cria e ativa a nova stack  
zenml stack register local-mlflow-stack \-a default \-o default \-d mlflow \-e mlflow\_tracker \--set

### **2\. Executando os Pipelines**

Com o ambiente configurado e a stack local-mlflow-stack ativa (--set), você pode executar os pipelines.

a. Execute o pipeline de treinamento:  
Este comando irá executar todo o fluxo: baixar os dados, limpá-los, treinar o modelo e registrar o experimento no MLflow.  
python run\_pipeline.py

b. Visualize os experimentos:  
Após a execução, o terminal mostrará a URI do MLflow. Use-a para iniciar a interface:  
mlflow ui \--backend-store-uri '\[COPIAR\_URI\_DO\_TERMINAL\]'

Em seguida, acesse http://127.0.0.1:5000 no seu navegador.

c. Execute o pipeline de implantação (Deployment):  
Este comando irá pegar o modelo treinado e servi-lo como uma API local.  
python run\_deployment.py

O terminal indicará o URL do servidor (ex: http://127.0.0.1:8000/invocations).

## **🔮 Como Fazer uma Previsão**

Com o servidor de implantação em execução (passo 2.c), você pode enviar requisições POST para a API e receber previsões em tempo real.

O script sample\_predict.py mostra exatamente como fazer isso:

\# Exemplo de 'sample\_predict.py'  
import json  
import requests

\# URL do servidor de previsão  
url \= "\[http://127.0.0.1:8000/invocations\](http://127.0.0.1:8000/invocations)"

\# Dados de exemplo (Ames Housing)  
input\_data \= {  
    "dataframe\_records": \[  
        {  
            "Order": 1,  
            "PID": 5286,  
            "MS SubClass": 20,  
            "Lot Frontage": 80.0,  
            "Lot Area": 9600,  
            "Overall Qual": 5,  
            \# ... (todas as outras features)  
            "Yr Sold": 2010,  
        }  
    \]  
}

\# Envia a requisição e imprime a resposta  
response \= requests.post(url, headers={"Content-Type": "application/json"}, data=json.dumps(input\_data))  
print(response.json())

**Para testar:**

python sample\_predict.py

### **Como Parar o Servidor de Previsão**

Para parar o servidor que você iniciou no passo 2.c, execute o comando de implantação com a flag \--stop-service:

python run\_deployment.py \--stop-service

## **Resultados (Exemplo)**

O modelo treinado alcançou as seguintes métricas no conjunto de teste (registradas no MLflow):

| Métrica | Valor |
| :---- | :---- |
| RMSE | \[Seu Valor\] |
| R² | \[Seu Valor\] |
| MAE | \[Seu Valor\] |

