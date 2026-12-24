# Atlas | Classificação multirrótulo de radiografias

**Checkpoint 3 · Ciência de Dados · Visão computacional**

O projeto compara quatro configurações para identificar, em cada radiografia do HBFMID, quais das dez classes anotadas estão presentes. A CNN residual acertou o conjunto exato de rótulos em **36 de 64 imagens**. Uma regra que sempre escolhe a classe mais frequente acerta 22.

> Experimento acadêmico sem validação clínica. Não usar para diagnóstico. Use somente exemplos anonimizados da base autorizada. A tarefa é classificação por imagem, sem detecção de coordenadas.

## Execução local

Na raiz do projeto, em Windows com Python 3.11 e CMD, crie um ambiente isolado.

~~~bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
~~~

**Pacote local com pesos.** Para abrir a demonstração, execute o comando abaixo. Selecione um JPG ou PNG de teste. A aplicação apresenta classes acima do limiar, escores, entrada normalizada e mapa Grad-CAM. Para usar a aplicação com um clone sem pesos, treine primeiro.

~~~bat
python -m streamlit run app.py
~~~

**Reprodução a partir do GitHub.** Baixe a [base fornecida pela Alura](https://cdn3.gnarususercontent.com.br/5327-checkpoint/Human%20Bone%20Fractures%20Multi-modal%20Image%20Dataset%20%28HBFMID%29.zip) como hbf.zip na raiz, sem extrair. Consulte a [fonte indicada](https://www.kaggle.com/datasets/jockeroika/human-bone-fractures-image-dataset). A primeira execução do treino baixa os pesos ImageNet da ResNet-18 via torchvision. Não é necessária GPU.

~~~bat
python treino.py hbf.zip
python verificar.py
jupyter lab analise.ipynb
~~~

Execute o notebook na ordem para atualizar gráficos, exemplos e interpretações. O treino substitui pesos.pt e metricas.json juntos. Semente 27, CPU e quatro threads. Versões, plataforma e operações numéricas podem alterar resultados. Os números no texto descrevem a execução original desta revisão.

## Desenho do experimento

1. **Dados** — 1.539 imagens. Exclusão de três sem classe, conversão de caixas YOLO em presença por classe e filtro de duplicatas exatas entre conjuntos. Treino com 1.344 imagens, validação com 128 e teste com 64.
2. **Entrada** — orientação EXIF, cinza, preenchimento proporcional para 96 × 96 e intensidades em [−1, 1]. O aplicativo reutiliza a função do treinamento.
3. **Treino** — AdamW, perda binária por classe, parada antecipada e restauração da melhor época. Redes do zero usam dropout, reflexão horizontal e ruído. A ResNet-18 congelada recebe entrada redimensionada para 160 × 160 com normalização ImageNet.
4. **Seleção** — maior F1 micro de validação após busca de 17 limiares por configuração. A época usa a menor perda de validação. O teste não participa da escolha. Ele já havia sido consultado na primeira versão, o que limita a independência da comparação histórica.

| Configuração | Taxa | Época | Limiar | F1 micro na validação |
|---|---:|---:|---:|---:|
| CNN inicial | 0,002 | 8 | 0,40 | 46,9% |
| **CNN residual** | **0,001** | **14** | **0,40** | **73,8%** |
| CNN sem ponderação | 0,001 | 19 | 0,40 | 56,3% |
| ResNet-18 congelada | 0,002 | 20 | 0,55 | 66,7% |

![Curvas de treino e validação](curvas.png)

## Resultados no teste

| Métrica | CNN inicial | CNN residual |
|---|---:|---:|
| Acurácia exata | 25,0% | 56,3% |
| Precisão micro | 41,9% | 62,5% |
| Recall micro | 48,4% | 70,3% |
| F1 micro | 44,9% | 66,2% |
| F1 macro | 32,5% | 47,9% |

A rede marcou classes extras em dez imagens e nenhuma em duas. Transverse Displaced acumulou 11 falsos positivos, o maior total. O F1 macro atribui peso igual às dez classes, inclusive Linear e Segmental, sem positivos no teste e com F1 definido como zero por convenção. Há apenas um exemplo Greenstick. A avaliação não permite afirmar eficácia nessas classes.

![Distribuição por partição](distribuicao.png)

![Matrizes por classe](matrizes.png)

## Interpretação e limitações

O Grad-CAM usa o gradiente do logit para destacar regiões que contribuíram para uma saída. No índice 2 do teste, a rede escolheu Transverse Displaced em vez de Oblique Displaced. Os mapas tiveram máximos em regiões diferentes. Isso motiva investigar confusões entre orientações e possíveis artefatos, sem concluir que a rede localizou uma lesão.

Há 99 imagens multirrótulo no treino e nenhuma no teste. Os dados podem conter variantes aumentadas de um mesmo original. Uma avaliação futura deve separar pacientes, ampliar classes raras e comparar resoluções maiores. Os escores não são probabilidades clínicas calibradas.

## Arquivos e publicação

| Arquivo | Função |
|---|---|
| analise.ipynb | Exploração, avaliação e Grad-CAM de acerto e erro |
| treino.py | Leitura do ZIP, ajuste, seleção e métricas |
| predicao.py | Redes, pré-processamento, inferência e Grad-CAM |
| app.py | Interface Streamlit |
| verificar.py | Teste de consistência entre pesos, escores e métricas |
| metricas.json | Histórico, limiares, métricas e matrizes |
| requirements.txt | Dependências principais |

O data.yaml identifica a licença como privada. O .gitignore exclui o dataset, radiografias e pesos locais. Mantenha essas exclusões e limpe as saídas das células com imagens de pacientes antes de publicar o notebook após uma nova execução.
