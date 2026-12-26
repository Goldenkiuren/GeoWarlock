# GeoWarlock

*[Read in English](README.md)*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ViT%20%2B%20DINOv2-EE4C2C?logo=pytorch&logoColor=white)](#como-funciona)
[![Licença: MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-blue)](LICENSE)

**O GeoWarlock adivinha em que cidade uma foto de rua foi tirada, e aprende cidades novas a partir de uma pasta de fotos em segundos.**

![O GeoWarlock em uso: três modelos dão palpites para uma foto de exemplo, um mapa de calor mostra onde eles olharam, duas cidades novas são ensinadas a partir de uma pasta de fotos, o novo modelo reconhece uma rua de Nairóbi que os outros erram, e um lote de fotos é avaliado](assets/demo.gif)

<sub>Uma sessão real com os modelos publicados, numa GPU, sem nada simulado. As esperas enquanto as
fotos são lidas, a nova cabeça treina e o lote roda estão aceleradas 3×, o resto 1,25×. Fotos:
capturas de tela do Google Street View, e imagens do Mapillary (MSLS) de Amã e Nairóbi.</sub>

Ele compara três Vision Transformers treinados com 286 mil imagens de rua de 28 cidades: um
ViT-B/16 pré-treinado na ImageNet, e o [DINOv2](https://github.com/facebookresearch/dinov2)
congelado e com fine-tuning. Um visualizador web local roda os três lado a lado, marca os
palpites num mapa em pixel art, mostra em que partes da foto cada resposta se baseou, avalia
pastas inteiras de fotos e ensina cidades novas ao DINOv2 congelado, em inglês ou português.

Feito para a disciplina de Aprendizado Profundo da UFRGS (2025). Código de Augusto Mattei
Grohmann. Relatório e slides ([relatório](docs/report.pdf), [slides](docs/slides.pdf)) de
Augusto Mattei Grohmann e Angelo Fernandes Oliveira.

## Resultados

Cada modelo foi treinado por 5 épocas e depois testado de duas formas: numa divisão de
validação dos dados de treino, e em 140 capturas de tela do Google Street View (5 por cidade, em
[test_images/](test_images)). As capturas são o teste mais difícil, porque vêm de uma fonte
diferente das imagens de treino.

| Modelo | Acurácia na validação | Top-1 no Street View |
| :--- | :---: | :---: |
| ViT-B/16 (ImageNet, fine-tuning completo) | 83,5% | 45,0% (63/140) |
| **DINOv2 congelado** (só a cabeça é treinada) | 92,6% | **73,6%** (103/140) |
| DINOv2 com fine-tuning | **94,6%** | 72,9% (102/140) |

- **O DINOv2 ganha com folga.** Fica cerca de 9 pontos à frente do ViT na validação e cerca de
  28 pontos à frente nas capturas do Street View.
- **O fine-tuning do DINOv2 não compensou.** Teve a melhor nota na validação, mas foi um pouco
  pior no Street View, e quando errava, errava o continente com mais frequência.
  Treinar só a cabeça saiu mais barato e generalizou melhor.
- **O DINOv2 congelado acertou as 60 capturas europeias.** A América do Norte foi seu continente
  mais fraco (83%).

Com cidades que nunca viu, a resposta também faz sentido. Porto Alegre não está entre as 28, mas
para esta foto do campus da UFRGS o DINOv2 congelado responde São Paulo, a cidade mais próxima
que ele conhece.

<img src="assets/examples/porto-alegre.jpg" width="420" alt="Portão do Campus do Vale da UFRGS, em Porto Alegre">

### Ensinando cidades novas

Amã e Nairóbi são as duas cidades do MSLS que ficaram fora do treino por terem poucas imagens
aproveitáveis. Ensiná-las ao DINOv2 congelado com 40 fotos cada leva cerca de 3 segundos no
visualizador numa GPU (lendo as 80 fotos e depois treinando), ou cerca de um minuto numa CPU:

| | Resultado |
| :--- | :---: |
| Fotos separadas acertadas (uma em cada cinco, nunca usadas no treino) | 14/16 (Amã 6/8, Nairóbi 8/8) |
| As 28 cidades originais nas capturas do Street View | 73,6% (103/140), sem mudança |

O novo modelo mantém a cabeça original como está e só acrescenta saídas, então tem exatamente a
mesma nota do DINOv2 congelado nas 28 cidades. Com 8 fotos de teste por cidade, os números das
fotos separadas são uma verificação aproximada, não um benchmark.

## Como funciona

```mermaid
flowchart LR
    A["Imagens de rua do MSLS<br/>28 cidades"] --> B["Filtro de fotos noturnas<br/>e de painel"]
    B --> C["Divisão espacial<br/>K-Means no GPS"]
    C --> D["Amostragem balanceada<br/>peso 1/N por cidade"]
    D --> E["ViT-B/16 ou DINOv2<br/>+ cabeça MLP"]
    E --> F["Aumento no teste<br/>com cinco recortes"]
    F --> G["Top-3 cidades"]
```

1. **Dados.** As imagens vêm do conjunto de treino do [Mapillary Street-Level Sequences](https://www.mapillary.com/dataset/places)
   (MSLS). Imagens noturnas e capturas de painel de carro foram filtradas usando os metadados do
   conjunto. As cidades com menos de 200 imagens restantes (Amã e Nairóbi) foram retiradas, o
   que deixou 28 cidades, com 233 mil imagens para treino e 53 mil para validação.
2. **Sem vazamento entre as divisões.** As imagens do Mapillary vêm em sequências de quadros
   consecutivos ao longo da mesma rua. Uma divisão aleatória colocaria quase-duplicatas dos dois
   lados e inflaria a acurácia de validação. Em vez disso, as coordenadas GPS de cada cidade são
   agrupadas com K-Means (k=5), e um grupo inteiro vira o conjunto de validação. As cidades sem
   dados de GPS são divididas por sequência.
3. **Balanceamento de classes.** O número de imagens por cidade varia muito. Um
   `WeightedRandomSampler` com pesos 1/N<sub>cidade</sub> deixa todas as cidades igualmente
   prováveis em cada lote.
4. **Modelos.** Três backbones compartilham a mesma cabeça: Linear(512) → ReLU → Dropout(0.5) →
   Linear(28). Veja a tabela abaixo.
5. **Inferência.** Aumento no teste: a imagem é redimensionada para 256 px e cortada em cinco
   recortes de 224 px (os quatro cantos e o centro). A média do softmax sobre os recortes é a
   previsão. Antes disso, fotos de celular tiradas na vertical são endireitadas pela orientação EXIF.

### Modelos

| | ViT-B/16 | DINOv2 congelado | DINOv2 com fine-tuning |
| :--- | :---: | :---: | :---: |
| Backbone | ViT-B/16, ImageNet-1k | DINOv2 ViT-B/14 | DINOv2 ViT-B/14 |
| Parâmetros treinados | todos | só a cabeça | todos |
| Taxa de aprendizado | 1e-4 | 1e-3 | 5e-6 no backbone, 1e-4 na cabeça |
| Tamanho do lote | 128 | 128 | 32 |
| Weight decay | 1e-3 | 1e-3 | 1e-2 |

Os três usam AdamW, taxa de aprendizado com agenda cosseno, entropia cruzada com label smoothing
de 0,1, precisão mista e aumento de dados: recortes redimensionados aleatórios, variação de cor,
rotação de ±20° e espelhamento horizontal.

### Ensinando cidades novas

```mermaid
flowchart LR
    A["Suas fotos<br/>uma pasta por cidade"] --> B["DINOv2 congelado<br/>10 vistas por foto"]
    K["Banco de features<br/>120 imagens × 28 cidades"] --> C
    B --> C["Cabeça treinada + uma<br/>saída nova por cidade"]
    C --> D["Treina só as<br/>saídas novas"]
    D --> E["Modelo para 28 + N cidades<br/>custom_models/"]
```

O backbone do DINOv2 congelado nunca muda, então uma cidade nova só precisa de saídas novas na
cabeça. Cada foto passa pelo backbone como 10 vistas (os cinco recortes, normais e espelhados).
Um pequeno "banco de features" do backbone, tiradas das imagens de treino originais (120 por
cidade), faz o papel do conjunto de 57 GB, para que as saídas novas aprendam a não disparar nas cidades antigas. Todo o resto da cabeça fica exatamente como foi treinado. Uma foto em cada cinco
por cidade é separada para medir o resultado, e depois a cabeça final treina com todas. A posição
de uma cidade no mapa vem das tags de GPS das fotos, de um arquivo `cities.json` ou de um clique
no mapa.

### Onde olhou

O mapa de calor usa oclusão. Cada parte da foto é borrada por vez, e a queda na confiança do
modelo na sua resposta é medida com a mesma inferência de cinco recortes. As partes que mais derrubam a confiança quando borradas ficam destacadas, e a legenda mostra o tamanho da maior queda. Assim o teste é feito direto no comportamento do modelo e funciona igual para todos eles, inclusive os ensinados.
Um mapa baseado em gradiente também foi testado, mas no DINOv2 ele se concentra em poucos tokens
e é bem mais ruidoso.

## Como começar

### Requisitos

- **Python 3.10+** e [uv](https://github.com/astral-sh/uv) (ou pip).
- **A GPU é opcional para a inferência e para ensinar cidades novas.** Treinar os três modelos
  exige uma GPU NVIDIA com CUDA. Numa CPU, o mapa de calor usa uma grade mais grossa e leva cerca
  de 13 segundos por modelo, e ensinar leva cerca de 0,7 segundo por foto.
- **Internet na primeira execução.** O código do DINOv2 é baixado de `facebookresearch/dinov2`
  pelo `torch.hub` na primeira vez que um modelo DINOv2 é carregado.

### Instalação

```bash
git clone https://github.com/Goldenkiuren/GeoWarlock.git
cd GeoWarlock
uv sync            # ou: pip install -e .
```

Os três checkpoints treinados (~350 MB cada) e o banco de features para ensinar cidades novas
(10 MB) estão anexados à [release v1.0.0](https://github.com/Goldenkiuren/GeoWarlock/releases/tag/v1.0.0).
Baixe-os para `best_models/`:

```bash
mkdir -p best_models && cd best_models
for f in frozen_dinov2_best.pth dinov2_best.pth vit16_best.pth msls_features.pth; do
  curl -LO https://github.com/Goldenkiuren/GeoWarlock/releases/download/v1.0.0/$f
done
cd ..
```

### Visualizador web

```bash
uv run geowarlock-web
```

Ele carrega os modelos e abre `http://127.0.0.1:7861`. O servidor só escuta neste computador.
O visualizador tem três abas:

- **Adivinhar uma foto.** Arraste, cole ou escolha uma foto, ou clique num exemplo. Todos os
  modelos respondem lado a lado, com os primeiros palpites marcados no mapa. Para as suas
  próprias fotos, o seletor "Cidade real" marca onde ela foi tirada de verdade (uma das cidades
  conhecidas, ou qualquer lugar clicando no mapa), o que acrescenta os selos acertou, 2º/3º
  palpite ou errou. "Onde olhou" mostra o mapa de calor do modelo escolhido ao lado.
- **Testar um lote.** Arraste fotos ou uma pasta inteira. As fotos com o nome da cidade são avaliadas: uma pasta com o nome da cidade (`tokyo/IMG_1.jpg`), um nome de arquivo que começa
  com ela (`sao_paulo_2.jpg`) ou os códigos das imagens de teste (`tk2.png`). Cada modelo recebe
  uma nota, e qualquer foto abre na primeira aba.
- **Ensinar uma cidade.** Arraste uma pasta com uma subpasta de fotos para cada cidade nova, cinco
  ou mais em cada:

  ```
  minhas_cidades/
    amman/      foto1.jpg, foto2.jpg, ...
    nairobi/    ...
  ```

  Posicione no mapa qualquer cidade sem tags de GPS, dê um nome ao modelo e aperte "Ensinar". O
  novo modelo aparece como um cartão a mais em todas as abas, é salvo em `custom_models/` e volta
  a ser carregado na próxima vez que o visualizador abrir. "Seus modelos" lista todos, com um
  botão para remover cada um.

O seletor EN | PT na barra de título troca a página inteira entre inglês e português.
Na URL, `?lang=pt` escolhe português e `?example=tokyo.jpg` roda um exemplo na hora.

### Linha de comando

```bash
uv run geowarlock-predict minhas_fotos/                 # top-3 palpites para arquivos ou pastas
uv run geowarlock-eval                                  # reproduz os números do Street View
uv run geowarlock-eval --images minhas_fotos/           # avalia suas fotos, com o nome da cidade
uv run geowarlock-add-cities minhas_cidades/            # ensina cidades novas (mesma estrutura de pastas)
uv run geowarlock-predict foto.jpg --model custom_models/minhas-cidades.pth
```

`--model` aceita `vit`, `dino-frozen` (padrão), `dino-tuned` ou um arquivo de modelo feito pelo
`geowarlock-add-cities`. O `geowarlock-add-cities` também verifica de novo as 28 cidades em
`test_images/`. Um `cities.json` na pasta pode definir nomes e posições:
`{"porto-alegre": {"name": "Porto Alegre", "lat": -30.03, "lon": -51.23}}`.

### Treino e testes

Baixe o conjunto de treino do MSLS para `data/` (uma pasta por cidade, ~57 GB) e depois:

```bash
uv run geowarlock-train --model dino-frozen             # os checkpoints vão para checkpoints/
uv run python scripts/build_feature_bank.py             # refaz best_models/msls_features.pth
```

Os testes não precisam dos pesos dos modelos e levam alguns segundos:

```bash
uv run pytest
```

## Estrutura do projeto

```
src/geowarlock/
  cities.py     as 28 classes, os códigos das imagens de teste, os continentes
  data.py       carregamento e filtragem do MSLS e a divisão espacial sem vazamento
  models.py     os três classificadores e os hiperparâmetros de treino
  train.py      laço de treino (geowarlock-train)
  predict.py    inferência com TTA de cinco recortes (geowarlock-predict)
  evaluate.py   acurácia por cidade e por continente (geowarlock-eval)
  photos.py     orientação EXIF, GPS da foto, a cidade no nome do arquivo
  explain.py    mapas de calor por oclusão ("Onde olhou")
  custom.py     ensino de cidades novas (geowarlock-add-cities)
  web/          visualizador no navegador: servidor local + página em pixel art (geowarlock-web)
tests/          suíte do pytest (não precisa dos pesos dos modelos)
assets/         GIF de demonstração, captura de tela e fotos de exemplo
scripts/        build_land_map.py (o mapa-múndi em pixel art do visualizador), build_feature_bank.py
test_images/    140 capturas do Street View, nomeadas <código da cidade><n>.png
docs/           relatório e slides (em português)
```

## Limitações

- **Só 28 cidades de saída.** Qualquer outro lugar recebe a cidade mais parecida que o modelo
  conhece, como Porto Alegre → São Paulo acima, até ser ensinado como cidade nova.
- **Só fotos de rua de dia.** Imagens noturnas e capturas de painel foram filtradas do treino,
  então fotos assim ficam fora do que os modelos viram.
- **Desempenho desigual entre regiões.** Até o melhor modelo é mais fraco na América do Norte (83% nas capturas
  do Street View, contra 100% na Europa).
- **Cidades novas só no DINOv2 congelado, e tão boas quanto as fotos usadas.** Poucas fotos por
  cidade dão um modelo aproximado, e a verificação com fotos separadas é otimista quando as fotos
  vêm de poucas sequências longas das mesmas ruas.
- **Um mapa de calor de baixa resolução.** É uma grade de 12 × 7 numa GPU (8 × 5 numa CPU) e mostra de quais
  partes da foto a resposta depende, não o porquê.
- **Não lê texto.** Muitas fotos de rua têm placas, nomes de lojas ou placas de carro. Combinar
  OCR (por exemplo EasyOCR ou PaddleOCR) com as features da imagem provavelmente ajudaria mais
  onde os modelos de imagem têm dificuldade, principalmente o ViT.

## Licença

O código-fonte do GeoWarlock é distribuído sob a [Licença MIT](LICENSE). Os modelos e dados em
que ele se baseia têm termos próprios:

| Modelo / dados | Licença |
|---|---|
| Código e pesos do [DINOv2](https://github.com/facebookresearch/dinov2) (via `torch.hub`) | Apache 2.0 |
| Pesos do ViT-B/16 ImageNet-1k (via [torchvision](https://github.com/pytorch/vision)) | o torchvision é BSD 3-Clause, e os termos da ImageNet podem valer para os pesos |
| [Mapillary Street-Level Sequences](https://www.mapillary.com/dataset/places) (dados de treino dos checkpoints publicados e do banco de features, e as fotos de Amã e Nairóbi na demonstração) | veja os termos do Mapillary (edições de pesquisa e comercial) |
| Capturas do Google Street View em `test_images/` e `assets/examples/` | imagens do Google, incluídas só para avaliar e demonstrar os modelos, sob os termos do Google |
| Terras do [Natural Earth](https://www.naturalearthdata.com/) 1:50m, rasterizadas no mapa do visualizador | domínio público |
