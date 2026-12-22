# Rede Neural do Zero para MNIST (NumPy)

Rede neural artificial de duas camadas implementada **do zero em Python/NumPy** — sem frameworks de deep learning — para classificar dígitos manuscritos do MNIST. Trabalho Prático 2 da disciplina **DCC642 – Introdução à Inteligência Artificial** (UFMG, 2026/2).

**Melhor configuração: 95,16% de acurácia no conjunto de teste** (α = 0,5, 500 épocas, 128 neurônios ocultos).

> 📄 **Relatório completo** (metodologia, experimentos e discussão): [`docs/relatorio.pdf`](docs/relatorio.pdf)

## A rede

Implementação em [`src/learn.py`](src/learn.py), arquitetura **784 → H → 10**:

- **Inicialização**: pesos `W ~ N(0, 0,01²)` com seed 42, vieses zerados
- **Ativações**: ReLU na camada escondida, Softmax na saída (com subtração do máximo por linha para estabilidade numérica)
- **Perda**: entropia cruzada
- **Treinamento**: gradiente descendente *full-batch*, backpropagation implementado manualmente
- **Dados**: 70.000 imagens 28×28 do MNIST, pixels normalizados para [0, 1], rótulos one-hot, divisão 80/20 treino/teste

## Experimentos de hiperparâmetros

Protocolo: variar um hiperparâmetro por vez sobre o baseline (α = 0,1, 200 épocas, H = 64).

| Experimento | Valores | Acurácia de teste |
|---|---|---|
| Taxa de aprendizado | 0,001 / 0,01 / 0,1 / 0,5 | 12,71% / 30,61% / 86,11% / **92,43%** |
| Épocas | 50 / 100 / 200 / 500 | 44,28% / 76,28% / 86,11% / **90,21%** |
| Neurônios ocultos (H) | 4 / 16 / 64 / 256 | 69,26% / 83,74% / 86,11% / **87,63%** |
| **Melhor modelo** (α=0,5, 500 ép., H=128) | | **95,16%** (perda 0,1530) |

Achados principais:

- Taxas pequenas (α ≤ 0,01) praticamente não treinam em 200 épocas — a perda fica perto de ln(10) ≈ 2,30, o valor de um classificador uniforme
- α = 0,5 converge muito mais rápido, mas com pico transitório de perda (*overshooting*) por volta das épocas 30–35, seguido de recuperação
- Retornos decrescentes: H de 64 → 256 ganha só +1,52 p.p. custando ~3× o tempo — daí a escolha intermediária H = 128
- Nos testes qualitativos desenhando dígitos na interface web, 1 e 3 foram classificados corretamente; o 8 foi confundido com 5 — MLP não tem invariância a translação/escala

## Como rodar

```bash
git clone https://github.com/marcelohpos/rede-neural-mnist.git
cd rede-neural-mnist/src
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python server.py
```

Abra o endereço exibido no terminal: a interface permite treinar a rede controlando taxa de aprendizado, épocas e neurônios ocultos, acompanhar perda/acurácia e desenhar dígitos para classificação. O MNIST é baixado automaticamente via scikit-learn (`fetch_openml`) no primeiro uso.

## Estrutura

```
├── src/
│   ├── learn.py         # A rede: inicialização, forward, backprop, gradiente descendente
│   ├── server.py        # Servidor Flask (código-base da disciplina)
│   ├── plot.py          # Gráficos (código-base)
│   ├── templates/       # Interface web (código-base)
│   └── static/          # p5.js e visualização da rede (código-base)
└── docs/
    └── relatorio.pdf    # Relatório do trabalho
```

## Créditos

O servidor, a interface web e o esqueleto de `learn.py` são o **código-base fornecido pela disciplina** (DCC642/UFMG). A implementação dos componentes da rede (inicialização, ativações, forward, entropia cruzada, backpropagation e gradiente descendente), os experimentos e o relatório são de minha autoria.

## Autor

**Marcelo Henrique Pereira Oliveira e Silva** — estudante de Ciência de Dados na UFMG
[LinkedIn](https://www.linkedin.com/in/marcelo-henrique-pereira-oliveira-e-silva-192204398) · [GitHub](https://github.com/marcelohpos)
