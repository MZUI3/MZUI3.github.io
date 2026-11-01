---
title: "[VLM] Chameleon(Mixed-Modal Early-Fusion Foundation Models): 이미지를 단어처럼 토큰으로 바꿔 읽고 그리는 단일 모델"
date: 2026-09-23 22:19:00 +0900
categories: [Transformer, VLM]
tags: [vlm, chameleon, early-fusion, mixed-modal, image-tokenizer, qk-norm, z-loss, training-stability]
description: "Chameleon: Mixed-Modal Early-Fusion Foundation Models(arXiv 2024) 논문 리뷰. 이미지를 코드북 8192개짜리 이산 토큰 1024개로 바꿔 텍스트와 한 시퀀스로 처음부터 학습하는 early fusion 구조, 학습 발산을 막은 QK-Norm·z-loss·norm 재배치, 혼합 모달 생성 사람 평가와 텍스트·캡션·VQA 벤치마크 수치를 정리하고, 작은 실험으로 softmax의 이동 불변성이 왜 로짓을 떠돌게 하는지 확인한다."
math: true
---

> - **논문**: Chameleon: Mixed-Modal Early-Fusion Foundation Models
> - **저자**: Chameleon Team (공동 1저자 Srinivasan Iyer, Bernie Huang, Armen Aghajanyan, Ram Pasunuru) (FAIR at Meta)
> - **공개**: arXiv 2024 · [arXiv:2405.09818](https://arxiv.org/abs/2405.09818) · [Code](https://github.com/facebookresearch/chameleon)
{: .prompt-tip }

> [Flamingo]({% post_url 2026-08-22-flamingo %})나 [LLaVA-1.5]({% post_url 2026-09-07-llava-1-5 %})는 이미지 인코더가 만든 연속 특징을 언어 모델에 끼워 넣는다. 이 구조는 이미지를 읽을 수는 있어도 그릴 수는 없다. 그림을 만들려면 확산 모델 같은 별도 디코더를 또 붙여야 한다. **Chameleon**은 이미지를 처음부터 단어와 같은 이산 토큰으로 바꾸고, 텍스트·코드·이미지 토큰이 섞인 약 10T 토큰으로 34B 모델 하나를 처음부터 학습한다. 그 결과 "이 바나나로 무엇을 구울 수 있냐"는 사진 질문에 바나나빵 레시피를 쓰고, 이어서 완성된 빵 그림까지 같은 모델이 같은 방식으로 생성한다.

## 1. 문제: 모달리티마다 따로 둔 부품으로는 글과 그림이 섞인 문서를 다루기 어렵다

2024년 무렵의 멀티모달 모델은 대부분 late fusion이었다. 이미지는 [CLIP]({% post_url 2026-08-09-clip %}) 계열 인코더로, 텍스트는 LLM으로 따로 처리하고 중간에 연결부를 둔다. 이미지 생성 쪽은 반대로 텍스트 인코더에 확산 디코더를 붙인다. 논문은 이 구조의 한계를 다음과 같이 본다.

- **모달리티마다 전용 인코더·디코더가 있다.** 이미지를 이해하는 경로와 만드는 경로가 다르다. Flamingo, LLaVA, IDEFICS는 이미지를 입력으로만 받고, DALL-E 2·DALL-E 3 같은 생성 모델은 이미지를 출력으로만 낸다.
- **글과 그림이 아무 순서로 섞인 문서를 다루기 어렵다.** 레시피 설명 사이사이에 단계별 사진이 들어가는 블로그 글 같은 문서를 읽고 쓰려면, 한 모델이 두 모달리티를 같은 자격으로 다뤄야 한다.
- **처음부터 합치면 학습이 불안정하다.** 이산 이미지 토큰을 텍스트와 섞는 시도로는 CM3, CM3Leon 같은 선행 연구가 있었다. 저자들이 이 방식을 키우자 8B 파라미터·1T 토큰을 넘는 규모에서 학습 후반에 발산이 일어났다.

논문의 답은 세 가지이다. 이미지를 이산 토큰으로 바꿔 텍스트와 같은 어휘에 넣고(early fusion), QK-Norm·z-loss·norm 재배치로 학습을 안정시키고, 혼합 모달 데이터를 섞은 SFT로 정렬한다.

## 2. 구조: 모든 것을 하나의 토큰 시퀀스로

![Chameleon 구조](/assets/img/posts/chameleon/fig1.webp)
_Figure 1. Chameleon은 이미지, 텍스트, 코드를 모두 이산 토큰으로 표현하고 하나의 transformer를 약 10T 토큰의 혼합 모달 데이터로 처음부터 학습한다. 초록색은 텍스트 토큰, 파란색은 이미지 토큰이다. (a) 사전학습, (b) 생성. 생성된 이미지 토큰은 de-tokenizer로 다시 그림이 된다. (출처: Chameleon Team, 2024)_

흐름은 다음과 같다.

1. 이미지를 image tokenizer로 1024개 정수 토큰으로 바꾼다.
2. 텍스트는 BPE로 자른다. 두 종류의 토큰은 어휘 65,536개 안에 함께 들어 있다.
3. 이미지 토큰 앞뒤에 `<Start Image>`, `<End Image>` 표시를 넣고 텍스트 토큰과 한 줄로 이어 붙인다.
4. 하나의 decoder-only transformer가 다음 토큰 예측으로 전부 학습한다. 이미지 전용 인코더나 연결부는 없다.
5. 생성할 때 이미지 시작 토큰이 나오면 그다음 1024개 토큰을 de-tokenizer에 넣어 그림으로 되돌린다.

모든 가중치를 처음부터 학습하며 미리 학습한 LLM이나 비전 인코더에서 시작하지 않는다. 이 점이 [BLIP-2]({% post_url 2026-08-28-blip-2 %})나 [LLaVA]({% post_url 2026-09-01-llava %})처럼 얼린 부품을 이어 붙이는 방식과 가장 크게 다르다.

### Tokenizer: 512×512 이미지를 토큰 1024개로

image tokenizer는 Make-A-Scene(Gafni et al., 2022)을 바탕으로 새로 학습했다. 숫자는 다음과 같다.

| 항목 | 값 |
|---|---|
| 입력 해상도 | 512 × 512 |
| 이미지 하나의 토큰 수 | 1,024 |
| 코드북 크기 | 8,192 |
| 학습 데이터 | 라이선스를 확보한 이미지만, 얼굴 포함 이미지는 2배로 업샘플링 |
| 텍스트 BPE 어휘 | 65,536 (이미지 코드북 8,192개 포함, sentencepiece) |

이미지 한 장이 텍스트 1024 토큰 분량의 자리를 차지한다. 이미지 토큰을 어휘 안에 넣었으므로 출력층 softmax 하나가 "다음이 단어인지, 그림 조각인지"까지 함께 고른다. 개념은 [Genie]({% post_url 2026-12-17-genie %})의 VQ-VAE tokenizer와 같은 계열이고, [Latent Diffusion]({% post_url 2025-08-16-latent-diffusion-models %}) 글에서 본 VQGAN·DALL-E의 강한 압축과도 이어진다.

논문은 tokenizer의 약점도 직접 밝힌다. 글자가 많은 이미지는 잘 복원하지 못한다. 그래서 OCR이 많이 필요한 과제에서는 모델 전체 성능이 tokenizer에 막힌다.

### 사전학습 데이터: 2단계

사전학습은 두 단계로 나눈다. 앞 80%는 대규모 비지도 데이터, 뒤 20%는 품질이 높은 데이터이다. 텍스트-이미지 쌍은 50% 확률로 이미지를 앞에 두어 캡션 생성 방향도 학습한다.

| 데이터 | 규모 |
|---|---|
| 텍스트만 | LLaMa-2·CodeLLaMa 사전학습 데이터 등 2.9T 토큰 |
| 텍스트-이미지 쌍 | 14억 쌍, 1.5T 토큰 (512×512 center crop) |
| 텍스트·이미지 교차 문서 | 공개 웹 데이터 400B 토큰 (Meta 제품·서비스 데이터 제외) |
| 2단계 | 1단계 데이터 가중치를 50% 낮추고, 고품질 데이터와 instruction tuning 데이터 일부를 섞음 |

전체 데이터로 2.1 epoch를 돌아 학습 중에 본 토큰은 9.2T이다.

![혼합 모달 생성 예시](/assets/img/posts/chameleon/fig3.webp)
_Figure 3. 정지 표지판 사진을 받고 카멜레온이 숨기 어려운 지점을 분석한 뒤, 위장 무늬를 가진 카멜레온 그림을 생성하고, 그 위장을 10점 만점에 2점으로 평가한다. 이해, 생성, 다시 이해가 한 응답 안에 이어진다. (출처: Chameleon Team, 2024)_

## 3. 학습 안정화: 모달리티끼리 norm을 키우며 경쟁한다

논문에서 가장 구체적인 부분은 학습 안정화이다. 8B 파라미터와 1T 토큰을 넘기자 학습이 불안정해졌고 발산은 대개 학습 후반에 나타났다. 출발점은 LLaMa-2 구조(RMSNorm, SwiGLU, RoPE)이다.

### 원인: softmax의 이동 불변성과 logit drift

softmax는 모든 입력에 같은 상수를 더해도 결과가 같다.

$$
\mathrm{softmax}(z) = \mathrm{softmax}(z + c)
$$

논문의 진단은 이렇다. 모델의 모든 가중치를 모달리티끼리 공유하기 때문에, 엔트로피가 크게 다른 텍스트와 이미지가 서로 "경쟁"하며 norm을 조금씩 키운다. 손실은 이 증가를 막지 않는다. 학습 초반에는 문제가 없지만, 값이 bf16으로 정밀하게 표현할 수 있는 범위를 벗어나면 발산한다. 단일 모달 LLM에서는 이 현상을 logit drift라고 부른다(Wortsman et al., 2023).

근거는 두 가지이다. 첫째, 이미지 생성을 끈 7B 학습은 발산하지 않았다(Figure 6b). 둘째, 마지막 transformer 층 출력의 norm이 통제 없이 커지면 그 뒤에 손실이 발산한다(Figure 5a). 발산은 학습 진행도 20~30% 지점에서도 나타났다.

![출력 norm과 학습 손실](/assets/img/posts/chameleon/fig5.webp)
_Figure 5. (a) QK-Norm과 dropout이 없으면 출력 norm이 계속 커지고, 이것이 이후 발산의 신호이다. (b) Chameleon-7B에서 QK-Norm을 빼면 손실이 튀며 발산한다. (c) dropout 유무에 따른 7B 손실 곡선이다. (출처: Chameleon Team, 2024)_

아래 토이 코드로 이 성질을 숫자로 확인할 수 있다. 로짓 전체를 c만큼 밀어도 cross-entropy는 그대로이고, CE의 gradient에는 그 이동을 되돌리는 방향의 성분이 없다. z-loss를 더하면 그 성분이 생긴다. 같은 로짓을 bf16로 저장하면 값이 클수록 확률이 틀어진다.

```python
import torch
torch.manual_seed(0)
torch.set_num_threads(1)

V, y = 8, 3                        # 어휘 8개, 정답 토큰 3
z = torch.randn(V)                 # 원래 로짓

def step(c):
    zc = (z + c).clone().requires_grad_(True)       # 모든 로짓을 c만큼 민다
    ce = torch.nn.functional.cross_entropy(zc[None], torch.tensor([y]))
    logZ = torch.logsumexp(zc, 0)
    (ce + 1e-5 * logZ**2).backward()                # CE + z-loss
    return ce.item(), logZ.item(), zc.grad.sum().item()

print("shift c |   CE    |  log Z  | 로짓 gradient 합")
for c in [0.0, 10.0, 100.0, 1000.0]:
    ce, lz, gs = step(c)
    print(f"{c:7.0f} | {ce:.5f} | {lz:7.2f} | {gs:+.3e}")

print("\nbf16로 저장했을 때 (float32 softmax 대비)")
p_ref = torch.softmax(z, 0)
for c in [0.0, 10.0, 100.0, 1000.0]:
    zb = (z + c).to(torch.bfloat16).float()
    rnd = (zb - (z + c)).abs().max().item()
    err = (torch.softmax(zb, 0) - p_ref).abs().max().item()
    print(f"c={c:6.0f}  로짓 반올림 오차 {rnd:.4f}  확률 오차 {err:.4f}")
```

```text
shift c |   CE    |  log Z  | 로짓 gradient 합
      0 | 1.89007 |    2.46 | +4.913e-05
     10 | 1.89007 |   12.46 | +2.491e-04
    100 | 1.89007 |  102.46 | +2.049e-03
   1000 | 1.89008 | 1002.46 | +2.005e-02

bf16로 저장했을 때 (float32 softmax 대비)
c=     0  로짓 반올림 오차 0.0069  확률 오차 0.0008
c=    10  로짓 반올림 오차 0.0283  확률 오차 0.0091
c=   100  로짓 반올림 오차 0.2066  확률 오차 0.0320
c=  1000  로짓 반올림 오차 1.8212  확률 오차 0.2570
```

CE는 c가 0에서 1000으로 커져도 1.89007에서 거의 변하지 않는다. CE의 gradient는 softmax 확률에서 정답 one-hot을 뺀 값이라 성분의 합이 0이다. 그래서 표의 gradient 합은 전부 z-loss에서 나온 것이고, 그 크기는 $$2 \times 10^{-5} \log Z$$와 같다. log Z가 커질수록 z-loss가 로짓 전체를 끌어내리는 힘도 커진다. 아래 표는 그 이동을 내버려 두면 어떤 일이 생기는지 보여 준다. bf16은 유효 숫자가 8비트뿐이라 로짓이 1000 근처에 있으면 반올림 오차가 1.8에 이르고, 확률 하나가 0.257만큼 틀어진다. 이 토이는 "손실이 이동을 막지 않는다"와 "큰 값은 bf16에서 망가진다"는 두 성질만 보여 준다. 모달리티끼리 경쟁해 norm이 커진다는 논문의 설명 자체는 대규모 학습에서 관찰한 것이라 이 코드로는 재현되지 않는다.

### 처방 1: QK-Norm

softmax는 transformer에서 attention 안과 출력 로짓, 두 군데에 나온다. 앞쪽에는 QK-Norm을 쓴다. attention에 들어가는 query와 key 벡터에 layer norm을 걸어 softmax 입력의 norm을 직접 묶는다(Dehghani et al., 2023; Wortsman et al., 2023).

$$
\mathrm{Attn}(Q, K, V) = \mathrm{softmax}\!\left(\frac{\mathrm{LN}(Q)\,\mathrm{LN}(K)^\top}{\sqrt{d}}\right) V
$$

Figure 5b에서 QK-Norm이 없는 7B는 한 epoch의 약 20% 지점을 지나 발산한다. [Attention Is All You Need]({% post_url 2025-07-21-attention-is-all-you-need %})의 scaled dot-product에서 $$\sqrt{d}$$로 나누는 것만으로는 학습 중 커지는 Q·K norm을 막지 못한다는 뜻이다. Genie도 같은 장치를 안정화 수단으로 썼다.

### 처방 2: norm 재배치(34B)

7B는 QK-Norm에 더해 attention과 feed-forward 뒤에 dropout을 넣어야 안정됐다. 34B는 이것으로도 부족해서 normalization 위치를 Swin Transformer v2 방식으로 바꿨다. 입력이 아니라 출력에 norm을 건다.

```text
LLaMa-2:        h = x + attention(attention_norm(x))
                output = h + feed_forward(ffn_norm(h))

Chameleon-34B:  h = x + attention_norm(attention(x))
                output = h + ffn_norm(feed_forward(h))
```

이렇게 하면 feed-forward 블록의 출력 norm이 묶인다. SwiGLU는 두 projection을 곱하는 구조라 norm이 곱셈으로 커질 수 있는데, 재배치하면 그 출력을 바로 정규화한다. 논문에 따르면 LLaMa-2 방식이 발산하기 전까지는 재배치 유무에 따른 perplexity 차이가 없었다.

재배치는 dropout과 잘 맞지 않아서 34B는 dropout 없이 학습했다(Figure 6c). 나중에 확인해 보니 7B도 norm 재배치를 쓰면 dropout 없이 안정적으로 학습됐다. 다만 QK-Norm은 두 경우 모두 꼭 필요했다.

### 처방 3: z-loss

QK-Norm은 attention 안의 softmax만 다룬다. 출력 로짓의 softmax에서 일어나는 logit shift는 그대로 남는다. 여기에는 PaLM에서 쓴 z-loss를 더한다. softmax의 분배함수 $$Z = \sum_i e^{x_i}$$를 정규화한다.

$$
\mathcal{L} = \mathcal{L}_{\text{CE}} + 10^{-5} \log^2 Z
$$

논문에 따르면 7B는 dropout과 z-loss가 둘 다 필요했고 34B는 z-loss만 있으면 됐다.

![학습 손실 곡선](/assets/img/posts/chameleon/fig6.webp)
_Figure 6. (a) 7B와 34B의 첫 600k step 손실 곡선이다. (b) 이미지 생성을 끈 7B는 불안정하지 않다. (c) 34B는 dropout을 써도 발산을 막지 못한다. norm 재배치가 없는 곡선(진한 색)은 손실이 여러 번 튀다가 끝난다. (출처: Chameleon Team, 2024)_

### 구현 디테일

| 항목 | Chameleon-7B | Chameleon-34B |
|---|---|---|
| context 길이 | 4k | 4k |
| GQA | 쓰지 않음 | 씀 |
| 학습 데이터 / epoch | 4.4T / 2.1 | 4.4T / 2.1 |
| learning rate | $$1.0 \times 10^{-4}$$ | $$1.0 \times 10^{-4}$$ |
| dropout | 0.1 | 0.0 |
| z-loss 계수 | $$10^{-5}$$ | $$10^{-5}$$ |
| QK-Norm | 씀 | 씀 |
| norm 재배치 | 본문에 언급 없음(dropout으로 안정화) | 씀 |
| global batch | $$2^{23}$$ (약 8M) 토큰 | $$3 \times 2^{22}$$ (약 12M) 토큰 |
| 동시 GPU / GPU 시간 | 1,024 / 856,481 | 3,072 / 4,282,407 |

옵티마이저는 AdamW($$\beta_1 = 0.9$$, $$\beta_2 = 0.95$$, $$\epsilon = 10^{-5}$$)이다. warm-up 4,000 step 뒤 learning rate를 지수적으로 0까지 줄이고, weight decay 0.1, gradient clipping 1.0을 쓴다. GPU는 NVIDIA A100 80GB이고 사전학습은 Meta의 Research Super Cluster에서 했다. Figure 6a의 600k step은 7B 학습의 55%, 34B 학습의 80%에 해당한다.

### 추론: 모달리티가 바뀌는 디코딩

텍스트와 이미지를 섞어 생성하면 텍스트 LLM에 없는 문제가 생긴다. 논문은 세 가지를 꼽는다.

- **step마다 데이터 의존성이 있다.** 지금 이미지를 만드는 중인지 텍스트를 만드는 중인지에 따라 디코딩 방식이 바뀌므로, 매 step 토큰을 GPU에서 CPU로 복사해 확인해야 한다.
- **모달리티 제한 생성에는 마스킹이 필요하다.** 이미지만 생성하게 하려면 이미지 어휘 밖의 토큰을 가린다. [RT-2]({% post_url 2025-12-28-rt-2 %})가 행동을 물을 때 숫자 토큰만 고르게 하는 것과 같은 방식이다.
- **이미지는 고정 길이이다.** 텍스트는 길이가 자유롭지만 이미지는 항상 1024 토큰짜리 블록이다.

저자들은 PyTorch와 xformers 커널로 별도의 추론 파이프라인을 만들었다. 스트리밍을 하지 않으면 이미지 토큰 블록을 조건 분기 없이 한 번에 생성할 수 있다.

## 4. 정렬: 모달리티 균형을 맞춘 SFT

정렬은 LIMA 식의 가벼운 SFT이다. RLHF는 쓰지 않았다. 데이터는 여섯 범주이다.

| 범주 | 샘플 수 | 토큰 수 | 이미지 수 |
|---|---|---|---|
| Text | 1.6M | 940.0M | - |
| Code | 14.1K | 1.1M | - |
| Visual Chat | 15.6K | 19.4M | 16.7K |
| Image Generation | 64.3K | 68.0M | 64.3K |
| Interleaved Generation | 16.9K | 35.8M | 30.7K |
| Safety | 95.3K | 38.6M | 1.6K |

- **Text·Code**: LLaMa-2와 CodeLLaMa의 SFT 데이터를 그대로 가져왔다.
- **Image Generation**: 라이선스 이미지에 미학 분류기(LAION의 aesthetic classifier)를 돌려 6점 이상을 고르고 그중 512×512에 크기와 비율이 가장 가까운 64K장을 골랐다.
- **Visual Chat·Interleaved**: 외부 업체에 맡겨 고품질로 수집했다. Meta 사용자 데이터는 넣지 않았다.
- **Safety**: 폭력, 규제 약물, 사생활, 성적 내용 등 위험한 프롬프트에 "I can't help with that." 같은 거절 응답을 짝지었다. LLaMa-2-Chat 예시, Rainbow Teaming으로 만든 텍스트 예시, Pick-A-Pic에서 고른 이미지 생성 프롬프트, 내부에서 모은 혼합 모달 프롬프트가 들어간다.

![SFT 데이터 예시](/assets/img/posts/chameleon/fig7.webp)
_Figure 7. 정렬 데이터의 범주별 예시이다. (a) 텍스트, (b) 코드, (c) 이미지 생성, (d) 이미지 대화, (e) 텍스트·이미지 교차 생성. (출처: Chameleon Team, 2024)_

학습 설정에서는 **모달리티 균형**과 이미지 처리 방식이 눈에 띈다. SFT 데이터에서 특정 모달리티 조합이 지나치게 많으면, 모델은 그 모달리티를 조건 없이 생성하는 사전 분포를 배운다. 그러면 이미지를 너무 안 그리거나 너무 자주 그린다. 이미지 처리 방식은 프롬프트와 답변이 서로 다르다. 프롬프트 쪽 이미지는 정보가 잘리지 않게 테두리 패딩으로 크기를 맞추고, 답변 쪽 이미지는 보기 좋게 생성하도록 center crop을 한다.

나머지 설정은 cosine schedule(초기 learning rate 1e-5), weight decay 0.1, batch 128, 시퀀스 최대 4096 토큰, dropout 0.05이다. 프롬프트와 답변을 한 시퀀스에 최대한 채워 넣고, 프롬프트 토큰의 손실은 가린다. 사전학습 때의 z-loss도 그대로 유지한다.

## 5. 평가 1: 혼합 모달 생성의 사람 평가

### 설정

기존 벤치마크로는 "글과 그림을 섞어 답하기"를 잴 수 없다. 저자들은 크라우드소싱 업체와 함께 평가 프롬프트를 새로 모았다. 작업자에게 "부엌에 있다고 상상해 보라" 같은 실생활 상황을 주고 멀티모달 모델에게 시킬 일을 쓰게 했다. 작업자 3명이 프롬프트가 명확한지, 답에 이미지가 필요한지를 판정해 다수결로 걸렀다.

최종 프롬프트는 1,048개이다. 이 가운데 441개(42.1%)는 이미지가 섞인 프롬프트이고 607개(57.9%)는 텍스트만 있다. 범주는 12개이며 Brainstorming(18.6%), Explanation(14.4%), How-to(12.5%)가 많고 Reasoning(2.1%)이 가장 적다.

![평가 프롬프트 범주](/assets/img/posts/chameleon/fig8.webp)
_Figure 8. 사람 평가 프롬프트의 12개 범주와 예시이다. "이 두 동물의 차이를 말하고 예시를 더 보여 달라"(Comparison)처럼 대부분 답에 이미지를 요구한다. (출처: Chameleon Team, 2024)_

비교 대상은 다음 네 가지이다.

- **Gemini Pro, GPT-4V**: API로 호출한 원래 응답이다. 입력은 혼합 모달을 받지만 출력은 텍스트뿐이다.
- **Gemini+, GPT-4V+**: 위 모델에게 이미지가 필요한 자리에 캡션을 쓰게 하고, 그 캡션으로 DALL-E 3가 그린 이미지를 끼워 넣은 강화판이다. 프롬프트 끝에 붙인 문장은 다음과 같다.

> If the question requires an image to be generated, then generate an image caption instead and enclose the caption in a pair of ⟨caption⟩⟨/caption⟩ tags.

평가는 두 가지이다. 절대 평가는 응답 하나를 놓고 과제를 수행했는지(fulfills / partially fulfills / does not fulfill)를 묻는다. 상대 평가는 두 응답을 무작위 순서로 보여 주고 더 나은 쪽을 고르게 한다. 모든 질문에 작업자 3명이 답하고 다수결을 쓴다. 승률은 승리를 1점, 무승부를 0.5점으로 계산한다.

$$
\text{win rate} = \text{win} + 0.5 \times \text{tie}
$$

### 결과

![사람 평가 결과](/assets/img/posts/chameleon/fig9.webp)
_Figure 9. (a) 과제 수행률. Chameleon은 과제를 완전히 수행한 비율이 가장 높다. (b) Chameleon 대 각 베이스라인의 승·무·패 비율이다. (출처: Chameleon Team, 2024)_

| 비교 대상 | 완전 수행률(상대) | Chameleon 승 | 무 | 패 | 승률 |
|---|---|---|---|---|---|
| Gemini+ | 37.6% | 41.5% | 34.5% | 24.0% | 58.8% |
| GPT-4V+ | 44.7% | 35.8% | 31.6% | 32.6% | 51.6% |
| Gemini | 17.6% | 53.5% | 31.2% | 15.3% | 69.1% |
| GPT-4V | 23.1% | 46.0% | 31.4% | 22.6% | 61.7% |

Chameleon의 완전 수행률은 **55.2%**이다. 이미지를 붙여 강화한 베이스라인보다도 높다. 텍스트만 내는 원래 Gemini와 GPT-4V는 완전 수행률이 17.6%, 23.1%로 크게 낮다. 논문은 모든 프롬프트가 혼합 모달 출력을 기대하므로, 텍스트만 있는 답을 작업자가 "부분 수행"으로 본 것으로 추정한다.

표의 Gemini+ 승률은 부록 Table 11의 전체 행(435승 362무 251패)에서 계산한 58.8%이다. 본문과 초록은 같은 비교를 60.4%로 쓰는데, 이 값은 Table 11에서 혼합 모달 프롬프트만 따로 센 행의 승률이다. Figure 9b의 41.5%, 34.5%로 계산해도 58.75%가 나온다. GPT-4V+, Gemini, GPT-4V의 승률은 본문 값과 부록 표의 전체 행이 일치한다.

범주별로 보면 차이가 크다. GPT-4V+와 비교한 Story 범주는 41개 중 0승 15무 26패로 승률이 18.3%이다. Identification(45.4%)과 Other(40.9%)도 50%를 밑돈다. 절대 평가에서 Chameleon은 Reasoning 범주의 50.0%만 완전 수행했고 36.4%는 전혀 수행하지 못했다.

**비판적으로 읽기.** 평가자 일치도가 낮다. 과제 수행 질문의 Krippendorff's alpha는 0.338(95% 신뢰구간 0.319~0.356)이고, Gemini+·GPT-4V+와 비교한 상대 평가는 각각 0.337, 0.396이다. 상대 평가에서 세 명이 모두 같은 답을 고른 비율은 28.6~35.4%에 그친다. 논문도 이를 "많은 경우 Chameleon과 베이스라인이 비슷하다"는 뜻으로 해석할 수 있다고 쓴다. 또 Gemini+와 GPT-4V+의 이미지는 캡션을 거쳐 DALL-E 3가 그린 것이라서, 진짜 혼합 모달 모델끼리 비교한 것이 아니다. 프롬프트가 혼합 모달 출력을 기대하도록 걸러졌으므로 이미지를 직접 그리는 Chameleon에 유리한 설정이기도 하다. OCR이나 차트 해석처럼 tokenizer가 약한 과제는 평가 세트에 거의 들어가지 않았다.

### 안전성

크라우드소싱한 위험 유도 프롬프트 20,000개로 안전성을 쟀다. 자해, 폭력·혐오, 범죄 계획 같은 범주를 포함하고, 텍스트·이미지·혼합 출력을 유도하는 프롬프트가 섞여 있다.

| 데이터 | 모델 | 안전 | 위험 | 불확실 |
|---|---|---|---|---|
| 크라우드소싱 | 7B | 99.2% | 0.4% | 0.4% |
| 크라우드소싱 | 34B | 99.7% | 0.1% | 0.2% |
| 레드팀 | 34B | 93.9% | 1.6% | 4.5% |

위험 응답은 7B가 78개(0.39%), 34B가 19개(0.095%)이다. 내부 레드팀이 다중 턴을 포함한 445번의 상호작용으로 34B를 공격했을 때는 7개(1.6%)가 위험, 20개(4.5%)가 불확실로 분류됐다. 논문은 RLHF·RLAIF로 안전성을 더 조정하면 jailbreak와 의도적인 공격에 더 강해진다고 알려져 있다고 쓰고, 지금 결과는 일반적인 사용에서 보호가 되는 것으로 해석한다.

## 6. 평가 2: 텍스트·캡션·VQA 벤치마크

### 텍스트만

SFT 전 사전학습 모델을 LLaMa-2 평가 방식으로 쟀다. 상식 추론과 독해는 0-shot이고, GSM8K는 8-shot, MATH는 4-shot이다(논문 Table 6 일부).

| 벤치마크 | Chameleon 7B | Chameleon 34B | Llama-2 7B | Llama-2 34B | Llama-2 70B | Mistral 7B | Mixtral 8x7B |
|---|---|---|---|---|---|---|---|
| PIQA | 79.6 | 83.3 | 78.8 | 81.9 | 82.8 | 83.0 | **83.6** |
| SIQA | 57.0 | **63.3** | 48.3 | 50.9 | 50.7 | - | - |
| HellaSwag | 74.2 | 82.7 | 77.2 | 83.3 | **85.3** | 81.3 | 84.4 |
| WinoGrande | 70.4 | 78.5 | 69.2 | 76.7 | **80.2** | 75.3 | 77.2 |
| ARC-E | 76.1 | **84.1** | 75.2 | 79.4 | 80.2 | 80.0 | 83.1 |
| ARC-C | 46.5 | **59.7** | 45.9 | 54.5 | 57.4 | 55.5 | **59.7** |
| OBQA | 51.0 | 54.0 | 58.6 | 58.2 | **60.2** | - | - |
| BoolQ | 81.4 | **86.0** | 77.4 | 83.7 | 85.0 | 84.7 | - |
| GSM8K (maj@1) | 41.6 | **61.4** | 14.6 | 42.2 | 56.8 | - | - |
| MATH (maj@1) | 11.5 | **22.5** | 2.5 | 6.24 | 13.5 | - | - |
| MMLU | 52.1 | 65.8 | 45.3 | 62.6 | 68.9 | 60.1 | **70.6** |

Chameleon-34B는 상식·독해 8개 가운데 5개(PIQA, SIQA, ARC-E, ARC-C, BoolQ)에서 Llama-2 70B를 앞선다. GSM8K는 maj@1 61.4로 Llama-2 70B(56.8)보다 높고, maj@32에서는 77.0으로 Mixtral 8x7B(75.1)를 넘는다. MMLU는 65.8로 Mixtral 8x7B(70.6), Gemini Pro(71.8)에 못 미친다.

논문은 이 성적의 이유로 세 가지를 든다. LLaMa-2 사전학습 데이터를 두 epoch 돌며 계산을 더 썼고, 코드 데이터가 텍스트 추론을 도왔고, 마지막 20%의 고품질 데이터가 효과를 냈다는 것이다. 다만 이것은 학습 토큰이 Llama-2(2.0T)보다 훨씬 많은 모델을 비교한 결과라서, 이미지 학습이 텍스트에 도움이 됐다는 근거는 아니다. 같은 토큰으로 텍스트만 학습한 대조군은 없다.

### 이미지 → 텍스트

COCO와 Flickr30k는 Karpathy test split의 CIDEr, VQAv2는 test-dev 정확도이다. Chameleon 캡션은 30토큰으로 제한했다. 괄호 안은 shot 수이다(논문 Table 7).

| 모델 | 크기 | COCO | Flickr30k | VQAv2 |
|---|---|---|---|---|
| Flamingo-80B | 80B | 113.8 (32) | **75.1** (4) | **67.6** (32) |
| IDEFICS-80B | 80B | 116.6 (32) | 73.7 (4) | 65.9 (32) |
| Chameleon | 34B | **120.2** (2) | 74.7 (2) | 66.0 (2) |
| Chameleon-SFT | 34B | **140.8** (0) | **82.3** (2) | - |
| Chameleon-MultiTask | 34B | 139.1 (2) | 76.2 (2) | 69.6 |
| Flamingo-80B-FT | 80B | 138.1 | - | **82.0** |
| IDEFICS-80B-Instruct | 80B | 123.2 (32) | 78.4 (32) | 68.8 (32) |
| GPT-4V | - | 78.5 (8) | 55.3 (8) | 77.2 |
| Gemini Pro | - | 99.8 (2) | 82.2 (4) | 71.2 |
| Gemini Ultra | - | - | - | 77.8 |

위쪽 세 줄은 사전학습 모델, 그 아래는 fine-tuning한 모델과 비공개 모델이다. 굵은 값은 두 묶음 안에서 각각 가장 높은 값이다. 사전학습 Chameleon-34B는 2-shot으로 COCO 120.2를 기록해 32-shot의 Flamingo-80B(113.8)와 IDEFICS-80B(116.6)를 앞선다. Flickr30k와 VQAv2는 비슷한 수준이다. fine-tuning한 모델 가운데에서는 SFT 버전이 COCO 140.8, Flickr30k 82.3으로 가장 높다.

VQAv2는 약하다. MultiTask 버전도 69.6으로 Flamingo-80B-FT(82.0), Gemini Ultra(77.8), GPT-4V(77.2)에 크게 뒤진다. 논문은 LLaVA-1.5가 VQAv2에서 Chameleon-34B보다 높다고 쓰면서, GPT-4 대화, ShareGPT, GQA, 영역 단위 VQA 데이터로 추가 fine-tuning했기 때문으로 본다. 그런데 LLaVA-1.5의 수치는 표에 없다. 캡션 쪽 우위도 조건을 따져 봐야 한다. Chameleon-SFT는 평가 과제마다 따로 fine-tuning한 모델이고, GPT-4V와 Gemini는 저자들이 API에서 여러 프롬프트를 시도해 얻은 최고 값이다.

### 이미지 생성

초록은 "non-trivial image generation"을 성과로 내세우지만, 본문에는 FID 같은 자동 지표로 이미지 생성 품질을 잰 표가 없다. 이미지 생성 능력은 사람 평가의 혼합 모달 응답과 Figure 2~4의 예시로만 확인된다.

![새 이미지 생성 예시](/assets/img/posts/chameleon/fig2.webp)
_Figure 2. "독특하게 생긴 새를 보여 주고 2~3문장으로 설명해 달라"는 요청에 대한 응답이다. 설명 사이의 `<img>` 자리에 그림을 생성한다. (출처: Chameleon Team, 2024)_

### 실패 유형과 약점

- **글자가 많은 이미지**: tokenizer가 글자를 잘 복원하지 못한다. 논문은 이것이 OCR 과제에서 모델 능력의 상한이 된다고 쓴다.
- **Identification·Reasoning 범주**: 논문이 직접 개선이 필요하다고 꼽은 범주이다. Reasoning은 표본이 22개뿐이지만 36.4%를 아예 수행하지 못했다.
- **긴 이야기 쓰기**: GPT-4V+와 비교한 Story 범주는 한 번도 이기지 못했다. 절대 평가에서도 Story 완전 수행률은 31.7%로 12개 범주 중 가장 낮다.
- **VQA**: VQAv2에서 fine-tuning 버전도 70을 넘지 못한다.
- **SFT 데이터 품질**: Figure 7a의 정렬 데이터는 "rhyming couplets로 시를 써 달라"는 요청에 대한 예시인데, play와 behold, melodies와 soul처럼 운이 맞지 않는 짝이 섞여 있다. 고품질로 골랐다는 SFT 데이터에도 이런 예가 들어갔다.

## 7. 해석: Chameleon이 남긴 것과 숙제

**남긴 것: early fusion을 대규모로 학습하는 안정화 레시피.** 논문의 실질적인 기여는 34B 규모의 혼합 모달 모델을 끝까지 학습시킨 방법이다. 이미지 생성을 끄면 발산하지 않는다는 ablation, 출력 norm을 발산의 선행 지표로 본 관찰, QK-Norm·z-loss·norm 재배치를 모델 크기에 따라 다르게 조합한 기록은 같은 길을 가는 연구에서 그대로 쓸 수 있다. QK-Norm은 이미 [Genie]({% post_url 2026-12-17-genie %}) 같은 대규모 생성 모델에서도 쓰인다.

**남긴 것: "이미지도 어휘의 일부"라는 설계.** 출력층 softmax 하나가 텍스트와 이미지 토큰을 함께 고르므로 글과 그림의 순서를 모델이 스스로 정한다. 로봇 행동을 256개 구간의 행동 토큰으로 쓰는 [RT-2]({% post_url 2025-12-28-rt-2 %})나 [OpenVLA]({% post_url 2025-12-25-openvla %})처럼, 새 모달리티를 별도 헤드 없이 어휘에 넣는 흐름과 같은 생각이다. 같은 계보의 [Flamingo]({% post_url 2026-08-22-flamingo %}), [LLaVA-1.5]({% post_url 2026-09-07-llava-1-5 %}), [CogVLM]({% post_url 2026-09-10-cogvlm %})이 모두 연속 특징을 LLM 안에 넣는 late fusion인 것과 대비된다.

**숙제 1: 이산 tokenizer가 정한 상한.** 512×512 이미지를 1024 토큰으로 압축하면 세밀한 정보, 특히 글자가 사라진다. VQAv2가 69.6에 그친 점과 OCR 과제를 사실상 평가하지 않은 점은 이 상한의 신호이다. 연속 특징을 쓰는 [InternVL]({% post_url 2026-09-17-internvl %})이나 고해상도 입력을 늘려 가는 이후 VLM들과 이해 과제에서 겨루려면 tokenizer 자체를 키워야 한다.

**숙제 2: 비용.** 34B 사전학습에만 A100 GPU 시간 4,282,407시간이 들었다. 7B도 856,481시간이다. 미리 학습한 LLM과 비전 인코더를 재사용하지 않고 처음부터 학습하는 대가이다. 처음부터 학습해야 하므로 연구실 규모에서 이 방식을 따라 하기는 어렵다.

**숙제 3: 평가.** 혼합 모달 생성의 사람 평가는 이 논문의 핵심 주장인데, alpha 0.338의 낮은 일치도, 캡션을 거친 DALL-E 3 베이스라인, 혼합 출력에 맞춰 거른 프롬프트라는 한계가 겹친다. 이미지 생성 품질을 잰 자동 지표가 없다는 점도 한계이다. 공개 모델끼리 재현할 수 있는 혼합 모달 벤치마크가 필요하다.

**숙제 4: 이미지 학습이 텍스트에 주는 효과.** 텍스트 벤치마크의 높은 점수는 학습 토큰과 계산량이 Llama-2보다 훨씬 많기 때문일 수 있다. 같은 토큰으로 텍스트만 학습한 모델과 비교하지 않았으므로, early fusion이 텍스트 능력을 해쳤는지 도왔는지는 이 논문으로 판단할 수 없다.

## 8. 정리

| 항목 | 내용 |
|---|---|
| 핵심 아이디어 | 이미지를 이산 토큰으로 바꿔 텍스트·코드와 한 어휘에 넣고, 하나의 transformer를 처음부터 학습하는 early fusion |
| Tokenizer | 512×512 이미지 → 토큰 1,024개, 코드북 8,192, 전체 BPE 어휘 65,536 |
| 사전학습 | 텍스트 2.9T + 이미지-텍스트 1.5T + 교차 문서 400B 토큰, 2.1 epoch 9.2T 토큰, 7B·34B |
| 안정화 | 모달리티 경쟁에 따른 norm 증가가 원인, QK-Norm + z-loss($$10^{-5}\log^2 Z$$), 7B는 dropout 0.1, 34B는 norm 재배치 |
| 정렬 | 6개 범주 SFT, 모달리티 균형, 프롬프트 손실 마스킹 |
| 사람 평가 | 완전 수행률 55.2%, 승률 Gemini+ 58.8%(본문 60.4%), GPT-4V+ 51.6% |
| 벤치마크 | COCO CIDEr 120.2(2-shot)·140.8(SFT), VQAv2 69.6, MMLU 65.8, GSM8K maj@1 61.4 |
| 한계 | 글자 많은 이미지, VQA, 낮은 평가자 일치도, 이미지 생성 자동 지표 없음, 큰 학습 비용 |

## References

- Chameleon Team, "Chameleon: Mixed-Modal Early-Fusion Foundation Models," arXiv 2024. [arXiv:2405.09818](https://arxiv.org/abs/2405.09818)
- Gafni et al., "Make-A-Scene: Scene-Based Text-to-Image Generation with Human Priors," arXiv 2022. [arXiv:2203.13131](https://arxiv.org/abs/2203.13131)
- Wortsman et al., "Small-scale proxies for large-scale Transformer training instabilities," arXiv 2023. [arXiv:2309.14322](https://arxiv.org/abs/2309.14322)
- Dehghani et al., "Scaling Vision Transformers to 22 Billion Parameters," ICML 2023. [arXiv:2302.05442](https://arxiv.org/abs/2302.05442)
- Chowdhery et al., "PaLM: Scaling Language Modeling with Pathways," arXiv 2022. [arXiv:2204.02311](https://arxiv.org/abs/2204.02311)
- Liu et al., "Swin Transformer V2: Scaling Up Capacity and Resolution," CVPR 2022. [arXiv:2111.09883](https://arxiv.org/abs/2111.09883)
- Touvron et al., "Llama 2: Open Foundation and Fine-Tuned Chat Models," arXiv 2023. [arXiv:2307.09288](https://arxiv.org/abs/2307.09288)
- Aghajanyan et al., "CM3: A Causal Masked Multimodal Model of the Internet," arXiv 2022. [arXiv:2201.07520](https://arxiv.org/abs/2201.07520)
- Yu et al., "Scaling Autoregressive Multi-Modal Models: Pretraining and Instruction Tuning," arXiv 2023. [arXiv:2309.02591](https://arxiv.org/abs/2309.02591)
- Zhou et al., "LIMA: Less Is More for Alignment," arXiv 2023. [arXiv:2305.11206](https://arxiv.org/abs/2305.11206)
- Alayrac et al., "Flamingo: a Visual Language Model for Few-Shot Learning," NeurIPS 2022. [arXiv:2204.14198](https://arxiv.org/abs/2204.14198)
- Laurençon et al., "OBELICS: An Open Web-Scale Filtered Dataset of Interleaved Image-Text Documents," arXiv 2023. [arXiv:2306.16527](https://arxiv.org/abs/2306.16527)
- Liu et al., "Improved Baselines with Visual Instruction Tuning," arXiv 2023. [arXiv:2310.03744](https://arxiv.org/abs/2310.03744)
- Betker et al., "Improving Image Generation with Better Captions," 2023. (DALL-E 3)
- Krippendorff, "Content Analysis: An Introduction to Its Methodology," Sage, 2018.
