---
title: "[VLM] PaliGemma(A versatile 3B VLM for transfer): 바로 쓰는 모델이 아니라 잘 옮겨 가는 3B 기반 모델"
date: 2026-09-28 22:01:00 +0900
categories: [Transformer, VLM]
tags: [paligemma, vision-language, siglip, gemma, prefix-lm, transfer-learning, pali, multimodal-pretraining]
description: "PaliGemma: A versatile 3B VLM for transfer(arXiv 2024) 논문 리뷰. SigLIP-So400m과 Gemma-2B를 선형층 하나로 잇고, prefix-LM 마스크와 아무것도 얼리지 않는 단계별 사전학습으로 만든 기반 VLM을 정리한다. 40개 가까운 과제의 전이 결과와 마스크·동결·연결부·해상도 ablation을 수치로 읽고, π0·π0.5의 백본으로 이어진 흐름을 해석한다."
math: true
---

> - **논문**: PaliGemma: A versatile 3B VLM for transfer
> - **저자**: Lucas Beyer, Andreas Steiner, André Susano Pinto, Alexander Kolesnikov, Xiao Wang, Daniel Salz 외 (Google DeepMind)
> - **공개**: arXiv 2024 · [arXiv:2407.07726](https://arxiv.org/abs/2407.07726) · [Code](https://github.com/google-research/big_vision)
{: .prompt-tip }

> [PaLI]({% post_url 2026-08-23-pali %}) 계열은 큰 ViT와 큰 언어 모델을 함께 키워 성능을 올렸고, PaLI-3는 [SigLIP]({% post_url 2026-08-29-siglip %}) 이미지 인코더로 5B 모델이 10배 큰 PaLI-X와 맞먹는다는 것을 보였다. 한편 같은 시기의 공개 VLM 가운데 상당수는 LLaVA처럼 이미지 인코더를 얼리고 GPT-4가 만든 지시 데이터로 곧장 "쓸 만한" 채팅 모델을 만드는 쪽으로 갔다. **PaliGemma**는 PaLI 계열을 공개 모델로 이으면서 반대 방향을 택한다. SigLIP-So400m과 Gemma-2B를 선형층 하나로 잇고, 아무것도 얼리지 않은 채 10억 개 예시로 여러 기술을 섞어 가르친다. 그런 다음 지시 튜닝 없이 "전이하기 좋은 기반 모델"로 내놓는다. 3B가 안 되는 이 모델은 전이 후 COCO 캡션 CIDEr 141.9, ScienceQA 95.4%를 내고, 학습한 적 없는 MMVP에서 47.3%로 GPT-4V(38.7%)와 Gemini(40.7%)를 넘는다.

## 1. 문제: 작은 공개 VLM을 "잘 옮겨 가는" 기반으로 만들기

2024년 무렵의 VLM은 이미지 인코더 + 연결부 + 언어 모델의 3단 구조로 굳어졌다. 차이는 무엇을 얼리고 무엇으로 학습하느냐에서 난다. 논문은 기존 관행과 다른 지점을 다음처럼 짚는다.

- **멀티모달 사전학습에서 이미지 인코더를 얼린다.** PaLI 이전 버전을 포함한 대부분의 VLM은 LiT의 관찰(멀티모달 학습이 사전학습된 이미지 인코더의 표현을 망친다)을 따라 첫 멀티모달 단계에서 인코더를 고정한다. 그 결과 [CLIP]({% post_url 2026-08-09-clip %})·SigLIP 같은 대조 학습 모델이 원래 약한 공간·관계 이해는 그대로 남는다.
- **모달리티 정렬에만 그친다.** [LLaVA]({% post_url 2026-09-01-llava %})와 그 파생 모델은 약 100만 개 규모의 데이터로 연결부를 맞추고 바로 지시 튜닝으로 넘어간다. 논문은 [BLIP-2]({% post_url 2026-08-28-blip-2 %}), InternVL, [Qwen-VL]({% post_url 2026-09-06-qwen-vl %}), [Idefics2]({% post_url 2026-09-22-idefics2 %})처럼 10억 개 안팎을 보는 긴 사전학습 쪽에 선다.
- **더 큰 상용 모델의 출력을 학습 데이터로 쓴다.** LLaVA의 지시 데이터는 GPT-4가 만들었다. PaliGemma의 사전학습 과제는 어느 것도 더 큰 상용 VLM의 출력이 아니다.
- **기반 모델과 fine-tuning 결과가 섞인다.** 지시 튜닝을 마친 모델만 공개되면, 사전학습 자체가 얼마나 좋은지 따로 재기 어렵다.

논문의 답은 네 단계 학습이다. **Stage0**(공개 단일 모달 체크포인트), **Stage1**(아무것도 얼리지 않는 긴 멀티모달 사전학습), **Stage2**(해상도 올리기), **Stage3**(과제별 전이)이다. 구조 쪽에서는 prefix-LM 마스크와 선형 연결부가 핵심 선택이다.

## 2. 구조: SigLIP 토큰을 Gemma 입력 앞에 붙인다

PaliGemma의 입력은 이미지 한 장 이상과 과제를 설명하는 텍스트(prefix)이고, 출력은 텍스트(suffix)이다. 분류, 캡션, VQA는 물론 검출과 분할도 출력을 텍스트로 바꿔 같은 틀에 넣는다.

1. 이미지를 고정 크기 정사각형(224, 448, 896px)으로 줄이고 SigLIP 인코더에 넣어 이미지 토큰 $$N_{\text{img}}$$개를 얻는다.
2. 이미지 토큰을 선형층으로 Gemma 어휘 임베딩 차원에 투영한다. 이 선형층은 0으로 초기화한다.
3. 텍스트는 Gemma의 SentencePiece 토크나이저로 $$N_{\text{txt}}$$개 토큰으로 바꾼다.
4. 이미지 토큰을 맨 앞에 두고 텍스트 토큰을 이어 붙여 Gemma 디코더에 넣는다. Gemma가 suffix를 자기회귀로 생성한다.

![PaliGemma 구조](/assets/img/posts/paligemma/fig1.webp)
_Figure 1. PaliGemma 구조이다. SigLIP 400M 비전 모델의 출력이 선형 투영을 거쳐 Gemma 2B 디코더에 들어가고, "Where is the photographer resting?"에 "In a hammock under a tree on a tropical beach"라고 답한다. (출처: Beyer et al., 2024)_

| 구성요소 | 선택 | 이유 (논문) |
|---|---|---|
| 이미지 인코더 | SigLIP의 "shape optimized" ViT-So400m | 대조 학습 sigmoid 손실로 크게 사전학습했고, 크기 대비 성능이 좋다. PaLI-3 등이 쓴 ViT-G보다 훨씬 작다 |
| 언어 모델 | Gemma-2B v1.0, raw pretrained 체크포인트 | 크기와 성능의 균형. 지시 튜닝 버전이 아니다 |
| 연결부 | 선형층 하나 | MLP 같은 복잡한 대안이 뚜렷한 이점을 주지 않았다(5.5절) |

Gemma는 Gemini와 같은 연구·기술로 만든 decoder-only 공개 LLM 계열로, 2B와 7B가 있다. PaLI는 원래 encoder-decoder 언어 모델(mT5, UL2)을 썼는데, 최근 공개 LLM이 모두 decoder-only라서 PaliGemma도 그쪽으로 옮겼다. 논문은 큰 LLM이 수학 추론 같은 과제에서는 낫지만, PaLI-3가 보였듯 시각-언어 과제 대부분에서는 잘 학습된 작은 모델로 충분하다고 본다. PaLI-3(2B 비전 + 3B 언어)는 55B PaLI-X(22B + 32B), 562B [PaLM-E]({% post_url 2026-08-26-palm-e %})(22B + 540B)와 비슷한 성능을 냈다.

### 토큰 배치와 prefix-LM 마스크

디코더에 들어가는 시퀀스는 다음과 같다.

```text
tokens = [image tokens..., BOS, prefix tokens..., SEP, suffix tokens..., EOS, PAD...]
```

이미지 토큰을 맨 앞에 두므로 위치 표시용 특수 토큰이 따로 필요 없다. SEP는 줄바꿈 `\n`이며 prefix에는 나오지 않는다. 토크나이저가 SEP를 prefix 끝이나 suffix 앞과 합치지 않도록 따로 토큰화한다.

마스크는 prefix-LM이다. 이미지와 prefix 토큰은 서로 전부 본다(양방향). suffix만 자기회귀 마스크를 쓴다. 논문은 작은 모델의 용량을 최대한 쓰기 위해서라고 설명한다. 이미지 토큰이 질문(prefix)을 "미리 보고" 표현을 바꿀 수 있다. 손실은 suffix 토큰에만 건다. 시퀀스 길이 $$N_{\text{txt}}$$는 이미지 토큰을 빼고 prefix와 suffix를 합한 길이를 가리킨다.

![Prefix-LM 마스크](/assets/img/posts/paligemma/fig2.webp)
_Figure 2. PaliGemma의 prefix-LM 마스크이다. 이미지와 prefix 전체에는 블록 attention을, suffix에는 자기회귀 attention을 쓴다. 각 칸은 행이 열을 볼 수 있는지를 나타낸다. (출처: Beyer et al., 2024)_

이 그림은 본문 설명과 조금 다르게 그려져 있다. img1 행은 아무 칸도 체크되어 있지 않고, img2 행은 img1만 본다. 본문대로라면 img1, img2 행도 img3 행처럼 이미지와 prefix 열을 모두 봐야 한다. 그림을 읽을 때는 img3~[sep] 행이 본문의 의도라고 보면 된다.

이미지 해상도는 이미지 토큰 수를 정한다. 224, 448, 896px에서 각각 256, 1024, 4096개이다. 동영상은 16프레임으로 뽑아 프레임마다 따로 인코딩하고, 구분 토큰 없이 이어 붙인다. 224px 16프레임은 4096개로, 896px 이미지 한 장과 같다. NLVR2처럼 이미지 두 장을 보는 과제도 같은 방식으로 이어 붙인다.

prefix-LM 마스크가 무엇을 바꾸는지는 작은 attention 층 하나로 확인할 수 있다. 같은 이미지에 질문만 바꿔 넣고, 이미지 토큰의 출력이 달라지는지 본다.

```python
import torch

torch.manual_seed(0)
torch.set_num_threads(1)

# 해상도별 이미지 토큰 수: SigLIP So400m은 14px 패치
for res in (224, 448, 896):
    print(f"{res}px -> {(res // 14) ** 2} image tokens")
print(f"16 frames x 224px -> {16 * (224 // 14) ** 2} image tokens")

def prefix_lm_mask(n_img, n_prefix, n_suffix):
    """True = 볼 수 있음. 이미지+prefix는 서로 다 보고, suffix는 causal"""
    n_in, n = n_img + n_prefix, n_img + n_prefix + n_suffix
    causal = torch.tril(torch.ones(n, n, dtype=torch.bool))
    causal[:n_in, :n_in] = True
    return causal

def causal_mask(n):
    return torch.tril(torch.ones(n, n, dtype=torch.bool))

d, n_img, n_pre, n_suf = 16, 4, 3, 3
Wq, Wk, Wv = (torch.randn(d, d) / d**0.5 for _ in range(3))

def attend(x, mask):
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    s = (q @ k.T) / d**0.5
    s = s.masked_fill(~mask, float("-inf"))
    return torch.softmax(s, -1) @ v

img = torch.randn(n_img, d)
suf = torch.randn(n_suf, d)
q_a, q_b = torch.randn(n_pre, d), torch.randn(n_pre, d)   # 같은 이미지에 다른 질문 두 개

n = n_img + n_pre + n_suf
for name, mask in [("prefix-LM", prefix_lm_mask(n_img, n_pre, n_suf)), ("full AR", causal_mask(n))]:
    out_a = attend(torch.cat([img, q_a, suf]), mask)
    out_b = attend(torch.cat([img, q_b, suf]), mask)
    diff = (out_a[:n_img] - out_b[:n_img]).abs().max().item()
    print(f"{name:9s}: 질문을 바꿨을 때 이미지 토큰 출력의 최대 변화 = {diff:.4f}")

print(prefix_lm_mask(2, 2, 2).int())
```

```text
224px -> 256 image tokens
448px -> 1024 image tokens
896px -> 4096 image tokens
16 frames x 224px -> 4096 image tokens
prefix-LM: 질문을 바꿨을 때 이미지 토큰 출력의 최대 변화 = 1.1415
full AR  : 질문을 바꿨을 때 이미지 토큰 출력의 최대 변화 = 0.0000
tensor([[1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1]], dtype=torch.int32)
```

논문이 밝힌 토큰 수(256, 1024, 4096)는 패치 한 변 14px로 계산한 값과 맞는다. 마스크를 전부 자기회귀로 두면 이미지 토큰은 뒤에 오는 질문을 볼 수 없으므로, 질문을 바꿔도 이미지 토큰의 출력 변화는 정확히 0이다. prefix-LM에서는 같은 층 하나만 거쳐도 이미지 표현이 질문에 따라 달라진다. 논문이 "더 많은 토큰이 처음부터 생각에 참여한다"고 설명한 것이 바로 이 차이이다. 다만 이 토이는 표현이 달라진다는 것만 보여 준다. 그 차이가 성능에 도움이 되는지는 5장의 ablation(Figure 5)에서 따로 확인한다.

### 위치·분할 토큰

검출과 분할을 텍스트로 내려고 Gemma 어휘에 새 토큰을 더한다.

- **위치 토큰 1024개**(`<loc0000>`~`<loc1023>`): 정규화한 이미지 좌표를 1024칸으로 나눈 값이다. 검출, 참조 표현, grounded captioning에 쓴다.
- **분할 토큰 128개**(`<seg000>`~`<seg127>`): VQVAE로 토큰화한 단일 물체 마스크이다. 참조 표현 분할에 쓴다.

부록 B의 RefCOCO 예시에서는 prefix로 "the giraffe on the right standing tall"을 받으면 suffix로 위치 토큰 네 개(`<loc0347><loc0553><loc0788><loc0749>`)와 분할 토큰 16개를 낸다.

## 3. 학습: 네 단계, 그리고 아무것도 얼리지 않는다

![학습률 스케줄](/assets/img/posts/paligemma/fig3.webp)
_Figure 3. 단계 전체의 학습률 스케줄이다. 사전학습은 하나로 이어진 rsqrt 곡선이고, SigLIP 쪽은 점선처럼 느린 선형 warm-up을 거친다. 전이는 학습률을 0까지 내리는 cooldown 역할을 한다. (출처: Beyer et al., 2024)_

### Stage0: 공개 체크포인트를 그대로 쓴다

단일 모달 사전학습은 따로 하지 않는다. 공개된 SigLIP과 Gemma 체크포인트를 그대로 가져온다. 5.4절의 ablation에서 어느 쪽이든 무작위 초기화로 되돌리면(reset) 성능이 크게 떨어지므로, 이 단계는 새로 학습하는 것이 없어도 결과를 크게 좌우한다.

### Stage1: 224px에서 10억 개, 동결 없이

| 항목 | 값 |
|---|---|
| 해상도 | 224px ($$N_{\text{img}} = 256$$) |
| 텍스트 길이 | $$N_{\text{txt}} = 128$$ |
| 학습량 | 예시 10억 개(토큰으로는 350B에 조금 못 미침) |
| 동결 | 없음. 이미지 인코더도 학습한다 |
| 이미지 인코더 학습률 | 느린 선형 warm-up |

논문은 관행과 달리 이미지 인코더를 얼리지 않는다. 근거는 CapPa와 LocCa의 결과이다. 캡션처럼 배우기 어려운 과제가 이미지 인코더에 쓸모 있는 신호를 주고, 대조 학습 모델에 없는 공간·관계 이해를 키운다는 것이다. 다만 LiT가 지적한 위험은 남는다. 처음에는 언어 모델이 이미지 토큰과 정렬되어 있지 않아, 언어 모델을 거쳐 온 기울기가 이미지 인코더를 망가뜨릴 수 있다. 그래서 이미지 인코더의 학습률만 천천히 올린다(Figure 3의 점선).

학습은 일부러 길게 잡았다. 5.1절을 보면 10~30배 짧은 Stage1으로도 대표 벤치마크 결과는 괜찮지만, 저자들은 여러 개념·문화·언어를 최대한 넣으려고 10억 개를 택했다.

### 사전학습 과제 혼합

과제마다 고유한 prefix를 붙여 기술끼리 신호가 충돌하지 않게 한다. 목표는 바로 쓸 수 있는 모델이 아니라 여러 "기술"을 익힌 모델이다. 전이 단계에서는 어떤 기술이 필요한지 알아보고 그 과제의 출력 형식에 맞추기만 하면 된다는 것이 논문의 직관이다.

| prefix | 과제 | 데이터 |
|---|---|---|
| `caption {lang}` | 단순 캡션 | 100개 넘는 언어의 WebLI, CC3M-35L. PaLI의 SplitCap 대신 decoder-only에 맞는 일반 캡션 |
| `ocr` | 공개 OCR 시스템이 읽은 이미지 속 글자를 raster 순서로 이어 붙임 | 길이를 맞추려고 일부 조각을 무작위로 건너뛴다(앞부분 편향 방지) |
| `answer en {question}` | 생성한 VQA | CC3M-35L(35개 언어 질문, 영어 답), OpenImages의 물체 중심 질문(목록, 존재, 여러 물체 존재, 새로 넣은 개수 세기 "How many {thing}?") |
| `question {lang} {English answer}` | 생성한 VQG(답을 주고 질문 생성) | CC3M-35L, 35개 언어 |
| `detect {thing} ; {thing} ; ...` | 여러 물체 검출(Pix2Seq 방식) | OWL-ViTv2 방식 pseudo-label |
| `segment {thing} ; {thing} ; ...` | 여러 물체 인스턴스 분할(PaLI-3 방식) | OWL-ViTv2, SAM과 비슷하게 만든 데이터 |
| `caption <ymin><xmin><ymax><xmax>` | 상자 안 내용 캡션(LocCa 방식) | 위치 토큰으로 상자를 지정 |

전이 평가에 쓰는 데이터셋은 사전학습에 넣지 않았고, 그 이미지와 거의 같은 이미지(near-duplicate)도 사전학습 데이터에서 지웠다.

### Stage2: 448px, 896px로 짧게

Stage1 모델은 224px만 이해한다. 작은 물체의 검출·분할, 차트·인포그래픽·문서의 작은 글자 읽기에는 해상도가 모자란다. 그래서 체크포인트를 두 개 더 만든다.

| 해상도 | 추가 예시 | 텍스트 길이 |
|---|---|---|
| 448px | 5천만 개 | $$N_{\text{txt}} = 512$$ |
| 896px | 1천만 개 더 | $$N_{\text{txt}} = 512$$ |

과제 구성은 Stage1과 같고, 고해상도가 필요한 과제(OCR, 검출, 분할)의 표본 비율만 크게 올린다. 이 과제들은 suffix를 길게 만들 수 있다. OCR이면 이미지의 글자를 모두 읽게 하고, 검출·분할이면 주석이 있는 물체를 모두 찾게 한다. 그래서 텍스트 길이를 512로 늘린다.

### Stage3: 과제별 전이

Stage1·2의 결과는 224px, 448px, 896px 체크포인트 세 개이다. 이 모델들은 학습 신호의 밀도에 맞춰 사전학습했기 때문에 그대로는 사용자 친화적이지 않다. 전이할 때는 모든 파라미터를 fine-tuning한다. 논문이 권하는 탐색 범위는 다음과 같다(중요한 순서).

| 하이퍼파라미터 | 범위 |
|---|---|
| 해상도(체크포인트) | 224, 448, 896 |
| Epoch | 1, 3, 10, 30, 100 |
| 학습률 | 3e-5, 1e-5, 3e-6 |
| Label smoothing | 0.0, 0.1, 0.3 |
| LLM dropout | 0.0, 0.1, 0.3 |
| Weight decay | 0.0 또는 0.1 × 학습률 |
| ViT 동결 | false, true |
| 디코딩 | 캡션에는 beam search가 도움이 될 수 있다 |

6.2절에서 모든 과제에 쓰는 단일 설정은 학습률 1e-5, 배치 256, dropout·label smoothing·weight decay 없음, 동결 없음이다. epoch만 과제별 최적값을 쓰되 10으로 제한한다.

### 구현 디테일

| 항목 | 값 |
|---|---|
| 코드베이스 | big_vision (JAX), Cloud TPUv5e |
| 분산 | 데이터·파라미터·optimizer 상태를 모든 장치에 나누는 FSDP(ZeRO-DP 방식), GSPMD |
| 효율 | MFU 55%, 장치당 초당 5189 토큰 |
| 정밀도 | 파라미터와 optimizer 상태는 float32. 추론은 bfloat16으로도 똑같이 잘 된다고 확인 |
| 학습 시간 | TPUv5e-256에서 Stage1 3일 조금 못 미침, Stage2 해상도마다 15시간 |
| 토큰 수 | Stage1 350B보다 조금 적음, Stage2 둘 합쳐 약 90B |
| 전이 | TPUv3-32에서 과제에 따라 20분~10시간 |
| 전처리 | 프레임워크마다 다른 이미지 처리에 둔감하도록 resize 방식, JPEG 인코딩을 무작위로 바꾸고 아주 약한 inception crop을 쓴다 |
| 학습률 스케줄 | 단계 사이에 감쇠하지 않는 "infinite" rsqrt 스케줄. 전이는 짧은 warm-up 뒤 cosine으로 0까지 |

## 4. 평가 1: 40개 가까운 과제로 전이

### 설정

부록 B는 39개 전이 과제를 예시와 함께 싣는다. 이미지 캡션, VQA, 원격탐사 VQA, 문서·차트·인포그래픽, 참조 표현 분할, 동영상 캡션·QA, 다국어 과제가 섞여 있다. 실제 prefix와 suffix를 몇 개 옮기면 다음과 같다.

| 과제 | prefix | suffix |
|---|---|---|
| COCOcap | `caption en\n` | "A full view of a living room with pillows and books." |
| AI2D | `answer en Mayfly and dragonfly are eaten by ? choose from: Bald eagle \t Frog \t Phytoplankton \t None of the above\n` | "Frog" |
| DocVQA | `What is the arrival time in GSO?\n` | "9:33 p.m." |
| xGQA | `answer en Gibt es irgendwelche Schubladen oder Tische?\n` | "no" |
| POPE | `answer en Is there a car in the image?\n` | "no" |

하이퍼파라미터는 3.2.4절의 범위를 권장 값에서 시작해 훑되, 전부를 교차 탐색하지는 않는다. 선택은 과제의 validation split(없으면 학습 데이터에서 떼어 낸 minival)으로 하고, 정한 뒤에는 train+validation 전체로 다시 학습해 test 수치를 보고한다. 표의 ± 값은 5번 다시 전이한 표준편차이다. "⌞" 표시 과제는 위 과제로 전이한 모델을 그대로 zero-shot으로 평가한 것이다.

### 결과

논문 Table 1에서 대표 과제를 골라 옮겼다(± 표준편차 생략). 896px은 고해상도가 필요한 과제에만 보고됐고, 동영상은 224px만 있다.

| 과제 | 지표 | 224px | 448px | 896px |
|---|---|---|---|---|
| COCOcap | CIDEr | 141.9 | **144.6** | - |
| ⌞ NoCaps | CIDEr | 121.7 | **123.6** | - |
| TextCaps | CIDEr | 127.5 | **153.9** | - |
| SciCap | CIDEr | 162.3 | **181.5** | - |
| WidgetCap | CIDEr | 136.1 | **148.4** | - |
| ⌞ XM3600 (avg35) | CIDEr | 41.9 | **42.4** | - |
| VQAv2 | Acc | 83.2 | **85.6** | - |
| ⌞ MMVP | paired Acc | **47.3** | 45.3 | - |
| ⌞ POPE | Acc | 86.0 | **87.0** | - |
| GQA | Acc | 65.6 | **67.0** | - |
| NLVR2 | Acc | **90.0** | 88.9 | - |
| ⌞ MARVL (avg5) | Acc | **80.6** | 76.8 | - |
| AI2D | Acc | 72.1 | **73.3** | - |
| ScienceQA | Acc | 95.4 | **95.9** | - |
| RSVQA-lr | Acc | 92.6 | **93.1** | - |
| ChartQA (human) | relaxed Acc | 40.0 | **54.2** | - |
| TallyQA (complex) | Acc | 69.6 | **72.3** | - |
| ⌞ CountBenchQA | Acc | 81.9 | **83.1** | - |
| OCR-VQA | Acc | 72.3 | 74.6 | **74.9** |
| TextVQA | Acc | 55.5 | 73.2 | **76.5** |
| DocVQA | ANLS | 43.7 | 78.0 | **84.8** |
| InfoVQA | ANLS | 28.5 | 40.5 | **47.8** |
| ST-VQA | ANLS | 63.3 | 81.8 | **84.4** |
| RefCOCO (testA) | mIoU | 75.7 | 77.9 | **78.7** |
| RefCOCOg (test) | mIoU | 68.2 | 71.0 | **72.7** |
| ActivityNet-QA | Acc | 50.8 | - | - |
| MSRVTT-QA | Acc | 50.1 | - | - |
| VATEX | CIDEr | 79.7 | - | - |

해상도 효과가 가장 뚜렷한 곳은 글자를 읽는 과제이다. DocVQA는 224px에서 448px로 가며 43.7에서 78.0으로 34.3점 오르고, 896px에서 84.8로 6.8점 더 오른다. InfoVQA는 28.5에서 47.8, TextVQA는 55.5에서 76.5까지 오른다. 반면 VQAv2(83.2→85.6), ScienceQA(95.4→95.9), RSVQA-lr(92.6→93.1)처럼 장면 전체를 보는 과제는 차이가 작다.

zero-shot 결과도 눈에 띈다. MMVP는 CLIP이 구별하지 못하는 이미지 쌍을 묻는 벤치마크인데, VQAv2로 전이한 224px 모델이 47.3%를 낸다. 논문에 따르면 GPT-4V는 38.7%, Gemini는 40.7%이고, LLaVA를 비롯한 나머지 모델은 우연 수준보다 낮다. 물체 환각을 재는 [POPE]({% post_url 2026-09-12-pope %})에서도 448px 모델이 87.0%를 낸다.

**비판적으로 읽기.** 이 표는 "기반 모델 하나 + 과제마다 따로 전이"의 결과이다. 과제 하나에 모델 하나를 만들고, 각 과제의 하이퍼파라미터를 validation으로 골랐다. [LLaVA-1.5]({% post_url 2026-09-07-llava-1-5 %})나 [InternVL]({% post_url 2026-09-17-internvl %})의 채팅 모델처럼 한 모델이 모든 벤치마크를 푸는 결과와 같은 줄에 놓고 비교하면 PaliGemma가 유리하다. 논문도 이를 알고 부록 H에서 다중 과제 전이를 따로 보고한다(아래 6장). 또 표에는 다른 모델의 수치가 함께 실려 있지 않다. 2장에서 "PaLI-X, PaLM-E, PaLI-3와 비슷한 성능"이라고 하지만, 같은 표에서 나란히 비교하지는 않는다.

### Objaverse: 3D 렌더링에 zero-shot

부록 G는 3D 물체 렌더링 이미지에서 물체 종류를 맞히는 과제를 본다. Objaverse-LVIS 4.4만 개 물체를 여러 시점에서 렌더링하고, 네 가지 질문("What is this?", "What type of object is this?", "What is in the image?", "Describe the object in the image")의 답을 log-probability로 모은다(ScoreAgg). 점수는 모델의 답과 정답 사이의 cosine 유사도이고, Universal Sentence Encoder로 잰다.

| 모델 | 점수 |
|---|---|
| CAP3D (BLIP-2 + CLIP + GPT-4 조합) | 36.6 |
| PaLI-X (55B, 756px, VQA 혼합 전이) | 59.0 |
| PaLI-3 (5B, 448px, VQA 혼합 전이) | **64.3** |
| PaliGemma (224px, 기반 모델) | 58.4 |
| PaliGemma (224px, VQAv2 전이) | 62.7 |
| PaliGemma (448px, 기반 모델) | 60.4 |
| PaliGemma (448px, VQAv2 전이) | 62.8 |

![Objaverse 예측 예시](/assets/img/posts/paligemma/fig15.webp)
_Figure 15. 448px PaliGemma가 같은 물체의 시점마다 낸 답이다. 시점에 따라 potato, pear, durian, root처럼 흔들리지만, 시점과 질문을 모아 집계하면 banana가 된다. (출처: Beyer et al., 2024)_

3D 렌더링으로 학습한 적이 없는 기반 모델이 PaLI-X(59.0)와 비슷한 58.4~60.4를 내고, VQAv2 전이 모델은 62.7~62.8로 PaLI-3(64.3)에 가깝다. Figure 15는 한 장씩 보면 답이 꽤 흔들린다는 것도 보여 준다. 짧은 바나나를 위에서 본 시점은 potato, 꼭지 쪽에서 본 시점은 pear로 답한다.

## 5. 평가 2: 무엇이 중요했나 (ablation)

ablation은 Stage1을 10배 줄인 1억 개 예시로 하고, test 대신 validation에서 잰다. 그 밖의 설정은 본 모델과 같다. 그래프의 세로축은 대부분 "36~38개 과제 평균" 또는 "1B 모델 대비 상대 손실(relative regret)"이다.

### 사전학습 길이

![사전학습 길이](/assets/img/posts/paligemma/fig4.webp)
_Figure 4. Stage1 길이를 바꿨을 때 전이 결과의 상대 손실이다. 굵은 선은 중앙값이고, 왼쪽 None은 Stage1을 건너뛴 경우이다. (출처: Beyer et al., 2024)_

학습이 짧을수록 대체로 나빠지고, Stage1을 아예 건너뛰면 가장 나쁘다(None 열에서는 과제마다 학습률 세 개 중 가장 좋은 결과를 썼다). 영향은 과제마다 크게 달라서, 많이 떨어지는 과제도 있고 조금만 떨어지는 과제도 있다. 논문은 그래서 넓고 다양한 평가 과제가 필요하다고 강조한다. 1억 개는 10배 짧지만 어느 과제도 크게 해치지 않아 ablation용으로 골랐다. 부록 K.1에 따르면 예외는 원격탐사 과제로, 이미지 분포가 많이 달라 긴 사전학습의 이득이 작았다.

### 마스크와 손실

![Stage1 학습 목적 비교](/assets/img/posts/paligemma/fig5.webp)
_Figure 5. 왼쪽은 자기회귀 마스크를 어디까지 거는지(suffix만, prefix까지, 이미지까지)와 prefix에도 손실을 거는지를 비교한다. 가운데와 오른쪽은 과제 prefix의 유무를 비교한다. (출처: Beyer et al., 2024)_

세 가지를 확인한다.

1. **마스크.** 자기회귀 마스크를 prefix 토큰까지 걸어도(초록), 이미지 토큰까지 걸어도(주황) 학습은 되지만 prefix-LM(파랑)보다 확실히 나쁘다. 2장 토이 코드가 보인 "이미지 토큰이 질문을 본다"는 차이가 실제 전이 성능에서도 드러난다.
2. **prefix 손실.** 자기회귀 마스크를 건 prefix에 다음 토큰 손실도 걸면 "질문 맞히기"라는 신호가 더 생긴다. 하지만 평균 성능은 분명히 떨어진다.
3. **과제 prefix.** 전이 후 성능에는 눈에 띄는 차이가 없다. 하지만 사전학습 validation perplexity를 보면 과제에 따라 갈린다. VQA처럼 prefix만으로 과제가 드러나면 차이가 없지만, 캡션·분할처럼 prefix가 과제를 완전히 구별해 주지 못하면 과제 prefix가 없을 때 모델이 더 불확실해진다.

논문은 "과제 prefix를 붙인 prefix-LM에, 손실은 suffix에만"이 효과적인 VLM 사전학습 목적이라고 결론짓는다.

### 새 토큰 초기화

![새 토큰 초기화](/assets/img/posts/paligemma/fig6.webp)
_Figure 6. 왼쪽은 초기화 시점의 임베딩 norm 분포이다. 오른쪽 위는 AvgEmb가 처음 손실은 낮지만 수천 step 뒤 역전되는 모습, 오른쪽 아래는 σ=0.02로 초기화한 모델이 새 토큰을 많이 쓰는 RefCOCO 분할로 더 잘 전이되는 모습이다. (출처: Beyer et al., 2024)_

위치·분할 토큰 1152개의 임베딩을 어떻게 초기화할지 비교한다. 기존 임베딩 평균에 작은 노이즈를 더하는 AvgEmb는 Hewitt이 제안한 방법으로, 학습 시작 시점의 perplexity를 크게 낮춘다. 하지만 이 이득은 1000 step쯤 지나면 사라진다. 작은 가우시안 노이즈 초기화($$\sigma = 0.02$$)는 Stage1이 끝날 때 perplexity가 더 낮고, RefCOCO 분할로 전이했을 때의 mIoU도 더 높다. 그림 왼쪽처럼 σ=0.02 임베딩의 norm은 기존 어휘보다 훨씬 작다.

### 얼릴 것인가

![동결·초기화 비교](/assets/img/posts/paligemma/fig7.webp)
_Figure 7. 왼쪽은 Stage1에서 ViT와 Gemma를 각각 학습(T), 동결(F), 무작위 초기화 후 학습(R)했을 때 38개 과제 평균의 TT 대비 차이이다. 오른쪽은 ViT를 얼렸을 때(점선) 캡션과 검출의 사전학습 perplexity이다. (출처: Beyer et al., 2024)_

논문의 결론은 세 가지이다.

1. 전이 결과만 보면 이미지 인코더를 얼려도 차이가 없다.
2. 하지만 공간 이해가 필요한 과제(오른쪽의 검출)의 validation perplexity는 이미지 인코더를 학습할 때 확실히 낮다. 캡션 곡선은 거의 겹친다.
3. 언어 모델을 얼리는 설정은 모두 확실히 나쁘다. 어느 쪽이든 reset하면 크게 나빠지고, 둘 다 reset하거나(RR) ViT를 reset하고 Gemma를 얼리면(RF) 가장 크게 떨어진다.

그러니까 Stage1에서 아무것도 얼리지 않는 근거는 "전이 평균이 오른다"가 아니라 "평균은 같고, 공간 과제의 예측력이 좋아진다"이다. 같은 시기 [Prismatic VLMs]({% post_url 2026-09-19-prismatic-vlms %})는 LLaVA식 약 100만 개 규모의 학습에서 비전 백본까지 fine-tuning하면 거의 모든 벤치마크가 나빠진다고 보고했다. 두 결과를 함께 보면, 이미지 인코더를 풀어 이득을 보려면 PaliGemma처럼 긴 학습과 느린 warm-up이 함께 있어야 하는 것으로 보인다.

### 연결부: 선형 vs MLP

선형 연결부와 MLP(은닉층 1개, GeLU)를 비교한다.

| Stage1 설정 | 선형 | MLP |
|---|---|---|
| 전체 학습 (TT) | **77.2** | 77.1 |
| 연결부만 학습 (FF) | **70.7** | 69.7 |

전체를 학습하면 거의 같고, 나머지를 얼리면 오히려 MLP가 1점 낮다. LLaVA-1.5가 2층 MLP 연결부로 이득을 봤던 것과 다른 결과이다. 연결부를 뺀 나머지를 모두 학습하는 설정에서는 연결부의 표현력이 거의 중요하지 않다고 해석할 수 있다.

### 이미지 인코더가 꼭 필요한가

![SigLIP 대 raw patch](/assets/img/posts/paligemma/fig8.webp)
_Figure 8. SigLIP을 빼고 raw RGB 패치의 선형 투영을 Gemma에 바로 넣는 Fuyu 방식도 학습되지만, 표본 효율이 훨씬 낮다. (출처: Beyer et al., 2024)_

SigLIP을 빼면 Fuyu, EVE 같은 인코더 없는 decoder-only VLM이 된다. 학습률을 다시 맞춰 Stage1과 전이를 돌리면, 이 구조는 37개 과제 평균에서 크게 뒤처진다. 다만 사전학습이 길어질수록 격차가 줄어든다. 논문은 비교 조건의 차이도 공정하게 덧붙인다. SigLIP은 Stage0에서 이미지-텍스트 쌍 400억 개를 봤고, Fuyu 방식 모델은 Stage1에서 처음 이미지를 보며 최대 10억 개까지만 본다.

### 해상도

![해상도 효과 분해](/assets/img/posts/paligemma/fig9.webp)
_Figure 9. 해상도를 올리면 입력 이미지의 정보량과 시퀀스 길이(모델 연산량)가 함께 늘어난다. 해상도에 민감한 9개 과제에서 두 효과는 이득에 비슷하게 기여한다. (출처: Beyer et al., 2024)_

해상도의 효과를 두 원인으로 나눈다. 448px로 Stage2와 전이를 하되, 이미지를 먼저 224px로 줄였다가 448px로 다시 키운다. 이렇게 하면 모델은 224px 이미지의 정보만 보면서 448px의 연산량(토큰 1024개)을 쓴다. 해상도에 민감한 9개 과제에서 이 설정(주황)은 224px과 448px의 중간쯤에 온다. 이득의 절반 정도는 토큰 수가 늘어난 덕분이다. 논문은 평균에서만 그런 것이 아니라 과제 하나하나에서도 그렇다고 한다(부록 K.5). 해상도에 둔감한 11개 과제에서는 세 막대가 거의 같다.

![해상도 체크포인트 비교](/assets/img/posts/paligemma/fig10.webp)
_Figure 10. 해상도를 올리는 여러 방법을 해상도 민감 9개 과제 평균으로 비교한다. 전이 때만 해상도를 바꾸는 방법(주황), 224px 창 네 개로 나누는 windowing(분홍), 448px Stage2(초록)이다. (출처: Beyer et al., 2024)_

해상도별 체크포인트가 정말 필요한지도 본다.

- 448px 체크포인트를 224px로 전이하면, 사전학습이 조금 더 짧은 224px 체크포인트보다 확실히 나쁘다(첫 막대가 0 아래).
- 224px 체크포인트를 448px로 전이하면 크게 좋아지지만, 원래 448px인 체크포인트에는 한참 못 미친다.
- 448px 이미지를 네 조각으로 나눠 SigLIP에 따로 넣고 256개씩 이어 붙이는 windowing은 그보다 낫지만, 그래도 448px Stage2가 가장 좋다. 창 ID 위치 임베딩을 더해도 결과가 거의 바뀌지 않았다.
- windowing의 학습 속도 이득은 최대 5%였다. Gemma가 ViT보다 훨씬 커서, windowing이 줄여 주는 ViT 쪽 연산은 비중이 작다.

결론은 FlexiViT나 NaViT 같은 가변 해상도 기법이 없다면 해상도마다 Stage2를 돌려 체크포인트를 따로 내는 편이 낫다는 것이다. Stage2에서 과제 비율을 바꾸지 않고 Stage1과 똑같이 둔 ablation은 DocVQA, ChartQA, XM3600 세 과제에서만 확실히 나빴다. 논문은 fine-tuning용 기반 모델에서는 혼합 비율이 zero-shot 모델에서만큼 중요하지 않을 수 있다고 본다. Stage2에서 이미지 토큰의 RoPE 위치를 보간하는 시도도 이득이 없었다.

## 6. 평가 3: 얼마나 쉽게 옮겨 가는가

### 반복성과 하이퍼파라미터 민감도

Table 1의 표준편차는 대부분 작다. 논문 Figure 11에 따르면 대부분 과제에서 재실행 사이 표준편차가 0.5 아래이고, Stage1 자체를 세 번 다시 돌려도 같은 범위이다.

모든 과제를 224px에서 단일 설정(학습률 1e-5, 배치 256 등)으로 전이했을 때의 상대 손실은 다음과 같다(논문 Table 2).

| 상대 손실 | 과제 수 | 과제 |
|---|---|---|
| 2.5% 미만 | 37 | 나머지 모든 과제 |
| 2.5~5% | 2 | ChartQA (human) 3.2%, RefCOCO (val) 4.8% |
| 5~10% | 2 | RefCOCOg (val) 5.8%, ScienceQA 6.7% |
| 10% 이상 | 2 | RefCOCO+ (val) 10.7%, SciCap 60.5% |

대부분은 권장값 그대로도 충분하다. 예외인 RefCOCO 계열과 SciCap은 epoch를 늘리고 label smoothing과 dropout을 켜야 했다. SciCap의 최종 설정은 80 epoch, 학습률 3e-5이고, RefCOCO는 100 epoch이다(부록 J).

### 적은 예시로 전이

![적은 예시 전이](/assets/img/posts/paligemma/fig12.webp)
_Figure 12. 전이 예시 수를 64, 256, 1024, 4096개로 제한했을 때 전체 데이터 대비 상대 차이이다. 굵은 선은 중앙값이다. (출처: Beyer et al., 2024)_

학습률, epoch, 배치를 훑고 최고 값을 보고한다(따로 minival을 두지 않아 잠재력을 보여 주는 값이다). 시드는 5개이며 어떤 예시를 쓸지도 시드에 따라 바뀐다. 과제 대부분이 4천 개로 전체 데이터 대비 10% 이내, 256개로 20% 이내에 든다. 논문은 64개만으로도 새 응용의 시제품을 만들기에 충분한 경우가 많다고 한다. 다만 예시가 적을 때 분산이 크다. RefCOCO mIoU는 시드에 따라 10%~30% 범위에서 흔들렸고, 같은 예시에 배치 순서만 바꿔도 그랬다.

### 다중 과제 전이 (부록 H)

한 모델이 여러 과제를 함께 푸는 전이도 확인한다. 27개 데이터셋을 모아, 단일 설정 하이퍼파라미터로 과제마다 10 epoch씩 보도록 균등하게 섞는다(논문 Table 4 일부).

| 과제 | Table 1 (과제별 최적) | 단일 설정 | 다중, prefix 있음 | 다중, prefix 없음 |
|---|---|---|---|---|
| COCOcap | 141.9 | 141.7 | 139.5 | 138.9 |
| NoCaps | 121.7 | 121.6 | 118.4 | 98.9 |
| DocVQA (val) | 37.8 | 38.6 | 32.2 | 31.3 |
| InfoVQA (val) | 25.5 | 25.0 | 20.8 | 21.4 |
| OKVQA | 63.5 | 63.1 | 67.0 | 58.9 |
| SciCap | 162.3 | 64.0 | 74.7 | 74.7 |
| VQAv2 (minival) | 82.1 | 81.9 | 83.4 | 82.9 |
| 평균 | 84.6 | 80.2 | 78.9 | 77.6 |

평균으로 보면 손실이 가장 큰 단계는 과제별 하이퍼파라미터를 단일 설정으로 바꾸는 쪽(84.6→80.2)이다. 그다음이 다중 과제(80.2→78.9)이고, 과제 prefix를 빼는 쪽(78.9→77.6)이 가장 작다. 대부분 과제는 조금 얻거나 잃고, 몇 과제만 크게 움직인다. DocVQA와 InfoVQA는 다중 과제에서 17% 안팎 떨어지고, prefix 없는 NoCaps는 18.7% 떨어진다. OKVQA는 다중 과제에서 오히려 63.1에서 67.0으로 오른다.

**비판적으로 읽기.** 평균 하락 84.6→80.2의 대부분은 SciCap 한 과제(162.3→64.0)에서 온다. CIDEr와 정확도를 그대로 평균하므로 값이 큰 캡션 과제가 평균을 끌고 간다. 또 Table 4 캡션은 Table 1 열을 "과제별로 조정한 최선의 결과"라고 부르지만, AI2D(72.1 대 73.1), OCR-VQA(72.3 대 73.3), RSVQA-lr(92.6 대 93.7), CountBenchQA(81.9 대 83.5)는 단일 설정이 더 높다. 과제별로 고를 때 전부를 교차 탐색하지는 않았다는 4장의 설명과 맞는 결과이다. 논문도 이 다중 과제 설정은 거의 조정하지 않았다고 밝힌다.

### 실패 유형과 약한 곳

- **해상도를 올리면 나빠지는 과제.** NLVR2는 224px 90.0에서 448px 88.9로, zero-shot MARVL은 80.6에서 76.8로, MMVP는 47.3에서 45.3으로 떨어진다. NLVR2·MARVL은 이미지 두 장을 이어 붙이는 과제라 448px에서는 이미지 토큰만 2048개가 된다. 논문은 이 하락을 따로 설명하지 않는다.
- **글자를 읽는 과제의 절대 수준.** 896px에서도 InfoVQA는 47.8, ChartQA (human)은 448px 54.2이다. 해상도를 올려도 같은 표의 다른 과제보다 한참 낮다.
- **zero-shot은 전이 과제의 하이퍼파라미터를 따른다.** 부록 J는 zero-shot 평가가 원래 fine-tuning 과제의 validation으로 고른 설정을 그대로 쓰므로, 다른 테스트 분포로 일반화하는 데는 불리할 수 있다고 밝힌다.
- **시점에 따라 흔들리는 답.** Figure 15처럼 한 장씩 보면 같은 바나나가 potato, pear, durian이 된다. 집계로 맞히는 것이지 시점마다 맞히는 것은 아니다.
- **동영상은 224px만.** 16프레임 × 256 토큰으로 4096개를 쓰므로, 더 높은 해상도의 동영상 결과는 없다.

### 논문 안의 어긋난 서술

- **Figure 7과 5.4절 본문.** 본문은 "전이 후 이미지 인코더를 얼린 것과 차이가 없다(left, TT and TF)"라고 쓴다. 하지만 Figure 7의 범례 순서는 "ViT, Gemma"이고, 그림에서 TT와 거의 같은 막대는 FT(ViT 동결, Gemma 학습)이며 TF(ViT 학습, Gemma 동결)는 TT보다 몇 점 낮다. 본문의 "언어 모델을 얼리면 나쁘다"는 서술과도 맞추려면 "TT and FT"가 맞다.
- **WidgetCap 오류 보고의 개수.** 7절은 "적어도 세 개"의 기존 연구가 WidgetCaps 평가를 잘못했다고 쓰고, 부록 E는 "적어도 두 개"라고 쓴다. 부록 E가 실제로 드는 것은 PaLI 계열(PaLI-X 153.0, PaLI-3 159.8을 validation으로 보고하면서 test처럼 표기)과 ScreenAI(정답 캡션 다섯 개 중 하나만 써서 167, 다시 계산하면 156.4)이다.
- **Figure 2의 마스크.** 2장에서 적었듯, 그림의 img1·img2 행은 본문이 말하는 이미지 전체의 양방향 attention과 다르게 그려져 있다.
- **과제 수 표기.** 초록은 "40개 가까운", 4장은 "30개 넘는" 벤치마크라고 쓰고, ablation 그래프는 36개(Figure 5), 38개(Figure 7), 37개(Figure 8) 과제 평균을 쓴다. Table 2의 과제 수를 더하면 43개이다. split을 따로 세는지에 따라 달라지는 것으로 보이지만, 어느 그래프가 어느 과제를 뺐는지는 적혀 있지 않다.

## 7. 해석: PaliGemma가 남긴 것과 숙제

**남긴 것 1: 로봇 정책의 백본.** PaliGemma의 가장 직접적인 후속은 VLA이다. [π0]({% post_url 2025-12-26-pi0 %})는 PaliGemma 3B에 300M action expert를 붙여 3.3B 모델을 만들고, 이미지·지시 블록은 서로 다 보되 뒤 블록(로봇 상태, 행동)을 보지 못하게 하는 blockwise causal attention을 쓴다. π0 글에서 정리했듯, VLM 부분이 PaliGemma 사전학습 때와 같은 입력만 보게 해서 사전학습 분포에서 덜 벗어나게 하려는 설계이다. 이미지와 prefix를 양방향으로 보는 PaliGemma의 prefix-LM이 그대로 첫 블록이 된 셈이다. [π0.5]({% post_url 2025-12-30-pi05 %})도 같은 PaliGemma(SigLIP 400M + Gemma 2B) 백본에서 출발해, subtask 텍스트와 행동을 한 모델에서 순서대로 낸다. 이미지·프롬프트·상태가 서로 다 보는 마스크도 이어진다. "작고, 공개되고, 지시 튜닝 없이 전이하기 좋은 기반"이라는 PaliGemma의 목표가 로봇처럼 데이터 분포가 크게 다른 영역에서 맞아떨어진 것으로 읽을 수 있다. 같은 시기 [OpenVLA]({% post_url 2025-12-25-openvla %})가 Prismatic-7B를 백본으로 쓴 것과 비교하면 절반 이하 크기이다.

**남긴 것 2: 얼리지 않기와 선형 연결부에 대한 근거.** "이미지 인코더는 얼리고, 연결부는 MLP로"가 LLaVA 계열의 기본값이었다. PaliGemma는 긴 사전학습과 느린 warm-up이 있으면 인코더를 풀어도 망가지지 않고 공간 과제의 예측력이 좋아지며, 전체를 학습하면 연결부는 선형 하나로 충분하다는 것을 ablation으로 보였다. 이 결론은 Prismatic VLMs의 "백본 fine-tuning은 해롭다"와는 학습 규모가 다른 조건에서 나왔으므로, 두 논문을 함께 읽어야 정확하다.

**남긴 것 3: 기반 모델과 fine-tuning을 나눠 보고하기.** 논문은 결론에서 기반 모델과 fine-tune 결과를 분리하자고 제안한다. 과제별 하이퍼파라미터, 단일 설정, 다중 과제, 적은 예시의 결과를 모두 공개해, 기반 모델의 전이 능력을 여러 각도에서 잴 수 있게 했다. CountBenchQA를 새로 만들고 WidgetCap의 기존 수치 오류를 지적한 부분에서도 평가를 정직하게 하려는 같은 태도가 보인다.

**숙제 1: 바로 쓰는 모델은 아니다.** PaliGemma는 지시 튜닝을 하지 않았고, 사전학습 출력은 "사용자 친화적이지 않다"고 논문 스스로 말한다. 부록 H의 다중 과제 전이는 단일 설정 대비 평균 2.0%를 잃었고, DocVQA·InfoVQA는 17% 안팎 떨어졌다. 한 모델로 여러 일을 하는 채팅형으로 썼을 때 성능이 어떤지는 이 논문이 답하지 않는다.

**숙제 2: 비교 기준.** 본문에는 다른 VLM과 나란히 놓은 결과 표가 없고, 실린 수치는 과제마다 따로 전이한 모델의 것이다. "PaLI-X, PaLM-E, PaLI-3와 비슷하다"는 주장을 독자가 직접 확인하기 어렵다. Objaverse에서는 PaLI-3(64.3)가 여전히 앞선다.

**숙제 3: 재현성.** 학습은 공개 코드베이스 big_vision에서 했지만, 사전학습 데이터 일부는 공개되지 않았다고 논문이 밝힌다. TPUv5e-256으로 3일 가까이 걸리는 Stage1을 같은 데이터로 다시 돌릴 방법이 없다.

**숙제 4: 해상도의 비용.** 896px은 이미지 토큰 4096개이다. 고해상도 이득의 절반이 토큰 수 자체에서 온다는 5.7.1절의 결과는, 거꾸로 말하면 해상도를 올리는 비용을 줄일 방법(가변 해상도, 토큰 압축)을 찾아야 한다는 뜻이다. 논문도 FlexiViT·NaViT 같은 기법을 대안으로 언급만 하고 다루지는 않는다.

## 8. 정리

| 항목 | 내용 |
|---|---|
| 핵심 아이디어 | 바로 쓰는 채팅 모델 대신, 여러 기술을 섞어 가르친 "전이하기 좋은" 3B 미만 공개 기반 VLM |
| 구조 | SigLIP-So400m + 선형 연결부(0 초기화) + Gemma-2B. 이미지 토큰 256·1024·4096개(224·448·896px) |
| 마스크·손실 | 이미지+prefix 양방향, suffix 자기회귀(prefix-LM). 손실은 suffix에만. AR 마스크·prefix 손실은 평균 성능을 낮춤 |
| 학습 | Stage1 224px 10억 개, 동결 없음, ViT 느린 warm-up / Stage2 448px 5천만·896px 1천만 / Stage3 전체 fine-tuning |
| 대표 결과 | COCOcap 141.9(224px), DocVQA 43.7→78.0→84.8, ScienceQA 95.9(448px), MMVP zero-shot 47.3(GPT-4V 38.7) |
| Ablation | ViT 동결은 전이 평균 차이 없음(공간 과제 perplexity는 ViT를 학습할 때 개선), 선형 77.2 대 MLP 77.1, 해상도 이득의 절반은 토큰 수 |
| 전이성 | 단일 설정으로 43개 중 37개 과제가 손실 2.5% 미만. 4천 개 예시로 대부분 10% 이내 |
| 한계 | 지시 튜닝 없음, 과제별 개별 전이 수치, 다른 모델과의 직접 비교 표 없음, 일부 사전학습 데이터 비공개 |

## References

- Beyer et al., "PaliGemma: A versatile 3B VLM for transfer," arXiv 2024. [arXiv:2407.07726](https://arxiv.org/abs/2407.07726)
- Chen et al., "PaLI: A Jointly-Scaled Multilingual Language-Image Model," ICLR 2023. [arXiv:2209.06794](https://arxiv.org/abs/2209.06794)
- Chen et al., "PaLI-X: On Scaling up a Multilingual Vision and Language Model," 2023. [arXiv:2305.18565](https://arxiv.org/abs/2305.18565)
- Chen et al., "PaLI-3 Vision Language Models: Smaller, Faster, Stronger," 2023. [arXiv:2310.09199](https://arxiv.org/abs/2310.09199)
- Zhai et al., "Sigmoid Loss for Language Image Pre-Training," ICCV 2023. [arXiv:2303.15343](https://arxiv.org/abs/2303.15343)
- Alabdulmohsin et al., "Getting ViT in Shape: Scaling Laws for Compute-Optimal Model Design," NeurIPS 2023. [arXiv:2305.13035](https://arxiv.org/abs/2305.13035)
- Gemma Team, "Gemma: Open Models Based on Gemini Research and Technology," 2024. [arXiv:2403.08295](https://arxiv.org/abs/2403.08295)
- Zhai et al., "LiT: Zero-Shot Transfer with Locked-image text Tuning," CVPR 2022. [arXiv:2111.07991](https://arxiv.org/abs/2111.07991)
- Tschannen et al., "Image Captioners Are Scalable Vision Learners Too," NeurIPS 2023. [arXiv:2306.07915](https://arxiv.org/abs/2306.07915)
- Wan et al., "LocCa: Visual Pretraining with Location-aware Captioners," 2024. [arXiv:2403.19596](https://arxiv.org/abs/2403.19596)
- Driess et al., "PaLM-E: An Embodied Multimodal Language Model," ICML 2023. [arXiv:2303.03378](https://arxiv.org/abs/2303.03378)
- Liu et al., "Improved Baselines with Visual Instruction Tuning," CVPR 2024. [arXiv:2310.03744](https://arxiv.org/abs/2310.03744)
- Karamcheti et al., "Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models," ICML 2024. [arXiv:2402.07865](https://arxiv.org/abs/2402.07865)
- Chen et al., "InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks," CVPR 2024. [arXiv:2312.14238](https://arxiv.org/abs/2312.14238)
- Li et al., "Evaluating Object Hallucination in Large Vision-Language Models," EMNLP 2023. [arXiv:2305.10355](https://arxiv.org/abs/2305.10355)
- Tong et al., "Eyes Wide Shut? Exploring the Visual Shortcomings of Multimodal LLMs," CVPR 2024. [arXiv:2401.06209](https://arxiv.org/abs/2401.06209)
- Diao et al., "Unveiling Encoder-Free Vision-Language Models," 2024. [arXiv:2406.11832](https://arxiv.org/abs/2406.11832)
- Chen et al., "Pix2seq: A Language Modeling Framework for Object Detection," ICLR 2022. [arXiv:2109.10852](https://arxiv.org/abs/2109.10852)
- Black et al., "π0: A Vision-Language-Action Flow Model for General Robot Control," 2024. [arXiv:2410.24164](https://arxiv.org/abs/2410.24164)
- Physical Intelligence, "π0.5: a Vision-Language-Action Model with Open-World Generalization," 2025. [arXiv:2504.16054](https://arxiv.org/abs/2504.16054)
- Kim et al., "OpenVLA: An Open-Source Vision-Language-Action Model," 2024. [arXiv:2406.09246](https://arxiv.org/abs/2406.09246)
