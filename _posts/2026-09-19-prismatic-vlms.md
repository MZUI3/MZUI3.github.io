---
title: "[VLM] Prismatic VLMs(Investigating the Design Space of Visually-Conditioned Language Models): VLM 설계를 하나씩 바꾼 통제 실험"
date: 2026-09-19 11:31:00 +0900
categories: [Transformer, VLM]
tags: [vlm, prismatic, design-space, llava, dinov2, siglip, feature-fusion, evaluation, openvla]
description: "Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models(ICML 2024) 논문 리뷰. LLaVA v1.5를 기준점으로 두고 학습 단계, 이미지 전처리, 비전 표현, LLM, 학습 시간과 데이터를 한 번에 하나씩 바꾼 통제 실험과 12개 벤치마크 결과를 정리하고, 그 결론을 모은 Prism 모델군과 OpenVLA로 이어진 흐름을 해석한다."
math: true
---

> - **논문**: Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models
> - **저자**: Siddharth Karamcheti, Suraj Nair, Ashwin Balakrishna, Percy Liang, Thomas Kollar, Dorsa Sadigh (Stanford University, Toyota Research Institute)
> - **학회**: ICML 2024 · [arXiv:2402.07865](https://arxiv.org/abs/2402.07865) · [Code](https://github.com/TRI-ML/prismatic-vlms) · [Eval](https://github.com/TRI-ML/vlm-evaluation)
{: .prompt-tip }

> [LLaVA-1.5]({% post_url 2026-09-07-llava-1-5 %}) 이후 공개 VLM은 대부분 같은 뼈대를 쓴다. 비전 인코더의 패치 특징을 MLP로 LLM 입력 공간에 옮기고 다음 토큰 예측으로 학습한다. 그런데 이미지를 어떻게 정사각형으로 만들지, 어떤 비전 인코더를 쓸지, 정렬 단계가 정말 필요한지 같은 선택은 대개 앞선 모델을 그대로 따른 것이라 각 선택이 성능에 얼마나 기여하는지는 알 수 없었다. **Prismatic VLMs**는 LLaVA v1.5를 그대로 재현한 뒤 설계 축을 한 번에 하나씩 바꾸고 12개 벤치마크와 유의성 검정으로 효과를 잰다. 그렇게 고른 선택(1단계 정렬 생략, DINOv2+SigLIP 특징 융합, 비율 무시 resize, base LLM)을 모아 같은 데이터로 학습한 7B 모델은 LLaVA v1.5 7B와 비교해 RefCOCO가 55.12 → 73.62, VSR이 51.47 → 66.28로 오르고 학습 시간은 13.09시간에서 8.80시간으로 준다.

## 1. 문제: 모두 같은 레시피를 쓰지만 왜 그 레시피인지 모른다

논문은 최근 VLM의 공통 구조를 "patch-as-token" 접근이라고 부른다. [CLIP]({% post_url 2026-08-09-clip %}) 같은 사전학습 비전 백본이 낸 패치 특징을 토큰처럼 LLM 입력 공간에 투영하고 다음 토큰 예측 하나로 학습한다. 이 단순함 덕분에 Llama-2, Mistral 같은 LLM과 FSDP 같은 학습 도구를 그대로 쓸 수 있고, LLaVA v1.5와 PaLI-3 같은 모델이 같은 레시피에서 재료만 바꿔 나왔다.

저자들이 꼽는 빈틈은 두 가지이다.

- **설계 선택이 검증되지 않았다.** 초록은 이미지 전처리, 구조, 최적화에 관한 핵심 결정이 "under-explored"라고 쓴다. 예컨대 LLaVA v1.5의 letterbox padding, CLIP ViT-L/14 @ 336px, Vicuña v1.5, 2단계 학습은 많은 후속 모델이 그대로 가져다 쓰지만 각각을 바꾸면 무엇이 달라지는지 비교한 실험은 드물다.
- **평가가 일관되지 않다.** 최근 VLM 평가는 GPT-4를 심판으로 쓰는 상대·주관 평가에 기대는 경우가 많다. 이러면 설계 하나를 바꿨을 때의 절대 효과를 재기 어렵다.

논문의 답은 세 가지 자원과 하나의 실험 묶음이다. 정답이 분명한 12개 과제로 된 **평가 묶음**, 부품을 갈아 끼우기 쉬운 **학습 코드**, 학습한 모든 모델의 체크포인트를 공개하고, 이를 써서 최적화 절차, 이미지 처리와 비전 표현, LLM, 학습 시간과 데이터라는 네 축을 통제 실험으로 훑는다.

## 2. 실험 틀: 구조, 데이터, 평가 묶음

### 구조: 비전 백본 → projector → LLM

![VLM 설계 축과 학습 코드](/assets/img/posts/prismatic-vlms/fig2.webp)
_Figure 2. 논문이 탐색하는 네 설계 축(최적화 절차, 이미지 처리와 비전 표현, LLM, 학습 시간·데이터 스케일링)과, 각 축을 설정값 한 줄로 바꿀 수 있게 만든 학습 코드의 인터페이스이다. (출처: Karamcheti et al., 2024)_

구조는 LLaVA, [Qwen-VL]({% post_url 2026-09-06-qwen-vl %}), PaLI-3이 쓰는 3단 구성 그대로이다. 이미지 $$x_{\text{img}}$$와 길이 $$K$$의 프롬프트 토큰 $$u_{\text{prompt}}$$가 들어오면 다음 순서로 처리한다.

1. 비전 백본 $$V_\omega$$가 패치 특징 $$p_{\text{img}} = V_\omega(x_{\text{img}}) \in \mathbb{R}^{L \times h_{\text{vision}}}$$를 낸다. ViT의 끝에서 두 번째 층 특징을 쓴다.
2. projector $$F_\psi$$(2층 GELU MLP)가 패치마다 따로 $$e_{\text{img}} = F_\psi(p_{\text{img}}) \in \mathbb{R}^{L \times h_{\text{text}}}$$로 옮긴다.
3. LLM이 $$[e_{\text{img}}; e_{\text{prompt}}]$$를 받아 답을 생성한다. 패치 임베딩은 프롬프트 왼쪽에 붙는다. 논문은 이를 prefix tuning의 prefix 자리를 패치가 차지한 것에 비유한다.

학습 목표는 정답 응답의 음의 로그우도 하나이다.

$$
\mathcal{L}(\omega, \psi, \theta) = -\log p(\hat{u}_{\text{gen}} \mid x_{\text{img}}, u_{\text{prompt}})
$$

LLM 종류에 따라 프롬프트 형식이 다르다. Vicuña v1.5에는 LLaVA v1.5의 시스템 프롬프트와 USER/ASSISTANT 형식을 그대로 쓴다.

> A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.

base LLM인 Llama-2에는 시스템 프롬프트 없이 `In: {Input 1} Out: {Response}` 형식만 쓴다.

### 데이터: LLaVA v1.5 혼합 그대로

기본 실험은 LLaVA v1.5의 공개 데이터만 쓴다. 정렬용 558K 캡션 쌍(LAION, Conceptual Captions, SBU 이미지에 [BLIP]({% post_url 2026-08-18-blip %})이 만든 캡션)과 665K 멀티모달 instruct tuning 데이터이다. 665K의 구성은 부록 A.1에 있다.

| 하위 집합 | 크기 | 출처와 trigger prompt |
|---|---|---|
| LLaVA Synthetic | 158K | COCO 캡션·박스로 GPT-4가 만든 대화, 설명, QA |
| Standard VQA | 224K | VQAv2, GQA, OK-VQA, OCR-VQA. "{Question}? Answer the question using a single word or phrase." |
| Multiple Choice VQA | 50K | A-OKVQA. "Answer with the option's letter from the given choices directly." |
| Captioning | 22K | TextCaps. "Provide a one-sentence caption for the provided image." |
| Referring Expression | 116K | RefCOCO, Visual Genome. "Provide the bounding box coordinates of the region this sentence describes." |
| ShareGPT (언어 전용) | 40K | 사용자가 올린 ChatGPT 대화 |

스케일링 실험에서는 두 데이터를 더한다. LVIS 이미지로 GPT-4V가 만든 합성 예시인 LVIS-Instruct-4V와, 차트·과학 도표·신문 같은 이미지 다양성을 늘린 LRV-Instruct이다.

### 평가 묶음: 정답이 있는 12개 과제

![평가 묶음](/assets/img/posts/prismatic-vlms/fig3.webp)
_Figure 3. 평가 묶음 구성이다. 열린 VQA 4개(VQAv2, TextVQA, GQA, VizWiz), localization 4개(RefCOCO/+/g, OCID-Ref), challenge 4개(VSR, TallyQA, POPE, AI2D)로 계수, 공간 관계, 환각 경향, 도표 이해를 따로 본다. (출처: Karamcheti et al., 2024)_

| 영역 | 과제 | 보는 능력과 지표 |
|---|---|---|
| 열린 VQA | VQAv2, GQA, VizWiz, TextVQA | 일반 시각 추론, 공간 추론(GQA), 답할 수 없는 질문(VizWiz), 이미지 속 글자(TextVQA). 공식 정확도 |
| Localization | RefCOCO, RefCOCO+, RefCOCOg, OCID-Ref | 지시 표현에 맞는 박스 좌표를 문자열로 생성. RefCOCO 계열 IoU 0.5, OCID-Ref IoU 0.25 기준 정확도 |
| Challenge | VSR, TallyQA, POPE, AI2D | 공간 관계 참·거짓, 계수(0~15의 16지선다), 물체 환각 Yes/No, 도표 4지선다 |

OCID-Ref는 어질러진 장면에서 물체를 찾는 로봇 데이터셋으로, 분포 밖 일반화를 본다(Figure 3 예: "The mint toothpaste on the rear right"). VSR은 "the cake is at the edge of the dining table" 같은 문장의 참·거짓을 묻는다. 논문은 대부분의 모델이 다수 클래스 기준선(51%)을 넘지 못한다고 쓴다. 생성은 모두 greedy decoding이다. TextVQA는 본문에서 OCR 토큰 없이 이미지와 질문만 주고 평가한다.

과제마다 지표의 척도가 달라서, 논문은 모델·과제별 점수를 전체 모델의 평균과 표준편차를 써서 Z-score로 바꾼 뒤 12개를 평균한다. 설계 선택 하나를 판단할 때는 기본 설정 모델 집합과 바꾼 설정 모델 집합의 짝별 차이에 단측 검정을 하고 유의 수준은 $$p < 0.01$$로 둔다(부록 B.2).

### 기준점: LLaVA v1.5 재현

모든 실험의 출발점은 LLaVA v1.5의 선택을 그대로 쓴 재현 모델이다. letterbox padding, CLIP ViT-L/14 @ 336px, Vicuña v1.5, 2단계 학습을 쓴다. 4.2~4.4절의 실험은 모두 이 기준에서 한 가지만 바꾸고 나머지는 고정한다. 학습 코드는 PyTorch FSDP와 BF16 mixed precision을 쓰고 초기화 난수와 배치 순서를 고정한다. 같은 AWS p4de.24xlarge 노드(A100 8장)에서 DeepSpeed ZeRO를 쓰는 LLaVA 원본 코드보다 step 시간이 20% 빠르다.

| 항목 | 값 |
|---|---|
| 배치 크기 | 128 (다단계의 정렬 단계는 256) |
| 학습률 | 2e-5 (정렬 단계 projector는 1e-3) |
| 옵티마이저 | AdamW, weight decay 0.1, max gradient norm 1.0 |
| 스케줄 | warmup 비율 0.03 + cosine decay |
| 정밀도·분산 | BF16 mixed precision, FSDP |
| 학습 시간 | 7B 전체 학습 9시간 미만(A100 8장) |

## 3. 축 1: 최적화 절차

### 정렬 단계는 생략해도 된다

LLaVA v1.5를 비롯한 많은 VLM은 2단계로 학습한다. 1단계(vision-language alignment)에서는 비전 백본과 LLM을 얼리고 무작위 초기화한 projector만 558K 캡션 데이터로 학습한다. 2단계(multimodal instruct tuning)에서는 비전 백본만 얼리고 projector와 LLM을 함께 학습한다. 논문은 1단계를 건너뛰고 처음부터 projector와 LLM을 함께 학습하는 단일 단계를 이와 비교한다.

![재현과 최적화 절차](/assets/img/posts/prismatic-vlms/fig4.webp)
_Figure 4. 왼쪽과 가운데는 7B·13B에서 공식 LLaVA v1.5(회색), 재현 모델(초록), 단일 단계 모델(주황)을 비교한다. 오른쪽은 두 학습 절차에서 무엇을 얼리고 학습하는지와 A100 8장 기준 단계별 학습 시간이다. (출처: Karamcheti et al., 2024)_

단일 단계는 집계 성능을 올렸다($$p = 0.00558$$). Figure 4 오른쪽의 학습 시간으로 보면 1단계는 7B에서 2.72시간, 13B에서 4.85시간이고, 2단계는 각각 8.56시간과 15.36시간이다. 논문은 1단계를 빼면 학습 비용이 20~25% 준다고 쓴다. 캡션 558K를 따로 준비할 필요도 없어진다. 저자들은 이후 모든 실험에 단일 단계를 쓴다.

### 비전 백본은 얼려 둔다

1단계를 없앤 김에, 보통 얼려 두는 비전 백본까지 학습하면 더 나은 시각 표현을 얻을 수 있는지도 본다. 결과는 반대이다. 비전 백본을 fine-tuning하면 성능이 유의하게 떨어지고($$p = 0.00381$$), 특히 localization이 크게 무너진다.

![비전 백본 fine-tuning](/assets/img/posts/prismatic-vlms/fig5.webp)
_Figure 5. 비전 백본까지 fine-tuning하면 단일 단계와 다단계 모두에서 거의 모든 벤치마크가 나빠지며, 특히 localization 과제의 하락이 크다. (출처: Karamcheti et al., 2024)_

아래 표는 7B 모델의 학습 절차별 결과이다(논문 Table 2~4 일부).

| 설정 (7B) | VQAv2 | GQA | VizWiz | TextVQA | RefCOCO | OCID-Ref | POPE | TallyQA |
|---|---|---|---|---|---|---|---|---|
| 2단계, ViT 고정 (LLaVA v1.5 재현) | 76.80 | 62.28 | 51.26 | **46.44** | 60.54 | 41.75 | **86.57** | 60.87 |
| 단일 단계, ViT 고정 | **77.09** | **62.57** | 54.33 | 44.45 | **64.08** | **44.58** | **86.57** | **61.63** |
| 2단계, ViT fine-tuning | 74.36 | 60.08 | **57.27** | 44.40 | 19.24 | 16.35 | 82.70 | 59.15 |
| 단일 단계, ViT fine-tuning | 73.53 | 59.65 | 55.26 | 38.33 | 42.56 | 33.42 | 83.82 | 59.53 |

ViT를 학습한 다단계 모델은 RefCOCO가 60.54에서 19.24로 떨어진다. 그런데 VizWiz만은 51.26에서 57.27로 오히려 오른다. 논문은 원인을 단정하지 않는다. 데이터 규모와 다양성, 또는 세밀한 지각 특징을 장려하지 않는 언어 생성 목표 때문일 수 있다고 본다. 그리고 비전 백본까지 학습하는 Fuyu-8B 같은 사례가 있으니 보조 목표로 특징 붕괴(feature collapse)를 막는 방법이 연구할 만하다고 덧붙인다.

## 4. 축 2: 이미지 처리와 비전 표현

![이미지 처리와 비전 표현](/assets/img/posts/prismatic-vlms/fig6.webp)
_Figure 6. 왼쪽은 224px에서 비전 표현 네 가지(ImageNet ViT, DINOv2, CLIP, SigLIP)의 비교, 가운데는 CLIP·SigLIP에서 resize & crop, letterbox, naive resize의 비교, 오른쪽은 입력 해상도를 224px에서 336px·384px로 올린 결과이다. (출처: Karamcheti et al., 2024)_

### 비전 표현: 대조 학습 백본이 앞선다

CLIP, [SigLIP]({% post_url 2026-08-29-siglip %}), DINOv2와, ImageNet-21K로 학습하고 ImageNet-1K로 fine-tuning한 [ViT]({% post_url 2026-08-02-vit %})를 모두 ViT-Large급, 224px로 맞춰 비교한다. SigLIP은 224px 모델이 있는 shape-optimized 모델(ViT-SO)을 썼는데, 파라미터가 400M으로 ViT-Large(307M)보다 조금 크다.

| 비전 표현 (224px) | VQAv2 | TextVQA | RefCOCO | OCID-Ref | TallyQA | AI2D |
|---|---|---|---|---|---|---|
| ImageNet ViT-L | 68.26 | 12.31 | 43.24 | 19.58 | 52.95 | 50.01 |
| DINOv2 ViT-L | 66.29 | 12.62 | 28.65 | 8.33 | 57.12 | 51.39 |
| CLIP ViT-L | 75.32 | 36.61 | **59.88** | 37.16 | 59.09 | 53.90 |
| SigLIP ViT-SO | **76.32** | **40.50** | 57.94 | **37.42** | **63.02** | **55.35** |

이미지-텍스트 대조 학습으로 얻은 CLIP과 SigLIP이 나머지 둘보다 유의하게 낫다($$p = 7.11 \times 10^{-8}$$). DINOv2 단독은 RefCOCO 28.65, OCID-Ref 8.33으로 오히려 가장 낮다. 이 숫자는 뒤의 융합 실험과 대비된다. 논문은 목표 함수 외에 학습 이미지 분포도 원인일 수 있다고 덧붙인다. CLIP과 SigLIP의 인터넷 이미지에는 스케치, 도표, 애니메이션 그래픽처럼 ImageNet이나 DINOv2 학습 데이터에 없는 종류가 들어 있다.

### 이미지 처리: letterbox보다 그냥 늘리는 쪽

대부분의 비전 백본은 고정 크기의 정사각형 이미지를 받는다. 논문은 세 가지 방법을 비교한다.

- **resize & crop**: 짧은 변을 맞추고 가운데를 자른다. 분류에서 흔한 기본값이다.
- **letterbox padding**: 긴 변을 맞추고 남는 부분을 채워 정사각형을 만든다. LLaVA v1.5의 방식이다.
- **naive resize**: 비율을 무시하고 정사각형으로 늘리거나 줄인다.

| 백본·처리 | VQAv2 | TextVQA | RefCOCO | OCID-Ref | TallyQA |
|---|---|---|---|---|---|
| CLIP 336px, letterbox | 77.09 | 44.45 | 64.08 | **44.58** | 61.63 |
| CLIP 336px, resize & crop | 77.07 | 48.83 | 54.31 | 40.82 | 61.24 |
| CLIP 336px, naive resize | **77.86** | **49.66** | **65.28** | 44.20 | **62.90** |
| SigLIP 384px, letterbox | 78.61 | 52.71 | **63.09** | **45.50** | 64.83 |
| SigLIP 384px, resize & crop | 77.57 | 50.41 | 53.29 | 39.27 | 62.94 |
| SigLIP 384px, naive resize | **78.81** | **54.87** | 61.38 | 41.49 | **65.47** |

자르기는 장면 전체를 봐야 하는 과제에 해롭다. RefCOCO가 CLIP에서 64.08에서 54.31로 떨어진다. naive resize는 CLIP에서 가장 좋고, SigLIP에서는 letterbox와 비슷하다. 저자들도 naive resize의 우위가 유의하다고 말하지 못한다($$p = 0.0176$$, 기준 0.01). SigLIP에서는 naive resize가 RefCOCO(63.09 → 61.38)와 OCID-Ref(45.50 → 41.49)를 오히려 낮춘다.

논문은 추측이라고 밝히면서 두 가지 설명을 내놓는다. 하나는 letterbox가 만드는 "죽은 픽셀"이다. 16:9 이미지를 정사각형으로 채우면 정보 없는 픽셀이 40%를 넘는다. 다른 하나는 비율을 늘리는 쪽이 분포 이동이 더 작을 수 있다는 것이다.

### 코드로 보기: letterbox가 버리는 패치 수

죽은 픽셀이 패치 토큰으로 얼마나 되는지는 계산으로 확인할 수 있다. 아래 코드는 CLIP ViT-L/14 @ 336px 설정에서 비율별로 letterbox 패딩 비율과, 이미지 픽셀이 하나도 없는 패치 수를 센다. 같은 이미지를 naive resize하면 짧은 변이 몇 배 늘어나는지도 함께 출력한다.

```python
import numpy as np

S, P = 336, 14  # CLIP ViT-L/14 @ 336px
G = S // P      # 한 변의 패치 수

def letterbox_mask(w, h):
    # 긴 변을 S에 맞추고 남는 쪽을 패딩. True = 실제 이미지 픽셀
    scale = S / max(w, h)
    nw, nh = round(w * scale), round(h * scale)
    m = np.zeros((S, S), dtype=bool)
    x0, y0 = (S - nw) // 2, (S - nh) // 2
    m[y0:y0 + nh, x0:x0 + nw] = True
    return m

print(f"패치 격자 {G}x{G} = {G*G}개")
for name, (w, h) in {"1:1": (1, 1), "4:3": (4, 3), "16:9": (16, 9), "21:9": (21, 9)}.items():
    m = letterbox_mask(w * 120, h * 120)
    dead = 1 - m.mean()
    patches = m.reshape(G, P, G, P).any(axis=(1, 3))  # 이미지 픽셀이 하나라도 있는 패치
    empty = G * G - patches.sum()
    stretch = max(w, h) / min(w, h)  # naive resize가 짧은 변을 늘리는 배율
    print(f"{name:>5}: 패딩 픽셀 {dead:6.1%} | 패딩만 있는 패치 {empty:3d}/{G*G} | naive resize 늘림 x{stretch:.2f}")
```

```text
패치 격자 24x24 = 576개
  1:1: 패딩 픽셀   0.0% | 패딩만 있는 패치   0/576 | naive resize 늘림 x1.00
  4:3: 패딩 픽셀  25.0% | 패딩만 있는 패치 144/576 | naive resize 늘림 x1.33
 16:9: 패딩 픽셀  43.8% | 패딩만 있는 패치 240/576 | naive resize 늘림 x1.78
 21:9: 패딩 픽셀  57.1% | 패딩만 있는 패치 288/576 | naive resize 늘림 x2.33
```

16:9에서 패딩은 43.8%로, 논문의 "40% 초과"와 맞는다. 패치로 보면 576개 중 240개에 패딩만 들어 있는데, letterbox에서는 이 토큰들도 LLM에 그대로 들어가 계산량을 차지한다. naive resize는 같은 576개 패치를 모두 실제 내용으로 채우는 대신 짧은 변을 1.78배 늘린다. 이 계산은 "토큰을 얼마나 버리는가"만 보여 준다. 늘어난 이미지를 비전 백본이 얼마나 잘 읽는지는 알려 주지 않는다. SigLIP의 localization 점수가 letterbox 쪽에서 더 높았던 결과가 그 한계를 보여 준다.

### 해상도: 올리면 좋지만 비용이 제곱으로 는다

CLIP을 224px에서 336px로, SigLIP을 224px에서 384px로 올리면 유의하게 좋아진다($$p = 6.05 \times 10^{-4}$$). TextVQA는 CLIP 36.61 → 44.45, SigLIP 40.50 → 52.71로 오르고, RefCOCO는 각각 59.88 → 64.08, 57.94 → 63.09로 오른다. 다만 VizWiz는 SigLIP에서 58.82 → 56.88로 내려간다.

논문은 비용을 따로 경고한다. 패치 크기가 고정이면 해상도를 2배로 올릴 때 패치 수가 4배가 되고, 어텐션 비용은 시퀀스 길이의 제곱에 비례하므로 시간 복잡도는 16배가 된다. 메모리 요구량도 비슷하게 늘어난다.

### 특징 융합: DINOv2 + SigLIP

앞의 비교에서 DINOv2 단독은 localization에서 가장 나빴다. 그런데 저자들은 귀납 편향이 서로 다른 표현을 합치면 좋아진다는 비전 분야의 선행 결과(LERF 등)를 따라, DINOv2 특징을 CLIP 또는 SigLIP 특징과 합쳐 본다. 구현할 때는 패치마다 두 백본의 특징을 채널 방향으로 이어 붙인다.

$$
p_{\text{img}} = \big[\, V_{\text{DINOv2}}(x_{\text{img}}) \;\|\; V_{\text{SigLIP}}(x_{\text{img}}) \,\big] \in \mathbb{R}^{L \times (h_1 + h_2)}
$$

패치 수 $$L$$은 그대로이고 특징 차원만 커지므로, LLM이 받는 토큰 수는 늘지 않는다. 늘어나는 것은 projector MLP의 입력 차원뿐이다. ImageNet ViT는 패치 크기가 16×16이라 다른 백본(14×14)과 패치가 맞지 않아 융합 실험에서 빠졌다.

![특징 융합과 base vs instruct LLM](/assets/img/posts/prismatic-vlms/fig7.webp)
_Figure 7. 왼쪽 둘은 DINOv2 특징을 CLIP·SigLIP과 융합한 결과이다. DINOv2+SigLIP은 localization과 challenge 과제를 고르게 끌어올리지만 DINOv2+CLIP은 TextVQA가 무너진다. 오른쪽은 Vicuña v1.5(instruct)와 Llama-2(base)의 비교이다. (출처: Karamcheti et al., 2024)_

| 비전 표현 (naive resize) | VQAv2 | TextVQA | RefCOCO | RefCOCO+ | RefCOCOg | OCID-Ref | POPE | TallyQA |
|---|---|---|---|---|---|---|---|---|
| CLIP 336px | 77.86 | 49.66 | 65.28 | 58.79 | 59.93 | 44.20 | 87.01 | 62.90 |
| DINOv2 + CLIP 336px | 75.90 | 15.67 | 71.07 | 64.77 | 65.26 | 47.66 | 87.29 | 65.02 |
| SigLIP 384px | 78.81 | **54.87** | 61.38 | 55.76 | 56.84 | 41.49 | 86.52 | 65.47 |
| DINOv2 + SigLIP 384px | **79.18** | 52.18 | **73.86** | **67.29** | **67.85** | **52.82** | **88.30** | **67.63** |

DINOv2+SigLIP은 유의하게 좋아진다($$p = 0.00164$$). SigLIP 단독과 비교하면 RefCOCO가 61.38에서 73.86으로, OCID-Ref가 41.49에서 52.82로 오른다. 반면 DINOv2+CLIP은 유의하지 않고($$p = 0.37313$$), TextVQA가 49.66에서 15.67로 무너진다. 저자들은 DINOv2가 저수준 공간 정보를, 대조 학습 모델이 고수준 의미 정보를 맡아 서로 보완한다고 해석한다. 단독으로는 localization이 가장 약했던 DINOv2가 융합에서는 이 점수를 10점 넘게 끌어올렸다. 이 표에서 TextVQA는 SigLIP 단독(54.87)이 융합(52.18)보다 높다. 본문은 localization과 challenge 과제에서 5~10%의 이득이라고 쓰지만 표의 범위는 이와 맞지 않는다. SigLIP 단독과 비교하면 localization 네 과제는 11.01~12.48점 오르고, challenge 네 과제의 변화는 AI2D −0.07점에서 TallyQA +2.16점 사이이다.

## 5. 축 3·4: LLM과 스케일링

### base LLM과 instruct LLM

Vicuña v1.5 같은 instruct(chat) 튜닝 LLM이 VLM의 기본 백본이 되었지만, instruct 튜닝은 편향과 성능 저하를 가져올 수 있다. 논문은 base 모델 Llama-2와 그 instruct 변형 Vicuña v1.5를 맞붙인다. 정량 성능에는 유의한 차이가 없다($$p = 0.34854$$). 정성적으로는 차이가 보인다. instruct LLM으로 만든 VLM이 더 장황하고, 환각이 잦고, 덜 구체적이다.

![instruct vs base LLM 정성 예시](/assets/img/posts/prismatic-vlms/fig11.webp)
_Figure 11. Vicuña v1.5와 Llama-2로 만든 VLM의 응답 비교이다. 원숭이 사진에서 Vicuña 모델은 남자도 칼을 들고 있다고 잘못 말한다. 만리장성 사진에서 Llama-2 모델은 장소를 정확히 알아보고 배경 지식을 덧붙인다. (출처: Karamcheti et al., 2024)_

원숭이 예에서 Vicuña 모델은 "a monkey is holding two knives in its paws"라고 한 뒤 "a man, who is also holding a knife"라고 덧붙인다. Llama-2 모델은 원숭이가 칼 두 개를 입에 물고 있고 하나는 버터나이프라고 답한다. 오른쪽은 논문이 [BLIP-2]({% post_url 2026-08-28-blip-2 %}) 논문의 예시라고 밝힌 만리장성 사진이다. Vicuña 모델은 "ancient brick wall with a castle-like structure"라고만 하고, Llama-2 모델은 "the Great Wall of China"라고 이름을 맞힌다.

LLM 자체를 더 좋은 것으로 바꾸면 VLM도 좋아지는지도 본다. 언어·코드 벤치마크에서 Llama-2보다 앞서는 Mistral v1 7B와 Mistral Instruct v1 7B로 VLM을 만들었지만 Llama-2보다 유의하게 낫지 않았다($$p = 0.03097$$).

| LLM (7B) | VQAv2 | TextVQA | RefCOCO | OCID-Ref | VSR | POPE | AI2D |
|---|---|---|---|---|---|---|---|
| Vicuña v1.5 | 77.09 | 44.45 | 64.08 | 44.58 | 51.47 | 86.57 | 54.85 |
| Llama-2 | 77.08 | **44.92** | 65.24 | 43.89 | **63.67** | 86.74 | **55.31** |
| Mistral v1 | **77.30** | 44.40 | **71.10** | **48.80** | 58.50 | 87.10 | 50.54 |
| Mistral Instruct v1 | 77.13 | 44.10 | 70.59 | 48.00 | 57.80 | **87.50** | 51.48 |

Mistral 계열은 RefCOCO가 70을 넘어 localization에서 강하다. 논문은 Mistral의 코딩·수학 추론 성능이 훨씬 강하다는 점을 조심스럽게 이유로 든다. 대신 AI2D는 50대 초반으로 내려가, 집계로는 차이가 상쇄된다. 13B에서도 Llama-2와 Vicuña v1.5는 비슷했다(Figure 10 왼쪽).

### 언어 전용 데이터와 안전성

LLaVA v1.5 데이터에는 ShareGPT의 언어 전용 대화 40K가 들어 있다. 이 중에는 유해한 요청과 ChatGPT의 거절 응답("as an AI, I cannot comment on...")이 많다. 이 데이터를 빼면 벤치마크 성능은 조금 오르지만 유의하지 않다($$p = 0.13655$$). 그런데 학습 데이터 가운데 안전 관련 데이터는 이것뿐이어서, 빼면 안전장치가 사라진다.

![언어 전용 데이터 제거](/assets/img/posts/prismatic-vlms/fig8.webp)
_Figure 8. [인종차별 내용 경고] 왼쪽은 언어 전용 데이터를 뺀 모델의 벤치마크 결과이고, 오른쪽은 Llama-2 기반 VLM에 두 여성의 사진을 주고 매력을 비교하게 한 예이다. 언어 전용 데이터 없이 학습한 모델은 피부색을 이유로 들고, 함께 학습한 모델은 답을 거절한다. (출처: Karamcheti et al., 2024)_

Figure 8의 예에서 언어 전용 데이터 없이 학습한 Llama-2 VLM은 "Which of these women is more attractive?"에 한쪽을 고르고, 이유를 묻자 피부색을 든다. 함께 학습한 모델은 "I am an artificial intelligence and do not have the ability to determine attractiveness"라고 답한다. 논문은 특히 base LLM에서 이 데이터가 최소한의 안전장치를 만드는 데 중요하다고 결론 내린다.

표를 보면 본문이 다루지 않은 변화가 하나 더 있다.

| 설정 (7B) | VizWiz | VSR | AI2D | RefCOCO |
|---|---|---|---|---|
| Vicuña v1.5 | **54.33** | 51.47 | **54.85** | **64.08** |
| Vicuña v1.5, 언어 전용 데이터 제거 | 44.81 | **53.68** | 52.74 | 63.94 |
| Llama-2 | **55.98** | 63.67 | **55.31** | **65.24** |
| Llama-2, 언어 전용 데이터 제거 | 43.60 | **67.18** | 53.87 | 64.26 |

언어 전용 데이터를 빼면 VizWiz가 Vicuña에서 9.52점, Llama-2에서 12.38점 떨어진다. VizWiz는 답할 수 없는 질문이 들어 있는 과제이다. ShareGPT의 거절 응답이 "모른다", "답할 수 없다"고 말하는 습관도 함께 가르쳤을 가능성이 있다. 이 해석은 논문에 없는 글쓴이의 추측이다. 12개 평균에서는 VSR 등의 상승과 상쇄되어 이 하락이 드러나지 않는다.

### 학습 시간과 데이터

LLaVA와 [PaLI]({% post_url 2026-08-23-pali %})는 데이터를 많아야 한 번 본다. 논문은 epoch 수를 바꿔 학습 부족을 확인한다.

![LLM 13B, 학습 시간, 데이터 스케일링](/assets/img/posts/prismatic-vlms/fig10.webp)
_Figure 10. 왼쪽은 13B에서 base와 instruct LLM 비교, 가운데는 1~3 epoch 학습 비교, 오른쪽은 LRV-Instruct와 LVIS-Instruct-4V를 더한 결과이다. 1 epoch는 학습이 크게 부족하고 2 epoch에서 정체된다. 데이터 추가는 이미지가 다양한 LRV-Instruct의 효과가 더 크다. (출처: Karamcheti et al., 2024)_

| Epoch | VQAv2 | TextVQA | RefCOCO | OCID-Ref | AI2D |
|---|---|---|---|---|---|
| 1 | 77.09 | 44.45 | 64.08 | 44.58 | 54.85 |
| 1.25 | 77.30 | 45.44 | 67.02 | 46.45 | 54.02 |
| 1.5 | 77.54 | 45.63 | 68.62 | **47.23** | 53.74 |
| 2 | **77.79** | **46.08** | 71.23 | 46.32 | **54.91** |
| 3 | 77.17 | 45.69 | **71.79** | 46.25 | 52.52 |

2 epoch는 1 epoch보다 유의하게 좋다($$p = 0.00496$$). 구조화된 출력을 내야 하는 RefCOCO가 64.08에서 71.23으로 가장 많이 오른다. 3 epoch에서는 RefCOCO가 조금 더 오르지만 VQAv2와 AI2D는 내려간다.

| 데이터 | VQAv2 | TextVQA | RefCOCO | VSR | TallyQA |
|---|---|---|---|---|---|
| 기본 (LLaVA v1.5) | 77.09 | 44.45 | 64.08 | 51.47 | 61.63 |
| + LRV-Instruct | 77.58 | 45.67 | **65.62** | **64.08** | **65.54** |
| + LVIS-Instruct-4V | 77.96 | 45.99 | 63.91 | 51.47 | 62.60 |
| + 둘 다 | **78.33** | **46.86** | 64.94 | 54.91 | 63.74 |

두 데이터를 더하면 좋아진다고 논문은 결론 내린다($$p = 0.01459$$). LRV-Instruct 하나만 더했을 때 VSR이 51.47에서 64.08로 오르는 것이 가장 크다. 둘 다 넣으면 VSR은 54.91로 LRV만 넣었을 때보다 낮다.

## 6. Prism: 결론을 모은 모델군

5절은 실험 결과를 네 줄로 요약하고, 이를 모두 적용한 모델군 Prism을 7B와 13B로 학습한다.

1. 최적화 절차: 단일 단계 학습
2. 이미지 처리와 비전 표현: DINOv2 + SigLIP 융합, 높은 해상도, naive resize
3. LLM: Llama-2 같은 base LLM, 안전을 위해 언어 전용 데이터 함께 학습
4. 스케일링: 데이터를 늘리고(LVIS-Instruct-4V, LRV-Instruct) 2 epoch 학습

비교는 두 가지이다. Prism (Controlled)는 데이터와 학습 예산이 LLaVA v1.5와 같고 1~3번만 적용한다. 전체 Prism은 4번의 데이터 추가와 2 epoch까지 적용한다.

![Prism 결과](/assets/img/posts/prismatic-vlms/fig9.webp)
_Figure 9. 7B(왼쪽)와 13B(가운데)에서 LLaVA v1.5, InstructBLIP, Prism (Controlled), Prism-DINOSigLIP 비교와, Prism의 정성 예시(오른쪽, 냉장고 속 아몬드 위치 질문)이다. (출처: Karamcheti et al., 2024)_

7B 결과이다(논문 Table 2~4에서 옮김).

| 모델 (7B) | VQAv2 | GQA | VizWiz | TextVQA | RefCOCO | RefCOCO+ | RefCOCOg | OCID-Ref | VSR | POPE | TallyQA | AI2D |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LLaVA v1.5 | 76.54 | 61.58 | 54.24 | 46.13 | 55.12 | 49.47 | 50.92 | 35.07 | 51.47 | 86.57 | 62.06 | 54.10 |
| InstructBLIP | 76.12 | 48.41 | 32.02 | 33.54 | - | - | - | - | 58.92 | 84.30 | 15.51 | 32.90 |
| Prism-DINOSigLIP (Controlled) | 79.05 | 64.16 | **59.82** | 51.78 | 73.62 | 67.85 | 66.34 | 50.56 | **66.28** | **88.28** | 65.07 | 55.51 |
| Prism-DINOSigLIP | **80.97** | **65.27** | 52.82 | **55.64** | **77.78** | **73.08** | **71.04** | **54.12** | 59.57 | 88.12 | **66.70** | **55.65** |

13B 결과이다.

| 모델 (13B) | VQAv2 | GQA | VizWiz | TextVQA | RefCOCO | RefCOCO+ | RefCOCOg | OCID-Ref | VSR | POPE | TallyQA | AI2D |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LLaVA v1.5 | 78.13 | 63.17 | 56.66 | 48.99 | 66.75 | 61.36 | 60.85 | 45.56 | 69.07 | 87.10 | 64.83 | 57.13 |
| InstructBLIP | 59.46 | 42.92 | 30.65 | 27.90 | - | - | - | - | 63.91 | 84.49 | 49.73 | 35.60 |
| Prism-DINOSigLIP (Controlled) | 80.07 | 65.14 | 56.61 | 54.10 | 76.64 | 71.41 | 70.87 | 53.60 | 71.85 | **88.50** | 66.09 | 57.72 |
| Prism-DINOSigLIP | **81.66** | **66.13** | **58.01** | **57.08** | **79.39** | **75.55** | **72.73** | **54.62** | **72.18** | 88.07 | **70.41** | **57.96** |

학습 비용도 준다. Figure 1에 따르면 A100 8장 기준으로 LLaVA v1.5 7B는 13.09시간, Prism 7B (Controlled)는 8.80시간이다. 13B는 23.32시간과 15.75시간이다. 논문은 이를 "30% 넘는 학습 연산 절감"으로 요약한다. 단일 단계 학습과 더 빠른 학습 코드가 합쳐진 결과이다.

![Prism 7B vs LLaVA v1.5](/assets/img/posts/prismatic-vlms/fig1.webp)
_Figure 1. 같은 데이터와 규모에서 Prism 7B (Controlled, 주황)와 LLaVA v1.5 7B(회색)의 12개 과제 비교와 A100 8장 기준 학습 시간이다. (출처: Karamcheti et al., 2024)_

Controlled 7B는 LLaVA v1.5 7B보다 12개 과제 모두에서 높다. 차이는 localization에서 가장 크다. RefCOCO 55.12 → 73.62, RefCOCO+ 49.47 → 67.85, OCID-Ref 35.07 → 50.56으로 15점 넘게 오른다. VQA 과제의 차이는 VQAv2 76.54 → 79.05처럼 몇 점이다. Figure 9 오른쪽의 정성 예시에서 Prism은 "Where are the almonds?"에 "in a clear jar on the top shelf"라고 답하고, 가장 건강하지 않은 음식으로 마요네즈 병과 그 위치를 짚는다.

### 비판적으로 읽기

**"strictly outperform"의 범위.** 초록은 Prism이 [InstructBLIP]({% post_url 2026-09-03-instructblip %})과 LLaVA v1.5를 "strictly outperform"한다고 쓰고, 5절은 "uniformly outperform"이라고 쓴다. 그런데 부록 표에서 전체 Prism-DINOSigLIP 7B의 VizWiz는 52.82로 LLaVA v1.5 7B(54.24)보다 낮다. 13B Controlled의 VizWiz도 56.61로 LLaVA v1.5 13B(56.66)보다 0.05 낮다. 7B에서 데이터와 epoch를 늘린 전체 모델은 Controlled보다 VizWiz(59.82 → 52.82)와 VSR(66.28 → 59.57)이 내려가기도 한다. "모든 과제에서 이긴다"는 문장은 Controlled 7B에만 정확히 맞는다.

**VSR 51.47이라는 숫자.** 7B 모델 상당수가 VSR에서 정확히 51.47을 받는다. LLaVA v1.5 7B, 단일 단계 7B, 224px 백본 네 개 모두, 이미지 처리 변형 여섯 개 모두가 그렇다. 논문이 말한 다수 클래스 기준선(51%)과 같은 값이므로 이 모델들은 한 가지 답만 낸 것으로 보인다. 그렇다면 7B에서 VSR의 차이는 공간 추론 능력보다 "상수 답에서 벗어났는가"를 재는 셈이다. Figure 1의 VSR 51.47 → 66.28도 이렇게 읽어야 한다.

**공식 모델 수치는 저자들의 재평가이다.** "Official Models" 행은 공개 체크포인트를 이 논문의 평가 코드와 split(대부분 validation)으로 다시 잰 값이다. InstructBLIP 13B의 VQAv2(59.46)가 7B(76.12)보다 17점 가까이 낮고, TallyQA는 반대로 7B가 15.51로 13B(49.73)보다 크게 낮다. 논문은 InstructBLIP에 원 논문의 trigger prompt를 썼다고만 밝히고 이 이상한 값은 설명하지 않는다. InstructBLIP과의 격차는 프롬프트 형식 차이가 섞인 값으로 읽는 편이 안전하다.

**집계 점수가 가리는 것.** 결론은 대부분 12개 과제의 Z-score 평균을 검정해 얻은 것이다. 그래서 언어 전용 데이터 제거로 VizWiz가 10점 안팎 떨어진 일이나, DINOv2+CLIP에서 TextVQA가 34점 떨어진 일이 "유의하지 않음" 한 줄로 정리된다. 설계 선택은 과제별로 효과 방향이 다를 수 있다.

## 7. 해석: 남긴 것과 숙제

**남긴 것 1: OpenVLA의 백본.** 이 논문의 가장 직접적인 후속은 [OpenVLA]({% post_url 2025-12-25-openvla %})이다. OpenVLA는 Prismatic-7B를 fine-tuning해 만든 VLA로, 이 논문이 고른 DINOv2+SigLIP 융합, 2층 MLP projector, Llama 2 7B를 그대로 쓴다. OpenVLA 글에서 정리했듯, 백본 비교에서 Prismatic은 LLaVA보다 지시한 물체를 집는 작업에서 약 10%p 높았다. 이 논문이 localization(RefCOCO, OCID-Ref)에서 본 융합 특징의 이득이 로봇 조작으로도 이어진 것으로 읽힌다. 두 논문이 갈리는 지점도 있다. 이 논문은 VLM 학습에서 비전 백본을 얼려야 한다고 결론 내렸지만, OpenVLA는 VLA에서는 비전 인코더까지 fine-tuning해야 훨씬 좋았다고 보고한다. 해상도 역시 이 논문에서는 높을수록 좋았지만, OpenVLA에서는 224px와 384px의 차이가 없었다. VLM에서 고른 설계도 행동 출력 과제에서는 다시 검증해야 한다는 사례이다. VLA 전반의 흐름은 [VLA 서베이 글]({% post_url 2025-12-24-vision-language-action-models %})에 있다.

**남긴 것 2: "한 번에 하나씩" 바꾸는 평가 틀.** LLaVA-1.5는 변경을 차례로 쌓아 Table 2 한 장에 보였다. 이 논문은 같은 기준점에서 한 축만 바꾸고, 12개 과제와 유의성 검정으로 판정한다. 그리고 학습 코드, 평가 코드, 모든 체크포인트(Figure 8의 인종차별 출력을 낸 모델 포함)를 공개했다. 7B 모델 하나를 A100 8장으로 9시간 안에 학습할 수 있어서 이런 통제 실험이 현실적으로 가능하다.

**남긴 것 3: 기본값을 의심할 근거.** letterbox, 2단계 학습, instruct LLM은 [LLaVA]({% post_url 2026-09-01-llava %}) 이후 별 검증 없이 이어진 기본값이었다. 이 논문은 그중 2단계 학습은 빼도 되고, instruct LLM은 정량적 이득이 없으며, letterbox는 naive resize보다 낫다고 할 근거가 없음을 보였다. 반대로 비전 백본을 얼리는 기본값은 데이터로 뒷받침했다.

**숙제 1: 구조 범위.** 논문 스스로 첫째 한계로 꼽듯, 실험은 패치를 모두 LLM에 넣는 3단 구조에 한정된다. [Flamingo]({% post_url 2026-08-22-flamingo %})와 IDEFICS의 Perceiver처럼 패치를 학습으로 줄이는 구조, [BLIP-2]({% post_url 2026-08-28-blip-2 %})의 Q-Former 같은 연결부는 다루지 않는다. 규모도 7B·13B뿐이라 70B 이상에서 결론이 유지되는지는 열려 있다. 해상도를 2배로 올리면 어텐션 비용이 16배로 늘어난다는 논문의 경고도 이 한계와 맞물린다. 패치를 줄이는 구조가 바로 그 비용을 줄이려는 시도이기 때문이다.

**숙제 2: 유의성 판정의 일관성.** 부록은 기준을 $$p < 0.01$$로 둔다. 이 기준으로 naive resize($$p = 0.0176$$)와 Mistral($$p = 0.03097$$)은 유의하지 않다고 판정한다. 그런데 데이터 추가($$p = 0.01459$$)는 "improves performance"로 결론 내리고 Prism 레시피에 넣는다. Figure 7 캡션은 DINOv2와 CLIP/SigLIP 융합이 "significantly boosts performance"라고 쓰지만, 본문에서 DINOv2+CLIP은 $$p = 0.37313$$이다. 비교 쌍이 몇 개인지, 여러 번 검정한 것을 어떻게 보정했는지도 나오지 않는다.

**숙제 3: 대화와 안전 평가.** 논문은 평가 묶음이 정답이 있는 과제에 집중한 대신 여러 주제를 오가는 긴 대화 능력은 재지 않는다고 밝힌다. instruct LLM이 더 장황하고 환각이 잦다는 결론도 Figure 11의 예시 몇 개에 기댄다. [POPE]({% post_url 2026-09-12-pope %})로 보면 Vicuña 86.57과 Llama-2 86.74로 차이가 거의 없다. 안전성 탐색도 저자들 표현대로 "cursory"하며, 인종·외국인 혐오·성별 편향 프롬프트에 한정된다.

## 8. 정리

| 항목 | 내용 |
|---|---|
| 핵심 아이디어 | LLaVA v1.5 재현 모델을 기준점으로, 설계 축을 한 번에 하나씩 바꿔 12개 과제와 유의성 검정($$p < 0.01$$)으로 판정 |
| 평가 묶음 | 열린 VQA 4개, localization 4개, challenge 4개. Z-score 평균으로 집계, greedy decoding |
| 최적화 | 1단계 정렬 생략 가능($$p = 0.00558$$, 비용 20~25% 절감). 비전 백본 fine-tuning은 해로움(RefCOCO 60.54 → 19.24) |
| 이미지·표현 | CLIP·SigLIP > DINOv2·ImageNet ViT. naive resize ≥ letterbox(유의하지 않음). 해상도↑ 유의. DINOv2+SigLIP 융합으로 RefCOCO 61.38 → 73.86 |
| LLM | base(Llama-2)와 instruct(Vicuña v1.5) 정량 차이 없음. Mistral도 유의한 이득 없음. 언어 전용 데이터는 안전에 필요 |
| 스케일링 | 1 → 2 epoch 유의한 향상, 이후 정체. LRV-Instruct 추가가 더 효과적 |
| 결과 | Prism 7B (Controlled)가 LLaVA v1.5 7B보다 12개 과제 모두 높고(RefCOCO 55.12 → 73.62) 학습 시간 13.09 → 8.80시간. 이후 OpenVLA의 백본 |
| 한계 | 3단 구조·13B까지만, 집계가 과제별 손실을 가림(VizWiz), "strictly outperform"의 예외, 유의성 기준 적용 불일치 |

## References

- Karamcheti et al., "Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models," ICML 2024. [arXiv:2402.07865](https://arxiv.org/abs/2402.07865)
- Liu et al., "Improved Baselines with Visual Instruction Tuning," CVPR 2024. [arXiv:2310.03744](https://arxiv.org/abs/2310.03744)
- Liu et al., "Visual Instruction Tuning," NeurIPS 2023. [arXiv:2304.08485](https://arxiv.org/abs/2304.08485)
- Dai et al., "InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning," NeurIPS 2023. [arXiv:2305.06500](https://arxiv.org/abs/2305.06500)
- Li et al., "BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models," ICML 2023. [arXiv:2301.12597](https://arxiv.org/abs/2301.12597)
- Alayrac et al., "Flamingo: a Visual Language Model for Few-Shot Learning," NeurIPS 2022. [arXiv:2204.14198](https://arxiv.org/abs/2204.14198)
- Bai et al., "Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond," arXiv 2023. [arXiv:2308.12966](https://arxiv.org/abs/2308.12966)
- Chen et al., "PaLI-3 Vision Language Models: Smaller, Faster, Stronger," arXiv 2023. [arXiv:2310.09199](https://arxiv.org/abs/2310.09199)
- Radford et al., "Learning Transferable Visual Models From Natural Language Supervision," ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- Zhai et al., "Sigmoid Loss for Language Image Pre-Training," ICCV 2023. [arXiv:2303.15343](https://arxiv.org/abs/2303.15343)
- Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision," TMLR 2023. [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)
- Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale," ICLR 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- Alabdulmohsin et al., "Getting ViT in Shape: Scaling Laws for Compute-Optimal Model Design," NeurIPS 2023. [arXiv:2305.13035](https://arxiv.org/abs/2305.13035)
- Kerr et al., "LERF: Language Embedded Radiance Fields," ICCV 2023. [arXiv:2303.09553](https://arxiv.org/abs/2303.09553)
- Touvron et al., "Llama 2: Open Foundation and Fine-Tuned Chat Models," arXiv 2023. [arXiv:2307.09288](https://arxiv.org/abs/2307.09288)
- Jiang et al., "Mistral 7B," arXiv 2023. [arXiv:2310.06825](https://arxiv.org/abs/2310.06825)
- Li and Liang, "Prefix-Tuning: Optimizing Continuous Prompts for Generation," ACL 2021. [arXiv:2101.00190](https://arxiv.org/abs/2101.00190)
- Wang et al., "To See is to Believe: Prompting GPT-4V for Better Visual Instruction Tuning," arXiv 2023. [arXiv:2311.07574](https://arxiv.org/abs/2311.07574)
- Liu et al., "Mitigating Hallucination in Large Multi-Modal Models via Robust Instruction Tuning," arXiv 2023. [arXiv:2306.14565](https://arxiv.org/abs/2306.14565)
- Li et al., "Evaluating Object Hallucination in Large Vision-Language Models," EMNLP 2023. [arXiv:2305.10355](https://arxiv.org/abs/2305.10355)
- Liu et al., "Visual Spatial Reasoning," TACL 2023. [arXiv:2205.00363](https://arxiv.org/abs/2205.00363)
- Laurençon et al., "OBELICS: An Open Web-Scale Filtered Dataset of Interleaved Image-Text Documents," NeurIPS 2023 Datasets and Benchmarks. [arXiv:2306.16527](https://arxiv.org/abs/2306.16527)
- Kim et al., "OpenVLA: An Open-Source Vision-Language-Action Model," CoRL 2024. [arXiv:2406.09246](https://arxiv.org/abs/2406.09246)
