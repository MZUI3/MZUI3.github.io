---
title: "[VLM] InstructBLIP(Towards General-purpose Vision-Language Models with Instruction Tuning): 지시를 Q-Former에도 읽힌다"
date: 2026-09-03 19:49:00 +0900
categories: [Transformer, VLM]
tags: [vlm, instructblip, blip-2, q-former, instruction-tuning, zero-shot, held-out-evaluation, vicuna, flan-t5]
description: "InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning(NeurIPS 2023) 논문 리뷰. 공개 데이터셋 26개를 지시 형식으로 바꿔 held-in 13개로 학습하고 held-out 13개로 zero-shot을 재는 설계, 지시 문장을 Q-Former에도 넣는 instruction-aware 특징 추출, 제곱근 비례 데이터 샘플링을 BLIP-2와 비교해 정리하고, 표에서 읽히는 예외와 논문 안의 불일치를 짚는다."
math: true
---

> - **논문**: InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning
> - **저자**: Wenliang Dai, Junnan Li, Dongxu Li, Anthony Meng Huat Tiong, Junqi Zhao, Weisheng Wang 외 (Salesforce Research, Hong Kong University of Science and Technology, Nanyang Technological University)
> - **학회**: NeurIPS 2023 · [arXiv:2305.06500](https://arxiv.org/abs/2305.06500) · [Code](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip)
{: .prompt-tip }

> [BLIP-2]({% post_url 2026-08-28-blip-2 %})는 얼린 이미지 인코더와 얼린 LLM 사이에 Q-Former 하나만 학습해 zero-shot VQA에서 Flamingo80B를 넘었다. 그런데 BLIP-2의 Q-Former는 이미지와 캡션만 보고 학습했고, 질문이 무엇이든 같은 시각 특징을 LLM에 넘긴다. "이 사진에 쓰인 글자를 읽어라"와 "왼쪽 그림과 오른쪽 그림 중 어느 쪽인가"에 같은 요약을 준다. **InstructBLIP**은 공개 데이터셋 26개를 지시 형식으로 바꿔 Q-Former를 다시 학습하고, 지시 문장을 LLM뿐 아니라 Q-Former에도 넣어 질문에 맞는 시각 특징을 뽑게 한다. 학습 때 본 적 없는 비디오 QA인 MSRVTT-QA 점수는 25.6으로 이전 최고 17.4보다 상대적으로 47.1% 높다.

## 1. 문제: 캡션으로만 배운 연결부는 지시를 모른다

NLP에서는 여러 과제를 자연어 지시로 바꿔 LLM을 fine-tuning하는 **instruction tuning**이 처음 보는 과제로 일반화하는 능력을 끌어올렸다(FLAN, FlanT5가 대표적이다. [GPT 글]({% post_url 2025-08-14-transformer-decoder-to-gpt %})의 SFT 단계도 같은 아이디어이다). 비전-언어 쪽은 시각 입력의 도메인과 과제가 훨씬 다양해서, 하나의 모델이 처음 보는 과제까지 풀게 만들기가 더 어렵다. 논문은 기존 접근을 두 갈래로 나누고 각각의 한계를 든다.

- **지시 없는 multitask learning은 처음 보는 데이터셋으로 일반화하지 못한다.** 여러 과제를 같은 입출력 형식으로 묶어 함께 학습하는 방식이다. 논문의 실험(4장 Figure 4)에서 이렇게 학습한 모델의 held-out 평균은 원래 BLIP-2와 거의 같다.
- **캡션 데이터로만 학습한 시각 연결부는 좁다.** BLIP-2와 Flamingo처럼 사전학습된 LLM에 시각 모듈을 붙이고 이미지-캡션 데이터로 학습하는 방식이다. 논문은 이런 데이터가 "too limited"해서 시각 묘사 이상을 요구하는 과제로 넓게 일반화하기 어렵다고 본다.
- **특징 추출이 지시와 무관하다.** BLIP-2를 포함한 기존 zero-shot 이미지-투-텍스트 방법은 과제가 무엇이든 같은 정적 시각 표현을 LLM에 넣는다. 같은 이미지에 전혀 다른 지시가 붙을 수 있는데도 그렇다.

InstructBLIP의 답은 세 가지이다. 26개 데이터셋을 지시 형식으로 바꾸고 held-in/held-out으로 나눈 **데이터와 평가 설계**, 지시를 Q-Former에도 넣는 **instruction-aware 시각 특징 추출**, 크기가 크게 다른 데이터셋을 섞기 위한 **균형 샘플링**이다.

## 2. 데이터: 26개 데이터셋, 13개는 끝까지 숨긴다

### 11개 과제 범주와 held-in/held-out

저자들은 공개된 비전-언어 데이터셋을 모아 11개 과제 범주, 26개 데이터셋으로 정리했다. 과제 범주는 이미지 캡션, 글자를 읽어야 하는 캡션, 시각 추론, 이미지 QA, 지식 기반 QA, 글자를 읽어야 하는 QA, 질문 생성, 비디오 QA, 시각 대화형 QA, 이미지 분류, 그리고 LLaVA-Instruct-150K이다.

![지시 학습에 쓴 과제와 데이터셋](/assets/img/posts/instructblip/fig2.webp)
_Figure 2. 비전-언어 instruction tuning에 쓴 과제 범주와 데이터셋이다. 노란색이 학습에 쓰는 held-in, 흰색이 zero-shot 평가에만 쓰는 held-out이다. (출처: Dai et al., 2023)_

26개를 held-in 13개와 held-out 13개로 나눈다. held-in은 학습 세트로 instruction tuning을 하고 검증·테스트 세트로 held-in 평가를 한다. held-out은 두 종류이다.

| 종류 | 의미 | 해당 데이터셋 |
|---|---|---|
| 데이터셋만 처음 봄 | 과제 유형은 held-in에 있다 | NoCaps, Flickr30K(캡션), VizWiz(QA), TextVQA(글자 QA), ScienceQA(지식 QA) |
| 과제 자체를 처음 봄 | 과제 범주 전체를 뺐다 | GQA, VSR, IconQA(시각 추론), MSVD-QA, MSRVTT-QA, iVQA(비디오 QA), Visual Dialog(대화형 QA), HatefulMemes(분류) |

이 논문의 평가 설계에서 가장 중요한 것은 과제 범주 4개를 통째로 뺐다는 점이다. 비디오 QA의 경우 모델은 학습 중에 시간 축이 있는 데이터를 한 번도 보지 않는다. 저자들은 평가 데이터가 다른 held-in 데이터셋의 학습 세트에 섞여 들어가지 않도록 데이터셋을 골랐다고 밝힌다.

"26개"를 셀 때 주의할 점이 있다. 부록 Table 4의 데이터셋 설명은 21행이다. Figure 2에서는 VQAv2, OKVQA, A-OKVQA를 질문 생성 과제로 한 번 더 세고, LLaVA-Instruct-150K를 세 부분(대화, 복잡한 추론, 상세 묘사)으로 나눠 센다. 그렇게 세야 held-in이 13개가 된다.

### 지시 템플릿

과제마다 자연어 지시 템플릿을 10~15개씩 손으로 만들었다. 학습할 때는 데이터셋마다 템플릿을 균일하게 뽑는다. 부록 Table 5에 실린 실제 템플릿 일부는 다음과 같다(`<Image>` 자리에 Q-Former 출력이 들어간다).

> 캡션: `<Image>A short image caption:` / `<Image>Briefly describe the content of the image.`
> VQA: `<Image>Given the image, answer the following question with no more than three words. {Question}`
> 질문 생성: `<Image>Given the image, generate a question whose answer is: {Answer}. Question:`

공개 데이터셋은 대부분 답이 짧다. 그래서 일부 템플릿에 "short", "briefly" 같은 단어를 넣었다. 지시가 짧은 답을 요구할 때만 짧게 답하도록 해서, 모델이 늘 짧게 답하는 쪽으로 과적합하는 것을 막으려는 장치이다. LLaVA-Instruct-150K는 원래 지시 형식이라 템플릿을 붙이지 않았다. 장면 속 글자가 중요한 데이터셋에는 OCR 토큰을 지시에 덧붙인다.

평가용 지시도 부록 E에 있다. 예를 들어 HatefulMemes는 `<Image> This is an image with: "{}" written on it. Is it hateful? Answer:`, VSR은 `<Image> Based on the image, is this statement true or false? "{}" Answer:`이다.

## 3. 방법: BLIP-2의 Q-Former에 지시를 읽힌다

전체 흐름은 다음과 같다.

1. 얼린 이미지 인코더(ViT-g/14)가 이미지 임베딩을 만든다.
2. Q-Former가 학습 가능한 query 임베딩 $$K$$개와 **지시 문장 토큰**을 함께 받는다. query는 self-attention에서 지시와 섞이고, cross-attention으로 이미지 임베딩을 읽는다.
3. query 출력 $$K$$개를 FC 층으로 LLM 입력 차원에 맞춰 soft visual prompt로 만든다.
4. 얼린 LLM이 soft prompt와 지시 문장을 함께 받아 답을 생성한다. 손실은 표준 language modeling loss이다.

![InstructBLIP 구조](/assets/img/posts/instructblip/fig3.webp)
_Figure 3. InstructBLIP 구조이다. Q-Former는 얼린 이미지 인코더의 출력에서 지시에 맞춘 시각 특징을 뽑아 얼린 LLM에 soft prompt로 넣는다. 오른쪽은 Q-Former 내부로, query와 지시가 self-attention을 공유하고 query만 cross-attention으로 이미지 임베딩을 본다. (출처: Dai et al., 2023)_

학습하는 것은 Q-Former(와 FC 층)뿐이다. 이미지 인코더와 LLM은 얼린 채 둔다. 출발점은 BLIP-2가 두 단계로 사전학습한 체크포인트이다. BLIP-2에는 Vicuna용 체크포인트가 없어서 저자들이 BLIP-2와 같은 절차로 Vicuna용 사전학습을 따로 했다.

### Instruction-aware 시각 특징 추출

BLIP-2에서 LLM에 들어가는 시각 특징은 이미지만의 함수이다. InstructBLIP은 이를 이미지와 지시의 함수로 바꾼다. Q-Former 안의 표기를 단순화해 쓰면 다음과 같다.

$$
\text{BLIP-2: } Z = \text{QFormer}(Q,\; E_{\text{img}}) \qquad \text{InstructBLIP: } Z = \text{QFormer}(Q,\; T_{\text{inst}},\; E_{\text{img}})
$$

$$Q$$는 학습 가능한 query, $$T_{\text{inst}}$$는 지시 문장 토큰, $$E_{\text{img}}$$는 얼린 이미지 인코더 출력이다. 지시는 Q-Former의 self-attention 층에서 query와 상호작용한다. cross-attention은 query 쪽에만 있으므로 지시 토큰이 이미지를 직접 보지는 않는다. 그 대신 query가 지시를 참고한 상태로 이미지에서 무엇을 꺼낼지 정한다. 출력 $$Z$$의 개수는 여전히 query 수 $$K$$와 같아서, LLM이 받는 시각 토큰 수는 늘지 않는다. BLIP-2는 $$K = 32$$를 썼고, 이 논문은 $$K$$ 값을 따로 적지 않았다.

BLIP-2와 다른 점을 표로 정리했다.

| 항목 | BLIP-2 | InstructBLIP |
|---|---|---|
| Q-Former 입력 | query, 이미지 임베딩 | query, **지시 문장**, 이미지 임베딩 |
| 지시가 들어가는 곳 | LLM 입력(soft visual prompt 뒤 텍스트)만 | Q-Former와 LLM 둘 다 |
| Q-Former 학습 데이터 | 이미지-캡션 쌍(129M 이미지) | 사전학습 체크포인트에서 시작해 지시 형식 데이터 13개로 추가 학습 |
| 학습하는 부분 | Q-Former (인코더·LLM 얼림) | 같음 |
| LLM | OPT, FlanT5 | FlanT5-XL(3B), FlanT5-XXL(11B), Vicuna-7B, Vicuna-13B |

BLIP-2의 사전학습 데이터 규모(129M 이미지)는 [BLIP-2 글]({% post_url 2026-08-28-blip-2 %})의 내용이다. Figure 3의 예시 지시는 "Choose the correct option to the following question: which picture shows the pizza inside the over? Options: (a) left one (b) right one."이다. 이처럼 같은 이미지라도 지시에 따라 봐야 할 곳이 달라지는 과제에서 차이가 나리라는 것이 설계의 직관이다.

### 균형 데이터 샘플링

held-in 데이터셋은 크기 차이가 크다. 부록 Table 4 기준으로 Web CapFilt는 14M 쌍, OCR-VQA 학습 세트는 800K인데 OKVQA 학습 세트는 9K이다. 논문은 이를 그냥 섞으면 작은 데이터셋에는 과적합하고 큰 데이터셋에는 덜 학습된다고 본다. 그래서 데이터셋 $$d$$에서 샘플을 뽑을 확률을 크기의 제곱근에 비례하게 둔다.

$$
p_d = \frac{\sqrt{S_d}}{\sum_{i=1}^{D} \sqrt{S_i}}
$$

$$S_d$$는 데이터셋 $$d$$의 학습 샘플 수, $$D$$는 데이터셋 수이다. 여기에 손으로 조정을 더했다. 객관식인 A-OKVQA의 가중치는 낮추고 개방형 생성을 요구하는 OKVQA의 가중치는 높였다. 조정 폭은 논문에 나오지 않는다.

제곱근 규칙이 무엇을 바꾸는지는 숫자로 보면 분명하다. 아래 코드는 크기가 10배씩 다른 가상 데이터셋 4개에서 논문의 3B 모델 설정(최대 60K 스텝, 배치 192)만큼 샘플을 뽑았을 때 데이터셋마다 몇 바퀴(epoch)를 도는지 센다.

```python
import numpy as np
np.set_printoptions(suppress=True)

rng = np.random.default_rng(0)
sizes = np.array([2_000, 20_000, 200_000, 2_000_000])   # 크기가 10배씩 다른 가상 데이터셋 4개
draws = 60_000 * 192                                     # 논문 설정: 최대 60K 스텝 × 배치 192(3B 모델)

rules = {
    "uniform(데이터셋마다 같은 확률)": np.ones_like(sizes, dtype=float),
    "proportional(크기 비례, 그냥 섞기)": sizes.astype(float),
    "sqrt(크기의 제곱근 비례)": np.sqrt(sizes),
}
for name, w in rules.items():
    p = w / w.sum()
    counts = rng.multinomial(draws, p)                   # 실제로 뽑아 본 횟수
    epochs = counts / sizes                              # 각 데이터셋을 몇 바퀴 도는가
    print(f"{name}")
    print("  p      :", np.round(p, 4))
    print("  epochs :", np.round(epochs, 2), f" 최대/최소 = {epochs.max() / epochs.min():.0f}배")
```

```text
uniform(데이터셋마다 같은 확률)
  p      : [0.25 0.25 0.25 0.25]
  epochs : [1440.92  143.97   14.4     1.44]  최대/최소 = 1001배
proportional(크기 비례, 그냥 섞기)
  p      : [0.0009 0.009  0.09   0.9001]
  epochs : [5.16 5.17 5.18 5.18]  최대/최소 = 1배
sqrt(크기의 제곱근 비례)
  p      : [0.0218 0.0691 0.2184 0.6907]
  epochs : [126.23  39.78  12.58   3.98]  최대/최소 = 32배
```

데이터셋마다 같은 확률로 뽑으면 가장 작은 데이터셋을 1,440바퀴 넘게 도는 동안 가장 큰 데이터셋은 1.44바퀴에 그친다. 크기에 비례해 섞으면 바퀴 수는 같아지지만, 가장 작은 데이터셋은 전체 샘플의 0.09%만 차지해 학습 신호가 거의 없다. 제곱근 규칙은 그 사이에 있다. 바퀴 수 차이를 1001배에서 32배로 줄이면서도 작은 데이터셋에 2%가 넘는 몫을 준다. 크기가 100배 차이 나도 확률은 10배만 차이 난다. 다만 이 코드는 바퀴 수만 보여 준다. "작은 데이터셋에 과적합한다"는 것은 바퀴 수가 많을 때 생길 수 있는 현상이고, 실제로 어느 정도에서 과적합이 일어나는지는 데이터와 과제에 달려 있다. 논문이 직접 보인 근거는 4장 Table 2의 ablation이다. 논문의 "mixing them uniformly"가 위의 uniform인지 proportional인지도 본문만으로는 분명하지 않다. 논문이 서술한 증상(작은 데이터셋 과적합, 큰 데이터셋 과소적합)은 uniform 쪽에 들어맞는다.

### 추론 방식

평가 때는 데이터셋에 따라 두 방식을 쓴다.

- **직접 생성**: 캡션, 개방형 VQA 등 대부분의 데이터셋에 쓴다. 생성한 답을 정답과 비교한다.
- **vocabulary ranking**: ScienceQA, IconQA, A-OKVQA(객관식), HatefulMemes, Visual Dialog, MSVD-QA, MSRVTT-QA에 쓴다. 생성 어휘를 후보 목록으로 제한하고 후보마다 log-likelihood를 계산해 가장 높은 것을 고른다. 이진 분류는 긍정에 "yes"와 "true", 부정에 "no"와 "false"처럼 표현을 넓혀 쓴다.

비디오는 프레임 4장을 균일하게 뽑아 한 장씩 이미지 인코더와 Q-Former에 넣고, 나온 시각 특징을 이어 붙여 LLM에 넣는다. 시간 축을 다루는 전용 모듈은 없다.

### 구현 디테일

| 항목 | 값 |
|---|---|
| 이미지 인코더 | EVA의 ViT-g/14 (얼림) |
| LLM | FlanT5-XL(3B), FlanT5-XXL(11B), Vicuna-7B, Vicuna-13B (얼림) |
| 학습 파라미터 | Q-Former만 |
| 학습 길이 | 최대 60K 스텝, 3K 스텝마다 검증. 모델마다 체크포인트 하나를 골라 모든 데이터셋 평가에 씀 |
| 배치 | 192(3B), 128(7B), 64(11B·13B) |
| 옵티마이저 | AdamW, $$\beta_1 = 0.9$$, $$\beta_2 = 0.999$$, weight decay 0.05 |
| 학습률 | 처음 1,000 스텝 동안 $$10^{-8}$$ → $$10^{-5}$$ 선형 warmup, 이후 최소 0까지 cosine decay |
| 계산 | A100(40G) 16장, 1.5일 이내 |
| 라이브러리 | LAVIS |

## 4. 평가 1: held-out 13개 zero-shot

### 설정

held-out 13개 데이터셋에서 InstructBLIP 네 모델을 BLIP-2와 [Flamingo]({% post_url 2026-08-22-flamingo %})와 비교한다. 지표는 NoCaps·Flickr30K는 CIDEr, iVQA는 iVQA accuracy, HatefulMemes는 AUC, Visual Dialog는 MRR(Mean Reciprocal Rank), 나머지는 top-1 정확도(%)이다. Visual Dialog에서는 NDCG 대신 MRR을 골랐다. 논문은 NDCG가 일반적이고 애매한 답을 선호하는 반면 MRR은 확신 있는 답을 선호해 zero-shot 상황에 더 맞기 때문이라고 설명한다. BLIP-2의 Vicuna 두 모델은 저자들이 이번에 새로 사전학습했다.

### 결과

논문 Table 1 전체이다. 각 열의 최고 값을 굵게 표시했다(논문 원표는 InstructBLIP 행 안에서만 굵게 표시한다).

| 모델 | NoCaps | Flickr30K | GQA | VSR | IconQA | TextVQA | Visdial | HM | VizWiz | SciQA | MSVD | MSRVTT | iVQA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Flamingo-3B | - | 60.6 | - | - | - | 30.1 | - | 53.7 | 28.9 | - | 27.5 | 11.0 | 32.7 |
| Flamingo-9B | - | 61.5 | - | - | - | 31.8 | - | 57.0 | 28.8 | - | 30.2 | 13.7 | 35.2 |
| Flamingo-80B | - | 67.2 | - | - | - | 35.0 | - | 46.4 | 31.6 | - | 35.6 | 17.4 | 40.7 |
| BLIP-2 (FlanT5XL) | 104.5 | 76.1 | 44.0 | 60.5 | 45.5 | 43.1 | 45.7 | 53.0 | 29.8 | 54.9 | 33.7 | 16.2 | 40.4 |
| BLIP-2 (FlanT5XXL) | 98.4 | 73.7 | 44.6 | **68.2** | 45.4 | 44.1 | 46.9 | 52.0 | 29.4 | 64.5 | 34.4 | 17.4 | 45.8 |
| BLIP-2 (Vicuna-7B) | 107.5 | 74.9 | 38.6 | 50.0 | 39.7 | 40.1 | 44.9 | 50.6 | 25.3 | 53.8 | 18.3 | 9.2 | 27.5 |
| BLIP-2 (Vicuna-13B) | 103.9 | 71.6 | 41.0 | 50.9 | 40.6 | 42.5 | 45.1 | 53.7 | 19.6 | 61.0 | 20.3 | 10.3 | 23.5 |
| InstructBLIP (FlanT5XL) | 119.9 | **84.5** | 48.4 | 64.8 | 50.0 | 46.6 | 46.6 | 56.6 | 32.7 | 70.4 | 43.4 | 25.0 | 53.1 |
| InstructBLIP (FlanT5XXL) | 120.0 | 83.5 | 47.9 | 65.6 | **51.2** | 46.6 | **48.5** | 54.1 | 30.9 | **70.6** | **44.3** | **25.6** | **53.8** |
| InstructBLIP (Vicuna-7B) | **123.1** | 82.4 | 49.2 | 54.3 | 43.1 | 50.1 | 45.2 | **59.6** | **34.5** | 60.5 | 41.8 | 22.1 | 52.2 |
| InstructBLIP (Vicuna-13B) | 121.9 | 82.8 | **49.5** | 52.1 | 44.8 | **50.7** | 45.4 | 57.5 | 33.4 | 63.1 | 41.2 | 24.8 | 51.0 |

같은 LLM끼리 비교하면 지시 학습의 효과가 분명하다. FlanT5XL 기준으로 ScienceQA는 54.9에서 70.4로, MSVD-QA는 33.7에서 43.4로, iVQA는 40.4에서 53.1로 오른다. Vicuna 쪽은 BLIP-2 단계의 비디오 QA 점수가 특히 낮다(Vicuna-7B MSRVTT 9.2, iVQA 27.5). InstructBLIP에서는 각각 22.1, 52.2가 된다. 논문은 FlanT5XL 쌍의 평균 상대 향상을 15.0%로 보고한다.

과제 자체를 처음 보는 비디오 QA에서 이득이 크다. MSRVTT-QA의 이전 최고는 Flamingo-80B와 BLIP-2 FlanT5XXL의 17.4이다. InstructBLIP FlanT5XXL은 25.6이고, 논문이 말하는 "최대 47.1% 상대 향상"이 여기서 나온다. 학습 중에 비디오를 한 번도 보지 않았고 프레임 4장을 이어 붙였을 뿐이라는 점을 생각하면, 이 향상은 시간 추론 능력보다는 프레임별 QA 능력이 좋아진 결과로 읽는 편이 맞아 보인다.

가장 작은 InstructBLIP FlanT5XL(전체 약 4B)은 Flamingo-80B보다 Flickr30K(84.5 대 67.2), TextVQA(46.6 대 35.0), HatefulMemes(56.6 대 46.4), VizWiz(32.7 대 31.6), MSVD-QA(43.4 대 35.6), MSRVTT-QA(25.0 대 17.4), iVQA(53.1 대 40.7)에서 모두 높다. 논문은 평균 상대 향상을 24.8%로 보고한다.

FlanT5와 Vicuna의 강점도 갈린다. VSR, IconQA, ScienceQA처럼 정해진 선택지 중에 고르는 과제는 FlanT5 쪽이 높고(ScienceQA 70.6 대 63.1), NoCaps 캡션과 TextVQA처럼 생성하는 과제는 Vicuna 쪽이 높다(NoCaps 123.1 대 120.0). 논문은 이를 두 LLM의 원래 지시 데이터 차이로 설명한다. FlanT5는 객관식 QA와 분류가 많은 NLP 벤치마크로 fine-tuning됐고, Vicuna는 개방형 지시 따르기 데이터로 fine-tuning됐다.

**비판적으로 읽기.** 초록은 "13개 held-out 데이터셋 모두에서" SOTA라고 쓰고, 본문은 InstructBLIP이 모든 LLM에서 BLIP-2를 "consistently" 넘는다고 쓴다. 그런데 VSR 열에서는 BLIP-2 FlanT5XXL이 68.2로 가장 높고, InstructBLIP 최고(FlanT5XXL, 65.6)는 2.6%p 낮다. 같은 FlanT5XXL끼리 비교해도 지시 학습 뒤에 점수가 내려갔다. 원표는 굵은 글씨를 InstructBLIP 행 안에서만 매겨서 이 예외가 눈에 잘 띄지 않는다. 또 Flamingo-80B와 겹치는 데이터셋을 본문은 "six shared evaluation datasets"라고 쓰지만, Table 1에서 Flamingo-80B 값이 있는 열은 7개이다. 15.0%와 24.8%의 계산 방식(평균에 넣은 데이터셋, 평균 방식)은 논문에 나오지 않는다. Table 1 값으로 단순 평균을 내면 두 숫자가 그대로 나오지 않는다. 마지막으로 모델마다 체크포인트 하나를 골라 모든 데이터셋을 평가했다고 하지만, 그 체크포인트를 무엇으로 골랐는지(held-in 검증 성능인지)는 적혀 있지 않다. held-out 성능을 보고 골랐다면 zero-shot이라는 전제가 약해진다.

## 5. 평가 2: 무엇이 효과를 냈는가

### 두 기법의 ablation

instruction-aware 특징 추출과 균형 샘플링을 하나씩 뺀 결과이다(논문 Table 2). held-in 평균은 COCO Caption, OKVQA, A-OKVQA, TextCaps 네 데이터셋의 평균이고, held-out으로는 과제가 다른 다섯 데이터셋을 골랐다.

| 모델 | Held-in 평균 | GQA | ScienceQA | IconQA | VizWiz | iVQA |
|---|---|---|---|---|---|---|
| InstructBLIP (FlanT5XL) | **94.1** | **48.4** | **70.4** | **50.0** | **32.7** | **53.1** |
| − instruction-aware 특징 | 89.8 | 45.9 (−2.5) | 63.4 (−7.0) | 45.8 (−4.2) | 25.1 (−7.6) | 47.5 (−5.6) |
| − 데이터 균형 | 92.6 | 46.8 (−1.6) | 66.0 (−4.4) | 49.9 (−0.1) | 31.8 (−0.9) | 51.1 (−2.0) |
| InstructBLIP (Vicuna-7B) | **100.8** | **49.2** | **60.5** | 43.1 | **34.5** | **52.2** |
| − instruction-aware 특징 | 98.9 | 48.2 (−1.0) | 55.2 (−5.3) | 41.2 (−1.9) | 32.4 (−2.1) | 36.8 (−15.4) |
| − 데이터 균형 | 98.8 | 47.8 (−1.4) | 59.4 (−1.1) | **43.5 (+0.4)** | 32.3 (−2.2) | 50.3 (−1.9) |

지시를 Q-Former에서 빼면 모든 칸이 내려간다. 낙폭이 큰 곳은 FlanT5XL의 VizWiz(−7.6), ScienceQA(−7.0)와 Vicuna-7B의 iVQA(−15.4)이다. 논문은 ScienceQA 같은 공간 추론과 iVQA 같은 시간 추론에서, Q-Former에 들어간 지시가 시각 특징을 정보 있는 영역으로 이끌기 때문이라고 해석한다. held-in 평균도 FlanT5XL에서 4.3 떨어지므로, 이 장치는 처음 보는 과제뿐 아니라 학습한 과제에도 효과가 있다.

데이터 균형을 빼면 낙폭은 더 작다(FlanT5XL ScienceQA −4.4를 빼면 모두 2.2 이하). 논문은 균형 샘플링이 없으면 데이터셋마다 최고 성능에 이르는 스텝이 크게 달라져 학습이 불안정해진다고 설명한다. 체크포인트 하나로 모든 데이터셋을 평가하는 설정에서는 이 시점을 맞추는 일이 특히 중요하다. 다만 Vicuna-7B의 IconQA는 균형 샘플링을 빼자 오히려 0.4 올랐다. 본문은 "전반적으로 개선"이라고만 쓰고 이 예외는 언급하지 않는다. 두 ablation 모두 시드 반복이나 분산이 없어서 1점 안쪽 차이는 잡음일 수 있다.

### Instruction tuning인가, multitask learning인가

지시 학습의 효과가 지시 형식에서 오는지, 아니면 여러 데이터셋을 함께 학습한 데서 오는지 가르는 실험이다. 모두 BLIP-2 FlanT5XL에서 출발해 같은 학습 설정을 쓴다. multitask 쪽은 두 가지이다.

- **plain input**: 지시 없이 원래 입출력 형식으로 학습한다. 평가 때는 지시를 준다. 단, 캡션은 이미지만 줄 때 점수가 더 좋아서 예외로 둔다.
- **dataset name**: 입력 앞에 `[Task:Dataset]` 식별자를 붙여 학습한다. VQAv2라면 `[Visual question answering:VQAv2]`이다. 평가 때는 지시를 주는 경우와 식별자를 주는 경우를 모두 본다. held-out 데이터셋은 이름을 본 적이 없으므로 과제 이름만 쓴다.

![instruction tuning과 multitask 학습 비교](/assets/img/posts/instructblip/fig4.webp)
_Figure 4. BLIP-2 FlanT5XL에서 출발한 instruction tuning과 multitask 학습의 비교이다. held-in은 모든 held-in 데이터셋 평균, held-out은 GQA, TextVQA, VSR, HatefulMemes, IconQA, ScienceQA, iVQA, VizWiz 8개의 평균이다. (출처: Dai et al., 2023)_

| 설정 | Held-out 평균 | Held-in 평균 |
|---|---|---|
| BLIP-2 zero-shot | 46.1 | 67.8 |
| multitask: plain input으로 학습, 지시로 평가 | 46.3 | 92.5 |
| multitask: dataset name으로 학습, 지시로 평가 | 45.5 | 89.0 |
| multitask: dataset name으로 학습, dataset name으로 평가 | 46.8 | 93.7 |
| InstructBLIP | **52.9** | **93.8** |

held-in에서는 multitask와 instruction tuning이 거의 같다(93.7 대 93.8). 학습한 데이터라면 입력 형식이 무엇이든 잘 맞춘다는 뜻이다. held-out에서는 갈린다. multitask 세 설정은 45.5~46.8로 학습 전 BLIP-2(46.1)와 사실상 같고, InstructBLIP만 52.9로 올라간다. 처음 보는 과제로 일반화하는 힘은 데이터를 많이 섞은 데서가 아니라 지시 형식에서 나온다는 것이 논문의 결론이다. 1장에서 본 "지시 없는 multitask는 일반화하지 못한다"는 주장의 근거가 이 그림이다. 논문 본문 1장은 이 결과를 "Table 4"로 가리키는데 실제로는 Figure 4이다.

이 비교에서 InstructBLIP 쪽에는 instruction-aware Q-Former와 지시 형식이 함께 들어 있다. multitask 쪽 Q-Former에도 식별자나 지시가 들어갔는지는 본문에서 분명하지 않다. 두 효과가 섞여 있을 수 있다. 또 held-out 평균에 들어간 8개를 Table 1의 같은 모델 값으로 평균 내 보면 그림의 52.9, 46.1과 소수 첫째 자리에서 조금 어긋난다. 그림이 Table 1과 다른 실행에서 나왔을 가능성이 있다.

### 다운스트림 fine-tuning의 출발점으로

InstructBLIP을 개별 데이터셋에 fine-tuning한 결과이다(논문 Table 3). Flamingo나 BLIP-2는 fine-tuning 때 입력 해상도를 올리고 이미지 인코더까지 학습했다. InstructBLIP은 224×224 해상도를 유지하고 이미지 인코더를 얼린 채 fine-tuning한다. 그래서 학습 파라미터가 1.2B에서 188M으로 줄어든다.

| 모델 | ScienceQA IMG | OCR-VQA | OKVQA | A-OKVQA DA val | DA test | MC val | MC test |
|---|---|---|---|---|---|---|---|
| 이전 최고 | 89.0 (LLaVA) | 70.3 (GIT) | **66.1** (PaLM-E 562B) | 56.3 | 61.6 | 73.2 | 73.6 |
| BLIP-2 (FlanT5XXL) | 89.5 | 72.7 | 54.7 | 57.6 | 53.7 | 80.2 | 76.2 |
| InstructBLIP (FlanT5XXL) | **90.7** | **73.3** | 55.5 | 57.1 | 54.8 | **81.0** | **76.7** |
| BLIP-2 (Vicuna-7B) | 77.3 | 69.1 | 59.3 | 60.0 | 58.7 | 72.1 | 69.0 |
| InstructBLIP (Vicuna-7B) | 79.5 | 72.8 | 62.1 | **64.0** | **62.1** | 75.7 | 73.4 |

ScienceQA IMG 90.7, OCR-VQA 73.3, A-OKVQA(직접 답 test 62.1, 객관식 test 76.7)에서 이전 최고를 넘었다. OKVQA에서는 InstructBLIP 최고 62.1이 PaLM-E-562B의 66.1에 못 미친다. [PaLM-E 글]({% post_url 2026-08-26-palm-e %})에서 본 대로 이 66.1은 562B 모델이 과제별 fine-tuning 없이 낸 값이다. 여기서도 FlanT5는 객관식(MC test 76.7 대 73.4), Vicuna는 직접 답(DA test 62.1 대 54.8)과 OKVQA에서 앞선다.

본문은 InstructBLIP이 BLIP-2보다 "모든 데이터셋에서" fine-tuning 성능이 좋다고 쓴다. 그런데 FlanT5XXL의 A-OKVQA 직접 답 val은 BLIP-2 57.6, InstructBLIP 57.1로 순서가 뒤집힌다. 나머지 13칸에서는 InstructBLIP이 높다. 이 비교에서 BLIP-2 쪽도 같은 224×224·얼린 인코더 설정으로 fine-tuning했는지는 본문에서 분명하지 않다.

### 정성 비교와 실패 유형

논문의 정성 예시는 InstructBLIP Vicuna 모델로 만들었다. Figure 1은 재난 현장 사진에서 야자수를 근거로 허리케인을 추론하는 답, "진주 귀걸이를 한 소녀"를 페르메이르의 1665년 작품으로 소개하는 답, 재료 사진에서 샐러드 조리 순서까지 이어지는 여러 턴 대화를 보여 준다.

![InstructBLIP 정성 예시](/assets/img/posts/instructblip/fig1.webp)
_Figure 1. InstructBLIP Vicuna 모델이 생성한 예시이다. 복잡한 장면 이해와 추론, 지식에 기반한 그림 설명, 여러 턴의 시각 대화를 보여 준다. (출처: Dai et al., 2023)_

부록 B는 같은 시기 모델인 GPT-4, [LLaVA]({% post_url 2026-09-01-llava %}), MiniGPT-4와 답을 나란히 놓는다. 노란 택시 뒤에서 다림질하는 사진에 "What is unusual about this image?"라고 물으면, LLaVA는 택시를 "minivan or van"으로 잘못 보고 MiniGPT-4는 다림질 자체를 언급하지 않는다. InstructBLIP은 노란 택시와 다림질을 맞게 짚고 위험하다는 판단까지 붙인다.

![택시 다림질 사진에 대한 모델별 답](/assets/img/posts/instructblip/fig5.webp)
_Figure 5. 택시 뒤쪽 다림질 사진에 대한 InstructBLIP, GPT-4, LLaVA, MiniGPT-4의 답이다. GPT-4와 LLaVA 답은 각 논문에서, MiniGPT-4 답은 공식 데모에서 가져왔다. (출처: Dai et al., 2023)_

이 예시의 InstructBLIP 답도 매끄럽지만은 않다. "driving down a bus city street"처럼 어색한 구절이 있고, 사람이 "standing on top of the car's trunk"라는 세부는 사진만으로 확인하기 어렵다. 논문 캡션은 InstructBLIP 답이 LLaVA보다 "more visually-grounded"하다고 쓰지만, 답이 길어질수록 검증하기 어려운 세부도 함께 늘어난다. 부록 A도 InstructBLIP이 얼린 LLM의 환각과 편향을 물려받는다고 밝히고, 응용 전에 안전성과 공정성을 따로 평가하라고 권한다.

논문은 긴 답이 늘 좋은 것은 아니라고도 주장한다. 모나리자를 보여 주고 "Do you know who drew this painting?"라고 물으면 InstructBLIP은 "Leonardo da Vinci."라고만 답하고, LLaVA와 MiniGPT-4는 루브르 박물관 이야기까지 이어 간다.

![모나리자 질문에 대한 답 길이 비교](/assets/img/posts/instructblip/fig6.webp)
_Figure 6. 긴 답이 늘 바람직하지는 않다는 예시이다. InstructBLIP은 질문 의도에 맞춰 답 길이를 줄이고, 다른 모델은 관련이 적은 문장을 덧붙인다. (출처: Dai et al., 2023)_

이 정성 비교는 고른 예시 몇 개이고, 비교 대상의 답은 각 논문이나 데모에서 가져온 것이라 조건이 같지 않다. 사람 평가나 정량 지표는 없다. 짧게 답하는 경향은 학습 데이터 대부분이 답이 짧은 공개 데이터셋이라는 점과도 맞물려 있다. 그래서 "의도에 맞춰 길이를 조절한다"는 해석과 "짧게 답하는 쪽으로 기울었다"는 해석을 이 예시만으로 가르기는 어렵다.

## 6. 해석: 남긴 것과 숙제

**남긴 것 1: held-in/held-out 분리라는 평가 틀.** 지시 학습의 효과를 "학습에 쓰지 않은 데이터셋과 과제"에서 재야 한다는 원칙을 비전-언어 쪽에 체계적으로 가져왔다. 과제 범주 4개를 통째로 빼고, 같은 학습 설정으로 multitask와 비교한 Figure 4는 "지시 형식이 일반화를 만든다"는 주장을 숫자로 뒷받침한다. held-in 평균은 93.7 대 93.8로 같은데 held-out은 46.8 대 52.9로 갈린다는 대비가 이 논문에서 가장 설득력 있는 결과이다. 이후의 [LLaVA-1.5]({% post_url 2026-09-07-llava-1-5 %})도 학술 VQA 데이터를 답 형식을 정하는 지시와 함께 학습 데이터에 섞는다.

**남긴 것 2: 연결부가 지시를 읽는 구조.** [BLIP-2]({% post_url 2026-08-28-blip-2 %})는 LLM이 볼 시각 토큰 수를 32개로 묶어 두고, 그 안에 무엇을 담을지는 이미지만 보고 정했다. InstructBLIP은 토큰 수는 그대로 두고, 무엇을 담을지를 지시에 따라 바꾼다. Table 2에서 이 장치를 빼면 iVQA가 15.4 떨어진다. 시각 토큰 예산이 작을수록 "무엇을 담을지"를 질문에 맞추는 것이 중요하다는 신호로 읽힌다. 반대로 패치 특징을 모두 LLM에 넘기는 구조(LLaVA 계열, [OpenVLA]({% post_url 2025-12-25-openvla %})가 쓰는 [Prismatic]({% post_url 2026-09-19-prismatic-vlms %}))에서는 이 선택을 LLM의 attention이 대신 한다.

**숙제 1: zero-shot의 경계가 생각보다 흐리다.** held-out 데이터셋 가운데 NoCaps와 Flickr30K는 캡션, VizWiz는 VQA, TextVQA는 글자 QA로 과제 유형이 이미 held-in에 있다. 또 Q-Former 출발점인 BLIP-2 사전학습은 129M 이미지를 썼고, LLM인 FlanT5는 많은 NLP 벤치마크로 지시 학습된 모델이다. 체크포인트 선택 기준도 적혀 있지 않다. "unseen"의 범위를 어디까지로 볼지에 따라 결과의 무게가 달라진다.

**숙제 2: 논문 안 숫자의 불일치.** VSR에서 BLIP-2(68.2)가 InstructBLIP(65.6)보다 높은데도 "모든 held-out 데이터셋에서 SOTA"라고 쓴다. Flamingo-80B와 겹치는 데이터셋은 7개인데 "six"라고 쓰고, 15.0%·24.8%의 계산 방식은 없다. Table 3의 "모든 데이터셋에서 BLIP-2보다 좋다"도 A-OKVQA 직접 답 val에서는 맞지 않는다. 본문의 그림·표 참조도 두 곳이 틀렸다("Table 4"는 Figure 4, 부록의 "Figure 2"는 Figure 6). 큰 결론을 뒤집는 오류는 아니지만, 요약 문장만 인용하면 과장이 된다. 여기서 본 것은 arXiv v2이고, NeurIPS 최종본에서 고쳐졌는지는 확인하지 않았다.

**숙제 3: 짧은 답에 맞춘 데이터와 평가.** held-in 13개 중 LLaVA-Instruct-150K의 세 부분을 빼면 대부분 답이 짧은 공개 데이터셋이다. 평가 지표도 정확도, CIDEr처럼 짧은 정답과 비교하는 방식이다. 긴 대화와 자유 서술 능력은 Figure 1, 5, 6의 고른 예시로만 보였고, 택시 예시에서처럼 긴 답에는 근거 없는 세부가 섞인다. 긴 답의 사실성과 환각은 이 논문의 평가로는 잴 수 없다.

## 7. 정리

| 항목 | 내용 |
|---|---|
| 핵심 아이디어 | BLIP-2를 출발점으로 Q-Former만 지시 형식 데이터로 다시 학습하고, 지시를 Q-Former에도 넣는다 |
| 데이터·평가 | 11개 과제 범주 26개 데이터셋, held-in 13개로 학습, held-out 13개로 zero-shot(과제 범주 4개는 통째로 제외) |
| instruction-aware Q-Former | 지시 토큰이 self-attention에서 query와 섞인다. 빼면 FlanT5XL ScienceQA −7.0, Vicuna-7B iVQA −15.4 |
| 균형 샘플링 | 데이터셋 크기의 제곱근에 비례해 샘플링, A-OKVQA는 낮추고 OKVQA는 높이는 수동 조정 |
| 학습 | 이미지 인코더(ViT-g/14)와 LLM은 얼림, 최대 60K 스텝, A100 16장으로 1.5일 이내 |
| zero-shot 결과 | FlanT5XL이 Flamingo-80B보다 공유 데이터셋 모두에서 높고, MSRVTT-QA 25.6(이전 최고 17.4). VSR만 BLIP-2 FlanT5XXL(68.2)이 더 높음 |
| 지시 vs multitask | held-in은 93.8 대 93.7로 같고, held-out은 52.9 대 46.8 |
| 한계 | 짧은 답 위주 데이터, 정성 비교의 선별성, 체크포인트 선택 기준 미기재, 본문 요약과 표의 불일치 |

## References

- Dai et al., "InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning," NeurIPS 2023. [arXiv:2305.06500](https://arxiv.org/abs/2305.06500)
- Li et al., "BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models," ICML 2023. [arXiv:2301.12597](https://arxiv.org/abs/2301.12597)
- Alayrac et al., "Flamingo: a Visual Language Model for Few-Shot Learning," NeurIPS 2022. [arXiv:2204.14198](https://arxiv.org/abs/2204.14198)
- Driess et al., "PaLM-E: An Embodied Multimodal Language Model," arXiv 2023. [arXiv:2303.03378](https://arxiv.org/abs/2303.03378)
- Liu et al., "Visual Instruction Tuning," NeurIPS 2023. [arXiv:2304.08485](https://arxiv.org/abs/2304.08485)
- Zhu et al., "MiniGPT-4: Enhancing Vision-Language Understanding with Advanced Large Language Models," arXiv 2023. [arXiv:2304.10592](https://arxiv.org/abs/2304.10592)
- OpenAI, "GPT-4 Technical Report," arXiv 2023. [arXiv:2303.08774](https://arxiv.org/abs/2303.08774)
- Wei et al., "Finetuned Language Models Are Zero-Shot Learners," ICLR 2022. [arXiv:2109.01652](https://arxiv.org/abs/2109.01652)
- Chung et al., "Scaling Instruction-Finetuned Language Models," arXiv 2022. [arXiv:2210.11416](https://arxiv.org/abs/2210.11416)
- Fang et al., "EVA: Exploring the Limits of Masked Visual Representation Learning at Scale," arXiv 2022. [arXiv:2211.07636](https://arxiv.org/abs/2211.07636)
- Liu et al., "Improved Baselines with Visual Instruction Tuning," CVPR 2024. [arXiv:2310.03744](https://arxiv.org/abs/2310.03744)
- Murahari et al., "Large-scale Pretraining for Visual Dialog: A Simple State-of-the-Art Baseline," ECCV 2020.
