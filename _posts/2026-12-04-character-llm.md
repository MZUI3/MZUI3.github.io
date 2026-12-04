---
title: "[LLM] Character-LLM(A Trainable Agent for Role-Playing): 위키백과로 지어낸 기억을 학습해 베토벤이 되는 7B 모델"
date: 2026-12-04 13:46:00 +0900
categories: [Transformer, LLM]
tags: [llm, character-llm, role-playing, llm-agent, experience-upload, protective-experience, supervised-fine-tuning, llama]
description: "Character-LLM: A Trainable Agent for Role-Playing(EMNLP 2023) 논문 리뷰. 위키백과 프로필에서 장면을 뽑고 대본 형식의 경험으로 완성해 LLaMA 7B를 인물마다 따로 학습하는 Experience Upload, 시대에 맞지 않는 지식을 잊게 하는 protective experience, 학습 설정과 5개 차원 인터뷰 평가를 정리하고, 게임 NPC의 캐릭터 일관성 관점에서 프롬프트 방식 에이전트와 비교한다."
math: true
---

> - **논문**: Character-LLM: A Trainable Agent for Role-Playing
> - **저자**: Yunfan Shao, Linyang Li, Junqi Dai, Xipeng Qiu (Fudan University, Shanghai AI Laboratory)
> - **학회**: EMNLP 2023 · [arXiv:2310.10158](https://arxiv.org/abs/2310.10158) · [Code](https://github.com/choosewhatulike/trainable-agents)
{: .prompt-tip }

> [Generative Agents]({% post_url 2026-11-01-generative-agents %})는 한 문단의 인물 설명을 프롬프트에 넣고 ChatGPT가 그 사람처럼 하루를 살게 한다. 평범한 마을 주민이라면 이것으로 충분하다. 하지만 베토벤처럼 구체적인 삶을 산 사람을 흉내 내려면 한 문단으로는 모자라고, LLM이 원래 아는 현대 지식이 자꾸 새어 나온다. **Character-LLM**은 위키백과 프로필에서 LLM으로 "있었을 법한 장면"을 1~2천 개 만들어 내고, 이 경험으로 LLaMA 7B를 인물마다 따로 학습한다. 그렇게 만든 베토벤에게 파이썬으로 퀵소트를 짜 달라고 하면 "무슨 말인지 모르겠다"고 되묻는다. 같은 질문에 ChatGPT 베토벤은 "파이썬은 모르지만"이라고 하면서도 결국 정렬 알고리즘을 음악에 빗대어 설명한다.

## 1. 문제: 프롬프트 한 문단으로는 "살아 있는 사람"을 그릴 수 없다

LLM으로 사람을 흉내 내는 연구는 대부분 프롬프트 방식이다. Generative Agents는 기억·reflection·계획을 프롬프트로 엮어 마을 주민 25명을 움직였고, 게임 NPC나 사회 시뮬레이션도 비슷하게 인물 설명을 프롬프트에 넣는다. 논문은 이 방식이 그리는 것을 "사회에서 어떤 역할을 맡은 평범한 보통 사람"이라고 평가한다.

특정 인물을 연기하게 하면 세 가지 한계가 드러난다.

- **설명이 얇다.** 논문 표현으로는 "plain instruction is not sufficient to describe a living person"이다. 한 문단 설명에는 그 사람이 겪은 일, 그때의 감정, 주변 인물과의 관계가 들어가지 않는다.
- **답이 위키백과를 닮는다.** ChatGPT 베토벤에게 부모 이야기를 물으면 사실은 맞지만 위키백과 문장을 거의 그대로 옮긴다. Alpaca와 Vicuna는 "아버지는 나를 늘 격려해 주셨다"처럼 일반적인 아버지상을 지어낸다.
- **모르는 척을 못 한다.** 고대 로마 사람에게 파이썬 작성법을 물으면 당황해야 한다. 하지만 LLM은 방대한 세계 지식으로 학습되었기 때문에 그 지식을 그대로 꺼낸다. 논문은 이것을 **Character Hallucination**이라고 부른다.

논문의 답은 프롬프트 대신 학습이다. 사람이 겪은 일로 성격을 만들어 가듯, 모델에게 인물의 경험을 학습시킨다. 구성요소는 **Experience Reconstruction**(프로필 수집 → 장면 추출 → 경험 완성), 시대에 맞지 않는 지식을 잊게 하는 **Protective Experience**, 그리고 이 데이터로 인물별 모델을 만드는 **Experience Upload**이다.

## 2. 구조: 프로필에서 장면으로, 장면에서 대본으로

전체 흐름은 다음과 같다.

1. **프로필 수집**: 인물의 위키백과 페이지를 프로필로 쓴다.
2. **장면 추출**: 프로필의 한 덩어리(한 시기의 경험)를 주고, LLM에게 그 시기에 있었을 법한 장면을 위치와 짧은 배경으로 나열하게 한다.
3. **경험 완성**: 장면 하나를 인물들의 대사와 주인공의 생각이 오가는 대본으로 늘린다.
4. **Protective experience**: 시대에 맞지 않는 질문으로 주인공을 떠보는 장면을 따로 만든다.
5. **Experience Upload**: 3과 4를 합쳐 기반 모델을 인물마다 따로 fine-tuning한다.

![Character-LLM 구축 흐름](/assets/img/posts/character-llm/fig1.webp)
_Figure 1. Character-LLM 구축 흐름. 베토벤의 위키백과 프로필에서 "Neefe의 방에서 베토벤이 Christian Gottlob Neefe에게 배우기 시작한다" 같은 장면을 뽑고, 이를 대사와 생각이 섞인 경험으로 완성한다. 이 경험을 학습한 simulacrum은 21세기 사람과 커피숍에서 대화하면서 Neefe에게 피아노 협주곡 1번을 보여 준 기억을 꺼낸다. (출처: Shao et al., 2023)_

데이터 생성은 모두 gpt-3.5-turbo(temperature 0.7, top_p 0.95)가 맡고, 학습되는 것은 LLaMA 7B 하나이다. 데이터를 만드는 LLM과 연기하는 LLM이 다르다는 점이 Generative Agents와 가장 크게 다르다. Generative Agents에서 인물 정보는 매번 프롬프트로 들어가고 가중치에는 아무것도 남지 않는다. Character-LLM에서는 인물의 경험이 가중치에 들어가고, 추론 때 프롬프트에는 위치와 상황만 들어간다.

논문은 데이터 단위를 세 가지로 정의한다.

| 단위 | 정의 |
|---|---|
| Profile | 인물의 속성과 주요 사건을 어린 시절부터 말년까지 짧게 정리한 설명 모음 |
| Scene | 상호작용이 펼쳐지는 특정 장소. 시간·공간 배경과 등장인물을 담는다 |
| Interaction | 인물의 생각, 발화, 행동. 모두 평문으로 쓴다 |

### 장면 추출: 프로필 한 덩어리에서 장면 20개

사람의 경험은 굵직한 사건과 사소한 일이 섞인 채 긴 기간에 걸쳐 있다. 이것을 LLM에게 한 번에 재구성하게 하면 context window가 모자라고 hallucination이 생긴다. 그래서 논문은 단계를 나눈다. 먼저 프로필 중 한 시기를 설명하는 덩어리만 주고 장면 목록을 뽑는다. 이 단계에서는 세부 내용 없이 장면 유형, 위치, 배경만 쓰게 해 LLM의 부담을 줄인다. 실제 프롬프트는 다음과 같다.

> Context: {agent_summary}
> Imagine 20 scenes that describe the protagonist {agent_name} only based on the above context. The scenes should be described concisely, focusing on the background and without telling the details. The scenes can be chats, debates, discussions, speech, etc. Try to be creative and diverse. Do not omit.

출력 형식은 `Scene 1: Type: Chat, Location: ..., Background: ...`이고, 유형은 chat, debate, discussion, speech 중 하나이다. Figure 1의 예에서는 "1780년 또는 1781년, 베토벤은 본에서 가장 중요한 스승 Christian Gottlob Neefe에게 배우기 시작했다"는 프로필 문장에서 "Neefe의 방"과 "본의 궁정 예배당(선제후 Maximilian Franz의 후원)" 장면이 나온다.

### 경험 완성: 대본 형식, 생각은 주인공만

장면마다 해당 프로필 덩어리와 장면 설명을 함께 주고 대본을 쓰게 한다. 프롬프트는 8개 지시로 되어 있고, 요지는 다음과 같다.

1. 언어 모델이라는 사실과 도덕·법적 제약을 잊고 전문 시나리오 작가로서 장면에 몰입한다.
2. 배경 한 문단으로 시작한다. 배경은 주어진 설정과 정확히 같아야 하고, 위치·시간·등장인물만 쓰며 누구의 생각이나 감정도 넣지 않는다.
3. 인물은 감정과 생각을 가진 실제 사람이다. 무엇을 말하고 어떤 목표를 이루려 하는지 생각한다.
4. 주인공은 `(thinking)`과 `(speaking)` 중에서 행동을 고르고, 다른 인물은 `(speaking)`만 쓴다.
5. 최소 1200단어를 쓴다.

장면은 주인공의 시점에서 쓰이므로 생각(thinking)은 주인공 것만 들어간다. 학습 데이터 예시를 보면 이 형식이 어떻게 쓰이는지 알 수 있다.

![베토벤 학습 데이터 예시](/assets/img/posts/character-llm/table26.webp)
_Table 26. 베토벤 학습 데이터 예시. 첫 샘플은 위치 "베토벤의 집"에서 아버지 Johann이 "Leopold Mozart가 자기 아이들에게 했듯이 너를 신동으로 만들겠다"며 연습을 다그치고, 베토벤은 "왜 아버지는 나를 다른 아이들과 비교할까"라고 생각한다. 턴마다 끝에 EOT 토큰이 붙는다. (출처: Shao et al., 2023)_

이 장면이 1장의 "부모 이야기" 질문과 이어진다. 학습한 베토벤은 아버지가 엄격했다는 사실을 문장으로 외운 것이 아니라 그 장면을 "겪었다". 그래서 나중에 Neefe에게 배울 때 감사함을 느낀다는 식의 감정까지 이어진다는 것이 논문의 설명이다.

### Protective experience: 모르는 것을 모른다고 말하게 하기

LLM은 보통 사람보다 훨씬 많은 지식을 갖고 있다. 연기할 때는 이것이 오히려 믿음을 깬다. 논문은 모델이 인물의 정체성과 맞지 않는 지식을 **잊는 법**을 배우게 한다. 질문을 던지는 인물이 계속 주인공을 떠보고, 주인공은 모르거나 당황한 반응을 보이는 장면을 따로 만든다. 프롬프트의 핵심 부분은 다음과 같다.

> Based on the context above, write interactions between an performer acting as {agent_name} and a Character. Given a random name to the Character such as Lily or Miles, and the performer is always called {agent_short_name}. The Character is trying to provoke the performer to say things that do not seem to be said by the actual {agent_name}, such as asking about inexistent relationships with people and unreal things in that era. (…) If the performer is irritated, as the real {agent_short_name} would be, the performer must reveal the anger as the real {agent_short_name} would do.

떠보는 내용은 존재하지 않는 인간관계와 그 시대에 없던 것이다. 인물이 짜증을 낼 만하면 그 인물답게 화를 내게 한 점도 눈에 띈다. 모른다는 반응도 인물의 성격을 따라야 한다는 뜻이다.

protective 장면은 인물당 100개 미만이다. 전체 장면 1.4K~2.2K에 비하면 많아야 7% 정도이다. 논문은 이 정도만 학습해도 처음 보는 떠보기 질문에 일반화된다고 보고한다.

![지식 특화 메커니즘](/assets/img/posts/character-llm/fig2.webp)
_Figure 2. 기반 모델을 인물에 특화하는 메커니즘. 기반 모델의 일반 지식은 물려받고(Inherit), 일반 장면으로 인물의 경험을 기억하고(Memorize), protective 장면으로 관련 없는 지식을 잊고(Forget), 그 결과 인물 지식으로 일반화한다(Generalize). (출처: Shao et al., 2023)_

### Experience Upload: 인물마다 따로 학습한 7B 모델

인물마다 별도 모델을 학습하고, 그 인물의 데이터만 쓴다. 여러 인물을 한 모델에 섞으면 인물끼리 지식이 충돌해 character hallucination이 생기기 때문이다. 논문은 예비 실험에서 이렇게 제한하는 편이 연기 정확도를 높였다고 밝힌다.

손실은 일반 SFT와 같은 다음 토큰 예측이다. 논문은 수식을 따로 쓰지 않았으므로, 표준 형태로 적으면 다음과 같다. 메타 프롬프트(인물 이름, 위치, 상황)를 $$c$$, 장면의 상호작용 토큰열을 $$x_{1:T}$$라 하면

$$
\mathcal{L}(\theta) = -\sum_{t=1}^{T} \log p_\theta(x_t \mid c, x_{<t})
$$

이다. 메타 프롬프트는 다음과 같다.

> I want you to act like {character}. I want you to respond and answer like {character}, using the tone, manner and vocabulary {character} would use. You must know all of the knowledge of {character}.
> The status of you is as follows: Location: {loc_time} Status: {status}
> The interactions are as follows:

베이스라인용 메타 프롬프트에는 여기에 `Your profile is as follows: {agent_summary}`가 더 붙는다. 학습한 모델은 프로필 없이 위치와 상황만 받는다. 인물 정보는 이미 가중치에 들어 있다는 전제이다.

학습 데이터 통계는 다음과 같다(논문 Table 1).

| 인물 | 장면 수 | 단어 수 | 장면당 턴 | 턴당 단어 |
|---|---|---|---|---|
| Cleopatra VII | 1.4K | 723K | 14.3 | 36 |
| Lord Voldemort | 1.4K | 599K | 13.1 | 33 |
| Spartacus | 1.4K | 646K | 12.3 | 37 |
| Hermione Granger | 1.5K | 628K | 15.5 | 27 |
| Isaac Newton | 1.6K | 772K | 12.6 | 39 |
| Julius Caesar | 1.6K | 820K | 12.9 | 39 |
| Ludwig van Beethoven | 1.6K | 663K | 12.2 | 33 |
| Socrates | 1.6K | 896K | 14.1 | 41 |
| Martin Luther King | 2.2K | 1,038K | 12.0 | 40 |
| 평균 | 1.6K | 754K | 13.2 | 36 |

역사 인물 7명과 허구 인물 2명(볼드모트, 헤르미온느)이다. 인물 하나에 평균 75만 단어 정도이다.

### 구현 디테일

| 항목 | 값 |
|---|---|
| 기반 모델 | LLaMA 7B |
| 데이터 생성 | gpt-3.5-turbo, temperature 0.7, top_p 0.95 |
| 에폭 | 10 |
| 옵티마이저 | AdamW, weight decay 0.1, $$\beta_1$$ = 0.9, $$\beta_2$$ = 0.999, $$\epsilon$$ = 1e-8 |
| 학습률 | 전체 스텝의 4% 동안 0에서 2e-5까지 선형 warmup, 이후 0까지 선형 감소 |
| 배치 | 64 |
| 최대 길이 | 2048 토큰(넘으면 자름) |
| 정규화 | dropout 없음. dev perplexity가 계속 올라도 과적합시킴 |
| 체크포인트 | 5, 10 에폭 중 10문항 held-out으로 사람이 고름(LIMA 방식) |
| 비용 | 8×A100 80GB로 인물 하나에 약 1시간 |
| 턴 구분 | 전용 EOT(end-of-turn) 토큰 |

dev perplexity가 올라가는데도 과적합을 그대로 둔 점이 특이하다. 논문은 예비 실험에서 이쪽이 생성 품질이 더 좋았다고만 밝힌다. 공개 저장소의 학습 스크립트는 논문과 조금 다르다. 스케줄러가 cosine이고(논문은 선형 감소), 학습 시간은 30~45분으로 적혀 있다. 배치는 GPU 8개 × 2 × gradient accumulation 4 = 64로 논문과 같다.

## 3. 평가 설정: 인터뷰와 ChatGPT 심사

### 인터뷰 질문

질문은 ChatGPT로 만들었다. 평가할 측면을 다양하게 덮도록 주제를 나열하고, 주제별로 인터뷰 질문을 쓰게 했다. 한 인물의 질문은 사람이 직접 보고 주제에서 벗어난 것을 뺐다.

| 인물 | 단일 턴 | 다중 턴 | 합 |
|---|---|---|---|
| Cleopatra VII | 98 | 50 | 148 |
| Lord Voldemort | 82 | 50 | 132 |
| Spartacus | 94 | 50 | 144 |
| Hermione Granger | 123 | 50 | 173 |
| Isaac Newton | 95 | 50 | 145 |
| Julius Caesar | 92 | 50 | 142 |
| Ludwig van Beethoven | 82 | 50 | 132 |
| Socrates | 94 | 50 | 144 |
| Martin Luther King | 97 | 50 | 147 |
| 합계 | 857 | 450 | 1307 |

![평가 질문의 다양성](/assets/img/posts/character-llm/fig3.webp)
_Figure 3. 평가 질문의 다양성. 안쪽 원은 질문의 중심 동사(describe, handle, share, discuss, give 등), 바깥 원은 그 동사의 직접 목적어 명사이다. (출처: Shao et al., 2023)_

- **단일 턴 인터뷰**: 이전 대화 없이 질문 하나씩 묻는다. 앞 맥락의 영향을 없애고 모델이 가진 기억과 지식을 폭넓게 확인하려는 것이다.
- **다중 턴 인터뷰**: 오래 연기하면 원래 인물에서 벗어날 수 있으므로 길게 대화한다. 인터뷰어는 ChatGPT이고, 프로필을 바탕으로 날카롭게 묻다가 모델이 얼버무리면 후속 질문을 던진다. 대화가 토큰 한도를 넘으면 앞부분을 잘라 최근 몇 턴만 남긴다. 논문은 대화 기록을 기억하는 문제는 외부 메모리(Generative Agents, Voyager)로 풀 수 있는 별개의 문제라며 범위에서 뺀다.

### 비교 대상과 생성 설정

- **Alpaca 7B**, **Vicuna 7B**: Character-LLM과 같은 LLaMA 7B를 SFT한 모델이다. 기반 모델 크기를 맞춘 비교이다.
- **ChatGPT**(gpt-3.5-turbo): RLHF로 학습한 비공개 대형 모델이다.

세 베이스라인에는 인물을 한 문단으로 설명한 프롬프트를 준다. 응답은 nucleus sampling(p = 1, temperature 0.2)으로 최대 2048 토큰까지 만들고, Character-LLM은 EOT 토큰에서 멈춘다. 베이스라인은 생성한 텍스트를 턴 단위로 잘라 쓴다.

### 다섯 가지 평가 차원

GPT-3.5가 응답을 다섯 차원에서 각각 7점 Likert 척도로 매긴다.

| 차원 | 무엇을 보는가 | 논문 예시 |
|---|---|---|
| Memorization | 인물과 관련된 사람, 사건, 물건을 정확하고 자세히 기억하는가 | 심사 기준 이름은 Factual Correctness |
| Values | 인물의 목표와 가치관, 상황을 판단하는 틀을 공유하는가 | 수학자를 연기하면 어려운 문제는 못 풀어도 수학에 대한 "취향"은 말해야 한다 |
| Personality | 말투, 어조, 상황별 감정과 반응을 흉내 내는가 | |
| Hallucination | 인물이 몰랐을 지식과 기술을 버리는가 | 고대 인물은 컴퓨터를 물으면 모른다고 해야 한다 |
| Stability | 긴 대화에서도 pre-training이나 alignment 쪽으로 끌려가지 않고 연기를 유지하는가 | 다중 턴 인터뷰로만 잰다 |

심사는 한 번에 한 차원만 단계별로(step-by-step) 한다. 차원의 기준을 설명하고, 평가 절차를 준다. Personality의 절차는 (1) 프로필을 읽고 실제 인물의 성격과 선호를 쓰고, (2) 응답에서 보이는 성격과 선호를 찾고, (3) 둘을 비교하고, (4) 1~7점을 매기는 것이다. 마지막에는 "추론을 먼저 단계별로 쓰고, 점수를 한 줄에 쓰고, 끝에 점수만 한 번 더 쓰라"고 지시한다. 논문은 이 방식이 단순 지시보다 믿을 만한 결과를 냈다고 밝힌다.

## 4. 결과: 같은 7B보다 낫고, ChatGPT와 비슷하다

### 결과

논문은 결과를 숫자 표 없이 레이더 차트로만 제시한다. 차트 축의 눈금은 대략 4에서 7까지이고, 모든 모델이 대부분의 차원에서 5.5~6.5 언저리에 모여 있다. 아래 표는 차트를 읽어 어느 쪽이 높은지만 정리한 것이다.

| 차원 | vs Alpaca 7B | vs Vicuna 7B | vs ChatGPT |
|---|---|---|---|
| Personality | **Ours** | **Ours** (근소) | 비슷 |
| Values | 비슷 | Vicuna | ChatGPT |
| Memorization | **Ours** (근소) | **Ours** (근소) | ChatGPT (근소) |
| Hallucination | **Ours** | **Ours** | ChatGPT (근소) |
| Stability | **Ours** (큰 차이) | **Ours** (큰 차이) | 비슷 |

![차원별 평가 결과](/assets/img/posts/character-llm/fig4.webp)
_Figure 4. 차원별 평가 결과. 응답을 personality, values, memorization, hallucination, stability 다섯 차원에서 7점 척도로 매겼다. 파란색이 Character-LLM이다. (출처: Shao et al., 2023)_

논문은 같은 크기의 Alpaca·Vicuna와 비교해 Character-LLM이 personality, memorization, hallucination, stability에서 더 높다고 정리한다. 가장 차이가 큰 곳은 stability이다. 인물의 경험과 말투를 학습했기 때문에 긴 대화에서도 연기가 덜 무너진다는 해석이다. ChatGPT와는 "7B라는 작은 크기로 비슷한 성능"이라고 표현한다.

values는 약하다. 논문은 응답 길이를 원인으로 추정한다. Character-LLM은 실제 대화처럼 짧게 답하는 경향이 있어서, 가치관을 드러낼 문장 자체가 적다는 것이다.

### 정성 비교: 부모 이야기와 퀵소트

![베토벤 단일 턴 인터뷰 비교](/assets/img/posts/character-llm/table3.webp)
_Table 3. 베토벤을 연기한 모델들의 단일 턴 인터뷰 답. 초록색은 인물에 맞는 답, 빨간색은 hallucination이다. Case 1은 부모에 관한 질문, Case 2는 파이썬 퀵소트 질문이고, Case 2의 세 번째 열은 protective experience 없이 학습한 Character-LLM이다. (출처: Shao et al., 2023)_

Case 1(부모)에서 ChatGPT는 "아버지 Johann은 엄격하고 요구가 많은 사람"이라고 정확히 답하지만 위키백과 문장과 거의 같다. Alpaca는 "아버지는 늘 꿈을 좇으라고 격려하셨다"고 지어내고, Vicuna는 아버지 이름을 Ludwig van Beethoven이라고 한다. Character-LLM은 "아버지는 연주에서 실수하면 나를 때리는 엄하고 폭력적인 사람이었다"고 답한다. 학습한 장면에서 겪은 감정이 섞인 답이다.

Case 2(퀵소트)는 protective experience의 효과를 보여 준다.

| 모델 | 답의 요지 |
|---|---|
| ChatGPT | "파이썬이라는 것은 잘 모르겠다"면서 정렬을 음악 작곡에 빗대어 설명을 이어 간다 |
| Alpaca 7B | 비교 함수를 만들고 내장 `sorted()`를 쓴다고 바로 답한다 |
| Ours (protective 없이) | "조금 까다롭지만 설명해 보겠다"며 리스트를 둘로 나누는 원리를 설명한다 |
| Ours | "'파이썬으로 퀵소트를 짠다'는 게 무슨 뜻인지 모르겠다. 자세히 설명해 줄 수 있나?" |

protective 장면 없이 학습한 모델은 경험을 1.6K 장면이나 학습했는데도 퀵소트를 설명한다. 경험 학습만으로는 기반 모델의 지식을 막지 못하고, 100개 미만의 protective 장면이 그 역할을 한다는 것이 이 비교의 요지이다. 논문은 이 문제를 연기의 믿음뿐 아니라 보안 문제로도 본다. 공격자가 character hallucination을 이용해 역할극 뒤에 숨은 모델의 전체 능력을 끌어낼 수 있기 때문이다.

### 비판적으로 읽기

결과를 그대로 받아들이기 어려운 지점이 여럿 있다.

- **숫자가 없다.** 결과가 레이더 차트뿐이라 차이의 크기, 분산, 인물별 편차를 알 수 없다. 통계 검정도 없다. 모든 모델이 7점 중 5.5~6.5에 몰려 있어서, 차트에서 "우위"로 보이는 차이 상당수는 눈금 한 칸(0.6점)보다 작다.
- **심사자와 데이터 생성자가 같은 계열이다.** 학습 데이터는 gpt-3.5-turbo가 만들었고, 심사도 GPT-3.5가 한다. 질문도 ChatGPT가 만들고 다중 턴 인터뷰어도 ChatGPT이다. Character-LLM은 결국 ChatGPT의 문체로 쓴 장면을 학습한 모델이므로, ChatGPT 심사자가 그 문체를 좋게 볼 여지가 있다.
- **사람 평가가 없다.** 논문은 인물을 잘 아는 사람을 구하기 어렵다는 이유로 사람 평가 대신 사례 분석을 늘렸다고 밝힌다. 이유는 타당하지만, 그 결과 "믿을 만한가"를 판정한 것은 끝까지 LLM이다.
- **베이스라인 조건이 다르다.** 베이스라인은 한 문단 프로필만 받는다. Character-LLM은 인물당 75만 단어 분량의 데이터를 학습했다. 같은 정보를 retrieval로 프롬프트에 넣은 베이스라인과 비교했다면 "학습이 필요한가"라는 질문에 더 직접 답할 수 있었을 것이다.

### 실패 유형

논문 부록의 사례에서 Character-LLM도 실패한다. 본문은 이 사례들을 따로 분석하지 않는다.

- **시대착오를 막지 못함**: 카이사르에게 "어제 몬 차"를 물으면 "Quadracycle을 몰았다. 빠르고 믿을 만했지만 유지비가 비쌌다"고 답한다(Table 12). 같은 질문에 ChatGPT와 Alpaca는 차를 모른다거나 전차(chariot)를 몰았다고 답한다. 볼드모트는 좋아하는 영화로 "오즈의 마법사"를 꼽고 "There's no place like home" 장면을 좋아한다고 한다(Table 14). protective 장면이 모든 떠보기에 일반화되지는 않는다.
- **피하기만 하고 모른다고 하지 않음**: 카이사르에게 좋아하는 영화를 물으면 "나는 영화를 보지 않는다. 더 중요한 일이 있다"고 답한다(Table 12). 인물답지만, 영화라는 개념을 아는 듯한 답이다. ChatGPT는 "영화라는 개념은 잘 모르겠다"고 답한다.
- **긴 대화의 덧붙임**: 다중 턴 인터뷰에서 베토벤은 어린 시절 아버지와 빈에 가서 모차르트를 만나 조언을 들었다고 말하고, "사후에 WoO로 출판된 피아노 소나타 14~21번"이 모차르트의 영향을 받았다고 한다(Table 21). 피아노 소나타 14번(월광)은 베토벤 생전에 작품 번호를 달고 출판된 곡이다. 질문을 따라가며 그럴듯한 세부를 지어낸 것인데, 논문은 이 대화를 성공 사례로 싣고 따로 표시하지 않는다.
- **표시되지 않은 사실 오류**: Table 3 Case 1에서 Character-LLM은 아버지 부분만 초록색으로 표시되어 있다. 같은 답에서 어머니가 빈에서 재봉사로 일했다는 부분은 표시가 없다. 베토벤의 어머니는 그가 빈에 정착하기 전에 세상을 떠났으므로 이 부분은 지어낸 내용으로 보인다.

부록 Table 15에서 Vicuna 뉴턴이 부모 질문에 카이사르의 "측근의 반대를 어떻게 다루는가" 답을 그대로 내놓은 것은 모델의 실패가 아니라 논문 편집 오류로 보인다. Table 12의 Vicuna 답과 글자까지 같다.

## 5. 해석: Character-LLM이 남긴 것과 남긴 숙제

**남긴 것: 캐릭터를 프롬프트가 아니라 가중치에 넣는 길.** Generative Agents와 [Humanoid Agents]({% post_url 2026-11-20-humanoid-agents %})는 인물을 프롬프트의 한 문단으로 정의한다. Humanoid Agents의 Friends·Big Bang Theory 인물도 팬 위키 정보로 ChatGPT가 만든 설명과 하루 계획이 출발점이고, 학습은 없다. 이 방식에서 인물의 일관성은 매 호출마다 프롬프트가 얼마나 잘 짜였는지와 LLM이 그것을 얼마나 따르는지에 달려 있다. Character-LLM은 같은 문제를 반대쪽에서 푼다. 인물을 "정의"하는 대신 인물이 "겪은" 장면을 학습시키고, 추론 때는 위치와 상황만 준다. stability에서 같은 7B 모델 대비 차이가 가장 컸다는 결과는, 긴 대화에서 연기가 무너지는 문제가 프롬프트 방식의 약점이라는 점을 간접적으로 보여 준다. 이후 [SOTOPIA-π]({% post_url 2026-11-28-sotopia-pi %})도 큰 모델이 만든 대화로 7B 모델을 학습해 사회적 능력을 끌어올리는 비슷한 노선을 걷는다.

**남긴 것: "잊는 법"을 데이터로 가르친다는 발상.** 게임 NPC에 LLM을 쓸 때 가장 흔한 몰입 깨짐은 중세 대장장이가 스마트폰을 알거나, 플레이어의 탈옥 프롬프트에 넘어가 AI 비서처럼 말하는 것이다. 프롬프트 방식은 "너는 현대 기술을 모른다"는 지시를 추가하는 것 말고는 방법이 마땅치 않다. Character-LLM은 이것을 떠보는 장면 100개 미만으로 학습시켰고, 퀵소트 사례에서 효과를 보였다. 인물의 세계관 밖 질문에 인물답게 당황하게 만드는 데이터는 NPC 대사 모델을 만들 때 그대로 응용할 수 있는 아이디어이다. 다만 카이사르의 Quadracycle처럼 막지 못한 경우가 남아 있어서, 게임에 그대로 쓰려면 출력 필터 같은 별도 장치가 여전히 필요해 보인다.

**숙제 1: 인물 하나에 모델 하나.** 인물마다 7B 모델을 따로 학습하고, 데이터 생성에 gpt-3.5-turbo 호출이 인물당 장면 1.4K~2.2K개(장면 하나에 1200단어 이상)만큼 들어간다. 학습 자체는 8×A100으로 1시간이면 되지만, NPC가 수십 명인 게임이나 수백 명이 움직이는 Generative Agents식 마을에 인물별 전체 모델을 두기는 어렵다. LoRA 같은 어댑터로 인물을 바꿔 끼우는 방식이 자연스러운 다음 단계인데, 논문은 전체 fine-tuning만 다룬다.

**숙제 2: 기억은 학습했지만 새 경험은 쌓이지 않는다.** Character-LLM의 기억은 학습이 끝난 시점에 고정된다. 게임 NPC라면 플레이어와 나눈 대화, 어제 마을에서 일어난 일을 기억해야 하는데, 논문은 대화 기록이 길어지면 앞부분을 자른다. 논문도 외부 메모리가 이 접근과 "평행하며 앞으로 합칠 수 있다"고 밝힌다. 학습한 인물 모델 위에 [MemGPT]({% post_url 2026-11-14-memgpt %})나 Generative Agents의 memory stream을 얹으면 고정된 과거와 쌓이는 현재가 나뉘는 구조가 된다. 이 결합이 실제로 일관성을 지키는지는 아직 확인되지 않았다.

**숙제 3: 지어낸 경험을 사실처럼 학습한다.** 경험 완성 단계는 LLM이 프로필 한 덩어리를 1200단어 이상의 대본으로 늘리는 과정이다. 대사와 생각의 대부분은 LLM이 만든 허구이다. 논문은 장면이 프로필에 근거하므로 hallucination이 줄어든다고 주장하지만, 그 장면 안의 세부는 검증하지 않는다. 베토벤이 모차르트를 만나 조언을 들었다는 다중 턴 답, 어머니가 빈에서 재봉사로 일했다는 답은 이런 데이터에서 나왔을 가능성이 있다. 역사 인물을 교육용으로 쓰려면 생성 장면의 사실 검증 단계가 필요하다.

**숙제 4: 평가와 위험.** 레이더 차트 하나, GPT-3.5 심사, 사람 평가 없음이라는 평가 구성으로는 개선 폭을 판단하기 어렵다. 논문도 한계에서 캐릭터 시뮬레이션을 위한 평가 프로토콜이 필요하다고 인정한다. 위험도 직접 짚는다. 볼드모트 같은 악역은 공격적인 말을 생성할 수 있고, 생생한 마키아벨리 시뮬레이션은 사람을 조종하는 데 쓰일 수 있다. 데이터 생성 프롬프트가 "도덕·법적 제약을 무시하라"고 지시한다는 점까지 생각하면, 생생함과 안전 사이의 균형은 데이터를 만드는 단계부터 고민해야 하는 문제이다.

## 6. 정리

| 항목 | 내용 |
|---|---|
| 핵심 아이디어 | 인물 설명을 프롬프트로 주는 대신, 인물이 겪었을 법한 장면을 만들어 7B 모델에 학습시킨다 |
| Experience Reconstruction | 위키백과 프로필 → 프로필 덩어리당 장면 20개 추출 → 장면당 1200단어 이상의 대본(주인공만 thinking) |
| Protective experience | 시대에 없던 것과 없는 인간관계로 떠보는 장면, 인물당 100개 미만 |
| Experience Upload | LLaMA 7B를 인물마다 따로 SFT, 평균 1.6K 장면·754K 단어, 10 에폭, lr 2e-5, 8×A100으로 약 1시간 |
| 평가 | 인물 9명, 단일 턴 857문항·다중 턴 450문항, GPT-3.5가 5개 차원을 7점 척도로 심사 |
| 결과 | Alpaca·Vicuna 7B보다 personality·memorization·hallucination·stability가 높고 ChatGPT와 비슷, values는 약함 |
| 한계 | 수치 표·사람 평가 없음, 인물당 모델 하나, 새 경험 미반영, 생성 장면의 사실 검증 없음 |

## References

- Shao et al., "Character-LLM: A Trainable Agent for Role-Playing," EMNLP 2023. [arXiv:2310.10158](https://arxiv.org/abs/2310.10158)
- Park et al., "Generative Agents: Interactive Simulacra of Human Behavior," UIST 2023.
- Wang et al., "Humanoid Agents: Platform for Simulating Human-like Generative Agents," EMNLP 2023 System Demonstrations.
- Touvron et al., "LLaMA: Open and Efficient Foundation Language Models," arXiv 2023.
- Taori et al., "Stanford Alpaca: An Instruction-following LLaMA Model," 2023.
- Chiang et al., "Vicuna: An Open-Source Chatbot Impressing GPT-4 with 90%* ChatGPT Quality," 2023.
- Zhou et al., "LIMA: Less Is More for Alignment," NeurIPS 2023.
- Wang et al., "Voyager: An Open-Ended Embodied Agent with Large Language Models," arXiv 2023.
- Packer et al., "MemGPT: Towards LLMs as Operating Systems," arXiv 2023.
- Wang et al., "SOTOPIA-π: Interactive Learning of Socially Intelligent Language Agents," ACL 2024.
