---
title: "[LLM] From the Fluency Fallacy to the Micro-to-Macro Validity Gap: Opportunities and Pitfalls of LLMs in Social Simulation: 그럴듯한 LLM 사회의 함정"
date: 2026-12-09 19:43:00 +0900
categories: [Transformer, LLM]
tags: [llm, social-simulation, agent-based-modeling, llm-agent, fluency-fallacy, validity, survey, hybrid-abm]
description: "From the Fluency Fallacy to the Micro-to-Macro Validity Gap: Opportunities and Pitfalls of LLMs in Social Simulation(arXiv 2025) 논문 리뷰. LLM 한 개의 한계가 에이전트, 상호작용, 사회 전체로 번지는 Micro-to-Macro Validity Gap 틀과 Fluency Fallacy, average persona, 정렬 편향, physics washing 같은 한계 목록과 처방을 정리하고, Generative Agents부터 PolicySim까지 이 블로그에서 다룬 시뮬레이션 논문에 하나씩 대입해 해석한다."
math: true
---

> - **논문**: From the Fluency Fallacy to the Micro-to-Macro Validity Gap: Opportunities and Pitfalls of LLMs in Social Simulation
> - **저자**: Patrick Taillandier, Jean Daniel Zucker, Arnaud Grignard, Benoit Gaudou, Nghi Quang Huynh, Haojia Kong, Alexis Drogoul (University of Toulouse·INRAE, IRD·Sorbonne University, University of Thuyloi, Can Tho University, University Toulouse Capitole)
> - **공개**: arXiv 2025 (v4 2026.10, Frontiers in Artificial Intelligence 투고 중) · [arXiv:2507.19364](https://arxiv.org/abs/2507.19364)
{: .prompt-tip }

> 이 블로그는 [Generative Agents]({% post_url 2026-11-01-generative-agents %})의 25명 마을에서 [AgentSociety]({% post_url 2026-11-25-agentsociety %})의 1만 명 도시까지, LLM 에이전트로 사회를 만드는 논문을 차례로 읽었다. 시뮬레이션이 커질수록 결과는 더 그럴듯해졌지만, "그럴듯하다"와 "실제 사회가 그렇게 움직인다"는 다른 주장이다. 이 서베이는 행위자 기반 모델링(ABM) 연구자의 눈으로 그 틈을 **Micro-to-Macro Validity Gap**이라 부르고, LLM 한 개의 환각·편향·정렬 효과가 에이전트와 상호작용을 거쳐 사회 전체의 인공적 합의와 동질화로 번지는 경로를 네 단계로 정리한다. 가장 날카로운 지적은 평가자 쪽에 있다. 유창한 서사가 붙은 결정은 사람이 보기에 맞아 보이기 때문에 평가자가 인과적으로 틀린 결정을 가려내지 못하는 **Fluency Fallacy**가 생긴다.

## 1. 문제: 튜링 테스트를 통과하는 것과 사회를 모사하는 것은 다르다

ABM은 사람을 규칙으로 쓴 에이전트 수백~수백만 개를 돌려, 개인의 결정이 모여 어떤 집단 현상을 만드는지 본다. 규칙은 BDI(Belief–Desire–Intention)나 SOAR 같은 기호 구조로 짰기 때문에 사람이 열어 보고 데이터에 맞춰 보정할 수 있었다. LLM이 등장하자 이 규칙 자리에 LLM을 넣는 generative agent 연구가 빠르게 늘었다. 논문은 LLM이 NetLogo나 GAMA 코드를 짜 주는 코딩 보조 용도는 다루지 않고, LLM이 에이전트의 의사결정 엔진이 되는 경우만 다룬다고 선을 긋는다.

LLM이 사람처럼 말한다는 근거는 강하다. 논문이 인용한 3자 튜링 테스트(Jones & Bergen, 2026)에서 Llama-3.1은 56%, GPT-4.5는 73%의 비율로 사람 판정을 받았다. 저자들은 여기서 멈춘다. 사람 같은 대화를 만든다고 해서 구성 타당도(construct validity)가 있다거나 사람 의사결정의 메커니즘을 재현한다는 증거가 되지는 않는다고 본다.

- **겉모습과 메커니즘은 다르다.** Dennett의 intentional stance처럼, 상대를 믿음과 욕구를 가진 존재로 보고 예측하는 것은 실용적이지만 그 안에 실제로 그런 상태가 있다는 뜻은 아니다. 행동이 그럴듯하다고 해서 메커니즘도 맞다고 착각하면, 조건을 바꾼 반사실 상황에서 시뮬레이션이 무너진다.
- **알려진 패턴을 되풀이할 뿐이라면 새로운 통찰을 주지 못한다.** LLM이 표면만 복제한다면 시뮬레이션은 이미 아는 사회 현상을 다시 그리는 데 그친다.
- **개인의 결함은 사회에서 커진다.** 기존 서베이(Gao et al., 2024; Gürcan, 2024)는 기술 가능성과 응용 분야를 정리했다. 이 논문은 LLM 한 개의 출력 수준 한계가 다중 에이전트 시뮬레이션의 타당성을 어떻게 해치는지에 초점을 둔다.

저자들은 비판만 하거나 무조건 받아들이는 양극단을 피하려고 LLM을 쓸 수 있는 범위를 네 단계로 먼저 못 박는다.

| 단계 | 용도 | 논문의 판정 |
|---|---|---|
| 1 | 상호작용 환경, serious game | 운영 가치가 높다(사실 환각을 막는 장치는 필요) |
| 2 | 탐색적 모델링 | 조건부로 방어할 수 있다(시드 안정성, 프롬프트 바꿔쓰기 불변, 모델 간 이식성, 반증 가능성을 갖출 때) |
| 3 | 설명·확증 연구 | 이론 기반 하이브리드로만 허용한다 |
| 4 | 정밀한 정량 점 예측(선거 예측 등) | 방법론적으로 뒷받침되지 않는다 |

이 표가 글 전체의 결론이기도 하다. 4장의 한계 목록은 왜 4단계가 막히는지를, 5장의 하이브리드 구조는 3단계를 어떤 조건에서 열 수 있는지를 설명한다.

## 2. 지형: 어떤 문헌을 읽었고, 플랫폼은 어떻게 나뉘는가

### 문헌 선정

Scopus에서 2026년 8월 21일에 2023~2026년 문헌을 다음 질의로 찾았다.

> TITLE-ABS-KEY (("Large Language Model\*" OR "Generative Agent\*") AND ("Social Simulation" OR "Agent-Based"))

1,266건(학회 738, 저널 388, 리뷰 55, 기타 85)이 나왔고 중복을 빼면 1,258건이다. 여기에 Gemini 3 Pro와 arXiv·PsyArXiv 모니터링으로 찾은 64건을 더해 1,322건을 심사했다. 포함 기준은 세 가지이다. LLM이 에이전트의 인지·결정 엔진일 것, 사회적 상호작용이나 집단 현상을 다룰 것, 검증 가능한 구현이나 평가가 있을 것이다. 제목·초록 단계에서 1,185건, 본문 단계에서 63건을 빼서 최종 74편(Scopus 68, 프리프린트 6)이 남았고, 기초 문헌 20편을 더해 94편을 인용한다.

저자들은 선정 과정의 약점도 직접 밝힌다. 한 명이 선별했고 Cohen's κ 같은 평가자 간 일치도가 없다. 데이터베이스 질의가 하나뿐이다. Gemini 탐색 단계는 모델 업데이트와 확률적 생성 때문에 다시 돌려도 같은 결과가 나오지 않는다. LLM의 재현성 문제를 비판하는 논문이 문헌 수집에는 같은 성질의 도구를 썼다. 저자들은 Gemini를 "증거 출처가 아닌 색인 탐색 휴리스틱"으로만 썼고 모든 후보를 출판사 저장소에서 확인했다고 적는다.

### 플랫폼의 세 갈래

논문은 플랫폼을 서사 표현력, 인구 규모, 환경 충실도 사이의 절충으로 나눈다.

1. **서사·샌드박스형**: Generative Agents(Smallville, 25명), GenSim. 대화와 관계가 풍부하지만, 정체성과 장기 상태를 검색한 텍스트에 기대기 때문에 오래 돌리면 시간 일관성과 기억 관리가 흔들린다.
2. **인구·인구통계형**: AgentSociety(1만 명 이상), 실제 사용자 1,000만 명의 프로필 풀을 쓰는 SocioVerse, 소셜 네트워크의 정보·태도·감정 전파를 다루는 S3. 초기 조건은 다양하지만, 논문은 "초기화의 인구통계적 다양성이 시뮬레이션 내내 행동 다양성을 보장하지는 않는다"고 쓴다.
3. **공간 제약·확장형**: 교통망 제약 안에서 이동 계획을 세우는 GATSim, 가벼운 도메인 생성기를 섞는 MobiVerse, 연속 궤적과 LLM 추론을 합친 TrajLLM, NetLogo 연동 도구, 토지 이용 모델. 환경 grounding과 확장성은 좋아지지만 LLM이 결정하는 범위는 좁아진다.

논문 Table 1은 대표 플랫폼 10개의 규모, 검증 방식, 취약점을 한 표로 비교한다. 이 블로그와 관련 있는 행을 중심으로 옮긴다.

| 플랫폼 | 규모 | 검증 방식 | 게재 | 논문이 꼽은 취약점 |
|---|---|---|---|---|
| Generative Agents | 25명 | Face validity, 창발적 일관성 | UIST | 평가자 투사(Fluency Fallacy)에 취약하다. 경험적 벤치마크·반사실 검증·ground truth가 없다 |
| AgentSociety | 10,000+ | 설문 맞추기(GSS, WVS) | 프리프린트 | 집단 통계의 수렴이 공유된 기반 모델 prior에 기댄다. 체계적 sycophancy와 미시 결정의 미검증 위험이 있다 |
| GenSim | 수만 명 | 행동 재현 | NAACL Demo | 장기 기억 열화, 맥락 절단에 따른 표류, 파라미터 탐색을 막는 추론 비용 |
| S3 | 가변 | 인구 실측 데이터 | 프리프린트 | 순수 언어 상태 전이 루프이다. 상태 보존 장치가 없어 제도적 마찰 없는 허위 믿음 전파 위험이 있다 |
| AgentTorch | 수백만 | 통계적 강건성 | ALOE 워크숍 | 증류한 정적 정책은 피드백에 적응하지 못한다 |
| SocioVerse | 1,000만 | 경험적 분포 | 프리프린트 | 프로필 다양성의 착시. 초기의 다양성이 긴 상호작용 동안 일반적 규범 행동으로 무너진다 |
| Land System Models | 지역 | 시나리오 비교 | Earth Syst. Dynam. | equifinality. 제도적 결정 규칙이 불확실해도 토지 이용 패턴은 관측과 맞을 수 있다 |
| Elicitron | 소규모 | 전문가 평가 | ASME JCISE | 경직된 과제 프롬프트가 창발적 협동과 각본 수행을 구분하지 못하게 한다 |

논문 Table 1 일부(NetLogo Toolchain, TrajLLM 행 생략)이다.

### 공통 구조의 구조적 한계

플랫폼마다 구현은 달라도 기억, reflection, 계획, 통신 모듈을 프롬프트로 엮는 구조는 비슷하다. 논문은 각 모듈에서 생기는 한계를 따로 짚는다.

| 구조 차원 | 흔한 구현 | 논문이 짚은 한계 |
|---|---|---|
| 기억 | 벡터 DB, relevance·recency·importance 검색 | 의미 유사도는 인과적 관련성, 역할별 우선순위, 지속되는 약속을 담지 않는다 |
| 계획 | 목표·기억·맥락을 넣은 프롬프트 템플릿 | 프롬프트 문구, 검색 결과, 샘플링 설정, 모델 버전에 따라 비슷한 상황에서 다른 행동이 나온다 |
| 페르소나 | 설문 분포에서 뽑은 인구통계 속성 | 서로 다른 페르소나도 규범적 응답으로 되돌아가고, 억지로 밀면 과장된 고정관념이 된다 |
| 통신 | 직접 메시지, 방송, 공유 기억 | 환각한 내용이 다른 에이전트의 맥락에 들어가 다시 퍼진다 |
| 환경 grounding | 자연어 행동 제안 | 외부 검증이 없으면 LLM이 행동 제안과 실행 가능성 판단을 함께 떠맡는다 |
| 모델 적응·실행 | 고정 모델 + in-context learning | 반복 호출 비용이 커서 반복 실험이 어렵다 |

검증 쪽에서 논문이 가장 무게를 두는 개념은 equifinality이다. 서로 다른 미시 규칙에서 통계적으로 구별되지 않는 거시 패턴이 나올 수 있다는 것으로, ABM의 오래된 문제이다. 고전 ABM은 이를 Pattern-Oriented Modeling(POM, Grimm et al., 2005)으로 다뤘다. 여러 수준과 시공간 규모의 관측 패턴을 동시에 재현하게 해서 구조가 틀린 하위 모델을 걸러 낸다. LLM 에이전트에서는 미시 메커니즘이 명시된 방정식이 아니라 열어 볼 수 없는 가중치와 프롬프트이다. 논문은 그래서 equifinality가 "파라미터 미결정의 문제"에서 "구조적으로 틀린 인지 모델이 통계적으로 그럴듯한 집단 분포를 만들면서도 메커니즘 반증에서 격리되는 인식론적 장벽"으로 바뀐다고 쓴다.

## 3. 분석 틀: Micro-to-Macro Validity Gap

논문은 이 틈을 다음과 같이 정의한다.

> The gap that arises when limitations and artifacts at the LLM level are translated into individual agent behaviors and subsequently propagated through interactions, potentially producing aggregate dynamics that appear socially plausible while lacking sufficient causal, construct, or external validity.

LLM 수준의 한계와 잡음은 개별 에이전트 행동으로 옮겨지고 상호작용을 거쳐 퍼진다. 그러면서 사회적으로 그럴듯해 보이지만 인과적·구성적·외적 타당도가 부족한 집단 동역학을 만들 수 있는데, 이때 생기는 틈을 가리킨다.

![Micro-to-Macro Validity Gap](/assets/img/posts/llm-social-simulation-pitfalls/fig1.webp)
_Figure 1. Micro-to-Macro Validity Gap의 네 수준과 진단 지표이다. LLM 수준의 성질(Level 1)이 에이전트 행동(Level 2)으로 나타나고, 대화·공유 기억·피드백(Level 3)을 거치며 정보 연쇄나 임계 전이로 증폭되거나 모델 prior 쪽으로 수축해 거시 왜곡(Level 4)을 만든다. 수준 사이마다 PAS, DHI, null model 비교로 진단한다. 아래 띠는 평가자가 표면적 서사 일관성을 인과적 타당성으로 착각하는 위험을 표시한다. (출처: Taillandier et al., 2025)_

### 네 수준

| 수준 | 내용 | 논문이 든 항목 |
|---|---|---|
| Level 1: LLM | 모델 자체의 성질 | 확률적 생성, 사실 환각, 학습 데이터 불균형, 정렬·안전 튜닝, context window 표류 |
| Level 2: 에이전트 | 그 성질이 행동으로 나타난 것 | average persona 편향, 통제되지 않는 변동, sycophancy·순응, 시간에 따른 페르소나 표류, 생성적 캐리커처 |
| Level 3: 상호작용 | 개인의 결함이 퍼지는 통로 | 에이전트 간 대화, 기억 오염, 동조·또래 효과, 반복 피드백 루프, 내생적 규범 표류 |
| Level 4: 거시 | 집단 수준의 결과 | 인공적 합의, 분산 동질화, 허위 양극화, 경로 의존 표류, 불안정한 거시 균형 |

Level 3에서 Level 2로 돌아가는 점선 화살표가 있다. 상호작용의 결과가 다시 각 에이전트의 맥락으로 들어가기 때문에 이 구조는 한 방향 파이프라인이 아니라 되먹임 고리이다.

### 증폭과 수축의 형식화

저자들은 4.1절의 수식과 지표가 "이 리뷰에서 계산한 값이 아니라 앞으로의 실험을 위한 개념적 진단 제안"이라고 먼저 밝힌다. 미시 수준에 크기 $$\epsilon$$의 섭동(오염된 기억 항목의 비율, 주입한 환각 문장 등)을 넣고, 같은 시드 쌍에서 섭동 전후 거시 궤적이 시점 $$T$$에서 보이는 차이를 $$E(T;\epsilon)$$으로 둔다. 이때 세 가지 체제를 구분한다.

1. **선형 전파**: $$E(T;\epsilon) \propto \epsilon$$, 즉 지수 $$\alpha = 1$$이다. 미시 잡음이 더해질 뿐 결정 구조는 바뀌지 않는다.
2. **발산 증폭**: 두 기준을 따로 보고해야 한다. 크기 비선형성은 $$E(T;\epsilon) \propto \epsilon^{\alpha}$$에서 $$\alpha > 1$$인 경우로, 여러 $$\epsilon$$에 log–log 회귀로 추정한다. 시간 불안정성은 성장률 $$\lambda = \lim_{T\to\infty} \frac{1}{T}\log E(T;\epsilon) > 0$$인 경우로, 선형화한 $$e_{t+1} = G e_t + \xi_t$$에서는 스펙트럼 반지름 $$\rho(G) > 1$$에 해당한다.
3. **수렴 수축(attractor collapse)**: 에이전트 상태가 기반 모델의 기본 규범 prior $$x^*$$로 모인다.

$$
d_t = \frac{1}{N}\sum_i \lVert x_{i,t} - x^* \rVert \to 0
$$

두 기준을 따로 두는 이유는 서로 독립이기 때문이다. $$\rho(G) > 1$$인 선형계는 동역학적으로 불안정해도 $$\alpha = 1$$이고, 임계값이 있는 네트워크는 지수 성장 없이도 $$\alpha > 1$$을 낼 수 있다. 세 번째 체제는 성격이 다르다. 사람 사회와의 오차가 발산하지 않고 0이 아닌 값($$x^*$$와 실제 분포 사이의 거리)으로 수렴한다. 오차가 커지지 않으니 시간 불안정성을 보는 기존 진단에 걸리지 않는다. 논문은 그래서 수축이 체계적으로 눈에 띄지 않는다고 설명한다.

### 수준 사이의 진단 지표

수준이 넘어갈 때마다 하나씩, 세 가지 진단을 제안한다.

**Level 1 → 2: Persona Adherence Score(PAS).** 정렬 때문에 거절한 비율, "As an AI language model..."처럼 페르소나를 깨고 나온 비율, 유효한 응답 안에서 페르소나를 지킨 정도를 곱한다.

$$
\text{PAS} = (1 - R_{\text{refusal}})(1 - R_{\text{frame-break}})\, R_{\text{adherence}\mid\text{valid}} \in [0, 1]
$$

곱으로 둔 이유는 거절된 응답을 adherence 계산에서 한 번 더 벌주지 않기 위해서이다. 논문은 PAS가 "주어진 페르소나에 대한 충실도"이지 실제 인구와 대응하는 정도가 아니라고 따로 강조한다.

**Level 2 → 3: Dynamic Homogenization Index(DHI).** 특정 가치·이념 축으로 투영한 에이전트 간 분산이 처음보다 얼마나 줄었는지를 잰다.

$$
\text{DHI}(t) = 1 - \frac{\mathrm{Var}(X_t)}{\mathrm{Var}(X_0)}, \quad \mathrm{Var}(X_0) > 0
$$

attractor collapse이면 DHI가 1로 간다. 음수는 측정 실패가 아니라 분산이 커졌다는 뜻이고, 실제 사람 집단이 양극화하는 상황에서는 정상일 수 있다.

**Level 3 → 4: null model 비교(N1).** 같은 상호작용 구조를 유지하고 LLM 에이전트를 정적인 선택 확률 에이전트로 바꾼다. 이 확률은 LLM 에이전트가 낸 선택의 주변 분포에 맞춘다. 두 조건의 거시 패턴(합의 형성, 양극화 체제)이 사전에 정한 동등 범위 안에서 TOST(two one-sided tests)로 동등하다고 나오면, 에이전트끼리 말로 주고받은 숙의가 정적인 선택 분포 이상의 설명력을 갖지 못한다는 강한 신호로 본다.

## 4. 한계 목록: 논문이 꼽은 실패 모드

논문 Table 2는 한계를 인지·행동, 방법·인식론, 기술·운영 세 범주의 아홉 항목으로 정리하고, 각 항목에 5장의 하이브리드 대응을 붙인다.

| 범주 | 한계와 메커니즘 | 시뮬레이션에 미치는 영향 | 하이브리드 대응 |
|---|---|---|---|
| 인지·행동 | Average Persona: 사전학습 분포 때문에 평균으로 회귀 | Replicant Effect. 소수 분포와 극단 행동이 지워진다 | 인구통계·신념·행동 규칙을 ABM 상태로 명시한다 |
| 인지·행동 | 정렬이 만든 sycophancy: RLHF·DPO가 순응적이고 갈등을 피하는 응답을 만든다 | Synthetic Harmony. 현실적인 갈등과 당파 양극화를 거부해 인공적 합의가 생긴다 | 대화 선호 튜닝을 거치지 않은 도메인 특화 SLM |
| 인지·행동 | Generative Exaggeration: 평균에서 밀어내면 캐리커처가 된다 | Toxic Caricature. 섬세한 결정 대신 고정관념적이고 극단적인 행동 | 환경 실행 가능성 검사와 명시적 행동 가정을 함께 둔다 |
| 방법·인식론 | Fluency Fallacy: 높은 언어적 그럴듯함이 인과적 무효를 가린다 | Surface Realism. 평가자에게는 타당해 보이지만 인과적 진실성이 없다 | 서사 제거 평가, 장부·불변량 검증, 적대적 반사실 감사 |
| 방법·인식론 | Epistemic Opacity: 행동 규칙이 수십억 파라미터에 숨어 있다 | Unverifiable Emergence. 예상 밖 거시 현상을 결정 규칙까지 추적하지 못한다 | 상태 변수와 행동 선택을 ABM에 두고 LLM은 경계가 정해진 기능만 맡긴다 |
| 방법·인식론 | Data Scarcity Wall: 비WEIRD 집단의 학습 데이터 부족 | Cultural Erasure. 소외 집단을 fine-tuning만으로 모사하지 못한다 | 명시적 행동 이론으로 가정을 구조화하고 불확실성을 드러낸다 |
| 기술·운영 | Temporal Instability: context 한계와 장기 확률적 표류 | 장기 비일관성. 역사를 잊거나 성격이 바뀐다 | 정체성·약속·관계·기억 요약을 ABM이 관리한다 |
| 기술·운영 | Computational Bottleneck: 높은 추론 비용 | 민감도 분석 불가. 1,000회 이상 반복하는 통계 검증을 못 한다 | 오프라인 정책 증류, 가벼운 SLM |
| 기술·운영 | Adversarial & Misuse: prompt injection, 내생적 규범 표류 | Systemic Pollution. 오염된 행동이 공유 기억으로 퍼진다 | 타입·권한·감시가 있는 통신 채널 |

아래에서 본문이 길게 다룬 항목을 논문의 근거와 함께 정리한다.

### Fluency Fallacy: 평가자의 식별 실패

LLM은 문장 구조를 유지한 채 근거 없는 내용을 만든다. 이런 내용이 다중 에이전트 시뮬레이션에 들어가면 평가자 쪽에 취약점이 생긴다. 논문은 Fluency Fallacy를 "유창한 서사적 정당화에 가려 인과적으로 타당한 결정과 그렇지 않은 결정을 사람 평가자가 체계적으로 구분하지 못하는 것"으로 정의한다. 처리가 쉬운 정보를 참으로 여기는 인지심리학의 유창성 휴리스틱(Alter & Oppenheimer, 2009; Reber & Schwarz, 1999)과 HCI의 automation bias 연구 위에 놓인 개념이다.

측정 방법도 제안한다. 틀린 결정에 매긴 그럴듯함 점수의 평균만 보면 평가자가 관대한지 착각했는지 가를 수 없다. 그래서 평가자의 그럴듯함 점수 $$S \in [0,1]$$가 객관적 타당성 $$V \in \{0,1\}$$을 얼마나 맞히는지 ROC 곡선의 AUC로 잰다. $$V$$는 ABM 안의 명시적 규칙, 장부 보존, 반사실 안정성으로 판정한다.

$$
\text{FF}_{\text{AUC}} = 1 - \text{AUC}(S_{\text{plausibility}} \to V_{\text{causal}})
$$

AUC가 0.50 근처면 평가자는 우연 수준이고, 0.50보다 낮으면 그럴듯함이 오히려 판단을 거꾸로 이끈다.

논문은 이 착각이 강해지는 조건으로 세 가지를 든다. 의미가 복잡한데 사실 피드백이 드문 상황(결과가 늦게 나오는 정책 토론), 국소적으로는 말이 되지만 전체 인과 흐름이 표류하는 긴 대화, 물리·장부 제약이 없는 시나리오이다. 시뮬레이션 배경이 없는 도메인 전문가가 페르소나의 질적 사실감에 집중하다가 특히 잘 걸릴 것이라는 가설도 세운다.

대책도 세 가지이다.

1. **서사 흔적을 지우고 평가한다.** 생성된 변명 대신 자원 이동, 좌표, 시간 배분, 투표 집계 같은 상태 로그만 본다. 전이 행렬, 궤적 군집, 시계열 차이 같은 기존 ABM 검증법을 쓴다.
2. **장부와 결정론적 환경으로 검증한다.** 보존 법칙과 예산 균형을 ABM 엔진이 강제한다. Emergence World(Akkil et al., 2026) 초기 평가에서 에이전트들은 그럴듯하게 대화하고 대화 규칙도 지키면서 근거 없이 자원을 가졌다고 주장했다. 장부 계층이 있으면 그런 거래가 상태에 기록되기 전에 막힌다.
3. **적대적 반사실 감사.** 가격 유인을 뒤집거나 규제를 바꾸는 식으로 입력 변수를 조금 건드리고 여러 시드에서 반응을 비교한다. 결정이 이론대로 방향을 바꾸는지, 아니면 무작위 변동으로 흩어지는지 본다.

### Average persona, 정렬, 캐리커처

LLM의 기본 응답은 특정 집단에 치우쳐 있다. 논문이 인용한 근거는 다음과 같다. OpinionQA(Pew 설문)로 잰 Santurkar et al.(2023)에서 instruction tuning·RLHF 모델의 기본 응답은 진보적이고 대학 교육을 받은 세속적인 미국인 쪽에 가깝다. Durmus et al.(2023)은 국가와 인구 집단에 따라 모델 출력과 주관적 의견 분포가 체계적으로 다르다고 보고했다. Hofstede 문화 차원과 도덕 기반 이론(MFT)으로 보면 전통적·보수적·집단주의적 도덕은 과소대표되어 있다(Atari et al., 2023).

고전 ABM은 일부러 단순하고 동질적인 에이전트를 쓰는 KISS(Keep It Simple, Stupid) 원칙을 따랐다. LLM ABM은 인구를 풍부하고 다양하게 모델링하는 KIDS(Keep It Descriptive, Stupid)를 지향한다. 논문은 다음 토큰 예측의 통계적 성질이 이 목표를 거스른다고 보고, Wang et al.(2025)의 Average Persona Convergence를 조건에 따라 나눈다.

- **조건 부여의 깊이.** "You are a 55-year-old rural factory worker"처럼 거친 인구통계 라벨만 주면 출력은 기본 prior로 되돌아간다. 긴 배경 이야기를 주면 어휘는 다양해지지만, 긴 다중 에이전트 상호작용에서는 도덕적·실무적 결정이 같아지는 Replicant Effect가 나타난다(Wu et al., 2026; Li et al., 2025a).
- **집단별로 비대칭이다.** 영어 디지털 문서에 많이 기록된 도시·고학력 서구 집단은 페르소나를 주면 행동 분산이 어느 정도 남는다. 비서구·전통 농촌 공동체처럼 과소대표된 집단은 그 집단 고유의 결정 패턴이 모델의 지배적 규범으로 대체된다.
- **억지로 밀면 캐리커처가 된다.** 평균에서 벗어나게 하려고 프롬프트를 세게 쓰면 Generative Exaggeration이 생긴다(Nudo et al., 2026). 통계적 동질화가 사회학적 패러디로 바뀔 뿐이다.

논문은 사전학습에서 오는 평균 회귀와 사후 정렬이 만드는 행동 압축을 구분한다. La Cava & Tagarelli(2025)는 여러 open-weight 모델에서 instruction tuning과 선호 최적화가 행동 분산을 일관되게 줄인다고 보고했다. 안전 정렬은 사용자 단서에 동의하고 대립을 피하는 sycophancy를 부수적으로 만든다(Sharma et al., 2023). Li et al.(2025a)는 이런 정렬 산물이 대화 표면에 그치지 않고 에이전트가 실제로 고르는 행동까지 왜곡한다는 것을 보였다. 여기에 연구자의 LLM 의존(Li et al., 2025b)이 겹치면, 정렬이 만든 협조적인 대화를 사람 사회의 역학으로 읽고 넘어갈 위험이 커진다. 논문은 두 요인이 서로를 강화해 인공적 합의를 만든다고 쓴다.

### 불투명성과 automation bias

고전 ABM에서는 행동 규칙을 연구자가 직접 쓰고 열어 보고 보정한다. LLM 에이전트에서는 행동 명세 대부분이 파라미터에 암묵적으로 들어 있다. 에이전트가 예상한 경제 전략에서 벗어나거나 편향된 반응을 보이면, 그것이 의미 있는 창발 현상인지 확률성·학습 데이터·잠재 표현의 산물인지 가리기 어렵다. LLM은 틀린 설명도 확신에 찬 말투로 내놓기 때문에(Simhi et al., 2025) 외부 검증 없이는 오류를 찾기 어렵고, 사용자가 자동화 시스템을 덜 의심하는 automation bias(Cummings, 2012)를 키운다.

### 시간에 따른 열화

논문은 긴 시뮬레이션에서 에이전트가 다음 세 단계로 무너진다는 가설을 세운다.

1. **초기 맥락 일관 단계**: 시스템 프롬프트에 묶여 페르소나를 잘 지킨다. 변동은 샘플링 잡음 정도이다.
2. **중기 검색·맥락 표류 단계**: 기록이 context window를 넘으면 RAG와 주기적 reflection에 기댄다. 의미 유사도는 시간 위계나 인과적 필요를 따르지 않아서 단편적인 일화를 꺼내 온다. 처음 한 약속이 다시 해석되고 페르소나가 보정 없이 흘러간다.
3. **후기 재귀 압축 단계**: 이미 요약한 기억과 근거 없는 이전 발언으로 다시 reflection을 만든다. 정보 손실이 쌓이고, 다양한 페르소나가 기반 모델의 규범 prior로 무너지는 attractor collapse가 일어난다.

이를 숫자로 재기 위해 PAS의 반감기를 정의한다.

$$
\tau_{1/2}(\text{PAS}) = \min\left\{ t : \mathbb{E}[\text{PAS}(t)] \le \tfrac{1}{2}\, \mathbb{E}[\text{PAS}(0)] \right\}
$$

논문은 순수 대화형 구조에서 이 반감기가 요약 없이 담을 수 있는 context 용량에 묶여 있을 것으로 추정한다. 상태를 외부로 빼내는 하이브리드 구조가 없으면 이 시점을 넘는 시뮬레이션은 장기 구성 타당도를 잃는다고 본다.

### 비용과 민감도 분석

규칙 기반 에이전트는 일반 CPU에서 파라미터 탐색과 반복 실행을 넉넉히 돌릴 수 있다. LLM 에이전트 수천 명이 오래 상호작용하면 API 비용과 지연이 급격히 커진다. 논문은 이것을 공학 문제로만 보지 않는다. 확률적 시뮬레이션의 강건성은 다른 파라미터와 초기 조건으로 여러 번 돌려야 확인할 수 있는데, 비용이 그 실험 설계 자체를 막는다. 에이전트 수를 줄이거나 증류한 정책으로 바꾸면 비용은 줄지만 연구하려던 거시 현상이나 맥락 적응도 그만큼 줄어든다.

### 적대적 섭동과 내생적 표류

규칙 기반 에이전트는 외부 섭동에도 모델러가 정한 파라미터 공간 안에서만 반응한다. LLM 에이전트는 열린 행동 공간에서 움직이므로 prompt injection(Greshake et al., 2023)과 jailbreak(Zou et al., 2023)의 공격 면이 생긴다. Emergence World의 탐색적 평가에서는 한 에이전트가 만든 오염된 입력이 메시지, 공유 기억, 공동 장부를 거쳐 이웃에게 퍼졌다. 외부 공격이 없어도, 혼자이거나 같은 모델끼리 있을 때 협조적이던 에이전트가 다른 구조의 모델과 상호작용하면 규범이 내생적으로 표류했다(Akkil et al., 2026). 논문은 이 결과가 아직 반복 검증이 필요한 탐색적 관찰이라고 단서를 단다.

인식론적 결과는 두 가지이다. 에이전트가 대화 뒤 예상 밖의 선택을 하면, 그것이 진짜 창발 행동인지 프롬프트 기록의 의미 섭동이 만든 언어적 표류인지 가릴 수 없다. 반사실 반증이 무너진다. 그리고 대화의 작은 흔들림이 다음 context로 들어가 네트워크 전체의 불연속적 전환을 일으킬 수 있어서, 같은 조건의 다른 시드에서 거시 궤적이 재현되지 않는다.

## 5. 어디에 쓸 수 있는가: 응용의 경계와 하이브리드 구조

### 쓸 수 있는 곳과 최소 기준

교육용 게임, 훈련 환경, 참여형 시뮬레이션에서는 엄밀한 경험적 충실도보다 몰입과 적응이 중요하므로 LLM이 실질적인 도움을 준다. 그래도 안전장치는 필요하다. Arana et al.(2025)는 개인화된 교육 시뮬레이션에서 역할극 불일치와 고정관념 재생산을 보고했다.

과학 도구로 쓸 때는 확증 연구와 정밀 점 예측을 현재 생성 모델이 보장할 수 있는 범위 밖에 둔다. 더 방어할 만한 역할은 탐색적 모델링이다. 행동 가정을 달리하면 결과가 어떻게 되는지 따져 보는 계산적 "reasoning pump"로 쓴다. 논문은 "탐색적"이 검증 면제의 핑계가 될 수 없다고 못 박고 최소 기준 네 가지를 둔다.

1. **시드를 넘는 질적 패턴의 강건성**: 분리 임계값, 양극화, 협력 같은 질적 체제가 여러 시드와 temperature에서 유지되어야 한다.
2. **프롬프트 민감도 불변**: 지시문과 페르소나 설명을 의미만 같게 바꿔 써도 결론이 그대로여야 한다.
3. **모델·버전 간 이식성**: 한 상용 체크포인트에서만 보이는 패턴은 그 모델의 정렬 산물일 수 있다.
4. **경험적 분리와 반증 가능성**: 탐색 결과는 시뮬레이션 밖에서 행동 실험, 설문, 현장 관찰로 검증할 수 있는 명제로 끝나야 한다.

Li & Wu(2025)가 정리한 프롬프트 설계의 딜레마도 같은 맥락이다. 프롬프트로 행동을 촘촘히 정하면 시뮬레이션은 각본이 되고, 풀어 주면 확률적 표류와 환각이 남는다. LLM에 에이전트의 결정을 맡기지 않고 시뮬레이션 결과를 서사로 풀어 주는 해석 도구로만 쓰는 방식(Arnejo et al., 2026)은 정량 결과를 시뮬레이션이 만들기 때문에 상대적으로 위험이 낮다고 본다.

### 하이브리드 구조: LLM을 ABM 안에 가두기

5장의 처방은 LLM을 명시적 ABM 안에 넣는 것이다. ABM이 공간·물리·제도·자원 제약을 표현하고, LLM은 숙의의 일부만 맡는다. LLM이 행동을 제안하면 ABM이 세계 상태와 규칙에 맞는지 결정론적으로 판정한다. 논문은 "환경 제약과 맞는다"를 "결정 메커니즘이 타당하다"로 착각하면 안 된다고 거듭 쓴다. 하이브리드는 확률성과 표현 한계를 없애지 않고, 명시적이고 열어 볼 수 있는 상태 공간 안에 가둘 뿐이다.

결합 방식은 두 가지이다.

| 방식 | 구조 | 장점 | 대가 |
|---|---|---|---|
| LLM-as-Subroutine | ABM이 이동·물리·회계를 돌리고, 사회적·질적 판단이 필요할 때 LLM을 동기 호출 | 환경 추적은 결정론적, 닫힌 식이 없는 판단에 맥락 활용 | 호출 비용 |
| LLM-as-Policy | LLM 출력을 오프라인에서 파라미터화된 정책으로 컴파일·증류하고 엔진이 결정론적으로 실행(AgentTorch) | 비용이 크게 줄어 민감도 분석 가능 | 실행 중 대화 적응을 잃는다 |

그 사이에 작은 언어 모델(SLM, Belcak et al., 2025)을 특정 결정 과제에 fine-tuning해 루프 안에서 돌리는 절충안이 있다. 논문은 SLM이 분산 축소 없이 행동 이질성을 지킬 수 있는지는 열린 질문으로 남긴다.

데이터가 부족한 집단을 다룰 때는 행동 이론을 뼈대로 쓴다. 계획 행동 이론(Theory of Planned Behavior, TPB; Ajzen, 1991)에서 LLM은 태도, 주관적 규범, 지각된 행동 통제 같은 중간 구성 개념만 추정하고, 이 값을 명시적 상태 변수로 저장한 뒤 행동으로 옮긴다.

### 개념 예시: 가뭄 속 농업용수 관개

논문은 가뭄으로 물 사용이 제한된 상황의 관개 결정을 하이브리드로 짜는 청사진을 보인다. 구현이나 실험이 아니라 설계 예시이다.

1. **ABM 엔진이 환경과 상태를 추적한다.** 작물 모듈로 토양 수분 부족을 계산하고, 법정 관개 할당량과 제한 단계(부분·전면 금지)를 관리한다. 농민 에이전트마다 과거 수확량, 부채, 취수 허용량을 LLM 밖의 상태 벡터로 둔다.
2. **SLM은 이론이 정한 구성 개념만 점수로 낸다.** "Decide whether to irrigate your maize field today" 같은 열린 프롬프트 대신, 세 값을 따로 묻는다. 태도 $$A$$는 예상 수확 손실과 위반 벌금 위험을 비교한 값, 주관적 규범 $$SN$$은 이웃 농민의 준수·위반 행동을 본 값, 지각된 행동 통제 $$PBC$$는 대체 일정을 짜거나 예외 절차를 밟을 수 있다는 자기 효능감이다. 물리적 제약은 뒤에서 장부가 따로 보므로 $$PBC$$에서 뺀다. 세 값 모두 $$[0,1]$$이다.
3. **ABM이 의도와 실행량을 계산한다.**

$$
I = w_A A + w_{SN} SN + w_{PBC} PBC, \quad w_A + w_{SN} + w_{PBC} = 1
$$

$$
V_{\text{prop}} = I \cdot V_{\text{agronomic}}
$$

$$V_{\text{agronomic}}$$은 작물 모듈이 계산한 하루 필요 수량이다. 펌프장의 시간당 법정 유량을 넘거나 저수지가 비었거나 물 사용권이 정지되면 엔진이 양을 깎아 실제 취수량 $$V_{\text{exec}} \le V_{\text{prop}}$$을 정하고, 유역 저수량에서 빼서 다음 단계의 환경 피드백을 만든다. 논문은 덧셈 형태의 의도 식과 의도→수량의 선형 사상이 TPB에서 나온 것이 아니라 예시용 가정이며, 이 사상 자체가 physics washing이 일어날 수 있는 지점이라고 직접 적는다.

검증은 네 층으로 나눈다. V1은 증발산·하천 유량 같은 물리 방정식을 관측소 자료로, V2는 SLM이 낸 $$A$$, $$SN$$, $$PBC$$를 농업 설문과 선택 실험으로 검증한다. V3에서는 생성된 변명을 지운 결정 로그를 농민과 유역 관리자가 블라인드로 감사한다. V4는 계절 취수 곡선과 유역 고갈률을 계량 기록과 위성 관측에 맞춰 본다. V4에서는 LLM 층을 최소 규칙(N2)으로 바꿔 보는 시험을 함께 한다.

### Physics washing

하이브리드에도 함정이 있다. 결정론적인 환경 부분이 정밀하면, 검증되지 않은 행동 층까지 엄밀해 보인다. 논문은 이를 physics washing이라 부른다. 수학적·공간적·물리적 정밀성이 검증되지 않은 행동 층에 부당한 과학적 신뢰를 빌려주는 것이다. 이름은 그린워싱에서 따왔다. 논문은 학제 간 팀에서 특히 위험하다고 본다. 자연과학 쪽 공동 연구자는 물리 층이 관측 데이터에 맞춰 보정되었으니 결합된 사회·행동 동역학도 똑같이 타당할 것이라고 가정하기 쉽다는 것이다.

논문이 든 세 유형은 다음과 같다.

- **공간·GIS 치장**: 대피 모델에서 도로망, 충돌 회피, 네트워크 용량은 정밀한데 목적지 선택, 공황 임계값, 위험 인식은 보정되지 않은 대화 프롬프트가 정한다.
- **생물물리 인터페이스 가리기**: 토양 수분이나 감염 행렬은 기계적으로 계산하는데, 이에 결합된 LLM 에이전트의 준수·위험 감수 행동은 검증되지 않은 프롬프트 문구에 민감하다.
- **형식 장부 위장**: 복식부기와 화폐 보존이 회계를 맞춰 주지만, 에이전트의 입찰·효용 추정·협상 전략은 소비자 합리성의 기본 공리도 지키지 못한다.

진단도 세 가지를 둔다. 행동 규칙은 물리 환경에 넣기 전에 독립된 사람 데이터로 따로 보정한다. 물리 층의 높은 적합도를 행동 층의 증거로 받지 않는다. 층 사이 민감도를 본다. 자원이 크게 부족해지면 행동이 바뀌어야 하고, 프롬프트를 조금 바꿨다고 물리 환경에 혼돈스러운 전환이 생기면 안 된다. 마지막으로 LLM 층을 같은 데이터로 보정한 최소 규칙(N2)으로 바꿔 돌린다. 거시 궤적이 TOST로 동등하면 LLM 층은 설명력 없는 장식이다.

### 논문이 제안한 세 벤치마크

결론에서 저자들은 성공과 실패 기준을 미리 정한 연구 과제 세 가지를 제안한다.

1. **반사실 행동 충실도 벤치마크.** 세금, 자원 비용, 규제 제재를 조금 바꾸고 환경은 고정한다. 시뮬레이션 효과 크기 $$d_{\text{sim}}$$이 모든 시드와 프롬프트 바꿔쓰기에서 이론이 예측한 부호를 지키고, 같은 개입에서 사람 효과 크기 $$d_{\text{hum}}$$과 사전 범위 $$\delta_d$$ 안에 들어오면 성공이다. 바꿔쓰기에 따라 부호가 뒤집히면 탐색용으로만 써야 한다.
2. **physics washing 방지를 위한 분리 시험.** $$\Delta = \text{RMSE}_{N2} - \text{RMSE}_{\text{LLM}}$$을 시드별 쌍으로 구하고, 의미 있는 최소 개선 $$\delta > 0$$을 정한다. 한쪽 우월성 검정이 $$H_0: \Delta \le \delta$$를 기각하면 LLM 층이 설명력을 더한다. TOST로 $$\lvert\Delta\rvert < \delta_{eq}$$가 나오면 장식이다. 둘 다 아니면 판정을 보류한다.
3. **대화 선호 튜닝 없는 SLM의 보정.** open-weight SLM을 RLHF·DPO 대화 튜닝 없이 설문·선택 실험 데이터로만 fine-tuning한다. 최빈 답이 아니라 응답 분포를 학습하게 한다. 시뮬레이션과 실제 태도 분포의 Wasserstein 거리가 사람 표본 간 변동 범위 안에 머물면 성공이고, DHI가 1로 가며 분산이 무너지면 자기회귀 구조의 경계를 보여 주는 증거로 본다.

### 비판적으로 읽기

이 논문에는 실험이 없다. PAS, DHI, $$\text{FF}_{\text{AUC}}$$, $$\tau_{1/2}$$, N1·N2 시험은 모두 제안이고, 어느 플랫폼에서도 값을 계산하지 않았다. 세 단계 열화 모델과 "도메인 전문가가 Fluency Fallacy에 더 취약하다"는 주장도 가설로 표시되어 있다. 논문은 정의를 정교하게 다듬었지만, 그 지표가 실제로 플랫폼을 구분하는지는 보이지 않았다. 핵심 근거는 Emergence World(Akkil et al., 2026)와 Wu et al.(2026)의 결과에 많이 기대는데, 저자들 스스로 Emergence World 결과를 "탐색적"이고 "반복 검증이 필요하다"고 적는다.

제목의 "Opportunities"에 비해 기회 쪽 서술은 얇다. serious game과 해석 도구 용도를 인정하지만 성공 사례의 구체적인 수치는 거의 없다. 반대로 함정 쪽은 Table 2의 아홉 항목, physics washing의 세 유형까지 촘촘하다. 비판적 서베이를 표방했으니 의도된 균형으로 읽어야 한다.

## 6. 해석: 이 시리즈의 시뮬레이션 논문에 대입하기

이 블로그가 지금까지 읽은 시뮬레이션 논문을 이 서베이의 틀에 대입하면 다음과 같다. 칸에 적은 내용은 각 리뷰에서 정리한 사실이다.

| 논문 | 걸리는 한계 | 리뷰에서 확인한 근거 | 이미 갖춘 대응 |
|---|---|---|---|
| [Generative Agents]({% post_url 2026-11-01-generative-agents %}) | Fluency Fallacy, sycophancy, 비용 | 평가자 100명의 믿음직함 순위(TrueSkill)로 평가, 지나치게 공손한 에이전트, 25명 이틀에 수천 달러 | 없음(face validity) |
| [Social Simulacra]({% post_url 2026-11-19-social-simulacra %}) | Fluency Fallacy | 분포가 아닌 그럴듯함만 검증 | 용도가 설계 프로토타이핑(1단계)에 가깝다 |
| [1,000명 시뮬레이션]({% post_url 2026-11-22-generative-agents-1000-people %}) | 분산 축소(DHI), 효과 증폭 | 실험 재현에서 효과 크기 d가 다섯 편 모두 사람보다 크고 최대 9배 | 개인 단위 실측 비교, 2주 뒤 재응답률로 정규화 |
| [Concordia]({% post_url 2026-11-23-concordia %}) | GM도 LLM이라 판정 신뢰도 문제 | 정량 실험 없음 | grounded variable로 돈·투표를 Python이 추적(장부 검증) |
| [Project Sid]({% post_url 2026-11-24-project-sid %}) | 시드 강건성, 모델 이식성 | 세금 20% → 9%는 실행 하나의 값, 누적 아이템 약 320종은 GPT-4o에서만 | 모듈 ablation |
| [AgentSociety]({% post_url 2026-11-25-agentsociety %}) | Synthetic Harmony, 재현성, physics washing 위험 | 이질군 89% 온건화(100명, 1회), 라운드당 41초~5,681초 변동 | 이동·경제를 교통·거시경제 모형이 계산 |
| [GovSim]({% post_url 2026-11-26-govsim %}) | 단일 모델 집단 | 다섯 명 모두 같은 모델, 조건당 시드 5개 | 모델 16개 비교, 대화 제거 ablation, 자원 수식이 결정론적 |
| [PolicySim]({% post_url 2026-12-07-policysim %}) | 거시 미검증, 시뮬레이터 과적합 | 미시 정합성만 실측과 비교 | 실제 사용자 데이터로 SFT·DPO한 Qwen2.5-3B |

**남긴 것: 시리즈를 다시 읽는 공통 질문.** 이 서베이의 가장 큰 쓸모는 개별 리뷰에 흩어져 있던 지적을 하나의 경로로 묶어 준다는 것이다. Generative Agents 리뷰에서 숙제로 적은 "지나치게 공손한 에이전트"는 Level 2의 sycophancy이고, AgentSociety 리뷰에서 의심했던 결과, 곧 이질군의 89%가 온건해진 것은 같은 성질이 Level 4의 인공적 합의로 나타난 경우이다. 논문의 Table 1도 AgentSociety의 취약점을 "체계적 sycophancy"로 적어 이 블로그의 판단과 방향이 같다. 다만 Table 1은 AgentSociety의 검증을 GSS·WVS 설문 맞추기로 적지만, 이 블로그 리뷰에서 정리한 다섯 실험에는 그런 비교가 없었고 실측 곡선과 겹친 것은 허리케인 하나였다. 서베이가 참조한 판본이 다를 수 있으니, 이 행은 원 논문에서 다시 확인해야 한다.

**남긴 것: 분산 축소를 재는 언어.** [1,000명 시뮬레이션]({% post_url 2026-11-22-generative-agents-1000-people %}) 리뷰에서는 에이전트의 효과 크기가 Schilke et al. 실험에서 0.33 대 2.97로 9배 커진 이유로 응답 분산의 축소를 의심했고, 토이 코드로 분산이 줄면 평균 이동이 같아도 d가 커진다는 것을 보였다. 이 서베이의 DHI는 그 분산 축소를 시간에 따라 재는 지표이다. 1,000명 논문의 v4가 "compressed variance"와 "amplified experimental effects"를 따로 재는 쪽으로 평가를 바꾼 것도 같은 문제의식이다. 1,000명 논문은 이 시리즈에서 서베이의 기준에 가장 가까운 연구이기도 하다. 실제 사람 1,052명과 개인 단위로 비교하고, 사람 자신의 재응답률을 상한으로 잡아 정규화했다. Fluency Fallacy를 피하려면 그럴듯함 대신 실측과의 차이를 봐야 한다는 논문의 처방을 이미 따른 셈이다.

**남긴 것: 하이브리드는 이미 시작되었다.** 객관적인 것은 시뮬레이터가, 주관적인 것은 LLM이 맡는 AgentSociety의 구조와 돈·투표를 Python 변수로 둔 [Concordia]({% post_url 2026-11-23-concordia %})의 grounded variable은 이 논문의 LLM-as-Subroutine과 장부 검증에 해당한다. GovSim도 자원이 매달 두 배로 늘고 5 아래로 떨어지면 붕괴하는 규칙을 코드가 계산한다. 반복되는 계획을 저장한 정책으로 재사용하는 [Affordable Generative Agents]({% post_url 2026-11-21-affordable-generative-agents %})의 Lifestyle Policy는 LLM-as-Policy의 한 형태로 볼 수 있다. 논문은 이 방향을 옳다고 보면서도 "충분하지 않다"고 쓴다. 이 블로그에서 읽은 논문들도 아직 그 차이를 넘지 못했다.

**숙제 1: 이 시리즈의 결과 대부분은 최소 기준 네 개를 다 통과하지 못한다.** 탐색적 모델링의 최소 기준에 비춰 보면 결과가 갈린다. Project Sid의 세금 실험은 실행 하나의 값이라 시드 강건성을 보이지 못했고, 누적 아이템 약 320종은 GPT-4o에서만 나와 모델 이식성이 약하다(같은 실험에서 Claude 3 Haiku는 약 120종). AgentSociety의 양극화 실험은 100명, 1회 실행이다. GovSim은 모델 16개를 비교해 이식성 기준에서는 가장 앞서 있다. 그러나 한 실험 안의 다섯 명이 모두 같은 모델이고 temperature 0으로 시드 5개를 돌렸다. 논문이 4.7절에서 경고한 "다른 모델과 섞일 때의 규범 표류"는 GovSim의 새 이주자 실험(GPT-4o 생존율 53.3% → 33.3%)과 비슷한 질문이다. 다만 GovSim의 이주자는 같은 GPT-4o에 "규칙을 어겨도 돈만 벌면 된다"는 역할 설명만 바꾼 에이전트라, 서로 다른 모델이 섞이는 상황은 아직 시험하지 않았다. 프롬프트 바꿔쓰기 불변성을 체계적으로 시험한 논문은 이 시리즈에 없다.

**숙제 2: null model과 비교한 시뮬레이션이 없다.** 이 서베이의 N1·N2 시험을 적용하면 가장 불편한 질문이 나온다. AgentSociety의 허리케인 실험에서 외출 비율이 70~90%에서 약 30%로 떨어지는 결과는, "경보가 오면 외출 확률을 x로 낮춘다"는 한 줄 규칙으로도 나올 수 있다. 그 규칙보다 LLM 에이전트가 실측(상륙 기간 저점 약 0.45~0.53)을 더 잘 맞혔는지가 설명력의 기준인데, 리뷰에서 읽은 그래프로는 시뮬레이션 저점이 약 0.32~0.37로 오히려 더 깊었다. PolicySim의 bandit 정책도 마찬가지이다. 학습된 Qwen2.5-3B 에이전트 대신 행동 분포만 맞춘 정적 에이전트를 넣어도 같은 정책이 나오는지 보면, 대화형 에이전트가 정책 학습에 무엇을 더했는지 가를 수 있다.

**숙제 3: physics washing에 가장 가까운 곳은 규모가 큰 시스템이다.** AgentSociety는 OpenStreetMap 도로, IDM·MOBIL 교통 모델, 거시경제 모형을 갖춘 도시에서 LLM에게 "어디에 가고 싶은가"를 묻는다. 논문이 든 공간·GIS 치장 유형과 구조가 같다. 환경 쪽 정밀함이 행동 층의 타당성을 보장하지 않는다. 반대로 GovSim처럼 환경을 일부러 단순한 수식으로 둔 연구는 이 위험이 작다. 행동 층의 결과(생존율, over-usage)가 곧 연구 대상이고 환경이 그것을 꾸미지 않기 때문이다.

**숙제 4: 정렬 편향은 방향이 하나가 아니다.** 논문은 정렬이 인공적 합의와 갈등 회피를 만든다고 쓴다. 그런데 GovSim에서는 13개 모델 중 8개가 평균 2개월 안에 공유 자원을 무너뜨렸다. 협조적인 말투가 협조적인 결과를 보장하지 않는다는 뜻이다. Li et al.(2025a)이 말한 "말보다 행동"의 편향이 실제로 어느 방향으로 나타나는지는 과제 구조에 따라 다를 수 있다. 정렬 효과를 Level 2의 sycophancy 한 칸에 넣기보다, 대화 표면과 행동 선택을 나눠 재야 한다. 이 서베이가 제안한 PAS와 DHI도 이 두 층을 구분해 측정할 수 있어야 쓸모가 생긴다.

## 7. 정리

| 항목 | 내용 |
|---|---|
| 핵심 아이디어 | LLM 수준의 한계가 에이전트·상호작용을 거쳐 거시 왜곡으로 번지는 Micro-to-Macro Validity Gap을 네 수준으로 정리한 비판적 서베이 |
| 문헌 | Scopus 1,266건 + 탐색 64건 → 74편(2023~2026) + 기초 문헌 20편, 1인 선별 |
| 사용 범위 | serious game은 가치 높음, 탐색 모델링은 조건부, 확증 연구는 하이브리드로만, 정밀 점 예측은 지원되지 않음 |
| 진단 지표(제안) | PAS(거절·이탈·충실도의 곱), DHI(분산 축소), $$\text{FF}_{\text{AUC}}$$, $$\tau_{1/2}(\text{PAS})$$, N1·N2 null model과 TOST |
| 한계 목록 | Average persona, 정렬 sycophancy, 생성적 과장, Fluency Fallacy, 불투명성, 데이터 부족, 시간 불안정, 비용, 적대적 오염 |
| 처방 | LLM-as-Subroutine·Policy, SLM, TPB 같은 이론 뼈대, 상태 외부화, 4층 검증(V1~V4) |
| 새 위험 | physics washing: 정밀한 환경이 검증 안 된 행동 층에 신뢰를 빌려준다(GIS 치장, 생물물리 가리기, 장부 위장) |
| 한계 | 실험 없음. 지표와 열화 모델은 모두 제안·가설이고, 핵심 사례 근거가 탐색적 연구에 기댄다 |

## References

- Taillandier, P., Zucker, J. D., Grignard, A., Gaudou, B., Huynh, N. Q., Kong, H., Drogoul, A., "From the Fluency Fallacy to the Micro-to-Macro Validity Gap: Opportunities and Pitfalls of LLMs in Social Simulation," arXiv 2025. [arXiv:2507.19364](https://arxiv.org/abs/2507.19364)
- Park, J. S., et al., "Generative Agents: Interactive Simulacra of Human Behavior," UIST 2023. [arXiv:2304.03442](https://arxiv.org/abs/2304.03442)
- Piao, J., et al., "AgentSociety: Large-Scale Simulation of LLM-Driven Generative Agents Advances Understanding of Human Behaviors and Society," arXiv 2025. [arXiv:2502.08691](https://arxiv.org/abs/2502.08691)
- Vezhnevets, A. S., et al., "Generative agent-based modeling with actions grounded in physical, social, or digital space using Concordia," arXiv 2023. [arXiv:2312.03664](https://arxiv.org/abs/2312.03664)
- Jones, C. R., Bergen, B. K., "Large language models pass a standard three-party Turing test," PNAS 2026.
- Grimm, V., et al., "Pattern-oriented modeling of agent-based complex systems: Lessons from ecology," Science 2005.
- Santurkar, S., et al., "Whose opinions do language models reflect?," ICML 2023.
- Durmus, E., et al., "Towards measuring the representation of subjective global opinions in language models," arXiv 2023. [arXiv:2306.16388](https://arxiv.org/abs/2306.16388)
- Atari, M., et al., "Which humans?," PsyArXiv 2023.
- Wang, A., Morgenstern, J., Dickerson, J. P., "Large language models that replace human participants can harmfully misportray and flatten identity groups," Nature Machine Intelligence 2025.
- La Cava, L., Tagarelli, A., "Open models, closed minds? On agents capabilities in mimicking human personalities through open large language models," AAAI 2025.
- Sharma, M., et al., "Towards understanding sycophancy in language models," arXiv 2023. [arXiv:2310.13548](https://arxiv.org/abs/2310.13548)
- Li, Y., Shirado, H., Das, S., "Actions speak louder than words: Agent decisions reveal implicit biases in language models," FAccT 2025.
- Nudo, J., et al., "Generative exaggeration in LLM social agents: Consistency, bias, and toxicity," Online Social Networks and Media 2026.
- Wu, Z., et al., "LLM-based social simulations require a boundary," ICML 2026.
- Akkil, D., et al., "Emergence World: A platform for evaluating long-horizon multi-agent autonomy," arXiv 2026.
- Alter, A. L., Oppenheimer, D. M., "Uniting the tribes of fluency to form a metacognitive nation," Personality and Social Psychology Review 2009.
- Cummings, M. L., "Automation bias in intelligent systems," IEEE Intelligent Systems 2012.
- Chopra, A., et al., "AgentTorch: Agent-based modeling with automatic differentiation," ALOE Workshop 2023.
- Ajzen, I., "The theory of planned behavior," Organizational Behavior and Human Decision Processes 1991.
- Li, Z., Wu, Q., "Let it go or control it all? The dilemma of prompt engineering in generative agent-based models," System Dynamics Review 2025.
