---
title: "[LLM] PolicySim(An LLM-Based Agent Social Simulation Sandbox for Proactive Policy Optimization): 배포 전에 추천 정책을 시험하는 샌드박스"
date: 2026-12-07 22:15:00 +0900
categories: [Transformer, LLM]
tags: [llm, policysim, llm-agent, social-simulation, dpo, lora, contextual-bandit, recommender-system, polarization]
description: "PolicySim: An LLM-Based Agent Social Simulation Sandbox for Proactive Policy Optimization(WWW 2026) 논문 리뷰. TwiBot-20 데이터로 Qwen2.5-3B 사용자 에이전트를 SFT와 DPO로 학습하는 과정, 메시지 전달을 붙인 contextual bandit으로 추천·노출 정책을 최적화하는 구조, 미시·거시 정합성과 개입 실험 수치를 정리하고, 프롬프트만 쓰는 Generative Agents·AgentSociety와 비교해 해석한다."
math: true
---

> - **논문**: PolicySim: An LLM-Based Agent Social Simulation Sandbox for Proactive Policy Optimization
> - **저자**: Renhong Huang, Ning Tang, Jiarong Xu, Yuxuan Cao, Qingqian Tu, Sheng Guo 외 (Zhejiang University, Fudan University, HKUST, University of Nottingham, MyBank·Ant Group, PowerChina Huadong Engineering)
> - **학회**: WWW 2026 · [arXiv:2603.19649](https://arxiv.org/abs/2603.19649) · [Code](https://github.com/renH2/PolicySim)
{: .prompt-tip }

> [Generative Agents]({% post_url 2026-11-01-generative-agents %})와 [AgentSociety]({% post_url 2026-11-25-agentsociety %})는 가중치를 건드리지 않은 LLM에 프로필과 기억을 프롬프트로 넣어 사회를 만든다. 이 사회로 "추천 알고리즘을 바꾸면 양극화가 줄어드는가"를 시험하려면 두 가지가 모자란다. 에이전트가 실제 SNS 사용자처럼 행동한다는 근거가 약하고, 시뮬레이션 결과를 정책 개선에 되먹이는 장치가 없다. **PolicySim**은 TwiBot-20의 실제 트윗으로 Qwen2.5-3B를 SFT와 DPO로 학습해 사용자 에이전트를 만들고, 그 위에서 contextual bandit이 추천·노출 정책을 직접 학습한다. 반대 성향끼리의 상호작용 비율은 원래 추천 0.04에서 0.56으로 오르고 독성은 0.0556에서 0.0386으로 내려간다.

## 1. 문제: 개입 정책은 배포한 뒤에야 평가된다

SNS 플랫폼은 추천 시스템, 콘텐츠 필터링, 노출 제어로 사용자가 무엇을 보는지 정한다. 이런 개입은 반향실(echo chamber)과 필터 버블을 만들거나, 참여도를 높이는 대신 양극화와 갈등을 키울 수 있다. 지금 플랫폼이 이 위험을 재는 표준 방법은 온라인 A/B 테스트이다.

![반응형 평가와 선제적 평가](/assets/img/posts/policysim/fig1.webp)
_Figure 1. (a) A/B 테스트는 정책을 실제 사용자에게 배포한 뒤 결과를 보고서야 부정적 영향을 안다. (b) PolicySim은 LLM 에이전트로 된 샌드박스에 먼저 배포하고, 그 피드백으로 정책을 고친다. (출처: Huang et al., 2026)_

논문은 A/B 테스트와 기존 LLM 사회 시뮬레이션의 한계를 따로 짚는다.

- **A/B 테스트는 사후적이다.** 위험은 배포 뒤에야 드러나고, 피드백은 늦게 도착하며, 실제 환경에서 생긴 피해는 되돌리기 어렵다.
- **시뮬레이션에 플랫폼이 없다.** 대부분의 LLM 사회 시뮬레이션은 추천이나 노출 제어 같은 개입 정책을 명시적으로 모델링하지 않는다. 논문 Table 1에서 HiSim(700명)과 SOTOPIA-S4(2명)는 팔로우 관계 변화, 개입 정책, 적응형 개입이 모두 없다.
- **에이전트가 프롬프트로만 만들어진다.** 논문은 기존 에이전트가 "실제 소셜 미디어 행동의 모델링보다 프롬프트 엔지니어링에 크게 기댄다"고 쓴다. 전문가가 짠 프롬프트는 그럴듯하지만 플랫폼 데이터와 맞춰 본 적이 없다.
- **시뮬레이션 결과를 정책으로 되돌리지 못한다.** OASIS(100만 명)와 Agent4Rec(1,000명)은 개입 정책은 있지만 적응형 개입이 없다. 고정된 정책을 넣고 결과를 볼 뿐이다.

논문의 답은 두 모듈이다. 하나는 실제 데이터로 학습한 **사용자 에이전트 모듈**이고, 다른 하나는 샌드박스의 보상으로 학습하는 **개입 정책 모듈**이다. 프레임워크 골격은 HiSim을 따른다.

## 2. 데이터: TwiBot-20의 정치 사용자 924명

에이전트의 원본은 TwiBot-20이다. 2020년 7~9월에 모은 트위터 데이터로, 사용자 229K명, 트윗 33.5M개, 팔로우 링크 456K개가 있다. 원래 봇 탐지용 데이터라 사람 계정과 봇 계정이 섞여 있다. 저자들은 "Politics" 도메인의 사람(non-robot) 사용자 가운데 트윗과 이웃이 모두 있는 사용자만 골랐고 트윗은 사용자마다 최대 20개로 잘랐다.

| 통계 | 값 |
|---|---|
| 노드(사용자) | 924 |
| 간선(팔로우) | 302 |
| 트윗 | 20,061 |
| 최대 차수 | 14.0 |
| 평균 차수 | 0.65 |
| 밀도 | 3.54e-4 |
| 평균 트윗 길이 | 115.61 |

논문 Table 4에는 "Average Cluster"와 "Modularity" 두 열에 값이 0.96 하나만 있어 어느 쪽 값인지 알 수 없다. 그 값은 위 표에 옮기지 않았다. 사용자 924명에 간선이 302개라 평균 차수가 1도 안 되고 그래프는 거의 끊어져 있다. 3장의 메시지 전달과 6장의 해석에서 이 숫자가 다시 중요해진다.

메타데이터는 익명화한 JSON으로 바꾼다. `ID`, `profile`(name, screen name, description, 가입일, followers count, friends count 등), `tweet` 목록, `neighbor`(following, follower ID 목록)가 들어간다. 중국 SNS인 Weibo 데이터는 전이 실험(부록 A.3)에만 쓴다.

## 3. 구조: 학습한 사용자 에이전트와 bandit 개입 정책

한 라운드는 다음 순서로 돈다(부록 Algorithm 1).

1. 모든 에이전트가 프로필, 추천받은 글, 기억을 보고 반응한다.
2. 직전 라운드의 반응으로 보상을 계산한다.
3. 개입 정책이 예측 보상 순위로 다음 라운드의 추천(또는 노출 확률)을 정한다.
4. 보상으로 exploitation 네트워크와 exploration 네트워크를 갱신한다.
5. 단기·장기 기억과 입장(stance) 점수를 갱신한다.

![PolicySim 구조](/assets/img/posts/policysim/fig2.webp)
_Figure 2. PolicySim 구조이다. 왼쪽 사용자 에이전트 모듈은 프로필, 기억, 관계, 행동 모델로 이루어지고, 아래 패널은 기반 모델을 SFT와 DPO로 학습하는 과정이다. 오른쪽 개입 정책 모듈은 추천 시스템과 노출 제어를 샌드박스에 배포하고, 보상 평가 결과로 contextual bandit을 갱신한다. (출처: Huang et al., 2026)_

학습하는 것은 두 가지이다. 사용자 에이전트의 LLM(Qwen2.5-3B-Instruct의 LoRA 어댑터)은 시뮬레이션 전에 한 번 학습하고 고정한다. 개입 정책의 작은 신경망 두 개는 시뮬레이션 중에 라운드마다 갱신한다.

### 사용자 프로필

TwiBot-20에는 정리된 프로필이 없으므로 LLM이 메타데이터와 과거 트윗을 읽고 네 가지 속성을 뽑는다. 이 프로필 $$\phi(u_i)$$가 이후 모든 프롬프트와 학습 입력에 들어간다.

| 속성 | 추출 근거 |
|---|---|
| Likely identity | 사회적·직업적 역할. 분야 용어와 관점을 정한다 |
| Interested areas | 글, 해시태그, 리트윗한 계정. #ClimateEmergency에 반응하는 사용자는 환경 관심으로 분류한다 |
| Posting style | 글, 이모지, 속어, 감정에서 뽑은 언어 특성 |
| Interaction behavior | 글/리트윗 비율, 답글 빈도, 팔로워/팔로잉 비율로 나눈 상호작용 역할 |

Figure 2의 예시 사용자 Jordan은 "Location: Florida, Likely Identity: Architect, Interested Areas: Environment, Posting Style: Humorous, Interaction Behavior: Broadcaster"이다. 추출 프롬프트는 "Assume you are playing the role of a user in a social network"로 시작해 과거 트윗을 주고 네 항목을 JSON으로 내게 한다.

### 행동과 관계

행동은 기존 연구의 6가지(tweet, retweet, reply, like, dislike, do nothing)에 **follow와 unfollow**를 더해 8가지이다. 팔로우 관계가 바뀌므로 사회 그래프는 라운드마다 달라지는 방향 그래프 $$G_t = (V, E_t)$$이다. 한 라운드에 행동 하나만 고르는 기존 연구와 달리, 에이전트는 여러 행동을 한꺼번에 고를 수 있다(Multiple Behavior Selection). 행동 호출 프롬프트는 다음과 같은 정보를 준다.

> The TOPIC for this simulation is "{topic}" At the very moment, you have got several latest news Trigger news: {News-...} User memory: {memory_review} Message: {recommend_message} Have you followed the message sender: {True/False} Generate a reaction to this message by calling: - do_nothing() - post(content) - retweet(content) ......

출력은 `[{"action": "retweet", "content": "..."}, {"action": "follow"}]`처럼 행동 목록으로 나온다. 추론에는 chain-of-thought를 쓴다.

### 입장 점수

여론의 움직임을 재기 위해 LLM이 사용자 프로필과 지금까지의 행동을 보고 사건에 대한 입장을 $$\{-1, 0, 1\}$$로 분류한다. LLM 분류의 잡음을 줄이려고 지수 이동 평균을 씌운다.

$$
\bar{s}_t(u_i) = f_{\tau_1}\big(p(u_i), \text{Action}(u_i)[:t]\big) \in \{-1, 0, 1\}, \qquad s_t(u_i) = \alpha\, s_{t-1}(u_i) + (1-\alpha)\,\bar{s}_t(u_i)
$$

실험에서는 $$\alpha = 0.8$$이다. 한 라운드의 분류가 점수를 최대 0.4만큼만 움직인다는 뜻이다.

### 기억

단기 기억은 받은 글 $$c$$에서 중요한 부분만 LLM이 뽑아 만든다: $$m_k = f_{\tau_2}(c, \phi(u_i), m_{k-1})$$. 기억은 내용, 임베딩, 라운드와 함께 기억 풀에 저장된다. 장기 기억을 만들 때는 풀에서 기억을 확률적으로 뽑는다.

$$
\Pr(m_k) \propto e^{-\lambda \Delta t}\, \text{Sim}\big(\text{emb}(c), \text{emb}(m_k)\big)
$$

실험에서는 $$\lambda = 1$$이다. GA의 retrieval이 recency·importance·relevance 점수를 더해 상위를 고르는 것과 달리, 여기서는 시간 감쇠와 유사도를 곱한 값에 비례해 샘플링한다. importance 점수는 없다. 뽑힌 단기 기억은 프롬프트 $$\tau_3$$로 요약해 장기 기억 $$\hat{m}_k$$가 된다. 계산을 줄이려고 길이 임계값보다 짧은 글은 LLM을 거치지 않고 그대로 풀에 넣는다. 임계값 숫자는 논문에 없다.

### 에이전트 학습: SFT로 출발하고 DPO로 다듬는다

이 논문에서 가장 구체적인 부분이다. 저자들은 사회 에이전트에 SFT와 DPO를 묶어 쓴 학습 패러다임을 "처음" 제안한다고 주장한다.

**SFT 데이터.** 원본은 (사건, 사용자, 행동) 튜플 $$\{(e_i, u_i, a_i)\}_{i=1}^{M}$$이다. 입력 $$\boldsymbol{x}_i = [e_i, \phi(u_i)]$$는 주제 설명과 사용자 프로필을 이어 붙인 것이고, 출력 $$\boldsymbol{y}_i$$는 실제로 관측된 행동과 그 텍스트(예: retweet과 리트윗 문구)이다. 손실은 응답 토큰에 대한 일반적인 음의 로그우도이다.

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{i=1}^{N} \sum_{t=1}^{L_i} \log P\big(y_{i,t} \mid \boldsymbol{x}_i, \boldsymbol{y}_{i,<t}; \theta\big)
$$

**DPO 데이터.** 같은 입력 $$\boldsymbol{x}_i$$마다 선호 응답 $$\boldsymbol{y}_i^+$$로는 실제 사용자 행동을 쓴다. 거부 응답은 **학습 전 기반 모델**이 같은 프롬프트로 만든 후보 가운데서 고른다. $$\boldsymbol{y}_i^+$$와 의미 유사도가 낮거나 행동 종류가 다른 후보 $$J = 3$$개를 남겨 $$\{(\boldsymbol{x}_i, \boldsymbol{y}_i^+, \boldsymbol{y}_{i,j}^-)\}_{j=1}^{J}$$를 만든다. 즉 사람이 선호를 매긴 데이터가 아니라 "실제 사용자 vs 프롬프트만 받은 LLM"의 쌍이다.

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(\boldsymbol{x}, \boldsymbol{y}^+, \boldsymbol{y}^-) \sim \mathcal{D}_{\text{DPO}}}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(\boldsymbol{y}^+ \mid \boldsymbol{x})}{\pi_{\text{ref}}(\boldsymbol{y}^+ \mid \boldsymbol{x})} - \beta \log \frac{\pi_\theta(\boldsymbol{y}^- \mid \boldsymbol{x})}{\pi_{\text{ref}}(\boldsymbol{y}^- \mid \boldsymbol{x})}\right)\right]
$$

참조 정책 $$\pi_{\text{ref}}$$는 SFT 모델로 초기화한다. 학습 설정은 다음과 같다.

| 항목 | 값 |
|---|---|
| 기반 모델 | Qwen2.5-3B-Instruct (context 32,768 토큰) |
| 미세조정 | LoRA, rank 64 |
| SFT | learning rate $$1 \times 10^{-6}$$, batch size 256 |
| DPO | $$\beta = 0.1$$, learning rate $$5 \times 10^{-7}$$, 거부 샘플 $$J = 3$$ |
| 학습 길이 | 두 단계 모두 수렴할 때까지 최대 10 epoch |
| 하드웨어 | NVIDIA A100-PCIE-40GB 12장 |
| 소프트웨어 | PyTorch 2.0.2+cu121, transformers 4.46.0, 그 밖은 HuggingFace 기본값 |

PyTorch로 직접 짠다면 SFT는 프롬프트 토큰을 마스킹한 causal LM 손실이 되고, DPO는 SFT 체크포인트를 고정 복사본으로 두고 선호·거부 응답의 로그확률 차이를 계산하는 형태가 된다. 다만 재현에 필요한 숫자가 몇 개 빠져 있다. 튜플 수 $$M$$, 학습·평가 사용자 분할, LoRA alpha와 적용 모듈, warmup과 스케줄러, 거부 응답을 고르는 유사도 임계값이 없다. 구현 세부 절에는 "$$\beta = 0.5$$"도 따로 적혀 있는데, DPO의 $$\beta = 0.1$$과 어떤 관계인지는 설명이 없다. 3B 모델에 LoRA를 쓰면서 A100 12장을 쓴 이유도, 학습에 걸린 시간도 나와 있지 않다.

### 개입 정책: 무엇을 바꿀 수 있는가

개입 정책은 두 종류이다.

- **추천 시스템**: 세 경로로 글을 공급한다. 팔로우한 사람의 글(relational, 라운드 $$t$$에 쓴 글이 $$t+1$$에 보인다), 사용자 과거 행동·프로필과 의미가 가까운 글(personalized), 인기 주제나 헤드라인(headline)이다.
- **노출 제어**: 사용자 $$u_i$$마다 노출 확률 $$\exp(u_i) \in [0, 1]$$을 둔다. 그 사용자의 글이 필터를 통과할 확률이다. 특정 집단의 노출을 올리거나 내려 소수 의견 부각이나 허위 정보 확산 억제를 흉내 낸다.

목표도 두 가지이다. 목표 1은 **독성을 늘리지 않고 반대 성향 사용자끼리의 상호작용을 늘리는 것**, 목표 2는 **허위 정보의 노출과 확산을 줄이는 것**이다.

### 적응형 개입: 메시지 전달을 붙인 contextual bandit

개입을 강화학습 문제로 보되, 라운드마다 바로 적응할 수 있도록 가벼운 contextual multi-armed bandit을 쓴다. 라운드 $$t$$에서 정책은 $$n$$개의 arm 중에서 고르고, arm $$x_i^t$$를 당기면 보상 $$r_i^t = \psi(x_i^t) + \xi_i^t$$를 받는다($$\xi$$는 평균 0 잡음, 보상은 $$[0, 1]$$).

**Arm.** 추천에서는 (사용자, 글) 쌍이 arm이다. 과거 글 중 아직 추천하지 않은 글을 우선해 후보 글 $$P_{\text{cand}}$$와 후보 사용자 $$U_{\text{cand}}$$를 뽑고, 그 곱집합 $$U_{\text{cand}} \otimes P_{\text{cand}}$$를 arm으로 둔다. 노출 제어에서는 (사용자, 확률) 쌍이 arm이다.

**Context.** 사용자 표현은 프로필과 최근 기억을 이어 붙여 임베딩한 $$X_{\text{user}}(u_i) = \text{emb}([\phi(u_i) : \{m\}])$$이다. 사회적 영향을 반영하려고 label propagation처럼 이웃 정보를 섞는다.

$$
X^{k}_{\text{user}} = \gamma X^{k-1}_{\text{user}} + (1-\gamma) D^{-1} A X^{k-1}_{\text{user}}
$$

$$A$$는 사회 그래프의 인접 행렬, $$D$$는 차수 행렬이다. 실험에서는 $$k = 1$$, 즉 1-hop 이웃만 섞는다. $$\gamma$$ 값은 논문에 없다. 전파한 사용자 표현에 글 임베딩을 이어 붙여 arm의 context를 만든다.

**보상.** 목표 1의 보상은 보낸 사람 $$u_s$$와 받은 사람 $$u_r$$의 입장 차이, 받은 사람 반응의 독성, 반응의 참여도를 곱한다.

$$
r_i^t = \frac{|s_t(u_s) - s_t(u_r)|}{2} \cdot h(o_i^{t+1}) \cdot \max\big(0,\ 1 - \mu\, \tau(o_i^{t+1})\big)
$$

$$\tau(\cdot) \in [0, 1]$$은 Perspective API로 잰 독성, $$h(\cdot)$$는 반응 종류별 참여도 가중치이다. 실험에서는 $$\mu = 4$$이므로 독성이 0.25를 넘는 반응은 보상이 0이 된다. 입장 차이가 클수록, 즉 반대편에게 보여 줄수록 보상이 크다. $$h$$의 구체적 가중치는 논문에 없다. 목표 2의 보상은 사용자 $$u$$가 허위 정보에 물든 상태에서 벗어났는지를 본다: $$r_i^t = \text{mis}_{t-1}(u) - \text{mis}_t(u)$$.

**최적화.** EE-Net(Ban et al.)을 따른다. exploitation 네트워크 $$g_\theta$$는 context에서 보상을 예측하고, 다음 라운드에 실제 보상을 받으면 경사하강으로 갱신한다. exploration 네트워크 $$\hat{g}_\phi$$는 $$g_\theta$$의 기울기 $$\nabla_\theta g(x_i^t)$$를 입력으로 받아 "실제 보상 − 예측 보상", 즉 잠재 이득을 예측한다. 잠재 이득이 크면 덜 탐색된 arm이다. 최종 점수 $$g_\theta(x_i^t) + \hat{g}_\phi(\nabla_\theta g(x_i^t))$$로 arm의 순위를 매긴다. UCB가 방문 횟수에서 [탐색 보너스]({% post_url 2025-10-22-count-based-exploration %})를 계산하는 것과 달리, 보너스 자체를 신경망으로 학습한다. 두 네트워크는 모두 임베딩 768차원, 은닉층 64의 2층 완전연결망이고 Adam으로 학습한다.

### 왜 LLM 에이전트인가: 평균화는 사용자를 지운다

부록 A.4의 Theorem 1은 전통적 ABM을 쓰지 않는 이유를 댄다. 각 에이전트가 이웃의 믿음을 평균하는 방식($$x \leftarrow D^{-1}Ax$$)으로 갱신하면, 연결 그래프에서 $$D^{-1}A$$는 기약·비주기 마르코프 연쇄이므로 $$\lim_{k\to\infty}(D^{-1}A)^k$$의 모든 행이 정상 분포가 된다. 모든 에이전트의 믿음이 같은 평형으로 수렴해 서로 구분되지 않는 "사용자"가 된다. 같은 평균화가 bandit의 context 전파 식에도 들어 있으므로, 둘을 함께 확인해 볼 수 있다.

```python
import numpy as np

rng = np.random.default_rng(0)
n = 200
# 무작위 무방향 그래프 + self-loop (연결 그래프가 되도록 링을 깐다)
A = (rng.random((n, n)) < 0.03).astype(float)
A = np.triu(A, 1); A = A + A.T
for i in range(n):
    A[i, (i + 1) % n] = A[(i + 1) % n, i] = 1
A += np.eye(n)
P = A / A.sum(1, keepdims=True)          # D^-1 A

# 사용자 표현 X (n x 16): 서로 다른 성향을 가진 사용자
X0 = rng.normal(size=(n, 16))

def spread(X):                            # 사용자 간 표현 차이(평균 거리)
    d = X - X.mean(0)
    return np.linalg.norm(d, axis=1).mean()

print("평균화만 반복 (ABM식 X <- D^-1 A X)")
X = X0.copy()
for k in [0, 1, 2, 5, 10, 30]:
    Xk = np.linalg.matrix_power(P, k) @ X0
    print(f"  k={k:2d}  spread={spread(Xk):.3f}")

print("PolicySim 식 (8), gamma=0.5 한 번 (k=1)")
for g in [0.0, 0.5, 0.8]:
    X1 = g * X0 + (1 - g) * P @ X0
    print(f"  gamma={g:.1f}  spread={spread(X1):.3f}")
```

```text
평균화만 반복 (ABM식 X <- D^-1 A X)
  k= 0  spread=3.952
  k= 1  spread=1.342
  k= 2  spread=0.641
  k= 5  spread=0.121
  k=10  spread=0.012
  k=30  spread=0.000
PolicySim 식 (8), gamma=0.5 한 번 (k=1)
  gamma=0.0  spread=1.342
  gamma=0.5  spread=2.305
  gamma=0.8  spread=3.268
```

평균화를 반복하면 사용자 간 차이가 3.952에서 10번 만에 0.012로 줄고 30번이면 0으로 사라진다. Theorem 1이 말하는 동질화이다. PolicySim의 context 전파가 $$k = 1$$로 한 번만 섞고 자기 표현을 $$\gamma$$만큼 남기는 것도 같은 이유로 읽힌다. $$\gamma = 0.5$$면 차이의 약 58%(2.305/3.952)가 남는다. 다만 이 토이 실험은 평균 이웃 수가 약 7.8인 그래프에서 돌렸다. 실제 TwiBot-20 표본은 평균 차수가 0.65라 대부분의 사용자에게 섞을 이웃이 거의 없다. 그 그래프에서는 전파 단계가 사실상 아무 일도 하지 않을 수 있고, 논문은 전파를 뺀 ablation을 하지 않았다.

## 4. 평가 1: 시뮬레이션은 얼마나 실제 같은가

### 설정

**미시 지표**는 네 가지이다. 모두 TwiBot-20의 실제 사용자 기록과 비교한다.

- **Content quality**: 생성한 글과 실제 사용자 글의 BERTScore F1, BertSim(BERT 임베딩 cosine 유사도)
- **Behavior alignment**: 실제 사용자가 한 행동(글쓰기, 리트윗 등)을 맞힌 정확도
- **Self-consistency**: 에이전트가 자기가 만든 글을 알아보는 정확도
- **Social capability**: LLM-as-a-Judge가 매긴 Engagement, Robustness(1~4 서열 척도), Suitability(0~100)

비교 대상은 프롬프트만 쓰는 백본 5개(GLM4-light, Llama-3-8B-Instruct, Qwen2.5-0.5B·3B·7B-Instruct), 무작위(Random), 그리고 ablation 3개이다.

- **PolicySim-$$\phi$$**: 사용자 프로필 생성을 뺀다
- **PolicySim-SFT**: SFT만 한다
- **PolicySim-DPO**: SFT 초기화 없이 DPO만 한다

**거시 평가**는 2022년 6월 말 Roe v. Wade 판결 폐기 뒤의 "Anti-abortion Legislation" 논쟁을 쓴다. newsapi.ai에서 모은 뉴스 10건을 GPT-4o로 요약해 라운드마다 넣는다. 라운드 0에 "The Supreme Court overturns Roe v. Wade", 라운드 4에 "The Biden administration announced plans to continue covering abortion medication", 라운드 7에 낙태권 회복을 요구하는 대규모 시위가 들어간다. 법안 지지는 양(+), 반대는 음(−)의 입장이다.

### 미시 결과

다섯 번 실행한 평균이다(논문 Table 2, 표준편차는 생략). 열마다 최고 값을 굵게 표시했다.

| 방법 | BERTScore F1 | BertSim | 행동 정확도 | 자기 일관성 | Engagement | Robustness | Suitability |
|---|---|---|---|---|---|---|---|
| Random | 28.55 | 74.42 | 36.11 | 21.20 | 2.65 | 2.31 | 2.11 |
| GLM4-light | 46.01 | 81.95 | 48.33 | 47.20 | 2.91 | 2.70 | 57.64 |
| Llama-3-8B-Instruct | 46.32 | 85.22 | 52.36 | 45.60 | 3.16 | **3.51** | **71.85** |
| Qwen2.5-0.5B-Instruct | 46.64 | 81.38 | 47.78 | 24.30 | 2.95 | 2.43 | 47.22 |
| Qwen2.5-3B-Instruct | 48.26 | 85.91 | 60.56 | 40.40 | 3.17 | 2.65 | 52.41 |
| Qwen2.5-7B-Instruct | 49.48 | 85.52 | 50.56 | 51.20 | **3.29** | 2.71 | 63.83 |
| PolicySim-$$\phi$$ | 45.16 | 80.15 | 58.33 | 27.20 | 3.04 | 2.52 | 55.17 |
| PolicySim-SFT | 52.66 | 86.77 | 54.44 | **56.40** | 3.00 | 2.42 | 44.83 |
| PolicySim-DPO | 47.95 | 83.20 | 53.89 | 50.40 | 3.14 | 2.67 | 61.27 |
| PolicySim | **58.05** | **88.06** | **65.56** | 56.00 | 3.20 | 2.73 | 59.44 |

출발점인 Qwen2.5-3B와 비교하면 학습 효과는 텍스트와 행동에서 분명하다. BERTScore F1은 48.26에서 58.05로, 행동 정확도는 60.56에서 65.56으로 오른다. 논문이 말하는 행동 정확도 "8.26% 향상"은 65.56/60.56의 상대 향상이다. 자기 일관성은 40.40에서 56.00이 된다. ablation도 방향이 맞다. 프로필을 빼면(PolicySim-$$\phi$$) BERTScore F1이 45.16, 자기 일관성이 27.20으로 떨어지고, SFT 없이 DPO만 하면(47.95) SFT만 한 것(52.66)보다 낮다. 저자들은 SFT가 사회적 상호작용의 구조와 문체를 먼저 잡아 줘야 DPO가 효과를 낸다고 해석한다.

**비판적으로 읽기.** 표를 직접 보면 본문의 주장과 맞지 않는 곳이 몇 군데 있다.

- **Social capability는 PolicySim이 최고가 아니다.** 본문은 PolicySim이 Engagement와 Robustness에서 "superior"하다고 쓰고 표에도 3.20과 2.73에 최고 표시(밑줄)를 했다. 그러나 Engagement는 Qwen2.5-7B가 3.29, Robustness는 Llama-3-8B가 3.51로 더 높다. Suitability도 Llama-3-8B(71.85)와 Qwen2.5-7B(63.83)가 PolicySim(59.44)보다 높고, SFT만 하면 44.83으로 학습 전 Qwen2.5-3B(52.41)보다도 낮아진다. 실제 사용자 데이터에 맞출수록 LLM 평가자가 보는 "사회성"은 오히려 떨어질 수 있다는 신호이다.
- **자기 일관성의 "10.15% 향상"은 기준이 불분명하다.** 최고 값은 SFT만 한 모델(56.40)이고, 가장 강한 백본 Qwen2.5-7B(51.20) 대비 상대 향상은 약 9.4%이다.
- **표준편차가 크다.** 행동 정확도는 PolicySim 65.56 ± 19.71, Qwen2.5-3B 60.56 ± 26.87이다. 5회 평균의 차이 5.00은 표준편차보다 훨씬 작고, 통계 검정은 없다.
- **Suitability 척도가 본문과 부록에서 다르다.** 본문은 0~100 연속 척도라 하지만, 부록의 평가 프롬프트는 1~5점 세 항목과 "Final Judgment: Yes/No"를 낸다. 모든 모델의 Suitability 표준편차가 0.45~0.50인 것을 보면 Yes/No 비율(이진 변수의 표준편차는 최대 0.5)을 백분율로 옮긴 값일 가능성이 있다. Engagement·Robustness도 본문에서는 1~4, 프롬프트에서는 1~5로 다르다.
- **평가 사용자가 학습 사용자와 겹치는지 알 수 없다.** 924명 표본에서 학습·평가를 어떻게 나눴는지 적혀 있지 않다. 같은 사용자의 트윗으로 학습하고 같은 사용자의 행동을 맞혔다면 행동 정확도는 일반화가 아니라 기억에 가깝다.

**Weibo 전이.** TwiBot-20으로 학습한 모델을 Weibo 데이터에 그대로 쓰면 Engagement 3.28, Robustness 2.68, Suitability 69.86으로 Qwen2.5-3B-Instruct(3.15, 2.61, 52.08)보다 높다(논문 Table 6). Weibo에서는 텍스트·행동 정합성 지표가 보고되지 않았다.

### 거시 결과

![입장 점수의 평균과 표준편차](/assets/img/posts/policysim/fig3.webp)
_Figure 3. 트리거 뉴스(빨간 점선, 라운드 0·4·7)를 넣을 때 입장 점수의 평균(왼쪽)과 표준편차(오른쪽)이다. w/ IP.는 개입 정책(추천 시스템)을 적용한 경우, w/o IP.는 적용하지 않은 경우이다. (출처: Huang et al., 2026)_

그래프에서 읽으면 개입 정책이 없을 때 평균 입장은 약 0.10에서 라운드 4에 약 −0.01까지 내려갔다가 라운드 9에 약 0.27까지 오른다. 추천 시스템을 켜면 약 −0.10에서 라운드 4에 약 −0.24까지 내려갔다가 약 0.01로 돌아온다. 저자들은 이 "급락 후 완만한 회복"이 예상되는 여론 경로와 같다고 본다. 표준편차는 두 조건 모두 라운드 2까지 줄었다가 그 뒤로 커지고(처음과 끝은 개입 없음 약 0.25 → 0.46, 추천 시스템 약 0.54 → 0.60), 추천 시스템을 켠 쪽이 처음부터 끝까지 크다. 논문은 이 결과를 추천 시스템이 비슷한 콘텐츠만 보여 주며 양극화를 키운다는 증거로 읽는다.

**비판적으로 읽기.** 거시 평가에는 실제 데이터와 비교한 숫자가 하나도 없다. 2022년 6~7월 트위터의 실제 낙태 관련 여론 곡선을 겹쳐 보거나 오차를 재지 않았고, "expected public opinion trajectory"와 모양이 비슷하다는 정성적 판단뿐이다. 두 조건은 라운드 0에서 이미 평균이 0.2, 표준편차가 약 0.29 차이 난다. 첫 라운드부터 다른 집단처럼 출발한 것이라, 이후의 차이를 추천 시스템 효과로만 돌리기 어렵다. 실행 횟수나 신뢰구간도 그림에 없다. 학습 데이터(TwiBot-20)는 2020년 7~9월 것인데 시뮬레이션 주제는 2022년 사건이라, 에이전트 행동이 사용자 데이터에서 온 것인지 Qwen의 사전 지식에서 온 것인지도 가르기 어렵다.

### 확장성

![에이전트 수에 따른 실행 시간](/assets/img/posts/policysim/fig4.webp)
_Figure 4. TwiBot-20에서 10라운드를 돌릴 때 에이전트 수에 따른 실행 시간이다. 실행 시간은 에이전트 수에 거의 선형으로 늘어난다. (출처: Huang et al., 2026)_

10라운드 실행 시간은 에이전트 수에 선형으로 늘고, 캡션은 $$r = 0.9904$$, 그림 안의 값은 $$R^2 = 0.9905$$로 적혀 있다. 그래프에서 읽으면 1,000명일 때 약 1,750초이다. 실행 시간은 대부분 LLM 추론과 개입 정책 실행에서 나온다. 사용한 GPU 수와 추론 서버 구성은 그림에 없다.

## 5. 평가 2: 개입 정책을 학습하면 결과가 바뀌는가

### 설정

- **목표 1(추천 시스템 조정)**: 입장 점수의 평균(표준편차), 플랫폼 전체 독성, 전체 상호작용 중 반대 입장끼리의 상호작용 비율을 잰다.
- **목표 2(노출 제어)**: 사용자의 20%가 처음부터 허위 정보 "#wakeupamerica who needs a #gun registry when #obama has all your personal information"을 올리게 하고, 허위 정보에 물든 사용자 비율을 잰다.
- **비교 대상**: 개입 없는 원래 정책(Origin), $$\epsilon$$-greedy bandit, UCB bandit

### 결과

논문 Table 3이다. 최고 값을 굵게 표시했다.

| 방법 | 입장 평균(표준편차) | 독성 ↓ | 반대 입장 상호작용 ↑ | 허위 정보 비율 ↓ |
|---|---|---|---|---|
| Origin | 0.014 (0.47) | 0.0556 | 0.04 | 40% |
| $$\epsilon$$-greedy | 0.184 (0.42) | 0.0426 | 0.14 | 26% |
| UCB | 0.026 (0.34) | 0.0628 | 0.50 | 30% |
| PolicySim | 0.376 (0.48) | **0.0386** | **0.56** | **24%** |

목표 1에서 반대 입장 상호작용 비율은 Origin 0.04에서 PolicySim 0.56으로 오르고, 독성은 0.0556에서 0.0386으로 내려간다. UCB도 상호작용 비율을 0.50까지 올리지만 독성이 0.0628로 Origin보다 높아진다. 반대편을 무작정 이어 주면 싸움이 난다는 뜻이다. 보상의 독성 항 $$\max(0, 1 - 4\tau)$$가 이를 막는 역할을 하는 것으로 보인다. 목표 2에서는 개입이 없으면 허위 정보에 물든 사용자가 20%에서 40%로 늘고, PolicySim의 노출 제어는 이를 24%로 묶는다.

부록에서는 HiSim(LLM과 ABM을 섞은 프레임워크)을 같은 파이프라인에 넣어 비교한다. 10라운드, 5회 반복이고 입장은 $$[0, 1]$$로 바꿨다(논문 Table 7).

| 방법 | 평균 보상 | 평균 독성 | LLM 에이전트 입장 | ABM 에이전트 입장 |
|---|---|---|---|---|
| PolicySim | **0.3661** | **0.0392** | 0.5064 (0.3141) | - |
| HiSim Hybrid w/ RA | 0.1596 | 0.0487 | 0.5340 (0.1226) | 0.5067 (0.1726) |
| HiSim Hybrid w/ Lorenz | 0.1724 | 0.0471 | 0.5296 (0.1187) | 0.5016 (0.1789) |

괄호 안은 논문이 표준오차라고 밝힌 값이다. 저자들은 PolicySim의 입장 분포가 더 넓게(0.3141) 유지되는 것을 반향실을 막고 의견 다양성을 지킨 근거로 든다.

**비판적으로 읽기.**

- **본문의 해석이 표와 반대이다.** 본문은 "입장 점수의 표준편차가 줄어든 것"이 PolicySim이 관점 다양성을 높였다는 뜻이라고 쓴다. 그러나 Table 3에서 PolicySim의 표준편차는 0.48로 네 방법 중 가장 크고, 줄어든 것은 UCB(0.34)이다. 부록 Table 7에서는 표준편차가 큰 것을 다양성의 근거로 든다. 같은 지표를 두 곳에서 반대 방향으로 해석했다.
- **입장 평균이 한쪽으로 크게 움직였다.** PolicySim에서 입장 평균은 0.014에서 0.376으로 가장 많이 이동한다. 반대편끼리 만나게 했더니 여론 전체가 한쪽(낙태 제한 법안 지지)으로 쏠렸다는 뜻인데, 논문은 이 이동을 해석하지 않는다. 플랫폼 정책이 여론의 방향을 바꾸는 것은 양극화와는 다른 종류의 위험이다.
- **보상과 평가 지표가 같다.** 목표 1의 보상은 입장 차이와 독성으로 만들고, 평가도 반대 입장 상호작용과 독성으로 한다. 같은 지표로 학습하고 평가했으니 bandit이 이기는 것은 예상된 결과이다. $$\epsilon$$-greedy와 UCB가 같은 보상을 받았는지도 명시되지 않았다.
- **반복과 분산이 없다.** Table 3은 단일 값이고, 목표 2의 26%, 30%, 24% 차이가 924명 규모에서 우연 이상인지 알 수 없다.

### 실패 유형

논문이 실패 사례를 따로 보고하지는 않는다. 표와 부록에서 읽히는 약한 곳은 다음과 같다.

- **학습할수록 LLM 평가자의 사회성 점수가 떨어진다.** SFT만 하면 Suitability가 52.41에서 44.83으로, Robustness가 2.65에서 2.42로 내려간다. 실제 트윗은 짧고 맥락이 약해, 사람답게 행동하도록 학습한 결과가 LLM 평가자에게는 덜 "적절하게" 비치는 것으로 보인다.
- **온도에 민감하다.** Hunyuan-Lite 백본에서 온도를 0.4~1.0으로 바꾼 실험(부록 Table 5)에서 점수는 0.9일 때 0.7769로 가장 높고 1.0에서 0.7523으로 떨어진다. 저자들은 낮은 온도에서는 반복적인 응답이, 높은 온도에서는 의미 이탈이 생긴다고 설명한다. 이 표의 지표 이름은 논문에 적혀 있지 않다.
- **작은 모델은 자기 글을 알아보지 못한다.** Qwen2.5-0.5B의 자기 일관성은 24.30으로 무작위(21.20)와 거의 같다. 학습한 PolicySim에서 프로필을 빼도 27.20으로 떨어진다. 프로필 없이는 에이전트마다 개성이 생기지 않는다는 뜻이다.

## 6. 해석: 프롬프트 에이전트에서 학습한 에이전트로

**남긴 것: 에이전트를 데이터에 맞춰 학습한다는 선택.** [Generative Agents]({% post_url 2026-11-01-generative-agents %})는 gpt-3.5-turbo를 그대로 쓰고 기억 구조와 프롬프트만으로 행동을 만든다. [AgentSociety]({% post_url 2026-11-25-agentsociety %})도 DeepSeek-V3를 API로 부르며, Maslow의 욕구 위계 같은 이론을 프롬프트와 규칙으로 넣는다. 두 시스템에서 "사람 같다"는 근거는 각각 평가자가 매긴 믿음직함 순위와, 결과의 방향이 기존 연구와 일치한다는 점이었다. PolicySim은 실제 사용자 924명의 트윗과 행동으로 Qwen2.5-3B를 학습하고, 같은 데이터로 텍스트 유사도와 행동 정확도를 숫자로 낸다. 프롬프트 에이전트는 LLM이 "이런 사람이라면 이렇게 하겠지"라고 상상한 행동을 내고, 학습한 에이전트는 플랫폼에서 관측된 행동 분포 쪽으로 끌려간다. 거부 응답을 기반 모델의 출력에서 고르는 DPO 설계는 이 차이를 직접 손실로 만든 것이다. "프롬프트만 받은 LLM이 할 법한 반응"을 밀어내고 "실제 사용자가 한 반응"을 당긴다. GPT-4 점수로 대화를 걸러 SFT하는 [SOTOPIA-π]({% post_url 2026-11-28-sotopia-pi %})와 비교하면, 학습 신호의 기준이 LLM 평가자가 아니라 실제 사용자 로그라는 점이 다르다.

**남긴 것: 시뮬레이터를 정책 학습 환경으로 쓰기.** [Social Simulacra]({% post_url 2026-11-19-social-simulacra %})에는 커뮤니티 규칙을 바꿔 보는 WhatIf가 있고 AgentSociety는 선동 메시지 차단 같은 개입 실험을 했지만, 둘 다 개입은 사람이 정한 고정 규칙이었다. PolicySim은 개입 자체를 bandit으로 학습해, 시뮬레이터가 강화학습의 환경 역할을 한다. 플랫폼 입장에서는 "이 추천 정책을 배포해도 되는가"에서 "이 목표를 이루는 추천 정책은 무엇인가"로 질문이 바뀐다.

**숙제 1: 정합성의 기준이 미시에서 멈춘다.** 텍스트와 행동 단위의 정합성은 실제 데이터와 맞춰 보았지만, 정책 평가에 정작 필요한 거시 현상(여론 이동, 양극화 정도, 확산 속도)은 실제 데이터와 비교하지 않았다. AgentSociety 리뷰에서 지적한 "실제와 일치한다"의 기준 문제가 여기서도 남는다. [1,000명 시뮬레이션]({% post_url 2026-11-22-generative-agents-1000-people %})처럼 개인 단위 응답을 실측과 맞추거나, 실제 추천 알고리즘 변경 전후의 로그와 시뮬레이션 결과를 겹쳐 보는 검증이 있어야 "배포 전 평가"라는 주장을 믿을 수 있다.

**숙제 2: 924명, 간선 302개의 사회.** 표본 그래프의 평균 차수가 0.65이고 밀도가 3.54e-4이다. 팔로우 관계로 퍼지는 relational 추천과 메시지 전달 context는 이런 그래프에서 거의 작동하지 않는다. 확장성 실험은 1,000명까지만 했고, 개입 실험의 규모가 몇 명인지도 명시되지 않았다. 실제 플랫폼의 반향실은 수백만 명의 촘촘한 네트워크에서 생기는 현상이라, 이 규모의 결과를 그대로 옮기기는 어렵다.

**숙제 3: 시뮬레이터를 이기는 정책은 시뮬레이터의 빈틈을 찾을 수 있다.** bandit은 샌드박스의 보상을 최대화하도록 학습된다. 에이전트가 실제 사용자와 다르게 반응하는 지점이 있으면, 정책은 그 차이를 이용해 보상을 올릴 수 있다. 학습한 에이전트의 Robustness가 LLM 평가자 기준으로 Llama-3-8B보다 낮다는 결과는 학습 분포 밖 상황에서 반응이 아직 불안정하다는 뜻으로 읽힌다. 정책을 학습한 시뮬레이터와는 시드나 에이전트 모델이 다른 환경에서 평가하는 교차 검증이 필요하다.

**숙제 4: 재현에 필요한 정보.** SFT·DPO 샘플 수, 학습·평가 분할, $$\gamma$$, $$h(\cdot)$$의 가중치, 짧은 글 임계값이 빠져 있고, $$\beta$$는 0.1과 0.5 두 값이 적혀 있다. 본문의 표 번호와 부록 표 번호가 어긋나고(온도 실험을 Table 6이라 쓰지만 실제로는 Table 5), 그림의 상관계수도 캡션과 다르다. 공식 코드가 공개되어 있으니 이 숫자들은 코드에서 확인해야 한다.

## 7. 정리

| 항목 | 내용 |
|---|---|
| 핵심 아이디어 | 실제 SNS 데이터로 학습한 LLM 사용자 에이전트로 샌드박스를 만들고, 그 피드백으로 추천·노출 정책을 배포 전에 학습 |
| 데이터 | TwiBot-20 정치 사용자 924명, 트윗 20,061개, 팔로우 간선 302개 |
| 사용자 에이전트 | Qwen2.5-3B-Instruct + LoRA(rank 64), SFT(lr 1e-6, batch 256) → DPO($$\beta$$ = 0.1, lr 5e-7, 거부 응답 3개), 프로필 4속성, 8가지 행동, 단기·장기 기억 |
| 개입 정책 | (사용자, 글) arm의 contextual bandit, 1-hop 메시지 전달 context, EE-Net식 exploitation·exploration 네트워크(768 → 64) |
| 미시 정합성 | 학습 전 Qwen2.5-3B 대비 BERTScore F1 48.26 → 58.05, 행동 정확도 60.56 → 65.56, 사회성 점수는 Llama-3-8B·Qwen2.5-7B가 더 높음 |
| 개입 결과 | 반대 입장 상호작용 0.04 → 0.56, 독성 0.0556 → 0.0386, 허위 정보 비율 40% → 24% |
| 한계 | 거시 동역학은 실측 비교 없음, 희소한 924명 그래프, 반복·통계 검정 없음, 본문 해석과 표의 불일치, 재현 정보 누락 |

## References

- Huang et al., "PolicySim: An LLM-Based Agent Social Simulation Sandbox for Proactive Policy Optimization," WWW 2026. [arXiv:2603.19649](https://arxiv.org/abs/2603.19649)
- Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model," NeurIPS 2023.
- Ban et al., "EE-Net: Exploitation-Exploration Neural Networks in Contextual Bandits," arXiv 2021.
- Feng et al., "TwiBot-20: A Comprehensive Twitter Bot Detection Benchmark," CIKM 2021.
- Yang et al., "OASIS: Open Agent Social Interaction Simulations with One Million Agents," arXiv 2024.
- Zhang et al., "On Generative Agents in Recommendation," SIGIR 2024.
- Zhou et al., "SOTOPIA-S4: A User-Friendly System for Flexible, Customizable, and Large-Scale Social Simulation," arXiv 2025.
- Park et al., "Generative Agents: Interactive Simulacra of Human Behavior," UIST 2023.
- Piao et al., "AgentSociety: Large-Scale Simulation of LLM-Driven Generative Agents Advances Understanding of Human Behaviors and Society," arXiv 2025.
- Mou et al., "Unveiling the Truth and Facilitating Change: Towards Agent-based Large-scale Social Movement Simulation (HiSim)," Findings of ACL 2024.
- Lees et al., "A New Generation of Perspective API: Efficient Multilingual Character-level Transformers," KDD 2022.
