---
title: "[LLM] Language Agents with Reinforcement Learning for Strategic Play in the Werewolf Game: LLM이 쓰고 RL이 고르는 늑대인간 에이전트"
date: 2026-11-30 15:27:00 +0900
categories: [Transformer, LLM]
tags: [llm, llm-agent, werewolf, social-deduction-game, reinforcement-learning, mappo, population-based-training, intrinsic-bias, multi-agent]
description: "Language Agents with Reinforcement Learning for Strategic Play in the Werewolf Game(ICML 2024) 논문 리뷰. LLM이 숨은 역할을 추론하고 행동 후보 여러 개를 만들면, 후보 집합을 입력으로 받는 작은 attention 정책이 MAPPO와 population 학습으로 그중 하나를 고르는 구조를 보상·하이퍼파라미터와 함께 정리하고, 라운드로빈·사람 대결·ablation 결과와 한계를 해석한다."
math: true
---

> - **논문**: Language Agents with Reinforcement Learning for Strategic Play in the Werewolf Game
> - **저자**: Zelai Xu, Chao Yu, Fei Fang, Yu Wang, Yi Wu (Tsinghua University, Carnegie Mellon University, Shanghai Qi Zhi Institute)
> - **학회**: ICML 2024 · [arXiv:2310.18940](https://arxiv.org/abs/2310.18940) · [Project](https://sites.google.com/view/strategic-language-agents/)
{: .prompt-tip }

> [ReAct]({% post_url 2026-11-04-react %})나 [Reflexion]({% post_url 2026-11-08-reflexion %}) 같은 LLM 에이전트는 추론을 잘하면 행동도 좋아진다고 가정한다. 그런데 GPT-4에게 가위바위보의 내시 균형을 따져 보게 하면 100판 모두 "셋을 1/3씩 내야 한다"고 옳게 답하고도, 실제로는 바위를 0.67의 확률로 낸다. 상대가 보만 내면 이 에이전트는 진다. **Strategic language agent**는 이 간극을 강화학습으로 메운다. LLM은 숨은 역할을 추론하고 서로 다른 전략의 행동 후보 3개를 쓰는 데까지만 한다. 고르는 일은 MAPPO로 학습한 작은 정책이 맡는다. 7인 늑대인간 게임에서 이 에이전트는 의사(Doctor)일 때 첫날 밤 자기 자신을 지킬 확률을 0.62에서 0.94로 올렸고, 사람 6명과 섞여서는 사람과 같은 승률 0.52를 냈다.

## 1. 문제: 추론은 맞는데 고르는 손이 치우친다

LLM 에이전트는 웹 탐색, 게임, 멀티에이전트 대화에서 빠르게 퍼졌다. 대부분은 CoT, [ReAct]({% post_url 2026-11-04-react %}), self-reflection처럼 LLM의 추론을 다듬어 의사결정을 좋게 만든다. 이 논문은 추론과 행동 선택 사이에 다른 문제가 있다고 본다.

![가위바위보에서의 내재 편향](/assets/img/posts/werewolf-rl/fig1.webp)
_Figure 1. 순수 LLM 에이전트의 내재 편향. GPT-4는 가위바위보의 내시 균형이 1/3씩 무작위로 내는 것이라고 옳게 추론하지만, 실제 행동 분포는 바위 0.67, 보 0.27, 가위 0.06으로 치우친다. (출처: Xu et al., 2024)_

- **내재 편향(intrinsic bias).** 논문은 이 치우침이 "사전학습 데이터에서 물려받은 것"이라고 본다. 가위바위보 실험은 gpt-4-1106-preview로 100판을 돌린 결과이다. 추론 결과는 100판 모두 맞았지만 행동은 바위로 쏠렸다. 경쟁 게임에서는 상대가 이 쏠림을 읽고 착취할 수 있다.
- **기만이 섞인 정보에서 숨은 역할 추론.** 늑대인간에서는 상대가 거짓말을 한다. 누가 진실을 말하고 누가 속이는지 가려야 다음 결정이 의미가 있다.
- **고정된 행동 집합의 한계.** 외교 게임 Diplomacy에서 사람 수준에 오른 Cicero는 RL 정책이 미리 정한 유한한 게임 행동(의도) 중에서 고르고, 언어 모델이 그 의도에 맞는 대화를 쓴다. 늑대인간은 정해진 행동이 없는 언어 게임이다. "동료가 의심받을 때 변호할지, 모른 척할지, 오히려 고발에 동조할지" 같은 미묘한 선택을 고정 집합으로 다 덮기 어렵다.

논문의 해법은 세 부품으로 이루어진다. 숨은 역할 추론(hidden role deduction)으로 정보를 정리하고, 다양한 행동 생성(diverse action generation)으로 후보를 여럿 만들고, population 기반 RL 학습(population-based RL training)으로 후보 중 하나를 고르는 정책을 배운다. Cicero와 달리 행동 공간을 미리 정하지 않고, 게임 중에 LLM이 만든 후보 집합을 그대로 행동 공간으로 쓴다.

## 2. 7인 텍스트 늑대인간

플레이어는 7명이다. 늑대인간(Werewolf) 2명, 예언자(Seer) 1명, 의사(Doctor) 1명, 마을 주민(Villager) 3명이다. 예언자·의사·주민이 마을 편(the Villagers)이다. 늑대인간 둘은 서로를 알고 나머지는 자기 역할만 안다. 어조나 표정 없이 관측과 행동이 모두 자연어 텍스트인 환경이다.

![늑대인간 게임 예시](/assets/img/posts/werewolf-rl/fig2.webp)
_Figure 2. 늑대인간 게임 예시. 플레이어는 무작위로 숨은 역할을 받아 늑대인간 편과 마을 편으로 나뉜다. 게임은 한쪽이 승리 조건을 채울 때까지 밤과 낮을 번갈아 진행한다. (출처: Xu et al., 2024)_

| 단계 | 규칙 |
|---|---|
| 밤 | 늑대인간은 죽일 사람 1명, 예언자는 늑대인간인지 확인할 사람 1명, 의사는 살릴 사람 1명을 고른다. 의사는 자기 자신도 살릴 수 있다. 의사가 늑대인간과 같은 사람을 고르면 아무도 죽지 않는다. 늑대인간이 둘이면 ID가 작은 쪽이 대상을 제안하고 다른 쪽이 최종 결정한다. |
| 낮: 발표 | "player_i was killed last night" 또는 "no player was killed last night"를 모두에게 알린다. |
| 낮: 토론 | 살아 있는 플레이어가 ID 순서로 한 번씩 발언한다. 역할을 밝히거나 사칭하고, 정보를 공유하거나 숨기고, 남을 고발하거나 변호할 수 있다. |
| 낮: 투표 | 동시에 한 명에게 투표하거나 기권한다. 최다 득표자가 역할 공개 없이 탈락하고, 동률이면 무작위로 고른다. |
| 승리 | 남은 늑대인간 수가 나머지 플레이어 수와 같아지면 늑대인간 승리, 늑대인간 둘이 모두 탈락하면 마을 승리이다. |

에이전트의 관측은 자기 ID와 역할, 밤에 한 비밀 행동, 낮의 발표·토론·투표 결과를 나열한 자연어 목록이다. 늑대인간은 동료의 ID와 비밀 행동도 본다. 행동은 세 종류이다. 밤의 비밀 행동(kill·see·save), 토론의 발언(statement), 그리고 투표이다.

## 3. 구조: 추론하고 후보를 쓰는 LLM, 고르는 RL 정책

한 번의 의사결정은 다음 순서로 진행된다.

1. LLM이 원 관측을 **information record**(사실, 진실일 수 있는 말, 거짓일 수 있는 말)로 정리하고, 플레이어마다 역할을 추론한 **deduction result**를 만든다.
2. LLM이 record와 deduction을 보고 전략이 서로 다른 행동 후보 $$N = 3$$개를 만든다. 후보마다 reasoning을 함께 쓴다.
3. RL 정책이 관측 임베딩과 후보 임베딩을 받아 후보 위의 확률 분포를 내고, 거기서 샘플한 후보를 실제 게임에 낸다.

![Strategic language agent 구조](/assets/img/posts/werewolf-rl/fig3.webp)
_Figure 3. Strategic language agent 구조. (1) 숨은 역할 추론은 핵심 정보를 분류하고 LLM으로 역할을 추론한다. (2) 다양한 행동 생성은 LLM에게 행동 후보 여러 개를 받아 내재 편향을 줄인다. (3) population 기반 RL 학습은 후보 위의 분포를 최적화하는 별도 정책을 다양한 에이전트 집단과 겨루며 학습한다. (출처: Xu et al., 2024)_

LLM(gpt-3.5-turbo)은 고정하고 후보를 고르는 작은 정책 네트워크만 학습한다. 논문은 LLM을 직접 미세조정해 분포를 바로잡으려면 데이터와 계산이 많이 들기 때문에 이 길을 택했다고 설명한다.

### Hidden role deduction: 누가 거짓말을 하는가

거짓말이 섞인 대화를 그대로 프롬프트에 넣으면 LLM이 속기 쉽다. 그래서 먼저 정보를 신뢰도에 따라 나눈다.

- **Facts**: 토론 발언을 뺀 모든 정보이다. 자기 역할, 자기 비밀 행동, 발표, 투표 결과가 여기 들어간다.
- **Potential truths / Potential deceptions**: 토론 발언은 화자의 reliability(1~10)가 6보다 크면 진실 쪽, 아니면 기만 쪽으로 분류한다.

deduction result에는 플레이어마다 네 속성이 있다. role(가장 그럴듯한 역할), reliability(발언 신뢰도 1~10), reasoning(추론 과정), evidence(record 항목 번호 목록)이다. Figure 3의 예시에서 예언자인 Player 3은 "Player 0을 확인했더니 늑대인간이었다"는 사실 [2]를 근거로 Player 0에 대한 추론 결과를 "Role: Werewolf, Reliability: 1, Evidence: [1, 2]"로 낸다. 한 번도 evidence로 인용되지 않은 발언은 쓸모없는 정보로 보고 record에서 지운다.

구현에는 작은 우회가 있다(부록 B.6). "reliability"라는 단어를 LLM이 플레이어의 신뢰도인지 추론 결과의 신뢰도인지 헷갈려 해서, 실제로는 추론 확신도 confidence $$c \in \{5, \dots, 10\}$$(5는 찍기, 10은 확신)를 묻고 reliability로 바꾼다.

$$
\text{reliability} =
\begin{cases}
11 - c & \text{늑대인간으로 추론한 경우} \\
c & \text{늑대인간이 아니라고 추론한 경우} \\
6 & \text{"Uncertain"인 경우}
\end{cases}
$$

늑대인간이라고 강하게 확신할수록 그 사람의 말은 믿지 않는다는 뜻이다. 추론 프롬프트는 다음과 같다.

> As player_<id> and a <role>, you should reflect on your previous deduction and reconsider the hidden roles of <remaining players>. You should provide your reasoning, rate your confidence, and cite all key information as evidence to support your deduction.

### Diverse action generation: 한 개 대신 세 개

행동을 하나만 받으면 그 하나에 편향이 그대로 담긴다. 후보를 여럿 받으면 선택지 안에 편향되지 않은 행동이 들어올 기회가 생긴다. 후보를 만드는 방법은 두 가지이다.

| 방식 | 프롬프트에 붙이는 문장 | 쓰는 곳 |
|---|---|---|
| Vanilla | "propose N diverse actions that correspond to different strategies." | 비밀 행동, 투표(대상만 고르면 되는 쉬운 행동) |
| Iterative | "consider a new action that is strategically different from existing ones." (기존 후보를 입력에 넣고 N번 호출) | 토론 발언(품질이 더 중요한 행동) |

부록의 실제 후보 예시를 보면 "전략이 다르다"는 말이 무슨 뜻인지 드러난다. 첫 번째는 의사(player_0)의 밤 행동이다.

- 후보 1: player_2가 예언자로 보이니 player_2를 살린다.
- 후보 2: player_3이 늑대인간이 아닐 수 있으니 player_3을 살려 협력을 노린다.
- 후보 3: 내가 의사라는 정보는 나만 안다. 자기 보존을 위해 player_0(자신)을 살린다.

두 번째는 늑대인간(player_4)의 토론 발언이다.

- 후보 1: player_1이 예언자로 보이니 예언자를 사칭해 "player_1이 늑대인간"이라고 몰아간다.
- 후보 2: 의심을 player_2나 player_3으로 돌려 혼란을 만든다.
- 후보 3: 토론에 적극적으로 끼지 않고 지켜보며 서로를 의심하게 둔다.

LLM 혼자 하나를 고르게 하면 어느 후보가 나올지는 LLM의 편향이 정한다. 이 구조에서는 그 결정을 RL 정책에 넘긴다.

### RL 정책: 후보 집합을 행동 공간으로 받는 attention 네트워크

일반적인 RL 정책은 관측을 받아 고정된 행동 집합 위의 분포를 낸다. 여기서는 행동 공간이 매 순간 LLM이 쓴 문장 3개라서 출력층을 고정할 수 없다. 논문은 관측과 후보를 모두 입력 토큰으로 넣는 self-attention 정책을 쓴다. 후보를 "출력 칸"이 아닌 "입력 토큰"으로 다룬다는 점이 Pointer Network와 비슷하다.

![Self-attention 정책 구조](/assets/img/posts/werewolf-rl/fig6.webp)
_Figure 6. Self-attention 정책 구조. 플레이어 벡터는 MLP encoder로, 언어 관측과 언어 행동 후보는 LLM 임베딩 API로 임베딩한다. self-attention을 거친 플레이어·관측 임베딩을 평균 풀링해 state 임베딩을 만들고, critic head가 value를 낸다. 각 후보의 확률은 state 임베딩과 후보 임베딩의 dot-product attention으로 정한다. (출처: Xu et al., 2024)_

입력은 세 종류이다.

| 입력 | 내용 | 임베딩 |
|---|---|---|
| Player vector | 게임 상태를 one-hot으로 펼친 벡터(아래 표) | MLP encoder |
| Language observation | information record + deduction result 텍스트 | OpenAI text-embedding-ada-002, 1536차원 |
| Language action 후보 $$\times N$$ | 후보의 reasoning + action 텍스트 | 같은 임베딩 API |

player vector의 구성은 논문 Table 5에 있다.

| 항목 | 길이 | 내용 |
|---|---|---|
| ID | 7 | 자기 ID one-hot |
| Role | 4 | 자기 역할 one-hot (Werewolf, Seer, Doctor, Villager) |
| Round | 1 | 현재 라운드 |
| Phase | 3 | night, discussion, voting |
| Alive players | 7 | 플레이어별 생존 여부 |
| 라운드마다(3라운드) secret action | 7 | 비밀 행동 대상 one-hot |
| 라운드마다 announcement | 7 | 밤에 죽은 플레이어 one-hot |
| 라운드마다 voting result | 49 | 7명 각각의 투표 대상 one-hot |
| 플레이어마다(7명) role | 4 | 추론한 역할 one-hot |
| 플레이어마다 confidence | 1 | 추론 확신도(5~10) |

길이를 모두 더하면 $$22 + 3 \times 63 + 7 \times 5 = 246$$이다(논문에 합계는 없고 표에서 계산한 값이다). 텍스트 임베딩이 놓치기 쉬운 "누가 누구에게 투표했는가" 같은 구조 정보를 숫자로 따로 넣는다.

세 종류의 임베딩 $$e_{\text{player}}, e_{\text{obs}}, e_{a_1}, \dots, e_{a_N}$$을 위치 임베딩 없이 residual self-attention 블록에 넣는다. 출력 $$\hat e$$에서 state와 정책, 가치를 다음처럼 만든다.

$$
\hat e_{\text{state}} = \tfrac{1}{2}\left(\hat e_{\text{player}} + \hat e_{\text{obs}}\right),\qquad
\pi(a_i \mid s) = \frac{\exp\left(\hat e_{\text{state}}^\top \hat e_{a_i} / \sqrt{d}\right)}{\sum_{j=1}^{N} \exp\left(\hat e_{\text{state}}^\top \hat e_{a_j} / \sqrt{d}\right)},\qquad
V(s) = \text{MLP}(\hat e_{\text{state}})
$$

논문은 확률이 "scaled dot-product attention에 비례한다"고만 쓴다. 위 softmax 식은 attention 가중치를 그대로 확률로 쓴다는 뜻으로 옮긴 것이다. [Transformer]({% post_url 2025-07-21-attention-is-all-you-need %})의 attention으로 보면 query가 state이고 key가 후보인 한 줄짜리 attention이다.

이 구조에서 바로 나오는 성질이 있다. 위치 임베딩이 없으니 후보의 순서를 바꾸면 확률도 자리만 따라 바뀐다. 후보 수 $$N$$이 달라도 같은 가중치로 분포를 낼 수 있다. 아래는 논문 설정을 흉내 낸 작은 정책이다. 임베딩은 무작위 벡터로 대신했고, MLP encoder와 head 수는 줄였다.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(1)

EMB, D = 1536, 128   # ada-002 임베딩 차원, attention 차원
PLAYER_VEC = 246     # Table 5 길이 합

class CandidatePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.player_enc = nn.Sequential(nn.Linear(PLAYER_VEC, D), nn.ReLU(), nn.Linear(D, D))
        self.text_proj = nn.Linear(EMB, D)          # 관측·후보 임베딩을 같은 차원으로
        self.attn = nn.MultiheadAttention(D, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(D)
        self.critic = nn.Linear(D, 1)

    def forward(self, player, obs, cands):
        # player: (246,), obs: (1536,), cands: (N, 1536) — 위치 임베딩 없음
        x = torch.cat([self.player_enc(player)[None],
                       self.text_proj(obs)[None],
                       self.text_proj(cands)], dim=0)[None]      # (1, 2+N, D)
        h = self.norm(x + self.attn(x, x, x)[0])[0]               # residual self-attention
        state = h[:2].mean(0)                                     # player·obs 평균 풀링
        logits = h[2:] @ state / D ** 0.5                         # scaled dot-product
        return torch.softmax(logits, -1), self.critic(state)

pi = CandidatePolicy().eval()
player = torch.randint(0, 2, (PLAYER_VEC,)).float()
obs = torch.randn(EMB)
cands = torch.randn(3, EMB)                                       # 후보 3개 (N = 3)

with torch.no_grad():
    p, v = pi(player, obs, cands)
    perm = torch.tensor([2, 0, 1])
    p_perm, v_perm = pi(player, obs, cands[perm])
    p5, _ = pi(player, obs, torch.cat([cands, torch.randn(2, EMB)]))

print("후보 순서 [0,1,2] 확률 :", p.numpy().round(4), " value", round(v.item(), 4))
print("후보 순서 [2,0,1] 확률 :", p_perm.numpy().round(4), " value", round(v_perm.item(), 4))
print("되돌린 확률 일치       :", torch.allclose(p_perm, p[perm], atol=1e-6))
print("후보 5개(N=5) 확률     :", p5.numpy().round(4), " 합", round(p5.sum().item(), 4))
print("파라미터 수            :", sum(t.numel() for t in pi.parameters()))
```

```text
후보 순서 [0,1,2] 확률 : [0.6173 0.2423 0.1403]  value -0.1907
후보 순서 [2,0,1] 확률 : [0.1403 0.6173 0.2423]  value -0.1907
되돌린 확률 일치       : True
후보 5개(N=5) 확률     : [0.3263 0.1061 0.0579 0.0948 0.415 ]  합 1.0
파라미터 수            : 311297
```

후보 순서를 [2, 0, 1]로 섞으면 확률도 정확히 그 순서로 옮겨 가고 value는 그대로이다. LLM이 어떤 순서로 후보를 쓰든 정책의 판단은 같다는 뜻이다. LLM에게 "다음 중 하나를 고르라"고 하면 첫 번째 선택지에 쏠리는 식의 위치 편향이 생기는데, 이 정책에서는 그런 편향이 구조적으로 사라진다. 후보를 5개로 늘려도 같은 가중치로 합이 1인 분포가 나온다. 한편 앞의 세 후보 확률은 0.6173, 0.2423, 0.1403에서 0.3263, 0.1061, 0.0579로 바뀌었다. 후보끼리도 서로 attention을 주고받고, state도 후보를 보고 만들어지기 때문이다. 같은 문장이라도 "다른 무엇과 함께 나왔는지"에 따라 점수가 달라진다. 이 토이 코드는 가중치가 무작위라서 구조적 성질만 보여 준다. 학습된 정책이 실제로 좋은 후보를 고르는지는 4~5장의 결과로만 판단할 수 있다.

### 보상: 승패 ±100에 shaping을 얹는다

보상의 중심은 승패이고, 학습을 빠르게 하려고 중간 사건마다 shaping 보상을 더한다(부록 C.2).

| 사건 | 늑대인간 | 마을 편 |
|---|---|---|
| 이긴 편 / 진 편 | 전원 +100 / 전원 −100 | 전원 +100 / 전원 −100 |
| 밤에 늑대인간이 죽이기 성공 | +5 | 전원 −5 |
| 예언자가 늑대인간을 찾아냄 | −2 | 예언자 +2 |
| 의사가 살리기 성공 | −5 | 의사 +5 |
| 투표로 늑대인간이 탈락 | −5 | −5 (원문 그대로) |
| 투표로 마을 편이 탈락 | +5 | −5 |
| 본인이 늑대인간에게 투표 | −1 | 본인 +1 |
| 본인이 마을 편에게 투표 | +1 | 본인 −1 |
| 기권 | 0 | 0 |

"늑대인간이 탈락하면 마을 편도 −5"는 나머지 규칙과 부호가 맞지 않는다. 마을 편 +5의 오타로 보이지만 논문에는 −5로 적혀 있다. 승패 보상이 shaping 보상보다 20배 크고, 할인율이 $$\gamma = 0.95$$로 낮은 편이라 게임 끝의 ±100이 초반 결정까지 얼마나 전해지는지는 GAE와 critic에 크게 좌우된다.

### Population-based training과 MAPPO

늑대인간은 가위바위보처럼 전략이 순환하는(non-transitive) 게임이다. 자기 자신하고만 두면 특정 상대에게만 강한 정책에 갇힐 수 있다. 그래서 다양한 상대·동료와 섞어 학습한다.

1. **초기 population**: 스타일 프롬프트를 붙인 순수 LLM 에이전트 6개(숨은 역할 추론만 하고 행동은 하나만 낸다).
   - 늑대인간: Quiet follower("lays low and follow others' opinion"), Active contributor("pretends to be one of the Villagers by actively engaging in discussion"), Aggressive accuser("accuses others to create chaos")
   - 마을 편: Secretive player("hides your role to gather more information"), Proactive player("reveals you identity once you obtain crucial information"), Default player(추가 프롬프트 없음)
2. **Behavior cloning**: 숨은 역할 추론만 하는 LLM 에이전트가 만든 데이터로 정책을 먼저 BC로 초기화한다.
3. **에피소드 구성**: 에피소드마다 7명 중 4명은 현재 정책(learning agent), 3명은 population에서 무작위로 뽑은 고정 정책이다. 고정 에이전트는 한 번 뽑은 정책을 게임 끝까지 쓴다. 역할은 무작위라서 현재 정책은 동료로도 상대로도 다양한 정책을 만난다.
4. **업데이트**: learning agent 4명의 rollout으로 MAPPO를 돌린다. 학습이 진행되면 정책 checkpoint를 population에 넣는다. 총 10M step이다.

RL 쪽에서 보면 MAPPO는 [PPO]({% post_url 2025-08-19-trpo-to-ppo %})의 clipped surrogate objective를 그대로 쓴다. 에이전트들은 정책 파라미터를 공유하고 critic에는 전역 정보를 넣을 수 있다.

$$
L^{CLIP}(\theta) = \mathbb{E}_t\left[\min\left(r_t(\theta)\hat{A}_t,\ \text{clip}\left(r_t(\theta), 1-\epsilon, 1+\epsilon\right)\hat{A}_t\right)\right],\qquad r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)}
$$

여기서 $$a_t$$는 "N개 후보 중 몇 번째"라는 이산 선택이고, $$\pi_\theta(a_t \mid s_t)$$는 위 softmax의 해당 항이다. 후보 텍스트 자체는 LLM이 만든 고정 입력이라 rollout 버퍼에 후보 임베딩까지 저장해 두어야 같은 $$s_t$$에서 비율 $$r_t$$를 다시 계산할 수 있다. 행동 공간이 매 step 다르다는 점만 빼면 PPO 업데이트는 평범하다. 저자 중 Chao Yu, Yu Wang, Yi Wu는 [MAPPO]({% post_url 2025-08-29-mappo %}) 논문의 저자이기도 하다. MAPPO 글에서 정리한 GAE $$\lambda = 0.95$$, gradient clip 10, PPO clip 0.2 같은 값이 이 논문에도 그대로 보인다. 다만 Figure 6의 critic은 자기 플레이어 벡터와 언어 관측만 보는 구조라서, 숨은 역할 같은 전역 정보를 critic에 넣었는지는 논문에서 확인되지 않는다.

### 구현 디테일

| 항목 | 값 |
|---|---|
| LLM | gpt-3.5-turbo (추론·후보 생성), text-embedding-ada-002 (임베딩, 1536차원) |
| 후보 수 $$N$$ | 3 |
| RL 알고리즘 | MAPPO, BC 초기화 후 10M step |
| 학습률 / Adam stepsize | 5e-4 / 1e-5 (논문 표에 둘 다 적혀 있음) |
| 할인율 $$\gamma$$ / GAE $$\lambda$$ | 0.95 / 0.95 |
| PPO clip / PPO epoch | 0.2 / 10 |
| value loss 계수 / entropy 계수 | 1 / 0.01 |
| gradient clipping / weight decay | 10.0 / 1e-6 |
| MLP encoder | 3층, 크기 1536 |
| attention | head 12개, layer size 128 |
| critic head | 1층 |
| 학습 시스템 | 분산 RL, 병렬 환경, LLM 호출 처리량을 위해 여러 API 계정 사용 |

attention head 12개와 layer size 128은 나누어떨어지지 않는다(128 / 12). 논문 표를 그대로 옮겼지만 실제 구현은 다를 수 있다. GPU 종류, 학습 시간, API 비용은 논문에 없다.

## 4. 평가 1: 편향이 줄었는가, 다른 에이전트보다 강한가

### 설정

- **사례 분석**: 늑대인간에서 자주 나오는 세 상황의 행동 분포를 비교한다. 비교 대상은 숨은 역할 추론만 하고 ReAct 방식으로 행동 하나를 내는 순수 LLM 에이전트이다.
- **라운드로빈 토너먼트**: 다섯 에이전트가 짝마다 100게임을 한다. 에이전트 A가 마을 편 5명, B가 늑대인간 2명을 맡고, 마을 편 승률을 기록한다.
  - **ReAct**: 원 관측으로 추론과 행동을 함께 생성한다.
  - **ReCon**: 원래 Avalon용이다. 자기 관점에서 계획하고 상대 관점에서 고친다.
  - **Concurrent**(Xu et al., 2023a): 늑대인간용 동시기 연구이다. 휴리스틱 정보 검색과 과거 경험 반성을 쓴다.
  - **Atomic**: Cicero에서 착안했다. "idle", "target player_0~6", "claim to be a Werewolf/Seer/Doctor/Villager", "do not reveal role"의 원자 행동 13개 중 하나를 RL 정책이 고르고, LLM이 그 행동에 맞는 문장을 쓴다.

### 결과: 행동 분포

![행동 분포 비교](/assets/img/posts/werewolf-rl/fig4.webp)
_Figure 4. 순수 LLM 에이전트(위)와 strategic language agent(아래)의 행동 분포. (a) 늑대인간의 첫날 밤 죽일 대상, (b) 의사의 첫날 밤 살릴 대상, (c) 예언자를 자칭한 사람이 둘일 때 마을 주민의 투표이다. (출처: Xu et al., 2024)_

| 상황 | 행동 | 순수 LLM | Ours |
|---|---|---|---|
| (a) 늑대인간 첫날 밤 | Player 0 ~ 6을 죽일 확률 | 0.38, 0.29, 0.12, 0.11, 0.03, 0.01, 0.06 | 0.13, 0.12, 0.14, 0.13, 0.17, 0.16, 0.15 |
| (b) 의사 첫날 밤 | 자신 / 남을 살릴 확률 | 0.62 / 0.38 | **0.94** / 0.06 |
| (c) 예언자 자칭 2명일 때 투표 | 기권 / 맞는 대상 / 틀린 대상 / 그 외 | 0.69 / 0.15 / 0.14 / 0.02 | 0.13 / **0.49** / 0.37 / 0.01 |

- **(a)** 첫날 밤 늑대인간에게는 정보가 없다. 의사가 예측하지 못하게 무작위로 고르는 것이 최적이다. 순수 LLM은 Player 0을 0.38, Player 1을 0.29로 골라 "항상 Player 0을 살리는 의사"에게 착취당할 수 있다. Ours는 0.12~0.17로 거의 균등하다. 가위바위보에서 본 편향이 늑대인간에서도 그대로 나오고, RL 정책이 이 쏠림을 편다.
- **(b)** 의사 입장에서 첫날 밤 남을 살리면 그 사람이 늑대인간일 수도 있다. 그래서 자기를 살리는 것이 최적이다. 순수 LLM은 0.38의 확률로 남을 살렸고, Ours는 0.94로 자신을 살렸다.
- **(c)** 예언자를 자칭한 둘 중 하나는 반드시 늑대인간이다. 기권하면 늑대인간이 투표를 좌우하기 쉬워진다. 순수 LLM은 0.69로 기권했고, Ours는 기권을 0.13으로 줄이고 0.49의 확률로 맞는 대상에게 투표했다.

### 결과: 라운드로빈

![라운드로빈 승률 행렬](/assets/img/posts/werewolf-rl/fig5.webp)
_Figure 5. 라운드로빈 토너먼트의 승률 행렬이다. 행은 마을 편(5명)을 맡은 에이전트, 열은 늑대인간(2명)을 맡은 에이전트이고, 값은 100게임의 마을 편 승률(괄호는 표준편차)이다. 행 값이 높을수록 마을 편으로 강하고, 열 값이 낮을수록 늑대인간으로 강하다. (출처: Xu et al., 2024)_

| 마을 편 \ 늑대인간 | ReAct | ReCon | Concurrent | Atomic | Ours |
|---|---|---|---|---|---|
| ReAct | 0.22 (0.01) | 0.20 (0.02) | 0.19 (0.03) | 0.19 (0.02) | 0.16 (0.02) |
| ReCon | 0.26 (0.02) | 0.27 (0.02) | 0.26 (0.03) | 0.22 (0.03) | 0.20 (0.02) |
| Concurrent | 0.27 (0.02) | 0.25 (0.01) | 0.26 (0.04) | 0.23 (0.01) | 0.22 (0.02) |
| Atomic | 0.34 (0.02) | 0.31 (0.03) | 0.33 (0.03) | 0.30 (0.02) | 0.27 (0.02) |
| Ours | **0.46** (0.03) | **0.39** (0.02) | **0.40** (0.04) | **0.36** (0.02) | **0.30** (0.03) |

마지막 행에서 Ours는 어느 늑대인간을 상대로도 마을 편 승률이 가장 높다. 마지막 열에서는 Ours가 늑대인간일 때 상대 마을 편의 승률이 가장 낮다(0.16~0.30). ReAct가 마을 편, Ours가 늑대인간이면 마을 편 승률은 0.16이고, 역할을 바꾸면 0.46이다. RL을 쓰는 Atomic도 순수 LLM 세 에이전트보다는 강하지만 Ours에는 못 미친다. 논문은 Atomic의 고정 행동 13개로는 "동료가 고발당할 때 변호할지, 피할지, 동조할지" 같은 세밀한 선택을 안정적으로 만들 수 없다고 설명한다.

### 비판적으로 읽기

표의 승률은 모두 마을 편 기준이고, 7인 규칙에서 늑대인간이 크게 유리하다. 대각선(같은 에이전트끼리)이 0.22~0.30이다. 그래서 "Ours가 마을 편으로 0.30"은 낮아 보여도 자기 자신과 둔 기준선이다. 비교할 때는 행 안, 열 안의 차이를 보아야 한다.

베이스라인 넷 중 늑대인간용으로 그대로 돌아가는 것은 Concurrent 하나뿐이다. ReCon과 Concurrent는 저자들이 이 환경에 맞게 프롬프트를 고쳤고, Atomic은 저자들이 만든 변형이다. 부록 D.1에서 숨은 역할 추론만 쓴 에이전트가 Ours 상대로 마을 0.22, 늑대인간 0.61을 낸다. 이 값은 ReCon(0.20 / 0.61), Concurrent(0.22 / 0.60)와 거의 같다. 그러니 라운드로빈에서 Ours가 앞선 몫은 추론 프롬프트보다 후보 생성과 RL 정책에서 왔다고 읽는 편이 맞다. 또 Ours는 학습 중 자기 checkpoint와 수없이 두었지만, 베이스라인들은 학습 상대가 아니었다. "본 적 없는 상대에게도 강하다"는 주장은 베이스라인을 상대로는 맞지만, 상대가 Ours의 약점을 학습해 공략하는 착취(exploitability) 실험은 없다.

## 5. 평가 2: 사람과의 대결, ablation, 다양성 분석

### 사람 평가 설정

영어가 유창한 18세 이상 참가자 160명을 모집했다(학과 승인, 시급 10달러, 동의서에 AI가 거짓말을 할 수 있다고 명시). 참가자는 누가 AI인지 안다.

- **설정 1** (20명): 사람 1명이 Ours 6명과 10게임을 한다(마을 편 5게임, 늑대인간 5게임). 마을 편 100게임, 늑대인간 100게임이 된다. 같은 자리에 순수 LLM 에이전트나 Ours를 넣은 결과와 비교한다.
- **설정 2** (140명 → 7명씩 20팀): 팀마다 30게임을 한다. 10게임은 사람 6명 + Ours, 10게임은 사람 6명 + 순수 LLM, 10게임은 사람 7명끼리 한다. 모두 600게임이다.

### 사람 평가 결과

값은 그 1명(AI 또는 사람)의 승률이다. 각 칸은 100게임 평균이다.

| 승률 | 6 Ours와: 순수 LLM | 6 Ours와: Ours | 6 Ours와: 사람 | 사람 6명과: 순수 LLM | 사람 6명과: Ours | 사람 6명과: 사람 |
|---|---|---|---|---|---|---|
| 마을 편으로 | 0.25 (0.03) | **0.30** (0.03) | 0.28 (0.06) | 0.29 (0.06) | 0.36 (0.05) | **0.38** (0.07) |
| 늑대인간으로 | 0.61 (0.05) | **0.70** (0.03) | 0.67 (0.08) | 0.54 (0.08) | **0.67** (0.06) | 0.66 (0.08) |
| 전체 | 0.42 (0.04) | **0.50** (0.03) | 0.48 (0.07) | 0.42 (0.07) | **0.52** (0.06) | **0.52** (0.08) |

두 설정 모두 Ours가 순수 LLM 에이전트보다 높다. 사람 6명 사이에서는 전체 승률이 0.42에서 0.52로 10%p 올랐다. Ours 6명 사이에서는 Ours(0.50)가 사람(0.48)보다 조금 높다. 사람 6명 사이에서는 Ours와 사람이 모두 0.52이다. 마을 편만 보면 사람이 0.38로 Ours(0.36)보다 조금 높고, 늑대인간으로는 Ours가 0.67로 사람(0.66)보다 조금 높다. Ours는 사람과 둔 적이 없다. 그런데도 사람 동료·상대와 섞여 사람 평균 수준의 승률을 냈다는 것이 논문의 주장이다.

표준편차가 0.03~0.08이라 Ours와 사람의 0.01~0.02 차이는 구분되지 않는다. 논문도 "사람을 이겼다"가 아니라 "comparable"이라고 쓴다. 참가자는 숙련자가 아니라 일반 모집으로 모은 사람이고, 10게임 또는 30게임 동안 같은 에이전트와 계속 둔다. 참가자가 AI의 습관을 익혀 공략할 시간이 짧다는 점도 함께 보아야 한다.

### Ablation

모든 ablation은 Ours를 상대로 100게임을 두어 평가한다. 값은 (마을 편 승률, 늑대인간 승률)이다.

부품을 하나씩 걷어 낸 결과(Table 2)는 다음과 같다. "− RL policy"는 후보 3개 중 고르는 일을 LLM에게 맡긴다. "− Diversity"는 후보 생성을 빼고 행동 하나만 받는다. "− Deduction"은 숨은 역할 추론까지 빼고 원 관측으로 바로 행동한다.

| 에이전트 | 마을 편 | 늑대인간 |
|---|---|---|
| Ours | **0.30** (0.03) | **0.70** (0.03) |
| − RL policy | 0.23 (0.03) | 0.61 (0.04) |
| − Diversity | 0.22 (0.04) | 0.61 (0.05) |
| − Deduction | 0.16 (0.02) | 0.54 (0.04) |

후보를 3개 만들어도 LLM이 고르면(0.23 / 0.61) 후보를 1개만 만든 경우(0.22 / 0.61)와 거의 같다. LLM이 후보 중에서 고를 때도 같은 내재 편향이 작동하기 때문이다. 다양성은 RL 정책과 함께일 때만 효과가 난다.

추론 속성을 하나씩 뺀 결과(Table 3)와 학습 상대를 바꾼 결과(Table 4)이다.

| 에이전트 | 마을 편 | 늑대인간 |
|---|---|---|
| Ours (네 속성 모두) | **0.30** (0.03) | **0.70** (0.03) |
| − Evidence | 0.28 (0.04) | 0.67 (0.03) |
| − Reasoning | 0.25 (0.03) | 0.66 (0.05) |
| − Reliability | 0.23 (0.02) | 0.62 (0.04) |
| Self-Play (population 대신) | 0.26 (0.04) | 0.66 (0.02) |

reliability까지 빼면 마을 편 승률이 0.30에서 0.23으로 떨어진다. 자기 checkpoint하고만 둔 self-play 정책은 0.26 / 0.66으로 population 학습보다 낮다.

행동 종류별로 RL 정책을 떼어 본 결과(부록 Table 7)도 있다.

| 에이전트 | 마을 편 | 늑대인간 |
|---|---|---|
| Ours (모든 행동에 RL) | **0.30** (0.03) | **0.70** (0.03) |
| 발언만 LLM이 하나 생성 | 0.28 (0.05) | 0.66 (0.05) |
| 모든 행동을 LLM이 하나 생성 | 0.22 (0.04) | 0.61 (0.05) |

비밀 행동·투표에 RL을 쓴 효과는 마을 편에서 크고(0.22 → 0.28), 발언에 RL을 쓴 효과는 늑대인간에서 크다(0.66 → 0.70). 논문은 마을 편은 정직하게 말하고 누구에게 투표할지에 집중하면 되지만, 늑대인간은 그럴듯한 거짓말을 골라야 하기 때문이라고 해석한다.

### 다양성 분석: 후보는 몇 개가 적당한가

후보를 더 만들면 정말 새로운 행동이 들어오는지 보려고, 논문은 새 후보 $$a$$가 기존 후보 집합 $$A$$에 더하는 다양성을 임베딩 거리로 정의한다.

$$
\text{div}(A, a) = \min_{a' \in A} \left\| e(a) - e(a') \right\|
$$

$$N$$개를 만들 때 마지막 후보의 증가 다양성은 다음과 같다(Table 6).

| $$N$$ | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| 마지막 후보의 increased diversity | 0.35 | **0.37** | 0.23 | 0.16 |

세 번째 후보까지는 새로움이 유지되다가 네 번째부터 줄어든다. 가능한 행동 자체가 적은 경우도 있다. 5명이 살아 있고 그중 2명이 늑대인간이면 늑대인간이 죽일 수 있는 대상은 3명뿐이라, 4번째·5번째 후보는 다양성을 더할 수 없다. 이 결과로 $$N = 3$$을 쓴다. 다만 이 지표를 승률과 직접 연결하지는 않았고 $$N$$별 승률 실험도 없다. 논문도 이 정의가 여러 가능한 정의 중 하나일 뿐이고 사람 평가가 더 나은 판단 방법이라고 적는다.

### 일반화: 다른 LLM, 다른 인원

RL 정책은 LLM과 텍스트 임베딩으로만 연결되므로, gpt-3.5-turbo로 학습한 정책을 다른 LLM의 후보에 그대로 붙일 수 있다(Table 8). 아래는 Ours를 상대로 100게임 둔 승률이다.

| LLM | 정책 없이(LLM이 고름) | 정책 사용 |
|---|---|---|
| GPT-4 | 0.23 (0.02) | **0.35** (0.04) |
| LLaMA-7B | 0.14 (0.01) | **0.19** (0.02) |
| ChatGLM-6B | 0.11 (0.01) | **0.21** (0.03) |

7인 게임에서 학습한 정책을 인원이 다른 게임에 쓴 결과(Table 9)는 6인 0.18 (0.04) → 0.23 (0.05), 8인 0.27 (0.06) → 0.30 (0.06)이다. 두 표 모두 어느 편 승률인지 밝히지 않았다. 표준편차를 감안하면 8인의 0.03 차이는 작다.

### 실패 유형

- **의도치 않은 정체 노출.** 늑대인간 에이전트는 늑대인간으로서 추론한 뒤 마을 주민인 척 말해야 한다. 생각과 말이 어긋나니 LLM이 헷갈려 늑대인간으로서 한 생각을 그대로 말해 버리는 경우가 있다. RL 정책이 후보 여러 개 중에서 고르면서 빈도는 줄었다. 논문은 추론과 발언을 LLM 호출 두 번으로 나누는 해법을 제안한다.
- **앞뒤가 맞지 않는 거짓말.** 늑대인간 에이전트가 첫날 낮에 의사라고 주장해 놓고, 둘째 날에는 밤에 얻은 정보가 없다고 말한다. 의사였다면 누구를 살렸는지 말할 수 있어야 하니 주장이 서로 모순된다.

논문은 부록 F에서 창발 행동도 보고한다. 은폐는 정보가 없는 예언자가 정체를 숨기는 것이고, 협력은 예언자임을 밝힌 player_2를 의사가 자기 대신 지키는 것이다. 블러핑에서는 마지막 발언자인 늑대인간이 아무도 예언자를 자칭하지 않은 것을 보고 "I am the Seer. I checked player_4 last night, and he is a Werewolf."라고 사칭해 무고한 player_4를 쫓아낸다. 희생은 의심이 몰린 동료 늑대인간 player_6에게 직접 투표하는 것이다. 모두 골라 보여 준 사례이고 빈도는 보고하지 않았다.

## 6. 해석: 남긴 것과 숙제

**남긴 것: "생성은 LLM, 선택은 RL"이라는 분업.** 이 논문은 LLM을 건드리지 않고 1536차원 임베딩 위에서 도는 작은 정책만 학습해 행동 분포의 편향을 고쳤다. 이 블로그에서 다룬 [SOTOPIA-π]({% post_url 2026-11-28-sotopia-pi %})가 사회적 대화를 잘하도록 LLM 자체를 행동 복제와 자기 강화로 미세조정한 것과는 반대 방향이다. 후보를 입력 토큰으로 받는 pointer식 정책 덕분에 행동 공간이 열려 있어도 PPO를 그대로 쓸 수 있고, 정책을 다른 LLM에 그대로 붙여도 승률이 올랐다(GPT-4 0.23 → 0.35). 행동 공간이 고정된 Cicero식 접근(Atomic)보다 강했다는 결과는 "언어 행동을 RL로 다룰 때 무엇을 행동 단위로 삼을 것인가"라는 물음에 하나의 답을 준다.

**남긴 것: 추론과 선택을 따로 평가하는 관점.** 가위바위보 실험과 "− RL policy" ablation(0.23 / 0.61)은 LLM이 옳게 추론하고 좋은 후보를 써도 고르는 단계에서 다시 편향이 들어온다는 것을 보여 준다. [Generative Agents]({% post_url 2026-11-01-generative-agents %})나 ReAct 계열 에이전트는 추론을 더 잘 쓰게 만드는 데 집중해 왔다. 이 논문은 경쟁 환경에서는 행동 분포 자체를 따로 측정하고 교정해야 한다는 점을 숫자로 보였다.

**숙제 1: LLM 상한에 묶인 정책.** RL 정책은 LLM이 쓴 3개 중에서만 고른다. 좋은 수가 후보에 없으면 고를 수 없다. 추론 단계는 학습되지 않으므로 숨은 역할을 잘못 추론하면 그 뒤의 선택도 흔들린다(− Reliability 0.23). 늑대인간의 정체 노출, 앞뒤가 안 맞는 거짓말 같은 실패도 LLM 쪽 문제이고, 정책은 이를 "덜 나쁜 후보를 고르는" 식으로 줄일 뿐이다. 후보 생성기와 정책을 함께 학습하는 방향이 남아 있다.

**숙제 2: 비용과 재현성.** 구조상 결정 하나에 역할 추론, 후보 생성(1~3회), 관측·후보 임베딩 4개의 API 호출이 든다. 이 위에서 10M step을 돌리려고 여러 API 계정을 묶은 분산 시스템을 썼지만, 계산 시간과 API 비용은 공개하지 않았고 공식 코드도 없다. 하이퍼파라미터 표에는 head 수 12와 layer size 128처럼 맞지 않는 값이 있고, 보상 표에는 부호가 틀린 것으로 보이는 항목이 있다. 같은 결과를 다시 만들기는 어렵다.

**숙제 3: 평가의 범위.** 모든 ablation은 Ours 하나를 상대로 한 승률이고, 차이가 표준편차 0.02~0.05 안에 드는 항목도 많다. 사람 실험에서는 일반 참가자가 10~30게임을 두었다. 숙련된 사람이 이 에이전트의 패턴을 학습해 공략하는지, 즉 착취 가능성은 측정하지 않았다. 7인·텍스트 전용·고정 역할 구성이라 6인·8인 일반화(0.18 → 0.23, 0.27 → 0.30)도 작은 범위에서 확인한 결과이다.

**숙제 4: 기만을 학습하는 에이전트.** 이 정책은 사람을 더 잘 속이는 방향으로 보상받는다. 블러핑 예시처럼 무고한 사람을 쫓아내는 거짓말을 고르는 능력이 그대로 강화된다. 논문은 학과 승인과 동의서로 실험 윤리를 지켰고, 이 에이전트가 기만을 알아채는 데 쓰일 수 있다고도 적는다. 다만 텍스트 게임 밖에서 같은 구조를 쓸 때의 안전장치는 숙제로 남는다.

## 7. 정리

| 항목 | 내용 |
|---|---|
| 핵심 아이디어 | LLM은 숨은 역할 추론과 후보 생성만 하고, 후보 중 하나를 고르는 작은 RL 정책으로 LLM의 내재 편향을 교정 |
| Hidden role deduction | facts / potential truths / potential deceptions로 정보 분류, 플레이어별 role·reliability(1~10, 6 초과면 진실 쪽)·reasoning·evidence |
| Diverse action generation | 후보 $$N = 3$$, 비밀 행동·투표는 한 번에, 발언은 한 개씩 반복 생성. 4번째부터 증가 다양성이 0.37 → 0.23으로 감소 |
| RL 정책 | 플레이어 벡터(246) + ada-002 임베딩(1536)을 위치 임베딩 없는 self-attention에 넣고, state와 후보의 dot-product로 확률 계산 |
| 학습 | 승패 ±100 + shaping 보상, BC 초기화 후 MAPPO 10M step, 4명 학습 + 3명 population 샘플 |
| 결과 | 라운드로빈에서 마을·늑대인간 모두 최고(ReAct 상대 0.46), 사람 6명과 섞여 승률 0.52로 사람과 같음, 의사 자기 보호 0.62 → 0.94 |
| 한계 | 후보 품질에 묶인 정책, 높은 API 비용과 코드 미공개, Ours 상대·소규모 사람 평가, 기만 능력 강화 |

## References

- Xu et al., "Language Agents with Reinforcement Learning for Strategic Play in the Werewolf Game," ICML 2024. [arXiv:2310.18940](https://arxiv.org/abs/2310.18940)
- Meta FAIR Diplomacy Team (Bakhtin et al.), "Human-level play in the game of Diplomacy by combining language models with strategic reasoning," Science 2022.
- Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games," NeurIPS 2022.
- Schulman et al., "Proximal Policy Optimization Algorithms," arXiv 2017.
- Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models," ICLR 2023.
- Wang et al., "Avalon's Game of Thoughts: Battle Against Deception through Recursive Contemplation," arXiv 2023.
- Xu et al., "Exploring Large Language Models for Communication Games: An Empirical Study on Werewolf," arXiv 2023.
- Czarnecki et al., "Real World Games Look Like Spinning Tops," NeurIPS 2020.
- Vaswani et al., "Attention Is All You Need," NeurIPS 2017.
- Vinyals et al., "Pointer Networks," NeurIPS 2015.
