---
title: "[Distributed] ZeRO Stage 1·2·3 원리: optimizer state, gradient, 파라미터 나누기"
date: 2025-09-03 23:05:00 +0900
last_modified_at: 2026-04-18 13:30:00 +0900
categories: [PyTorch, Distributed]
tags: [pytorch, distributed, zero, deepspeed, zero-redundancy-optimizer, data-parallel, memory, reduce-scatter]
description: "데이터 병렬에서 GPU마다 중복 저장하는 optimizer state, gradient, 파라미터를 ZeRO Stage 1·2·3이 어떻게 나누는지 메모리 식과 통신량으로 정리한다. ZeroRedundancyOptimizer를 Gloo 2프로세스로 돌려 rank별 상태 크기를 재고, 집합 통신으로 Stage 1·2·3를 직접 만들어 메모리와 통신량을 센다."
math: true
---

> - **먼저 읽을 글**: [집합 통신 정리]({% post_url 2025-05-21-distributed-collective-communication %}), [DDP 동작 원리]({% post_url 2025-05-26-pytorch-ddp-internals %})
> - **다루는 API**: `torch.distributed.optim.ZeroRedundancyOptimizer`, `dist.reduce_scatter_tensor`, `dist.all_gather_into_tensor`, `Tensor.register_post_accumulate_grad_hook`, `torch.autograd.Function`
{: .prompt-tip }

> 7B 모델을 GPU 8장으로 데이터 병렬 학습하려고 DDP로 감쌌더니 첫 `optimizer.step()`에서 OOM이 난다. 80GB GPU 8장이면 640GB인데, 모델 가중치는 bf16으로 14GB뿐이다. 계산해 보면 GPU 한 장이 학습 상태만 112GB를 들고 있어야 하고, 8장 모두가 똑같은 112GB를 들고 있다. GPU를 늘려도 한 장이 들어야 하는 양은 줄지 않는다.

[DDP 글]({% post_url 2025-05-26-pytorch-ddp-internals %})에서 본 데이터 병렬은 모든 rank가 모델 전체와 optimizer 전체를 복제한다. 배치만 나누고 나머지는 모두 중복이다. ZeRO(Zero Redundancy Optimizer, Rajbhandari et al. 2020)는 이 중복을 세 단계로 없앤다. Stage 1은 optimizer state를, Stage 2는 gradient를, Stage 3는 파라미터까지 rank 수만큼 나눈다.

이 글은 먼저 mixed precision Adam이 파라미터 하나에 16바이트를 쓰는 이유를 따진다. 이어서 Stage별 GPU당 메모리 식과 통신량을 정리한다. 실습에서는 먼저 PyTorch에 들어 있는 ZeRO Stage 1 구현 `ZeroRedundancyOptimizer`를 Gloo 2프로세스로 돌려 rank별 optimizer state 크기를 잰다. 그다음 `reduce_scatter_tensor`와 `all_gather_into_tensor`만으로 Stage 1·2·3를 직접 만들어 메모리와 통신량을 센다. ZeRO-Offload·Infinity와 DeepSpeed 설정은 개념과 설정 예시만 다룬다.

실험 환경은 Windows이고 GPU가 1장이다. NCCL과 여러 GPU를 쓸 수 없으므로 실험에서는 Gloo 백엔드로 원리만 확인한다. 실제 규모의 메모리·처리량 수치는 ZeRO 계열 논문에서 인용하고, 설정 예시는 DeepSpeed 문서를 따른다.

## 1. 데이터 병렬 한 rank가 들고 있는 것

### 1.1 mixed precision Adam은 파라미터당 16바이트

ZeRO 논문은 학습 중 GPU 메모리를 두 부류로 나눈다. 하나는 모델 상태(model states)이다. 파라미터, gradient, optimizer state가 여기에 든다. 다른 하나는 activation, 임시 버퍼, 단편화 같은 나머지 상태(residual states)이다. ZeRO-DP(Stage 1·2·3)는 모델 상태를 줄이는 방법이다. activation은 [gradient checkpointing]({% post_url 2025-05-01-pytorch-gradient-checkpointing %}) 같은 다른 방법으로 줄인다.

파라미터가 $$\Psi$$개인 모델을 fp16 mixed precision과 Adam으로 학습하면 rank 하나가 다음을 들고 있다(논문 3.1절).

| 항목 | dtype | 크기 | 쓰임 |
|---|---|---|---|
| 파라미터 | fp16 | $$2\Psi$$ | forward·backward 계산 |
| gradient | fp16 | $$2\Psi$$ | backward 결과 |
| master 파라미터 | fp32 | $$4\Psi$$ | 갱신을 fp32로 누적 |
| Adam momentum (`exp_avg`) | fp32 | $$4\Psi$$ | 1차 모멘트 |
| Adam variance (`exp_avg_sq`) | fp32 | $$4\Psi$$ | 2차 모멘트 |

fp32 쪽 세 항목이 optimizer state이다. 논문은 optimizer state가 파라미터당 차지하는 바이트를 $$K$$로 쓰고, mixed precision Adam은 $$K=12$$라고 적는다. 합치면 다음과 같다.

$$
M_{\text{DDP}} = 2\Psi + 2\Psi + K\Psi = 16\Psi \ \text{bytes}
$$

7B 모델이면 $$16 \times 7\times10^9 = 112\ \text{GB}$$이다. fp16 가중치(14GB)의 8배이다. 12바이트짜리 optimizer state가 전체의 75%를 차지한다. bf16도 바이트 수는 같다. bf16 학습에서도 fp32 master 파라미터를 따로 두는 구성이 많아서 이 식이 그대로 맞는다. 정밀도 형식은 [FP16·BF16·FP8 글]({% post_url 2026-01-19-fp16-bf16-fp8-precision %})에서 다룬다.

### 1.2 중복은 rank 수에 비례한다

데이터 병렬에서 rank $$N_d$$개는 이 $$16\Psi$$를 똑같이 하나씩 들고 있다. 시스템 전체로는 $$16\Psi N_d$$바이트가 쓰이지만 서로 다른 정보는 $$16\Psi$$뿐이다. DDP가 gradient를 all-reduce한 뒤에는 모든 rank의 gradient가 같고, 같은 gradient로 같은 optimizer를 돌리니 optimizer state도 같다. 같은 계산을 rank $$N_d$$개가 저마다 반복한다.

ZeRO는 이 중 대부분이 매 순간 모든 rank에 필요하지 않다는 점을 이용한다. optimizer state는 `step()` 안에서만 쓰인다. 파라미터 하나를 갱신하는 데는 그 파라미터의 gradient와 state만 있으면 된다. 그렇다면 파라미터를 $$N_d$$조각으로 나눠 rank $$i$$가 $$i$$번째 조각만 갱신하게 하고, 갱신이 끝난 조각은 다른 rank에 나눠 주면 된다.

## 2. Stage 1·2·3의 메모리

### 2.1 무엇을 나누는가

논문은 나누는 대상에 따라 세 단계를 $$P_{os}$$, $$P_{os+g}$$, $$P_{os+g+p}$$로 부른다. DeepSpeed 설정의 `"stage": 1, 2, 3`이 각각에 대응한다.

- **Stage 1** ($$P_{os}$$): optimizer state(fp32 master 파라미터·momentum·variance)를 나눈다. 각 rank는 자기 조각의 파라미터만 갱신한다.
- **Stage 2** ($$P_{os+g}$$): gradient도 나눈다. 각 rank는 자기 조각의 gradient만 모아 두고 나머지는 버린다.
- **Stage 3** ($$P_{os+g+p}$$): fp16 파라미터도 나눈다. 계산할 때만 그 층의 파라미터를 모아 쓰고 바로 버린다.

![ZeRO Stage별 메모리 배치](/assets/img/posts/distributed-zero-stages/zero-stages-layout.webp)
_그림 1. GPU 4장에서 Stage별로 각 GPU가 계속 들고 있는 모델 상태이다. 진한 칸이 그 GPU가 가진 부분이고, 흐린 칸은 다른 GPU가 가진 부분이다. 막대 너비는 바이트 수(2Ψ, 2Ψ, 12Ψ)에 비례한다. (출처: ZeRO 논문 Figure 1을 바탕으로 다시 그림)_

### 2.2 GPU당 메모리 식

나눈 항목은 $$1/N_d$$이 되고 나머지는 그대로이다.

$$
\begin{aligned}
M_{\text{Stage1}} &= 2\Psi + 2\Psi + \frac{K\Psi}{N_d} \\
M_{\text{Stage2}} &= 2\Psi + \frac{(2+K)\Psi}{N_d} \\
M_{\text{Stage3}} &= \frac{(2+2+K)\Psi}{N_d}
\end{aligned}
$$

$$N_d$$가 커지면 Stage 1은 $$4\Psi$$로, Stage 2는 $$2\Psi$$로 수렴한다. 논문은 이를 $$16\Psi$$ 대비 각각 "4배", "8배" 절감이라고 부른다. Stage 3만 $$N_d$$에 반비례해 끝없이 줄어든다.

식을 그대로 코드로 옮겨 계산했다. 먼저 논문 Figure 1의 예($$\Psi=7.5\text{B}$$, $$N_d=64$$)가 나오는지 확인하고, 모델 크기별로 GPU 8장일 때를 계산했다.

```python
# mem_table.py: ZeRO 논문 식으로 GPU당 모델 상태 메모리(GB)를 계산한다
def per_gpu_bytes(psi, nd, k=12):
    return {
        "DDP":    (2 + 2 + k) * psi,
        "Stage1": 2 * psi + 2 * psi + k * psi / nd,
        "Stage2": 2 * psi + (2 + k) * psi / nd,
        "Stage3": (2 + 2 + k) * psi / nd,
    }

def gb(x):  # 논문 표는 GB = 1e9 바이트
    return x / 1e9

# 1) 논문 Figure 1 예시: 7.5B, Nd=64 → 120 / 31.4 / 16.6 / 1.9 GB
r = per_gpu_bytes(7.5e9, 64)
print("논문 예시 7.5B, Nd=64:", {k: round(gb(v), 1) for k, v in r.items()})

# 2) 모델 크기 x GPU 8장
print(f"\n{'모델':>6} | {'DDP':>7} | {'Stage1':>7} | {'Stage2':>7} | {'Stage3':>7}  (GB/GPU, Nd=8)")
for name, psi in [("1.3B", 1.3e9), ("7B", 7e9), ("13B", 13e9), ("70B", 70e9)]:
    r = per_gpu_bytes(psi, 8)
    print(f"{name:>6} | " + " | ".join(f"{gb(r[k]):7.1f}" for k in ["DDP", "Stage1", "Stage2", "Stage3"]))

# 3) 7B에서 GPU 수를 늘릴 때
print(f"\n{'Nd':>4} | {'DDP':>7} | {'Stage1':>7} | {'Stage2':>7} | {'Stage3':>7}  (GB/GPU, 7B)")
for nd in [1, 2, 4, 8, 16, 64, 256]:
    r = per_gpu_bytes(7e9, nd)
    print(f"{nd:>4} | " + " | ".join(f"{gb(r[k]):7.1f}" for k in ["DDP", "Stage1", "Stage2", "Stage3"]))
```

```text
논문 예시 7.5B, Nd=64: {'DDP': 120.0, 'Stage1': 31.4, 'Stage2': 16.6, 'Stage3': 1.9}

    모델 |     DDP |  Stage1 |  Stage2 |  Stage3  (GB/GPU, Nd=8)
  1.3B |    20.8 |     7.2 |     4.9 |     2.6
    7B |   112.0 |    38.5 |    26.2 |    14.0
   13B |   208.0 |    71.5 |    48.8 |    26.0
   70B |  1120.0 |   385.0 |   262.5 |   140.0

  Nd |     DDP |  Stage1 |  Stage2 |  Stage3  (GB/GPU, 7B)
   1 |   112.0 |   112.0 |   112.0 |   112.0
   2 |   112.0 |    70.0 |    63.0 |    56.0
   4 |   112.0 |    49.0 |    38.5 |    28.0
   8 |   112.0 |    38.5 |    26.2 |    14.0
  16 |   112.0 |    33.2 |    20.1 |     7.0
  64 |   112.0 |    29.3 |    15.5 |     1.8
 256 |   112.0 |    28.3 |    14.4 |     0.4
```

논문 수치(120 / 31.4 / 16.6 / 1.9 GB)가 그대로 나온다. 7B를 80GB GPU 8장으로 학습하는 도입부 상황에서 DDP는 112GB라서 들어가지 않고 Stage 1(38.5GB)부터 들어간다. 다만 이 값은 모델 상태만 센 것이다. activation과 통신 버퍼, 단편화가 더해지므로 실제 여유는 이보다 작다. 7B에서 GPU 수에 따른 변화를 그래프로 그리면 그림 2와 같다.

![7B 모델 GPU 수별 GPU당 메모리](/assets/img/posts/distributed-zero-stages/zero-memory-7b.webp)
_그림 2. 7B 모델에서 데이터 병렬 GPU 수에 따른 GPU당 모델 상태 메모리이다. 두 축 모두 로그 눈금이다. Stage 1·2는 각각 4Ψ(28GB), 2Ψ(14GB) 아래로 내려가지 않고, Stage 3만 GPU 수에 반비례해 줄어든다. (출처: 직접 작성)_

Stage 2가 Stage 1보다 나은 점은 fp16 gradient $$2\Psi$$도 나눈다는 것뿐이다. 그런데 2.3절에서 보듯 통신량이 같으므로 글쓴이는 Stage 1보다 Stage 2를 쓸 이유가 크다고 본다. Stage 3는 GPU당 메모리를 가장 많이 줄이지만 통신이 늘어난다.

### 2.3 통신량: Stage 1·2는 DDP와 같고 Stage 3는 1.5배

통신량은 all-reduce가 reduce-scatter와 all-gather 두 단계로 나뉜다는 항등식을 써서 비교한다. 유도와 Ring 알고리즘 구현은 [집합 통신 글]({% post_url 2025-05-21-distributed-collective-communication %}) 3·4장에 있다. 결과만 쓰면, Ring 알고리즘에서 크기 $$M$$인 텐서를 reduce-scatter 하거나 all-gather 할 때 rank 하나가 보내는 양은 각각 $$\frac{N-1}{N}M$$이다. all-reduce는 그 두 배이다. 논문은 $$\frac{N-1}{N}\approx1$$로 보고 reduce-scatter와 all-gather를 각각 $$\Psi$$, all-reduce를 $$2\Psi$$로 센다.

**DDP**: backward에서 gradient 전체를 all-reduce한다. rank당 $$2\Psi$$이다.

**Stage 1·2**: rank $$i$$가 갱신하는 데 필요한 것은 $$i$$번째 조각의 gradient 합뿐이다. 그래서 all-reduce 대신 reduce-scatter를 한다($$\Psi$$). 각 rank가 자기 조각을 갱신한 뒤에는 갱신된 파라미터를 all-gather해 모든 rank가 전체 파라미터를 다시 갖는다($$\Psi$$). 합은 $$2\Psi$$로 DDP와 같다(논문 7.2.1절). all-reduce의 두 단계 사이에 optimizer step을 끼워 넣은 것뿐이다. Stage 1과 Stage 2는 통신이 같고, gradient를 언제 버리느냐만 다르다.

**Stage 3**: 파라미터가 조각으로만 있으므로 forward에서 층마다 all-gather해야 한다($$\Psi$$). backward에서도 그 층의 파라미터가 다시 필요하다. forward 뒤에 버렸으니 한 번 더 all-gather한다($$\Psi$$). gradient는 Stage 2처럼 reduce-scatter한다($$\Psi$$). step 뒤의 all-gather는 필요 없다. 다음 forward에서 어차피 모으기 때문이다. 합은 $$3\Psi$$로 DDP의 1.5배이다(논문 7.2.2절).

| 방식 | 계속 들고 있는 모델 상태 | step당 통신 (rank당) | 통신 연산 |
|---|---|---|---|
| DDP | $$16\Psi$$ | $$2\Psi$$ | all-reduce(grad) |
| Stage 1 | $$4\Psi + 12\Psi/N_d$$ | $$2\Psi$$ | reduce-scatter(grad) + all-gather(param) |
| Stage 2 | $$2\Psi + 14\Psi/N_d$$ | $$2\Psi$$ | reduce-scatter(grad) + all-gather(param) |
| Stage 3 | $$16\Psi/N_d$$ | $$3\Psi$$ | all-gather(param, fwd) + all-gather(param, bwd) + reduce-scatter(grad) |

Stage 3의 1.5배는 대역폭만 따진 값이다. 실제 비용은 통신을 계산과 얼마나 겹치느냐에 달려 있다. 층 $$l$$을 계산하는 동안 층 $$l+1$$의 파라미터를 미리 all-gather(prefetch)하면 통신이 계산 뒤에 숨는다. 이 타임라인과 FSDP의 prefetch 옵션은 [FSDP 글]({% post_url 2025-11-19-pytorch-fsdp2 %})에서 다룬다.

## 3. PyTorch의 ZeRO Stage 1: ZeroRedundancyOptimizer

### 3.1 소스에서 확인한 동작

PyTorch에는 ZeRO Stage 1 구현인 `torch.distributed.optim.ZeroRedundancyOptimizer`가 들어 있다(`torch/distributed/optim/zero_redundancy_optimizer.py`). 아무 optimizer 클래스나 받아 감싸고, rank마다 자기 몫의 파라미터만 가진 지역 optimizer(`self.optim`)를 만든다. PyTorch 2.11 소스를 읽고 확인한 동작은 세 가지이다.

1. **분할 단위는 텐서이다.** `_partition_parameters()`는 파라미터를 `numel()` 큰 순서로 정렬하고, 지금까지 받은 원소 수가 가장 적은 rank에 하나씩 넣는다(sorted-greedy). 독스트링도 "각 파라미터는 rank 하나에 속하고 쪼개지지 않는다"고 적는다. 논문의 $$P_{os}$$처럼 원소 단위로 정확히 $$1/N_d$$씩 나누지는 않는다.
2. **step 뒤 동기화는 broadcast이다.** `step()`은 `_local_step()`으로 자기 몫을 갱신한 뒤 `_sync_params()`를 부른다. 여기서 rank마다 `_broadcast_params_from_rank(rank)`로 자기가 갱신한 파라미터를 나머지에 broadcast한다. 모든 rank가 한 번씩 보내므로 받는 쪽에서 보면 all-gather와 같은 양이다. `parameters_as_bucket_view=True`면 파라미터별이 아니라 bucket 단위로 보낸다.
3. **gradient는 나누지 않는다.** gradient all-reduce는 감싼 DDP가 그대로 한다. 그래서 통신은 DDP의 all-reduce($$2\Psi$$)에 broadcast($$\Psi$$)가 더해진다. 논문의 Stage 1(reduce-scatter + all-gather, $$2\Psi$$)보다 많다. `overlap_with_ddp=True`를 주면 DDP comm hook 안에서 bucket별로 step을 돌려 이 broadcast를 backward와 겹친다(문서는 실험적 기능이라고 적는다).

### 3.2 rank별 optimizer state 크기

Gloo 2프로세스(CPU)에서 같은 모델을 `torch.optim.Adam`과 `ZeroRedundancyOptimizer(optimizer_class=Adam)`로 5 step씩 학습했다. 모델은 두 가지이다. 하나는 크기가 같은 `Linear(512, 512)` 8개이고, 다른 하나는 `Embedding(20000, 256)` 하나에 작은 `Linear` 2개를 붙인 것이다. rank마다 다른 데이터를 쓴다.

```python
# zero1_gloo.py (출력 순서 맞추는 함수와 spawn 부분은 줄임)
def make_model(kind):
    torch.manual_seed(0)
    if kind == "mlp":       # 크기가 비슷한 층 여러 개
        return nn.Sequential(*[nn.Linear(512, 512) for _ in range(8)])
    else:                   # 큰 임베딩 하나 + 작은 층
        return nn.Sequential(nn.Embedding(20000, 256), nn.Flatten(0, -1),
                             nn.Linear(256, 256), nn.Linear(256, 256))

def state_bytes(opt):
    return sum(t.numel() * t.element_size()
               for s in opt.state.values() for t in s.values() if torch.is_tensor(t))

def run(model, use_zero, rank, kind):
    ddp = DDP(model)
    if use_zero:
        opt = ZeroRedundancyOptimizer(ddp.parameters(), optimizer_class=torch.optim.Adam, lr=1e-3)
    else:
        opt = torch.optim.Adam(ddp.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(100 + rank)   # rank마다 다른 데이터
    for _ in range(5):
        if kind == "mlp":
            x = torch.randn(32, 512, generator=g)
        else:
            x = torch.randint(0, 20000, (1,), generator=g)
        loss = ddp(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return opt

# worker 안에서: 일반 Adam과 ZeRO를 각각 돌린 뒤
mine = [tuple(p.shape) for p in zero.optim.param_groups[0]["params"]]   # 이 rank가 맡은 텐서
# state_bytes(ref), state_bytes(zero.optim), 두 모델 파라미터의 최대 차이를 rank별로 출력
```

```text
== mlp: 파라미터 2,101,248개 (fp32 8.02 MiB) ==
rank 0: 맡은 텐서 8개 [(512, 512), (512, 512), (512, 512), (512, 512), (512,), (512,)] ...
rank 1: 맡은 텐서 8개 [(512, 512), (512, 512), (512, 512), (512, 512), (512,), (512,)] ...
rank 0: Adam state  일반  16.03 MiB  ZeRO-1   8.02 MiB
rank 1: Adam state  일반  16.03 MiB  ZeRO-1   8.02 MiB
rank 0: 일반 Adam 대비 최대 차이 0.00e+00
rank 1: 일반 Adam 대비 최대 차이 0.00e+00

== emb: 파라미터 5,251,584개 (fp32 20.03 MiB) ==
rank 0: 맡은 텐서 1개 [(20000, 256)]
rank 1: 맡은 텐서 4개 [(256, 256), (256, 256), (256,), (256,)]
rank 0: Adam state  일반  40.07 MiB  ZeRO-1  39.06 MiB
rank 1: Adam state  일반  40.07 MiB  ZeRO-1   1.00 MiB
rank 0: 일반 Adam 대비 최대 차이 0.00e+00
rank 1: 일반 Adam 대비 최대 차이 0.00e+00
```

fp32 학습이라 Adam state는 파라미터의 2배(`exp_avg`, `exp_avg_sq`)인 16.03 MiB이다. MLP는 텐서 크기가 고르므로 rank마다 정확히 절반(8.02 MiB)이 된다. 결과는 일반 Adam과 비트 단위로 같다(최대 차이 0). Adam은 원소별 연산이라 어느 rank가 갱신하든 값이 같다.

임베딩 모델에서는 분할이 무너진다. 가장 큰 텐서 `(20000, 256)` 하나가 전체의 97%이다. sorted-greedy는 이 텐서를 rank 0에 통째로 주고, 나머지를 rank 1에 준다. rank 0의 state는 39.06 MiB로 일반 Adam(40.07 MiB)과 거의 같다. 필요한 메모리는 가장 많이 든 rank를 기준으로 정해지므로 이 모델에서 `ZeroRedundancyOptimizer`의 절감은 2.5%뿐이다. 거대한 임베딩이나 출력층이 있는 언어 모델에서 이 문제가 생긴다. DeepSpeed와 FSDP는 파라미터를 평탄화(flatten)하거나 텐서마다 쪼개서 원소 단위로 나누므로 이 문제가 없다.

### 3.3 GPU에서 재려다 막힌 부분

같은 GPU 1장을 프로세스 2개가 나눠 쓰는 구성으로 rank별 CUDA 메모리(`torch.cuda.max_memory_allocated`)도 재려고 했다. 모델은 `Linear(2048, 2048)` 12개(50,356,224개, fp32 192.1 MiB)였다. 그런데 이 환경(Windows, PyTorch 2.11.0+cu128)에서는 Gloo에 CUDA 텐서를 넘기면 프로세스가 접근 위반으로 죽는다. 측정 스크립트는 첫 결과를 출력하기 전에 종료 코드 3221225477(`0xC0000005`)로 끝났다. CUDA 텐서로 `all_reduce` 하나만 부르는 짧은 확인 스크립트도 그 연산을 마치지 못하고 같은 코드로 죽었다. 같은 시리즈의 [NCCL·Gloo 디버깅 글]({% post_url 2025-06-02-distributed-nccl-gloo-debugging %}) 실험에서도 같은 현상이 나왔다.

그래서 GPU 메모리 측정은 하지 못했다. CPU 텐서로 잰 3.2절의 optimizer state 크기가 이 글의 측정값이다. 텐서 크기가 고르면 rank당 state가 1/N이 된다는 결론은 장치와 무관하다. GPU에서 비교하는 방법은 PyTorch 튜토리얼 "Shard Optimizer States with ZeroRedundancyOptimizer"의 예제(GPU 2장, 일반 Adam과 최대 메모리 비교)를 참고한다.

## 4. Stage 1·2·3를 직접 만들기

`ZeroRedundancyOptimizer`에는 Stage 1만 있고 분할 단위도 텐서이다. 세 단계의 차이를 같은 조건에서 보려고 집합 통신 두 개(`reduce_scatter_tensor`, `all_gather_into_tensor`)만으로 Stage 1·2·3를 직접 만들었다. 설계는 다음과 같다.

- 파라미터마다 1차원으로 펴서 rank 수의 배수가 되게 0을 채우고, $$N$$조각으로 나눈다. rank $$i$$가 $$i$$번째 조각을 맡는다. FSDP2의 per-parameter sharding과 같은 방식이다.
- 각 rank는 자기 조각을 fp32 leaf 텐서로 만들어 `torch.optim.Adam`에 넘긴다. Adam state는 자연히 조각 크기만큼만 생긴다.
- 통신 함수를 감싸 호출마다 텐서 크기를 기록한다. 시간은 재지 않는다. 이 환경의 Gloo TCP 루프백 시간은 클러스터 성능을 대표하지 않기 때문이다([집합 통신 글]({% post_url 2025-05-21-distributed-collective-communication %}) 6장).
- 비교 기준은 같은 데이터로 돌린 DDP(gradient all-reduce + 전체 Adam)이다. 모델은 `Linear(256, 256)` 4개($$\Psi$$ = 263,168개, fp32 1.00 MiB), 배치 16, 5 step이다.

mixed precision은 쓰지 않았다. 모든 텐서가 fp32이므로 2장의 2/2/12바이트가 아니라 4/4/8바이트 구성이다. 비율은 달라도 무엇이 $$1/N$$이 되는지는 같다.

### 4.1 공통 도구

```python
# zero_manual.py (일부)
COMM = {}            # 연산 이름 -> 전체 텐서 원소 수 합
def log(op, numel):
    COMM[op] = COMM.get(op, 0) + numel

def reduce_scatter(full):          # full: 길이 N*chunk, 반환: 내 조각(합)
    n = dist.get_world_size()
    out = torch.empty(full.numel() // n)
    log("reduce_scatter", full.numel()); dist.reduce_scatter_tensor(out, full)
    return out

def all_gather(shard):             # shard: 길이 chunk, 반환: 길이 N*chunk
    n = dist.get_world_size()
    out = torch.empty(shard.numel() * n)
    log("all_gather", out.numel()); dist.all_gather_into_tensor(out, shard)
    return out

def padded(t, n):                  # 1차원으로 펴고 n의 배수로 0 채움
    flat = t.detach().reshape(-1)
    pad = (-flat.numel()) % n
    return torch.cat([flat, flat.new_zeros(pad)])

def shard_of(t, rank, n):
    return padded(t, n).chunk(n)[rank].clone()

def unshard(full, shape):          # all_gather 결과에서 패딩을 떼고 원래 모양으로
    return full[: math.prod(shape)].view(shape)
```

### 4.2 Stage 1과 Stage 2: gradient를 언제 버리는가

Stage 1과 Stage 2는 같은 함수로 만들었다. reduce-scatter를 하는 시점만 다르다. Stage 1은 backward가 끝난 뒤 전체 gradient에서 내 조각을 reduce-scatter한다. 그 사이에는 모든 파라미터의 전체 gradient가 쌓여 있다. Stage 2는 `register_post_accumulate_grad_hook`으로 파라미터 하나의 gradient가 다 쌓이는 즉시 reduce-scatter하고 `p.grad = None`으로 버린다. 이 hook은 `.grad`에 누적이 끝난 직후 불린다(`torch/_tensor.py`의 독스트링). 동시에 살아 있는 전체 크기 gradient가 파라미터 하나 분량으로 줄어든다.

```python
# zero_manual.py: run_stage12 (메모리 집계 부분 줄임)
def run_stage12(rank, n, stage):
    m = make_model()
    params = list(m.parameters())
    shards = [shard_of(p, rank, n).requires_grad_() for p in params]   # 내가 갱신할 조각(master)
    opt = torch.optim.Adam(shards, lr=1e-2)

    if stage == 2:
        # gradient가 다 쌓이는 즉시 reduce-scatter 하고 전체 gradient를 버린다
        def hook(p):
            i = idx[id(p)]
            shards[i].grad = reduce_scatter(padded(p.grad, n)) / n
            p.grad = None
        idx = {id(p): i for i, p in enumerate(params)}
        for p in params:
            p.register_post_accumulate_grad_hook(hook)

    for x in batches(rank):
        for p in params: p.grad = None
        loss_fn(m(x)).backward()
        if stage == 1:
            # backward가 끝난 뒤 전체 gradient에서 내 조각만 reduce-scatter
            for p, s in zip(params, shards):
                s.grad = reduce_scatter(padded(p.grad, n)) / n
        opt.step()
        # 갱신한 조각을 all-gather 해서 전체 파라미터를 다시 맞춘다
        with torch.no_grad():
            for p, s in zip(params, shards):
                p.copy_(unshard(all_gather(s.detach()), p.shape))
```

hook 안에서 gradient를 조각으로 바꾸는 방식은 DeepSpeed Stage 2가 실제로 하는 일과 방향이 같다. DeepSpeed는 여기에 bucket(`reduce_bucket_size`)을 더해 여러 파라미터를 모아 한 번에 보내고, `overlap_comm`으로 backward 계산과 겹친다. 이 실습은 파라미터마다 동기 통신을 하므로 겹치기는 없다.

### 4.3 Stage 3: 쓸 때만 모으는 Linear

Stage 3에서는 모듈이 전체 파라미터를 들고 있지 않다. `autograd.Function`으로 Linear 하나를 만들었다. forward에서 조각을 all-gather해 계산한 뒤 전체 파라미터를 버린다. backward에 쓰려고 저장하는 것은 입력 `x`와 조각뿐이다. backward에서 weight를 다시 all-gather하고, 전체 gradient를 계산해 바로 reduce-scatter한다. autograd에는 조각 크기 gradient를 돌려주므로 조각 leaf 텐서의 `.grad`에는 조각만 쌓인다. 커스텀 `Function`의 규칙은 [커스텀 autograd Function 글]({% post_url 2025-04-24-pytorch-custom-autograd-function %})에 있다.

```python
# zero_manual.py: Stage 3 (임시 메모리 집계 줄임)
class GatheredLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_s, b_s, w_shape, b_shape):
        w = unshard(all_gather(w_s), w_shape); b = unshard(all_gather(b_s), b_shape)
        y = F.linear(x, w, b)                 # 계산이 끝나면 전체 파라미터를 버린다
        ctx.save_for_backward(x, w_s, b_s)    # 조각과 입력만 저장
        ctx.shapes = (w_shape, b_shape)
        return y

    @staticmethod
    def backward(ctx, gy):
        n = dist.get_world_size()
        x, w_s, b_s = ctx.saved_tensors
        w_shape, b_shape = ctx.shapes
        w = unshard(all_gather(w_s), w_shape)  # backward에서 다시 all-gather
        gx = gy @ w
        gw = gy.t() @ x; gb = gy.sum(0)
        gw_s = reduce_scatter(padded(gw, n)) / n
        gb_s = reduce_scatter(padded(gb, n)) / n
        return gx, gw_s, gb_s, None, None

def run_stage3(rank, n):
    m = make_model()
    layers = [(shard_of(l.weight, rank, n).requires_grad_(), shard_of(l.bias, rank, n).requires_grad_(),
               l.weight.shape, l.bias.shape) for l in m]
    del m                                         # 전체 파라미터는 버린다
    opt = torch.optim.Adam([t for w, b, _, _ in layers for t in (w, b)], lr=1e-2)
    for x in batches(rank):
        opt.zero_grad(set_to_none=False)
        h = x
        for w, b, ws, bs in layers:
            h = GatheredLinear.apply(h, w, b, ws, bs)
        loss_fn(h).backward()
        opt.step()                                # all-gather 없이 끝난다
```

bias의 gradient는 backward에서 weight 없이 계산되므로 bias는 backward에서 다시 모으지 않았다. 실제 구현(FSDP, DeepSpeed Stage 3)은 층 하나가 아니라 묶음 단위로 all-gather하고, 다음 묶음을 미리 모은다.

### 4.4 결과: 메모리와 통신량

rank 0이 step 5회 뒤 계속 들고 있는 텐서 바이트를 항목별로 셌다. "임시 최대"는 한 step 안에서 동시에 살아 있던 전체 크기 텐서의 최대치이다. Stage 1·2는 전체 크기 gradient, Stage 3는 all-gather로 펼친 파라미터를 기준으로 코드 안에서 직접 집계했다(할당기 통계가 아니다). 통신량은 step당 호출한 연산의 텐서 크기를 $$\Psi$$ 단위로 적었다. 마지막의 "rank당 송신"은 Ring 알고리즘 기준으로 환산한 값이다(all-reduce $$2\frac{N-1}{N}M$$, 나머지 $$\frac{N-1}{N}M$$).

```bash
/d/pytorch-blog-lab/labpy zero_manual.py 2
/d/pytorch-blog-lab/labpy zero_manual.py 4
```

```text
N=2, Ψ=263,168 (fp32 1.00 MiB), step 5회, rank 0 기준
방식     |   param |    grad |    Adam |      합계 |    임시 최대 |    DDP 대비 차이 | 통신량(step당, Ψ 배수)
DDP    |    1.00 |    1.00 |    2.01 |    4.02 |        - |     0.00e+00 | all_reduce 1.00  → rank당 송신 1.00Ψ
Stage1 |    1.51 |    1.51 |    1.00 |    4.02 |     1.00 |     0.00e+00 | reduce_scatter 1.00, all_gather 1.00  → rank당 송신 1.00Ψ
Stage2 |    1.51 |    0.50 |    1.00 |    3.01 |     0.25 |     0.00e+00 | reduce_scatter 1.00, all_gather 1.00  → rank당 송신 1.00Ψ
Stage3 |    0.50 |    0.50 |    1.00 |    2.01 |     0.25 |     0.00e+00 | all_gather 2.00, reduce_scatter 1.00  → rank당 송신 1.50Ψ
N=4, Ψ=263,168 (fp32 1.00 MiB), step 5회, rank 0 기준
방식     |   param |    grad |    Adam |      합계 |    임시 최대 |    DDP 대비 차이 | 통신량(step당, Ψ 배수)
DDP    |    1.00 |    1.00 |    2.01 |    4.02 |        - |     0.00e+00 | all_reduce 1.00  → rank당 송신 1.50Ψ
Stage1 |    1.25 |    1.25 |    0.50 |    3.01 |     1.00 |     0.00e+00 | reduce_scatter 1.00, all_gather 1.00  → rank당 송신 1.50Ψ
Stage2 |    1.25 |    0.25 |    0.50 |    2.01 |     0.25 |     0.00e+00 | reduce_scatter 1.00, all_gather 1.00  → rank당 송신 1.50Ψ
Stage3 |    0.25 |    0.25 |    0.50 |    1.00 |     0.25 |     0.00e+00 | all_gather 2.00, reduce_scatter 1.00  → rank당 송신 2.25Ψ
```

단위는 MiB이다. 표로 옮기면 다음과 같다(N=4, rank 0).

| 방식 | param | grad | Adam | 합계 | 임시 최대 | rank당 송신 |
|---|---|---|---|---|---|---|
| DDP | 1.00 | 1.00 | 2.01 | 4.02 | - | 1.50Ψ |
| Stage 1 | 1.25 | 1.25 | 0.50 | 3.01 | 1.00 | 1.50Ψ |
| Stage 2 | 1.25 | 0.25 | 0.50 | 2.01 | 0.25 | 1.50Ψ |
| Stage 3 | 0.25 | 0.25 | 0.50 | **1.00** | 0.25 | 2.25Ψ |

결과에서 볼 것은 다섯 가지이다.

1. **결과가 같다.** 네 방식 모두 DDP와 파라미터 차이가 0이다. ZeRO는 계산을 바꾸지 않고 저장 위치만 바꾼다. 이 실험에서는 reduce-scatter 합과 all-reduce 합의 덧셈 순서까지 같아 비트 단위로 일치했다. 다른 백엔드나 bucket 구성에서는 덧셈 순서가 달라져 마지막 자리가 다를 수 있다.
2. **Adam state가 1/N이 된다.** Stage 1부터 Adam이 2.01 → 1.00(N=2) → 0.50 MiB(N=4)로 줄어든다.
3. **Stage 1의 param·grad가 오히려 1.25배이다.** 전체 파라미터·gradient(1.00)에 조각 master 파라미터와 조각 gradient(0.25)가 더해졌다. fp32만 쓰는 이 실험에서는 master 조각이 전체 파라미터의 중복이다. mixed precision에서는 전체 쪽이 fp16(2Ψ), 조각 쪽이 fp32 master라서 중복이 아니다. 그래서 이 실험의 합계 비율을 2장의 16Ψ 식과 그대로 비교하면 안 된다.
4. **Stage 2는 gradient를 버린다.** grad가 1.25 → 0.25 MiB이고, 임시 최대도 1.00 → 0.25 MiB이다. 0.25 MiB는 `Linear(256, 256)` weight 하나(256×256×4바이트)이다. Stage 1은 backward가 끝날 때 모든 gradient(1.00 MiB)가 동시에 살아 있다.
5. **통신은 Stage 3만 늘어난다.** 호출한 텐서 크기로 보면 DDP는 all-reduce 1Ψ, Stage 1·2는 reduce-scatter 1Ψ + all-gather 1Ψ, Stage 3는 all-gather 2Ψ + reduce-scatter 1Ψ이다. Ring 기준 rank당 송신으로 바꾸면 N=4에서 1.50Ψ, 1.50Ψ, 1.50Ψ, 2.25Ψ이다. Stage 3가 정확히 1.5배이다. N이 커지면 $$\frac{N-1}{N}\to1$$이 되어 논문의 $$2\Psi$$와 $$3\Psi$$에 가까워진다.

## 5. ZeRO-Offload와 ZeRO-Infinity

Stage 3로도 모자라면 GPU 밖 메모리를 쓴다. 이 환경에서는 실행하지 않았다. 아래 수치는 모두 논문 초록에서 인용했다.

**ZeRO-Offload**(Ren et al. 2021)는 optimizer state와 gradient를 CPU 메모리로 내리고, optimizer step도 CPU에서 계산한다. GPU에는 fp16 파라미터와 forward·backward 계산만 남는다. CPU의 Adam이 병목이 되지 않도록 SIMD로 최적화한 CPU Adam을 쓰고, CPU step과 GPU 계산을 한 step 어긋나게 겹치는 방법도 제안한다. 논문은 V100 1장에서 13B 파라미터 이상을 학습할 수 있다고 보고한다. PyTorch만 쓸 때보다 10배 큰 모델이다. 10B 모델에서 GPU 1장당 40 TFLOPS를 낸다고 적는다.

**ZeRO-Infinity**(Rajbhandari et al. 2021)는 Stage 3 위에서 파라미터까지 CPU와 NVMe로 내린다. GPU·CPU·NVMe를 한 메모리 계층으로 묶고, 필요한 층을 미리 GPU로 올린다. 논문은 오프로드 없이는 1조 파라미터 모델을 담는 데 V100 800장이 필요하다고 계산한다. ZeRO-Infinity로는 DGX-2 노드 1대에서 1조 파라미터 모델을 미세 조정할 수 있다고 보고한다. V100 512장에서 25 PFLOPS 이상(이론 최대의 40%)을 냈다고 적는다.

오프로드는 GPU 메모리를 아끼는 대신 PCIe 대역폭을 쓴다. GPU 메모리(HBM)는 TB/s 단위이고 PCIe 4.0 x16은 한 방향 약 32 GB/s이다. 배치가 작으면 계산이 짧아 전송을 숨기지 못하고 step이 느려진다. 전송을 숨기는 원리(pinned memory, 비동기 복사)는 [pinned memory 글]({% post_url 2025-04-19-pytorch-pinned-memory-non-blocking %})에서 다뤘다.

## 6. 실제 구현에서 쓰는 법

### 6.1 DeepSpeed 설정

이 환경(Windows)에서는 DeepSpeed를 설치·실행하지 않았다. 아래는 설정 키 이름을 DeepSpeed 설정 문서와 대조한 예시이다.

```python
# DeepSpeed ZeRO Stage 2 설정 예시 (개념 코드, 이 환경에서 실행하지 않음)
ds_config = {
    "train_micro_batch_size_per_gpu": 4,
    "gradient_accumulation_steps": 8,
    "bf16": {"enabled": True},
    "zero_optimization": {
        "stage": 2,
        "overlap_comm": True,            # backward 중 reduce-scatter를 겹친다
        "contiguous_gradients": True,    # gradient 조각을 연속 버퍼에 모아 단편화를 줄인다
        "reduce_bucket_size": 5e8,       # 한 번에 reduce할 원소 수
        "offload_optimizer": {"device": "cpu", "pin_memory": True},  # ZeRO-Offload
    },
}

# Stage 3로 바꿀 때 추가하는 키
ds_config["zero_optimization"].update({
    "stage": 3,
    "stage3_prefetch_bucket_size": 5e8,          # 미리 all-gather할 크기
    "stage3_param_persistence_threshold": 1e5,   # 이보다 작은 파라미터는 나누지 않고 계속 들고 있는다
    "stage3_gather_16bit_weights_on_model_save": True,  # 저장할 때 전체 가중치를 모은다
    "offload_param": {"device": "cpu", "pin_memory": True},  # ZeRO-Infinity, Stage 3에서만
})

# model_engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=ds_config)
# loss = model_engine(batch); model_engine.backward(loss); model_engine.step()
```

`stage3_param_persistence_threshold`는 4장의 실습에서 보인 비용과 관련이 있다. bias나 LayerNorm 같은 작은 파라미터는 나눠도 아끼는 메모리가 적은데 all-gather 호출은 똑같이 늘어난다. 그래서 일정 크기 아래는 나누지 않는다.

### 6.2 PyTorch 안에서의 대응

| ZeRO | PyTorch에서 가장 가까운 것 |
|---|---|
| Stage 1 | `ZeroRedundancyOptimizer` (텐서 단위 분할, 3장) |
| Stage 2 | FSDP2 `fully_shard(..., reshard_after_forward=False)` (파라미터는 forward 뒤에도 펼쳐 둔다) |
| Stage 3 | FSDP2 `fully_shard(..., reshard_after_forward=True)` (기본값 `None`은 루트가 아닌 모듈에서 `True`) |
| Offload | FSDP2 `offload_policy=CPUOffloadPolicy()` |

FSDP의 `reshard_after_forward=False`는 Stage 2와 정확히 같지는 않다. 파라미터를 forward 뒤에 펼쳐 둔 채 backward까지 유지하므로 Stage 2처럼 backward의 all-gather가 없다. 다만 그 사이 그 층의 전체 파라미터를 들고 있다. 자세한 대응과 사용법은 [FSDP 글]({% post_url 2025-11-19-pytorch-fsdp2 %})에서, DeepSpeed·FSDP·Accelerate 선택 기준은 [비교 글]({% post_url 2025-12-11-distributed-deepspeed-fsdp-accelerate %})에서 다룬다.

## 7. 함정과 체크리스트

1. **ZeRO는 activation을 줄이지 않는다.** 2장의 식은 모델 상태만 센다. 긴 시퀀스에서 OOM이 나면 Stage를 올려도 소용없다. activation checkpointing이나 micro batch 축소가 먼저이다.
2. **`ZeroRedundancyOptimizer`는 텐서 단위로 나눈다.** 큰 임베딩이 하나 있으면 한 rank에 몰린다(3.2절의 39.06 MiB 대 1.00 MiB). rank별 `zero.optim` state 크기를 출력해 확인한다.
3. **`ZeroRedundancyOptimizer`의 state_dict는 rank마다 조각이다.** 전체 상태를 저장하려면 모든 rank에서 `consolidate_state_dict(to=0)`을 부른 뒤 rank 0에서 `state_dict()`를 부른다. 한 rank만 부르면 집합 통신이 맞지 않아 멈춘다. rank 수가 바뀌는 복원은 [분산 체크포인트 글]({% post_url 2026-01-09-pytorch-distributed-checkpoint %})에서 다룬다.
4. **Stage 3에서 파라미터를 직접 읽으면 조각이 나온다.** forward 밖에서 `model.weight`를 보면 조각이거나 빈 텐서이다. 가중치를 저장·평가할 때는 DeepSpeed `stage3_gather_16bit_weights_on_model_save`나 FSDP의 full state dict로 모은다.
5. **Stage 3는 작은 모델에서 손해이다.** 모델 상태가 GPU에 들어가면 Stage 3의 추가 all-gather($$\Psi$$)와 늘어난 호출 수가 그대로 비용이 된다. 메모리가 충분하면 Stage 2(또는 DDP)가 빠르다.
6. **gradient accumulation은 Stage 2와 충돌하기 쉽다.** micro batch마다 reduce-scatter하면 통신이 accumulation 횟수만큼 늘어난다. 쌓아 두면 그만큼 gradient 메모리가 필요하다. DDP의 `no_sync()` 문제와 구조가 같다([no_sync 글]({% post_url 2025-07-26-pytorch-ddp-no-sync-accumulation %})).
7. **결과 일치를 먼저 확인한다.** 직접 구현하거나 설정을 바꿀 때는 4.4절처럼 같은 데이터로 DDP와 몇 step 비교한다. 차이가 rounding 수준이 아니면 gradient를 $$N$$으로 나누는 위치, 패딩 처리, 조각 순서를 의심한다.

## 8. 정리

- 데이터 병렬은 모든 rank가 모델 상태 $$16\Psi$$(mixed precision Adam)를 똑같이 들고 있다. 그 75%가 fp32 optimizer state이다.
- Stage 1은 optimizer state를, Stage 2는 gradient까지, Stage 3는 파라미터까지 rank 수로 나눈다. GPU당 메모리는 $$4\Psi+12\Psi/N_d$$, $$2\Psi+14\Psi/N_d$$, $$16\Psi/N_d$$이다.
- Stage 1·2는 all-reduce를 reduce-scatter와 all-gather로 나누고 그 사이에 step을 끼운다. 통신량은 DDP와 같은 $$2\Psi$$이다. Stage 3는 파라미터를 forward·backward에서 두 번 모아 $$3\Psi$$이다.
- PyTorch의 `ZeroRedundancyOptimizer`는 텐서 단위로 나누는 Stage 1이다. 텐서 크기가 고르면 state가 정확히 1/N이 되고, 큰 텐서 하나가 있으면 분할이 무너진다.
- 집합 통신 두 개로 만든 Stage 1·2·3는 DDP와 같은 결과를 냈다. 메모리 항목별 감소와 Stage 3의 1.5배 통신도 그대로 나타났다.

다음 글은 ZeRO-3를 PyTorch에 구현한 [FSDP와 FSDP2]({% post_url 2025-11-19-pytorch-fsdp2 %})이다.

## 참고 자료

- Rajbhandari et al., "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models", SC 2020. [https://arxiv.org/abs/1910.02054](https://arxiv.org/abs/1910.02054)
- Ren et al., "ZeRO-Offload: Democratizing Billion-Scale Model Training", USENIX ATC 2021. [https://arxiv.org/abs/2101.06840](https://arxiv.org/abs/2101.06840)
- Rajbhandari et al., "ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning", SC 2021. [https://arxiv.org/abs/2104.07857](https://arxiv.org/abs/2104.07857)
- PyTorch 문서, `ZeroRedundancyOptimizer`. [https://pytorch.org/docs/stable/distributed.optim.html](https://pytorch.org/docs/stable/distributed.optim.html)
- PyTorch 튜토리얼, "Shard Optimizer States with ZeroRedundancyOptimizer". [https://pytorch.org/tutorials/recipes/zero_redundancy_optimizer.html](https://pytorch.org/tutorials/recipes/zero_redundancy_optimizer.html)
- PyTorch 소스, `torch/distributed/optim/zero_redundancy_optimizer.py` (`_partition_parameters`, `_sync_params`, `_broadcast_params_from_rank`). [https://github.com/pytorch/pytorch/blob/main/torch/distributed/optim/zero_redundancy_optimizer.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/optim/zero_redundancy_optimizer.py)
- PyTorch 소스, `torch/_tensor.py` (`register_post_accumulate_grad_hook`). [https://github.com/pytorch/pytorch/blob/main/torch/_tensor.py](https://github.com/pytorch/pytorch/blob/main/torch/_tensor.py)
- PyTorch 문서, `torch.distributed` 집합 통신(`reduce_scatter_tensor`, `all_gather_into_tensor`). [https://pytorch.org/docs/stable/distributed.html](https://pytorch.org/docs/stable/distributed.html)
- DeepSpeed 문서, ZeRO 튜토리얼. [https://www.deepspeed.ai/tutorials/zero/](https://www.deepspeed.ai/tutorials/zero/)
- DeepSpeed 문서, 설정 JSON(`zero_optimization`). [https://www.deepspeed.ai/docs/config-json/](https://www.deepspeed.ai/docs/config-json/)
- PyTorch 문서, FSDP2 `fully_shard`. [https://pytorch.org/docs/stable/distributed.fsdp.fully_shard.html](https://pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)
