---
title: "[Distributed] Tensor Parallel과 Pipeline Parallel: Megatron-LM 방식 이해하기"
date: 2025-10-05 13:15:00 +0900
last_modified_at: 2026-04-26 20:05:00 +0900
categories: [PyTorch, Distributed]
tags: [pytorch, distributed, tensor-parallel, pipeline-parallel, megatron-lm, dtensor, device-mesh, gpipe]
description: "한 층이 GPU 한 장에 안 들어가거나 층이 너무 많을 때 모델 자체를 나누는 Tensor Parallel과 Pipeline Parallel을 Megatron-LM의 분할 규칙, GPipe·1F1B 스케줄, Gloo 2·4프로세스 실습으로 정리한다."
math: true
---

> - **먼저 읽을 글**: [집합 통신 정리]({% post_url 2025-05-21-distributed-collective-communication %}), [ZeRO Stage 1·2·3]({% post_url 2025-09-03-distributed-zero-stages %})
> - **다루는 API**: `torch.distributed.tensor.parallel`(`ColwiseParallel`, `RowwiseParallel`, `SequenceParallel`), `init_device_mesh`, `torch.distributed.pipelining`(`PipelineStage`, `ScheduleGPipe`, `Schedule1F1B`)
{: .prompt-tip }

> 데이터 병렬(DDP)은 GPU마다 모델 전체를 들고 있다. ZeRO와 FSDP는 파라미터를 나눠 저장하지만 계산할 때는 한 층의 가중치를 다시 모은다. 그런데 hidden 크기가 커서 한 층의 행렬곱 자체가 GPU 한 장에 버겁거나, 층이 수백 개라 한 장으로는 activation까지 감당이 안 되는 경우가 있다. 이때는 데이터가 아니라 모델의 계산을 나눠야 한다. 층 안의 행렬을 자르는 방법이 Tensor Parallel이고, 층 묶음을 GPU마다 나눠 맡기는 방법이 Pipeline Parallel이다.

## 1. 모델을 나누는 두 축

데이터 병렬 계열(DDP, ZeRO, FSDP)은 batch를 나눈다. 각 GPU는 서로 다른 샘플로 같은 층 전체를 계산한다. 모델 병렬(model parallelism)은 계산 자체를 나누며, 나누는 방향에 따라 둘로 갈린다.

| 구분 | 나누는 대상 | 통신 시점 | 통신 연산 | 주로 두는 곳 |
|---|---|---|---|---|
| 데이터 병렬(DP) | batch | step마다 gradient | all-reduce(또는 reduce-scatter/all-gather) | 노드 사이 |
| Tensor Parallel(TP) | 한 층의 가중치 행렬 | 층마다 forward·backward | all-reduce(SP를 쓰면 all-gather/reduce-scatter) | 노드 안(NVLink) |
| Pipeline Parallel(PP) | 층 묶음(stage) | stage 경계에서 micro-batch마다 | point-to-point send/recv | 노드 사이 |

**Tensor Parallel**(TP, 텐서 병렬)은 한 층의 행렬곱을 여러 GPU가 나눠 계산한다. 층마다 통신이 들어가므로 대역폭이 큰 연결이 필요하다. **Pipeline Parallel**(PP, 파이프라인 병렬)은 층을 순서대로 끊어 GPU마다 몇 개씩 맡긴다. 경계의 activation만 오가므로 통신량은 적지만, 앞 stage가 끝나야 뒤 stage가 시작하는 의존성 때문에 GPU가 노는 시간(bubble)이 생긴다.

이 글은 Megatron-LM 논문 두 편이 정한 방식을 따라간다. Shoeybi et al.(2019)은 transformer 층 안을 자르는 TP 규칙을 제시했다. 8.3B 모델을 512 GPU로 학습해 15.1 PetaFLOPs, 76% scaling efficiency를 냈다고 보고했다. Narayanan et al.(2021)은 TP·PP·DP를 조합한 3D 병렬과 interleaved 1F1B 스케줄로 1조 파라미터 모델을 3072 GPU에서 502 petaFLOP/s로 학습했다. 실습 환경은 GPU가 1장이고 NCCL도 없어서 그런 규모를 잴 수 없다. 대신 Gloo CPU 프로세스 2·4개로 분할 규칙이 단일 모델과 같은 값을 내는지 확인하고, 스케줄의 bubble을 시뮬레이터와 `torch.distributed.pipelining` 실측으로 본다.

## 2. Tensor Parallel: MLP를 column → row로 자른다

Transformer의 MLP 블록은 두 행렬곱 사이에 GeLU가 있다.

$$
Y = \mathrm{GeLU}(XA), \qquad Z = \mathrm{Dropout}(YB)
$$

$$X$$는 $$[bs, h]$$, $$A$$는 $$[h, 4h]$$, $$B$$는 $$[4h, h]$$이다. 첫 행렬 $$A$$를 자르는 방법은 두 가지이다.

- 행(입력 차원)으로 자르면 $$X$$도 열로 잘라야 한다. $$XA = X_1A_1 + X_2A_2$$가 되고, 각 GPU가 가진 것은 부분합이다. GeLU는 비선형이라 $$\mathrm{GeLU}(X_1A_1 + X_2A_2) \ne \mathrm{GeLU}(X_1A_1) + \mathrm{GeLU}(X_2A_2)$$이다. GeLU 앞에서 동기화가 필요하다.
- 열(출력 차원)로 자르면 $$A = [A_1, A_2]$$이고 각 GPU가 $$[\mathrm{GeLU}(XA_1), \mathrm{GeLU}(XA_2)] = [Y_1, Y_2]$$를 독립적으로 계산한다. GeLU는 원소별 연산이라 통신이 필요 없다.

Megatron-LM은 두 번째 방법을 택한다. 이 방법을 column parallel이라고 부른다. 이어지는 $$B$$는 행으로 자른다(row parallel). $$Y$$가 이미 열로 나뉘어 있으므로 각 GPU는 자기 조각만으로 $$Y_iB_i$$를 계산할 수 있다.

$$
Z = YB = [Y_1, Y_2]\begin{bmatrix} B_1 \\ B_2 \end{bmatrix} = Y_1B_1 + Y_2B_2
$$

마지막 덧셈 하나가 all-reduce이다. MLP 블록 하나의 forward에서 통신은 이 all-reduce 한 번뿐이다.

![column parallel과 row parallel로 나눈 MLP](/assets/img/posts/distributed-tensor-pipeline-parallel/tp-mlp.webp)
_그림 1. MLP의 첫 행렬은 열로, 둘째 행렬은 행으로 자른다. GeLU까지는 GPU마다 독립이고 끝에서 부분합을 all-reduce 한다. (출처: Megatron-LM 논문 그림 3을 바탕으로 다시 그림)_

backward도 대칭이다. 입력 $$X$$는 두 GPU에 복제되어 있고 각 GPU가 계산한 $$\partial L/\partial X$$는 자기 조각 $$A_i$$를 거친 부분합이다. 앞 층으로 넘기려면 이것도 all-reduce로 더해야 한다. 논문은 이 두 지점을 켤레 연산자로 정의한다.

- $$f$$: forward는 항등, backward는 all-reduce. 블록 입구에 둔다.
- $$g$$: forward는 all-reduce, backward는 항등. 블록 출구에 둔다.

bias와 dropout은 all-reduce 뒤에 한 번만 적용한다. 각 GPU가 bias를 더하고 all-reduce 하면 bias가 GPU 수만큼 더해지기 때문이다. Dropout은 all-reduce 뒤 텐서가 GPU마다 같으므로, 같은 마스크를 쓰도록 TP 그룹 안의 난수 상태를 맞춰야 한다.

## 3. 직접 구현해 단일 MLP와 비교하기

$$f$$와 $$g$$는 `torch.autograd.Function` 두 개로 쓸 수 있다(사용자 정의 autograd는 [커스텀 autograd Function 글]({% post_url 2025-04-24-pytorch-custom-autograd-function %}) 참고). 아래는 Gloo 프로세스 2개(CPU)로 돌린 `tp_mlp_manual.py`의 핵심이다. 실행 준비와 비교 코드는 줄였다.

```python
H, FFN, B, S = 8, 32, 2, 4  # hidden, ffn, batch, seq

class CopyToTP(torch.autograd.Function):
    """Megatron의 f: forward는 항등, backward는 all-reduce"""
    @staticmethod
    def forward(ctx, x):
        return x
    @staticmethod
    def backward(ctx, g):
        g = g.clone(); dist.all_reduce(g); CALLS["bwd_allreduce"] += 1
        return g

class ReduceFromTP(torch.autograd.Function):
    """Megatron의 g: forward는 all-reduce, backward는 항등"""
    @staticmethod
    def forward(ctx, x):
        x = x.clone(); dist.all_reduce(x); CALLS["fwd_allreduce"] += 1
        return x
    @staticmethod
    def backward(ctx, g):
        return g

class ParallelMLP(nn.Module):
    def __init__(self, full: nn.Sequential, rank, world):
        super().__init__()
        fc1, fc2 = full[0], full[2]
        n = FFN // world
        # fc1(A): 출력 차원(열)을 자른다. nn.Linear weight는 [out, in]이라 dim 0
        self.w1 = nn.Parameter(fc1.weight.detach()[rank*n:(rank+1)*n].clone())
        self.b1 = nn.Parameter(fc1.bias.detach()[rank*n:(rank+1)*n].clone())
        # fc2(B): 입력 차원(행)을 자른다. weight [out, in]의 dim 1
        self.w2 = nn.Parameter(fc2.weight.detach()[:, rank*n:(rank+1)*n].clone())
        self.b2 = nn.Parameter(fc2.bias.detach().clone())  # bias는 all-reduce 뒤 한 번만 더한다
    def forward(self, x):
        x = CopyToTP.apply(x)
        y = F.gelu(F.linear(x, self.w1, self.b1))   # [B,S,FFN/2], 통신 없음
        z = F.linear(y, self.w2)                     # 부분합 [B,S,H]
        z = ReduceFromTP.apply(z)                    # all-reduce 1번
        return z + self.b2

# worker(rank) 안에서: 같은 seed로 만든 단일 MLP(full)와 같은 입력 x로 비교한다
ref = full(x); ref.square().sum().backward()
tp = ParallelMLP(full, rank, world)
out = tp(x); out.square().sum().backward()
```

```text
[rank 0] w1 (16, 8) w2 (8, 16) 파라미터 280/552
[rank 0] 최대 오차 out=6.0e-08, x.grad=7.5e-08, w1.grad=1.2e-07, w2.grad=9.5e-07, b2.grad=4.8e-07
[rank 0] all-reduce 횟수 forward=1 backward=1
[rank 1] w1 (16, 8) w2 (8, 16) 파라미터 280/552
[rank 1] 최대 오차 out=6.0e-08, x.grad=7.5e-08, w1.grad=1.2e-07, w2.grad=2.4e-07, b2.grad=4.8e-07
[rank 1] all-reduce 횟수 forward=1 backward=1
```

출력과 입력 gradient, 각 rank가 가진 가중치 조각의 gradient가 단일 MLP와 FP32 반올림 오차 수준(최대 9.5e-7)에서 같다. rank마다 파라미터는 552개 중 280개이다. 두 행렬은 정확히 절반씩이지만 복제된 `b2`(8개) 때문에 전체로는 절반(276)보다 조금 많다. 통신은 forward와 backward에서 all-reduce 한 번씩이다.

주의할 점은 논문의 "열로 자른다"가 $$XA$$ 표기 기준이라는 것이다. `nn.Linear`의 weight는 $$[\text{out}, \text{in}]$$ 모양으로 저장되고 $$xW^\top$$을 계산하므로, column parallel은 weight의 dim 0을, row parallel은 dim 1을 자른다. 뒤에 나오는 PyTorch API의 placement도 이 기준을 따른다.

## 4. Attention: head 단위로 자른다

Self-attention도 같은 패턴을 쓴다. Q·K·V projection을 column parallel로 자르되, 자르는 단위를 head로 맞춘다. head끼리는 softmax까지 서로 독립이므로 각 GPU는 자기 head의 attention을 통신 없이 끝낸다. 출력 projection은 row parallel로 자르고 끝에서 all-reduce 한다.

`tp_attn_sp.py`에서 head 4개짜리 attention을 프로세스 2개로 나눴다. 아래는 TP 부분이다.

```python
D, NH, B, S = 16, 4, 2, 6   # 모델 차원, head 수, batch, seq
HD = D // NH

def tp_attn(x, Wqkv, bqkv, Wo, bo, rank, world):
    nh = NH // world                      # 이 rank가 맡는 head 수
    cols = slice(rank*nh*HD, (rank+1)*nh*HD)
    # QKV: q·k·v 각각에서 내 head에 해당하는 행만 가져온다 (column parallel)
    Wq, Wk, Wv = Wqkv.split(D, 0); bq, bk, bv = bqkv.split(D, 0)
    q = F.linear(x, Wq[cols], bq[cols]); k = F.linear(x, Wk[cols], bk[cols]); v = F.linear(x, Wv[cols], bv[cols])
    q, k, v = [t.view(B, S, nh, HD).transpose(1, 2) for t in (q, k, v)]
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # head끼리는 독립이라 통신 없음
    part = F.linear(o.transpose(1, 2).reshape(B, S, nh*HD), Wo[:, cols])  # row parallel → 부분합
    return part, nh

# (1) TP: 입력 전체 복제, 출력에서 all-reduce
part, nh = tp_attn(ln(x), Wqkv, bqkv, Wo, bo, rank, world)
out = part.clone(); dist.all_reduce(out); out = out + bo
```

```text
rank 0: head 2개 담당 | TP 출력 오차 5.4e-07 | SP LayerNorm 입력 (2, 3, 16) → 출력 조각 (2, 3, 16), 오차 5.4e-07
rank 1: head 2개 담당 | TP 출력 오차 5.4e-07 | SP LayerNorm 입력 (2, 3, 16) → 출력 조각 (2, 3, 16), 오차 4.8e-07
```

TP 출력은 오차 5.4e-7로 단일 attention과 같다(SP 열은 5장에서 설명한다). 여기서 QKV를 한 행렬 `Wqkv`로 붙여 두었을 때 단순히 앞 절반 행을 자르면 안 된다. 앞 절반에는 Q 전체와 K 일부가 들어 있다. Q·K·V를 각각 나눈 다음 head 범위를 골라야 한다. 실제 체크포인트를 TP로 불러올 때 자주 틀리는 곳이다. head 수가 TP 크기로 나누어떨어져야 한다는 제약도 여기서 나온다.

Transformer 층 하나는 attention 블록과 MLP 블록으로 이루어지므로 통신은 forward에 all-reduce 2번, backward에 2번이다. Megatron-LM 논문(3장)도 층당 forward 2번, backward 2번, 합계 4번이라고 적는다. 한 번의 all-reduce 크기는 activation $$[b, s, h]$$ 전체이다. Ring all-reduce는 GPU당 데이터의 약 2배를 주고받는다([집합 통신 글]({% post_url 2025-05-21-distributed-collective-communication %})의 Ring 분석). 이 양이 층마다 GPU 수와 무관하게 오가므로, Narayanan et al.(2021) 3.2절은 TP 크기를 한 서버의 GPU 수(DGX A100이면 8) 이하로 두라고 권한다. 노드를 넘는 느린 링크에서는 TP의 통신 비용을 감당하기 어렵다는 것이 논문의 결론이다.

## 5. Sequence Parallel: 복제된 구간의 activation을 나눈다

TP를 쓰면 행렬곱의 가중치와 activation은 GPU 수만큼 줄어든다. 그러나 블록 사이의 LayerNorm, dropout, residual 덧셈은 여전히 전체 텐서 $$[b, s, h]$$를 GPU마다 똑같이 들고 계산한다. Korthikanti et al.(2022)은 이 구간을 sequence 방향으로 나누는 **Sequence Parallel**(SP)을 제안했다. LayerNorm과 dropout은 토큰별 연산이라 sequence를 잘라도 결과가 같다.

통신 구조는 all-reduce를 쪼갠 형태이다. all-reduce는 reduce-scatter와 all-gather를 이어 붙인 것과 같은데, SP는 이 둘을 블록 경계로 옮긴다.

- 블록 입구 $$g$$: sequence로 나뉜 LayerNorm 출력을 all-gather 해 전체 sequence를 만든다.
- 블록 출구 $$\bar g$$: row parallel의 부분합을 all-reduce 대신 reduce-scatter 한다. 결과는 합산이 끝난 sequence 조각이다.

통신량은 TP의 all-reduce와 같다(논문 4.2.2절: all-reduce 4번 대신 all-gather 4번과 reduce-scatter 4번). 앞 `tp_attn_sp.py`의 두 번째 부분이 이 흐름을 그대로 구현한다.

```python
# (2) SP: LayerNorm 구간은 seq를 나눠 들고 있다가, attention 앞에서 all-gather, 뒤에서 reduce-scatter
s = S // world
x_shard = x[:, rank*s:(rank+1)*s]                  # 내 seq 조각 [B,S/2,D]
h_shard = ln(x_shard)                              # LayerNorm은 토큰별이라 조각에서 계산 가능
gathered = [torch.empty_like(h_shard) for _ in range(world)]
dist.all_gather(gathered, h_shard.contiguous())    # g: all-gather (seq 방향)
h_full = torch.cat(gathered, dim=1)
part, _ = tp_attn(h_full, Wqkv, bqkv, Wo, bo, rank, world)
chunks = [c.contiguous() for c in part.split(s, dim=1)]
out_shard = torch.empty_like(chunks[0])
dist.reduce_scatter(out_shard, chunks)              # g-bar: reduce-scatter (seq 방향)
out_shard = out_shard + bo
```

앞 출력의 SP 열에서 각 rank는 LayerNorm을 sequence 6개 중 3개(`(2, 3, 16)`)로만 계산했고, 출력도 자기 sequence 조각만 받았다. 이 조각은 단일 블록 결과의 같은 구간과 오차 5.4e-7 이내로 같다.

SP로 줄어드는 것은 activation 메모리이다. 논문은 층 하나의 activation을 다음처럼 센다($$a$$는 head 수, $$t$$는 TP 크기, 16비트 activation 기준 바이트).

$$
\text{TP만:}\; sbh\left(10 + \frac{24}{t} + \frac{5as}{ht}\right), \qquad \text{TP+SP:}\; \frac{sbh}{t}\left(34 + \frac{5as}{h}\right)
$$

TP만 쓰면 LayerNorm·dropout 구간의 $$10\,sbh$$가 $$t$$로 나뉘지 않고 남는다. SP는 이 항까지 $$t$$로 나눈다. 논문은 SP와 selective activation recomputation을 함께 써서 activation 메모리를 5배 줄이고, recomputation의 실행 시간 오버헤드를 90% 넘게 줄였다고 보고한다. 530B 모델을 A100 2240장으로 학습할 때 MFU가 54.2%였다는 수치도 같은 논문에 있다. recomputation 자체는 [gradient checkpointing 글]({% post_url 2025-05-01-pytorch-gradient-checkpointing %})에서 다룬다.

## 6. PyTorch API로 같은 일을 하기: DTensor와 parallelize_module

PyTorch는 `torch.distributed.tensor.parallel`에 TP 분할 규칙을 모듈 단위 스타일로 제공한다. 가중치는 DTensor로 바뀌고, 각 rank는 자기 조각(local tensor)만 저장한다. NCCL용으로 소개되는 API이지만 DTensor는 장치 종류를 가리지 않으므로 `init_device_mesh("cpu", ...)`와 Gloo로도 돌려 보았다(`tp_dtensor.py`).

```python
mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("tp",))
torch.manual_seed(0)
ref = MLP(); tp = MLP(); tp.load_state_dict(ref.state_dict())   # fc1: 8→32, fc2: 32→8
x = torch.randn(2, 4, 8)
y_ref = ref(x); y_ref.square().sum().backward()

tp = parallelize_module(tp, mesh, {"fc1": ColwiseParallel(), "fc2": RowwiseParallel()})
w1, w2 = tp.fc1.weight, tp.fc2.weight
with CommDebugMode() as comm:
    y = tp(x); y.square().sum().backward()
g1 = w1.grad.full_tensor(); g2 = w2.grad.full_tensor()   # 비교용으로 모은다

# 입력도 gradient가 필요할 때 (앞 층이 있는 실제 상황)
x2 = x.clone().requires_grad_(True)
with CommDebugMode() as comm2:
    tp(x2).square().sum().backward()
```

```text
fc1.weight: DTensor placements=(Shard(dim=0),) local=(16, 8) global=(32, 8)
fc2.weight: placements=(Shard(dim=1),) local=(8, 16)
fc2.bias: placements=(Replicate(),)
출력 타입 AsyncCollectiveTensor, 최대 오차 out=6.0e-08 fc1.grad=1.2e-07 fc2.grad=1.2e-07
forward+backward 집합 통신: {'c10d_functional.all_reduce': 1}
입력 requires_grad=True일 때: {'c10d_functional.all_reduce': 2}
```

Gloo에서도 동작했고 결과는 3장의 직접 구현과 같다. 출력에서 볼 것은 세 가지이다.

- `ColwiseParallel`은 weight를 `Shard(dim=0)`, `RowwiseParallel`은 `Shard(dim=1)`로 둔다. 3장에서 본 `nn.Linear`의 $$[\text{out}, \text{in}]$$ 저장 방식 때문이다. `RowwiseParallel`의 bias는 `Replicate()`이다.
- 입력이 gradient를 요구하지 않으면 backward의 $$f$$ all-reduce가 생략되어 통신이 1번이다. 입력에 `requires_grad=True`를 주면 2번이 된다. 직접 구현의 forward 1번·backward 1번과 같다.
- 출력은 `AsyncCollectiveTensor`이다. 기본값 `use_local_output=True`라서 DTensor 대신 일반 텐서로 돌려주고, all-reduce는 비동기로 걸어 둔 뒤 값을 쓸 때 기다린다.

소스(`torch/distributed/tensor/parallel/style.py`, PyTorch 2.11 기준)를 보면 기본 레이아웃이 정해져 있다. `ColwiseParallel`은 입력 `Replicate()`, 출력 `Shard(-1)`이 기본이고, `RowwiseParallel`은 입력 `Shard(-1)`, 출력 `Replicate()`가 기본이다. column의 출력이 마지막 차원으로 나뉘고 row가 그 레이아웃을 그대로 받으므로, 둘을 이어 붙이면 사이에 재분배가 생기지 않는다. 레이아웃이 맞지 않으면 `_prepare_input_fn`이 `redistribute`로 통신을 넣는다.

SP는 `SequenceParallel` 스타일과 레이아웃 인자로 켠다. LayerNorm을 `SequenceParallel()`로 감싸고, column의 입력과 row의 출력을 `Shard(1)`(sequence 차원)로 바꾼다(`tp_dtensor_sp.py`).

```python
for name, plan in [
    ("TP만", {"fc1": ColwiseParallel(), "fc2": RowwiseParallel()}),
    ("TP+SP", {"norm": SequenceParallel(),
               "fc1": ColwiseParallel(input_layouts=Shard(1)),
               "fc2": RowwiseParallel(output_layouts=Shard(1))}),
]:
    m = Block(); m.load_state_dict(ref.state_dict())   # LayerNorm(8) → fc1 → GeLU → fc2
    m = parallelize_module(m, mesh, plan)
    xin = x if name == "TP만" else x[:, rank*3:(rank+1)*3]       # SP는 seq 조각을 입력으로 받는다
    ...
```

```text
[rank 0] TP만   입력 (2, 6, 8) → 출력 (2, 6, 8), 오차 6.0e-08, forward {'all_reduce': 1}, backward {'all_reduce': 1}
[rank 0] TP+SP 입력 (2, 3, 8) → 출력 (2, 3, 8), 오차 6.0e-08, forward {'all_gather_into_tensor': 1, 'reduce_scatter_tensor': 1}, backward {'all_gather_into_tensor': 1, 'reduce_scatter_tensor': 1}
[rank 1] TP만   입력 (2, 6, 8) → 출력 (2, 6, 8), 오차 6.0e-08, forward {'all_reduce': 1}, backward {'all_reduce': 1}
[rank 1] TP+SP 입력 (2, 3, 8) → 출력 (2, 3, 8), 오차 6.0e-08, forward {'all_gather_into_tensor': 1, 'reduce_scatter_tensor': 1}, backward {'all_gather_into_tensor': 1, 'reduce_scatter_tensor': 1}
```

TP만 쓰면 forward·backward에 all-reduce가 한 번씩이다. SP를 켜면 같은 자리가 `all_gather_into_tensor`와 `reduce_scatter_tensor`로 바뀐다. 입력과 출력은 sequence 6개 중 3개짜리 조각이고, 오차는 6.0e-8로 단일 블록과 같다. 5장의 직접 구현과 같은 구조를 레이아웃 지정만으로 얻는다. 실행할 때 표준 오류에 `Full backward hook is firing ...` 경고가 나왔다. 입력이 gradient를 요구하지 않을 때 나오는 안내이고 결과와는 관계없다.

## 7. Pipeline Parallel: bubble과 스케줄

### 7.1 naive 분할의 bubble

층 32개를 GPU 4장에 8개씩 나누면 각 GPU는 stage 하나를 맡는다. batch 하나를 통째로 넣으면 stage 0이 forward를 마칠 때까지 stage 1~3은 기다린다. backward는 역순이다. 어느 순간에도 일하는 GPU는 한 장뿐이고, 나머지 시간은 bubble이다. stage 수를 $$p$$라 하면 GPU 사용률은 $$1/p$$이다.

### 7.2 GPipe: micro-batch로 쪼갠다

GPipe(Huang et al., 2019)는 batch를 micro-batch $$m$$개로 나눠 차례로 흘려보낸다. stage 0이 첫 micro-batch를 넘기고 바로 두 번째를 계산하는 동안 stage 1이 첫 번째를 계산한다. forward를 모두 흘린 뒤 backward를 모두 흘리고(fill-drain), 마지막에 gradient를 한 번에 적용한다. micro-batch gradient의 합은 전체 batch의 gradient와 같으므로 결과는 바뀌지 않는다.

forward 한 칸을 $$t_f$$, backward 한 칸을 $$t_b$$라 하자. 채울 때와 비울 때 $$(p-1)$$칸씩 비므로 bubble 시간은 $$(p-1)(t_f+t_b)$$이고, 실제 계산 시간은 $$m(t_f+t_b)$$이다. 전체 시간 대비 bubble 비율은 다음과 같다.

$$
\text{bubble 비율} = \frac{(p-1)(t_f+t_b)}{(m+p-1)(t_f+t_b)} = \frac{p-1}{m+p-1}
$$

GPipe 논문(2.3절)은 이 오버헤드를 $$O\!\left(\frac{K-1}{M+K-1}\right)$$로 적고($$K$$는 분할 수, $$M$$은 micro-batch 수), $$M \ge 4K$$이면 무시할 만하다고 보고한다. Narayanan et al.(2021) 2.2절은 같은 양을 이상적인 계산 시간 대비로 정의해 $$t_{pb}/t_{id} = (p-1)/m$$으로 쓴다. 두 식은 분모만 다르다. 논문 수치를 옮길 때 어느 정의인지 확인해야 한다.

GPipe의 약점은 메모리이다. forward를 $$m$$개 모두 끝낸 뒤 backward를 시작하므로, stage 0은 $$m$$개 micro-batch의 activation을 한꺼번에 들고 있다. bubble을 줄이려고 $$m$$을 키우면 activation 메모리가 비례해서 커진다.

### 7.3 1F1B: 같은 bubble, 메모리는 p개로 제한

1F1B(one-forward-one-backward)는 PipeDream(Narayanan et al., 2019)에서 나온 스케줄이다. 각 stage는 warm-up으로 forward 몇 개를 먼저 흘린 뒤, forward 하나와 backward 하나를 번갈아 실행한다. backward가 끝나면 activation을 바로 놓아 주므로 stage가 동시에 들고 있는 micro-batch는 최대 $$p$$개이다. 동기식(flush가 있는) 1F1B는 GPipe와 bubble이 같다. 줄어드는 것은 메모리이다.

두 스케줄을 비교하려고 간단한 시뮬레이터(`pp_sim.py`)를 썼다. stage별 작업 순서를 정해 두고, 앞 stage의 forward(또는 뒤 stage의 backward)가 끝나야 시작할 수 있다는 의존성만 지켜 시각을 배정한다. $$t_b = 2t_f$$이고 통신 시간은 0이라고 가정했다.

```python
def onefb_order(p, m, s):
    warm = min(p - s - 1, m)            # stage s의 warm-up forward 수
    order = [("F", i) for i in range(warm)]
    f, b = warm, 0
    while f < m:                         # steady: 1F 다음 1B
        order.append(("F", f)); f += 1
        order.append(("B", b)); b += 1
    while b < m:                         # cool-down
        order.append(("B", b)); b += 1
    return order
```

```text
p=4, tB=2tF, 통신 0 가정
스케줄        m    총 시간    bubble(시뮬)   (p-1)/(m+p-1)    stage0 최대 activation
naive      1      12         0.750           0.750                       1
GPipe      4      21         0.429           0.429                       4
GPipe      8      33         0.273           0.273                       8
GPipe     16      57         0.158           0.158                      16
GPipe     32     105         0.086           0.086                      32
1F1B       4      21         0.429           0.429                       4
1F1B       8      33         0.273           0.273                       4
1F1B      16      57         0.158           0.158                       4
1F1B      32     105         0.086           0.086                       4
```

시뮬레이션의 bubble은 공식과 소수점 셋째 자리까지 같다. GPipe와 1F1B의 총 시간도 같다. 차이는 마지막 열에서 난다. GPipe에서는 stage 0이 붙잡는 activation이 $$m$$과 함께 32개까지 늘지만, 1F1B에서는 4개($$p$$)에서 멈춘다. naive 행은 batch 전체가 micro-batch 1개라서 activation 1개로 보이지만, 그 하나가 micro-batch 8개 분량을 합친 크기이다.

![naive, GPipe, 1F1B 스케줄 타임라인](/assets/img/posts/distributed-tensor-pipeline-parallel/pp-schedules.webp)
_그림 2. 같은 batch를 stage 4개로 처리하는 세 스케줄이다. 칸 안 숫자는 micro-batch 번호이고, 빈 곳이 bubble이다. GPipe와 1F1B는 총 길이가 같고, 1F1B는 forward와 backward가 섞여 activation이 빨리 풀린다. (출처: 직접 작성, pp_sim.py 결과)_

![micro-batch 수에 따른 bubble 비율](/assets/img/posts/distributed-tensor-pipeline-parallel/pp-bubble.webp)
_그림 3. bubble 비율 (p-1)/(m+p-1)은 m이 커질수록 줄고, p가 클수록 같은 비율에 m이 더 많이 필요하다. 점은 8장의 CPU Gloo 실측(p=4)이고, micro-batch마다 붙는 통신·스케줄 비용 때문에 p=4 곡선보다 위에 있다. (출처: 직접 작성)_

PyTorch의 `Schedule1F1B`(`torch/distributed/pipelining/schedules.py`, PyTorch 2.11 기준)는 warm-up 수를 `min(n_microbatches, num_stages - stage_index)`로 둔다. 시뮬레이터보다 forward를 하나 더 먼저 흘리는 변형이고, stage 0의 최대 activation은 둘 다 $$p$$개이다. 같은 파일의 생성자는 `n_microbatches < num_stages`이면 `ValueError`를 낸다.

### 7.4 interleaved 1F1B와 그 너머

Narayanan et al.(2021)은 GPU 하나가 연속된 층 묶음 하나 대신 떨어진 묶음 $$v$$개(model chunk)를 맡게 했다. 예를 들어 GPU 0이 층 1~2와 9~10을 맡는다. 각 chunk가 작아지므로 채우고 비우는 시간이 $$1/v$$로 줄어 bubble 시간 비율은 $$\frac{1}{v}\cdot\frac{p-1}{m}$$이 된다. 대신 stage 경계가 $$v$$배 늘어 통신도 $$v$$배 늘고, $$m$$이 $$p$$의 배수여야 한다. 논문은 이 스케줄로 처리량이 10% 넘게 올랐다고 보고한다. PyTorch 2.11의 `schedules.py`에는 `ScheduleInterleaved1F1B`, `ScheduleLoopedBFS`가 있고, backward를 입력 gradient와 가중치 gradient로 나눠 bubble을 메우는 `ScheduleInterleavedZeroBubble`, `ScheduleZBVZeroBubble`, `ScheduleDualPipeV`도 들어 있다. 이 글에서는 실행하지 않았다.

## 8. torch.distributed.pipelining으로 돌려 보기

`torch.distributed.pipelining`도 Gloo CPU에서 돌려 보았다(`pp_real.py`). 512×512 `Linear`+`Tanh` 8쌍을 stage 4개(프로세스 4개)에 2쌍씩 나눴다. 각 프로세스는 `PipelineStage`로 자기 조각을 감싸고, 스케줄 객체의 `step()`을 부른다. 입력은 첫 stage만, target은 마지막 stage만 넣는다.

```python
P, D, L_PER = 4, 512, 2       # stage 수, 너비, stage당 Linear 수
BATCH = 256                   # 시간 측정은 batch 1024로 실행

def stage_slice(model, s):
    k = 2 * L_PER
    return nn.Sequential(*list(model.children())[s*k:(s+1)*k])

# worker(rank) 안에서
torch.set_num_threads(1)     # 프로세스당 코어 1개: stage 계산 시간을 고르게
mod = stage_slice(make_model(), rank)
stage = PipelineStage(mod, rank, world, torch.device("cpu"))
sched = Schedule1F1B(stage, n_microbatches=8, loss_fn=loss_fn)   # 또는 ScheduleGPipe
losses = []
if rank == 0: sched.step(x)
elif rank == world-1: sched.step(target=tgt, losses=losses)
else: sched.step()
```

먼저 단일 모델과 비교했다. 기준은 같은 모델에 micro-batch 8개를 차례로 넣고 loss를 $$1/m$$씩 더해 backward 한 결과이다. 스케줄의 기본값 `scale_grads=True`가 gradient를 micro-batch 수로 나누기 때문이다.

```text
단일 모델 loss(micro-batch 8개 평균) = 1.004625
GPipe : 마지막 stage loss 평균 = 1.004625, stage별 grad 최대 오차 = 0.0e+00 0.0e+00 0.0e+00 0.0e+00
1F1B  : 마지막 stage loss 평균 = 1.004625, stage별 grad 최대 오차 = 0.0e+00 0.0e+00 0.0e+00 0.0e+00
```

두 스케줄 모두 loss와 네 stage의 gradient가 비트 단위로 같다. 같은 CPU 커널이 같은 micro-batch에 같은 순서로 돌았기 때문이다. 스케줄은 계산의 순서만 바꾸고 계산 내용은 바꾸지 않는다.

이어서 micro-batch 수 $$m$$을 바꿔 가며 한 step 시간을 쟀다. 조건은 batch 1024, FP32, 설정마다 9번 실행이고, 앞 2번을 버린 중앙값을 썼다(`pp_real.py time 1024`). 비교 기준은 같은 stage가 통신 없이 micro-batch $$m$$개를 차례로 forward·backward 하는 시간("계산만")이다. 반복마다 step 직후에 번갈아 쟀고, 네 stage 중 가장 느린 값을 썼다. bubble이 없는 이상적인 파이프라인의 step 시간이 이 값이므로, 측정 bubble을 $$1 - \text{계산만}/\text{step}$$으로 계산했다.

```text
batch 1024, D=512, stage 4개 × Linear 2개, 9회 중 앞 2회 버린 중앙값
스케줄       m        step(ms)     계산만(ms)   측정 bubble   (p-1)/(m+p-1)
GPipe     4     97.7 ± 14.8       51.2       0.476           0.429
1F1B      4     95.2 ± 8.3        51.2       0.463           0.429
GPipe     8    101.2 ± 11.9       66.5       0.343           0.273
1F1B      8    101.4 ± 11.7       60.2       0.406           0.273
GPipe    16     98.0 ± 40.5       68.6       0.300           0.158
1F1B     16     93.1 ± 7.5        65.3       0.299           0.158
GPipe    32    132.1 ± 83.8      108.7       0.177           0.086
1F1B     32    144.6 ± 13.3       97.5       0.326           0.086
```

측정 bubble은 $$m$$이 4에서 32로 늘 때 0.46~0.48에서 0.18~0.33으로 줄었다. 방향은 공식과 같지만 값은 공식보다 항상 크다. 공식에 없는 비용이 micro-batch마다 붙기 때문이다. stage 경계마다 Gloo send/recv가 오가고, 스케줄러가 micro-batch마다 Python 수준의 작업을 한다. 이 환경의 Gloo는 TCP 루프백으로 통신하므로, NVLink로 연결된 GPU 사이의 통신과는 고정 비용의 크기가 다르다([집합 통신 글]({% post_url 2025-05-21-distributed-collective-communication %})의 측정 참고).

step 시간 자체는 $$m$$을 늘려도 줄지 않았다(93~101 ms에서 132~145 ms). "계산만" 열이 51 ms에서 98~109 ms로 함께 늘었기 때문이다. micro-batch가 작아지면 행렬곱 하나가 작아져 CPU 커널 효율이 떨어진다. batch 1024를 32개로 나누면 micro-batch 하나는 32행이다. 처음에 batch 256으로 같은 실험을 했을 때는 이 효과가 더 커서, step 시간이 $$m=4$$의 36.4 ms에서 $$m=32$$의 71.9 ms(GPipe)로 늘었다. $$m$$을 키우면 bubble은 줄지만 micro-batch 효율은 떨어진다. Megatron-LM이 micro-batch 크기와 global batch 크기를 따로 인자로 받고 $$m$$을 그 비로 정하는 것도 이 때문으로 보인다.

이 측정은 다른 작업과 CPU를 나눠 쓴 상태에서 했다. 표준편차가 큰 줄(GPipe $$m=16$$의 ±40.5 ms, $$m=32$$의 ±83.8 ms)은 그 영향으로 보인다. GPipe와 1F1B의 차이도 이 잡음보다 작으므로 두 스케줄의 속도 차이로 읽지 않는다. 시뮬레이터가 보인 대로 둘의 bubble은 같고, 1F1B의 이점은 메모리에 있다. 이 환경에서는 GPU 사이의 실제 파이프라인 처리량을 재지 못했다.

## 9. 3D 병렬과 device mesh

큰 모델 학습은 세 방식을 겹쳐 쓴다. GPU 수는 $$N = d \cdot p \cdot t$$로 나뉜다($$d$$: 데이터 병렬, $$p$$: 파이프라인, $$t$$: 텐서 병렬). 배치 원칙은 통신 빈도와 대역폭에서 나온다.

- TP는 층마다 activation 전체를 all-reduce 하므로 가장 빠른 링크(노드 안 NVLink)에 둔다. $$t \le$$ 노드당 GPU 수이다.
- PP는 stage 경계의 activation만 point-to-point로 보내므로 노드 사이에 둔다.
- DP는 step마다 gradient를 한 번 all-reduce 하므로 가장 바깥에 둔다. ZeRO·FSDP를 이 축에 겹칠 수 있다([ZeRO 글]({% post_url 2025-09-03-distributed-zero-stages %})).

![DP×PP×TP 3D 병렬 배치](/assets/img/posts/distributed-tensor-pipeline-parallel/3d-parallel.webp)
_그림 4. GPU 8장을 DP 2 × PP 2 × TP 2로 나눈 예이다. TP 쌍은 같은 층의 가중치를 반씩 나눠 들고, PP stage는 층 묶음을 나눠 맡고, 두 복제본은 batch를 반씩 처리한다. (출처: 직접 작성)_

PyTorch는 이 격자를 `DeviceMesh`로 표현한다. 아래는 GPU 8장을 가정한 개념 코드이고, 이 환경에서는 실행하지 않았다.

```python
from torch.distributed.device_mesh import init_device_mesh

# 순서는 바깥 → 안쪽. 마지막 차원(tp)의 rank가 연속 번호라 같은 노드에 놓인다
mesh = init_device_mesh("cuda", (2, 2, 2), mesh_dim_names=("dp", "pp", "tp"))
tp_mesh, pp_mesh, dp_mesh = mesh["tp"], mesh["pp"], mesh["dp"]

model_chunk = build_stage(pp_rank=pp_mesh.get_local_rank())          # 내 stage의 층만 만든다
for block in model_chunk.layers:
    parallelize_module(block, tp_mesh, {
        "attn.qkv": ColwiseParallel(), "attn.out": RowwiseParallel(),
        "mlp.fc1": ColwiseParallel(), "mlp.fc2": RowwiseParallel(),
    })
model_chunk = fully_shard(model_chunk, mesh=dp_mesh)                 # DP 축은 FSDP2
stage = PipelineStage(model_chunk, pp_mesh.get_local_rank(), pp_mesh.size(), device,
                      group=pp_mesh.get_group())
schedule = Schedule1F1B(stage, n_microbatches=8, loss_fn=loss_fn)
```

각 축은 자기 process group을 따로 갖는다. TP all-reduce는 `tp_mesh`의 그룹에서, PP send/recv는 `pp_mesh`의 그룹에서, gradient 동기화는 `dp_mesh`의 그룹에서 일어난다. Narayanan et al.(2021)은 1조 파라미터 모델을 TP 8, PP 64, DP 6(3072 GPU)으로 배치해 GPU당 이론 최대의 52%를 냈다고 보고한다. 이 환경에는 GPU가 1장이라 3D 배치의 처리량은 재지 못했다.

## 10. 함정과 체크리스트

- **head 수와 FFN 크기가 TP 크기로 나누어떨어지는가.** 안 나누어떨어지면 패딩하거나 TP 크기를 바꿔야 한다. GQA 모델은 KV head 수도 확인한다.
- **fused QKV 가중치를 앞에서부터 자르지 않았는가.** Q·K·V를 먼저 나눈 다음 head 범위를 고른다(4장).
- **bias를 all-reduce 전에 더하지 않았는가.** row parallel의 bias는 all-reduce 뒤 한 번만 더한다. `RowwiseParallel`은 bias를 `Replicate()`로 두고 이렇게 처리한다.
- **TP 그룹 안의 난수 상태.** all-reduce 뒤 dropout은 TP rank끼리 같은 마스크를 써야 하고, 나뉜 activation(attention 확률 등)의 dropout은 rank마다 달라야 한다. Megatron-LM은 이 때문에 난수 상태를 두 갈래로 관리한다.
- **TP를 노드 밖으로 넓히지 않는다.** 층마다 activation 전체가 오가므로 노드 사이 링크에서는 TP 크기를 키울수록 느려진다.
- **micro-batch 수 $$m$$.** bubble을 줄이려면 $$m \ge 4p$$ 정도가 필요하다(GPipe). `Schedule1F1B`는 $$m < p$$를 받지 않는다. micro-batch가 너무 작으면 GPU 커널 효율이 떨어진다.
- **stage 균형.** 가장 느린 stage가 파이프라인 전체 속도를 정한다. 첫 stage의 embedding과 마지막 stage의 출력 층·loss가 무거우므로 층 수를 똑같이 나누면 불균형해지기 쉽다.
- **loss 스케일.** 스케줄은 micro-batch별 loss로 backward 하고 `scale_grads=True`일 때 gradient를 $$m$$으로 나눈다. 단일 모델 학습과 비교할 때 이 규칙을 맞춘다(8장).
- **bubble 정의.** $$(p-1)/(m+p-1)$$(전체 시간 대비)과 $$(p-1)/m$$(이상 계산 시간 대비)을 섞지 않는다.

## 11. 정리

- Tensor Parallel은 MLP의 첫 행렬을 열로, 둘째 행렬을 행으로 잘라 블록당 forward all-reduce 1번으로 끝낸다. attention은 head 단위로 같은 규칙을 쓴다. Transformer 층 하나에 forward 2번, backward 2번의 all-reduce가 든다.
- Sequence Parallel은 all-reduce를 reduce-scatter와 all-gather로 나눠, TP가 줄이지 못한 LayerNorm·dropout 구간의 activation까지 TP 크기로 나눈다. 통신량은 같다.
- Pipeline Parallel의 bubble 비율은 $$(p-1)/(m+p-1)$$이다. GPipe와 1F1B는 bubble이 같고, 1F1B는 stage당 activation을 $$p$$개로 묶는다. interleaved 스케줄은 bubble을 $$1/v$$로 줄이는 대신 통신을 $$v$$배 늘린다.
- Gloo CPU 실습에서 직접 구현한 TP, `parallelize_module`, `ScheduleGPipe`·`Schedule1F1B` 모두 단일 모델과 같은 출력·gradient를 냈다.

다음 글 [DeepSpeed vs FSDP vs Accelerate]({% post_url 2025-12-11-distributed-deepspeed-fsdp-accelerate %})는 여기서 본 분할 방식과 ZeRO를 어떤 도구가 어느 층위에서 맡는지 비교한다.

## 참고 자료

- Shoeybi et al., "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism", 2019. [https://arxiv.org/abs/1909.08053](https://arxiv.org/abs/1909.08053)
- Narayanan et al., "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM", SC 2021. [https://arxiv.org/abs/2104.04473](https://arxiv.org/abs/2104.04473)
- Korthikanti et al., "Reducing Activation Recomputation in Large Transformer Models", 2022. [https://arxiv.org/abs/2205.05198](https://arxiv.org/abs/2205.05198)
- Huang et al., "GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism", NeurIPS 2019. [https://arxiv.org/abs/1811.06965](https://arxiv.org/abs/1811.06965)
- Narayanan et al., "PipeDream: Generalized Pipeline Parallelism for DNN Training", SOSP 2019. [https://arxiv.org/abs/1806.03377](https://arxiv.org/abs/1806.03377)
- PyTorch 문서, Tensor Parallelism - torch.distributed.tensor.parallel. [https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html)
- PyTorch 문서, Pipeline Parallelism - torch.distributed.pipelining. [https://docs.pytorch.org/docs/stable/distributed.pipelining.html](https://docs.pytorch.org/docs/stable/distributed.pipelining.html)
- PyTorch 튜토리얼, Large Scale Transformer model training with Tensor Parallel (TP). [https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html)
- PyTorch 튜토리얼, Getting Started with DeviceMesh. [https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html)
- PyTorch 소스: [torch/distributed/tensor/parallel/style.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/tensor/parallel/style.py), [torch/distributed/pipelining/schedules.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/pipelining/schedules.py), [torch/distributed/device_mesh.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/device_mesh.py)
- NVIDIA Megatron-LM 저장소. [https://github.com/NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
