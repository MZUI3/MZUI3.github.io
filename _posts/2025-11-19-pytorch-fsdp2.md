---
title: "[Distributed] FSDP와 FSDP2(fully_shard): 층 단위 all-gather와 DTensor 샤딩"
date: 2025-11-19 21:45:00 +0900
last_modified_at: 2026-04-26 20:05:00 +0900
categories: [PyTorch, Distributed]
tags: [pytorch, distributed, fsdp, fsdp2, fully-shard, dtensor, zero, mixed-precision, gloo]
math: true
description: "FSDP가 ZeRO-3를 층 단위 all-gather·해제·reduce-scatter로 구현하는 방식을 FSDP2(fully_shard) 소스와 Gloo 2프로세스 실험으로 따라간다. FSDP1의 FlatParameter와 FSDP2의 파라미터별 DTensor 샤딩을 비교하고, reshard_after_forward·MixedPrecisionPolicy·activation checkpointing 조합별 GPU 메모리를 잰다."
---

> - **먼저 읽을 글**: [집합 통신 정리]({% post_url 2025-05-21-distributed-collective-communication %}), [ZeRO Stage 1·2·3 원리]({% post_url 2025-09-03-distributed-zero-stages %})
> - **다루는 API**: `torch.distributed.fsdp.fully_shard`, `FSDPModule`, `MixedPrecisionPolicy`, `CPUOffloadPolicy`, `DTensor`, `init_device_mesh`, `torch.distributed._composable.checkpoint`
{: .prompt-tip }

> DDP로 학습하던 모델이 커져서 GPU마다 파라미터·기울기·Adam 상태를 통째로 들고 있을 수 없게 되었다. FSDP로 바꾸라는 조언을 듣고 문서를 열면 `FullyShardedDataParallel(model, auto_wrap_policy=...)`와 `fully_shard(model)` 두 가지가 나온다. 앞의 것은 FSDP1이고 이제 deprecated라고 한다. 감싸고 나면 `model.weight`가 `DTensor`로 바뀌어 있고, 모양은 그대로인데 `to_local()`로 꺼내 보면 절반 크기이다. forward를 부를 때 내부에서 무엇이 오가는지, 단일 GPU 학습과 결과가 정말 같은지 직접 확인한다.

[ZeRO 글]({% post_url 2025-09-03-distributed-zero-stages %})에서는 optimizer state, 기울기, 파라미터를 rank 수로 나누면 GPU당 메모리가 얼마나 줄어드는지 계산했다. Stage 3까지 가면 파라미터도 나누어 가지므로, 계산할 때마다 필요한 파라미터를 다른 rank에서 모아 와야 한다. PyTorch에서 이 일을 하는 구현이 Fully Sharded Data Parallel(FSDP)이다.

이 글은 PyTorch 2.11의 FSDP2(`fully_shard`)를 기준으로 한다. 먼저 층 단위로 all-gather → 계산 → 해제를 반복하는 구조를 정리한다. 다음으로 Gloo 2프로세스에서 실제로 FSDP2를 돌려 파라미터 shard 모양과 통신 순서를 보고, loss가 단일 프로세스와 일치하는지 확인한다. 그다음 FSDP1의 FlatParameter와 FSDP2의 파라미터별 DTensor 샤딩을 비교하고, 마지막으로 `reshard_after_forward`, `MixedPrecisionPolicy`, activation checkpointing을 조합해 GPU 메모리를 잰다.

이 환경은 Windows라 NCCL이 없고 GPU도 1장이다. 실험은 Gloo 백엔드로 프로세스 2개를 띄워서 했다. 2장에서는 CPU 텐서를 쓰고, 5장에서는 GPU 1장을 두 프로세스가 나눠 쓴다. 통신 속도는 실제 클러스터와 전혀 다르므로 시간 수치는 근거로 쓰지 않는다. 메모리와 동작 순서는 백엔드와 관계없이 같다.

## 1. FSDP의 단위: 그룹마다 all-gather → 계산 → 해제

### 1.1 ZeRO-3를 층 단위로 실행한다

DDP는 rank마다 모델 전체를 들고 있다가 backward에서 기울기를 all-reduce한다. FSDP는 rank마다 파라미터의 $$1/N$$만 들고 있다($$N$$은 rank 수). 계산하려면 전체 파라미터가 필요하므로, 모듈 하나를 계산하기 직전에 그 모듈의 shard를 모든 rank에서 모아(all-gather) 전체 파라미터를 잠시 만든다. 계산이 끝나면 전체 파라미터를 버리고 다시 shard만 남긴다.

backward도 같은 순서를 거꾸로 밟는다. 모듈의 기울기를 계산하려면 다시 전체 파라미터가 필요하므로 한 번 더 all-gather한다. 기울기가 나오면 전체 파라미터를 버리고, 기울기는 reduce-scatter로 평균을 내면서 자기 shard 몫만 받는다. optimizer는 자기 shard의 파라미터와 기울기만 가지고 step을 한다. 그래서 optimizer state도 $$1/N$$만 생긴다.

이 묶음 하나를 FSDP는 그룹(FSDP1에서는 unit, wrap 단위)이라고 부른다. 모델 전체를 한 그룹으로 만들면 forward 시작 때 모든 파라미터를 모으게 되어 메모리 이득이 없다. 그래서 Transformer 블록처럼 반복되는 층 하나하나를 그룹으로 만든다. 그러면 한 순간에 전체 크기로 존재하는 파라미터는 "지금 계산 중인 블록"과 "prefetch 중인 다음 블록" 정도로 줄어든다.

통신량은 [ZeRO 글]({% post_url 2025-09-03-distributed-zero-stages %})에서 계산한 Stage 3와 같다. 파라미터 크기를 $$\Psi$$라 하면 forward all-gather $$\Psi$$, backward all-gather $$\Psi$$, reduce-scatter $$\Psi$$로, DDP all-reduce($$2\Psi$$)의 1.5배이다. all-reduce가 reduce-scatter와 all-gather 두 단계로 나뉜다는 항등식은 [집합 통신 글]({% post_url 2025-05-21-distributed-collective-communication %})에서 확인했다.

### 1.2 fully_shard는 hook으로 이 순서를 만든다

`fully_shard`의 docstring(`torch/distributed/fsdp/_fully_shard/_fully_shard.py`)은 동작을 이렇게 요약한다. forward pre-hook이 all-gather하고, forward hook이 전체 파라미터를 해제한다. backward에서도 비슷한 hook이 all-gather하고, 기울기 계산 뒤 해제와 reduce-scatter를 한다. 소스에서 해당 지점은 다음과 같다.

| 시점 | 소스 위치 | 하는 일 |
|---|---|---|
| forward 직전 | `FSDPState._pre_forward` → `FSDPParamGroup.pre_forward` | `unshard()` = `foreach_all_gather`, 끝날 때까지 대기 |
| forward 직후 | `FSDPParamGroup.post_forward` | `reshard()`로 전체 파라미터 해제, 실행 순서를 `post_forward_order`에 기록 |
| backward 직전 | `FSDPState._pre_backward` → `FSDPParamGroup.pre_backward` | 다시 `unshard()`, 그리고 다음 그룹 prefetch |
| 기울기 계산 뒤 | `FSDPParamGroup.post_backward` | 기울기를 모은 뒤 `reshard()`, `foreach_reduce`로 reduce-scatter |

`fully_shard(module)`를 부르면 `module.parameters()` 가운데 아직 다른 그룹에 속하지 않은 것을 모아 그룹 하나를 만든다. 그래서 아래(블록)에서 위(root) 순서로 호출한다. root를 마지막에 감싸면 블록에 들어가지 않은 임베딩·출력층 같은 나머지 파라미터가 root 그룹이 된다. docstring에는 root만 감싸지 말라고 적혀 있다.

그룹 하나의 파라미터는 collective 한 번에 묶어 보낸다. `foreach_all_gather`(`_fsdp_collectives.py`)는 그룹 안 shard들을 한 버퍼로 복사한 뒤(`all_gather_copy_in`) `dist.all_gather_into_tensor`를 한 번 부른다. reduce-scatter도 마찬가지로 `dist.reduce_scatter_tensor` 한 번이다.

### 1.3 prefetch: 다음 그룹의 all-gather를 미리 시작한다

all-gather가 끝날 때까지 계산을 시작하지 못하면 GPU는 통신하는 동안 논다. 그래서 FSDP는 지금 그룹을 계산하는 동안 다음 그룹의 all-gather를 다른 CUDA stream에서 미리 띄운다. 이것을 prefetch라고 한다.

- **backward prefetch**: `FSDPParamGroup._backward_prefetch`는 forward 때 기록한 `post_forward_order`를 거꾸로 읽어, 지금 그룹 바로 앞(forward 기준)에 실행된 그룹을 prefetch한다. 소스 주석은 "reverse post-forward order"를 쓴다고 적고, forward에서 쓴 모듈을 backward에서 모두 쓰지 않으면 잘못 prefetch할 수 있다고 경고한다.
- **forward prefetch**: 기본으로는 다음 그룹의 all-gather 입력 복사와 지금 all-gather를 서로 다른 stream에서 겹치는 정도이다(`_fsdp_param_group.py`의 Note "Overlapping all-gather copy-in and all-gather"). 더 앞당기려면 `set_modules_to_forward_prefetch`로 명시한다.

공식 FSDP2 튜토리얼은 implicit prefetching으로 시작하고, CPU 오버헤드가 큰 경우나 두 층 이상 미리 모으고 싶을 때 `set_modules_to_forward_prefetch`·`set_modules_to_backward_prefetch`를 쓰라고 권한다. CUDA stream으로 통신과 계산을 겹치는 원리는 [CUDA stream과 event]({% post_url 2025-04-14-pytorch-cuda-streams-events %}) 글을 참고한다.

### 1.4 root 그룹은 forward 뒤에도 해제하지 않는다

`reshard_after_forward`의 기본값 `None`은 root가 아니면 `True`, root면 `False`이다. 처음 호출 때는 모두 `True`로 두었다가, 첫 forward의 `_lazy_init`(`_fsdp_state.py`)이 root를 찾아 root 그룹의 `post_forward_mesh_info`를 `None`으로 바꾼다. docstring은 그 이유를 "root module is typically required immediately when the backward pass begins"라고 설명한다. backward의 첫 계산(출력층의 기울기)이 바로 root 파라미터를 쓰므로 해제했다가 다시 모으는 것은 낭비이다.

## 2. Gloo 2프로세스로 FSDP2 실행하기

### 2.1 실험 모델

실험에는 작은 언어 모델을 쓴다. 구조는 임베딩 → Transformer 블록 3개 → LayerNorm → 출력층이다. vocab 크기는 일부러 2로 나누어떨어지지 않는 67로 골랐다.

```python
# common.py (발췌)
V, D, H, L, T, B = 67, 32, 4, 3, 16, 8   # vocab 67: 2로 안 나눠지게 일부러 고름

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D)
        self.attn = nn.MultiheadAttention(D, H, batch_first=True)
        self.ln2 = nn.LayerNorm(D)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
    def forward(self, x):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))

class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.layers = nn.ModuleList(Block() for _ in range(L))
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, V)
    def forward(self, idx):
        x = self.emb(idx)
        for blk in self.layers:
            x = blk(x)
        return self.head(self.norm(x))
```

### 2.2 fully_shard 적용

`mp.spawn`으로 프로세스 2개를 띄우고 Gloo 프로세스 그룹을 만든다. `init_device_mesh("cpu", (2,))`로 1차원 mesh를 만들어 `fully_shard`에 넘긴다. 블록마다 `fully_shard`를 부르고 마지막에 모델 전체에 한 번 더 부른다.

```python
# basic.py (발췌)
def worker(rank, world, ref_losses, ref_state):
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29731", rank=rank, world_size=world)
    mesh = init_device_mesh("cpu", (world,))
    torch.manual_seed(0)
    model = TinyLM()
    for blk in model.layers:            # 아래에서 위로: 블록마다 한 그룹
        fully_shard(blk, mesh=mesh)
    fully_shard(model, mesh=mesh)       # 나머지(emb, norm, head)는 root 그룹
    if rank == 0:
        print("type(model):", type(model).__name__, "| MRO 앞쪽:", [c.__name__ for c in type(model).__mro__[:3]])
    dist.barrier()
    for name in ["emb.weight", "layers.0.attn.in_proj_weight", "layers.0.mlp.0.bias", "head.bias"]:
        p = model.get_parameter(name)
        print(f"[rank{rank}] {name:30s} {type(p).__name__} {p.placements} global={tuple(p.shape)} local={tuple(p.to_local().shape)}")
    n_local = sum(p.to_local().numel() for p in model.parameters())
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[rank{rank}] local numel={n_local} / total={n_total}")
```

출력은 두 프로세스가 섞여 나온다. 아래는 rank0 부분(출력 앞쪽)과 rank1 부분(출력 맨 끝)을 그대로 옮겼다.

```text
type(model): FSDPTinyLM | MRO 앞쪽: ['FSDPTinyLM', 'FSDPModule', 'TinyLM']
[rank0] emb.weight                     DTensor (Shard(dim=0),) global=(67, 32) local=(34, 32)
[rank0] layers.0.attn.in_proj_weight   DTensor (Shard(dim=0),) global=(96, 32) local=(48, 32)
[rank0] layers.0.mlp.0.bias            DTensor (Shard(dim=0),) global=(128,) local=(64,)
[rank0] head.bias                      DTensor (Shard(dim=0),) global=(67,) local=(34,)
[rank0] local numel=21298 / total=42531
...
[rank1] emb.weight                     DTensor (Shard(dim=0),) global=(67, 32) local=(33, 32)
[rank1] layers.0.attn.in_proj_weight   DTensor (Shard(dim=0),) global=(96, 32) local=(48, 32)
[rank1] layers.0.mlp.0.bias            DTensor (Shard(dim=0),) global=(128,) local=(64,)
[rank1] head.bias                      DTensor (Shard(dim=0),) global=(67,) local=(33,)
[rank1] local numel=21233 / total=42531
```

출력에서 네 가지를 읽을 수 있다.

1. `fully_shard`는 모듈을 새 객체로 감싸지 않는다. 클래스를 `FSDPTinyLM`으로 바꾸고 MRO 맨 앞에 `FSDPModule`을 끼운다(`_apply_to_module`). 그래서 `model.layers[0].mlp`처럼 원래 속성 경로가 그대로 살아 있다. FSDP1의 `FullyShardedDataParallel`은 모듈을 감싼 wrapper라 경로 앞에 `_fsdp_wrapped_module.`이 붙었다.
2. 등록된 파라미터는 `DTensor`이고 placement는 `(Shard(dim=0),)`이다. `p.shape`는 전체 모양(67, 32)을 그대로 보고한다.
3. `to_local()`은 자기 shard를 돌려준다. 67행은 rank0에 34행, rank1에 33행으로 나뉜다. 나누어떨어지지 않는 크기는 `torch.chunk`와 같은 규칙(`_fsdp_param.py`의 `_chunk_with_empty`)으로 앞 rank가 하나 더 갖는다. 통신 버퍼에서는 FSDP가 내부적으로 padding을 넣어 크기를 맞춘다(`_fsdp_param.py`의 `padded_sharded_param_size`).
4. rank별 원소 수를 더하면 21298 + 21233 = 42531로 전체와 같다. 한 rank가 가진 파라미터는 전체의 약 50%이다.

### 2.3 통신 순서 기록

FSDP2가 실제로 언제 all-gather와 reduce-scatter를 하는지 보려고 내부 함수를 감쌌다. `_fsdp_param_group` 모듈이 import해 둔 `foreach_all_gather`·`foreach_reduce`를 바꿔 끼우고, `FSDPParamGroup.reshard`와 `_prefetch_unshard`도 감싸 해제 시점과 prefetch 여부를 기록한다. 내부 API라 버전마다 바뀔 수 있으니 실험용으로만 쓴다.

```python
# common.py (발췌): FSDP2 내부 호출 추적
def install_tracer():
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group as pg
    orig_ag, orig_rs = pg.foreach_all_gather, pg.foreach_reduce
    orig_reshard, orig_prefetch = pg.FSDPParamGroup.reshard, pg.FSDPParamGroup._prefetch_unshard
    state = {"prefetch": None}
    def name_of(fsdp_params):
        fqn = fsdp_params[0]._param_fqn
        parts = fqn.split(".")
        return ".".join(parts[:2]) if parts[0] == "layers" else "root"
    def ag(fsdp_params, *a, **k):
        tag = "AG" if state["prefetch"] is None else f"AG(prefetch:{state['prefetch']})"
        EVENTS.append((tag, name_of(fsdp_params)))
        return orig_ag(fsdp_params, *a, **k)
    def rs(fsdp_params, *a, **k):
        EVENTS.append(("RS", name_of(fsdp_params)))
        return orig_rs(fsdp_params, *a, **k)
    def reshard(self):
        was = self.is_unsharded
        out = orig_reshard(self)
        if was and not self.is_unsharded:
            EVENTS.append(("FREE", name_of(self.fsdp_params)))
        return out
    def prefetch(target, pass_type):
        state["prefetch"] = pass_type
        try:
            return orig_prefetch(target, pass_type)
        finally:
            state["prefetch"] = None
    pg.foreach_all_gather, pg.foreach_reduce = ag, rs
    pg.FSDPParamGroup.reshard = reshard
    pg.FSDPParamGroup._prefetch_unshard = staticmethod(prefetch)
```

첫 step의 forward와 backward에서 rank0이 기록한 순서는 다음과 같다.

```text
[step0 forward]
   AG root
   AG layers.0
   FREE layers.0
   AG layers.1
   FREE layers.1
   AG layers.2
   FREE layers.2
[step0 backward]
   AG(prefetch:backward) layers.2
   AG(prefetch:backward) layers.1
   FREE layers.2
   RS layers.2
   AG(prefetch:backward) layers.0
   FREE layers.1
   RS layers.1
   FREE layers.0
   RS layers.0
   FREE root
   RS root
```

이 순서를 그림으로 옮기면 다음과 같다.

![FSDP2 step 0의 통신·해제 순서](/assets/img/posts/pytorch-fsdp2/timeline.webp)
_그림 1. Gloo 2 rank에서 기록한 FSDP2 step 0의 이벤트 순서. 가로축은 시간이 아니라 이벤트 순번이다. (출처: 직접 작성)_

1장의 설명이 그대로 나온다.

- forward는 root를 먼저 모은다. root의 forward pre-hook이 가장 먼저 불리기 때문이다. 이어서 블록마다 all-gather → (계산) → 해제를 반복한다.
- root는 forward가 끝나도 `FREE`가 없다. 1.4절의 root 예외이다. root는 backward 맨 끝에서야 해제된다.
- backward의 all-gather에는 모두 `prefetch` 표시가 붙었다. backward가 시작되면 root의 pre-backward가 `layers.2`를 prefetch한다(역순에서 root 바로 앞). `layers.2`의 pre-backward는 `layers.1`을, `layers.1`은 `layers.0`을 미리 모은다. 그래서 `layers.1`의 all-gather가 `layers.2`의 reduce-scatter보다 먼저 나온다.
- 각 블록은 `FREE` 다음에 `RS`가 온다. `post_backward`가 기울기를 따로 챙긴 뒤 전체 파라미터부터 해제하고, 그다음 기울기를 reduce-scatter하기 때문이다(`_fsdp_param_group.py`의 `post_backward`).

### 2.4 단일 프로세스와 loss가 같은가

같은 시드로 만든 모델을 단일 프로세스에서 전역 배치 8로 학습하고, FSDP2에서는 rank마다 배치 4씩 나눠 학습했다. FSDP2의 reduce-scatter는 기울기를 rank 수로 나눈 평균을 내므로 두 경우의 기울기는 수학적으로 같다. optimizer는 AdamW(lr 1e-2)이고 6 step을 돌렸다. FSDP2 쪽 loss는 두 rank의 loss를 all-reduce로 평균했다.

```python
# basic.py (발췌): 학습 루프
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    install_tracer()
    losses = []
    for s in range(STEPS):
        x, y = make_batch(s)
        per = B // world
        xs, ys = x[rank * per:(rank + 1) * per], y[rank * per:(rank + 1) * per]
        EVENTS.clear()
        loss = loss_fn(model, xs, ys)
        if s == 0: fwd_events = list(EVENTS)
        loss.backward()
        if s == 0: all_events = list(EVENTS)
        opt.step(); opt.zero_grad()
        l = loss.detach().clone(); dist.all_reduce(l); l /= world
        losses.append(l.item())
    # 파라미터를 모아 비교
    max_diff = 0.0
    for k, v in model.state_dict().items():
        full = v.full_tensor() if isinstance(v, DTensor) else v
        max_diff = max(max_diff, (full - ref_state[k]).abs().max().item())
```

```text
step  single-proc   fsdp2(2 ranks)   diff
   0  4.369136      4.369136        0.00e+00
   1  4.454197      4.454197        0.00e+00
   2  4.294254      4.294254        0.00e+00
   3  4.397775      4.397775        0.00e+00
   4  4.296937      4.296937        4.77e-07
   5  4.284791      4.284791        0.00e+00
max |param diff| after 6 steps: 9.73e-04
```

loss는 6 step 내내 소수점 여섯째 자리까지 같다. 그런데 파라미터 최대 차이는 9.73e-04로, lr 1e-2에 견주면 작지 않다. 원인을 찾으려고 첫 step의 기울기를 직접 비교하고, optimizer를 SGD로 바꿔 다시 돌렸다(`graddiff.py`).

```python
# graddiff.py (발췌)
            if s == 0:
                gd = max((p.grad.full_tensor() - g_ref[n]).abs().max().item() for n, p in m.named_parameters())
                # 기울기가 사실상 0인 원소 수(단일 프로세스 기준 |g|<1e-8)
                tiny = sum(((g_ref[n].abs() < 1e-8) & (g_ref[n] != 0)).sum().item() for n in g_ref)
```

```text
sgd    step0 max|grad diff|=2.24e-08  0<|g|<1e-8 원소=91  6step 후 max|param diff|=1.19e-07
adamw  step0 max|grad diff|=2.24e-08  0<|g|<1e-8 원소=91  6step 후 max|param diff|=9.73e-04
```

기울기 차이는 2.24e-08로 float32 반올림 수준이다. "배치를 반씩 나눠 계산한 평균"과 "한 번에 계산한 평균"은 덧셈 순서가 달라 마지막 비트가 다를 수 있다. SGD는 이 차이를 lr배 해서 그대로 더하므로 6 step 뒤에도 1.19e-07이다. AdamW는 기울기를 $$\sqrt{v}$$로 나눠 크기를 정규화한다. 단일 프로세스 기준 $$|g|<10^{-8}$$인 원소가 91개 있었는데, 이런 원소는 반올림 오차가 기울기 자체와 비슷한 크기라 정규화한 갱신량이 크게 달라진다. 9.73e-04는 이 원소들에서 나온 것으로 보인다. FSDP 구현의 문제가 아니라 0 근처 기울기의 미세한 차이를 키우는 Adam의 성질이다. DDP와 단일 GPU를 비교해도 같은 현상이 생긴다.

## 3. FSDP1(FlatParameter)과 FSDP2(DTensor)

### 3.1 FSDP1: 그룹의 파라미터를 한 줄로 이어 붙인다

FSDP1(`FullyShardedDataParallel`, PyTorch 1.11~)은 그룹 안 파라미터를 모두 1차원으로 펴서 이어 붙인 `FlatParameter` 하나를 만들고(`torch/distributed/fsdp/_flat_param.py`), 그것을 rank 수로 균등하게 자른다. 원래 파라미터는 `FlatParameter`의 view로만 존재한다.

이 방식은 통신에 유리하다. 그룹 하나가 텐서 하나이므로 all-gather 한 번에 그대로 넘길 수 있다. 대신 제약이 생긴다.

- 파라미터 경계와 rank 경계가 맞지 않는다. 어떤 파라미터는 앞부분이 rank0에, 뒷부분이 rank1에 있다. 파라미터 하나만 따로 다루기가 어렵다.
- 한 `FlatParameter`에 들어가는 텐서는 dtype이 같아야 한다(`_flat_param.py`의 "Must flatten tensors with uniform dtype"). `requires_grad`가 섞인 경우는 `use_orig_params=True`일 때만 허용된다.
- shard 하나만 보고는 원래 모양을 알 수 없다. state dict를 만들 때 별도 메타데이터로 다시 맞춰야 한다.

### 3.2 FSDP2: 파라미터마다 dim-0으로 나눈 DTensor

FSDP2는 2023년 11월 RFC "[RFC] Per-Parameter-Sharding FSDP"(pytorch/pytorch#114299)로 제안되었다. 이름 그대로 파라미터를 하나씩 dim-0으로 나누고, 그 shard를 `DTensor`로 표현한다. `DTensor`는 자기 조각(local tensor)과 함께 mesh, placement(`Shard(0)`), 전체 모양을 들고 다닌다. 2.2절에서 `p.shape`가 전체 모양을, `p.to_local()`이 조각을 돌려준 이유이다.

![FlatParameter와 DTensor 샤딩 비교](/assets/img/posts/pytorch-fsdp2/flat_vs_dtensor.webp)
_그림 2. FSDP1은 그룹의 파라미터를 평탄화해 이어 붙인 뒤 균등 분할하고, FSDP2는 파라미터마다 행을 나눈다. (출처: 직접 작성)_

FSDP2도 통신은 그룹 단위로 묶는다. 1.2절의 `foreach_all_gather`가 그룹 안 shard들을 한 버퍼로 복사(copy-in)한 뒤 all-gather를 한 번 하고, 받은 버퍼를 다시 파라미터별로 잘라(copy-out) 놓는다. RFC는 이 복사를 FSDP2의 유일한 단점으로 꼽고, 전용 복사 커널로 비용을 줄였다고 적는다. 표현은 파라미터 단위로, 통신은 그룹 단위로 나눈 구조이다.

### 3.3 무엇이 좋아졌나

공식 튜토리얼 "Getting Started with Fully Sharded Data Parallel (FSDP2)"은 FSDP1 대비 개선점을 다음과 같이 든다. 튜토리얼은 FSDP1이 deprecated라고 적는다.

| 항목 | FSDP1 | FSDP2 |
|---|---|---|
| 파라미터 표현 | `FlatParameter`의 view | 파라미터마다 `DTensor` (`Shard(0)`) |
| 적용 방식 | wrapper 클래스, `auto_wrap_policy` | 모듈 클래스 교체(`FSDPModule`), 직접 블록마다 호출 |
| frozen 파라미터 섞기 | 제약 있음(`use_orig_params=True` 필요) | 같은 그룹 안에서 추가 메모리 없이 가능 |
| 메모리 관리 | `recordStream` 사용, 해제 시점이 비결정적 | `recordStream` 없이 stream 동기화, 메모리가 결정적 |
| sharded state dict | 메타데이터로 재조립 | DTensor 그대로, 통신 없이 저장 |
| all-gather 확장 | 어려움 | tensor subclass 확장점(float8 all-gather, QLoRA의 NF4) |

RFC는 Llama 계열 모델에서 FSDP1과 비슷한 처리량을 내면서 메모리를 덜 쓴다고 보고하지만 구체적 수치는 본문에 없다. 이 환경에서는 FSDP1과 FSDP2를 같은 조건으로 비교하지 못했다.

튜토리얼의 이전(migration) 절은 FSDP1 인자를 FSDP2로 다음과 같이 옮긴다.

| FSDP1 | FSDP2 |
|---|---|
| `sharding_strategy=FULL_SHARD` | `reshard_after_forward=True` |
| `sharding_strategy=SHARD_GRAD_OP` | `reshard_after_forward=False` |
| `sharding_strategy=HYBRID_SHARD` | `reshard_after_forward=True` + 2D mesh |
| `cpu_offload=CPUOffload(offload_params=True)` | `offload_policy=CPUOffloadPolicy()` |
| `mixed_precision=MixedPrecision(...)` | `mp_policy=MixedPrecisionPolicy(...)` (buffer는 샤딩하지 않으므로 `buffer_dtype` 없음) |
| `backward_prefetch=BACKWARD_PRE` | 항상 이 방식 |
| `forward_prefetch=True` | `unshard()`, `set_modules_to_forward_prefetch` |
| `limit_all_gathers` | 필요 없음 |
| `no_sync()` | `set_requires_gradient_sync(False)` |
| `use_orig_params` | 항상 켜진 것과 같음 |

`no_sync()`로 gradient accumulation 중 통신을 미루는 방식은 [no_sync() 글]({% post_url 2025-07-26-pytorch-ddp-no-sync-accumulation %})에서 DDP 기준으로 다뤘다. FSDP2에서는 `set_requires_gradient_sync(False)`를 쓰는데, 이때 기울기가 전체 크기로 쌓인다는 점이 다르다. 메모리를 아끼려고 FSDP를 쓰는데 accumulation 동안 전체 기울기를 들고 있게 되므로 trade-off를 따져야 한다.

## 4. 사용법: fully_shard의 인자

### 4.1 기본형

GPU 클러스터에서 쓰는 기본형은 다음과 같다. 이 코드는 NCCL과 GPU 여러 장이 있어야 해서 이 환경에서는 실행하지 않았다.

```python
import torch, torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

dist.init_process_group("nccl")
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
mesh = init_device_mesh("cuda", (dist.get_world_size(),))

with torch.device("meta"):                 # 큰 모델은 meta에서 만들고
    model = Transformer(cfg)
mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
for layer in model.layers:
    fully_shard(layer, mesh=mesh, mp_policy=mp)
fully_shard(model, mesh=mesh, mp_policy=mp)
model.to_empty(device="cuda")              # shard 크기로만 실제 메모리를 잡는다
model.reset_parameters()                   # 또는 DCP로 체크포인트를 불러온다

opt = torch.optim.AdamW(model.parameters(), lr=3e-4)   # shard(DTensor)에 대해 만든다
for x, y in loader:
    loss = loss_fn(model(x), y)
    loss.backward()
    opt.step(); opt.zero_grad()
```

- optimizer는 `fully_shard`를 부른 뒤에 만든다. 그래야 optimizer가 DTensor shard를 파라미터로 잡는다.
- meta device에서 모델을 만들면 전체 크기의 메모리를 한 번도 잡지 않는다. `fully_shard`가 meta 텐서를 샤딩해 두고, `to_empty`가 shard 크기만큼 실제 메모리를 할당한다.
- 2D mesh(`init_device_mesh("cuda", (노드 수, 노드당 GPU 수))`)를 넘기면 노드 안에서만 샤딩하고 노드 사이에서는 복제하는 HSDP가 된다. placement가 `(Replicate(), Shard(0))`이 된다.

### 4.2 reshard_after_forward

`True`(기본, root 제외)는 forward 뒤 전체 파라미터를 버리고 backward에서 다시 모은다. `False`는 forward 뒤에도 전체 파라미터를 들고 있다가 backward에서 그대로 쓴다. ZeRO Stage 2에 해당한다. 정수를 주면 forward 뒤 더 작은 world size(예: 노드 안 GPU 수)로만 다시 샤딩해, backward all-gather를 노드 안에서 끝낸다.

Gloo CPU 2 rank에서 두 설정의 한 step 통신 횟수를 셌다(`features.py`).

```text
OK   reshard_after_forward=True     loss=4.330785 dtype=torch.float32 AG=7 RS=4 shard=torch.float32/cpu grad=torch.float32
OK   reshard_after_forward=False    loss=4.330785 dtype=torch.float32 AG=4 RS=4 shard=torch.float32/cpu grad=torch.float32
```

그룹이 4개(root + 블록 3개)이므로 forward all-gather는 4번이다. `True`면 블록 3개가 backward에서 한 번씩 더 모아 7번이 된다. `False`면 backward all-gather가 없어 4번이다. reduce-scatter는 두 경우 모두 그룹마다 1번이다. 이 출력의 loss는 rank0 혼자의 값이라 2.4절의 평균 loss와 다르다.

### 4.3 MixedPrecisionPolicy

`MixedPrecisionPolicy`는 frozen dataclass이고 필드는 `param_dtype`, `reduce_dtype`, `output_dtype`, `cast_forward_inputs` 네 개이다(`_fsdp_api.py`). docstring은 autocast와 달리 연산 단위가 아니라 모듈 단위로 precision을 정한다고 설명한다. all-gather한 전체 파라미터가 `param_dtype`이 되어 그 모듈의 연산이 모두 그 dtype으로 돈다. shard는 원래 dtype(보통 float32)으로 남으므로 optimizer step용 float32 사본을 따로 두지 않아도 된다.

```text
OK   mp bf16/fp32(cpu)              loss=4.312500 dtype=torch.bfloat16 AG=7 RS=4 shard=torch.float32/cpu grad=torch.float32
```

`param_dtype=torch.bfloat16`, `reduce_dtype=torch.float32`로 돌린 결과이다. loss가 bfloat16으로 나오고, shard와 그 기울기는 float32이다. all-gather도 bfloat16으로 하므로 통신량이 절반이 된다. reduce-scatter는 `reduce_dtype`인 float32로 해서 기울기 합의 정밀도를 지킨다. 튜토리얼이 권하는 조합도 이것이다.

### 4.4 CPUOffloadPolicy

`CPUOffloadPolicy(pin_memory=True)`는 shard 파라미터, 기울기, optimizer state를 CPU에 둔다. all-gather 직전에 shard를 GPU로 복사하고, reduce-scatter한 기울기를 CPU로 내리며, optimizer step은 CPU에서 돈다(`_fsdp_api.py` docstring). CPU mesh에서는 `CPUOffloadPolicy(pin_memory=False)`로 동작을 확인했다(`features.py`의 4번째 줄, AG=7 RS=4). GPU mesh에서 켜면 step 사이 GPU에 파라미터·optimizer state가 남지 않는다. 5.3절에서 메모리를 쟀다. CPU offload를 쓸 때는 모델을 GPU로 옮기지 않은 채 `fully_shard`를 부른다. shard가 CPU에 있지 않으면 `_validate_cpu_offload_params`(`_fsdp_param_group.py`)가 오류를 낸다.

### 4.5 activation checkpointing과 함께 쓰기

FSDP는 파라미터·기울기·optimizer state를 나누지만 activation은 나누지 않는다. 데이터 병렬이라 rank마다 자기 배치의 activation을 모두 들고 있다. activation을 줄이려면 [Gradient Checkpointing]({% post_url 2025-05-01-pytorch-gradient-checkpointing %})을 함께 쓴다. FSDP2와 조합할 때는 모듈 hook 방식의 `torch.distributed._composable.checkpoint`를 블록에 먼저 적용하고 그다음 `fully_shard`를 부른다.

```python
# memory.py (발췌)
        for b in model.layers:
            if "ac" in cfg: checkpoint(b)          # AC를 먼저, 그다음 fully_shard
            fully_shard(b, mesh=mesh, reshard_after_forward=("noreshard" not in cfg), **kw)
        fully_shard(model, mesh=mesh, **kw)
```

backward에서 블록을 다시 계산하려면 그 블록의 전체 파라미터가 필요하다. `FSDPState._pre_forward`는 이 상황을 직접 처리한다. 상태가 `PRE_BACKWARD`인데 forward가 다시 불리면(재계산) 파라미터가 모여 있는지 확인하고, 없으면 `unshard()`한다. 소스 주석은 "With nested FSDP and multiple forward passes before backward"라고 이 경우를 설명한다. backward pre-hook이 이미 all-gather를 해 두므로 보통은 추가 통신이 없다.

`torch.utils.checkpoint.checkpoint`를 `forward` 안에서 직접 부르는 방식도 동작한다. Gradient Checkpointing 글에서 본 것처럼 2.11에서는 `use_reentrant`를 명시해야 경고가 없다. PyTorch 문서는 `use_reentrant=False`를 권장한다.

## 5. 측정: 설정별 GPU 메모리

### 5.1 측정 조건

- 모델: 2장 모델을 키운 117.6M 파라미터 LM(D=1024, 블록 8개, 헤드 16, vocab 8192). 파라미터는 117,557,248개이고 float32로 448.4 MB이다.
- 데이터: rank당 배치 4 × 512 토큰, 무작위 토큰. optimizer는 AdamW.
- 환경: RTX 3060 1장에 프로세스 2개(rank 0·1이 같은 GPU를 씀). Gloo 백엔드, `init_device_mesh("cuda", (2,))`. 프로세스마다 `set_per_process_memory_fraction(0.35)`로 상한을 걸었다.
- 방법: 워밍업 2 step(Adam state 생성) 뒤 `reset_peak_memory_stats()`를 부르고, 그 시점의 `memory_allocated()`를 상주 메모리로, 다음 3 step의 `max_memory_allocated()`를 peak로 기록했다. 두 rank의 값은 모든 설정에서 같았다.
- 비교 대상 "샤딩 없음"은 rank마다 모델 전체를 그대로 GPU에 올리고 통신 없이 학습한 것이다. DDP는 여기에 gradient bucket 메모리가 더해진다([DDP 동작 원리]({% post_url 2025-05-26-pytorch-ddp-internals %}) 참고).

### 5.2 우회: reduce-scatter만 CPU를 거친다

이 환경에서 Gloo로 CUDA 텐서를 통신하면 연산에 따라 결과가 다르다. 연산마다 프로세스 2개를 새로 띄워 확인했다(`gloo_cuda_probe.py`).

```text
FAIL all_reduce               ProcessExitedException: process 1 terminated with exit code 3221225477
OK   broadcast                -> [1.0, 1.0, 1.0, 1.0]
OK   all_gather_into_tensor   -> [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]
FAIL reduce_scatter_tensor    ProcessExitedException: process 1 terminated with exit code 3221225477
```

종료 코드 3221225477은 0xC0000005(access violation)이다. 파이썬 예외 없이 프로세스가 죽는다. 원인은 확인하지 못했다. CUDA 텐서의 all-gather는 되지만 reduce-scatter가 안 되므로, FSDP2를 CUDA mesh로 돌리면 첫 backward의 reduce-scatter에서 같은 코드로 죽는다(`features.py cuda`).

FSDP2는 통신 연산을 바꿔 끼울 수 있다. `FSDPModule.set_custom_reduce_scatter(comm)`에 `ReduceScatter` 인터페이스(`_fsdp_api.py`)를 구현한 객체를 넘기면 된다. 입력을 CPU로 내려 reduce-scatter하고 결과를 GPU로 올리는 구현을 넣었다.

```python
# memory.py (발췌)
from torch.distributed.fsdp._fully_shard._fsdp_api import ReduceScatter

class CpuReduceScatter(ReduceScatter):
    def allocate(self, size, *, dtype, device):
        return torch.empty(*size, dtype=dtype, device=device)
    def __call__(self, output_tensor, input_tensor, group, op, async_op=False):
        out = torch.empty(output_tensor.shape, dtype=output_tensor.dtype)
        dist.reduce_scatter_tensor(out, input_tensor.cpu(), op=op, group=group)
        output_tensor.copy_(out)
        return None

        for m in model.modules():
            if hasattr(m, "set_custom_reduce_scatter"): m.set_custom_reduce_scatter(CpuReduceScatter())
```

이 우회는 GPU 메모리에 영향이 거의 없다. 대신 step 시간이 FSDP2 쪽만 크게 늘어난다(샤딩 없음 0.76 s, FSDP2 3.5~4.3 s, CPU offload는 optimizer step까지 CPU에서 해 28.1 s). 그래서 이 절에서는 메모리만 비교하고 시간은 비교하지 않는다. 실제 NCCL 환경에서 FSDP와 DDP의 처리량 차이는 이 수치와 관계가 없다.

### 5.3 결과

```text
no_shard         rank0 params=117.6M steady= 1362.6MB peak= 2723.9MB step=0.76s loss=9.1584
fsdp             rank0 params=117.6M steady=  689.9MB peak= 2115.2MB step=4.15s loss=9.1611
fsdp_noreshard   rank0 params=117.6M steady=  689.9MB peak= 2499.6MB step=3.55s loss=9.1611
fsdp_bf16        rank0 params=117.6M steady=  689.9MB peak= 1499.2MB step=3.59s loss=9.1610
fsdp_ac          rank0 params=117.6M steady=  690.9MB peak= 1339.5MB step=4.25s loss=9.1611
fsdp_offload     rank0 params=117.6M steady=   17.2MB peak= 1442.8MB step=28.10s loss=9.1611
```

위는 세 번 실행한 출력(`memory1.txt`, `memory2.txt`, `memory3.txt`)에서 rank0 줄만 모았다. rank1 줄은 메모리 값이 같다.

| 설정 | 상주 메모리 (MB) | peak (MB) | 샤딩 없음 대비 peak |
|---|---:|---:|---:|
| 샤딩 없음(rank마다 전체 복제) | 1362.6 | 2723.9 | 100% |
| FSDP2, `reshard_after_forward=False` | 689.9 | 2499.6 | 92% |
| FSDP2 기본(`True`) | 689.9 | 2115.2 | 78% |
| FSDP2 + bf16 `MixedPrecisionPolicy` | 689.9 | 1499.2 | 55% |
| FSDP2 + activation checkpointing | 690.9 | **1339.5** | **49%** |
| FSDP2 + `CPUOffloadPolicy` | **17.2** | 1442.8 | 53% |

![설정별 rank당 GPU 메모리](/assets/img/posts/pytorch-fsdp2/memory.webp)
_그림 3. 117.6M 파라미터 LM, 2 rank에서 설정별 rank당 상주 메모리와 peak 메모리를 비교한다. (출처: 직접 작성)_

상주 메모리는 계산과 맞는다. 샤딩 없음은 float32 파라미터 448.4 MB와 Adam의 `exp_avg`·`exp_avg_sq` 896.9 MB를 합한 1345.3 MB에 17.3 MB가 더해진 1362.6 MB이다. FSDP2는 이 합을 2로 나눈 672.7 MB에 17.2 MB가 더해진 689.9 MB이다. 두 경우 모두 17 MB가량이 더 있다. CPU offload 설정에서도 상주 메모리가 17.2 MB로 남으므로, 이 몫은 파라미터·optimizer state와 무관한 GPU 상주분(버퍼, 할당 단위 반올림 등)으로 보인다. step 사이에는 `zero_grad()`로 기울기를 비우므로 상주 메모리에 기울기는 들어 있지 않다. 상주 메모리는 rank 수에 반비례해 줄고, 샤딩 방식과 상관없이 같다.

peak에는 activation과 step 중의 전체 파라미터·기울기가 더해진다. 샤딩 없음과 FSDP2 기본의 peak 차이는 608.7 MB로, 상주 메모리 차이 672.7 MB보다 작다. FSDP2는 계산 중인 블록의 전체 파라미터와 기울기, 통신 버퍼를 잠시 들고 있기 때문이다.

`reshard_after_forward=False`는 peak가 384.4 MB 늘었다. 블록 8개의 float32 전체 파라미터를 계산하면 384.4 MB로, 늘어난 양과 일치한다. forward가 끝난 시점에 이 파라미터가 모두 남아 있기 때문이다. 메모리를 더 쓰는 대신 backward all-gather를 없앤다. 4.2절의 통신 횟수 차이가 그 대가이다.

bf16 mixed precision은 peak를 616.0 MB 더 줄였다. activation이 bfloat16으로 절반이 되고, all-gather한 전체 파라미터도 bfloat16이다. shard와 optimizer state는 float32로 남으므로 상주 메모리는 그대로 689.9 MB이다.

activation checkpointing은 peak를 775.7 MB 줄였다. 이 모델에서 activation이 peak의 큰 몫을 차지했다는 뜻이다. 상주 메모리는 1.0 MB 늘었다. CPU offload는 상주 메모리를 17.2 MB로 줄였고 peak도 FSDP2 기본보다 672.4 MB 낮다. 이 차이는 GPU에서 빠진 shard 파라미터와 Adam state의 계산값 672.7 MB와 거의 같다. 대신 매 step shard를 GPU로 올리고 기울기를 내리며, optimizer step을 CPU에서 한다. 이 환경에서는 step이 28.1 s로 가장 느렸다. reduce-scatter 우회가 섞인 수치라 비율은 근거로 쓰지 않지만, CPU 연산과 PCIe 복사가 늘어나는 방향은 실제 환경에서도 같다.

FSDP2만으로는 activation이 줄지 않는다. activation이 큰 모델에서는 activation checkpointing이나 bf16을 함께 써야 rank 수를 늘린 효과가 peak에 나타난다.

GPU 2장 이상에서 rank 수를 늘리면 상주 메모리는 $$1/N$$로 계속 준다. activation과 계산 중인 블록의 전체 파라미터는 $$N$$과 상관없이 남는다. 이 환경에서는 $$N=2$$까지만 쟀다.

## 6. 함정과 체크리스트

- **root만 감싸지 않는다**: `fully_shard(model)` 한 번만 부르면 그룹이 하나라 forward 시작 때 전체 파라미터를 모은다. 상주 메모리만 줄고 peak는 거의 그대로이다. 블록마다 먼저 부르고 root를 마지막에 부른다.
- **optimizer는 fully_shard 뒤에 만든다**: 그 전에 만들면 optimizer가 샤딩 전의 원래 파라미터 객체를 들고 있게 된다.
- **forward와 backward 사이에 파라미터를 바꾸지 않는다**: docstring은 이 사이에 파라미터를 바꾸려면 등록된 파라미터가 sharded 상태여야 한다고 적는다. `reshard_after_forward=False`면 먼저 `reshard()`를 부른다.
- **forward 말고 다른 메서드를 부를 때**: FSDP hook은 `forward`에만 걸린다. `model.generate()`처럼 다른 메서드로 들어가면 파라미터가 모이지 않는다. `register_fsdp_forward_method(model, "generate")`로 등록한다.
- **backward prefetch는 forward 실행 순서를 거꾸로 쓴다**: forward에서 실행한 모듈 일부를 backward에서 쓰지 않으면 prefetch가 빗나갈 수 있다. 소스 주석이 이 경우를 경고한다. 필요하면 `set_modules_to_backward_prefetch`로 명시한다.
- **Adam과 단일 GPU 결과 비교**: loss가 같아도 파라미터가 1e-3 수준으로 다를 수 있다. 0 근처 기울기의 반올림 차이를 Adam이 키운다(2.4절). 구현 검증은 SGD로 한다.
- **state dict는 DTensor이다**: `model.state_dict()`의 값이 DTensor shard이다. 한 파일로 모으려면 `full_tensor()`가 필요한데, 그러면 rank마다 전체 크기 텐서가 만들어진다. 큰 모델은 분산 체크포인트로 rank별로 저장한다([분산 체크포인트]({% post_url 2026-01-09-pytorch-distributed-checkpoint %})).
- **gradient accumulation**: `set_requires_gradient_sync(False)` 동안 기울기는 전체 크기로 쌓인다. 메모리 계획에 넣는다.
- **이 환경(Windows Gloo)**: CPU mesh에서는 FSDP2의 기본 기능이 동작했다. CUDA 텐서의 `all_reduce`·`reduce_scatter_tensor`는 access violation으로 죽으므로 CUDA mesh에는 5.2절 같은 우회가 필요하다.

## 7. 정리

FSDP는 ZeRO-3를 그룹 단위 hook으로 구현한다. forward 직전에 그룹의 shard를 all-gather하고, 계산 뒤 해제한다. backward에서 다시 모아 기울기를 계산하고, 해제한 뒤 reduce-scatter로 자기 shard 몫의 평균 기울기만 받는다. Gloo 2 rank에서 기록한 순서가 이 설명과 같았고, 단일 프로세스와 loss가 6 step 동안 일치했다.

FSDP2는 FSDP1의 `FlatParameter` 대신 파라미터마다 `Shard(0)` DTensor를 쓰고, 통신만 그룹 단위로 묶는다. 그래서 파라미터별 dtype·frozen 설정, 통신 없는 sharded state dict, all-gather 확장이 쉬워졌다. 117.6M 모델 2 rank 측정에서 상주 메모리는 1362.6 MB에서 689.9 MB로 절반이 되었다. peak는 bf16 mixed precision이나 activation checkpointing을 더해야 크게 줄었다.

[Tensor Parallel과 Pipeline Parallel]({% post_url 2025-10-05-distributed-tensor-pipeline-parallel %}) 글은 데이터 병렬로 나눌 수 없는 층 하나 크기의 문제를 다룬다. FSDP2를 Tensor Parallel과 2D mesh로 조합할 수 있는 것도 DTensor 덕분이다. DeepSpeed ZeRO와 FSDP의 설정 비교는 [DeepSpeed vs FSDP vs Accelerate]({% post_url 2025-12-11-distributed-deepspeed-fsdp-accelerate %})에서 한다.

## 참고 자료

- PyTorch 문서, [torch.distributed.fsdp.fully_shard](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)
- PyTorch 튜토리얼, [Getting Started with Fully Sharded Data Parallel (FSDP2)](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- RFC, [[RFC] Per-Parameter-Sharding FSDP (pytorch/pytorch#114299)](https://github.com/pytorch/pytorch/issues/114299)
- PyTorch 소스, [torch/distributed/fsdp/_fully_shard/_fully_shard.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fully_shard.py)
- PyTorch 소스, [torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py)
- PyTorch 소스, [torch/distributed/fsdp/_fully_shard/_fsdp_state.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fsdp_state.py)
- PyTorch 소스, [torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py)
- PyTorch 소스, [torch/distributed/fsdp/_fully_shard/_fsdp_api.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fsdp_api.py)
- PyTorch 소스, [torch/distributed/fsdp/_flat_param.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_flat_param.py) (FSDP1)
- Zhao et al., [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277), VLDB 2023
- Rajbhandari et al., [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054), SC 2020
