---
title: "[Distributed] DDP의 find_unused_parameters와 no_sync(): gradient accumulation 제대로 하기"
date: 2025-07-26 17:57:00 +0900
last_modified_at: 2026-04-18 13:30:00 +0900
categories: [PyTorch, Distributed]
tags: [pytorch, ddp, distributed, gradient-accumulation, no-sync, find-unused-parameters, static-graph, gloo]
description: "DDP에서 쓰지 않는 파라미터가 있으면 왜 다음 iteration에서 오류가 나는지, gradient accumulation을 그냥 하면 왜 micro-step마다 all-reduce가 도는지 Gloo 2프로세스 실험으로 확인한다. find_unused_parameters·static_graph의 동작과 비용, no_sync()로 마지막 micro-step에서만 동기화하는 방법과 loss 나누기를 정리한다."
math: true
---

> - **먼저 읽을 글**: [DDP 동작 원리]({% post_url 2025-05-26-pytorch-ddp-internals %}), [집합 통신 정리]({% post_url 2025-05-21-distributed-collective-communication %})
> - **다루는 API**: `DistributedDataParallel(find_unused_parameters=, static_graph=)`, `DDP.no_sync()`, `register_comm_hook`, `FSDPModule.set_requires_gradient_sync`
{: .prompt-tip }

> 메모리가 모자라 배치 32를 8씩 네 번 나눠 backward 하고 네 번째에만 `optimizer.step()`을 부르도록 바꿨다. 단일 GPU에서는 잘 돌던 코드인데 DDP로 옮기자 step 시간이 생각보다 길다. 같은 코드베이스의 다른 모델은 보조 head 하나를 조건문으로 껐더니 두 번째 iteration에서 `Expected to have finished reduction in the prior iteration`이라는 긴 오류를 내고 멈춘다.

두 증상은 같은 장치에서 나온다. DDP는 backward 도중 gradient가 준비된 파라미터를 bucket 단위로 모아 all-reduce를 시작한다([DDP 동작 원리]({% post_url 2025-05-26-pytorch-ddp-internals %}) 참고). 이 장치는 "backward 한 번마다 모든 파라미터의 gradient가 한 번씩 준비된다"고 가정한다. 쓰지 않는 파라미터는 그 가정을 깨서 오류를 낸다. Gradient accumulation은 가정을 지키지만 backward마다 통신을 반복하게 만든다.

이 글은 두 문제를 Gloo 백엔드 프로세스 2개로 재현한다. Windows용 PyTorch에는 NCCL이 없고 GPU도 1장이라, 실험은 CPU 텐서(일부는 한 GPU를 두 프로세스가 나눠 씀)와 Gloo로 했다. 통신 횟수와 결과 일치는 백엔드와 무관하게 그대로 성립한다. 시간 수치는 이 환경의 상대 비교로만 읽는다.

## 1. 문제 재현: 쓰지 않는 head가 있는 모델

모델은 `stem` 뒤에 head 두 개를 두고 `use_b` 인자로 하나만 쓴다. 학습 중에는 `head_a`만 쓰므로 `head_b`는 gradient를 받지 않는다. 두 rank는 서로 다른 데이터를 받고, 매 iteration 뒤 `stem` gradient의 합을 두 rank에서 모아 비교한다. 같으면 all-reduce가 된 것이다.

```python
# 01_unused_error.py (프로세스 띄우기는 common.py의 mp.spawn + Gloo, 생략)
class Branchy(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(16, 16)
        self.head_a = nn.Linear(16, 4)
        self.head_b = nn.Linear(16, 4)   # use_b=False면 쓰이지 않는다
    def forward(self, x, use_b=False):
        h = torch.relu(self.stem(x))
        return self.head_b(h) if use_b else self.head_a(h)

def run(rank, world, mode):
    torch.manual_seed(0)
    kw = {"find_unused": dict(find_unused_parameters=True),
          "static": dict(static_graph=True)}.get(mode, {})
    model = DDP(Branchy(), **kw)
    torch.manual_seed(100 + rank)                 # rank마다 다른 데이터
    for it in range(3):
        x = torch.randn(8, 16)
        try:
            model(x, use_b=False).sum().backward()
        except RuntimeError as e:
            if rank == 0:
                print(f"[{mode}] iter {it}: RuntimeError\n{e}", flush=True)
            os._exit(0)   # reducer가 미완료 상태라 정상 종료 대신 바로 끝낸다
        # 두 rank의 stem gradient가 같은지(=all-reduce가 됐는지) 확인
        g = model.module.stem.weight.grad.sum().reshape(1)
        gs = [torch.zeros(1) for _ in range(world)]
        dist.all_gather(gs, g)
        if rank == 0:
            print(f"[{mode}] iter {it}: ok  stem.grad.sum rank0={gs[0].item():.4f} rank1={gs[1].item():.4f}"
                  f"  head_b.grad={model.module.head_b.weight.grad}")
        model.zero_grad()
```

기본 설정(`find_unused_parameters=False`)으로 돌린 출력이다.

```text
[default] iter 0: ok  stem.grad.sum rank0=10.3384 rank1=8.2109  head_b.grad=None
[default] iter 1: RuntimeError
Expected to have finished reduction in the prior iteration before starting a new one. This error indicates that your module has parameters that were not used in producing loss. You can enable unused parameter detection by passing the keyword argument `find_unused_parameters=True` to `torch.nn.parallel.DistributedDataParallel`, and by 
making sure all `forward` function outputs participate in calculating loss. 
If you already have done the above, then the distributed data parallel module wasn't able to locate the output tensors in the return value of your module's `forward` function. Please include the loss function and the structure of the return value of `forward` of your module when reporting this issue (e.g. list, dict, iterable).
Parameter indices which did not receive grad for rank 0: 4 5
 In addition, you can set the environment variable TORCH_DISTRIBUTED_DEBUG to either INFO or DETAIL to print out information about which particular parameters did not receive gradient on this rank as part of this error
```

출력에서 볼 것은 두 가지이다.

- 오류는 iteration 0이 아니라 iteration 1의 forward에서 난다. Reducer는 다음 iteration을 준비할 때 이전 reduction이 끝났는지 검사한다(`reducer.hpp`에 선언된 `ensure_prior_reduction_finished`). 잘못은 iteration 0에서 이미 일어났고 발견만 한 박자 늦다.
- iteration 0의 `stem` gradient 합이 rank 0은 10.3384, rank 1은 8.2109로 다르다. backward는 오류 없이 끝났지만 all-reduce는 한 번도 돌지 않았다는 뜻이다. 이 상태에서 `optimizer.step()`을 불렀다면 두 rank의 모델이 조용히 갈라졌을 것이다.

두 번째 현상은 bucket 구조에서 나온다. 이 모델의 파라미터 6개는 모두 한 bucket에 들어 있다. Bucket은 안의 파라미터 gradient가 모두 준비되어야 all-reduce를 시작한다. `head_b.weight`·`head_b.bias`(인덱스 4, 5)의 hook이 영영 불리지 않으니 bucket이 끝내 차지 않는다.

`TORCH_DISTRIBUTED_DEBUG=INFO`를 주면 인덱스 대신 이름을 알려 준다. 다음은 같은 스크립트를 이 환경에서 돌렸을 때 출력에서 바뀐 줄이다.

```text
Parameters which did not receive grad for rank 0: head_b.weight, head_b.bias
Parameter indices which did not receive grad for rank 0: 4 5
```

`DETAIL`로 줬더니 이 환경(Windows, Gloo, `file://` 초기화)에서는 오류 메시지가 나오기 전에 프로세스가 `0xC0000005`(접근 위반, 종료 코드 3221225477)로 죽었다. 원인은 확인하지 못했다. 이 환경에서는 `INFO`로 충분했다.

## 2. find_unused_parameters와 static_graph가 하는 일

같은 스크립트를 두 옵션으로 돌렸다.

```text
[find_unused] iter 0: ok  stem.grad.sum rank0=9.2746 rank1=9.2746  head_b.grad=None
[find_unused] iter 1: ok  stem.grad.sum rank0=2.2440 rank1=2.2440  head_b.grad=None
[find_unused] iter 2: ok  stem.grad.sum rank0=9.6709 rank1=9.6709  head_b.grad=None
[static] iter 0: ok  stem.grad.sum rank0=9.2746 rank1=9.2746  head_b.grad=None
[static] iter 1: ok  stem.grad.sum rank0=2.2440 rank1=2.2440  head_b.grad=None
[static] iter 2: ok  stem.grad.sum rank0=9.6709 rank1=9.6709  head_b.grad=None
```

두 rank의 값이 같으니 all-reduce가 매번 돌았다. 9.2746은 기본 설정의 10.3384와 8.2109의 평균(9.27465)과도 맞는다. `head_b.grad`는 `None`으로 남는다. 쓰지 않은 파라미터의 `.grad`는 건드리지 않는다.

### 2.1 find_unused_parameters=True: 매 iteration 그래프를 훑는다

PyTorch 2.11의 `torch/nn/parallel/distributed.py`는 forward 끝(`_post_forward`)에서 다음 일을 한다.

```python
# torch/nn/parallel/distributed.py, _post_forward 중 일부 (PyTorch 2.11)
if torch.is_grad_enabled() and self.require_backward_grad_sync:
    self.require_forward_param_sync = True
    if self.find_unused_parameters and not self.static_graph:
        # Do not need to populate this for static graph.
        self.reducer.prepare_for_backward(list(_find_tensors(output)))
    else:
        self.reducer.prepare_for_backward([])
```

`_find_tensors`가 forward 반환값에서 텐서를 모두 찾고, C++ Reducer의 `prepare_for_backward`가 그 텐서들의 `grad_fn`에서 출발해 autograd 그래프를 끝까지 훑는다. 그래프에서 닿지 않는 파라미터는 "이미 준비됨"으로 표시해 bucket이 기다리지 않게 한다. 문서도 반환값에서 출발해 그래프를 순회하고 gradient를 받지 않을 파라미터를 미리 ready로 표시한다고 설명한다.

비용은 두 군데에서 생긴다.

1. 그래프 순회가 매 iteration 일어난다. 노드 수에 비례하는 CPU 작업이다.
2. 쓰지 않은 파라미터의 자리도 bucket에 그대로 남아 0으로 all-reduce된다. 통신량은 줄지 않는다.

이 밖에도 `find_unused_parameters=True`이면 첫 iteration bucket 크기가 달라진다. `_ddp_init_helper`는 `find_unused_parameters=False`이거나 `static_graph=True`일 때 첫 iteration에 bucket을 하나(`sys.maxsize`)로 두고, 그 밖의 경우에는 첫 bucket 1 MiB(`dist._DEFAULT_FIRST_BUCKET_BYTES`), 나머지 25 MiB로 나눈다. 첫 iteration 뒤에는 실제 backward 순서대로 bucket을 다시 짠다(`_rebuild_buckets`).

### 2.2 static_graph=True: 첫 iteration에 한 번 배운다

`static_graph=True`는 "쓰는 파라미터 집합과 그래프 모양이 학습 내내 같다"고 DDP에 약속하는 옵션이다. 위 코드에서 보듯 static graph이면 매 iteration의 그래프 순회를 건너뛴다. 대신 첫 iteration에 어떤 파라미터가 쓰이지 않았는지 기록하고 이후에는 그 기록을 재사용한다. `_set_static_graph`는 `find_unused_parameters=True`를 같이 주면 "static graph가 unused parameter를 알아서 찾으니 필요 없다"는 경고를 낸다.

문서가 꼽는 static graph의 이점은 unused parameter 처리 외에도 있다. reentrant backward, 같은 파라미터를 여러 번 쓰는 activation checkpointing, forward 밖에서 쓰는 파라미터를 지원한다([gradient checkpointing]({% post_url 2025-05-01-pytorch-gradient-checkpointing %})과 DDP를 함께 쓸 때 자주 만나는 오류가 여기서 풀린다). 조건은 엄격하다. iteration마다 쓰는 head가 바뀌는 모델(예: 확률적으로 층을 건너뛰는 stochastic depth, 데이터마다 다른 expert를 고르는 구조)에는 쓰면 안 된다.

### 2.3 비용 재기: 작은 층 200개짜리 모델

순회 비용이 드러나도록 `Linear(64, 64)` 200개를 `tanh`로 이은 모델을 만들었다. 배치는 16이라 계산은 가볍고 그래프 노드는 많다. "unused 층 있음" 모델에는 forward에서 쓰지 않는 `Linear`가 하나 더 있다. 이 경우 `find_unused=False`는 오류가 나므로 뺐다.

```python
# 05_find_unused_cost.py 핵심 (import·프로세스 띄우기 생략)
class Deep(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(64, 64) for _ in range(200))
        self.unused = nn.Linear(64, 64)          # 한 번도 쓰지 않는 층
    def forward(self, x):
        for l in self.layers:
            x = torch.tanh(l(x))
        return x
# 설정마다 워밍업 5회 뒤, 30 iteration(forward+backward+zero_grad)을 1라운드로 5라운드 교대 측정
```

두 모델을 따로 실행한 출력이다. `find_unused=True`로 모든 층을 쓰는 모델을 돌리면 Reducer가 경고를 한 번 낸다(rank마다 한 줄, 한 rank분만 싣는다).

```text
[rank0]:[W1219 12:38:18.000000000 reducer.cpp:1509] Warning: find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass. This flag results in an extra traversal of the autograd graph every iteration,  which can adversely affect performance. If your model indeed never has any unused parameters in the forward pass, consider turning this flag off. Note that this warning may be a false positive if your model has flow control causing later iterations to have unused parameters. (function operator ())
[모든 층 사용] find_unused=False   47.58 ms (±1.91)
[모든 층 사용] find_unused=True    48.24 ms (±4.51)
[모든 층 사용] static_graph=True   49.79 ms (±1.45)
```

```text
[unused 층 있음] find_unused=True    48.45 ms (±3.85)
[unused 층 있음] static_graph=True   46.31 ms (±4.04)
```

| 모델 | `find_unused=False` | `find_unused=True` | `static_graph=True` |
|---|---|---|---|
| 모든 층 사용 | **47.58 ms** (±1.91) | 48.24 ms (±4.51) | 49.79 ms (±1.45) |
| unused 층 1개 | 오류 | 48.45 ms (±3.85) | **46.31 ms** (±4.04) |

_라운드 5개의 중앙값(± 표준편차), iteration 1회 시간. CPU 텐서, 프로세스당 4스레드, Gloo 2프로세스._

이 환경에서는 그래프 순회 비용이 측정 잡음(표준편차 1.5~4.5 ms)에 묻혔다. 세 설정의 차이는 최대 3.5 ms이고 순서도 일관되지 않다. Iteration 시간의 대부분은 파라미터 텐서 400여 개를 담은 bucket의 Gloo all-reduce와 작은 행렬곱의 Python·디스패치 비용으로 보인다(나눠 재지는 않았다). 글쓴이의 해석으로는, 순회 비용이 autograd 노드 수에 비례하므로 노드 수백 개로는 밀리초 단위에 이르지 않는다. 경고 문구가 말하는 성능 저하는 노드가 수만 개인 대형 모델이나 GPU 계산이 빨라 CPU 쪽 오버헤드가 드러나는 경우에 커진다고 봐야 한다. 이 환경에서는 그 규모를 재지 못했다. 실무에서는 비용보다 정확성을 기준으로 고른다. 쓰지 않는 파라미터가 늘 같으면 `static_graph=True`, iteration마다 바뀌면 `find_unused_parameters=True`, 아예 없으면 기본값이다.

## 3. Gradient accumulation이 매번 통신하는 이유

이번에는 모든 파라미터를 쓰는 모델로 accumulation을 한다. 모델은 `Linear(1024, 1024)` 8개(파라미터 8,396,800개, FP32 gradient 33.6 MB)이다. All-reduce가 몇 번 도는지 세려고 comm hook을 건다. Hook은 bucket 하나를 all-reduce할 때마다 불리므로, 호출을 기록한 뒤 기본 hook(`default_hooks.allreduce_hook`)에 그대로 넘기면 동작은 바꾸지 않고 횟수만 센다.

```python
# 02_count_allreduce.py 핵심 (import·프로세스 띄우기 생략)
calls = []  # (micro-step, bucket 원소 수)

def counting_hook(state, bucket):
    calls.append((state["micro"], bucket.buffer().numel()))
    return default_hooks.allreduce_hook(None, bucket)   # 기본과 같은 all-reduce

model = DDP(make_model(), bucket_cap_mb=25)
model.register_comm_hook(state, counting_hook)
accum = 4
for step in range(2):                       # 2 optimizer step
    for micro in range(accum):
        state["micro"] = f"s{step}m{micro}"
        x = torch.randn(8, 1024)
        model(x).pow(2).mean().div(accum).backward()   # 그냥 accumulation
    model.zero_grad()
```

```text
[그냥 accumulation] all-reduce 15회, 보낸 원소 67.2M
   s0m0: bucket 1개 [8396800]
   s0m1: bucket 2개 [7347200, 1049600]
   s0m2: bucket 2개 [7347200, 1049600]
   s0m3: bucket 2개 [7347200, 1049600]
   s1m0: bucket 2개 [7347200, 1049600]
   s1m1: bucket 2개 [7347200, 1049600]
   s1m2: bucket 2개 [7347200, 1049600]
   s1m3: bucket 2개 [7347200, 1049600]
```

micro-step 8번 모두 bucket 전체를 all-reduce했다. Optimizer step 2번에 필요한 통신은 2번인데 8번을 했다. 보낸 원소 수 67.2M은 파라미터 수 8.4M의 8배이다. 첫 micro-step(`s0m0`)만 bucket이 1개인 것은 2.1절의 첫 iteration 규칙(`find_unused_parameters=False` → 첫 iteration은 bucket 하나) 때문이다. 그 뒤로는 backward 순서대로 다시 짠 bucket 2개(마지막 층 1,049,600개와 나머지 7,347,200개)를 쓴다.

DDP 입장에서 backward는 모두 같다. 이번 backward 뒤에 `optimizer.step()`이 올지 또 다른 micro-batch가 올지 DDP는 모르므로 매번 동기화한다. 이 동기화 자체는 결과를 틀리게 만들지 않는다(5장에서 확인). 각 rank의 `.grad`에는 "지금까지 누적한 gradient의 rank 평균"이 들어가고, all-reduce가 선형이라 평균을 여러 번 해도 값은 같다. 낭비되는 것은 통신 시간뿐이다.

## 4. no_sync()로 마지막 micro-step에서만 동기화

`no_sync()`는 짧은 context manager이다. PyTorch 2.11에서는 소스 전체가 이렇다.

```python
# torch/nn/parallel/distributed.py (PyTorch 2.11), docstring 생략
@contextmanager
def no_sync(self):
    old_require_backward_grad_sync = self.require_backward_grad_sync
    self.require_backward_grad_sync = False
    try:
        yield
    finally:
        self.require_backward_grad_sync = old_require_backward_grad_sync
```

플래그 하나만 끈다. 이 플래그를 읽는 곳은 forward이다. `_pre_forward`는 플래그가 켜져 있을 때만 `reducer.prepare_for_forward()`를 부르고, `_post_forward`는 켜져 있을 때만 `reducer.prepare_for_backward(...)`를 부른다(2.1절 코드). 플래그가 꺼진 채로 forward를 하면 Reducer가 이번 backward를 기다리지 않는다. Gradient는 각 rank의 `.grad`에 로컬로 쌓인다. 컨텍스트를 나온 뒤 첫 forward·backward에서 Reducer가 다시 켜지고, 그동안 쌓인 `.grad` 전체가 이때 all-reduce된다.

![accumulation 타임라인 비교](/assets/img/posts/pytorch-ddp-no-sync-accumulation/timeline.webp)
_그림 1. 그냥 accumulation은 backward마다 all-reduce를 하고, no_sync()는 앞 micro-step의 gradient를 로컬에 누적한 뒤 마지막 backward에서 한 번만 all-reduce한다. 길이는 개념을 보이려고 임의로 정했다. (출처: 직접 작성)_

쓸 때는 마지막 micro-step만 컨텍스트 밖에 둔다.

```python
# 02_count_allreduce.py, no_sync() 사용 경우
for micro in range(accum):
    last = micro == accum - 1
    ctx = contextlib.nullcontext() if last else model.no_sync()
    with ctx:
        model(x).pow(2).mean().div(accum).backward()
```

같은 스크립트의 두 번째 경우와, forward만 컨텍스트 밖에서 하고 backward만 `no_sync()` 안에 넣은 세 번째 경우의 출력이다.

```text
[no_sync() 사용] all-reduce 4회, 보낸 원소 16.8M
   s0m3: bucket 2개 [7347200, 1049600]
   s1m3: bucket 2개 [7347200, 1049600]
[forward만 no_sync 밖] all-reduce 16회, 보낸 원소 67.2M
   s0m0: bucket 2개 [7347200, 1049600]
   s0m1: bucket 2개 [7347200, 1049600]
   s0m2: bucket 2개 [7347200, 1049600]
   s0m3: bucket 2개 [7347200, 1049600]
   s1m0: bucket 2개 [7347200, 1049600]
   s1m1: bucket 2개 [7347200, 1049600]
   s1m2: bucket 2개 [7347200, 1049600]
   s1m3: bucket 2개 [7347200, 1049600]
```

`no_sync()`를 쓰면 각 step의 마지막 micro-step(`m3`)에서만 통신하고 보낸 원소는 4분의 1(16.8M)로 준다. 세 번째 경우는 `no_sync()`를 썼는데도 통신이 하나도 줄지 않았다. Reducer를 끌지 정하는 시점이 forward이기 때문이다. docstring도 forward를 컨텍스트 안에 넣지 않으면 gradient가 여전히 동기화된다고 경고한다. `out = model(x)`를 한 줄 위로 올리는 리팩터링만으로 `no_sync()`가 효과를 잃는다.

## 5. 결과가 같은지: accumulation 4 × 8 vs 배치 32

통신을 생략해도 최종 gradient가 같아야 한다. FP64 MLP(`64 → 128 → 10`)와 `CrossEntropyLoss`(기본 `reduction="mean"`)로 네 경우를 비교했다. 각 rank는 서로 다른 샘플 32개를 받는다. 기준은 단일 프로세스에서 두 rank의 데이터 64개를 한 배치로 넣은 gradient이다.

```python
# 03_equivalence.py 핵심 (import·프로세스 띄우기 생략)
# (A) rank당 배치 32를 한 번에
m = DDP(make_model())
loss_fn(m(X), Y).backward()

# (B) 4 x 8, no_sync + loss/4   /   (C) 같은 방식, loss를 나누지 않음
for key, div in [("B 4x8 no_sync, loss/4", 4), ("C 4x8 no_sync, 나누기 없음", 1)]:
    m = DDP(make_model())
    for i in range(4):
        xb, yb = X[i*8:(i+1)*8], Y[i*8:(i+1)*8]
        ctx = m.no_sync() if i < 3 else contextlib.nullcontext()
        with ctx:
            (loss_fn(m(xb), yb) / div).backward()

# (D) 4 x 8, no_sync 없이 매번 동기화 + loss/4
# (E) 기준: 단일 프로세스, 두 rank 데이터를 합친 배치 64
```

```text
A 배치 32 한 번                  |g|=0.740204  기준(배치64)과 최대차=2.08e-17  rank간 최대차=0.0e+00
B 4x8 no_sync, loss/4        |g|=0.740204  기준(배치64)과 최대차=2.08e-17  rank간 최대차=0.0e+00
C 4x8 no_sync, 나누기 없음        |g|=2.960817  기준(배치64)과 최대차=2.07e-01  rank간 최대차=0.0e+00
D 4x8 매번 동기화, loss/4         |g|=0.740204  기준(배치64)과 최대차=2.08e-17  rank간 최대차=0.0e+00
```

B와 D는 기준과 FP64 반올림 수준(2.08e-17)까지 같다. `no_sync()`를 쓰든 안 쓰든 결과는 같고 통신 횟수만 다르다. C는 rank 사이에는 일치하지만 gradient 크기가 4배이다(0.740204 × 4 = 2.960816, 출력은 반올림 차이로 2.960817).

이유는 식으로 보면 분명하다. Micro-batch $$k$$의 크기를 $$b$$, 손실을 샘플 평균 $$L_k = \frac{1}{b}\sum_{i \in k} \ell_i$$로 두면, $$K$$번 backward 한 뒤 `.grad`에는 합이 쌓인다.

$$
\sum_{k=1}^{K} \nabla L_k = \frac{1}{b}\sum_{i=1}^{Kb} \nabla \ell_i = K \cdot \nabla\left(\frac{1}{Kb}\sum_{i=1}^{Kb} \ell_i\right)
$$

배치 $$Kb$$ 한 번의 평균 손실 gradient보다 $$K$$배 크다. 그래서 각 micro-step 손실을 $$K$$로 나눈다. DDP의 all-reduce는 rank 평균을 내므로(gradient를 `world_size`로 나눈 뒤 합침) rank 축은 따로 나눌 필요가 없다. SGD에서 나누기를 빼면 학습률을 $$K$$배 올린 것과 같다. Adam은 크기 변화에 둔감해 겉으로 티가 덜 나지만, gradient clipping 임계값과 weight decay의 상대 크기가 함께 틀어진다.

$$K$$로 나누는 방식은 micro-batch 크기가 모두 같을 때만 정확하다. 마지막 micro-batch가 작거나(데이터 끝, `drop_last=False`) 토큰 수가 샘플마다 다른 언어 모델이면, 손실을 `reduction="sum"`으로 구한 뒤 accumulation 전체의 샘플(토큰) 수로 나눠야 배치 $$Kb$$와 같아진다. Rank마다 토큰 수가 다르면 전체 수는 all-reduce로 구한다.

## 6. 측정: no_sync 유무의 step 시간

`Linear(1024, 1024)` 8개 모델(FP32 gradient 33.6 MB), micro-batch 32, accumulation 4로 optimizer step 시간을 쟀다. CPU 텐서, 프로세스당 4스레드, Gloo 2프로세스이다. 측정은 다른 실험이 돌지 않는 상태에서 했다. 설정마다 워밍업 3 step(bucket 재구성 포함) 뒤, 세 설정을 4 step씩 번갈아 10라운드 돌려 설정당 step 40개를 모았다. Step마다 앞뒤에 `dist.barrier()`를 두고 `time.perf_counter()`로 쟀다. 세 번째 설정은 네 micro-step을 모두 `no_sync()` 안에서 돌려 all-reduce를 0회로 만든 기준이다. 학습용으로는 rank가 갈라지는 틀린 설정이지만 계산에만 드는 시간을 보려고 넣었다.

GPU 텐서로도 재려 했지만 Windows용 PyTorch 2.11에서 Gloo로 CUDA 텐서를 all-reduce하면 프로세스가 `0xC0000005`로 죽었다. 그래서 CPU 결과만 싣는다.

```python
# 04_bench.py 핵심 (import·프로세스 띄우기 생략)
def step(use_no_sync):
    for i in range(ACCUM):
        last = i == ACCUM - 1
        ctx = model.no_sync() if (use_no_sync and not last) else contextlib.nullcontext()
        with ctx:
            (model(x).pow(2).mean() / ACCUM).backward()
    opt.step(); opt.zero_grad(set_to_none=True)

def step_nocomm():   # 통신 없는 기준(학습 불가): 네 micro-step 모두 no_sync
    with model.no_sync():
        for i in range(ACCUM):
            (model(x).pow(2).mean() / ACCUM).backward()
    opt.step(); opt.zero_grad(set_to_none=True)
```

```text
sync     n=40  중앙값   950.1 ms  IQR  895.0~1030.2  최소  702.5  최대  1220.0
no_sync  n=40  중앙값   301.1 ms  IQR  260.6~ 318.1  최소  217.9  최대   392.6
nocomm   n=40  중앙값    74.7 ms  IQR   72.1~  78.0  최소   68.8  최대   123.7
```

| 설정 | step당 all-reduce | step 시간 중앙값 | IQR | 기준 대비 추가 시간 |
|---|---|---|---|---|
| 매 micro-step 동기화 | 4회 | 950.1 ms | 895.0~1030.2 ms | 875.4 ms |
| `no_sync()` | 1회 | **301.1 ms** | 260.6~318.1 ms | 226.4 ms |
| 통신 없음(기준, 학습 불가) | 0회 | 74.7 ms | 72.1~78.0 ms | 0 |

_step 40개의 중앙값과 사분위 범위. 추가 시간은 중앙값에서 기준 74.7 ms를 뺀 값이다._

![no_sync 유무 step 시간 분포](/assets/img/posts/pytorch-ddp-no-sync-accumulation/bench.webp)
_그림 2. no_sync()는 step 시간 중앙값을 950 ms에서 301 ms로 줄였다. 남은 차이는 마지막 micro-step의 all-reduce 1회이다. (출처: 직접 작성)_

`no_sync()`로 step 시간이 3.16배 줄었다(950.1 → 301.1 ms). 기준을 뺀 추가 시간은 875.4 ms와 226.4 ms이다. 그 비 3.87배는 all-reduce 횟수 비(4 : 1)와 거의 같다. 이 환경에서 기준에 더해진 시간은 all-reduce 횟수에 거의 비례했고, all-reduce 1회에 약 220 ms가 들었다. 이 크기면 backward와 겹쳐 숨는 부분은 거의 없다.

이 절대값을 클러스터 성능의 근거로 삼을 수는 없다. Windows의 Gloo는 TCP 루프백으로 통신하고, 1 MB 안팎을 넘는 메시지에서 시간이 급격히 늘어난다([집합 통신 정리]({% post_url 2025-05-21-distributed-collective-communication %})의 측정). GPU 사이 대역폭이 높은 NCCL 환경에서는 통신 상당 부분이 backward 뒤에 숨으므로 이득이 이보다 작다. 노드 사이 이더넷처럼 통신이 계산보다 느린 환경에서는 이 실험과 같은 방향으로 이득이 커진다. 글쓴이의 어림으로는 이득이 "(accumulation 횟수 $$K$$ − 1) × backward와 겹치지 못한 all-reduce 시간"에 가깝다. NCCL 환경에서는 실측하지 못했다.

## 7. FSDP에서는

FSDP는 gradient를 reduce-scatter로 나눠 갖는다. 그래서 통신을 건너뛰는 일이 메모리와 엮인다. FSDP1(`FullyShardedDataParallel`)은 DDP와 같은 이름의 `no_sync()`를 제공한다. 그 안에서는 sharding하지 않은 전체 크기 gradient를 rank마다 쌓아 두므로 메모리가 늘어난다. FSDP2(`fully_shard`)는 모듈 메서드 `set_requires_gradient_sync(False)`를 쓴다. PyTorch 2.11 소스(`torch/distributed/fsdp/_fully_shard/_fully_shard.py`)에서 이 메서드는 각 FSDP 파라미터 그룹의 `reduce_grads`·`all_reduce_grads` 플래그를 끈다. Docstring에는 FSDP1 `no_sync`와 같은 기능이라고 적혀 있다. 플래그가 꺼진 그룹은 `post_backward`(`_fsdp_param_group.py`)에서 reduce-scatter를 건너뛰고 sharding하지 않은 gradient를 그대로 쌓아 둔다(`to_accumulated_grad_if_needed`). 통신을 아끼는 대가로 메모리를 쓰는 구조는 FSDP1과 같다.

```python
# FSDP2에서의 accumulation (개념 코드)
for i, batch in enumerate(micro_batches):
    model.set_requires_gradient_sync(i == len(micro_batches) - 1)
    (loss_fn(model(batch)) / len(micro_batches)).backward()
optimizer.step()
```

DDP는 `no_sync()`의 플래그를 forward 때 읽지만 FSDP2는 backward 끝의 reduce-scatter에서 플래그를 읽는다. 언제 꺼야 하는지가 서로 다르다. 메모리와 통신 중 무엇을 아낄지, reshard 정책과는 어떤 관계인지는 [FSDP2 글]({% post_url 2025-11-19-pytorch-fsdp2 %})에서 다룬다.

## 8. 함정과 체크리스트

| 증상·상황 | 원인 | 대응 |
|---|---|---|
| 두 번째 iteration에서 `Expected to have finished reduction` | 첫 iteration에 gradient를 받지 않은 파라미터가 있음 | `TORCH_DISTRIBUTED_DEBUG=INFO`로 이름 확인 |
| 오류는 없는데 rank 간 모델이 다름 | 첫 iteration의 bucket이 차지 않아 all-reduce가 안 돎(1장) | 첫 step 뒤 rank 간 파라미터 checksum 비교 |
| 쓰지 않는 층이 고정되어 있음 | 예: 학습에 안 쓰는 head, 추론 전용 모듈 | 모델에서 빼거나 `requires_grad_(False)`로 DDP 대상에서 제외, 안 되면 `static_graph=True` |
| iteration마다 쓰는 파라미터가 바뀜 | stochastic depth, MoE, 조건부 분기 | `find_unused_parameters=True`(순회 비용 감수) |
| 보조 출력이 loss에 안 들어감 | forward 반환값 중 일부만 loss에 씀 | 반환값에서 빼거나 `0 * aux.sum()`을 loss에 더함 |
| accumulation인데 step이 느림 | micro-step마다 all-reduce | 마지막 micro-step 밖의 forward·backward를 `no_sync()` 안에 |
| `no_sync()`를 썼는데 통신이 그대로 | forward가 컨텍스트 밖 | forward와 backward를 함께 넣음 |
| accumulation 후 학습이 불안정 | loss를 $$K$$로 나누지 않음 | micro-step loss를 $$K$$로 나누거나 sum 후 전체 샘플 수로 나눔 |

`requires_grad_(False)`로 제외하는 방법은 DDP 생성 전에 해야 한다. DDP는 생성 시점에 `requires_grad=True`인 파라미터만 bucket에 넣는다. `0 * aux.sum()` 우회는 계산 그래프에 파라미터를 걸어 gradient 0을 받게 하는 방법이다. 통신량은 그대로이다. 이유를 주석으로 남겨야 나중에 지워지지 않는다.

`no_sync()` 안에서 gradient를 쌓는 동안 각 rank의 `.grad`는 서로 다르다. 이 구간에서 `clip_grad_norm_`을 부르면 rank마다 다른 norm으로 자르게 된다. Clipping과 gradient 기반 로깅은 마지막 backward(동기화) 뒤, `optimizer.step()` 직전에 한다.

## 9. 정리

- DDP Reducer는 backward 한 번에 모든 파라미터의 gradient가 준비된다고 가정한다. 쓰지 않는 파라미터가 있으면 bucket이 차지 않아 그 iteration의 all-reduce가 빠지고, 다음 forward에서야 오류가 난다.
- `find_unused_parameters=True`는 매 iteration forward 출력에서 autograd 그래프를 훑어 안 쓴 파라미터를 미리 ready로 표시한다. 쓰는 집합이 고정이면 `static_graph=True`가 첫 iteration에 한 번만 배우고 순회를 생략한다.
- Gradient accumulation을 그냥 하면 micro-step마다 bucket 전체를 all-reduce한다. `no_sync()`는 forward 시점에 Reducer를 끄는 플래그이고, forward·backward를 모두 컨텍스트 안에 넣어야 효과가 있다.
- `no_sync()` 유무는 결과를 바꾸지 않는다. 결과는 loss를 $$K$$로 나누었는지에 따라 달라진다.

다음 글은 BatchNorm 통계를 rank 사이에서 맞추는 [SyncBatchNorm]({% post_url 2025-08-17-pytorch-syncbatchnorm %})이다. FSDP2의 `set_requires_gradient_sync`는 [FSDP2 글]({% post_url 2025-11-19-pytorch-fsdp2 %})에서 이어진다.

## 참고 자료

- PyTorch 문서, DistributedDataParallel: <https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html>
- PyTorch 문서, Distributed Data Parallel 노트(내부 동작): <https://docs.pytorch.org/docs/stable/notes/ddp.html>
- PyTorch 문서, DDP Communication Hooks: <https://docs.pytorch.org/docs/stable/ddp_comm_hooks.html>
- PyTorch 문서, FSDP2 `fully_shard`: <https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html>
- PyTorch 소스, `torch/nn/parallel/distributed.py`(`no_sync`, `_pre_forward`, `_post_forward`, `_ddp_init_helper`): <https://github.com/pytorch/pytorch/blob/main/torch/nn/parallel/distributed.py>
- PyTorch 소스, `torch/csrc/distributed/c10d/reducer.cpp`(`prepare_for_backward`, `ensure_prior_reduction_finished`): <https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/reducer.cpp>
- PyTorch 소스, `torch/distributed/fsdp/_fully_shard/_fully_shard.py`(`set_requires_gradient_sync`): <https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fully_shard.py>
- Li et al., "PyTorch Distributed: Experiences on Accelerating Data Parallel Training", VLDB 2020: <https://arxiv.org/abs/2006.15704>
