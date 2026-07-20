---
title: "[Distributed] DistributedDataParallel(DDP) 동작 원리: bucket과 all-reduce 겹치기"
date: 2025-05-26 21:04:00 +0900
last_modified_at: 2026-04-18 13:30:00 +0900
categories: [PyTorch, Distributed]
tags: [pytorch, distributed, ddp, all-reduce, gradient-bucketing, comm-hook, powersgd, gloo]
description: "DDP가 생성 시 파라미터를 broadcast하고, gradient를 역순 bucket에 묶어 backward 도중 all-reduce를 시작하는 과정을 PyTorch 2.11 소스(distributed.py, reducer.cpp)와 Gloo 2프로세스 실험으로 확인한다. 첫 iteration의 bucket 재구성, gradient_as_bucket_view, static_graph, comm hook, bucket 크기별 step 시간을 다룬다."
math: true
---

> - **먼저 읽을 글**: [집합 통신 정리]({% post_url 2025-05-21-distributed-collective-communication %}), [autograd 그래프 내부]({% post_url 2025-04-22-pytorch-autograd-graph-internals %})
> - **다루는 API**: `DistributedDataParallel`(`bucket_cap_mb`, `gradient_as_bucket_view`, `static_graph`, `find_unused_parameters`), `register_comm_hook`, `default_hooks.fp16_compress_hook`, `powerSGD_hook`
{: .prompt-tip }

> DDP 문서는 "backward 중에 gradient all-reduce를 계산과 겹친다"고 적는다. 그런데 all-reduce는 모든 rank의 gradient가 준비되어야 할 수 있는 연산이다. backward가 아직 끝나지 않았는데 무엇을 먼저 보낼 수 있는가. `bucket_cap_mb`를 25에서 100으로 키우면 왜 느려지는가. 같은 25를 직접 적었을 뿐인데 bucket 구성이 기본값과 달라지는 이유는 무엇인가. 소스를 읽고, backward 안에서 all-reduce가 시작되는 시각을 직접 찍어 본다.

[DataParallel 글]({% post_url 2025-05-17-pytorch-dataparallel-internals %})은 프로세스 하나가 스레드로 GPU 여러 장을 돌리는 구조의 한계를 다뤘다. [집합 통신 글]({% post_url 2025-05-21-distributed-collective-communication %})은 all-reduce가 무엇이고 Ring 알고리즘이 어떻게 동작하는지를 다뤘다. 이 글은 그 둘을 잇는다. DistributedDataParallel(DDP)은 GPU마다 프로세스를 하나 띄우고 backward에서 나온 gradient를 all-reduce로 평균 낸다. DDP가 그 all-reduce를 언제, 어떤 단위로, 어떤 순서로 부르는지를 PyTorch 2.11 소스에서 찾고 실험으로 확인한다.

실험 환경은 Windows이고 GPU가 1장이다. NCCL을 쓸 수 없어서 실험은 Gloo 백엔드와 CPU 텐서, 프로세스 2개로 돌렸다. Gloo로 CUDA 텐서를 all-reduce하면 이 환경에서는 프로세스가 죽었다(7장). DDP의 bucket·hook·순서 논리는 백엔드와 장치에 상관없이 같은 C++ `Reducer`가 처리하므로 원리 확인에는 충분하다. 실제 클러스터 규모의 수치는 DDP 논문에서 인용한다.

## 1. DDP 한 step의 구조

DDP의 한 step은 다음 순서로 흘러간다.

1. 생성자: rank 0의 파라미터와 buffer를 모든 rank에 broadcast한다. 모든 replica가 같은 값에서 출발한다.
2. forward: 각 rank가 자기 데이터로 자기 replica의 forward를 계산한다. 통신은 없다(`broadcast_buffers=True`이면 BatchNorm 통계 같은 buffer만 rank 0에서 다시 받는다).
3. backward: gradient가 파라미터마다 준비될 때 autograd hook이 불린다. DDP는 이 gradient를 bucket에 모으고, bucket이 차면 그 bucket의 all-reduce를 비동기로 시작한다.
4. backward 끝: 모든 bucket의 all-reduce가 끝나기를 기다린 뒤 평균 gradient를 `.grad`에 써 넣는다. `loss.backward()`는 이때 반환한다.
5. `optimizer.step()`: 모든 rank가 같은 gradient로 같은 갱신을 한다. 파라미터는 계속 같은 값을 유지한다.

DDP는 파라미터를 매 step 맞추지 않는다. 처음에 한 번 맞춘 뒤 같은 gradient로 같은 갱신을 하게 해서 같은 값을 유지한다. 그래서 통신 대상은 gradient뿐이다.

1단계와 5단계를 확인했다. rank마다 다른 seed로 8층 MLP(1024×1024 `Linear` 8개)를 만들고 DDP로 감쌌다. 이 글의 실험은 모두 `torch.multiprocessing.spawn`으로 프로세스 2개를 띄우고 `init_process_group("gloo", init_method="tcp://127.0.0.1:포트")`로 묶는다.

```python
# e1_structure.py (공통 준비 common.py import 줄임)
def run(rank, world):
    setup(rank, world, 29641)
    m = make_mlp(n_layers=8, seed=rank)          # rank마다 다른 seed로 초기화
    w0 = m[0].weight[0, :3].tolist()
    ddp = DDP(m)                                  # 생성자에서 rank 0 값을 broadcast
    w1 = ddp.module[0].weight[0, :3].tolist()
    print(f"rank{rank} 생성 전 {[round(v,4) for v in w0]} -> 생성 후 {[round(v,4) for v in w1]}", flush=True)
    ...
    torch.manual_seed(100 + rank)                 # rank마다 다른 입력
    for it in range(3):
        ddp(torch.randn(32, 1024)).sum().backward()
        ...
    g = ddp.module[0].weight.grad.clone()         # 모든 rank의 grad가 같은지 확인
    gs = [torch.empty_like(g) for _ in range(world)]
    dist.all_gather(gs, g)
    if rank == 0:
        print("rank 간 grad 최대 차이:", (gs[0] - gs[1]).abs().max().item())
```

```text
rank0 생성 전 [-0.0002, 0.0168, -0.0257] -> 생성 후 [-0.0002, 0.0168, -0.0257]
rank1 생성 전 [0.0161, -0.0138, -0.0061] -> 생성 후 [-0.0002, 0.0168, -0.0257]
파라미터 8,396,800개 = 32.0 MiB (fp32), 텐서 16개
...
rank 간 grad 최대 차이: 0.0
```

rank 1의 가중치가 생성자를 지나며 rank 0의 값으로 바뀌었다. 입력이 rank마다 달라도 backward 뒤 `.grad`는 두 rank에서 비트 단위로 같다.

생성자의 broadcast는 `torch/nn/parallel/distributed.py`의 `__init__`이 부르는 `_sync_module_states`(`torch/distributed/utils.py`)가 한다. 이 함수는 파라미터와 buffer를 `dist._broadcast_coalesced`로 묶어 보낸다. 묶음 크기는 `self.broadcast_bucket_size = 250 * 1024 * 1024`, 즉 250 MiB이다. gradient용 bucket(기본 25 MiB)과는 다른 값이다.

## 2. Reducer와 bucket

backward 쪽 일은 C++ 클래스 `Reducer`(`torch/csrc/distributed/c10d/reducer.cpp`)가 맡는다. Python 쪽 `DistributedDataParallel._ddp_init_helper`가 파라미터를 bucket으로 나눈 뒤 `dist.Reducer(...)`를 만든다.

### 2.1 왜 bucket인가

gradient 텐서마다 all-reduce를 따로 부르면 호출 횟수만큼 고정 지연이 붙는다. 작은 텐서가 많은 모델에서는 이 지연이 대역폭보다 먼저 병목이 된다. 반대로 모든 gradient를 하나로 합쳐 한 번에 보내면 backward가 끝나야 통신을 시작할 수 있다. DDP는 그 중간을 택한다. 파라미터 여러 개의 gradient를 연속된 1차원 버퍼 하나(bucket)에 모으고 bucket 단위로 all-reduce를 부른다.

DDP 논문(Li et al., VLDB 2020) 3.2.2절은 이 선택의 근거로 마이크로벤치마크를 든다. 같은 총량을 보낼 때 텐서 하나당 크기가 클수록 all-reduce가 빨라지며, Gloo는 "around 500K parameters per input tensor"에서 최고 속도에 닿는다고 적는다.

### 2.2 bucket 배정 규칙

bucket 배정 함수는 `reducer.cpp`의 `compute_bucket_assignment_by_size`이다. 핵심 부분은 다음과 같다(PyTorch v2.11.0 소스, 로그·sparse 처리 줄임).

```cpp
// reducer.cpp: compute_bucket_assignment_by_size (발췌)
auto key = BucketKey(tensor.scalar_type(), tensor.device());
auto& bucket = buckets[key];
bucket.indices.push_back(tensor_index);
bucket.size += tensor.numel() * tensor.element_size();
...
if (bucket.size >= bucket_size_limit) {
  result.emplace_back(std::move(bucket.indices), bucket.size_limit);
  bucket = BucketAccumulator();
  auto next = bucket_size_limit_iterator + 1;
  if (next != bucket_size_limits.end()) {
    bucket_size_limit_iterator = next;
  }
}
```

규칙은 세 가지이다.

- 같은 dtype·같은 장치의 텐서끼리만 한 bucket에 들어간다(`BucketKey`).
- 텐서를 하나씩 넣다가 누적 크기가 상한 이상이 되면 bucket을 닫는다. 상한을 넘는 텐서도 쪼개지 않으므로 bucket은 상한보다 클 수 있다.
- 상한은 목록(`bucket_size_limits`)이다. 첫 bucket은 목록의 첫 값을, 그다음부터는 다음 값을 쓴다. 기본 목록은 `[1 MiB, 25 MiB]`이다(`kDefaultFirstBucketBytes = 1024 * 1024`, `reducer.hpp`).

생성 시 DDP는 `model.parameters()` 순서로 bucket을 나눈 뒤, bucket 목록을 뒤집어 `Reducer`에 넘긴다(`list(reversed(bucket_indices))`). `_ddp_init_helper`의 주석은 "reverse list of buckets because we want to approximate the order in which their gradients are produced"라고 이유를 적는다. backward는 대체로 forward의 반대 순서로 gradient를 만든다. 그래서 마지막 층의 gradient가 가장 먼저 나오고 그 층이 들어 있는 bucket이 가장 먼저 찬다.

첫 bucket만 1 MiB로 작게 잡는 이유도 `Reducer` 생성 부분의 주석에 있다. 주석은 "parameters that are defined first"의 gradient가 큰 bucket으로 넘쳐 들어가 "adding unnecessary latency after gradient computation finishes"하는 일을 막으려고 작은 bucket 하나를 허용한다고 적는다. "Experiments showed 1MB is a reasonable value"라는 말도 덧붙인다. 생성 시 배정은 `model.parameters()` 순서로 크기를 세므로 이 작은 bucket에는 먼저 정의된 층이 들어간다. 목록을 뒤집은 뒤에는 이 bucket이 마지막에 all-reduce된다. 재구성(2.4절) 뒤에는 실제 gradient 도착 순서로 세므로, 1 MiB 상한은 backward에서 가장 먼저 나오는 층의 bucket에 적용된다. 그림 1의 기본값 구성에서 L15만 담은 bucket 0이 여기에 해당한다. 이때 L0만 담은 마지막 bucket은 상한 때문에 생긴 것이 아니라 7개 층씩 묶고 남은 층을 담은 것이다.

### 2.3 `bucket_cap_mb=25`를 직접 적으면 기본값과 다르다

생성자는 `bucket_cap_mb`가 `None`인지 아닌지를 따로 기억한다.

```python
# torch/nn/parallel/distributed.py (PyTorch 2.11, __init__ 발췌)
if bucket_cap_mb is None:
    # default case (bucket cap is 25 MiB)
    bucket_cap_mb = 25
    self.bucket_bytes_cap_default = True
else:
    self.bucket_bytes_cap_default = False
```

`Reducer`에 넘기는 첫 bucket 상한은 `dist._DEFAULT_FIRST_BUCKET_BYTES if self.bucket_bytes_cap_default else self.bucket_bytes_cap`이다. 즉 `bucket_cap_mb=25`를 명시하면 첫 bucket도 25 MiB 상한을 쓴다. 문서 기본값과 같은 숫자를 적었는데 bucket 구성이 달라진다.

16층 MLP(1024×1024 `Linear` 16개, 파라미터 텐서 32개, fp32 64.1 MiB)로 두 경우의 bucket을 찍었다. 한 층의 weight와 bias는 합쳐 약 4 MiB이다. 재구성(2.4절) 뒤 기본값에서는 L15 하나(4 MiB)가 1 MiB 상한을 바로 넘어 첫 bucket이 되고, 다음 bucket은 7개 층(28 MiB)에서 25 MiB를 넘어 닫힌다. 명시한 25에서는 첫 bucket부터 7개 층을 담는다. 3장의 측정 출력이 이 구성을 그대로 보여 준다.

![16층 MLP의 bucket 배정](/assets/img/posts/pytorch-ddp-internals/bucket-assignment.webp)
_그림 1. 16층 MLP의 파라미터를 역순으로 bucket에 묶은 결과이다. 위는 기본값(`bucket_cap_mb=None`), 아래는 `bucket_cap_mb=25`를 명시한 경우이다. 실험 출력(3장)의 bucket 크기에 맞춰 그렸다. (출처: 직접 작성)_

### 2.4 첫 iteration은 bucket을 나누지 않는다

PyTorch 2.11의 `_ddp_init_helper`에는 버전마다 바뀐 부분이 하나 있다.

```python
# torch/nn/parallel/distributed.py: _ddp_init_helper (PyTorch 2.11 발췌)
if static_graph is True or self.find_unused_parameters is False:
    bucket_size_limits = [sys.maxsize]
else:
    if self.bucket_bytes_cap_default:
        bucket_size_limits = [dist._DEFAULT_FIRST_BUCKET_BYTES, self.bucket_bytes_cap]
    else:
        bucket_size_limits = [self.bucket_bytes_cap]
```

`find_unused_parameters=False`(기본값)이거나 `static_graph=True`이면 생성 시점의 상한은 `sys.maxsize`이다. 모든 gradient가 bucket 하나에 들어간다. 주석은 이유를 이렇게 적는다. `model.parameters()` 순서는 실제 backward 순서와 다를 수 있다. 순서를 모른 채 bucket을 나누면 어떤 rank가 다른 집합 통신과 순서가 엇갈린 all-reduce를 넣을 수 있다. 그래서 첫 iteration은 bucket을 나누지 않는다.

대신 첫 backward 동안 `Reducer::autograd_hook`이 gradient가 실제로 도착한 순서를 `rebuilt_params_`에 기록한다(`push_rebuilt_params`). 두 번째 forward의 `_pre_forward`가 `self.reducer._rebuild_buckets()`를 부르면, `Reducer::rebuild_buckets`가 그 도착 순서와 `[첫 bucket 상한, bucket_bytes_cap]`으로 bucket을 다시 만든다. 이 재구성은 학습 전체에서 한 번만 일어난다. `find_unused_parameters=True`이면 재구성하지 않고 생성 시 배정(1 MiB·25 MiB 상한)을 그대로 쓴다.

1장의 `e1_structure.py`가 iteration마다 `ddp._get_ddp_logging_data()`를 출력한 부분이다(8층 MLP, 기본값).

```text
iter 0: bucket_sizes=33587200 rebuilt=- idx=- has_rebuilt=-
iter 1: bucket_sizes=33587200 rebuilt=- idx=- has_rebuilt=0
iter 2: bucket_sizes=33587200 rebuilt=4198400, 29388800 idx=15 14, 13 12 11 10 9 8 7 6 5 4 3 2 1 0 has_rebuilt=1
```

생성 시 bucket은 33,587,200바이트(32.0 MiB) 하나이다. 재구성 뒤에는 4,198,400바이트(L7의 weight·bias, 파라미터 번호 15·14)와 29,388,800바이트(나머지 7개 층) 두 개가 된다. 번호는 `model.parameters()` 순서이고, 역순으로 묶인 것이 보인다. 재구성 결과가 iter 1이 아니라 iter 2에 보이는 것은 기록 시점 때문이다. `_pre_forward`는 `self.logger.set_runtime_stats_and_log()`를 먼저 부르고 `_rebuild_buckets()`를 그 뒤에 부른다. 그래서 iter 1의 기록에는 재구성 전 상태가 남는다.

## 3. backward 안에서 all-reduce가 시작되는 과정

### 3.1 소스: autograd hook → bucket 준비 → 순서대로 시작

`Reducer` 생성자는 파라미터마다 gradient 누적 노드(`AccumulateGrad`)에 post hook을 건다.

```cpp
// reducer.cpp: Reducer::Reducer (발췌)
auto grad_accumulator = torch::autograd::impl::grad_accumulator(variable);
hooks_.emplace_back(
    grad_accumulator->add_post_hook(std::make_unique<LambdaPostHook>(
        [this, variable_index](const variable_list& outputs, const variable_list&) {
          this->autograd_hook(variable_index);
          return outputs;
        }, ...)),
    grad_accumulator);
```

[autograd 그래프 글]({% post_url 2025-04-22-pytorch-autograd-graph-internals %})에서 본 것처럼 leaf 텐서의 gradient는 `AccumulateGrad` 노드가 `.grad`에 쓴다. 이 노드가 끝나면 DDP의 hook이 불린다. 이후 흐름은 다음과 같다.

1. `autograd_hook(index)` → `mark_variable_ready(index)`
2. `mark_variable_ready_dense`: 이 파라미터의 gradient를 bucket 버퍼의 해당 위치(`bucket_view`)로 복사한다. comm hook이 없으면 복사하면서 `1/world_size`를 곱한다(`at::mul_out(bucket_view, grad, wrapped)`). 평균을 내는 나눗셈이 all-reduce 전에 일어난다.
3. `--bucket.pending == 0`이면, 즉 bucket의 마지막 gradient이면 `mark_bucket_ready(bucket_index)`를 부른다.
4. `mark_bucket_ready`는 bucket을 번호 순서대로만 시작한다.

```cpp
// reducer.cpp: Reducer::mark_bucket_ready (v2.11.0)
// Buckets are reduced in sequence. Ignore this bucket if
// it's not its turn to be reduced.
if (bucket_index > next_bucket_) {
  return;
}
for (; next_bucket_ < buckets_.size() && buckets_[next_bucket_].pending == 0;
     next_bucket_++) {
  ...
  auto& bucket = buckets_[next_bucket_];
  if (!should_skip_all_reduce_bucket(bucket)) {
    all_reduce_bucket(bucket);
    num_buckets_reduced_++;
  }
}
```

bucket 2가 bucket 1보다 먼저 차도 bucket 1이 시작될 때까지 기다린다. 모든 rank가 같은 순서로 all-reduce를 불러야 집합 통신이 엇갈리지 않기 때문이다. `all_reduce_bucket`은 `run_comm_hook`을 부른다. hook이 없으면 기본 `_AllReduceBySumCommHook`이 `allreduce`를 비동기로 시작해 future를 `bucket.future_work`에 넣는다. 반환을 기다리지 않으므로 autograd 엔진은 바로 다음 층의 backward를 계산한다.

5. 마지막 bucket까지 시작하면(`next_bucket_ == buckets_.size()`) autograd 엔진에 콜백을 넣는다(`queue_callback`). 이 콜백은 backward 그래프 전체가 끝난 뒤 불리는 `finalize_backward`이다. 여기서 bucket마다 `bucket.future_work->wait()`로 통신이 끝나기를 기다리고, 결과를 `.grad`에 반영한다. `loss.backward()`가 이 대기까지 포함한다.

### 3.2 실험: all-reduce 시작 시각 찍기

all-reduce가 정말 backward 도중에 시작되는지 보려고 시각을 찍었다. comm hook(5장)을 하나 걸어 bucket마다 all-reduce 시작·완료 시각을 기록하고, 파라미터마다 `register_hook`으로 gradient가 나온 시각을 기록했다. hook이 하는 일은 기본 hook과 같다(`1/world_size` 곱하기와 all-reduce).

```python
# e2_timeline.py (import 줄임)
T0 = [0.0]
def now_ms(): return (time.perf_counter() - T0[0]) * 1e3

def timing_allreduce_hook(log, bucket):
    # default_hooks.allreduce_hook과 같은 일(나누기 + all_reduce)에 시각 기록만 더함
    buf = bucket.buffer()
    idx, t_start = bucket.index(), now_ms()
    buf.div_(dist.get_world_size())
    fut = dist.all_reduce(buf, async_op=True).get_future()
    def done(f):
        log.append(dict(bucket=idx, start=t_start, end=now_ms(), mb=buf.numel()*4/2**20))
        return f.value()[0]
    return fut.then(done)

def run(rank, world, cap_mb, tag):
    setup(rank, world, 29651)               # torch.set_num_threads(4), Gloo 2프로세스
    m = make_mlp(16, 1024)
    params = list(m.parameters())
    ddp = DDP(m, bucket_cap_mb=cap_mb)
    log, ready = [], {}
    ddp.register_comm_hook(log, timing_allreduce_hook)
    for i, p in enumerate(params):
        p.register_hook(lambda g, i=i: ready.__setitem__(i, now_ms()))
    torch.manual_seed(rank)
    x = torch.randn(256, 1024)
    for it in range(8):
        log.clear(); ready.clear()
        loss = ddp(x).square().mean()
        T0[0] = time.perf_counter()
        loss.backward()
        t_bwd = now_ms()
        ...  # iter 0과 7의 기록을 출력
```

`bucket_cap_mb=None`(기본값)으로 돌린 rank 0의 출력이다. 시각은 `loss.backward()` 호출 시점을 0으로 잡은 ms이다.

```text
[iter 0] bucket 1개, 마지막 grad 준비 207.9 ms, backward 반환 826.9 ms
  bucket 0:  64.1 MiB  all-reduce  208.3 →  808.1 ms
[iter 7] bucket 4개, 마지막 grad 준비 193.5 ms, backward 반환 524.0 ms
  bucket 0:   4.0 MiB  all-reduce   10.6 →   22.5 ms
  bucket 1:  28.0 MiB  all-reduce   90.4 →  405.2 ms
  bucket 2:  28.0 MiB  all-reduce  182.5 →  514.6 ms
  bucket 3:   4.0 MiB  all-reduce  194.3 →  484.3 ms
```

`bucket_cap_mb=25`를 명시한 실행이다.

```text
[iter 0] bucket 1개, 마지막 grad 준비 232.7 ms, backward 반환 921.3 ms
  bucket 0:  64.1 MiB  all-reduce  235.1 →  901.9 ms
[iter 7] bucket 3개, 마지막 grad 준비 219.7 ms, backward 반환 568.5 ms
  bucket 0:  28.0 MiB  all-reduce   90.4 →  401.6 ms
  bucket 1:  28.0 MiB  all-reduce  197.1 →  557.6 ms
  bucket 2:   8.0 MiB  all-reduce  221.0 →  529.1 ms
```

두 출력에서 볼 점은 네 가지이다.

- iter 0은 bucket이 하나이다(2.4절). all-reduce는 마지막 gradient가 나온 뒤(207.9 ms → 208.3 ms)에야 시작한다. 계산과 통신이 전혀 겹치지 않는다.
- iter 7은 bucket이 4개로 재구성되었다. 4 MiB짜리 bucket 0은 backward 시작 10.6 ms 만에 all-reduce를 시작한다. bucket 1·2도 backward 계산이 끝나기(193.5 ms) 전에 시작했다. backward 반환 시각은 826.9 ms에서 524.0 ms로 줄었다.
- bucket 구성은 그림 1과 같다. 기본값은 4·28·28·4 MiB, 명시한 25는 28·28·8 MiB이다.
- 통신이 계산보다 길다. 64 MiB를 한 번 all-reduce하는 데 약 0.6초가 걸린다(iter 0). 계산은 약 0.2초이다. 그래서 겹쳐도 backward 시간은 통신 시간 아래로 내려가지 않는다. 이 환경의 Gloo TCP 루프백이 느린 탓이다(6장).

![backward 타임라인](/assets/img/posts/pytorch-ddp-internals/overlap-timeline.webp)
_그림 2. rank 0의 backward 타임라인이다. 검은 점은 파라미터 gradient가 나온 시각, 색 막대는 bucket별 all-reduce 시작부터 완료 콜백까지이다. 위는 bucket 1개인 iter 0, 아래는 재구성 뒤 iter 7이다. (출처: 직접 작성)_

그림 2 아래쪽에서 bucket 3이 bucket 2보다 먼저 끝난다. 시작은 번호 순서를 지키지만 완료 순서는 백엔드가 정한다. Gloo 프로세스 그룹은 작업 스레드를 여러 개 두고 여러 집합 통신을 동시에 진행한다. 기본 스레드 수를 확인했다.

```python
import torch.distributed as d
o = d.ProcessGroupGloo._Options(); print('threads', o._threads)
```

```text
threads 2
```

### 3.3 profiler로 다시 확인

hook으로 찍은 시각은 hook 코드가 불린 시각이다. 백엔드가 실제로 통신을 시작한 시각을 `torch.profiler`로 따로 확인했다. bucket 재구성이 끝난 뒤(3 iteration 뒤) 한 step을 프로파일링하고, rank 0에서 `gloo:all_reduce` 이벤트와 `AddmmBackward0`(Linear의 backward) 이벤트의 시작 시각을 시간 순서로 출력했다.

```python
# e7_profiler.py (import 줄임)
with profile(activities=[ProfilerActivity.CPU], acc_events=True) as prof:
    loss = ddp(x).square().mean()
    with record_function("## backward ##"):
        loss.backward()
if rank == 0:
    evs = prof.events()
    bwd = [e for e in evs if e.name == "## backward ##"][0]
    t0 = bwd.time_range.start
    keep = [e for e in evs if "all_reduce" in e.name or e.name.startswith("autograd::engine::evaluate_function: AddmmBackward0")]
    keep.sort(key=lambda e: e.time_range.start)
    ...  # 시작 시각, 이름, 스레드 번호 출력
```

```text
backward 구간: 0.0 ~ 465.8 ms
      0.9 ms  AddmmBackward0  (thread 1)
     50.0 ms  AddmmBackward0  (thread 1)
     50.2 ms  gloo:all_reduce  (thread 2)
     59.8 ms  AddmmBackward0  (thread 1)
     66.3 ms  AddmmBackward0  (thread 1)
     77.7 ms  AddmmBackward0  (thread 1)
     84.6 ms  AddmmBackward0  (thread 1)
     91.6 ms  AddmmBackward0  (thread 1)
     98.8 ms  AddmmBackward0  (thread 1)
    106.3 ms  AddmmBackward0  (thread 1)
    106.5 ms  gloo:all_reduce  (thread 3)
    117.1 ms  AddmmBackward0  (thread 1)
    125.7 ms  AddmmBackward0  (thread 1)
    136.9 ms  AddmmBackward0  (thread 1)
    146.1 ms  AddmmBackward0  (thread 1)
    154.2 ms  AddmmBackward0  (thread 1)
    172.2 ms  AddmmBackward0  (thread 1)
    182.9 ms  gloo:all_reduce  (thread 2)
    183.1 ms  AddmmBackward0  (thread 1)
    301.7 ms  gloo:all_reduce  (thread 3)
```

`AddmmBackward0` 16개는 autograd 스레드(thread 1)에서 차례로 돈다. `gloo:all_reduce` 4개는 Gloo 작업 스레드(thread 2·3)에서 돈다. 첫 all-reduce는 두 번째 층의 backward와 거의 같은 시각(50.0 ms, 50.2 ms)에 시작한다. 마지막 층(L15)의 gradient가 나오자마자 bucket 0이 시작된 것이다. 이후 bucket 1(106.5 ms)과 bucket 2(182.9 ms)도 backward 계산 도중에 시작한다.

마지막 all-reduce는 301.7 ms에 시작한다. bucket 3(L0, 4 MiB)은 마지막 `AddmmBackward0`(183.1 ms) 직후에 준비되었을 것이다. 그런데 Gloo 작업 스레드 2개가 모두 bucket 1·2를 처리하고 있어서 앞 작업 하나가 끝날 때까지 약 0.1초를 기다렸다. thread 3이 106.5 ms에 시작한 bucket 1을 끝낸 뒤에야 301.7 ms에 다음 작업을 잡은 순서를 보고 이렇게 해석했다. 이 해석대로라면 bucket 수와 백엔드 스레드 수가 맞물려 지연이 생길 수 있다.

## 4. bucket과 그래프에 관한 옵션

### 4.1 `gradient_as_bucket_view`: gradient 메모리 한 벌 줄이기

3.1절의 `mark_variable_ready_dense`는 `.grad`를 bucket 버퍼로 복사한다. 그러면 `.grad` 한 벌과 bucket 버퍼 한 벌, 즉 gradient 크기의 메모리가 두 벌 생긴다. `gradient_as_bucket_view=True`이면 복사한 뒤 `grad = bucket_view`로 `.grad`가 bucket 버퍼의 view를 가리키게 바꾼다(소스의 `if (gradient_as_bucket_view_) { grad = bucket_view; ...}`). 다음 iteration부터는 `grad.is_alias_of(bucket_view)`가 참이라 복사 없이 버퍼 안에서 바로 나눗셈만 한다.

`.grad`의 storage 주소와 bucket 버퍼 주소를 비교해 확인했다. comm hook으로 bucket 버퍼의 storage 주소를 기록하고, 3 step 뒤 `.grad`의 storage와 비교했다.

```python
# e5_bucket_view.py (import 줄임)
def run(rank, world, as_view):
    setup(rank, world, 29721)
    ddp = DDP(make_mlp(16, 1024), gradient_as_bucket_view=as_view)
    bufs = {}
    def spy_hook(state, bucket):            # 기본 all-reduce hook을 부르면서 bucket 버퍼 주소만 기록
        b = bucket.buffer(); bufs[bucket.index()] = (b.untyped_storage().data_ptr(), b.untyped_storage().nbytes())
        return D.allreduce_hook(state, bucket)
    ddp.register_comm_hook(None, spy_hook)
    opt = torch.optim.SGD(ddp.parameters(), lr=1e-3)
    x = torch.randn(256, 1024)
    for it in range(3):
        opt.zero_grad(set_to_none=False)
        ddp(x).square().mean().backward(); opt.step()
    if rank == 0:
        grad_st = {p.grad.untyped_storage().data_ptr(): p.grad.untyped_storage().nbytes() for p in ddp.parameters()}
        buf_ptrs = {ptr for ptr, _ in bufs.values()}
        shared = sum(1 for p in ddp.parameters() if p.grad.untyped_storage().data_ptr() in buf_ptrs)
        ...  # 개수와 합계 출력
```

```text
[gradient_as_bucket_view=False]
  bucket 버퍼 4개, 합 64.1 MiB
  .grad의 서로 다른 storage 32개, 합 64.1 MiB
  bucket 버퍼와 storage를 공유하는 .grad: 0/32
  grad+bucket 메모리 합계 128.1 MiB
[gradient_as_bucket_view=True]
  bucket 버퍼 4개, 합 64.1 MiB
  .grad의 서로 다른 storage 4개, 합 64.1 MiB
  bucket 버퍼와 storage를 공유하는 .grad: 32/32
  grad+bucket 메모리 합계 64.1 MiB
```

옵션을 켜면 `.grad` 32개가 bucket 버퍼 4개의 storage를 나눠 쓴다. gradient용 메모리가 128.1 MiB에서 64.1 MiB로 줄었다. GPU에서는 이 차이만큼 그대로 VRAM이 절약된다. 다만 이 측정은 CPU에서 storage 크기를 센 것이다. 이 환경에서는 GPU + Gloo DDP가 동작하지 않아 VRAM 수치는 재지 못했다.

문서는 이 옵션의 제약 두 가지를 적는다. `.grad`가 view이므로 `p.grad.detach_()`를 부를 수 없다. 또 `zero_grad(set_to_none=True)`로 지운 `.grad`는 다음 backward에서 다시 별도 텐서로 만들어지고, 그 iteration에는 복사가 생긴다(소스 주석의 "users may set grad to be None after every iteration"). PyTorch 2.x의 `Optimizer.zero_grad`는 `set_to_none=True`가 기본값이므로, 이 옵션을 켜면 `zero_grad(set_to_none=False)`를 같이 고려한다.

### 4.2 쓰지 않는 파라미터와 `find_unused_parameters`, `static_graph`

bucket은 그 안의 gradient가 모두 와야(`pending == 0`) 시작한다. forward에서 쓰지 않은 파라미터는 gradient가 오지 않는다. 그런 파라미터가 든 bucket은 영원히 차지 않고, 3.1절의 `mark_bucket_ready`는 그 bucket에서 멈춘다. head가 두 개인데 하나만 쓰는 모델로 확인했다.

```python
# e6_unused.py (import 줄임)
class TwoHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = torch.nn.Linear(64, 64)
        self.head_a = torch.nn.Linear(64, 1)
        self.head_b = torch.nn.Linear(64, 1)   # forward에서 쓰지 않음
    def forward(self, x):
        return self.head_a(self.body(x))

def run(rank, world, mode):
    setup(rank, world, 29681)
    torch.manual_seed(0)
    kw = dict(default={}, find_unused=dict(find_unused_parameters=True),
              static=dict(static_graph=True))[mode]
    ddp = DDP(TwoHead(), **kw)
    x = torch.randn(8, 64)
    try:
        for it in range(3):
            ddp(x).sum().backward()
            ...  # iter 번호와 head_b.grad 출력
    except RuntimeError as e:
        ...  # 메시지 앞부분 출력
```

```text
[default] iter 0 통과, head_b.grad=None
[default] RuntimeError: Expected to have finished reduction in the prior iteration before starting a new one. This error indicates that your module has parameters that were not used in producing loss. You can enable unused parameter detection by passing the keyword argument `find_unused_parameters=True` to `torch.nn.parall
    making sure all `forward` function outputs participate in calculating loss. 
    If you already have done the above, then the distributed data parallel module wasn't able to locate the output tensors in the return value of your module's `forward` function. Please include the loss 
    Parameter indices which did not receive grad for rank 0: 4 5
     In addition, you can set the environment variable TORCH_DISTRIBUTED_DEBUG to either INFO or DETAIL to print out information about which particular parameters did not receive gradient on this rank as 
[find_unused] iter 0 통과, head_b.grad=None
[find_unused] iter 1 통과, head_b.grad=None
[find_unused] iter 2 통과, head_b.grad=None
[find_unused] unused_parameter_size=260 can_set_static_graph=None
[static] iter 0 통과, head_b.grad=None
[static] iter 1 통과, head_b.grad=None
[static] iter 2 통과, head_b.grad=None
[static] unused_parameter_size=260 can_set_static_graph=None
```

기본값에서 iter 0의 backward는 오류 없이 반환한다. 오류는 iter 1의 forward에서 난다. `_pre_forward` → `_rebuild_buckets` → `Reducer::rebuild_buckets`가 먼저 `ensure_prior_reduction_finished()`를 부르고, 여기서 이전 iteration의 reduction이 끝나지 않은 것이 드러난다. 메시지는 gradient를 받지 못한 파라미터 번호(4, 5 = `head_b.weight`, `head_b.bias`)까지 알려 준다. 즉 "쓰지 않는 파라미터" 오류는 그 iteration이 아니라 다음 iteration 시작에서 터진다.

두 옵션은 같은 문제를 다른 방법으로 푼다.

- `find_unused_parameters=True`: 매 forward 끝(`_post_forward`의 `prepare_for_backward`)에서 출력 텐서부터 autograd 그래프를 거꾸로 훑어 쓰이지 않은 파라미터를 찾아 미리 "준비됨"으로 표시한다. 그래프 순회 비용이 매 iteration 붙는다. 사용 여부를 rank끼리 맞추는 `local_used_map` all-reduce도 따로 한 번 더 한다.
- `static_graph=True`: 첫 iteration에서 어떤 파라미터가 몇 번 hook을 부르는지(`numGradHooksTriggeredMap_`) 기록하고, 이후 iteration은 그래프가 같다고 가정한다. 매 iteration의 그래프 순회가 없다. 대신 iteration마다 쓰는 파라미터가 바뀌면 "Your training graph has changed in this iteration" 오류가 난다(`autograd_hook`의 `REDUCER_CHECK`).

문서는 `static_graph=True`일 때 reentrant backward, activation checkpointing을 여러 번 쓰는 경우, 미사용 파라미터가 있는 모델의 checkpointing을 지원한다고 적는다. 쓸 수 있는지는 이전 학습의 `ddp_logging_data.get("can_set_static_graph")`로 확인하라고 안내한다. 이 두 옵션과 `no_sync()`를 쓴 gradient accumulation은 [find_unused_parameters와 no_sync 글]({% post_url 2025-07-26-pytorch-ddp-no-sync-accumulation %})에서 자세히 다룬다.

## 5. comm hook: bucket을 어떻게 보낼지 바꾸기

`ddp.register_comm_hook(state, hook)`은 3.1절의 `run_comm_hook` 자리에 사용자 함수를 끼운다. hook은 `(state, bucket: dist.GradBucket)`을 받아 `torch.futures.Future[torch.Tensor]`를 돌려준다. `bucket.buffer()`가 그 bucket의 평탄화된 gradient이고, future의 결과가 그 bucket의 최종 gradient가 된다. 3장의 타이밍 hook과 4.1절의 감시 hook도 이 방식으로 만들었다.

hook을 걸면 `Reducer`는 `1/world_size`를 곱하지 않고 gradient를 그대로 bucket에 복사한다(3.1절 `mark_variable_ready_dense`의 `comm_hook_ == nullptr` 분기). 나눗셈은 hook의 책임이다. 기본 제공 hook(`torch/distributed/algorithms/ddp_comm_hooks/`)은 다음과 같다.

| hook | 하는 일(소스 기준) | 통신량 |
|---|---|---|
| `default_hooks.allreduce_hook` | `tensor.div_(group_to_use.size())` 후 all-reduce | fp32 그대로 |
| `default_hooks.fp16_compress_hook` | `buffer.to(torch.float16).div_(world_size)` 후 all-reduce, 끝나면 원래 dtype으로 복사 | 절반 |
| `default_hooks.bf16_compress_hook` | 같은 방식으로 bfloat16 | 절반 |
| `powerSGD_hook.powerSGD_hook` | 2차원 이상 gradient를 저랭크 행렬 두 개(P, Q)로 근사해 그 둘만 all-reduce | 층마다 (행+열)×rank |

PowerSGD(Vogels et al., NeurIPS 2019)는 $$n \times m$$ gradient 행렬 $$M$$을 $$M \approx P Q^\top$$($$P \in \mathbb{R}^{n \times r}$$, $$Q \in \mathbb{R}^{m \times r}$$)로 근사한다. 1024×1024 행렬을 rank 4로 근사하면 보내는 원소 수가 $$1024^2 = 1{,}048{,}576$$개에서 $$(1024 + 1024) \times 4 = 8{,}192$$개로 줄어든다. 근사 오차는 다음 step의 gradient에 더해 보정한다(error feedback, `use_error_feedback=True`). `powerSGD_hook.py`의 docstring은 주요 하이퍼파라미터 두 개를 이렇게 설명한다. `matrix_approximation_rank`는 1부터 2배씩 늘려 보며 정하고 보통 1~4를 쓴다. `start_powerSGD_iter`까지는 일반 all-reduce를 쓴다. 학습 초반은 부정확한 gradient에 민감하기 때문이다.

16층 MLP에 기본 hook과 fp16 hook을 걸고 forward+backward 시간을 쟀다. 정확한 평균 gradient와 비교한 상대 오차도 구했다. 정확한 평균은 `no_sync()`로 로컬 gradient를 구한 뒤 직접 all-reduce해서 만들었다.

```python
# e4_commhook.py (import 줄임)
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # powerSGD_hook은 CUDA가 보이면 CPU 텐서에도 cuda.synchronize를 부른다
...
NAMES = sys.argv[1:] or ["default", "fp16"]   # powersgd_r4는 이 환경 Gloo에서 멈춘다(본문 5장)
...
    for name in NAMES:
        m = make_mlp(16, 1024)
        ddp = DDP(m)
        if name == "fp16": ddp.register_comm_hook(None, D.fp16_compress_hook)
        if name.startswith("powersgd"):
            st = P.PowerSGDState(process_group=None, matrix_approximation_rank=4,
                                 start_powerSGD_iter=2, use_error_feedback=True, warm_start=True)
            ddp.register_comm_hook(st, P.powerSGD_hook)
        ts = []
        for it in range(16):
            ddp.zero_grad(set_to_none=True)
            dist.barrier(); t = time.perf_counter()
            ddp(x).square().mean().backward()
            if it >= 4: ts.append((time.perf_counter() - t) * 1e3)
        g = torch.cat([p.grad.flatten() for p in ddp.parameters()])
        ddp.zero_grad(set_to_none=True)
        with ddp.no_sync(): ddp(x).square().mean().backward()
        exact = torch.cat([p.grad.flatten() for p in ddp.parameters()])
        dist.all_reduce(exact); exact /= world
        rel = ((g - exact).norm() / exact.norm()).item()
```

```text
default      fwd+bwd 중앙값   434.1 ms  grad 상대오차 0.00e+00
fp16         fwd+bwd 중앙값   347.5 ms  grad 상대오차 4.15e-02
```

fp16 압축은 forward+backward 중앙값을 434.1 ms에서 347.5 ms로 약 20% 줄였다(워밍업 4회 뒤 12회, 다른 실험과 겹치지 않게 1회 측정). 보내는 바이트가 절반이 된 효과이다. 대신 gradient 상대 오차가 4.15e-2로 크다. 원인은 fp16의 표현 범위이다. 같은 모델의 gradient를 프로세스 하나에서 구해 2로 나눈 뒤 fp16 범위와 비교했다.

```python
# e4b_fp16_range.py (프로세스 1개, 통신 없음)
m = make_mlp(16, 1024)
torch.manual_seed(0); x = torch.randn(256, 1024)
m(x).square().mean().backward()
g = torch.cat([p.grad.flatten() for p in m.parameters()]) / 2      # world_size=2로 나눈 값
a = g.abs()
print(f"|g| 중앙값 {a.median().item():.2e}, 최대 {a.max().item():.2e}")
print(f"fp16 최소 정규수 6.10e-05 미만 비율 {(a < 6.104e-05).float().mean().item():.1%}")
print(f"fp16 최소 비정규수 5.96e-08 미만(0이 됨) 비율 {(a < 5.96e-08).float().mean().item():.1%}")
rel = ((g.half().float() - g).norm() / g.norm()).item()
print(f"fp16 왕복 상대오차 {rel:.2e}")
```

```text
|g| 중앙값 0.00e+00, 최대 4.80e-05
fp16 최소 정규수 6.10e-05 미만 비율 100.0%
fp16 최소 비정규수 5.96e-08 미만(0이 됨) 비율 97.2%
fp16 왕복 상대오차 3.28e-02
```

기본 초기화의 16층 ReLU MLP라서 gradient가 아주 작다. 중앙값이 0이므로 원소의 절반 이상이 0이다. 가장 큰 gradient(4.80e-05)도 fp16 최소 정규수(6.10e-05)보다 작다. 그래서 모든 값이 비정규수 구간이나 0으로 떨어지고, 캐스팅 한 번만으로 상대 오차가 3.28e-02가 된다. DDP 측정의 4.15e-02와 같은 크기이다. fp16 hook은 gradient 크기가 fp16 범위 안에 있어야 쓸 수 있다. AMP의 loss scaling처럼 gradient를 키운 상태에서 압축하거나, 범위가 넓은 bf16(NCCL 필요)을 쓴다. 이 수치는 이 글의 모델에서 나온 것이다. 일반 학습에서 fp16 압축 오차가 늘 이만큼 크다는 뜻은 아니다.

PowerSGD와 bf16은 이 환경에서 측정하지 못했다. 막힌 지점은 세 가지이다. 첫째, `bf16_compress_hook`은 등록 단계에서 거부된다.

```text
TypeError: BF16 all reduce communication hook required CUDA 11+ and NCCL 2.10+ or XPU and XCCL
```

둘째, `powerSGD_hook`은 CPU 텐서에서도 CUDA가 보이면 실패한다. `powerSGD_hook.py`의 `decompress` 안에 `if torch.cuda.is_available(): torch.cuda.synchronize(device)`가 있다(PyTorch 2.11 기준 629~630행). `device`가 CPU인데 `torch.cuda.synchronize`에 넘겨서 `ValueError: Expected a cuda device, but got: cpu`가 난다. 그래서 `CUDA_VISIBLE_DEVICES=-1`로 GPU를 숨기고 다시 돌렸다. 실제 GPU 학습에서는 생기지 않는 문제이다.

셋째, GPU를 숨기자 이번에는 PowerSGD 실행이 멈췄다. 기본 hook과 fp16 hook을 마친 뒤 PowerSGD(rank 4, `start_powerSGD_iter=2`) 단계에서 30분 동안 진행하지 못하다가 Gloo 기본 타임아웃(1,800,000 ms)에 걸려 끝났다.

```text
RuntimeError: Got the following error when running the callback: RuntimeError: Got the following error when running the callback: RuntimeError: [C:\actions-runner\_work\pytorch\pytorch\pytorch\third_party\gloo\gloo\transport\uv\unbound_buffer.cc:65] Timed out waiting 1800000ms for recv operation to complete

At:
  D:\pytorch-blog-lab\.venv\Lib\site-packages\torch\distributed\algorithms\ddp_comm_hooks\powerSGD_hook.py(610): compute_qs
```

멈춘 곳은 `compute_qs` 콜백 안이다. 소스를 보면 이 콜백은 P를 all-reduce한 future 뒤에 붙어 돌고, 그 안에서 Q의 all-reduce를 다시 건 뒤 `.get_future().wait()`로 완료될 때까지 기다린다. 3.2절에서 본 것처럼 Gloo 작업 스레드는 2개이고 bucket은 4개이다. 콜백이 스레드를 붙잡은 채 다른 집합 통신을 기다리다 스레드가 모자라 교착된 것으로 보인다. 콜백이 어느 스레드에서 도는지까지는 확인하지 않았다.

## 6. 측정: bucket 크기와 step 시간

### 6.1 조건

- 모델: 16층 MLP(1024×1024 `Linear` + ReLU), 파라미터 64.1 MiB(fp32), 입력 256×1024, 손실 `square().mean()`
- 프로세스 2개, 각자 `torch.set_num_threads(4)`, Gloo CPU, `tcp://127.0.0.1`
- step = `zero_grad` + forward + backward + `SGD.step`. 각 설정에서 워밍업 4회 뒤 12회를 재고 중앙값을 적는다. 매 step 앞에 `dist.barrier()`를 둔다.
- 기준 두 가지: `no_sync()` 안에서 같은 step(통신 없음), 64 MiB 버퍼 하나를 `dist.all_reduce`만 한 시간
- 전체 측정을 다른 실험과 겹치지 않게 두 번 했다. 다만 같은 PC에서 다른 작업이 CPU를 쓰고 있어 회차 간 차이가 크다. 절대값보다 설정 간 순서를 본다.

```python
# e3_sweep.py (import 줄임)
CAPS = [1, 5, None, 25, 100, 1000]   # None = 기본값(첫 bucket 1 MiB + 25 MiB)

def step_time(ddp, opt, x, n_warm=4, n_iter=12, sync=True):
    ts = []
    for it in range(n_warm + n_iter):
        dist.barrier()
        t = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        if sync:
            ddp(x).square().mean().backward()
        else:
            with ddp.no_sync():
                ddp(x).square().mean().backward()
        opt.step()
        if it >= n_warm: ts.append((time.perf_counter() - t) * 1e3)
    return ts
```

### 6.2 결과

측정 1의 출력이다.

```text
cap1            bucket 16개  step 중앙값   522.9 ms  (최소 439.8, 최대 721.0)
cap5            bucket  8개  step 중앙값   518.5 ms  (최소 382.7, 최대 601.6)
capNone         bucket  4개  step 중앙값   575.7 ms  (최소 517.0, 최대 701.9)
no_sync         bucket  0개  step 중앙값   306.2 ms  (최소 266.1, 최대 394.7)
cap25           bucket  3개  step 중앙값   550.6 ms  (최소 467.2, 최대 736.7)
cap100          bucket  1개  step 중앙값   826.0 ms  (최소 781.8, 최대 918.7)
cap1000         bucket  1개  step 중앙값   786.2 ms  (최소 690.2, 최대 912.8)
allreduce_only  bucket  1개  step 중앙값   468.8 ms  (최소 322.6, 최대 583.3)
```

측정 2의 출력이다.

```text
cap1            bucket 16개  step 중앙값   436.9 ms  (최소 342.5, 최대 522.6)
cap5            bucket  8개  step 중앙값   419.7 ms  (최소 325.3, 최대 477.2)
capNone         bucket  4개  step 중앙값   426.9 ms  (최소 376.9, 최대 548.0)
no_sync         bucket  0개  step 중앙값   153.0 ms  (최소 145.3, 최대 168.7)
cap25           bucket  3개  step 중앙값   454.0 ms  (최소 394.9, 최대 564.9)
cap100          bucket  1개  step 중앙값   621.2 ms  (최소 489.9, 최대 635.5)
cap1000         bucket  1개  step 중앙값   559.0 ms  (최소 482.3, 최대 703.2)
allreduce_only  bucket  1개  step 중앙값   472.9 ms  (최소 387.9, 최대 527.2)
```

| `bucket_cap_mb` | bucket 수 | 측정 1 중앙값 (ms) | 측정 2 중앙값 (ms) |
|---|---|---|---|
| `no_sync()` (통신 없음) | 0 | 306.2 | 153.0 |
| 1 | 16 | 522.9 | 436.9 |
| 5 | 8 | **518.5** | **419.7** |
| `None` (기본값) | 4 | 575.7 | 426.9 |
| 25 (명시) | 3 | 550.6 | 454.0 |
| 100 | 1 | 826.0 | 621.2 |
| 1000 | 1 | 786.2 | 559.0 |
| 참고: 64 MiB all-reduce 1회 | - | 468.8 | 472.9 |

![bucket 크기별 step 시간](/assets/img/posts/pytorch-ddp-internals/bucket-size-sweep.webp)
_그림 3. `bucket_cap_mb`별 DDP step 시간 중앙값이다. 두 회차를 나란히 놓았고, 막대 끝선은 12회 중 최소~최대이다. 빨간 점선은 64 MiB 버퍼 하나를 all-reduce만 한 시간의 중앙값이다. (출처: 직접 작성)_

결과에서 볼 점은 다음과 같다.

- bucket이 1개인 설정(100, 1000)이 두 회차 모두 가장 느리다. 이 모델은 64 MiB라 100 MiB 이상이면 모든 gradient가 bucket 하나에 들어간다. 그러면 iter 0처럼 backward가 끝난 뒤에야 통신을 시작한다.
- bucket이 3~16개인 설정은 서로 비슷하다. 측정 2 기준 420~454 ms로 bucket 1개(559~621 ms)보다 약 19~32% 빠르다. 측정 1 기준으로는 519~576 ms로 786~826 ms보다 약 27~37% 빠르다. 회차 간 흔들림(측정 1과 2의 차이)이 설정 간 차이보다 커서 1·5·기본값·25 사이의 순서는 이 측정으로 가리지 못한다.
- 겹치기가 잘 되어도 step은 통신 시간(64 MiB all-reduce 약 470 ms) 근처에서 멈춘다. 이 환경에서는 통신이 계산보다 길어서 겹치기는 계산 시간을 통신 뒤에 숨기는 효과만 낸다. 통신 자체를 줄이려면 5장의 압축이나 [gradient accumulation]({% post_url 2025-07-26-pytorch-ddp-no-sync-accumulation %})이 필요하다.
- 이 환경의 Gloo TCP 루프백은 [집합 통신 글]({% post_url 2025-05-21-distributed-collective-communication %})에서 본 것처럼 512 KB~1 MB 사이에서 all-reduce 지연이 급증하고 대역폭도 크기에 따라 들쭉날쭉하다. 여기 나온 최적 bucket 크기를 실제 클러스터의 근거로 쓰면 안 된다.

### 6.3 실제 규모: DDP 논문의 수치

이 환경에서는 NCCL과 GPU 여러 장을 쓸 수 없어 아래 수치는 재지 못했다. DDP 논문(Li et al., "PyTorch Distributed: Experiences on Accelerating Data Parallel Training", VLDB 2020)은 서버 4대(서버당 Tesla V100 8장, Mellanox ConnectX-4 NIC)에서 측정한 결과를 다음과 같이 보고한다.

| 항목 | 논문 보고 (절) |
|---|---|
| 계산·통신 겹치기 효과, 32 GPU | NCCL: ResNet50 38.0%, BERT 35.2% 속도 향상. Gloo: 26.8%, 21.5% (5.1) |
| 최적 bucket 크기, 16 GPU, ResNet50 | NCCL 10~25 MB, Gloo 5 MB (5.2) |
| 최적 bucket 크기, 16 GPU, BERT | NCCL 50 MB, Gloo 5 MB (5.2) |
| 확장성 | "near-linear scalability using 256 GPUs" (초록) |

논문은 기본값 25 MB를 "our best effort estimation based experiences"라고 부른다(5.2절). 최적값은 모델과 백엔드에 따라 달라서 직접 재야 한다는 뜻이다. Gloo에서 겹치기 효과가 줄어드는 이유를 논문은 "GLOO communication becomes the dominating delay in the backward pass"라고 적는다. 이 글의 6.2절에서 본 상황도 같은 방향이다. 256 GPU 결과에도 단서가 붙는다. 5.3절은 256 GPU에서 iteration 시간이 로컬 학습의 두 배가 되어 실제 확장 계수가 "256 × 50% = 128"이라고 적는다. 동기화를 일부 건너뛰면(`no_sync`) near-linear에 가까워진다고도 덧붙인다.

## 7. 함정과 체크리스트

- **`bucket_cap_mb=25`는 기본값이 아니다.** `None`일 때만 첫 bucket 1 MiB 상한이 적용된다(2.3절). 기본 동작을 원하면 인자를 생략한다.
- **첫 iteration은 bucket 1개이다.** `find_unused_parameters=False`이면 첫 step은 겹치기 없이 돈다(2.4절). 시간을 잴 때 첫 몇 step을 워밍업으로 버린다. 재구성은 두 번째 forward 직전에 한 번 일어나며 새 버퍼를 할당한다.
- **쓰지 않는 파라미터 오류는 다음 iteration에서 난다.** 오류 위치가 forward라고 forward를 의심하지 않는다. 메시지의 파라미터 번호와 `TORCH_DISTRIBUTED_DEBUG=INFO`로 이름을 확인한다. 그래프가 고정이면 `static_graph=True`, 바뀌면 `find_unused_parameters=True`를 쓴다(4.2절).
- **모든 rank가 같은 순서로 같은 bucket을 불러야 한다.** rank마다 조건문으로 다른 층을 쓰면 bucket 구성과 순서가 어긋나 hang이 난다. hang 디버깅은 [NCCL·Gloo 디버깅 글]({% post_url 2025-06-02-distributed-nccl-gloo-debugging %})에서 다룬다.
- **comm hook은 나눗셈을 책임진다.** hook을 걸면 `Reducer`가 `1/world_size`를 곱하지 않는다(5장). 직접 만든 hook에서 나누지 않으면 gradient가 `world_size`배가 된다.
- **`gradient_as_bucket_view=True`와 `zero_grad(set_to_none=True)`는 서로 효과를 깎는다.** `.grad`를 None으로 지우면 view 관계가 끊겨 다시 복사한다(4.1절).
- **gradient는 all-reduce 전에 나눈다.** 기본 경로는 `1/world_size`를 곱하며 bucket에 복사한다. fp16 hook도 `to(float16)` 뒤 나눈다.
- **이 환경(Windows, PyTorch 2.11)의 제약**: Gloo로 CUDA 텐서를 all-reduce하면 두 프로세스가 exit code 3221225477(0xC0000005, access violation)로 죽었다. `bf16_compress_hook`은 NCCL이 없으면 등록이 거부된다. `powerSGD_hook`은 CPU 텐서라도 CUDA가 보이면 `torch.cuda.synchronize(cpu)`로 실패하고, GPU를 숨기면 Gloo에서 recv 타임아웃이 날 때까지 멈춰 있었다. fp16 hook은 gradient가 fp16 최소 정규수보다 작으면 오차가 크다(5장).

## 8. 정리

DDP의 backward는 `AccumulateGrad` 노드마다 걸린 hook에서 시작한다. hook은 gradient에 `1/world_size`를 곱하며 bucket 버퍼에 복사한다. bucket이 다 차면 번호 순서대로 비동기 all-reduce를 시작하고, `finalize_backward`가 backward 끝에서 모든 future를 기다린다. bucket은 `model.parameters()`의 역순으로 묶이고, PyTorch 2.11은 첫 iteration의 실제 gradient 도착 순서로 한 번 다시 묶는다. 이 덕분에 마지막 층의 gradient 통신이 앞 층의 backward 계산과 겹친다. 이 환경에서는 bucket을 나누기만 해도 step이 약 20~35% 빨라졌다. 다만 통신이 계산보다 길면 겹치기는 통신 시간 아래로 내려가지 못한다.

다음 글은 실제 학습 스크립트를 DDP로 옮기는 방법을 다룬다. [DP에서 DDP로 옮기기]({% post_url 2025-05-29-pytorch-dp-to-ddp-migration %})는 `torchrun`, `DistributedSampler`, rank별 로깅과 저장을 정리한다. gradient accumulation과 미사용 파라미터는 [find_unused_parameters와 no_sync 글]({% post_url 2025-07-26-pytorch-ddp-no-sync-accumulation %})이, gradient 외에 optimizer 상태까지 나누는 방법은 [ZeRO 글]({% post_url 2025-09-03-distributed-zero-stages %})이 이어서 다룬다.

## 참고 자료

- PyTorch 문서, [DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)
- PyTorch 문서, [Distributed Data Parallel (설계 노트)](https://docs.pytorch.org/docs/stable/notes/ddp.html)
- PyTorch 문서, [DDP Communication Hooks](https://docs.pytorch.org/docs/stable/ddp_comm_hooks.html)
- PyTorch 소스(v2.11.0), [torch/nn/parallel/distributed.py](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/nn/parallel/distributed.py): `__init__`, `_ddp_init_helper`, `_pre_forward`, `_post_forward`
- PyTorch 소스(v2.11.0), [torch/csrc/distributed/c10d/reducer.cpp](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/csrc/distributed/c10d/reducer.cpp): `autograd_hook`, `mark_variable_ready_dense`, `mark_bucket_ready`, `finalize_backward`, `rebuild_buckets`, `compute_bucket_assignment_by_size`
- PyTorch 소스(v2.11.0), [torch/csrc/distributed/c10d/reducer.hpp](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/csrc/distributed/c10d/reducer.hpp): `kDefaultFirstBucketBytes`
- PyTorch 소스(v2.11.0), [torch/distributed/algorithms/ddp_comm_hooks/default_hooks.py](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/distributed/algorithms/ddp_comm_hooks/default_hooks.py), [powerSGD_hook.py](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/distributed/algorithms/ddp_comm_hooks/powerSGD_hook.py)
- S. Li et al., "PyTorch Distributed: Experiences on Accelerating Data Parallel Training", VLDB 2020. [arXiv:2006.15704](https://arxiv.org/abs/2006.15704)
- T. Vogels, S. P. Karimireddy, M. Jaggi, "PowerSGD: Practical Low-Rank Gradient Compression for Distributed Optimization", NeurIPS 2019. [arXiv:1905.13727](https://arxiv.org/abs/1905.13727)
