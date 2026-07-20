---
title: "[Distributed] DataParallel(DP)은 왜 느린가: 단일 프로세스 멀티스레드 구조 분석"
date: 2025-05-17 16:12:00 +0900
last_modified_at: 2026-04-12 16:42:00 +0900
categories: [PyTorch, Distributed]
tags: [pytorch, dataparallel, distributed, multi-gpu, gil, threading, batchnorm, ddp]
description: "nn.DataParallel 한 step을 scatter, replicate, parallel_apply, gather, backward reduce로 나눠 소스와 실험으로 확인한다. GPU 1장에 같은 장치 번호를 여러 번 넣어 DP의 소프트웨어 오버헤드만 떼어 재고, GIL 경합·매 step 복제·GPU 0 쏠림·BatchNorm 버퍼 문제가 어디서 생기는지 정리한다."
math: true
---

> - **먼저 읽을 글**: [GIL과 free-threading]({% post_url 2025-03-04-python-gil-free-threading %}), [autograd 그래프 내부]({% post_url 2025-04-22-pytorch-autograd-graph-internals %})
> - **다루는 API**: `torch.nn.DataParallel`, `torch.nn.parallel.scatter`, `replicate`, `parallel_apply`, `gather`, `torch.nn.parallel.comm`
{: .prompt-tip }

> GPU 2장짜리 서버에서 `model = nn.DataParallel(model)` 한 줄을 넣었다. 학습은 돌아가는데 epoch 시간은 1.3배 남짓 줄었고, `nvidia-smi`를 보면 GPU 0만 메모리가 가득 차고 GPU 1은 절반쯤 비어 있다. 배치를 키우면 GPU 0에서 먼저 OOM이 난다. 한 줄로 끝나는 API가 왜 이런 모양으로 동작하는지 소스를 따라가 본다.

PyTorch 문서는 단일 노드에서도 `DataParallel` 대신 `DistributedDataParallel`을 쓰라고 권한다. 이 글은 그 권고의 근거를 `torch/nn/parallel/` 소스와 실험으로 확인한다. 실험 환경에는 GPU가 1장뿐이다. 그래서 `device_ids=[0, 0]`처럼 같은 장치 번호를 여러 번 넣어 연산 능력은 그대로 둔 채 DP의 소프트웨어 경로만 돌린다. 장치 간 전송 대역폭과 실제 2장 확장 효율은 이 환경에서 재지 못했다. 그 부분은 공식 문서와 소스를 근거로 설명한다.

## 1. 문제 재현: 복제본을 늘리면 시간이 늘어난다

GPU 1장에서 `DataParallel(net, [0, 0])`은 오류 없이 돈다(PyTorch 2.11 기준). 같은 GPU 위에 복제본 두 개를 만들고 스레드 두 개로 각자 절반 배치를 처리한다. 전체 연산량은 같으므로 `plain`과의 차이는 DP가 더한 비용이다.

모델은 두 종류를 쓴다. `wide`는 큰 층 몇 개로 연산이 무겁고, `deep`은 작은 층 101개로 모듈 수가 많다.

```python
# exp2_step_time.py (import 생략)
def wide():   # 큰 층 몇 개: 연산이 무겁다
    return nn.Sequential(*[m for _ in range(4) for m in (nn.Linear(2048, 2048), nn.ReLU())], nn.Linear(2048, 10))
def deep():   # 작은 층 많이: 모듈·파라미터 개수가 많다
    return nn.Sequential(*[m for _ in range(100) for m in (nn.Linear(128, 128), nn.ReLU())], nn.Linear(128, 10))

def bench(model, x, y, iters=30, warmup=10):
    ts = []
    for i in range(warmup + iters):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        torch.cuda.synchronize(); t1 = time.perf_counter()
        for p in model.parameters(): p.grad = None
        if i >= warmup: ts.append((t1 - t0) * 1e3)
    return statistics.median(ts), statistics.stdev(ts)

for label, m in [("plain", net),
                 ("DP[0]", nn.DataParallel(net, [0])),
                 ("DP[0,0]", nn.DataParallel(net, [0, 0])),
                 ("DP[0,0,0,0]", nn.DataParallel(net, [0, 0, 0, 0]))]:
    med, sd = bench(m, x, y)
    print(f"{label:12s} {med:8.2f} ms  (sd {sd:.2f})")
```

```text
== wide: params=16.81M, modules=10, batch=512
plain            7.17 ms  (sd 0.21)
DP[0]            7.22 ms  (sd 0.28)
DP[0,0]          9.35 ms  (sd 0.36)
DP[0,0,0,0]     11.48 ms  (sd 0.37)
== deep: params=1.65M, modules=202, batch=512
plain           24.38 ms  (sd 2.31)
DP[0]           24.75 ms  (sd 1.78)
DP[0,0]         57.59 ms  (sd 6.54)
DP[0,0,0,0]    109.36 ms  (sd 14.29)
```

측정 조건은 FP32, 배치 512, 워밍업 10회 뒤 30회의 중앙값이다. forward, loss, backward까지 재고 optimizer step은 넣지 않았다.

`DP[0]`은 `plain`과 거의 같다. 장치가 하나면 DP가 복제를 건너뛰기 때문이다(2장에서 소스로 확인한다). 복제본이 둘이 되면 `wide`는 30%, `deep`은 2.4배 느려진다. 복제본이 4개면 `deep`은 4.5배 느려진다. 같은 일을 나눠 했을 뿐인데 작은 층이 많은 모델일수록 비용이 크게 늘었다.

실제 GPU 2장이면 연산이 둘로 나뉘어 이 오버헤드를 일부 상쇄한다. 그래도 오버헤드 자체는 사라지지 않는다. 도입부의 "1.3배 남짓"은 이 두 효과가 겹친 결과로 읽어야 한다.

## 2. DP 한 step의 구조

### 2.1 forward: 네 함수의 연쇄

`torch/nn/parallel/data_parallel.py`의 `DataParallel.forward`는 짧다. 핵심 부분만 옮긴다.

```python
# torch/nn/parallel/data_parallel.py, DataParallel.forward (PyTorch 2.11, 일부)
inputs, module_kwargs = self.scatter(inputs, kwargs, self.device_ids)
...
if len(self.device_ids) == 1:
    return self.module(*inputs[0], **module_kwargs[0])
replicas = self.replicate(self.module, self.device_ids[: len(inputs)])
outputs = self.parallel_apply(replicas, inputs, module_kwargs)
return self.gather(outputs, self.output_device)
```

장치가 하나면 원본 모듈을 바로 부른다. 1장의 `DP[0]`이 `plain`과 같았던 이유이다. 장치가 둘 이상이면 네 단계를 매번 거친다.

1. **scatter**: 입력 텐서를 배치 차원(`dim=0`)으로 잘라 각 장치로 보낸다. `scatter_gather.py`의 `scatter_map`이 텐서마다 `Scatter.apply`를 부른다. 리스트·딕셔너리는 얕은 복사를 하고, 텐서가 아닌 객체는 모든 스레드가 공유한다.
2. **replicate**: 원본 모듈을 장치 수만큼 복제한다. forward가 불릴 때마다 한다.
3. **parallel_apply**: 복제본마다 파이썬 스레드를 하나씩 띄워 forward를 실행한다.
4. **gather**: 각 장치의 출력을 `output_device`(기본값 `device_ids[0]`)에 이어 붙인다.

### 2.2 replicate: 매 step 모듈 객체를 새로 만든다

`torch/nn/parallel/replicate.py`의 `replicate`는 세 가지 일을 한다.

- 파라미터 전체를 `Broadcast.apply(devices, *params)`로 각 장치에 복사한다. 내부에서는 `comm.broadcast_coalesced`가 작은 텐서를 10 MiB 버퍼(`buffer_size=10485760`)로 묶어 보낸다.
- 버퍼(BatchNorm의 `running_mean` 등)는 `detach=True`로 따로 복사한다. 버퍼에는 그래디언트가 흐르지 않는다.
- `network.modules()`의 모듈마다 `module._replicate_for_data_parallel()`로 얕은 사본을 만들고, 자식 모듈·파라미터·버퍼 속성을 복사본으로 다시 연결한다. 이 부분은 파이썬 for 루프이며 모듈 수 × 장치 수만큼 돈다.

복제본의 파라미터는 `nn.Parameter`가 아니다. 소스 주석에 "parameters in replicas are no longer leaves"라고 적혀 있고, 코드는 `setattr`로 일반 텐서 속성을 붙인다. 이 텐서의 `grad_fn`은 `BroadcastBackward`이다. 그래서 복제본에서 계산한 그래디언트가 autograd 그래프를 따라 원본 파라미터로 돌아간다.

### 2.3 parallel_apply: threading.Thread

`torch/nn/parallel/parallel_apply.py`는 복제본이 둘 이상이면 `threading.Thread`를 만들어 `_worker`를 돌린다. 각 워커는 다음을 한다.

- 메인 스레드의 `torch.is_grad_enabled()`와 autocast 상태를 그대로 적용한다. 스레드 로컬 상태라서 직접 옮겨야 한다.
- `torch.accelerator.device_index(device)`와 해당 장치의 현재 stream으로 들어가 `module(*input, **kwargs)`를 부른다.
- 결과나 예외(`ExceptionWrapper`)를 `threading.Lock`으로 보호한 딕셔너리에 넣는다.

메인 스레드는 모든 스레드를 `join`한 뒤 결과를 모은다. 모든 복제본이 한 프로세스, 한 인터프리터 안에서 돈다. 파이썬 코드를 실행하는 동안에는 스레드들이 GIL을 번갈아 잡아야 한다.

### 2.4 backward: Broadcast의 역함수가 GPU 0으로 합친다

DP의 backward 코드는 따로 없다. forward에서 쓴 autograd 함수의 `backward`가 그 역할을 한다. `torch/nn/parallel/_functions.py`에 짝이 정의돼 있다.

| forward | 하는 일 | backward | 하는 일 |
| --- | --- | --- | --- |
| `Scatter` | 입력을 장치별로 자른다 | `Gather.apply` | grad를 입력 장치로 모은다 |
| `Broadcast` | 파라미터를 장치별로 복사한다 | `ReduceAddCoalesced.apply` | 복제본 grad를 원래 장치에서 더한다 |
| `Gather` | 출력을 `output_device`에 붙인다 | `Scatter.apply` | grad를 원래 장치별로 자른다 |

`Broadcast.backward`는 `ReduceAddCoalesced.apply(ctx.input_device, ...)`를 부른다. `ctx.input_device`는 원본 파라미터가 있던 `device_ids[0]`이다. 모든 복제본의 grad가 GPU 0에서 더해져 원본 파라미터의 `.grad`에 쌓인다. optimizer는 원본 파라미터만 알고 있으므로 갱신도 GPU 0에서만 일어난다.

합산은 `comm.reduce_add`가 한다. NCCL이 있으면 `nccl.reduce`를 쓰고, 없으면 `other.to(device=destination, non_blocking=True)`로 복사해서 더한다(`comm.py` 109~119행). Windows용 PyTorch는 NCCL 없이 빌드되므로 이 환경은 뒤쪽 경로를 탄다. 실행하면 `PyTorch is not compiled with NCCL support` 경고가 한 번 나온다.

![DP 한 step의 데이터 흐름](/assets/img/posts/pytorch-dataparallel-internals/dp-step-flow.webp)
_그림 1. DP 한 step. 입력·파라미터는 GPU 0에서 나가고, 출력·loss·grad 합산·optimizer 갱신은 GPU 0으로 돌아온다. (출처: 직접 작성)_

## 3. 내부 들여다보기

2장의 설명을 직접 출력해 확인한다. forward 안에서 장치, 배치 크기, 스레드 이름을 찍는 모듈을 `DataParallel(net, [0, 0])`로 감싼다. forward가 불릴 때마다 1씩 늘어나는 `calls` 속성도 둔다.

```python
# exp1_structure.py (import 생략)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.bn = nn.BatchNorm1d(32)
        self.fc2 = nn.Linear(32, 4)
        self.calls = 0                     # forward 호출 횟수를 세는 속성
    def forward(self, x):
        self.calls += 1
        print(f"  forward on {x.device}, batch={x.shape[0]}, thread={__import__('threading').current_thread().name}")
        return self.fc2(torch.relu(self.bn(self.fc1(x))))

net = Net().cuda()
dp = nn.DataParallel(net, device_ids=[0, 0])
x = torch.randn(8, 16, device="cuda")
y = torch.randint(0, 4, (8,), device="cuda")

print("[1] DP forward")
out = dp(x)
print("out:", tuple(out.shape), out.grad_fn.name())
print("net.calls after DP forward:", net.calls)

print("\n[2] replicate 결과 살펴보기")
reps = replicate(net, [0, 0])
for j, r in enumerate(reps):
    w = r.fc1.weight
    print(f"replica{j}: type={type(w).__name__}, is_leaf={w.is_leaf}, grad_fn={w.grad_fn.name()}, "
          f"shares_storage_with_original={w.data_ptr()==net.fc1.weight.data_ptr()}")
print("replica params via .parameters():", len(list(reps[0].parameters())))
print("original params:", len(list(net.parameters())))

print("\n[3] backward 그래프 따라가기")
loss = nn.functional.cross_entropy(dp(x), y)
walk(loss.grad_fn)   # next_functions를 따라가며 Gather·Broadcast 등 이름만 출력
loss.backward()
print("net.fc1.weight.grad is None?", net.fc1.weight.grad is None)
```

```text
[1] DP forward
  forward on cuda:0, batch=4, thread=Thread-1 (_worker)
  forward on cuda:0, batch=4, thread=Thread-2 (_worker)
out: (8, 4) GatherBackward
net.calls after DP forward: 0

[2] replicate 결과 살펴보기
replica0: type=Tensor, is_leaf=False, grad_fn=BroadcastBackward, shares_storage_with_original=True
replica1: type=Tensor, is_leaf=False, grad_fn=BroadcastBackward, shares_storage_with_original=False
replica params via .parameters(): 0
original params: 6

[3] backward 그래프 따라가기
  forward on cuda:0, batch=4, thread=Thread-3 (_worker)
  forward on cuda:0, batch=4, thread=Thread-4 (_worker)
NllLossBackward0
  LogSoftmaxBackward0
    GatherBackward
        BroadcastBackward
net.fc1.weight.grad is None? False
```

출력에서 확인되는 사실은 다섯 가지이다.

- forward는 `_worker`라는 이름의 스레드 두 개에서 배치 4개씩 실행된다. forward를 부를 때마다 스레드 번호가 늘어난다. 스레드를 매번 새로 만든다는 뜻이다.
- `net.calls`는 0이다. `self.calls += 1`은 복제본 객체에서 실행됐고, 복제본은 forward가 끝나면 버려진다. `DataParallel` 문서가 경고하는 그대로이다.
- 복제본의 가중치는 `Tensor`이고 leaf가 아니며 `grad_fn`이 `BroadcastBackward`이다. 그래서 `.parameters()`로는 하나도 보이지 않는다.
- replica0의 가중치는 원본과 저장소를 공유한다. `comm.broadcast_coalesced`는 원본이 있는 장치에서 복사하지 않는다. 문서는 이 성질 덕분에 `device[0]` 복제본의 in-place 버퍼 갱신(BatchNorm)이 원본에 남는다고 설명한다.
- backward 그래프는 `GatherBackward` → `BroadcastBackward` 순으로 이어진다. 원본 `fc1.weight.grad`가 채워졌다.

eval 모드에서 DP 출력과 원본 출력의 최대 차이는 `0.0`이었다(스크립트 [4]). 학습 모드의 차이는 5.5절에서 다룬다.

## 4. 단계별 시간

1장의 step 시간을 단계별로 나눈다. `DataParallel.forward`가 부르는 네 함수를 직접 부르고, 단계 사이마다 `torch.cuda.synchronize()`를 넣었다. 동기화 때문에 단계 사이의 겹침이 사라지므로 합계는 1장 값보다 조금 커지기 쉽다. 다만 `deep`의 복제본 2개·4개는 실행 사이의 흔들림이 더 커서 1장보다 작게 나왔다. 비교용으로 스레드 없이 복제본을 순서대로 부르는 `serial`도 쟀다.

```python
# exp3_stages.py (import 생략, wide·deep는 exp2와 같다)
def T(): torch.cuda.synchronize(); return time.perf_counter()

def step(net, x, y, devs, threaded=True):
    t = [T()]
    xs = scatter(x, devs);                               t.append(T())
    reps = replicate(net, devs);                         t.append(T())
    if threaded:
        outs = parallel_apply(reps, [(a,) for a in xs], None, devs)
    else:                                                # 스레드 없이 순서대로
        outs = [r(a) for r, a in zip(reps, xs)]
    t.append(T())
    out = gather(outs, devs[0]);                         t.append(T())
    loss = nn.functional.cross_entropy(out, y);          t.append(T())
    loss.backward();                                     t.append(T())
    for p in net.parameters(): p.grad = None
    return [(b - a) * 1e3 for a, b in zip(t, t[1:])]

for devs, thr in [([0], True), ([0, 0], True), ([0, 0], False), ([0, 0, 0, 0], True)]:
    rows = [step(net, x, y, devs, thr) for _ in range(40)][10:]   # 앞 10회는 워밍업
    med = [statistics.median(c) for c in zip(*rows)]
```

```text
wide/[0]/thread              scatter=  0.06  replicate=  0.47  parallel_apply=  2.64  gather=  0.11  loss=  0.07  backward=  4.81  total=  8.16 ms
wide/[0, 0]/thread           scatter=  0.06  replicate=  0.52  parallel_apply=  3.32  gather=  0.13  loss=  0.07  backward=  5.62  total=  9.73 ms
wide/[0, 0]/serial           scatter=  0.06  replicate=  0.52  parallel_apply=  2.70  gather=  0.11  loss=  0.06  backward=  5.56  total=  9.00 ms
wide/[0, 0, 0, 0]/thread     scatter=  0.07  replicate=  0.77  parallel_apply=  3.59  gather=  0.17  loss=  0.08  backward=  7.50  total= 12.18 ms
deep/[0]/thread              scatter=  0.07  replicate=  3.85  parallel_apply=  8.11  gather=  0.12  loss=  0.07  backward= 15.45  total= 27.68 ms
deep/[0, 0]/thread           scatter=  0.08  replicate=  6.47  parallel_apply= 11.08  gather=  0.17  loss=  0.09  backward= 29.14  total= 47.03 ms
deep/[0, 0]/serial           scatter=  0.08  replicate=  6.57  parallel_apply= 16.42  gather=  0.16  loss=  0.08  backward= 30.32  total= 53.64 ms
deep/[0, 0, 0, 0]/thread     scatter=  0.08  replicate= 11.26  parallel_apply= 17.29  gather=  0.21  loss=  0.09  backward= 52.38  total= 81.31 ms
```

여기서 `[0]`은 `replicate`를 직접 부른 값이다. `DataParallel`은 장치가 하나면 이 단계를 건너뛴다. GPU를 다른 작업과 나눠 쓰므로 같은 설정도 실행마다 10~20% 흔들리고, 더 벌어질 때도 있다. `deep/[0, 0]`은 1장 실행에서 57.6 ms, 이 실행에서 47.0 ms였다.

![단계별 시간 누적 막대](/assets/img/posts/pytorch-dataparallel-internals/dp-stage-time.webp)
_그림 2. 복제본 수에 따른 단계별 시간. `deep`에서는 replicate가 3.9 ms에서 11.3 ms로, backward가 15.5 ms에서 52.4 ms로 늘어난다. (출처: 직접 작성)_

표로 다시 정리했다.

| 모델 | 단계 | 복제본 1 | 복제본 2 | 복제본 4 |
| --- | --- | ---: | ---: | ---: |
| wide | replicate | 0.47 | 0.52 | 0.77 |
| wide | parallel_apply | 2.64 | 3.32 | 3.59 |
| wide | backward | 4.81 | 5.62 | 7.50 |
| deep | replicate | 3.85 | 6.47 | 11.26 |
| deep | parallel_apply | 8.11 | 11.08 | 17.29 |
| deep | backward | 15.45 | 29.14 | 52.38 |

단위는 ms이고 30회 중앙값이다. 읽을 점은 세 가지이다.

- scatter·gather·loss는 0.1~0.2 ms로 작다. 같은 GPU 안 복사이기 때문이다. 실제로 GPU가 다르면 이 단계가 장치 간 전송이 된다(5.4절).
- replicate는 파라미터 크기보다 모듈 수에 비례한다. 파라미터가 10배 많은 `wide`(16.8M)는 0.5 ms인데, 모듈이 202개인 `deep`(1.65M)은 3.9~11.3 ms이다. 2.2절의 파이썬 for 루프 비용이다.
- `deep`의 forward와 backward는 복제본이 늘수록 늘어난다. backward는 복제본 수에 거의 비례하고 forward는 그보다 완만하다. 층 하나의 연산이 작아 GPU가 아니라 커널을 내는 CPU 쪽이 병목이다. 복제본이 늘면 내야 할 커널 수가 그만큼 늘어난다.

실제 GPU가 여러 장이면 forward·backward의 커널 실행 자체는 장치별로 병렬이 되지만 커널을 내는 CPU 쪽 작업은 한 프로세스에 모인다. `deep` 같은 모델이 GPU를 늘려도 빨라지지 않는 것은 이 때문이다.

## 5. 느린 이유 다섯 가지

### 5.1 GIL 경합

`parallel_apply`의 스레드는 한 인터프리터를 공유한다. 파이썬 코드(모듈 `__call__`, hook 확인, 인자 처리)는 GIL을 쥔 스레드만 실행한다. PyTorch 연산은 C++ 디스패치와 커널 안에서 GIL을 놓으므로, 연산이 클수록 스레드가 실제로 겹친다. GIL을 놓는 지점은 [GIL 글]({% post_url 2025-03-04-python-gil-free-threading %})에서 다뤘다.

GPU 1장으로는 GPU 커널의 병렬 실행을 볼 수 없다. 그래서 CPU 모듈에 `parallel_apply`를 그대로 써서 스레드 두 개가 얼마나 겹치는지 쟀다. intra-op 스레드가 결과를 흐리지 않게 각 스레드 안에서 `torch.set_num_threads(1)`을 부른다. 메인 스레드에서 정한 값은 새 스레드에 적용되지 않는다.

```python
# exp4_gil_cpu.py (import·측정 함수 med 생략: 워밍업 3회 뒤 15회 중앙값)
class OneThread(nn.Module):
    """forward 안에서 intra-op 스레드를 1개로 묶는다(스레드마다 따로 정해야 한다)"""
    def __init__(self, body): super().__init__(); self.body = body
    def forward(self, x):
        torch.set_num_threads(1)
        return self.body(x)

def tiny():  # 작은 연산 수백 개: 파이썬·디스패치 시간이 대부분
    return OneThread(nn.Sequential(*[nn.Linear(32, 32) for _ in range(300)]))
def big():   # 큰 행렬곱 몇 개: 커널 안에서 GIL을 놓는다
    return OneThread(nn.Sequential(*[nn.Linear(1024, 1024) for _ in range(4)]))

with torch.no_grad():
    for name, fn, shape in [("tiny", tiny, (8, 32)), ("big", big, (512, 1024))]:
        mods = [fn(), fn()]
        xs = [(torch.randn(*shape),), (torch.randn(*shape),)]
        one = med(lambda: mods[0](*xs[0]))
        serial = med(lambda: [m(*x) for m, x in zip(mods, xs)])
        threaded = med(lambda: parallel_apply(mods, xs, None, [0, 0]))
        print(f"{name:5s} 1개={one:7.2f} ms  순서대로 2개={serial:7.2f} ms  "
              f"parallel_apply 2개={threaded:7.2f} ms  속도 향상={serial/threaded:.2f}배")
```

```text
tiny  1개=   4.04 ms  순서대로 2개=   7.50 ms  parallel_apply 2개=   8.24 ms  속도 향상=0.91배
big   1개=  38.95 ms  순서대로 2개=  81.86 ms  parallel_apply 2개=  43.83 ms  속도 향상=1.87배
```

| 모듈 | 순서대로 2개 (ms) | parallel_apply 2개 (ms) | 속도 향상 |
| --- | ---: | ---: | ---: |
| tiny: Linear(32) 300개, 배치 8 | 7.50 | 8.24 | 0.91배 |
| big: Linear(1024) 4개, 배치 512 | 81.86 | 43.83 | **1.87배** |

큰 행렬곱은 스레드 두 개가 거의 완전히 겹친다. 연산 시간 대부분을 GIL 밖의 C++ 커널에서 보내기 때문이다. 작은 연산 300개는 스레드를 써도 빨라지지 않고 오히려 약 10% 느려졌다. 시간 대부분을 GIL을 쥔 채 파이썬 코드를 실행하는 데 쓰고, 여기에 스레드 생성과 GIL 전환 비용이 더해졌다.

GPU 모듈에서는 파이썬 스레드가 하는 일이 커널을 큐에 넣는 것뿐이다. 커널이 크면 GPU가 바쁘고 CPU는 여유가 있어 GIL이 문제되지 않는다. 커널이 작으면 `tiny`와 같은 상황이 된다. 4장의 `deep`에서 스레드 버전(11.1 ms)이 순차 버전(16.4 ms)보다 빨랐던 것은 디스패치 일부가 GIL 밖에서 겹쳤기 때문으로 보인다. 그래도 복제본 1개(8.1 ms)보다는 느렸다.

### 5.2 매 step 모델 복제

`replicate`는 forward마다 불린다. 파라미터를 장치마다 복사하고, 모듈 객체를 모듈 수 × 장치 수만큼 새로 만든다. 4장의 `deep`에서 복제본 4개의 replicate는 11.3 ms로, 복제본 1개의 forward 전체(8.1 ms)보다 길었다.

파라미터 복사도 매 step 일어난다. 파라미터가 $$P$$개(FP32)이고 GPU가 $$N$$장이면 forward 때 $$4P(N-1)$$바이트를 GPU 0에서 내보내고, backward 때 같은 양의 grad를 GPU 0으로 모은다. 1억 파라미터 모델을 GPU 4장에서 돌리면 step마다 1.2 GB씩 두 번 오간다(계산값). DDP는 프로세스마다 모델을 한 번만 만들고 step마다 grad all-reduce만 한다. all-reduce의 통신량은 [집합 통신 글]({% post_url 2025-05-21-distributed-collective-communication %})에서 다룬다.

### 5.3 GPU 0 쏠림

그림 1에서 GPU 0에만 있는 것을 표로 모았다.

| 항목 | GPU 0 | GPU 1 이후 |
| --- | --- | --- |
| 원본 파라미터 | 있다 | 없다(step마다 복사본) |
| `.grad` | 원본 파라미터의 grad | 없다(BroadcastBackward로 넘긴다) |
| optimizer 상태(Adam의 m·v) | 있다 | 없다 |
| gather된 출력 전체 | 있다 | 자기 몫만 |
| loss와 출력 grad | 있다 | 자기 몫만 |
| grad 합산 버퍼 | 있다 | 없다 |

Adam이면 optimizer 상태가 파라미터의 2배이다. 원본 파라미터와 grad까지 합치면 GPU 0은 다른 GPU보다 파라미터 크기의 3~4배만큼을 더 갖는다. 출력이 큰 모델에서는 gather가 더 크다. 배치 16, 길이 1024, 어휘 50257인 언어 모델의 FP32 logits는 $$16 \times 1024 \times 50257 \times 4$$ 바이트로 약 3.07 GiB이다(계산값). DP는 이 전체를 GPU 0에 모으고, backward 때 같은 크기의 grad도 GPU 0에 만든다.

계산 시간도 쏠린다. loss 계산, grad 합산, optimizer step은 GPU 0에서만 돌고 그동안 다른 GPU는 논다. 이 환경에는 GPU가 1장뿐이라 장치별 메모리 차이를 실측하지 못했다. 위 표는 소스에서 각 텐서가 놓이는 장치를 따라가며 정리했다.

### 5.4 장치 간 전송

scatter, replicate, gather, grad 합산은 모두 GPU 0을 거치는 전송이다. GPU 간 P2P가 되면 직접 복사하고, 안 되면 호스트 메모리를 거친다. 소비자용 GPU는 P2P를 지원하지 않는 경우가 많다. `comm.reduce_add`는 NCCL이 있으면 `nccl.reduce`를 쓰고, 없으면 `.to(device)` 복사 뒤 덧셈을 한다(2.4절).

이 전송은 모두 GPU 0 하나를 중심으로 한 별 모양이다. GPU가 늘면 GPU 0의 링크에 전송이 몰린다. DDP의 Ring all-reduce는 모든 GPU가 이웃과 나눠 보내므로 GPU 하나에 몰리지 않는다. 이 환경에는 GPU가 1장뿐이라 장치 간 대역폭을 재지 못했다. 호스트-장치 복사 대역폭은 [pinned memory 글]({% post_url 2025-04-19-pytorch-pinned-memory-non-blocking %})에 측정이 있다.

### 5.5 BatchNorm 버퍼

BatchNorm은 학습 모드에서 배치 통계로 정규화하고, `running_mean`·`running_var`를 in-place로 갱신한다. DP에서는 두 가지가 달라진다.

- 각 복제본이 자기 몫(배치 B/N)의 통계로 정규화한다. 그래디언트가 단일 장치 학습과 달라진다.
- 버퍼는 replica0만 원본과 저장소를 공유한다. 다른 복제본의 갱신은 버려진다. `running_mean`은 GPU 0에 간 첫 조각만으로 갱신된다.

```python
# exp5_bn_hooks.py (import·시드 생략)
x = torch.randn(8, 16, device="cuda") * 3 + 1
y = torch.randint(0, 4, (8,), device="cuda")

def make(bn):
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(16, 32), nn.BatchNorm1d(32) if bn else nn.Identity(),
                         nn.ReLU(), nn.Linear(32, 4)).cuda()

for bn in [False, True]:
    a, b = make(bn), make(bn)
    nn.functional.cross_entropy(a(x), y).backward()                       # 장치 1개
    nn.functional.cross_entropy(nn.DataParallel(b, [0, 0])(x), y).backward()  # 복제본 2개
    d = (a[0].weight.grad - b[0].weight.grad).abs().max().item()
    print(f"BatchNorm={bn!s:5s}  grad 최대 차이={d:.2e}")
    if bn:
        h = a[0](x).detach()
        mom = 0.1
        full = (1 - mom) * 0 + mom * h.mean(0)          # 전체 8개 평균으로 갱신했을 때
        first = mom * h[:4].mean(0)                     # 앞쪽 4개(복제본 0)만으로 갱신했을 때
        rm = b[1].running_mean
        print("  running_mean vs 전체 배치 기준:", f"{(rm - full).abs().max().item():.2e}")
        print("  running_mean vs 복제본0 절반 기준:", f"{(rm - first).abs().max().item():.2e}")
        print("  num_batches_tracked:", b[1].num_batches_tracked.item())
```

```text
BatchNorm=False  grad 최대 차이=1.49e-08
BatchNorm=True   grad 최대 차이=2.08e-01
  running_mean vs 전체 배치 기준: 1.20e-01
  running_mean vs 복제본0 절반 기준: 1.49e-08
  num_batches_tracked: 2
```

BatchNorm이 없으면 DP와 단일 장치의 grad는 부동소수점 오차(1.49e-08) 안에서 같다. BatchNorm이 있으면 grad 차이가 0.208까지 벌어진다. `running_mean`은 앞쪽 4개 샘플로 계산한 값과 일치하고, 전체 배치로 계산한 값과는 0.12 차이가 난다.

`num_batches_tracked`가 2인 것은 같은 장치 번호를 두 번 쓴 실험의 부작용이다. 확인해 보니 `replicate(bn, [0, 0])`에서 `running_mean`·`running_var`는 replica0만 원본과 저장소를 공유했다. 반면 int64 스칼라 버퍼인 `num_batches_tracked`는 두 복제본 모두 원본을 공유했다(`probe2.py`). 실제로 GPU가 다르면 replica1의 버퍼는 다른 장치의 복사본이므로 이런 공유가 생길 수 없다. 이 값을 실제 다중 GPU의 동작으로 보면 안 된다.

배치 통계를 장치 전체에서 맞추려면 `nn.SyncBatchNorm`이 필요한데, 이 모듈은 DDP와 함께만 동작한다. DP에서는 장치당 배치를 충분히 크게 잡는 것 말고는 방법이 없다.

## 6. 함정과 체크리스트

`exp5_bn_hooks.py`의 마지막 부분은 hook 호출 횟수를 센다.

```python
net = make(False)
calls = []
net[0].register_forward_hook(lambda m, i, o: calls.append(i[0].shape[0]))
nn.DataParallel(net, [0, 0, 0, 0])(x)
print("forward hook 호출:", len(calls), "번, 배치 크기:", sorted(calls))
```

```text
forward hook 호출: 4 번, 배치 크기: [2, 2, 2, 2]
```

hook은 복제본마다 한 번씩, 각자의 배치 조각으로 불린다. 활성값 통계를 모으는 hook이라면 조각 4개를 직접 합쳐야 한다. 호출 순서도 스레드 스케줄에 따라 달라진다.

DP를 쓰고 있거나 써야 할 때 확인할 것을 정리한다.

- [ ] forward에서 `self.xxx = ...`로 모듈 속성을 바꾸지 않는다. 복제본에 쓰이고 버려진다(3장의 `calls == 0`).
- [ ] forward hook은 스레드에서 장치 수만큼 불린다고 보고 짠다. hook 안에서 공유 리스트에 쓰면 경쟁 조건이 생길 수 있다.
- [ ] 모델이 0차원 텐서(스칼라 loss)를 반환하면 `Gather`가 경고와 함께 길이 N 벡터로 바꾼다. `loss.mean()`을 해야 한다.
- [ ] 텐서가 아닌 forward 인자(파이썬 객체)는 스레드가 공유한다. forward에서 고치지 않는다.
- [ ] BatchNorm이 있으면 장치당 배치 크기를 확인한다. `running_mean`은 GPU 0 몫으로만 갱신된다.
- [ ] 메모리는 GPU 0 기준으로 잡는다. 출력이 큰 모델은 loss를 모델 forward 안에서 계산해 스칼라만 gather하면 GPU 0 부담이 줄어든다.
- [ ] 작은 층이 많은 모델은 DP 효율이 특히 나쁘다(4장 `deep`). 이런 모델일수록 DDP로 옮긴다.
- [ ] `state_dict()`의 키에 `module.` 접두사가 붙는다. 저장은 `model.module.state_dict()`로 한다.
- [ ] GPU 1장에서 `device_ids=[0, 0]`으로 DP를 흉내 내면 소프트웨어 경로는 확인되지만 버퍼 공유가 실제와 다를 수 있다(5.5절). 수치 검증용으로만 쓴다.

## 7. 정리

`DataParallel`은 한 프로세스에서 매 step 모델을 복제하고, 파이썬 스레드로 복제본을 돌리고, 출력·grad를 GPU 0으로 모은다. 이 구조에서 GIL 경합, 매 step 복제, GPU 0 쏠림, GPU 0 중심 전송, BatchNorm 통계 분할이라는 다섯 가지 비용이 나온다. GPU 1장에 복제본 2개를 올린 실험에서 같은 연산량의 step이 `wide`는 1.3배, 작은 층 101개짜리 `deep`은 2.4배 느려졌다. 작은 연산이 많을수록 파이썬 쪽 비용이 드러났다.

PyTorch 문서는 단일 노드에서도 DDP를 권한다. DDP는 GPU마다 프로세스를 따로 두어 GIL을 나눠 쓰지 않고, 모델을 처음에 한 번만 복사하고, step마다 grad all-reduce만 한다. 다음 글 [집합 통신]({% post_url 2025-05-21-distributed-collective-communication %})에서 all-reduce가 무엇인지, Ring 알고리즘이 왜 GPU 하나에 전송을 몰지 않는지 다룬다. DDP의 bucket과 backward 겹치기는 [DDP 동작 원리]({% post_url 2025-05-26-pytorch-ddp-internals %})에서, DP 코드를 DDP로 옮기는 절차는 [DP에서 DDP로 옮기기]({% post_url 2025-05-29-pytorch-dp-to-ddp-migration %})에서 다룬다.

## 참고 자료

- PyTorch 문서, `torch.nn.DataParallel`: <https://docs.pytorch.org/docs/stable/generated/torch.nn.DataParallel.html>
- PyTorch 문서, CUDA semantics: "Use nn.parallel.DistributedDataParallel instead of multiprocessing or nn.DataParallel": <https://docs.pytorch.org/docs/stable/notes/cuda.html>
- PyTorch 튜토리얼, Getting Started with Distributed Data Parallel ("Comparison between DataParallel and DistributedDataParallel"): <https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html>
- PyTorch 소스 `torch/nn/parallel/data_parallel.py`: <https://github.com/pytorch/pytorch/blob/main/torch/nn/parallel/data_parallel.py>
- PyTorch 소스 `torch/nn/parallel/replicate.py`: <https://github.com/pytorch/pytorch/blob/main/torch/nn/parallel/replicate.py>
- PyTorch 소스 `torch/nn/parallel/parallel_apply.py`: <https://github.com/pytorch/pytorch/blob/main/torch/nn/parallel/parallel_apply.py>
- PyTorch 소스 `torch/nn/parallel/_functions.py` (`Broadcast`, `ReduceAddCoalesced`, `Gather`, `Scatter`): <https://github.com/pytorch/pytorch/blob/main/torch/nn/parallel/_functions.py>
- PyTorch 소스 `torch/nn/parallel/comm.py` (`broadcast_coalesced`, `reduce_add`): <https://github.com/pytorch/pytorch/blob/main/torch/nn/parallel/comm.py>
- S. Li et al., "PyTorch Distributed: Experiences on Accelerating Data Parallel Training", VLDB 2020: <https://arxiv.org/abs/2006.15704>
- Hugging Face Transformers 문서, Parallelism methods (DataParallel 절): <https://huggingface.co/docs/transformers/perf_train_gpu_many>
