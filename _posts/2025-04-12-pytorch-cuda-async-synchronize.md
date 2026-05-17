---
title: "[PyTorch] CUDA 비동기 실행과 torch.cuda.synchronize(): GPU 시간 측정이 틀리는 이유"
date: 2025-04-12 16:43:00 +0900
last_modified_at: 2026-04-04 16:12:00 +0900
categories: [PyTorch, Tensor & Memory]
tags: [pytorch, cuda, synchronize, cuda-event, benchmark, profiling, gpu, performance]
description: "PyTorch의 CUDA 연산은 커널을 큐에 넣고 바로 돌아오기 때문에 time.perf_counter로 감싸면 GPU 시간이 잡히지 않는다. launch queue와 암묵적 동기화 지점을 직접 재 보고, synchronize·CUDA Event·benchmark.Timer로 바르게 재는 법과 학습 루프에서 동기화를 없애는 법을 정리한다."
math: true
---

> - **먼저 읽을 글**: [파이썬 프로파일링 도구]({% post_url 2025-03-27-python-profiling-tools %})
> - **다루는 API**: `torch.cuda.synchronize`, `torch.cuda.Event`, `torch.utils.benchmark.Timer`, `torch.cuda.set_sync_debug_mode`, `CUDA_LAUNCH_BLOCKING`
{: .prompt-tip }

> 4096×4096 행렬곱 10번을 `time.perf_counter()`로 감싸니 0.7 ms가 나왔다. RTX 3060의 FP32 성능으로는 말이 안 되는 숫자이다. 그런데 바로 다음 줄에서 결과의 원소 하나를 `print`하자 254 ms가 걸렸다. 값 하나를 출력하는 데 행렬곱보다 수백 배 긴 시간이 든 셈이다. 시간이 어디로 사라졌다가 어디서 나타났는지가 이 글의 주제이다.

## 1. 문제 재현: time.perf_counter로 감싼 행렬곱

워밍업으로 cuBLAS 초기화를 끝낸 뒤, 행렬곱 10번과 `print` 한 번을 각각 잰다. 마지막에는 앞뒤로 `torch.cuda.synchronize()`를 넣어 다시 잰다.

```python
import time, torch
x = torch.randn(4096, 4096, device="cuda")
w = torch.randn(4096, 4096, device="cuda")
for _ in range(3):          # 워밍업(cuBLAS 초기화 등)
    y = x @ w
torch.cuda.synchronize()

t0 = time.perf_counter()
for _ in range(10):
    y = x @ w               # 행렬곱 10번
t1 = time.perf_counter()
print(f"matmul x10 (동기화 없음): {(t1 - t0) * 1e3:8.3f} ms")

t0 = time.perf_counter()
print(y[0, 0])               # 값 하나 출력
t1 = time.perf_counter()
print(f"print(y[0, 0])         : {(t1 - t0) * 1e3:8.3f} ms")

# 올바른 측정: 앞뒤로 synchronize
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(10):
    y = x @ w
torch.cuda.synchronize()
t1 = time.perf_counter()
print(f"matmul x10 (synchronize): {(t1 - t0) * 1e3:8.3f} ms")
```

```text
matmul x10 (동기화 없음):    0.698 ms
tensor(165.2232, device='cuda:0')
print(y[0, 0])         :  254.385 ms
matmul x10 (synchronize):  178.754 ms
```

동기화 없이 잰 0.698 ms는 행렬곱 시간이 아니다. CPU가 행렬곱 10개를 GPU 작업 큐에 넣는 데 쓴 시간이다. 실제 계산은 그 뒤에 GPU에서 진행되었다. `print(y[0, 0])`은 값을 CPU로 가져와야 하므로 GPU가 행렬곱 10개를 끝낼 때까지 기다렸다. 그래서 행렬곱 시간 178 ms 안팎이 `print`에 붙었다. 254 ms에는 텐서를 문자열로 바꾸는 비용도 들어 있다. 이 글에서는 둘을 나눠 재지 않았다.

앞뒤에 `synchronize`를 넣으면 178.754 ms가 나온다. 4096×4096 FP32 행렬곱 한 번은 $$2 \cdot 4096^3 \approx 1.37 \times 10^{11}$$ FLOP이다. 한 번에 약 17.9 ms이므로 약 7.7 TFLOPS이다. RTX 3060의 FP32 이론 성능은 CUDA 코어 3584개 × 2 FLOP × 부스트 클럭 1.78 GHz로 약 12.7 TFLOPS이다. 측정값은 그 60% 정도로, 납득할 만한 값이다.

## 2. 원리: CPU는 큐에 넣고 바로 돌아온다

### 2.1 비동기 실행

PyTorch 문서의 CUDA semantics는 GPU 연산이 기본으로 비동기(asynchronous)라고 설명한다. GPU를 쓰는 함수를 부르면 연산은 장치의 큐에 들어가고 실제 실행은 나중에 일어난다. 같은 스트림의 연산은 들어간 순서대로 실행되므로 사용자가 보기에는 동기 실행과 결과가 같다. 다른 장치(CPU)와 데이터를 주고받는 연산은 필요한 동기화를 PyTorch가 알아서 한다.

![CPU와 GPU 타임라인](/assets/img/posts/pytorch-cuda-async-synchronize/async-timeline.webp)
_그림 1. CPU는 행렬곱을 큐에 넣고 바로 다음 줄로 간다. `print`가 값을 요구하는 순간 CPU는 GPU가 큐를 비울 때까지 기다린다. (출처: 직접 작성)_

그림 1이 1장의 상황이다. `time.perf_counter()`는 CPU 시계이다. 행렬곱 줄을 감싸면 CPU 쪽 막대(큐에 넣기)만 재게 된다. GPU 쪽 막대는 다음 동기화 지점, 즉 `print`의 대기 구간에 나타난다.

### 2.2 큐가 차면 CPU도 막힌다

큐의 길이는 무한하지 않다. CPU가 GPU보다 빨리 일을 넣으면 큐가 가득 차고, 그때부터는 launch 호출 자체가 빈자리를 기다린다. 1024×1024 행렬곱(GPU에서 약 0.3 ms)을 `torch.mm(a, b, out=out)`으로 3000번 넣으면서 호출 하나하나의 CPU 시간을 기록했다. `out=`은 출력 텐서 할당을 빼서 호출마다 같은 일만 하게 하려고 줬다.

```python
N = 3000
out = torch.empty_like(a)
lat = []
torch.cuda.synchronize()
start = time.perf_counter()
for i in range(N):
    t0 = time.perf_counter()
    torch.mm(a, b, out=out)          # 할당 없이 커널만 큐에 넣는다
    lat.append((time.perf_counter() - t0) * 1e3)
issued = (time.perf_counter() - start) * 1e3
torch.cuda.synchronize()
total = (time.perf_counter() - start) * 1e3
```

```text
GPU 행렬곱 1회: 0.299 ms
3000번 launch 하는 데 CPU가 쓴 시간: 788.8 ms, 전부 끝날 때까지: 957.0 ms
  launch    0~  99: 중앙값 0.0271 ms, 최대 0.164 ms
  launch  100~ 999: 중앙값 0.0288 ms, 최대 15.575 ms
  launch 1000~1099: 중앙값 0.0359 ms, 최대 14.421 ms
  launch 1100~2999: 중앙값 0.0334 ms, 최대 14.854 ms
launch가 막히기 시작한 위치: 0
```

마지막 줄의 "위치 0"은 판정 기준을 GPU 1회 시간의 절반(0.15 ms)으로 잡은 탓이다. 첫 호출이 0.164 ms로 그 기준을 넘었다. 막힘은 기록한 리스트를 따로 분석해서 찾았다. 1 ms를 넘은 호출은 50번이었다. 첫 번째가 574번째 호출이었고 그 뒤로는 49번 간격(중앙값)으로 나타났다. 한 번에 기다린 시간의 중앙값은 13.8 ms였다.

![launch 누적 시간](/assets/img/posts/pytorch-cuda-async-synchronize/launch-queue.webp)
_그림 2. 왼쪽: 처음 573번은 호출 하나에 0.03 ms 정도로 큐에 들어간다. 그 뒤로는 CPU의 누적 시간이 GPU 실행 속도와 같은 기울기로 계단처럼 오른다. 오른쪽: 호출 하나하나의 CPU 시간이다. (출처: 직접 작성)_

숫자를 맞춰 보면 다음과 같다.

- 처음 573번을 넣는 데 CPU는 20.2 ms를 썼다. 그동안 GPU는 약 67번을 처리했다. 첫 대기 직전 큐에는 약 507개가 쌓여 있었다.
- 1000번째 이후 호출 하나의 평균 CPU 시간은 0.312 ms였다. GPU의 행렬곱 1회 시간 0.299 ms와 거의 같다. 큐가 찬 뒤에는 CPU가 GPU 속도에 맞춰 끌려간다.
- 한 번에 13.8 ms를 기다리고 약 49개를 넣는다. $$49 \times 0.299 \approx 14.7$$ ms이므로 기다린 동안 GPU가 비운 자리를 한꺼번에 채우는 모양이다.

대기가 약 14 ms 단위로 끊기는 이유는 확인하지 못했다. Windows의 기본 타이머 해상도가 15.6 ms라서, 드라이버가 큐의 빈자리를 기다리며 잠들었다가 타이머 틱에 깨어나는 것으로 보인다. 큐의 깊이(이 실험에서 약 500개)도 드라이버와 운영체제에 따라 다를 수 있다. 이 값은 이 환경에서 잰 것이지 문서로 정해진 상수가 아니다.

이 실험에서 얻을 것은 두 가지이다. 첫째, GPU에 할 일이 넉넉히 쌓여 있으면 CPU가 launch하는 시간은 GPU 실행 뒤에 숨는다. 학습 루프가 빠른 것은 이 덕분이다. 둘째, 동기화하지 않고 잰 시간이 "작다"는 보장도 없다. 큐가 차 있으면 launch 하나가 14 ms씩 걸린다. `time.perf_counter()`로 감싼 구간에는 큐 상태에 따라 0.03 ms가 찍히기도 하고 14 ms가 찍히기도 한다.

## 3. 암묵적 동기화 지점 하나씩 확인하기

명시적으로 `synchronize`를 부르지 않아도 CPU가 GPU를 기다리는 연산이 많다. GPU 값을 CPU에서 써야 하는 연산과, 출력 크기가 데이터에 달린 연산이 그렇다. 확인 방법은 간단하다. GPU 큐에 약 200 ms 분량의 행렬곱을 넣어 두고 바로 이어 연산 하나를 불러, 그 연산이 CPU를 얼마나 붙잡는지 잰다. 비동기 연산이면 큐에 넣고 0.1 ms 안에 돌아온다. 동기화가 있으면 약 200 ms를 기다린다. 아래 코드에서는 준비 부분을 줄였다.

```python
a = torch.randn(2048, 2048, device="cuda")
x = torch.randn(1_000_000, device="cuda")
mask = x > 0
idx = torch.arange(10, device="cuda")
# ... 행렬곱 1회 시간을 Event로 재서 REP(≈200 ms 분량)를 정한다 (생략)

cases = {
    "x + 1":                    lambda: x + 1,
    "x.sum()":                  lambda: x.sum(),
    "x.sum().item()":           lambda: x.sum().item(),
    "x.cpu()":                  lambda: x.cpu(),
    "x.to('cpu', non_blocking)": lambda: x.to("cpu", non_blocking=True),
    "print(x[0])":              lambda: print(x[0], file=io.StringIO()),
    "x[mask] (bool 인덱싱)":     lambda: x[mask],
    "torch.nonzero(mask)":      lambda: torch.nonzero(mask),
    "x[idx] (정수 인덱싱)":      lambda: x[idx],
    "if x.sum() > 0:":          lambda: bool(x.sum() > 0),
    "torch.unique(idx)":        lambda: torch.unique(idx),
    "x.tolist()[:1]":           lambda: x[:10].tolist(),
    "torch.cuda.synchronize()": lambda: torch.cuda.synchronize(),
}
for name, fn in cases.items():
    times = []
    for _ in range(3):
        torch.cuda.synchronize()
        for _ in range(REP): a @ a       # GPU를 약 200ms 바쁘게
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    torch.cuda.synchronize()
    med = sorted(times)[1]
    print(f"{name:28s} CPU 대기 {med:8.2f} ms  {'동기화' if med > 50 else '-'}")
```

```text
행렬곱 1회 2.26 ms, 88회 ≈ 200 ms
x + 1                        CPU 대기     0.05 ms  -
x.sum()                      CPU 대기     0.06 ms  -
x.sum().item()               CPU 대기   201.93 ms  동기화
x.cpu()                      CPU 대기   202.64 ms  동기화
x.to('cpu', non_blocking)    CPU 대기     0.08 ms  -
print(x[0])                  CPU 대기   202.57 ms  동기화
x[mask] (bool 인덱싱)           CPU 대기   202.09 ms  동기화
torch.nonzero(mask)          CPU 대기   201.66 ms  동기화
x[idx] (정수 인덱싱)              CPU 대기     0.06 ms  -
if x.sum() > 0:              CPU 대기   202.58 ms  동기화
torch.unique(idx)            CPU 대기   203.17 ms  동기화
x.tolist()[:1]               CPU 대기   204.41 ms  동기화
torch.cuda.synchronize()     CPU 대기   200.99 ms  동기화
```

세 번 잰 값의 중앙값이다. 결과를 이유별로 묶으면 표 1과 같다.

| 연산 | 동기화 | 이유 |
|---|---|---|
| `x + 1`, `x.sum()`, `x[idx]` | 없음 | 결과가 GPU 텐서이고 크기가 입력 모양만으로 정해진다 |
| `.item()`, `.cpu()`, `.tolist()`, `print(tensor)` | 있음 | GPU 값을 CPU 메모리로 복사한 뒤 읽는다 |
| `if x.sum() > 0:` | 있음 | `bool(tensor)`가 내부에서 `.item()`을 부른다 |
| `x[mask]`, `torch.nonzero`, `torch.unique` | 있음 | 출력 원소 수가 데이터에 달려 있어 CPU가 그 수를 알아야 출력 텐서를 할당한다 |
| `x.to("cpu", non_blocking=True)` | 없음 | 복사만 큐에 넣는다. 결과를 읽기 전에 직접 동기화해야 한다 |

_표 1. 암묵적 동기화 지점 (PyTorch 2.11, RTX 3060에서 측정)_

`.item()`의 경로는 [파이썬 프로파일링 글]({% post_url 2025-03-27-python-profiling-tools %})의 4장에서 C++ 스택으로 따라가 봤다. `.item()`은 CUDA 구현인 `_local_scalar_dense_cuda`를 거쳐 `c10::cuda::memcpy_and_sync`에 닿는다. 설치된 헤더 `torch/include/c10/cuda/CUDAFunctions.h`를 보면 이 함수의 CUDA 경로는 `cudaMemcpyAsync` 다음에 `cudaStreamSynchronize`를 부른다. 같은 헤더의 `stream_synchronize`도 `cudaStreamSynchronize`를 감싼다. 두 함수 모두 첫머리에서 동기화 디버그 모드를 확인하고 `warn_or_error_on_sync()`를 부른다. 아래 3.1절의 경고는 여기서 나온다.

`x.to("cpu", non_blocking=True)`는 0.08 ms에 돌아왔지만 이 시점의 CPU 텐서는 아직 채워지지 않았을 수 있다. 값을 읽기 전에 `torch.cuda.synchronize()`나 Event로 복사 완료를 기다려야 한다. pinned memory와 `non_blocking` 복사의 조건은 [pinned memory와 non_blocking]({% post_url 2025-04-19-pytorch-pinned-memory-non-blocking %}) 글에서 따로 다룬다.

### 3.1 set_sync_debug_mode로 찾기

연산마다 시간을 재는 대신 PyTorch에 물어볼 수도 있다. `torch.cuda.set_sync_debug_mode("warn")`을 켜면 동기화하는 CUDA 연산에서 경고가 난다. `"error"`로 두면 예외가 난다. 같은 연산 목록을 이 모드로 돌렸다(줄 끝의 `Triggered internally at ...` 경로는 `...`로 줄였다).

```python
import warnings
torch.cuda.set_sync_debug_mode("warn")
for name, fn in cases.items():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fn()
    msgs = [str(m.message).splitlines()[0] for m in w]
    print(f"{name:28s} 경고 {len(msgs)}개", ("| " + msgs[0]) if msgs else "")
torch.cuda.set_sync_debug_mode("default")
```

```text
x + 1                        경고 0개 
x.sum()                      경고 0개 
x.sum().item()               경고 1개 | called a synchronizing CUDA operation (Triggered internally at ...)
x.cpu()                      경고 1개 | called a synchronizing CUDA operation (Triggered internally at ...)
x.to('cpu', non_blocking)    경고 0개 
print(x[0])                  경고 8개 | called a synchronizing CUDA operation (Triggered internally at ...)
x[mask] (bool 인덱싱)           경고 1개 | called a synchronizing CUDA operation (Triggered internally at ...)
torch.nonzero(mask)          경고 1개 | called a synchronizing CUDA operation (Triggered internally at ...)
x[idx] (정수 인덱싱)              경고 0개 
if x.sum() > 0:              경고 1개 | called a synchronizing CUDA operation (Triggered internally at ...)
torch.unique(idx)            경고 1개 | called a synchronizing CUDA operation (Triggered internally at ...)
x.tolist()[:1]               경고 1개 | called a synchronizing CUDA operation (Triggered internally at ...)
torch.cuda.synchronize()     경고 0개 
```

시간으로 찾은 동기화 지점과 경고가 난 연산이 정확히 겹친다. 예외는 `torch.cuda.synchronize()`이다. 명시적으로 부른 동기화는 경고 대상이 아니다. `print(x[0])`은 경고가 8개 났다. 텐서를 문자열로 바꾸는 `torch/_tensor_str.py`의 `_Formatter`는 출력 형식을 정하려고 `torch.masked_select`로 유한한 값을 고른다. 이어 최솟값과 최댓값을 비교하고 원소마다 `value != torch.ceil(value)`로 정수인지 확인한다. 이 단계마다 CPU가 GPU 값을 읽는다. 원소 하나를 출력해도 동기화가 한 번으로 끝나지 않는다.

모드를 켤 때 다음 경고도 함께 나왔다.

```text
UserWarning: Synchronization debug mode is a prototype feature and does not yet detect all synchronizing operations
```

`torch/cuda/__init__.py`의 `set_sync_debug_mode` docstring에도 같은 내용이 있다. 모든 동기화 연산을 잡지는 못하며 특히 `torch.distributed`와 `torch.sparse`는 아직 대상이 아니다. 이 기능은 동기화를 찾는 보조 도구이다. 경고가 나지 않아도 동기화가 있을 수 있다.

## 4. 올바르게 재는 법

### 4.1 측정 방법 비교

같은 행렬곱을 다섯 가지 방법으로 쟀다. 큰 행렬(4096×4096, GPU 계산이 긴 경우)과 작은 행렬(256×256, launch 비용이 더 큰 경우)을 따로 본다. 모두 워밍업 10회 뒤에 쟀다.

```python
def methods(n, iters):
    a = torch.randn(n, n, device="cuda"); b = torch.randn(n, n, device="cuda")
    for _ in range(10): a @ b
    torch.cuda.synchronize()
    r = {}
    # A: 동기화 없이 perf_counter
    t0 = time.perf_counter()
    for _ in range(iters): a @ b
    r["A"] = (time.perf_counter() - t0) * 1e3 / iters
    torch.cuda.synchronize()
    # B: 루프 끝에서 한 번 synchronize
    t0 = time.perf_counter()
    for _ in range(iters): a @ b
    torch.cuda.synchronize()
    r["B"] = (time.perf_counter() - t0) * 1e3 / iters
    # C: 매 반복 synchronize (중앙값)
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize(); t0 = time.perf_counter(); a @ b; torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    r["C"] = st.median(ts)
    # D: Event 쌍 (중앙값)
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for s, e in ev:
        s.record(); a @ b; e.record()
    torch.cuda.synchronize()
    r["D"] = st.median(s.elapsed_time(e) for s, e in ev)
    # E: torch.utils.benchmark.Timer
    m = benchmark.Timer("a @ b", globals={"a": a, "b": b}).blocked_autorange(min_run_time=1.0)
    r["E"] = m.median * 1e3
    return r
```

```text
[4096x4096 fp32 행렬곱, 반복 50]
  A. perf_counter, 동기화 없음                  0.0561 ms
  B. perf_counter, 끝에 synchronize 1번      18.3726 ms
  C. perf_counter, 매번 synchronize         18.3933 ms
  D. cuda.Event 쌍                         18.3526 ms
  E. benchmark.Timer                      18.4098 ms

[256x256 fp32 행렬곱, 반복 2000]
  A. perf_counter, 동기화 없음                  0.0305 ms
  B. perf_counter, 끝에 synchronize 1번       0.0361 ms
  C. perf_counter, 매번 synchronize          0.0672 ms
  D. cuda.Event 쌍                          0.0644 ms
  E. benchmark.Timer                       0.0360 ms
```

| 방법 | 4096×4096 (ms) | 256×256 (ms) | 재는 것 |
|---|---|---|---|
| A. `perf_counter`, 동기화 없음 | 0.0561 | 0.0305 | CPU가 큐에 넣는 시간 |
| B. 루프 끝에서 `synchronize` 1번 | 18.373 | **0.0361** | 연속 실행 처리량(1회 평균) |
| C. 매번 `synchronize` | 18.393 | 0.0672 | 지연 시간 + 동기화 왕복 비용 |
| D. `torch.cuda.Event` 쌍 | **18.353** | 0.0644 | GPU 타임라인의 두 지점 사이 |
| E. `benchmark.Timer` | 18.410 | **0.0360** | 블록 단위 처리량(블록 끝에서 동기화) |

_표 2. 측정 방법별 행렬곱 1회 시간. 굵은 글씨는 4096×4096에서는 GPU 실제 시간에 가장 가까운 값, 256×256에서는 연속 실행 처리량이다._

큰 행렬에서는 A를 뺀 네 방법이 0.4% 안에서 같다. 행렬곱 하나가 18 ms이므로 동기화 비용(수십 μs)이 묻힌다. A만 300배 이상 작게 나온다.

작은 행렬에서는 방법마다 값이 갈린다. A(0.0305 ms)와 B(0.0361 ms)가 거의 같다는 것은 이 크기에서 CPU의 launch 속도가 병목이라는 뜻이다. GPU는 일이 오는 대로 끝내고 다음 일을 기다린다. B와 E의 0.036 ms는 행렬곱 커널의 시간이 아니라 "CPU가 이 연산을 1초에 몇 번 넣을 수 있는가"의 역수에 가깝다.

C는 매번 동기화하므로 launch 비용, GPU 실행, 동기화 왕복이 한 번씩 다 들어간다. D가 C와 비슷하게 큰 이유는 Event가 GPU 타임라인에 기록되기 때문이다. 시작 Event가 GPU에서 처리된 뒤 CPU가 행렬곱을 큐에 넣기까지 GPU는 놀고 있다. 그 빈 시간이 두 Event 사이에 들어간다. Event는 GPU 쪽 시간을 재지만 CPU가 병목일 때는 GPU가 기다린 시간도 함께 잰다. 커널 하나의 순수 실행 시간이 필요하면 프로파일러로 커널 단위 시간을 본다([PyTorch Profiler·Nsight Systems]({% post_url 2026-02-17-pytorch-profiler-nsight %}) 글).

무엇을 알고 싶은지에 따라 방법이 달라진다.

- "이 연산을 반복하면 1회에 얼마인가(처리량)" → B 또는 E
- "요청 하나가 들어와서 결과가 나오기까지 얼마인가(지연 시간)" → C
- "GPU 타임라인에서 이 구간이 얼마인가" → D. CPU를 멈추지 않고 여러 구간을 표시해 두었다가 나중에 한 번에 읽을 수 있다.

### 4.2 torch.cuda.Event

`torch.cuda.Event(enable_timing=True)`로 만든 Event는 `record()`를 부른 시점의 스트림 위치에 표시를 남긴다. `elapsed_time(end)`는 두 표시 사이 시간을 ms로 돌려준다. 두 Event가 모두 GPU에서 처리된 뒤에야 값을 읽을 수 있으므로, 읽기 전에 `end.synchronize()`나 `torch.cuda.synchronize()`를 부른다. `torch/cuda/streams.py`의 `Event.synchronize` docstring에 따르면 이 메서드는 `cudaEventSynchronize()`를 감싼다. `enable_timing`의 기본값은 `False`이다. 동기화 용도로만 쓰는 Event는 시간 기록을 끄는 편이 가볍기 때문이다.

Event는 기본 스트림 밖의 작업도 잴 수 있다. 여러 스트림에서 Event를 기록하고 기다리는 방법은 [CUDA Stream과 Event]({% post_url 2025-04-14-pytorch-cuda-streams-events %}) 글에서 다룬다.

### 4.3 torch.utils.benchmark.Timer

`benchmark.Timer`는 `timeit`과 같은 사용법에 GPU 동기화와 반복 횟수 결정을 더한 도구이다. 설치된 `torch/utils/benchmark/utils/timer.py`의 첫머리는 다음과 같다.

```python
if torch.accelerator.is_available():
    def timer() -> float:
        torch.accelerator.synchronize()
        return timeit.default_timer()
else:
    timer = timeit.default_timer
```

가속기가 있으면 시계를 읽을 때마다 먼저 동기화한다. `blocked_autorange()`는 문장을 여러 번 묶은 블록 단위로 재므로, 블록 경계에서만 동기화한다. 표 2에서 E가 B와 같은 값을 낸 이유이다. 그 밖에 알아 둘 동작은 두 가지이다.

- `num_threads`의 기본값은 1이다. CPU 연산을 잴 때 PyTorch의 기본 스레드 수와 달라서 `time.perf_counter()`로 잰 값과 어긋날 수 있다. 실제 학습과 같은 조건을 원하면 `num_threads=torch.get_num_threads()`를 넘긴다.
- 워밍업을 한다. `blocked_autorange`는 `_estimate_block_size`로 블록 크기를 정하면서 문장을 여러 번 돌린다. 소스 주석에는 이 단계가 워밍업을 겸한다고 적혀 있다. `timeit(number)`도 본 측정 전에 `number // 100`번(최소 2번)을 먼저 돌린다. 직접 짠 측정 루프에는 이런 장치가 없으므로 워밍업을 따로 넣는다.

### 4.4 첫 실행 비용

워밍업이 필요한 이유를 숫자로 보면 다음과 같다. 새 프로세스에서 첫 CUDA 텐서를 만드는 시간과, 4096 행렬곱의 첫 세 번을 각각 동기화해서 쟀다.

```python
t0 = time.perf_counter(); torch.cuda.init(); torch.zeros(1, device="cuda"); torch.cuda.synchronize()
ctx = (time.perf_counter() - t0) * 1e3
x = torch.randn(4096, 4096, device="cuda"); w = torch.randn(4096, 4096, device="cuda")
torch.cuda.synchronize()
cold = []
for i in range(3):
    t0 = time.perf_counter(); y = x @ w; torch.cuda.synchronize()
    cold.append((time.perf_counter() - t0) * 1e3)
```

```text
CUDA 컨텍스트 생성(첫 텐서): 125.8 ms
4096 행렬곱 1·2·3번째 호출: 77.29 ms, 19.85 ms, 17.72 ms
```

첫 CUDA 텐서는 CUDA 컨텍스트를 만들므로 125.8 ms가 걸렸다. 첫 행렬곱은 77.29 ms로, 안정된 값(약 18 ms)보다 약 59 ms 길다. 첫 행렬곱에서 cuBLAS 핸들과 작업 공간을 만들고 커널을 고르는 비용이 붙은 것으로 보인다. `torch.backends.cudnn.benchmark = True`를 켠 합성곱은 입력 모양마다 첫 호출에서 여러 알고리즘을 돌려 보고 고르므로, 첫 호출 비용이 더 크다. 시간을 잴 때는 측정 대상과 같은 모양으로 몇 번 돌린 뒤에 시작한다.

## 5. CUDA_LAUNCH_BLOCKING=1: 디버깅에 쓰는 이유와 비용

### 5.1 오류가 엉뚱한 줄에서 난다

비동기 실행은 오류 보고도 늦춘다. 커널 안에서 난 오류는 커널이 실행된 뒤에야 알 수 있다. CPU는 그때 이미 몇 줄 뒤를 달리고 있다. 범위를 벗어난 인덱스로 재현했다.

```python
# exp5_child_err.py
import torch
x = torch.randn(10, device="cuda")
i = torch.tensor([20], device="cuda")
y = x[i]                      # 실제로 잘못된 연산
z = torch.randn(1000, 1000, device="cuda")
z = z @ z
print("평균:", z.mean().item())
```

이 파일을 `CUDA_LAUNCH_BLOCKING`을 0과 1로 바꿔 subprocess로 실행하고, 트레이스백에서 이 파일의 줄과 오류 메시지만 골라 출력했다.

```text
--- CUDA_LAUNCH_BLOCKING=0 ---
File "D:\pytorch-blog-lab\13-pytorch-cuda-async-synchronize\exp5_child_err.py", line 7, in <module>
    z = z @ z
RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`
--- CUDA_LAUNCH_BLOCKING=1 ---
File "D:\pytorch-blog-lab\13-pytorch-cuda-async-synchronize\exp5_child_err.py", line 5, in <module>
    y = x[i]                      # 실제로 잘못된 연산
torch.AcceleratorError: CUDA error: device-side assert triggered
```

기본 설정에서는 잘못된 인덱싱이 아니라 그다음 행렬곱 줄에서 오류가 났다. 메시지도 cuBLAS 메모리 할당 실패로, 원인과 관계없어 보인다. 인덱싱 커널의 assert가 CUDA 컨텍스트를 오류 상태로 만들었고, 다음 CUDA 호출(cuBLAS 핸들 생성)이 그 오류를 받은 것이다. `CUDA_LAUNCH_BLOCKING=1`에서는 launch가 커널이 끝날 때까지 돌아오지 않으므로 오류가 실제 줄(`y = x[i]`)에서 정확한 메시지로 난다. 두 경우 모두 stderr 맨 앞에는 같은 assert 메시지(`IndexKernel.cu:111 ... index out of bounds`)가 찍혔다. 트레이스백만 보고 원인을 찾으면 안 되는 이유이다.

PyTorch의 CUDA semantics 문서도 디버깅 용도로 `CUDA_LAUNCH_BLOCKING=1`을 안내한다. 이 변수를 켜면 모든 커널 launch가 동기 실행이 된다. 오류 메시지가 "CUDA kernel errors might be asynchronously reported at some other API call"이라고 알려 줄 때 가장 먼저 쓰는 방법이다. 이 변수는 CUDA 초기화 전에 정해져야 하므로 셸에서 넣거나, `import torch`보다 먼저 `os.environ`에 넣는다.

### 5.2 성능 비용

6장의 학습 루프를 두 설정으로 돌린 결과는 그림 3과 표 3에 함께 정리했다. `CUDA_LAUNCH_BLOCKING=1`에서는 step 시간이 약 1.9~2.0배로 늘었다. 커널마다 CPU와 GPU가 서로를 기다리므로, 2장에서 본 "CPU launch가 GPU 실행 뒤에 숨는 효과"가 사라진다. 이 변수는 디버깅할 때만 켜고, 측정이나 학습에서는 끈다.

## 6. 학습 루프에서 불필요한 동기화 없애기

### 6.1 두 가지 흔한 동기화

학습 루프에서 동기화를 만드는 흔한 코드는 두 가지이다. 로그를 찍으려고 매 step 부르는 `loss.item()`과, 무시할 라벨을 bool 마스크로 걸러 내는 인덱싱이다. 작은 MLP(512차원 Linear 7개, 배치 256)로 두 버전을 만들었다. 라벨 `-1`을 무시할 샘플로 정했다.

```python
model = nn.Sequential(*[m for _ in range(6) for m in (nn.Linear(512, 512), nn.ReLU())], nn.Linear(512, 10)).to(dev)
opt = torch.optim.SGD(model.parameters(), lr=1e-2)   # foreach 기본값
B = 256
data = [(torch.randn(B, 512, device=dev), torch.randint(-1, 10, (B,), device=dev)) for _ in range(20)]  # -1은 무시할 라벨

def step_before(xb, yb, log):
    keep = yb >= 0
    xb, yb = xb[keep], yb[keep]              # bool 마스크 인덱싱 → 동기화
    loss = F.cross_entropy(model(xb), yb)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    log.append(loss.item())                  # 매 step .item() → 동기화

def step_after(xb, yb, log):
    loss = F.cross_entropy(model(xb), yb, ignore_index=-1)   # 마스크 대신 ignore_index
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    log.append(loss.detach())                # GPU에 쌓아 두고 N step마다 한 번에 꺼낸다
```

After 버전은 두 가지를 바꿨다.

- `cross_entropy`의 `ignore_index=-1`은 해당 샘플을 손실과 평균의 분모에서 뺀다. 마스크로 걸러 낸 뒤 평균을 내는 Before와 손실 값이 같다. 출력 모양이 데이터에 달려 있지 않으므로 동기화가 없다.
- loss는 `detach()`한 GPU 텐서로 리스트에 쌓고 50 step마다 `torch.stack(log).tolist()`로 한 번에 꺼낸다. 동기화가 300 step에 6번으로 줄어든다.

### 6.2 set_sync_debug_mode로 위치 찾기

고치기 전에 동기화가 어디서 나는지 먼저 찾았다. 경고의 파일 이름과 줄 번호를 출력하면 위치가 바로 나온다(`Triggered internally at ...`는 줄였다).

```python
torch.cuda.set_sync_debug_mode("warn")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    step_before(*data[0], [])
for m in w:
    print(f"{os.path.basename(m.filename)}:{m.lineno}: {str(m.message).splitlines()[0]}")
print("after 경고 수:", end=" ")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    step_after(*data[0], [])
print(len(w))
```

```text
exp6_train.py:12: called a synchronizing CUDA operation (Triggered internally at ...)
exp6_train.py:12: called a synchronizing CUDA operation (Triggered internally at ...)
exp6_train.py:15: called a synchronizing CUDA operation (Triggered internally at ...)
after 경고 수: 0
```

12번 줄(`xb, yb = xb[keep], yb[keep]`)에서 두 번, 15번 줄(`loss.item()`)에서 한 번이다. bool 마스크 인덱싱은 텐서마다 따로 `nonzero`를 계산하므로, 같은 마스크로 두 텐서를 거르면 동기화도 두 번 일어난다. After 버전의 step에는 경고가 없다.

### 6.3 측정

워밍업 30 step 뒤 300 step을 재는 과정을 5회 반복했다. 시간은 루프 앞뒤에서 `synchronize`하고 `perf_counter`로 쟀으므로 마지막 GPU 작업까지 포함한 처리량이다. After 버전의 시간에는 50 step마다 부르는 `.tolist()`도 들어 있다.

```python
def run(fn, steps=300, every=50):
    log, times = [], []
    for i in range(30):                      # 워밍업
        fn(*data[i % 20], log)
    torch.cuda.synchronize(); log.clear()
    t0 = time.perf_counter()
    for i in range(steps):
        fn(*data[i % 20], log)
        if fn is step_after and (i + 1) % every == 0:
            vals = torch.stack(log).tolist(); log.clear()   # 50 step마다 동기화 1번
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / steps
```

```text
CUDA_LAUNCH_BLOCKING=0 before: 2.685 ± 0.084 ms/step (5회 x 300 step)
CUDA_LAUNCH_BLOCKING=0 after : 2.290 ± 0.113 ms/step (5회 x 300 step) 
CUDA_LAUNCH_BLOCKING=1 before: 5.116 ± 0.674 ms/step (5회 x 300 step)
CUDA_LAUNCH_BLOCKING=1 after : 4.693 ± 0.468 ms/step (5회 x 300 step) 
```

| 설정 | Before (ms/step) | After (ms/step) | 변화 |
|---|---|---|---|
| `CUDA_LAUNCH_BLOCKING=0` | 2.685 ± 0.084 | **2.290 ± 0.113** | 14.7% 감소 |
| `CUDA_LAUNCH_BLOCKING=1` | 5.116 ± 0.674 | 4.693 ± 0.468 | 8.3% 감소 |

_표 3. MLP 학습 step 시간. 평균 ± 표준편차, 5회 × 300 step, FP32, 배치 256. 다른 GPU 작업과 겹치지 않게 쟀다._

![학습 step 시간](/assets/img/posts/pytorch-cuda-async-synchronize/train-step.webp)
_그림 3. 동기화를 없애면 step 시간이 2.685 ms에서 2.290 ms로 줄었다. CUDA_LAUNCH_BLOCKING=1은 두 버전 모두 약 2배 느리게 만든다. (출처: 직접 작성)_

step 시간이 14.7% 줄었다. 이 모델은 step 하나가 2 ms 남짓인 작은 모델이라 CPU의 launch 비용이 GPU 계산과 비슷하다. 동기화가 없으면 CPU가 다음 step의 커널을 미리 넣어 두므로 GPU가 쉬는 틈이 줄어든다. Before는 step마다 세 번 CPU가 GPU를 따라잡을 때까지 멈추므로, 그때마다 큐가 비고 GPU가 다음 커널을 기다린다.

이 이득의 크기는 모델에 따라 다르다. step 하나가 수백 ms인 큰 모델에서는 동기화 몇 번의 비용(수십 μs와 큐가 빈 틈)이 묻힌다. 반대로 [파이썬 프로파일링 글]({% post_url 2025-03-27-python-profiling-tools %})의 6장처럼 원소마다 `.item()`을 부르면 동기화가 step당 수백 번이 되어 그 자체가 병목이 된다. 그 글의 8장은 동기화를 한 번만 해도 프로파일러에서 `.item()`이 범인으로 보이는 착시를 다룬다. 이 글 1장의 `print`가 254 ms를 떠안은 것과 같은 현상이다.

## 7. 함정과 체크리스트

- GPU 연산을 `time.perf_counter()`나 `time.time()`으로 잴 때는 구간 앞뒤에 `torch.cuda.synchronize()`를 넣는다. 앞쪽 동기화를 빼면 이전 작업이 측정 구간에 섞인다.
- 처리량을 재는지 지연 시간을 재는지 먼저 정한다. 작은 커널에서는 표 2처럼 방법에 따라 값이 2배 가까이 다르다.
- `torch.cuda.Event`의 `elapsed_time`은 GPU 타임라인의 구간이다. CPU가 병목이면 GPU가 기다린 시간도 들어간다. 읽기 전에 끝 Event를 동기화한다.
- 워밍업을 한다. 이 환경에서 첫 CUDA 텐서는 125.8 ms, 첫 4096 행렬곱은 77.29 ms였다(안정값 약 18 ms).
- `benchmark.Timer`는 `num_threads=1`이 기본값이다.
- 암묵적 동기화: `.item()`, `.cpu()`, `.tolist()`, `print(tensor)`, `bool(tensor)`(`if tensor:`), bool 마스크 인덱싱, `torch.nonzero`, `torch.unique`. 학습 루프 안에서는 GPU 텐서로 누적하고 N step마다 한 번 꺼낸다.
- 출력 크기가 데이터에 달린 연산은 모양이 고정된 연산으로 바꿀 수 있는지 본다(`ignore_index`, `torch.where`, 마스크 곱).
- `torch.cuda.set_sync_debug_mode("warn")`으로 동기화 위치를 찾는다. 프로토타입 기능이라 모든 동기화를 잡지는 못한다.
- CUDA 오류의 트레이스백 줄은 믿지 않는다. `CUDA_LAUNCH_BLOCKING=1`로 다시 돌려 실제 줄을 찾는다. 이 설정은 학습을 약 2배 느리게 하므로 디버깅 뒤에 끈다.
- `non_blocking=True`로 CPU에 복사한 텐서는 동기화 전에 읽지 않는다.
- 동기화 없이 잰 launch 시간도 일정하지 않다. 큐가 차 있으면 launch 하나가 이 환경에서 약 14 ms 걸렸다.

## 8. 정리

PyTorch의 CUDA 연산은 CPU가 큐에 넣고 바로 돌아온다. 그래서 CPU 시계로 감싼 구간에는 GPU 시간이 들어가지 않는다. 그 시간은 다음 동기화 지점에 한꺼번에 나타난다. 이 환경에서는 행렬곱 10번이 0.698 ms로 찍혔고, 그다음 `print`가 254 ms를 떠안았다. 큐에는 약 500개까지 쌓였고 그 뒤로는 CPU가 GPU 속도로 끌려갔다.

바르게 재려면 질문에 맞는 방법을 고른다. 처리량은 루프 끝의 `synchronize`나 `benchmark.Timer`로, 지연 시간은 매번 동기화해서, GPU 구간은 `torch.cuda.Event`로 잰다. 학습 루프에서는 `.item()`과 데이터에 따라 모양이 바뀌는 연산이 동기화를 만든다. `set_sync_debug_mode`로 찾아 없앴더니 작은 모델의 step 시간이 14.7% 줄었다.

다음 글 [CUDA Stream과 Event]({% post_url 2025-04-14-pytorch-cuda-streams-events %})에서는 기본 스트림 하나의 순서를 넘어, 여러 스트림으로 계산과 데이터 전송을 겹치는 방법을 다룬다. 프로파일러로 GPU 타임라인 전체를 보는 방법은 [PyTorch Profiler·Nsight Systems]({% post_url 2026-02-17-pytorch-profiler-nsight %}) 글에 있다.

## 참고 자료

- PyTorch 문서, CUDA semantics: Asynchronous execution — <https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution>
- PyTorch 문서, `torch.cuda.synchronize` — <https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html>
- PyTorch 문서, `torch.cuda.Event` — <https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html>
- PyTorch 문서, `torch.cuda.set_sync_debug_mode` — <https://docs.pytorch.org/docs/stable/generated/torch.cuda.set_sync_debug_mode.html>
- PyTorch 문서, Benchmark Utils (`torch.utils.benchmark`) — <https://docs.pytorch.org/docs/stable/benchmark_utils.html>
- PyTorch 튜토리얼, PyTorch Benchmark — <https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html>
- PyTorch 소스, `c10/cuda/CUDAFunctions.h` (`memcpy_and_sync`, `stream_synchronize`, `warn_or_error_on_sync`) — <https://github.com/pytorch/pytorch/blob/main/c10/cuda/CUDAFunctions.h>
- PyTorch 소스, `torch/utils/benchmark/utils/timer.py` — <https://github.com/pytorch/pytorch/blob/main/torch/utils/benchmark/utils/timer.py>
- PyTorch 소스, `torch/cuda/__init__.py` (`synchronize`, `set_sync_debug_mode`) — <https://github.com/pytorch/pytorch/blob/main/torch/cuda/__init__.py>
- PyTorch 소스, `torch/cuda/streams.py` (`Event`) — <https://github.com/pytorch/pytorch/blob/main/torch/cuda/streams.py>
- NVIDIA, CUDA C++ Programming Guide: Asynchronous Concurrent Execution — <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#asynchronous-concurrent-execution>
