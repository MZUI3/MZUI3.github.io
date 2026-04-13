---
title: "[PyTorch] CUDA Stream과 Event: 연산과 데이터 전송 겹치기"
date: 2025-04-14 21:08:00 +0900
last_modified_at: 2026-04-04 16:12:00 +0900
categories: [PyTorch, Tensor & Memory]
tags: [pytorch, cuda, cuda-stream, cuda-event, record-stream, prefetch, profiler, gpu]
description: "다음 배치의 H2D 복사를 현재 배치 계산과 겹치는 데 필요한 것을 실험으로 확인한다. torch.cuda.Stream·Event·wait_stream의 의미, 동기화를 빼먹었을 때의 경쟁 상태, 캐싱 할당기 때문에 record_stream이 필요한 이유를 재현하고, 데이터 prefetcher를 만들어 step 시간과 프로파일러 타임라인으로 겹침을 확인한다."
---

> - **먼저 읽을 글**: [CUDA 비동기 실행과 synchronize]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %}), [CUDA 캐싱 할당기]({% post_url 2025-04-04-pytorch-cuda-caching-allocator %})
> - **다루는 API**: `torch.cuda.Stream`, `torch.cuda.stream`, `Stream.wait_stream`, `torch.cuda.Event`, `Event.record/wait`, `Tensor.record_stream`, `torch.profiler`
{: .prompt-tip }

> 작은 CNN을 학습하는데 step 하나가 약 13 ms 걸린다. 입력 배치(64×3×224×224, FP32)를 GPU로 옮기는 데만 3 ms가 든다. pinned memory로 바꾸고 `non_blocking=True`를 붙였지만 step 시간은 0.3 ms밖에 줄지 않았다. 복사가 GPU 쪽에서 여전히 계산 앞에 줄을 서 있기 때문이다. 다음 배치 복사를 지금 배치 계산과 동시에 돌리려면 무엇이 더 필요한지 확인한다.

[앞 글]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})은 CPU가 커널을 큐에 넣고 바로 돌아오는 비동기 실행을 다뤘다. 그 큐가 CUDA stream이다. 이 글은 큐를 두 개 이상 쓰는 법을 다룬다. 먼저 기본 스트림의 순서 보장과 스트림·이벤트 API를 확인한다. 다음으로 스트림 사이 동기화를 빼먹었을 때 생기는 경쟁 상태와, 캐싱 할당기 때문에 생기는 메모리 재사용 문제를 재현한다. 마지막으로 다음 배치를 미리 복사하는 prefetcher를 만들고 step 시간과 프로파일러 타임라인으로 겹침을 확인한다.

## 1. 기본 스트림과 순서 보장

CUDA stream은 GPU에서 차례대로 실행될 작업(커널, 메모리 복사, 이벤트 기록)의 큐이다. 같은 스트림에 들어간 작업은 넣은 순서대로 실행된다. 서로 다른 스트림의 작업 사이에는 순서가 없다. 명시적으로 동기화하지 않으면 두 스트림의 작업은 동시에 돌 수도, 아무 순서로 돌 수도 있다.

PyTorch는 장치마다 현재 스트림(current stream)을 하나 둔다. 따로 정하지 않으면 현재 스트림은 기본 스트림(default stream)이다. 모든 연산은 현재 스트림에 들어간다. 그래서 평소 코드에서는 스트림을 의식하지 않아도 순서가 맞는다.

```python
# 01_basics.py
import torch

dev = torch.device("cuda")
print("default :", torch.cuda.default_stream())
print("current :", torch.cuda.current_stream())
s = torch.cuda.Stream()
print("new     :", s)
with torch.cuda.stream(s):
    print("in with :", torch.cuda.current_stream())
print("after   :", torch.cuda.current_stream())
print("priority range (low, high):", torch.cuda.Stream.priority_range())
hp = torch.cuda.Stream(priority=-1)
print("high-prio stream priority:", hp.priority)

# 같은 스트림 안에서는 순서가 보장된다
x = torch.zeros(1, device=dev)
torch.cuda._sleep(200_000_000)   # GPU에서 약 0.1초 도는 빈 커널
x.add_(1)
print("x after sleep+add (same stream):", x.item())

# Event: 기록 시점과 완료 여부
e = torch.cuda.Event()
torch.cuda._sleep(200_000_000)
e.record()
print("event.query() right after record:", e.query())
e.synchronize()
print("event.query() after synchronize:", e.query())
```

```text
default : <torch.cuda.Stream device=cuda:0 cuda_stream=0x0>
current : <torch.cuda.Stream device=cuda:0 cuda_stream=0x0>
new     : <torch.cuda.Stream device=cuda:0 cuda_stream=0x1c9ff2a6c40>
in with : <torch.cuda.Stream device=cuda:0 cuda_stream=0x1c9ff2a6c40>
after   : <torch.cuda.Stream device=cuda:0 cuda_stream=0x0>
priority range (low, high): (0, -3)
high-prio stream priority: -1
x after sleep+add (same stream): 1.0
event.query() right after record: False
event.query() after synchronize: True
```

출력에서 네 가지를 읽을 수 있다.

- 기본 스트림의 핸들은 `0x0`이다. CUDA의 레거시 기본 스트림(NULL stream)을 그대로 쓴다는 뜻이다.
- `torch.cuda.stream(s)`는 `with` 블록 안에서만 현재 스트림을 바꾸고 블록을 나가면 원래 스트림으로 되돌린다. `torch/cuda/__init__.py`의 `StreamContext.__enter__`가 `torch.cuda.set_stream(cur_stream)`을 부르고 `__exit__`가 이전 스트림을 다시 설정한다. 그 밖의 일은 하지 않는다.
- 우선순위 범위는 `(0, -3)`이다. 숫자가 작을수록 우선순위가 높다. 높은 우선순위 스트림은 대기 중인 블록을 먼저 배정받는다. 이미 실행 중인 커널을 멈추지는 않는다.
- `torch.cuda._sleep(cycles)`는 GPU 클록 사이클 수만큼 도는 테스트용 커널이다. 이 글에서는 "오래 걸리는 커널" 대신 쓴다. 같은 스트림에서 `_sleep` 뒤에 넣은 `add_`는 반드시 `_sleep`이 끝난 뒤에 실행된다.

스트림이 매번 새로 만들어지는 것은 아니다. `torch.cuda.Stream()`은 C++의 `at::cuda::getStreamFromPool(priority)`를 부른다(`torch/csrc/cuda/Stream.cpp`). `c10/cuda/CUDAStream.cpp`를 보면 우선순위마다 `kStreamsPerPool = 32`개의 스트림을 미리 만들어 두고 돌아가며 내준다. 이 스트림들은 `kDefaultFlags = cudaStreamNonBlocking`으로 만들어진다. non-blocking 스트림은 레거시 기본 스트림과도 암묵적으로 동기화하지 않는다. 따라서 PyTorch에서 기본 스트림과 사이드 스트림 사이의 순서는 사용자가 직접 맞춰야 한다.

## 2. Stream·Event API와 스트림 사이 동기화

### 2.1 필요한 API는 네 개이다

| API | 하는 일 | CUDA 대응 |
|---|---|---|
| `with torch.cuda.stream(s):` | 블록 안의 연산을 `s`에 넣는다 | 현재 스트림 변경 |
| `e.record(s)` | `s`의 현재 위치에 표식을 남긴다 | `cudaEventRecord` |
| `e.wait(s)` / `s.wait_event(e)` | 이후 `s`에 들어갈 작업이 `e` 완료를 기다리게 한다 | `cudaStreamWaitEvent` |
| `s.wait_stream(other)` | 이후 `s`의 작업이 `other`의 지금까지 작업을 기다리게 한다 | 이벤트 기록 + 대기 |

`torch/cuda/streams.py`를 보면 `wait_stream`은 따로 구현된 기능이 아니다.

```python
# torch/cuda/streams.py (PyTorch 2.11, 발췌)
def wait_stream(self, stream):
    self.wait_event(stream.record_event())

def record_event(self, event=None):
    if event is None:
        event = Event()
    event.record(self)
    return event
```

`other` 스트림에 새 이벤트를 기록하고 자기 스트림이 그 이벤트를 기다리게 한다. 문서 주석에 적혀 있듯이 이 호출들은 CPU를 막지 않는다. "앞으로 들어올 작업"에만 조건을 건다. CPU를 기다리게 하는 것은 `Event.synchronize()`, `Stream.synchronize()`, `torch.cuda.synchronize()`이다.

이벤트는 1장의 출력처럼 `query()`로 CPU를 막지 않고 완료 여부를 확인할 수 있다. `enable_timing=True`로 만들면 `elapsed_time()`으로 두 이벤트 사이 GPU 시간을 잴 수 있다. 이 글에서 GPU 시간은 모두 이 방법으로 쟀다.

### 2.2 동기화를 빼먹으면 생기는 일

기본 스트림에서 `x`를 1로 채우고, 사이드 스트림에서 `x * 2`를 계산한다. 기본 스트림에는 `x.fill_(1.0)` 앞에 오래 걸리는 커널을 둔다. 사이드 스트림이 기본 스트림을 기다리지 않으면 `fill_`이 실행되기 전의 `x`를 읽을 수 있다.

```python
# 02_race.py
import torch

dev = torch.device("cuda")
side = torch.cuda.Stream()

def run(wait: bool):
    x = torch.zeros(1 << 20, device=dev)
    torch.cuda.synchronize()
    # 기본 스트림: 오래 걸리는 커널 뒤에 x를 1로 채운다
    torch.cuda._sleep(100_000_000)
    x.fill_(1.0)
    with torch.cuda.stream(side):
        if wait:
            side.wait_stream(torch.cuda.default_stream(dev))
        y = x * 2           # side 스트림에서 x를 읽는다
    torch.cuda.synchronize()
    return y.mean().item()

for _ in range(3):
    print("no wait_stream :", run(False))
for _ in range(3):
    print("wait_stream    :", run(True))

# Event로 같은 일을 하기
x = torch.zeros(1 << 20, device=dev)
done = torch.cuda.Event()
torch.cuda._sleep(100_000_000)
x.fill_(1.0)
done.record()                 # 기본 스트림에 기록
with torch.cuda.stream(side):
    done.wait()               # side 스트림이 이 event를 기다린다
    y = x * 2
torch.cuda.synchronize()
print("event.wait     :", y.mean().item())
```

```text
no wait_stream : 2.0
no wait_stream : 0.0
no wait_stream : 0.0
wait_stream    : 2.0
wait_stream    : 2.0
wait_stream    : 2.0
event.wait     : 2.0
```

정답은 2.0이다. `wait_stream` 없이 돌린 두 번째·세 번째 시도는 0.0을 냈다. 사이드 스트림의 곱셈이 기본 스트림의 `fill_`보다 먼저 실행되어 0으로 채워진 `x`를 읽었다. 첫 번째 시도는 우연히 2.0이 나왔다. 첫 호출에서는 곱셈 커널을 처음 불러오는 지연이 끼어 순서가 맞은 것으로 보인다. 경쟁 상태(race condition)는 이렇게 실행마다 결과가 달라서 테스트로 잡기 어렵다. `wait_stream`이나 `Event.wait`를 넣으면 세 번 모두 2.0이다.

PyTorch는 이 경우에 오류를 내지 않는다. 스트림 사이 읽기·쓰기 순서를 추적하지 않기 때문이다. 디버깅용으로 `torch.cuda._sanitizer`(CUDA Sanitizer, `TORCH_CUDA_SANITIZER=1`)가 있다. 커널마다 어떤 텐서를 읽고 썼는지 기록해 동기화 없는 접근을 보고하는 도구이다. 느리기 때문에 학습 중에 켜 두는 용도는 아니다.

## 3. 겹치기의 전제: pinned memory, copy engine, 남는 SM

스트림을 나눴다고 작업이 동시에 도는 것은 아니다. 동시에 돌려면 하드웨어 자원이 비어 있어야 한다. 겹치려는 작업이 H2D 복사와 커널이라면 조건은 두 가지이다.

1. 복사를 copy engine(DMA 엔진)이 맡아야 한다. 커널은 SM(streaming multiprocessor)이 실행한다. 두 일을 다른 하드웨어가 하므로 동시에 돌 수 있다.
2. 복사가 CPU를 막지 않아야 한다. pageable 메모리에서 복사하면 드라이버가 먼저 내부 pinned 버퍼로 옮긴 뒤 DMA를 건다. 이 과정 동안 호출은 호스트 기준 동기로 동작한다. 그래서 복사 원본은 pinned(page-locked) 메모리여야 한다. 자세한 동작은 [pinned memory와 non_blocking]({% post_url 2025-04-19-pytorch-pinned-memory-non-blocking %}) 글에서 다룬다.

이 GPU의 copy engine 수를 CUDA 런타임에 직접 물었다. PyTorch 속성에는 이 값이 없어서 `ctypes`로 `cudaDeviceGetAttribute`를 불렀다.

```python
# 00_device_attr.py
import ctypes, os, torch
torch.cuda.init()
cudart = ctypes.CDLL(os.path.join(os.path.dirname(torch.__file__), "lib", "cudart64_12.dll"))
def attr(code):
    v = ctypes.c_int()
    assert cudart.cudaDeviceGetAttribute(ctypes.byref(v), code, 0) == 0
    return v.value
print(torch.cuda.get_device_name(0))
print("asyncEngineCount (copy engines):", attr(40))     # cudaDevAttrAsyncEngineCount
print("concurrentKernels:", attr(31))                   # cudaDevAttrConcurrentKernels
print("multiProcessorCount:", attr(16))
```

```text
NVIDIA GeForce RTX 3060
asyncEngineCount (copy engines): 1
concurrentKernels: 1
multiProcessorCount: 28
```

`asyncEngineCount`가 1이다. CUDA 프로그래밍 가이드에 따르면 이 값이 1 이상이면 복사와 커널 실행을 겹칠 수 있고, 2이면 H2D와 D2H 복사끼리도 겹칠 수 있다. 이 환경(Windows WDDM 드라이버의 RTX 3060)에서는 H2D 복사와 커널은 겹치지만 H2D와 D2H는 서로 겹치지 않는다. `concurrentKernels: 1`은 여러 커널을 동시에 실행할 수 있다는 뜻이다.

### 3.1 복사와 계산 겹치기

입력 배치 하나(64×3×224×224, FP32, 36.8 MiB)를 복사하는 동안 행렬곱을 돌린다. 계산 시간을 행렬 크기와 반복 수로 조절해 복사 시간과 비슷하게 맞췄다. "순차"는 복사와 계산을 같은 스트림에 넣고, "겹치기"는 복사만 사이드 스트림에 넣는다.

```python
# 04_overlap.py (준비·측정 함수 생략)
copy_stream = torch.cuda.Stream()

def seq(src, nb):
    def f():
        g = src.to(dev, non_blocking=nb)
        compute(N_MM)
        return g
    return f

def ovl(src, nb):
    def f():
        with torch.cuda.stream(copy_stream):
            g = src.to(dev, non_blocking=nb)
        compute(N_MM)
        torch.cuda.current_stream().wait_stream(copy_stream)
        return g
    return f
```

워밍업 5회 뒤 20회 반복하면서 매회 `torch.cuda.Event(enable_timing=True)` 두 개로 GPU 시간을 쟀다. 값은 중앙값 ± 표준편차이다. 측정하는 동안 다른 GPU 작업은 돌리지 않았다.

```text
batch (64, 3, 224, 224) fp32 = 36.8 MiB, matmul 2048^2 x 1
copy pageable         3.40 ms ± 0.24  (10.6 GiB/s)
copy pinned           2.98 ms ± 0.00  (12.0 GiB/s)
compute               2.27 ms ± 0.19
seq pageable          5.60 ms ± 0.23
seq pinned            5.24 ms ± 0.09
overlap pageable      5.43 ms ± 0.22
overlap pinned        3.02 ms ± 0.08
```

다른 계산량 두 가지도 같은 방법으로 쟀다. 결과를 표로 모은다.

| 계산(FP32 행렬곱) | 복사만 (pinned) | 계산만 | 순차 (pinned) | 겹치기 (pageable) | 겹치기 (pinned) |
|---|---|---|---|---|---|
| 2048² × 1 | 2.98 ms | 2.27 ms | 5.24 ms | 5.43 ms | **3.02 ms** |
| 2048² × 2 | 2.98 ms | 4.84 ms | 7.53 ms | 7.74 ms | **4.92 ms** |
| 4096² × 3 | 2.98 ms | 56.71 ms | 59.20 ms | 59.55 ms | **57.15 ms** |

pinned 원본으로 겹치면 전체 시간이 복사와 계산 중 긴 쪽에 가까워진다. 2048² × 1에서 순차 5.24 ms는 복사+계산의 합(5.25 ms)이고, 겹치기 3.02 ms는 둘 중 긴 복사 시간(2.98 ms)과 거의 같다. pageable 원본은 사이드 스트림에 넣고 `non_blocking=True`를 붙여도 순차와 비슷하다(5.43 ms). 복사가 호스트 기준 동기 호출이라 복사가 끝나야 CPU가 계산 커널을 큐에 넣기 때문이다. 계산이 복사보다 훨씬 긴 4096² × 3에서는 겹쳐도 2 ms 남짓만 줄어든다. 겹치기로 줄일 수 있는 시간의 상한은 짧은 쪽 작업의 시간이다.

![순차 실행과 복사 스트림 겹치기 개념도](/assets/img/posts/pytorch-cuda-streams-events/overlap-concept.webp)
_그림 1. 한 스트림에서는 복사와 계산이 번갈아 줄을 서고, 복사 스트림을 따로 두면 step i 계산 중에 i+1번째 배치를 복사한다. 칸 길이는 측정값이 아닌 설명용이다. (출처: 직접 작성)_

### 3.2 커널끼리는 SM이 남을 때만 겹친다

커널 둘을 다른 스트림에 넣어도 SM을 나눠 써야 한다. 커널 하나가 SM 28개를 모두 채우면 다음 커널은 자리가 날 때까지 기다린다. 블록 하나짜리 `_sleep`, 중간 크기 행렬곱, 큰 행렬곱을 스트림 1개와 4개에 나눠 넣어 비교했다.

```python
# 06_concurrent.py (발췌)
streams = [torch.cuda.Stream() for _ in range(4)]

def f():  # nstreams == 4인 경우
    cur = torch.cuda.current_stream()
    for s in streams: s.wait_stream(cur)
    for i in range(k):
        with torch.cuda.stream(streams[i % 4]):
            op(A[i % 4])
    for s in streams: cur.wait_stream(s)
```

```text
_sleep (1 block)   x  8: 1 stream    8.89 ms | 4 streams    2.33 ms | speedup x3.81
matmul 512x512     x200: 1 stream    9.88 ms | 4 streams    9.74 ms | speedup x1.01
matmul 4096x4096   x  8: 1 stream  151.66 ms | 4 streams  153.65 ms | speedup x0.99
```

SM 하나만 쓰는 `_sleep`은 스트림 4개에서 3.81배 빨라졌다. 4096×4096 행렬곱은 커널 하나가 SM을 모두 채우므로 스트림을 나눠도 그대로이다. 512×512 행렬곱도 이득이 없었다. 200번에 9.88 ms이니 한 번에 약 0.05 ms이다. 커널이 이렇게 짧아서 GPU보다 CPU가 커널을 큐에 넣는 속도가 한계였던 것으로 보인다. 실제 학습의 커널(합성곱, 큰 행렬곱)은 대부분 GPU를 다 쓰므로 "계산을 여러 스트림으로 나누면 빨라진다"는 기대는 대개 맞지 않는다. 스트림 분리로 얻는 이득은 주로 copy engine과 SM처럼 서로 다른 하드웨어를 동시에 쓰는 데서 나온다.

## 4. 다중 스트림과 메모리 안전성: record_stream

### 4.1 캐싱 할당기는 할당한 스트림만 안다

[캐싱 할당기]({% post_url 2025-04-04-pytorch-cuda-caching-allocator %})는 해제된 블록을 `cudaFree`하지 않고 풀에 남겼다가 다음 할당에 다시 준다. 이 재사용은 스트림 단위로 나뉜다. `c10/cuda/CUDACachingAllocator.cpp`의 `get_free_block`은 크기로 블록을 찾은 뒤 `(*it)->stream != p.stream()`이면 그 블록을 쓰지 않는다. 블록은 처음 할당된 스트림에서만 재사용된다.

같은 스트림 안에서는 이것으로 충분하다. CPU에서 텐서를 해제하는 순간에 GPU가 아직 그 텐서를 읽고 있어도, 새 할당을 쓰는 작업은 같은 스트림에서 그 뒤에 실행되기 때문이다. 문제는 텐서를 할당한 스트림이 아닌 다른 스트림에서 쓸 때이다. 할당기는 그 사실을 모른다. CPU에서 텐서가 해제되면 블록이 바로 풀로 돌아가고, 할당 스트림의 다음 작업이 그 메모리를 덮어쓸 수 있다.

### 4.2 재현

기본 스트림에서 `a`(1로 채움)를 할당하고, 사이드 스트림에서 `_sleep` 뒤에 `a * 2`를 계산한다. 그리고 CPU에서 바로 `del a`를 하고 기본 스트림에서 같은 크기의 `b`를 7로 채워 할당한다.

```python
# 03_record_stream.py
import torch

dev = torch.device("cuda")
side = torch.cuda.Stream()
N = 1 << 22

def trial(use_record_stream: bool):
    torch.cuda.synchronize()
    a = torch.ones(N, device=dev)          # 기본 스트림에서 할당
    ptr_a = a.data_ptr()
    side.wait_stream(torch.cuda.default_stream())
    with torch.cuda.stream(side):
        torch.cuda._sleep(100_000_000)     # side 스트림을 잠시 붙잡는다
        out = a * 2                         # 그 뒤에 a를 읽는다
        if use_record_stream:
            a.record_stream(side)
    del a                                   # CPU 쪽에서는 a를 바로 해제
    b = torch.full((N,), 7.0, device=dev)  # 기본 스트림에서 새로 할당 → 같은 블록?
    torch.cuda.synchronize()
    return ptr_a == b.data_ptr(), out.mean().item()

for flag in (False, True):
    for _ in range(3):
        same, val = trial(flag)
        print(f"record_stream={flag!s:5}  reused_block={same!s:5}  out.mean()={val}")
```

```text
record_stream=False  reused_block=True   out.mean()=2.0
record_stream=False  reused_block=True   out.mean()=14.0
record_stream=False  reused_block=True   out.mean()=14.0
record_stream=True   reused_block=False  out.mean()=2.0
record_stream=True   reused_block=False  out.mean()=2.0
record_stream=True   reused_block=False  out.mean()=2.0
```

`record_stream` 없이는 `b`가 `a`와 같은 블록을 받았다(`reused_block=True`). 기본 스트림의 `fill`(7.0)이 사이드 스트림의 곱셈보다 먼저 실행되면서 `a`의 내용이 7로 바뀌었고, 곱셈 결과는 14.0이 되었다. 첫 시도는 2장과 같은 이유로 우연히 맞은 것으로 보인다. `a.record_stream(side)`를 부르면 `b`는 다른 블록을 받고 결과는 매번 2.0이다.

### 4.3 할당기 안에서 일어나는 일

`record_stream`은 블록의 `stream_uses` 집합에 스트림을 추가한다. 할당 스트림과 같은 스트림이면 무시한다.

```cpp
// c10/cuda/CUDACachingAllocator.cpp (PyTorch v2.11.0, 발췌)
void recordStream(Block* block, cuda::CUDAStream stream) {
  if (stream.stream() == block->stream) {
    // ignore uses on the allocation stream, since those don't require any
    // special synchronization
    return;
  }
  block->stream_uses.insert(stream);
  ...
}
```

텐서가 해제될 때 `free`는 `stream_uses`가 비어 있지 않으면 블록을 바로 풀에 돌려주지 않고 `insert_events(block)`를 부른다. `insert_events`는 `stream_uses`의 스트림마다 이벤트를 기록하고 블록의 `event_count`를 올린다. 이후 할당 경로의 `process_events`가 `cudaEventQuery`로 이벤트 완료를 확인한다. `event_count`가 0이 된 블록만 `free_block`으로 풀에 돌아간다. 4.2에서 `record_stream=True`일 때 `b`가 다른 블록을 받은 것은 이때 `a`의 블록이 아직 이벤트 대기 중이었기 때문이다.

`record_stream`의 비용은 두 가지이다. 첫째, 블록이 사이드 스트림 작업이 끝날 때까지 풀에 돌아오지 않으므로 그동안 메모리를 더 쓴다. 둘째, 해제가 비결정적인 시점으로 미뤄진다. PyTorch 문서는 이 때문에 `record_stream` 대신 할당 스트림 쪽에서 직접 동기화하는 방법도 제시한다. 다른 스트림에서 쓴 텐서를 해제하기 전에 할당 스트림이 그 스트림을 `wait_stream`으로 기다리게 하면 된다. 그러면 같은 메모리를 재사용하는 이후 작업은 자연스럽게 앞선 사용이 끝난 뒤에 실행된다.

## 5. 실전: 다음 배치를 미리 복사하는 prefetcher

### 5.1 구현

3장과 4장의 내용을 학습 루프에 적용한다. 복사 스트림에서 다음 배치를 미리 GPU로 보내고, 계산 스트림이 배치를 꺼낼 때 복사 완료를 기다린다. 배치 텐서는 복사 스트림에서 할당되고 계산 스트림에서 쓰이므로 `record_stream`이 필요하다.

```python
# common.py
class CUDAPrefetcher:
    """별도 스트림에서 다음 배치를 GPU로 미리 복사한다."""
    def __init__(self, loader, device="cuda"):
        self.it = iter(loader)
        self.device = device
        self.stream = torch.cuda.Stream(device)
        self._preload()

    def _preload(self):
        try:
            x, y = next(self.it)
        except StopIteration:
            self.batch = None
            return
        with torch.cuda.stream(self.stream):
            self.batch = (x.to(self.device, non_blocking=True),
                          y.to(self.device, non_blocking=True))

    def __iter__(self):
        return self

    def __next__(self):
        if self.batch is None:
            raise StopIteration
        cur = torch.cuda.current_stream(self.device)
        cur.wait_stream(self.stream)          # 복사가 끝난 뒤에 계산하도록
        x, y = self.batch
        x.record_stream(cur)                  # 계산 스트림이 쓴다고 할당기에 알린다
        y.record_stream(cur)
        self._preload()                        # 다음 배치 복사를 바로 걸어 둔다
        return x, y
```

`__next__` 안에서는 호출 순서가 중요하다. `wait_stream`은 지금까지 복사 스트림에 들어간 작업, 즉 이번 배치의 복사만 기다리게 한다. 그 뒤에 `_preload`로 다음 배치 복사를 건다. 순서를 바꿔 `_preload`를 먼저 부르면 계산 스트림이 다음 배치 복사까지 기다리게 되어 겹침이 사라진다. 원본 배치는 pinned 메모리여야 한다(3장). 실제 `DataLoader`에서는 `pin_memory=True`로 얻는다.

학습 루프는 로더를 감싸기만 하면 된다.

```python
# 05_prefetch.py (모델·옵티마이저 준비 생략)
def step(x, y):
    with torch.autocast("cuda", dtype=torch.float16):
        loss = lossf(model(x), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

def epoch(mode):
    if mode == "pageable":
        for x, y in pageable:
            step(x.to(dev), y.to(dev))
    elif mode == "pinned, same stream":
        for x, y in pinned:
            step(x.to(dev, non_blocking=True), y.to(dev, non_blocking=True))
    elif mode == "pinned + prefetcher":
        for x, y in CUDAPrefetcher(pinned, dev):
            step(x, y)
```

### 5.2 측정

입력은 FP32 64×3×224×224 배치 12개를 CPU 메모리에 미리 만들어 둔 것이다. `DataLoader`의 디코딩·증강 비용은 빼고 복사와 계산만 남겼다. 모델은 두 가지이다. 합성곱 3층짜리 작은 CNN은 계산이 짧아 복사 비중이 크다. torchvision `resnet18`은 계산이 길다. 학습은 AMP(FP16 autocast)로 했다. 세 방식을 번갈아 5라운드 돌렸고, 라운드마다 12 step의 평균 step 시간을 `time.perf_counter`와 `torch.cuda.synchronize()`로 쟀다. 표의 값은 5라운드의 중앙값이다.

```text
=== 05_prefetch.py small 64
model=small batch=64 fp32 input, AMP fp16, 12 steps x 5 rounds
pageable                 13.16 ms/step  (min 13.08, max 13.23)
pinned, same stream      12.84 ms/step  (min 12.82, max 12.89)
pinned + prefetcher      10.46 ms/step  (min 10.41, max 10.50)
=== 05_prefetch.py resnet18 64
model=resnet18 batch=64 fp32 input, AMP fp16, 12 steps x 5 rounds
pageable                 69.54 ms/step  (min 68.93, max 69.76)
pinned, same stream      69.28 ms/step  (min 68.54, max 69.44)
pinned + prefetcher      66.81 ms/step  (min 65.90, max 66.91)
```

| 방식 | 작은 CNN (ms/step) | resnet18 (ms/step) |
|---|---|---|
| pageable, `non_blocking=False` | 13.16 | 69.54 |
| pinned, `non_blocking=True`, 같은 스트림 | 12.84 | 69.28 |
| pinned + `CUDAPrefetcher` | **10.46** | **66.81** |

pinned memory와 `non_blocking=True`만으로는 0.3 ms 정도 줄었다. 복사가 여전히 계산과 같은 스트림에 줄을 서기 때문이다. prefetcher를 쓰면 두 모델 모두 step당 약 2.4~2.5 ms가 줄었다. 3.1에서 잰 배치 복사 시간 2.98 ms의 대부분이 계산 뒤에 숨었다. 줄어든 비율은 작은 CNN에서 19%, resnet18에서 3.6%이다. 줄어드는 절대 시간은 복사 시간으로 정해지고, 비율은 계산이 짧을수록 커진다. 계산이 수십 ms인 모델에서 데이터 복사가 병목이라면 다른 곳(디코딩, worker 수, 증강)을 먼저 의심해야 한다. 이 부분은 [DataLoader 병목 해결]({% post_url 2026-02-23-pytorch-dataloader-bottleneck %}) 글에서 다룬다.

처음에는 모델과 입력에 `channels_last`를 적용해 측정했는데 resnet18 step이 약 456 ms로 나왔다. 따로 확인해 보니 이 환경에서는 resnet18 + AMP가 NCHW에서 67.6 ms, `channels_last`에서 451.9 ms였다(`cudnn.benchmark`를 켜든 끄든 비슷했다). 원인은 이 글의 범위 밖이라 표는 NCHW로 다시 쟀다. 메모리 형식은 [contiguous와 channels_last]({% post_url 2025-04-01-pytorch-contiguous-channels-last %}) 글의 주제이다.

## 6. 프로파일러 타임라인으로 겹침 확인

step 시간이 줄었다는 것만으로는 겹침이 일어났다고 단정할 수 없다. `torch.profiler`로 CUDA 활동을 기록하고 chrome trace로 내보내면 GPU 작업마다 실행된 스트림과 시작 시각, 길이가 남는다.

```python
# 07_trace.py (모델·배치 준비 생략, 작은 CNN, batch 64, 6 step)
for fn in (naive, prefetch):
    fn(); fn()                                   # 워밍업
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    prof.export_chrome_trace(f"trace_{fn.__name__}.json")
```

trace JSON의 `traceEvents` 중 `cat`이 `kernel`, `gpu_memcpy`, `gpu_memset`인 항목에는 `args.stream`이 있다. 이 값으로 스트림별 레인을 나눠 matplotlib으로 다시 그렸다.

```python
# 08_plot_trace.py (발췌)
ev = json.load(open(path, encoding="utf-8"))["traceEvents"]
g = [e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e]
for e in g:
    copy = e["cat"] == "gpu_memcpy"
    ax.barh(lane[e["args"]["stream"]], e["dur"] / 1e3, left=(e["ts"] - t0) / 1e3, ...)
```

```text
naive streams [7] end 81.27 n_events 540
prefetch streams [7, 53] end 64.41 n_events 540
```

![프로파일러 trace로 다시 그린 GPU 타임라인](/assets/img/posts/pytorch-cuda-streams-events/timeline.webp)
_그림 2. 작은 CNN 6 step의 GPU 타임라인이다. 위는 복사(주황)와 커널(파랑)이 한 스트림에서 번갈아 실행되고, 아래는 복사가 별도 스트림에서 계산과 동시에 진행된다. (출처: 직접 작성, torch.profiler chrome trace를 다시 그림)_

trace의 스트림 번호는 CUPTI가 붙인 값이다. 기본 스트림이 7번, prefetcher의 복사 스트림이 53번으로 나왔다. PyTorch의 `stream_id`(기본 스트림 0)와는 다른 번호 체계이다.

위 그림에서는 복사 막대가 커널 막대 사이에 끼어 있다. 복사 하나가 약 2.95 ms이고 그동안 계산이 멈춘다. 아래 그림에서는 6개 배치의 복사가 처음 약 18 ms 동안 53번 스트림에서 연달아 실행된다. 7번 스트림의 커널은 첫 배치 복사가 끝난 직후부터 쉬지 않고 이어진다. 복사가 계산 앞에 몰린 이유는 CPU가 GPU보다 앞서 달리기 때문이다. 이 실험에서는 배치가 이미 메모리에 있으므로 CPU가 `_preload`를 빠르게 연달아 부르고, 복사 스트림은 계산 스트림을 기다릴 이유가 없어 복사를 쉬지 않고 진행한다. 6 step의 GPU 구간은 81.3 ms에서 64.4 ms로 줄었다. 프로파일러를 켠 상태의 값이라 5장의 step 시간과 직접 비교하지는 않는다.

이 환경에는 Nsight Systems가 설치되어 있지 않아 같은 그림을 `nsys`로 확인하지는 못했다. chrome trace는 `chrome://tracing`이나 Perfetto UI에서 바로 열어 볼 수도 있다. 프로파일러 사용법 전반은 [PyTorch Profiler·Nsight Systems]({% post_url 2026-02-17-pytorch-profiler-nsight %}) 글에서 다룬다.

## 7. 함정과 체크리스트

- **원본이 pageable이다.** 3.1에서 사이드 스트림에 넣어도 5.43 ms로 순차(5.24 ms)와 다르지 않았다. `DataLoader(pin_memory=True)`나 `tensor.pin_memory()`로 pinned 원본을 만든다.
- **복사를 계산과 같은 스트림에 넣는다.** `non_blocking=True`는 CPU를 풀어 줄 뿐 GPU의 실행 순서는 바꾸지 않는다. 5.2의 "pinned, same stream"이 이 경우이다.
- **`wait_stream`을 빼먹는다.** 2.2처럼 결과가 실행마다 달라진다. 사이드 스트림이 만든 텐서를 다른 스트림에서 쓰기 전에는 항상 `wait_stream`이나 `Event.wait`를 둔다.
- **사이드 스트림의 입력이 아직 준비되지 않았다.** 반대 방향도 마찬가지이다. 사이드 스트림에 들어가는 작업이 기본 스트림에서 만든 텐서를 읽는다면, 블록에 들어가기 전에 `side.wait_stream(torch.cuda.current_stream())`을 둔다. 3.2의 `06_concurrent.py`가 이 패턴이다.
- **`record_stream`을 빼먹는다.** 4.2처럼 해제된 블록이 다른 텐서에 재사용되어 값이 바뀐다. 할당 스트림이 아닌 스트림에서 쓴 텐서는 `record_stream`을 부르거나, 해제 전에 할당 스트림이 사용 스트림을 기다리게 한다.
- **`wait_stream`과 `_preload`의 순서를 바꾼다.** 계산 스트림이 다음 배치 복사까지 기다려 겹침이 없어진다.
- **계산을 스트림으로 나누면 빨라진다고 기대한다.** 3.2에서 행렬곱은 512×512와 4096×4096 모두 이득이 없었다. 커널이 SM을 다 쓰거나 CPU의 커널 실행 요청이 한계이면 스트림을 나눠도 빨라지지 않는다.
- **D2H 복사도 겹치려 한다.** 이 GPU는 copy engine이 1개라 H2D와 D2H가 서로 겹치지 않는다. 로그용 `.item()`·`.cpu()`는 그 자체로 CPU를 동기화시킨다([앞 글]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %}) 참고).
- **스트림을 매번 새로 만든다.** `torch.cuda.Stream()`은 우선순위별 32개짜리 풀에서 돌아가며 스트림을 내준다. 루프 안에서 계속 만들면 33번째부터는 앞의 스트림을 다시 받는다. 스트림은 한 번 만들어 두고 재사용한다.

## 8. 정리

다음 배치의 H2D 복사를 현재 배치 계산과 겹치려면 세 가지가 필요하다. pinned 메모리 원본, 계산과 다른 스트림, 그리고 두 스트림을 잇는 동기화(`wait_stream` 또는 `Event.wait`)이다. 다른 스트림에서 만든 텐서를 쓰면 캐싱 할당기가 블록을 일찍 재사용하지 않도록 `record_stream`도 불러야 한다. 이 환경에서는 prefetcher를 쓰자 36.8 MiB 배치 복사(2.98 ms) 중 step당 약 2.4 ms가 계산 뒤로 숨었다. 줄어드는 시간의 상한은 복사와 계산 중 짧은 쪽의 시간이다.

다음 글 [pinned memory와 non_blocking=True]({% post_url 2025-04-19-pytorch-pinned-memory-non-blocking %})는 3장에서 전제로 둔 pinned 메모리가 왜 필요한지, `non_blocking=True`가 언제 효과가 없는지를 다룬다.

## 참고 자료

- PyTorch 문서, CUDA semantics — Asynchronous execution, CUDA streams: <https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-streams>
- PyTorch 문서, `torch.cuda.Stream`: <https://docs.pytorch.org/docs/stable/generated/torch.cuda.Stream.html>
- PyTorch 문서, `torch.cuda.Event`: <https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html>
- PyTorch 문서, `Tensor.record_stream`: <https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html>
- PyTorch 문서, CUDA Stream Sanitizer: <https://docs.pytorch.org/docs/stable/cuda._sanitizer.html>
- PyTorch 소스 `torch/cuda/streams.py`(`Stream.wait_stream`, `Event`): <https://github.com/pytorch/pytorch/blob/v2.11.0/torch/cuda/streams.py>
- PyTorch 소스 `torch/cuda/__init__.py`(`StreamContext`): <https://github.com/pytorch/pytorch/blob/v2.11.0/torch/cuda/__init__.py>
- PyTorch 소스 `c10/cuda/CUDAStream.cpp`(스트림 풀, `cudaStreamNonBlocking`): <https://github.com/pytorch/pytorch/blob/v2.11.0/c10/cuda/CUDAStream.cpp>
- PyTorch 소스 `c10/cuda/CUDACachingAllocator.cpp`(`recordStream`, `insert_events`, `process_events`, `get_free_block`): <https://github.com/pytorch/pytorch/blob/v2.11.0/c10/cuda/CUDACachingAllocator.cpp>
- NVIDIA, CUDA C++ Programming Guide — Asynchronous Concurrent Execution: <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#asynchronous-concurrent-execution>
- NVIDIA, CUDA Runtime API — Stream Management: <https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html>
- NVIDIA Technical Blog, How to Overlap Data Transfers in CUDA C/C++: <https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/>
