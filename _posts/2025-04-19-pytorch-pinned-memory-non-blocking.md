---
title: "[PyTorch] pinned memory와 non_blocking=True: 비동기 복사가 실제로 일어나는 조건"
date: 2025-04-19 17:50:00 +0900
last_modified_at: 2026-04-04 16:12:00 +0900
categories: [PyTorch, Tensor & Memory]
tags: [pytorch, cuda, pinned-memory, non-blocking, dataloader, dma, host-to-device, memory]
description: "x.to('cuda', non_blocking=True)가 CPU를 실제로 놓아주는 조건을 pinned 여부 4가지 조합으로 재고, D2H 비동기 복사의 쓰레기 값, pin_memory() 비용, DataLoader pin 스레드, 크기별 대역폭을 RTX 3060에서 측정한다."
---

> - **먼저 읽을 글**: [CUDA 비동기 실행과 synchronize]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})
> - **다루는 API**: `Tensor.pin_memory`, `Tensor.to(non_blocking=True)`, `DataLoader(pin_memory=True)`, `torch.cuda.host_memory_stats`, `torch.cuda.set_sync_debug_mode`
{: .prompt-tip }

> 학습 루프의 `x = x.to("cuda")`를 `x.to("cuda", non_blocking=True)`로 바꿨는데 step 시간이 그대로였다. 반대로 검증 루프에서 `pred.to("cpu", non_blocking=True)`로 바꾸자 정확도가 가끔 0으로 찍혔다. 같은 인자가 한쪽에서는 아무 효과가 없고 다른 쪽에서는 결과를 망가뜨린다. 두 현상 모두 호스트 메모리가 pinned인지와 복사 방향에 달려 있다.

## 1. pageable 메모리와 pinned 메모리

`torch.randn`이나 NumPy가 만든 보통의 CPU 텐서는 **pageable 메모리**에 있다. 운영체제는 이 페이지를 디스크로 내보내거나(swap) 다른 물리 주소로 옮길 수 있다. GPU의 DMA(direct memory access) 엔진은 물리 주소를 보고 PCIe로 데이터를 읽는다. 그래서 전송 도중 페이지가 움직일 수 있는 메모리에서는 DMA가 직접 읽지 못한다.

**pinned 메모리**(page-locked 메모리)는 운영체제가 옮기지 않기로 고정한 페이지이다. CUDA에서는 `cudaHostAlloc`으로 할당하거나 `cudaHostRegister`로 기존 메모리를 고정한다. DMA 엔진은 이 영역을 CPU 도움 없이 바로 읽는다.

pageable 메모리에서 GPU로 복사하면 드라이버가 중간 단계를 하나 넣는다. CUDA Runtime API 문서의 "API synchronization behavior" 절은 pageable 메모리에서 보낼 때 드라이버가 데이터를 pinned staging 버퍼로 먼저 옮긴다고 적는다. 문서에 따르면 이 staging 복사가 끝나기 전에는 함수가 돌아오지 않는다. 그래서 pageable 원본에서 출발한 복사는 함수 이름에 Async가 붙어 있어도 CPU를 붙잡는다.

![pageable과 pinned 메모리의 H2D 경로](/assets/img/posts/pytorch-pinned-memory-non-blocking/h2d-path.webp)
_그림 1. pageable 원본은 CPU가 staging 버퍼로 먼저 복사한 뒤 DMA로 보낸다. pinned 원본은 DMA가 바로 읽는다. (출처: CUDA Runtime API 문서를 바탕으로 직접 작성)_

CUDA 문서가 정리한 규칙은 다음과 같다. 문서 스스로 "Async 접미사는 오해를 부르는 이름"이라고 쓴다.

| 복사 | `cudaMemcpy` (동기형) | `cudaMemcpyAsync` (비동기형) |
|---|---|---|
| pageable → device | 스트림 동기화 후 시작, staging 버퍼로 옮기면 반환 | 호스트 기준으로 동기일 수 있다(드라이버가 스트림 동기화 후 staging) |
| device → pageable | 복사가 끝나야 반환 | 호스트 기준으로 동기일 수 있다 |
| pinned ↔ device | 호스트 기준 동기 | 완전히 비동기 |

PyTorch는 이 위에 한 층을 더 얹는다. 다음 절에서 소스를 따라간다.

## 2. PyTorch의 복사 경로: `copy_kernel_cuda`

`Tensor.to("cuda")`는 결국 `copy_`를 부르고, CPU↔GPU 복사는 `aten/src/ATen/native/cuda/Copy.cu`의 `copy_kernel_cuda`에서 갈라진다. PyTorch 2.11.0 소스의 해당 부분은 다음과 같다(주석 일부 생략).

```cpp
// aten/src/ATen/native/cuda/Copy.cu (v2.11.0), copy_kernel_cuda 끝부분
CUDAStream stream = getCurrentCUDAStream();

if (non_blocking) {
  AT_CUDA_CHECK(cudaMemcpyAsync(dst, src, nbytes, kind, stream));
  ...
  at::getHostAllocator(at::kCUDA)->record_event(ptr, ctx, stream.unwrap());
} else {
  at::cuda::memcpy_and_sync(dst, src, nbytes, kind, stream);
}
```

`memcpy_and_sync`는 `c10/cuda/CUDAFunctions.h`에 있고, CUDA 빌드에서는 두 줄이다.

```cpp
C10_CUDA_CHECK(cudaMemcpyAsync(dst, src, nbytes, kind, stream));
C10_CUDA_CHECK(cudaStreamSynchronize(stream));
```

여기서 세 가지가 나온다.

1. `non_blocking=False`도 `cudaMemcpyAsync`를 쓴다. 차이는 뒤에 붙는 `cudaStreamSynchronize`이다. 이 동기화는 복사뿐 아니라 **현재 스트림에 먼저 쌓인 커널 전부**를 기다린다.
2. `non_blocking=True`는 PyTorch 쪽 동기화를 빼는 것뿐이다. 원본이 pageable이면 1장의 표대로 CUDA 드라이버가 여전히 CPU를 붙잡는다.
3. `non_blocking=True`이면 `record_event`로 pinned 블록에 이벤트를 단다. 복사가 끝나기 전에 텐서가 해제되어도 캐싱 host allocator가 그 블록을 다른 텐서에 다시 내주지 않게 하는 장치이다(5장).

D2H 쪽에는 한 가지가 더 있다. `aten/src/ATen/native/TensorConversions.cpp`의 `_to_copy`는 `non_blocking=True`이고 대상이 CPU이면 출력 텐서를 pinned로 만든다.

```cpp
// aten/src/ATen/native/TensorConversions.cpp (v2.11.0), _to_copy
bool pin_out =
    (non_blocking &&
     at::accelerator::isAcceleratorExcluded(self.device().type(), at::kMPS) &&
     options.device().is_cpu() && (options.layout() == c10::kStrided));
```

그래서 `gpu_tensor.to("cpu", non_blocking=True)`는 pinned 출력 버퍼를 받아 진짜 비동기 복사가 된다. 반환된 텐서는 아직 비어 있을 수 있다는 뜻이다(4장).

## 3. 4가지 조합의 CPU 반환 시간

pinned 여부 2가지와 `non_blocking` 2가지를 곱한 4가지 조합에서 256 MiB H2D 복사를 잰다. 재는 값은 두 가지이다. `.to()` 호출이 CPU로 돌아오기까지의 시간과 `torch.cuda.synchronize()`로 복사가 끝난 것까지 확인한 시간이다. GPU가 놀고 있을 때와, 앞에 행렬곱이 약 100 ms 쌓여 있을 때를 따로 잰다.

```python
# combos.py (출력 형식 코드 일부 생략)
N = 64 * 1024 * 1024                    # float32 64M개 = 256 MiB
x_pageable = torch.randn(N)
x_pinned = x_pageable.pin_memory()
print("is_pinned:", x_pageable.is_pinned(), x_pinned.is_pinned())

a = torch.randn(4096, 4096, device=dev)
def busy_gpu(n):
    for _ in range(n):
        a @ a                           # GPU에 행렬곱을 쌓는다(CPU는 바로 반환)

def trial(src, nb, busy):
    torch.cuda.synchronize()
    if busy:
        busy_gpu(K)                     # K개 = 약 100 ms 분량
    t0 = time.perf_counter()
    y = src.to(dev, non_blocking=nb)
    t1 = time.perf_counter()            # CPU가 돌아온 시각
    torch.cuda.synchronize()
    t2 = time.perf_counter()            # 복사까지 끝난 시각
    return (t1 - t0) * 1e3, (t2 - t0) * 1e3
# 조합마다 워밍업 3회 + 측정 10회, 중앙값
```

```text
is_pinned: False True
matmul 1회 24.28 ms -> 앞에 4개(약 97 ms) 쌓음

[GPU idle]  256 MiB H2D, 10회 중앙값
memory    non_blocking   CPU 반환 ms     완료 ms
pageable  False             22.480     22.52
pageable  True              23.171     23.23
pinned    False             20.639     20.69
pinned    True               0.091     20.63

[GPU busy (앞에 행렬곱 약 100 ms)]  256 MiB H2D, 10회 중앙값
memory    non_blocking   CPU 반환 ms     완료 ms
pageable  False             93.717     93.77
pageable  True              92.965     93.03
pinned    False             91.524     91.58
pinned    True               0.065     91.55
```

![4가지 조합의 CPU 반환 시간과 완료 시간](/assets/img/posts/pytorch-pinned-memory-non-blocking/combos.webp)
_그림 2. 네 조합 중 pinned + non_blocking=True만 CPU가 0.1 ms 안에 돌아온다. 나머지 셋은 복사가 끝날 때까지 CPU가 묶인다. (출처: 직접 작성)_

결과를 조합별로 읽으면 다음과 같다.

- **pageable + `non_blocking=True`**: GPU가 바쁠 때 CPU 반환이 93.0 ms이다. 앞에 쌓인 행렬곱 약 97 ms가 끝나고 복사까지 마칠 때까지 CPU가 기다렸다. CUDA 문서의 "드라이버가 스트림과 동기화한 뒤 staging한다"는 설명과 맞다. `non_blocking=True`를 붙여도 pageable 원본에서는 얻는 것이 없다.
- **pinned + `non_blocking=False`**: 원본이 pinned여도 `memcpy_and_sync`의 `cudaStreamSynchronize` 때문에 91.5 ms를 기다린다. 복사 자체는 pageable보다 약 2 ms 빠르다(GPU idle에서 20.6 ms 대 22.5 ms).
- **pinned + `non_blocking=True`**: CPU 반환이 0.07~0.09 ms이다. 복사 완료 시각은 다른 조합과 같다. 복사가 빨라진 것이 아니고, 그 시간 동안 CPU가 다른 일을 할 수 있게 된 것이다.

`non_blocking=True`의 이득은 "CPU가 GPU를 기다리지 않는다"는 데서 나온다. 그 이득을 쓰려면 CPU가 그사이 할 일(다음 배치 준비, 다음 커널 launch)이 있어야 한다. 이 측정처럼 바로 `synchronize()`를 부르면 전체 시간은 같다.

### 별도 스트림에서 연산과 겹치기

같은 스트림에 놓인 복사는 앞의 커널이 끝나야 시작한다. 복사를 연산과 GPU에서 동시에 돌리려면 다른 스트림에 올려야 한다. 스트림 자체는 [CUDA Stream과 Event]({% post_url 2025-04-14-pytorch-cuda-streams-events %})에서 다루고, 여기서는 pinned 여부가 무엇을 바꾸는지만 본다.

```python
# pin_cost.py 4절 (준비 부분 생략): 기본 스트림에 행렬곱 4개, side 스트림에 256 MiB 복사
side = torch.cuda.Stream()
dst = torch.empty(64 * MiB, device=dev)
def run(src, copy):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    compute()                            # a @ a 4회
    if copy:
        with torch.cuda.stream(side):
            dst.copy_(src, non_blocking=True)
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) * 1e3, (time.perf_counter() - t0) * 1e3
```

```text
[행렬곱 4개(기본 스트림) + 256 MiB 복사(별도 스트림), 10회 중앙값 ms]
case                      CPU 반환       전체
행렬곱만                        0.27    75.01
+ pageable 복사              21.88    75.44
+ pinned 복사                 0.34    75.66
복사만(pinned)                         20.56
```

복사만 하면 20.56 ms가 걸리는데, 행렬곱과 다른 스트림에 두면 전체 시간은 75.0 ms에서 75.4~75.7 ms로 거의 늘지 않는다. 두 경우 모두 GPU에서는 복사가 연산 뒤에 숨었다. 차이는 CPU 쪽에 있다. pageable 원본은 staging memcpy 동안 CPU를 21.88 ms 붙잡았고, pinned 원본은 0.34 ms 만에 돌려주었다. 실제 학습 루프에서는 이 21 ms 동안 CPU가 다음 커널을 launch하지 못하므로, GPU가 일을 기다리는 구간이 생길 수 있다.

## 4. D2H에서 `non_blocking=True`의 위험

GPU에서 CPU로 가는 복사는 반대 방향보다 위험하다. 2장에서 본 대로 `.to("cpu", non_blocking=True)`는 pinned 출력 버퍼를 만들고 진짜 비동기로 동작한다. 호출이 돌아온 순간 그 텐서는 아직 채워지지 않았을 수 있다.

```python
# hazards.py 1절
a = torch.randn(4096, 4096, device=dev)
def busy_gpu(n=4):
    for _ in range(n):
        a @ a                            # 약 100 ms 분량을 스트림에 쌓는다

torch.cuda.synchronize()
x = torch.empty(16 * 1024 * 1024, device=dev)   # 64 MiB
busy_gpu()
x.fill_(1.0)                             # 행렬곱 뒤에 줄 선 커널
y = x.to("cpu", non_blocking=True)       # 복사도 그 뒤에 줄 선다
print("y.is_pinned():", y.is_pinned())
print("동기화 전  y.sum() =", y.sum().item(), " y[:4] =", y[:4].tolist())
torch.cuda.synchronize()
print("동기화 후  y.sum() =", y.sum().item(), " y[:4] =", y[:4].tolist())
```

```text
y.is_pinned(): True
동기화 전  y.sum() = 0.0  y[:4] = [1.0, 1.0, 1.0, 1.0]
동기화 후  y.sum() = 16777216.0  y[:4] = [1.0, 1.0, 1.0, 1.0]
```

동기화 전 줄 하나에 두 값이 섞여 있다. `y.sum()`을 계산하는 동안에는 DMA가 아직 시작하지 않아 버퍼가 0이었다. 몇 ms 뒤 `y[:4]`를 읽을 때는 복사가 이미 끝나 1.0이 보였다. 같은 버퍼를 두 번 읽었는데 값이 다르다. 결과가 GPU 진행 상황과 CPU 코드의 타이밍에 달려 있다는 뜻이고, 이런 버그는 재현될 때도 있고 안 될 때도 있다. 정답은 16,777,216(1.0이 16M개)이다.

고치는 방법은 복사 뒤에 이벤트를 기록하고, 값을 읽기 직전에 그 이벤트만 기다리는 것이다. `torch.cuda.synchronize()`는 장치 전체를 기다리므로 다른 스트림의 일까지 막는다.

```python
# hazards.py 1절 계속: 올바른 방법
busy_gpu()
x.fill_(2.0)
y = x.to("cpu", non_blocking=True)
done = torch.cuda.Event()
done.record()
print("event.query() 직후:", done.query())
done.synchronize()
print("event.synchronize() 후 y.sum() =", y.sum().item())
```

```text
event.query() 직후: False
event.synchronize() 후 y.sum() = 33554432.0
```

`event.query()`가 `False`이므로 이 시점에는 복사가 끝나지 않았다. `event.synchronize()` 뒤에는 2.0 × 16M = 33,554,432가 정확히 나온다. 검증 루프에서 예측값을 비동기로 내려받고, 그사이 다음 배치를 GPU에 올리고, 집계 직전에 이벤트를 기다리는 구조가 이 패턴이다.

### H2D의 반대쪽 위험: 원본을 너무 일찍 고치기

H2D 방향도 pinned 원본이면 같은 종류의 위험이 있다. 호출이 돌아왔다고 DMA가 원본을 다 읽은 것이 아니다.

```python
# hazards.py 2절
torch.cuda.synchronize()
src = torch.zeros(16 * 1024 * 1024).pin_memory()
busy_gpu()
g = src.to(dev, non_blocking=True)       # 실제 DMA는 행렬곱이 끝난 뒤에 일어난다
src.fill_(7.0)                           # CPU가 바로 원본을 덮어쓴다
torch.cuda.synchronize()
print("H2D 원본을 바로 덮어쓴 경우 g.sum() =", g.sum().item(), "(기대값 0)")

# pageable 원본은 같은 코드에서도 안전하다(호출이 반환될 때 이미 복사가 끝남)
src2 = torch.zeros(16 * 1024 * 1024)
busy_gpu()
g2 = src2.to(dev, non_blocking=True)
src2.fill_(7.0)
torch.cuda.synchronize()
print("pageable 원본 g2.sum() =", g2.sum().item())
```

```text
H2D 원본을 바로 덮어쓴 경우 g.sum() = 117440512.0 (기대값 0)
pageable 원본 g2.sum() = 0.0
```

GPU에 0 대신 7.0이 16M개(117,440,512) 도착했다. 고정된 pinned 버퍼 하나를 매 step 재사용하면서 `copy_(..., non_blocking=True)`로 올리는 코드가 이 버그를 만든다. 버퍼를 둘 이상 두고 번갈아 쓰거나, 다음 step에 버퍼를 덮어쓰기 전에 이전 복사의 이벤트를 기다려야 한다. pageable 원본이 안전한 이유는 3장과 같다. CPU가 staging을 끝낼 때까지 호출이 돌아오지 않았기 때문이다.

### 숨은 동기화 찾기: sync debug mode

`torch.cuda.set_sync_debug_mode("warn")`을 켜면 PyTorch가 장치 동기화를 부르는 지점에서 경고를 낸다.

```python
# hazards.py 3절
torch.cuda.set_sync_debug_mode("warn")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    _ = torch.ones(1024).to(dev)                          # 54행: blocking H2D
    _ = torch.ones(1024).pin_memory().to(dev, non_blocking=True)   # 55행
    _ = torch.ones(1024).to(dev, non_blocking=True)       # 56행: pageable + non_blocking
    _ = x.to("cpu")                                       # 57행: blocking D2H
for i, m in enumerate(w):
    print(f"warn {i}: line {m.lineno}: {str(m.message)[:70]}")
```

```text
warn 0: line 54: called a synchronizing CUDA operation (Triggered internally at C:\acti
warn 1: line 57: called a synchronizing CUDA operation (Triggered internally at C:\acti
D:\pytorch-blog-lab\.venv\Lib\site-packages\torch\cuda\__init__.py:1270: UserWarning: Synchronization debug mode is a prototype feature and does not yet detect all synchronizing operations (Triggered internally at C:\actions-runner\_work\pytorch\pytorch\pytorch\torch\csrc\cuda\Module.cpp:1005.)
  torch._C._cuda_set_sync_debug_mode(debug_mode)
```

blocking 복사 두 줄(54행, 57행)은 잡혔다. 56행의 pageable + `non_blocking=True`는 경고가 없다. 3장에서 본 대로 이 줄도 실제로는 CPU를 붙잡지만, 붙잡는 주체가 PyTorch의 `memcpy_and_sync`가 아니라 CUDA 드라이버이기 때문이다. 경고 문구 그대로 이 모드는 프로토타입이고 모든 동기화를 잡지는 못한다. 이 도구는 "명시적 동기화 찾기"에 쓰고, pageable 원본은 `is_pinned()`로 따로 확인해야 한다. `.item()`·`print`가 만드는 암묵적 동기화와 sync debug mode의 쓰임은 [CUDA 비동기 실행과 synchronize]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})와 [파이썬 코드 프로파일링]({% post_url 2025-03-27-python-profiling-tools %})에서 다룬다.

## 5. `pin_memory()` 자체의 비용과 캐싱 host allocator

`Tensor.pin_memory()`는 `aten/src/ATen/native/Memory.cpp`에 있다. 이미 pinned이면 그대로 반환하고, 아니면 pinned allocator로 새 storage를 만든 뒤 `copy_`로 내용을 옮긴다. 즉 pin 한 번에 CPU memcpy 한 번이 들어간다. pinned allocator는 CUDA의 캐싱 host allocator(`aten/src/ATen/core/CachingHostAllocator.h`, `aten/src/ATen/cuda/CachingHostAllocator.cpp`)이다. 해제된 pinned 블록을 `cudaFreeHost`하지 않고 풀에 남겼다가 다시 쓴다. 요청 크기는 `c10::llvm::PowerOf2Ceil`로 2의 거듭제곱으로 올린다.

```python
# pin_cost.py 1절: cold(cudaHostAlloc) vs warm(캐시 재사용) vs 같은 크기 CPU memcpy
for mb in (16, 64, 256):
    x = torch.randn(mb * MiB // 4)
    t0 = time.perf_counter(); p = x.pin_memory(); cold = time.perf_counter() - t0
    del p
    # warm: 같은 크기를 5번 pin/해제한 중앙값, memcpy: buf.copy_(x) 5번 중앙값
```

```text
[pin_memory() 비용]  ms
    size     cold     warm  CPU memcpy
   16 MiB   123.33     0.36        0.64
   64 MiB    11.56     6.10        6.38
  256 MiB    42.66    27.53       27.63
```

warm 열은 같은 크기 CPU memcpy와 거의 같다. 캐시에 블록이 있으면 `pin_memory()`의 비용은 memcpy 한 번이다. cold 열은 여기에 `cudaHostAlloc`이 더해진 값이다. 256 MiB에서 약 15 ms(42.66 − 27.53), 64 MiB에서 약 5 ms가 할당에 들었다. 첫 16 MiB의 123 ms는 프로세스에서 처음 pinned 메모리를 잡는 비용까지 포함한 값으로 보인다.

캐시 재사용과 2의 거듭제곱 올림은 `torch.cuda.host_memory_stats()`로 확인할 수 있다.

```python
# pin_cost.py 2절: (num_host_alloc, allocated_bytes.current MiB, active_bytes.current MiB)
print("시작:", hstat())
x = torch.randn(129 * MiB // 4)
p = x.pin_memory()
print("129 MiB pin 후:", hstat())
del p
print("del 후:", hstat())
p = torch.randn(200 * MiB // 4).pin_memory()
print("200 MiB pin 후:", hstat(), "(256 MiB 블록 재사용)")
del p
torch._C._host_emptyCache()
print("_host_emptyCache 후:", hstat())
```

```text
[host_memory_stats]  (num_host_alloc, allocated MiB, active MiB)
시작: (3, 336, 2016)
129 MiB pin 후: (3, 336, 2272)
del 후: (3, 336, 2272)
200 MiB pin 후: (3, 336, 2528) (256 MiB 블록 재사용)
_host_emptyCache 후: (3, 0, 2528)
```

시작 시점의 336 MiB는 1절에서 만든 16·64·256 MiB 블록 3개이다. 129 MiB를 pin해도 `num_host_alloc`이 3에서 늘지 않는다. 129 MiB가 256 MiB로 올림되어 캐시에 있던 256 MiB 블록을 받았기 때문이다. 200 MiB도 같은 블록을 받는다. 반대로 말하면 129 MiB 텐서 하나가 pinned 메모리 256 MiB를 차지한다. 밑줄로 시작하는 내부 함수 `torch._C._host_emptyCache()`를 부르면 캐시가 비워져 allocated가 0이 된다.

세 번째 값 `active_bytes.current`는 `del` 뒤에도 줄지 않고 pin할 때마다 256 MiB씩 늘었다. 소스를 보면 `free()`에서 스트림 사용 기록이 없는 블록은 free list에 바로 돌려보내면서 active 통계를 줄이지 않는다. 통계를 줄이는 곳은 이벤트 처리 경로(`process_events_for_specific_size`)뿐이다. 2.11 기준으로 이 값은 현재 사용량으로 읽으면 안 되고, `allocated_bytes`와 `num_host_alloc`을 보는 편이 맞다.

### 매번 pin하면 빨라지는가

`x.pin_memory().to("cuda", non_blocking=True)`를 습관처럼 쓰는 코드가 있다. 한 번만 보낼 텐서라면 이득이 없다.

```python
# pin_cost.py 3절: 256 MiB H2D 한 번, synchronize까지, 워밍업 3회 + 10회 중앙값
x = torch.randn(64 * MiB)                # 256 MiB
xp = x.pin_memory()
print(f"pageable .to(cuda)                       {t_once(lambda: x.to(dev)):7.2f}")
print(f"pageable .pin_memory().to(nb=True)       {t_once(lambda: x.pin_memory().to(dev, non_blocking=True)):7.2f}")
print(f"미리 pin한 텐서 .to(nb=True)              {t_once(lambda: xp.to(dev, non_blocking=True)):7.2f}")
```

```text
[256 MiB H2D 한 번, 10회 중앙값 ms]
pageable .to(cuda)                         25.49
pageable .pin_memory().to(nb=True)         48.94
미리 pin한 텐서 .to(nb=True)                20.60
```

매번 pin하면 48.94 ms로 그냥 보내는 25.49 ms의 약 1.9배이다. pin하는 memcpy(약 27 ms)가 드라이버의 staging memcpy를 대신하지 못하고 그 앞에 하나 더 붙기 때문이다. 이 결과는 PyTorch 공식 튜토리얼 "A guide on good usage of non_blocking and pin_memory()"의 결론과 같다. 튜토리얼도 `pin_memory().to(non_blocking=True)`가 그냥 `to()`보다 최대 2배 느릴 수 있다고 적는다. pin이 이득이 되는 경우는 두 가지이다. 같은 pinned 버퍼를 여러 번 재사용할 때, 그리고 pin을 메인 스레드 밖(DataLoader의 pin 스레드)에서 할 때이다.

### 너무 많이 pin하면

pinned 페이지는 운영체제가 swap하거나 옮길 수 없다. CUDA Runtime API 문서는 `cudaMallocHost`·`cudaHostAlloc` 설명에서 page-locked 메모리를 지나치게 많이 잡으면 페이징에 쓸 수 있는 메모리가 줄어 시스템 성능이 떨어질 수 있다고 경고한다. 캐싱 host allocator는 해제된 블록을 돌려주지 않고 쥐고 있으며, 위에서 본 대로 2의 거듭제곱으로 올림한다. 큰 배치를 여러 크기로 pin하면 실제 텐서 크기보다 훨씬 많은 RAM이 고정될 수 있다. 이 환경(RAM 32GB, 다른 실험과 공유)에서는 시스템이 느려지는 지점까지 pin하는 실험을 하지 않았다. 측정한 것은 위의 할당 시간과 캐시 크기까지이다.

## 6. `DataLoader(pin_memory=True)`의 pin 스레드

`DataLoader(pin_memory=True, num_workers>0)`이면 메인 프로세스에 pin 전용 스레드가 하나 생긴다. `torch/utils/data/dataloader.py`의 `_MultiProcessingDataLoaderIter.__init__`이 `threading.Thread(target=_utils.pin_memory._pin_memory_loop, ...)`를 daemon으로 띄운다. 그 루프(`torch/utils/data/_utils/pin_memory.py`)는 worker 결과 큐에서 배치를 꺼내 `pin_memory()`를 부르고 메인 스레드가 읽는 큐에 넣는다.

```python
# torch/utils/data/_utils/pin_memory.py (PyTorch 2.11.0) 일부
def _pin_memory_loop(in_queue, out_queue, device_id, done_event, device) -> None:
    # This setting is thread local, and prevents the copy in pin_memory from
    # consuming all CPU cores.
    torch.set_num_threads(1)

    torch.multiprocessing._set_thread_name("pt_data_pin")
    torch.accelerator.set_device_index(device_id)
    ...
```

pin의 memcpy가 메인 스레드 밖에서 일어나므로, 5장에서 본 "pin 비용이 메인 스레드에 붙는" 문제가 사라진다. pin 스레드는 `torch.set_num_threads(1)`로 memcpy가 모든 코어를 쓰지 않게 한다. `num_workers=0`이면 스레드 없이 메인 스레드의 `_SingleProcessDataLoaderIter._next_data`가 직접 pin한다. worker 구조와 큐는 [multiprocessing 시작 방식]({% post_url 2025-03-06-python-multiprocessing-start-methods %})에서 다뤘다.

스레드가 실제로 생기는지, 배치가 pinned인지 확인하고, pin과 `non_blocking` 4가지 조합으로 작은 CNN 학습 루프의 처리량을 잰다.

```python
# dataloader_pin.py (모델 정의·출력 형식 일부 생략)
class Synth(Dataset):
    def __len__(self):
        return 64 * 40
    def __getitem__(self, i):
        return torch.full((3, 224, 224), float(i % 7)), i % 10

def run(pin, nb, workers=2):
    dl = DataLoader(Synth(), batch_size=64, num_workers=workers, pin_memory=pin,
                    persistent_workers=False)
    ...                                  # Conv 2층 + Linear 모델, SGD
    it = iter(dl)
    first = next(it)                     # 워커 시작 비용은 빼고 잰다
    names = sorted(t.name for t in threading.enumerate())
    pinned = first[0].is_pinned()
    torch.cuda.synchronize(); t0 = time.perf_counter(); n = 0
    for xb, yb in it:
        xb = xb.to("cuda", non_blocking=nb); yb = yb.to("cuda", non_blocking=nb)
        step(model, opt, xb, yb); n += 1
    torch.cuda.synchronize()
    return names, pinned, n, time.perf_counter() - t0
```

```text
pin_memory=True 일 때 스레드: ['MainThread', 'QueueFeederThread', 'QueueFeederThread', 'Thread-1 (_pin_memory_loop)']
배치 텐서 is_pinned(): True
pin_memory=False 일 때 스레드: ['MainThread', 'QueueFeederThread', 'QueueFeederThread']  is_pinned(): False

[batch 64x3x224x224 float32 (37 MiB), 39 배치, num_workers=2, 2회 평균]
pin_memory non_blocking       초  batch/s
False      False           1.61     24.2
False      True            1.55     25.1
True       False           1.22     31.9
True       True            1.12     34.8
```

`pin_memory=True`에서만 `Thread-1 (_pin_memory_loop)`이 보인다. `_set_thread_name("pt_data_pin")`은 OS 수준 스레드 이름을 바꾸는 것이라 Python의 `threading` 이름에는 나타나지 않는다.

처리량은 `pin_memory=True` + `non_blocking=True`가 34.8 batch/s로 가장 높고, 둘 다 끈 24.2 batch/s보다 약 44% 높다. `pin_memory=False`에서 `non_blocking`만 켜면 24.2 → 25.1 batch/s로 거의 변화가 없다. 3장의 pageable + `non_blocking=True` 결과와 같은 이유이다. `pin_memory=True`만 켜도 31.9 batch/s로 오른다. pinned 원본은 드라이버 staging memcpy가 없어 복사 자체가 짧아지기 때문이다. 이 측정은 모델이 작아 전송 비중이 큰 경우이다. GPU 연산이 길수록 이 차이는 작아진다. DataLoader 쪽 병목 전체는 [DataLoader 병목 해결]({% post_url 2026-02-23-pytorch-dataloader-bottleneck %})에서 다룬다.

## 7. 크기별 전송 대역폭

마지막으로 4 KiB부터 1 GiB까지 크기별로 H2D·D2H 대역폭을 잰다. 미리 할당한 uint8 버퍼에 `copy_(..., non_blocking=True)` 후 `synchronize()`까지를 `perf_counter`로 재고, 16 MiB 이하는 20회, 그 위는 6회 반복한 중앙값을 쓴다(워밍업 3회).

```python
# bandwidth.py (출력 부분 생략)
sizes = [2 ** k for k in range(12, 31, 2)]      # 4 KiB ~ 1 GiB
h_pg = torch.empty(maxn, dtype=torch.uint8); h_pg.fill_(1)
h_pin = torch.empty(maxn, dtype=torch.uint8, pin_memory=True); h_pin.fill_(1)
d = torch.empty(maxn, dtype=torch.uint8, device=dev)
for n in sizes:
    for name, h in (("pageable", h_pg), ("pinned", h_pin)):
        hs, ds = h[:n], d[:n]
        row["H2D " + name] = n / bench(lambda: ds.copy_(hs, non_blocking=True), n) / 1e9
        row["D2H " + name] = n / bench(lambda: hs.copy_(ds, non_blocking=True), n) / 1e9
```

```text
     size  H2D pageable  H2D pinned  D2H pageable  D2H pinned  (GB/s, 중앙값)
    4 KiB          0.22        0.22          0.19        0.22
   16 KiB          1.01        1.02          0.73        1.07
   64 KiB          3.13        3.64          2.19        3.84
  256 KiB          5.61        8.17          4.50        8.36
    1 MiB          7.89       11.35          6.70       11.51
    4 MiB         10.94       12.51         10.44       12.63
   16 MiB         12.15       12.86         11.56       13.06
   64 MiB         12.46       13.02         12.54       13.12
  256 MiB         12.58       13.02         12.38       13.16
 1024 MiB         12.39       13.06         11.93       13.19
```

![크기별 H2D·D2H 대역폭](/assets/img/posts/pytorch-pinned-memory-non-blocking/bandwidth.webp)
_그림 3. pinned와 pageable의 차이는 256 KiB~4 MiB 구간에서 가장 크고, 64 MiB 이상에서는 4~11% 수준으로 줄어든다. (출처: 직접 작성)_

이 측정에서 읽을 점은 세 가지이다.

- **큰 전송에서 차이는 작다**: 64 MiB 이상에서 pinned는 13.0~13.2 GB/s, pageable은 11.9~12.6 GB/s이다. 차이는 H2D 약 4~5%, D2H 약 5~11%이다. 이 GPU는 `nvidia-smi` 기준 PCIe 3.0 x16 링크이고, 이론 대역폭 약 15.75 GB/s의 83% 정도가 나왔다. 드라이버가 staging memcpy와 DMA를 겹쳐 처리하는 것으로 보인다.
- **중간 크기에서 차이가 크다**: 256 KiB에서 H2D 5.61 대 8.17 GB/s, 1 MiB에서 7.89 대 11.35 GB/s로 pinned가 약 1.45배 빠르다. 배치 하나가 수백 KiB~수 MiB인 경우(작은 이미지, 토큰 ID, 라벨) pin의 효과가 가장 크게 보이는 구간이다.
- **작은 전송은 둘 다 느리다**: 4 KiB는 0.2 GB/s로, 복사 한 번의 고정 비용(약 20 µs, launch와 synchronize 포함)이 지배한다. 작은 텐서 여러 개를 따로 보내기보다 하나로 묶어 보내는 편이 낫다.

대역폭 차이만 보면 pinned의 이득은 몇 % 수준이다. 3장과 6장의 결과는 pinned의 주된 이득이 대역폭보다 CPU를 붙잡지 않는 데 있다는 것을 보여 준다.

## 8. 함정과 체크리스트

| 상황 | 결과 | 확인·대응 |
|---|---|---|
| pageable 텐서에 `non_blocking=True` | CPU가 여전히 복사(와 앞선 커널)를 기다린다 | `x.is_pinned()` 확인, DataLoader `pin_memory=True` |
| `.to("cpu", non_blocking=True)` 직후 값 읽기 | 0이나 이전 값이 읽힌다 | 복사 뒤 `Event.record()`, 읽기 직전 `event.synchronize()` |
| pinned 버퍼 재사용 + H2D `non_blocking=True` | 덮어쓴 값이 GPU에 도착한다 | 버퍼 2개 이상 교대, 덮어쓰기 전 이벤트 대기 |
| 매 step `x.pin_memory().to(...)` | 그냥 `.to()`보다 약 1.9배 느리다(256 MiB) | pin은 DataLoader 스레드에 맡기거나 버퍼를 재사용 |
| 다양한 크기 텐서를 계속 pin | 2의 거듭제곱 올림 + 캐시로 RAM이 고정된다 | `torch.cuda.host_memory_stats()`의 `allocated_bytes` 확인 |
| `set_sync_debug_mode("warn")`으로 동기화 점검 | pageable + `non_blocking=True`는 경고가 없다 | 프로토타입 기능, `is_pinned()`를 따로 본다 |
| `host_memory_stats()`의 `active_bytes` 읽기 | 2.11에서는 해제 후에도 줄지 않는 경우가 있다 | `allocated_bytes`, `num_host_alloc`을 본다 |
| CUDA Graph capture 중 pageable 복사 | `Copy.cu`의 `TORCH_CHECK`로 오류 | capture 대상 입력은 pinned로 준비 |

## 9. 정리

- `non_blocking=True`가 CPU를 놓아주는 조건은 원본(H2D) 또는 대상(D2H)이 pinned 메모리일 때뿐이다. pageable 원본이면 CUDA 드라이버가 staging memcpy 동안 CPU를 붙잡는다. 이 환경에서 pageable + `non_blocking=True`는 앞선 커널 약 97 ms까지 기다렸다.
- `non_blocking=False`는 `cudaMemcpyAsync` 뒤에 `cudaStreamSynchronize`를 붙인 것이다. 원본이 pinned여도 현재 스트림에 쌓인 일 전체를 기다린다.
- `.to("cpu", non_blocking=True)`는 pinned 출력을 만들어 진짜 비동기가 된다. 이벤트로 기다리기 전에 읽으면 틀린 값이 나온다.
- 큰 전송의 대역폭 차이는 4~11%이고, 256 KiB~4 MiB에서 차이가 가장 크다. 학습 루프에서의 이득은 주로 CPU가 묶이지 않는 데서 나온다(작은 CNN에서 24.2 → 34.8 batch/s).

이 글의 pinned 버퍼와 이벤트를 별도 스트림과 묶은 prefetch 파이프라인은 [CUDA Stream과 Event로 연산·전송 겹치기]({% post_url 2025-04-14-pytorch-cuda-streams-events %})에 있다. 다음 글 [Autograd 계산 그래프 따라가기]({% post_url 2025-04-22-pytorch-autograd-graph-internals %})부터는 Autograd 내부로 넘어간다.

## 참고 자료

- NVIDIA, [CUDA Runtime API: API synchronization behavior](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html)
- NVIDIA, [CUDA Runtime API: Memory Management (`cudaHostAlloc`, `cudaMallocHost`)](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html)
- Vincent Moens, [A guide on good usage of non_blocking and pin_memory() in PyTorch](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html), PyTorch Tutorials
- PyTorch 문서, [torch.Tensor.pin_memory](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.pin_memory.html), [torch.cuda.host_memory_stats](https://docs.pytorch.org/docs/stable/generated/torch.cuda.host_memory_stats.html), [torch.utils.data: Memory Pinning](https://docs.pytorch.org/docs/stable/data.html#memory-pinning)
- PyTorch 소스 (v2.11.0): [aten/src/ATen/native/cuda/Copy.cu](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/Copy.cu), [c10/cuda/CUDAFunctions.h](https://github.com/pytorch/pytorch/blob/v2.11.0/c10/cuda/CUDAFunctions.h), [aten/src/ATen/native/TensorConversions.cpp](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/TensorConversions.cpp), [aten/src/ATen/native/Memory.cpp](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/Memory.cpp), [aten/src/ATen/core/CachingHostAllocator.h](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/core/CachingHostAllocator.h), [aten/src/ATen/cuda/CachingHostAllocator.cpp](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/cuda/CachingHostAllocator.cpp), [torch/utils/data/_utils/pin_memory.py](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/utils/data/_utils/pin_memory.py)
