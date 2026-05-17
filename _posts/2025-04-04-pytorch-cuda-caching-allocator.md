---
title: "[PyTorch] CUDA 캐싱 할당기: memory_allocated와 memory_reserved가 다른 이유"
date: 2025-04-04 21:55:00 +0900
last_modified_at: 2026-04-04 16:12:00 +0900
categories: [PyTorch, Tensor & Memory]
tags: [pytorch, cuda, cuda-memory, caching-allocator, memory-snapshot, gpu-memory, debugging]
description: "텐서를 지워도 nvidia-smi 사용량이 그대로인 이유를 PyTorch CUDA 캐싱 할당기의 소스 코드와 실험으로 확인한다. small/large 풀, 크기 반올림, 블록 분할과 병합, memory_stats 지표, empty_cache의 한계, 메모리 스냅샷 읽는 법을 정리한다."
mermaid: true
---

> - **먼저 읽을 글**: [파이썬 메모리 관리: 참조 카운트, 순환 GC, `__del__`]({% post_url 2025-03-09-python-memory-management-gc %})
> - **다루는 API**: `torch.cuda.memory_allocated`, `torch.cuda.memory_reserved`, `torch.cuda.max_memory_allocated`, `torch.cuda.memory_stats`, `torch.cuda.memory_summary`, `torch.cuda.empty_cache`, `torch.cuda.memory._record_memory_history`
{: .prompt-tip }

> 1 GiB짜리 텐서를 만들었다가 `del`로 지웠다. `torch.cuda.memory_allocated()`는 0으로 돌아갔는데 `nvidia-smi`의 사용량은 1 GiB 늘어난 채 그대로이다. 메모리가 새는 것인가, 아니면 누군가 일부러 들고 있는 것인가.

[파이썬 메모리 관리]({% post_url 2025-03-09-python-memory-management-gc %}) 글은 파이썬 객체가 언제 해제되는지를 다뤘다. 텐서의 참조 카운트가 0이 되면 storage가 해제된다. 그런데 이 "해제"는 GPU 메모리를 드라이버에 돌려준다는 뜻이 아니다. 블록은 PyTorch의 **CUDA 캐싱 할당기**(CUDA caching allocator)로 돌아간다. 이 글은 그다음 단계를 다룬다. 할당기가 메모리를 어떤 단위로 잡고, 어떻게 쪼개 쓰고, 언제 돌려주는지를 PyTorch 2.11의 `c10/cuda/CUDACachingAllocator.cpp`와 실험으로 확인한다.

## 1. 문제 재현: del 뒤에도 reserved와 nvidia-smi가 그대로이다

CUDA를 초기화하기 전 `nvidia-smi`의 GPU 전체 사용량을 기준으로 잡고, 1 GiB 텐서를 만들고 지우는 동안 네 가지 숫자를 출력한다. 이 컴퓨터는 Windows의 WDDM 드라이버 모드라서 `nvidia-smi`가 프로세스별 사용량을 `[N/A]`로 표시한다. 그래서 GPU 전체 `memory.used`에서 기준값을 뺀 값을 이 프로세스의 사용량으로 본다(화면 출력 등 다른 프로그램의 변화가 섞일 수 있다).

```python
# common.py (발췌)
def smi_used():
    """nvidia-smi가 보는 GPU 전체 사용량(MiB)"""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.strip().splitlines()[0])

def show(tag, base=None):
    torch.cuda.synchronize()
    a = torch.cuda.memory_allocated() / MiB
    r = torch.cuda.memory_reserved() / MiB
    m = torch.cuda.max_memory_allocated() / MiB
    s = smi_used()
    ...

# exp1_symptom.py
base = smi_used()                      # CUDA 초기화 전 GPU 전체 사용량
print(f"CUDA 초기화 전 nvidia-smi: {base} MiB")
torch.cuda.init(); torch.zeros(1, device="cuda")   # 컨텍스트 생성
show("컨텍스트 생성 직후", base)

x = torch.empty(1024 * MiB, dtype=torch.uint8, device="cuda")   # 1 GiB
show("1 GiB 텐서 할당", base)
del x
show("del x", base)
torch.cuda.empty_cache()
show("empty_cache()", base)
```

```text
CUDA 초기화 전 nvidia-smi: 210 MiB
컨텍스트 생성 직후                 allocated      0.0 | reserved      2.0 | max_alloc      0.0 | smi    320 | smi-기준     110
1 GiB 텐서 할당                allocated   1024.0 | reserved   1026.0 | max_alloc   1024.0 | smi   1344 | smi-기준    1134
del x                      allocated      0.0 | reserved   1026.0 | max_alloc   1024.0 | smi   1344 | smi-기준    1134
empty_cache()              allocated      0.0 | reserved      0.0 | max_alloc   1024.0 | smi    318 | smi-기준     108
```

네 숫자가 서로 다르게 움직인다.

- `del x` 뒤 allocated는 0이 되었지만 reserved는 1026 MiB, `nvidia-smi`는 기준보다 1134 MiB 많은 채로 남았다.
- `empty_cache()`를 부른 뒤에야 reserved가 0이 되고 `nvidia-smi`도 기준 + 108 MiB로 돌아왔다.
- `max_memory_allocated()`는 지워도 1024 MiB를 기억한다.
- reserved가 0이어도 `nvidia-smi`에는 약 110 MiB가 남는다. 이 값은 할당기가 모르는 CUDA 컨텍스트의 몫이다.

`del x` 직후 텐서 메모리는 새지 않았다. 할당기가 다음 할당에 다시 쓰려고 들고 있을 뿐이다. 이 동작은 공식 문서의 CUDA semantics 페이지에도 적혀 있다. 이렇게 하는 이유는 `cudaMalloc`·`cudaFree`가 비싸기 때문이다.

## 2. cudaMalloc과 cudaFree는 왜 피해야 하는가

PyTorch는 환경 변수 `PYTORCH_NO_CUDA_MEMORY_CACHING=1`이 있으면 캐싱을 끄고 텐서마다 `cudaMalloc`·`cudaFree`를 직접 부른다(`CUDACachingAllocator.cpp`의 `forceUncachedAllocator()`). 같은 스크립트를 두 설정으로 돌려 비용을 비교한다.

```python
# exp4_nocache.py: 같은 스크립트를 캐싱 on/off로 두 번 돌린다
def bench(nbytes, reps=200):
    ts = []
    for i in range(reps + 20):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        x = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        del x
        t1 = time.perf_counter()
        if i >= 20: ts.append((t1 - t0) * 1e6)
    return statistics.median(ts)

for n in [4 * 1024, 1 * MiB, 64 * MiB, 512 * MiB]:
    print(f"[{mode}] empty+del {n/MiB:8.3f} MiB : 중앙값 {bench(n):8.1f} us")

# 큰 행렬곱 20개를 큐에 넣는 시간(CPU)과, 이어서 synchronize를 기다린 시간을 나눠 잰다
A = torch.randn(4096, 4096, device="cuda"); B = torch.randn(4096, 4096, device="cuda")
for _ in range(3): C = A @ B
res = []
for _ in range(10):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20): C = A @ B           # 매번 64 MiB 출력을 새로 받고 이전 C를 놓는다
    t1 = time.perf_counter(); torch.cuda.synchronize(); t2 = time.perf_counter()
    res.append(((t1 - t0) * 1e3, (t2 - t1) * 1e3))
```

```text
[캐싱 켬] empty+del    0.004 MiB : 중앙값      3.0 us
[캐싱 켬] empty+del    1.000 MiB : 중앙값      2.9 us
[캐싱 켬] empty+del   64.000 MiB : 중앙값      2.7 us
[캐싱 켬] empty+del  512.000 MiB : 중앙값      2.8 us
[캐싱 켬] 행렬곱 20개 큐잉:    0.82 ms, 이어진 synchronize:  377.45 ms, 합  378.27 ms
```

```text
[캐싱 끔] empty+del    0.004 MiB : 중앙값    269.2 us
[캐싱 끔] empty+del    1.000 MiB : 중앙값    265.7 us
[캐싱 끔] empty+del   64.000 MiB : 중앙값   2534.7 us
[캐싱 끔] empty+del  512.000 MiB : 중앙값  15331.7 us
[캐싱 끔] 행렬곱 20개 큐잉:  418.52 ms, 이어진 synchronize:    0.05 ms, 합  418.56 ms
```

`empty`+`del`은 워밍업 20회 뒤 200회, 행렬곱은 워밍업 3회 뒤 10회를 반복해 중앙값을 구했고, 시간은 CPU 쪽 `time.perf_counter`로 쟀다. 할당과 해제는 GPU 커널이 아니라 호스트에서 일어나는 작업이기 때문이다. 결과를 표로 정리한다.

| 작업 | 캐싱 켬 | 캐싱 끔 | 배율 |
|---|---|---|---|
| `empty`+`del` 4 KiB | **3.0 μs** | 269.2 μs | 약 90배 |
| `empty`+`del` 1 MiB | **2.9 μs** | 265.7 μs | 약 92배 |
| `empty`+`del` 64 MiB | **2.7 μs** | 2,534.7 μs | 약 940배 |
| `empty`+`del` 512 MiB | **2.8 μs** | 15,331.7 μs | 약 5,500배 |
| 행렬곱 20개를 큐에 넣는 시간 | **0.82 ms** | 418.52 ms | - |

두 가지를 읽을 수 있다.

첫째, 캐시에서 블록을 꺼내고 돌려주는 데는 크기와 상관없이 약 3 μs가 든다. `cudaMalloc`·`cudaFree`는 작은 크기에서도 약 0.27 ms가 들었고, 크기가 커지면 늘어 512 MiB에서는 15 ms를 넘었다.

둘째, 캐싱을 끄면 비동기 실행이 깨진다. 캐싱을 켰을 때 4096×4096 행렬곱 20개는 0.82 ms 만에 큐에 들어갔고, CPU는 `synchronize()`에서 GPU가 끝나기를 377 ms 기다렸다. 캐싱을 끄자 큐에 넣는 데 418 ms가 걸렸고, `synchronize()`는 0.05 ms 만에 끝났다. `C = A @ B`를 반복할 때마다 이전 `C`가 해제되는데, 이때 부르는 `cudaFree`가 앞선 GPU 작업이 끝날 때까지 CPU를 붙잡았다고 해석할 수 있다. CPU가 GPU보다 앞서 커널을 쌓아 두는 구조가 무너지면 데이터 로딩·커널 발행과 GPU 연산이 겹치지 못한다. 비동기 실행 자체는 [CUDA 비동기 실행과 synchronize]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %}) 글에서 다룬다.

캐싱 할당기는 이 두 비용을 없애려고 한 번 받은 메모리를 드라이버에 돌려주지 않고 다시 쓴다. 그 대가가 1장에서 본 현상이다.

## 3. 할당기의 구조: 풀, 세그먼트, 블록

`CUDACachingAllocator.cpp` 첫머리의 주석이 설계를 요약한다. 요점은 다섯 가지이다.

- 할당은 스트림에 묶인다. 해제된 블록은 같은 스트림에서만 다시 쓴다.
- 요청보다 크거나 같은 블록 중 가장 작은 것을 찾는다(best-fit). 블록이 크면 쪼갠다(split). 맞는 블록이 없으면 `cudaMalloc`을 부른다.
- `cudaMalloc`이 실패하면 캐시에서 쪼개지지 않은 블록을 `cudaFree`하고 다시 시도한다.
- 1 MB 이하(small)와 초과(large) 요청은 서로 다른 풀을 쓴다. small 요청은 2 MB 버퍼에 모은다.
- 1 MB와 10 MB 사이 요청은 맞는 빈 블록이 없으면 20 MB 블록을 잡아 쪼갠다.

용어를 정리한다. **세그먼트**(segment)는 `cudaMalloc` 한 번으로 받은 연속 메모리이다. **블록**(block)은 세그먼트를 쪼갠 조각이고 텐서 하나가 블록 하나를 쓴다. `memory_reserved()`는 모든 세그먼트 크기의 합이고, `memory_allocated()`는 사용 중인 블록 크기의 합이다.

![CUDA 캐싱 할당기의 구조](/assets/img/posts/pytorch-cuda-caching-allocator/allocator-structure.webp)
_그림 1. 요청 크기는 512 B 단위로 올림되고, 크기에 따라 small 풀 또는 large 풀로 간다. 세그먼트 안의 블록은 쪼개 쓰고 해제되면 이웃 빈 블록과 합친다. (출처: CUDACachingAllocator.cpp를 바탕으로 직접 작성)_

### 3.1 크기 상수와 반올림

크기 상수는 `c10/core/AllocatorConfig.h`에 있다(PyTorch 2.11 기준).

```cpp
// "small" allocations are packed in 2 MiB blocks
constexpr size_t kSmallBuffer = 2097152;
// all sizes are rounded to at least 512 bytes
constexpr size_t kMinBlockSize = 512;
// largest "small" allocation is 1 MiB
constexpr size_t kSmallSize = 1048576;
// allocations between 1 and 10 MiB may use kLargeBuffer
constexpr size_t kMinLargeAlloc = 10485760;
// round up large allocations to 2 MiB
constexpr size_t kRoundLarge = 2097152;
```

`malloc`은 요청을 받으면 `round_size`로 크기를 올리고, `get_pool`로 풀을 고르고, 새 세그먼트가 필요할 때 쓸 크기를 `get_allocation_size`로 정한다.

```cpp
// CUDACachingAllocator.cpp (발췌)
static size_t round_size(size_t size) {
  if (size < kMinBlockSize) {
    return kMinBlockSize;
  } else {
    auto divisions = AcceleratorAllocatorConfig::roundup_power2_divisions(size);
    if (divisions > 1 && size > (kMinBlockSize * divisions)) {
      return roundup_power2_next_division(size, divisions);
    } else {
      return kMinBlockSize * ((size + kMinBlockSize - 1) / kMinBlockSize);
    }
  }
}

static size_t get_allocation_size(size_t size) {
  if (size <= kSmallSize) {
    return kSmallBuffer;
  } else if (size < kMinLargeAlloc) {
    return AcceleratorAllocatorConfig::large_segment_size();   // 기본 20 MB
  } else {
    return kRoundLarge * ((size + kRoundLarge - 1) / kRoundLarge);
  }
}
```

`roundup_power2_divisions`는 `PYTORCH_CUDA_ALLOC_CONF`로 켜는 옵션이고 기본값에서는 쓰이지 않는다. 기본 동작에서는 크기를 512 B의 배수로 올린다. 빈 캐시에서 크기별로 텐서를 하나씩 만들고 세 가지 통계가 얼마나 늘었는지 본다. `requested_bytes`는 사용자가 요청한 크기, `allocated_bytes`는 반올림된 블록 크기, `reserved_bytes`는 새로 받은 세그먼트 크기이다.

```python
# exp2_rounding.py
def st():
    s = torch.cuda.memory_stats()
    return (s["requested_bytes.all.current"], s["allocated_bytes.all.current"],
            s["reserved_bytes.all.current"])

sizes = [1, 512, 513, 4000, 1 * MiB, 1 * MiB + 1, 5 * MiB, 10 * MiB - 1, 10 * MiB, 25 * MiB + 1]
for n in sizes:
    torch.cuda.empty_cache()
    r0, a0, s0 = st()
    x = torch.empty(n, dtype=torch.uint8, device="cuda")
    r1, a1, s1 = st()
    ...
    del x
```

```text
       요청(B)    requested    allocated  reserved 증가 풀
           1            1          512    2,097,152 small
         512          512          512    2,097,152 small
         513          513        1,024    2,097,152 small
       4,000        4,000        4,096    2,097,152 small
   1,048,576    1,048,576    1,048,576    2,097,152 small
   1,048,577    1,048,577    1,049,088   20,971,520 large
   5,242,880    5,242,880    5,242,880   20,971,520 large
  10,485,759   10,485,759   10,485,760   10,485,760 large
  10,485,760   10,485,760   10,485,760   10,485,760 large
  26,214,401   26,214,401   27,262,976   27,262,976 large
```

출력이 소스의 규칙과 맞는다.

- 1 B를 요청해도 512 B 블록을 받는다. 513 B는 1,024 B, 4,000 B는 4,096 B가 된다.
- 1 MiB(1,048,576 B)까지는 small 풀이고 새 세그먼트는 2 MiB이다. 1 B만 넘어도 large 풀로 가고 20 MiB 세그먼트를 받는다.
- 10,485,759 B는 512 B 단위로 올리면 정확히 10 MiB가 되어 `kMinLargeAlloc` 조건(`size < 10 MiB`)을 벗어난다. 그래서 20 MiB가 아니라 10 MiB 세그먼트를 받았다. 풀과 세그먼트 크기를 정하기 전에 반올림부터 하기 때문이다.
- 25 MiB + 1 B는 블록 크기가 25 MiB + 512 B인데 allocated는 26 MiB이다. 세그먼트는 2 MiB 단위로 올린 26 MiB이고, 남는 1 MiB − 512 B는 다음 절의 `should_split` 조건(나머지 > 1 MiB)을 만족하지 못한다. 그래서 세그먼트를 쪼개지 않고 통째로 내주었고 allocated에 그 크기가 그대로 잡혔다.

`requested_bytes`와 `allocated_bytes`의 차이가 반올림과 쪼개지 않은 나머지에서 생기는 내부 낭비이다.

### 3.2 블록 분할과 병합

블록을 찾는 함수는 `get_free_block`이다. 풀은 `std::set`이고 비교 함수 `BlockComparatorSize`는 스트림, 크기, 주소 순으로 정렬한다. 그래서 `lower_bound` 한 번으로 같은 스트림에서 요청 이상인 가장 작은 블록을 찾는다. 찾은 블록이 크면 `should_split`이 쪼갤지 정한다.

```cpp
bool should_split(const Block* block, size_t size, bool is_expandable_segments_active) {
  ...
  size_t remaining = block->size - size;
  if (block->pool->is_small || is_expandable_segments_active) {
    return remaining >= kMinBlockSize;
  } else {
    return (size < AcceleratorAllocatorConfig::max_split_size()) &&
        (remaining > kSmallSize);
  }
}
```

small 풀은 512 B 이상 남으면 쪼갠다. large 풀은 남는 부분이 1 MiB를 넘을 때만 쪼갠다. `max_split_size`의 기본값은 `std::numeric_limits<size_t>::max()`이므로 기본 설정에서는 크기 제한이 없다. 블록이 해제되면 `free_block`이 `try_merge_blocks`를 불러, 앞뒤 이웃 블록이 비어 있으면 하나로 합친다.

100 MiB를 잡았다가 놓은 뒤 30 MiB와 60 MiB를 차례로 잡아 본다. `torch.cuda.memory_snapshot()`은 세그먼트와 그 안의 블록 목록을 돌려준다.

```python
# exp3_scenarios.py (A)
a = torch.empty(100 * MiB, dtype=torch.uint8, device="cuda"); show("A1 100MiB 할당")
del a; show("A2 del")
b = torch.empty(30 * MiB, dtype=torch.uint8, device="cuda"); show("A3 30MiB 재할당")
c = torch.empty(60 * MiB, dtype=torch.uint8, device="cuda"); show("A4 60MiB 추가")
seg = [s for s in torch.cuda.memory_snapshot() if s["segment_type"] == "large"]
for s in seg:
    print("  세그먼트", s["total_size"] // MiB, "MiB 블록:",
          [(blk["size"] // MiB, blk["state"]) for blk in s["blocks"]])
```

```text
시작                         allocated      0.0 | reserved      0.0 | max_alloc      0.0 | smi    810
A1 100MiB 할당               allocated    100.0 | reserved    100.0 | max_alloc    100.0 | smi    910
A2 del                     allocated      0.0 | reserved    100.0 | max_alloc    100.0 | smi    910
A3 30MiB 재할당               allocated     30.0 | reserved    100.0 | max_alloc    100.0 | smi    910
A4 60MiB 추가                allocated     90.0 | reserved    100.0 | max_alloc    100.0 | smi    910
  세그먼트 100 MiB 블록: [(30, 'active_allocated'), (60, 'active_allocated'), (10, 'inactive')]
```

30 MiB와 60 MiB는 새 `cudaMalloc` 없이 100 MiB 세그먼트 하나를 쪼개 썼다. reserved와 `nvidia-smi`는 100 MiB 그대로이다. 남은 10 MiB 블록은 `inactive`(비어 있는 캐시 블록) 상태이다. 이 실험의 `smi` 열이 시작부터 810 MiB인 것은 다른 프로그램이 쓰는 몫 때문이다. 증가량만 의미가 있다.

`malloc` 전체 흐름을 그림 2에 정리한다. `cudaMalloc`이 실패해도 바로 OOM을 내지 않고 캐시를 비우며 최대 두 번 더 시도한다. `memory_stats()`의 `num_alloc_retries`는 이 가운데 마지막 재시도의 횟수이다.

```mermaid
flowchart TD
    A["malloc(size)"] --> B["round_size: 512 B 배수로 올림"]
    B --> C{"get_pool: size ≤ 1 MiB?"}
    C -- 예 --> D["small 풀"]
    C -- 아니오 --> E["large 풀"]
    D --> F{"get_free_block<br/>같은 스트림 best-fit"}
    E --> F
    F -- 찾음 --> S{"should_split?"}
    S -- 예 --> S1["블록을 쪼개 나머지는 풀에 되돌림"]
    S -- 아니오 --> R["블록 반환"]
    S1 --> R
    F -- 없음 --> G["alloc_block: cudaMalloc(get_allocation_size)"]
    G -- 성공 --> S
    G -- 실패 --> H["release_available_cached_blocks<br/>필요한 만큼 캐시 블록 cudaFree 후 재시도"]
    H -- 실패 --> I["release_cached_blocks<br/>쪼개지지 않은 캐시 블록 전부 cudaFree 후 재시도"]
    I -- 실패 --> J["OutOfMemoryError"]
    H -- 성공 --> S
    I -- 성공 --> S
```
_그림 2. `DeviceCachingAllocator::malloc`의 흐름. 실패 경로에서 캐시를 단계적으로 비운다. (출처: CUDACachingAllocator.cpp를 바탕으로 직접 작성)_

## 4. 네 가지 지표: allocated, reserved, max_allocated, nvidia-smi

1장의 출력을 지표별로 정리한다.

| 지표 | 무엇을 세는가 | 1장 `del x` 직후 |
|---|---|---|
| `memory_allocated()` | 텐서가 쓰는 블록 크기의 합(반올림된 크기) | 0 MiB |
| `memory_reserved()` | 할당기가 `cudaMalloc`으로 받은 세그먼트 크기의 합 | 1026 MiB |
| `max_memory_allocated()` | allocated의 최고값. `reset_peak_memory_stats()`로 초기화 | 1024 MiB |
| `nvidia-smi` 증가량 | reserved + CUDA 컨텍스트 + 할당기 밖 메모리 | 1134 MiB |

네 값의 크기 관계는 `allocated ≤ reserved ≤ nvidia-smi 사용량`이다. 차이마다 원인이 다르다.

- reserved − allocated: 캐시에 남은 빈 블록이다. 다음 할당에 재사용된다. 1장의 2 MiB는 `torch.zeros(1)`이 만든 small 세그먼트이다.
- nvidia-smi − reserved: CUDA 컨텍스트(커널 이미지, 드라이버 자료 구조)이다. 이 환경에서는 약 110 MiB였다. 컨텍스트 크기는 GPU, 드라이버, 불러온 CUDA 라이브러리에 따라 다르다. 이 실험은 커널을 거의 부르지 않았으므로, cuBLAS·cuDNN을 쓰는 실제 학습에서는 이 몫이 더 클 수 있다.
- max_allocated: 학습 중 OOM 여유를 볼 때 쓴다. 반복 단위로 재려면 반복마다 `torch.cuda.reset_peak_memory_stats()`를 부른다.

`torch.cuda.mem_get_info()`는 드라이버가 보는 GPU 전체의 free·total을 돌려준다. 다른 프로세스의 사용량까지 포함한 값이다. OOM이 날지 판단할 때는 이 값과 reserved − allocated를 같이 본다.

## 5. memory_stats()와 memory_summary() 읽기

`memory_stats()`는 PyTorch 2.11에서 122개 키를 가진 사전을 돌려준다. 키는 `<지표>.<풀>.<통계>` 형식이다. 풀은 `all`·`small_pool`·`large_pool`, 통계는 `current`·`peak`·`allocated`(누적 할당)·`freed`(누적 해제)이다. 300 MiB 텐서 하나를 지우고 12,000 B짜리 텐서 50개를 남긴 상태에서 주요 키를 출력한다.

```python
# exp5_stats.py
x = torch.empty(300 * MiB, dtype=torch.uint8, device="cuda")
ys = [torch.empty(3000, device="cuda") for _ in range(50)]
del x
s = torch.cuda.memory_stats()
keys = ["allocated_bytes.all.current", "allocated_bytes.all.peak", "reserved_bytes.all.current",
        "requested_bytes.all.current", "active_bytes.all.current", "inactive_split_bytes.all.current",
        "allocation.all.current", "segment.all.current", "segment.small_pool.current",
        "segment.large_pool.current", "num_alloc_retries", "num_ooms", "num_device_alloc", "num_device_free"]
...
print(torch.cuda.memory_summary(abbreviated=True))
```

```text
allocated_bytes.all.current                  0.59 MiB
allocated_bytes.all.peak                   300.59 MiB
reserved_bytes.all.current                 302.00 MiB
requested_bytes.all.current                  0.57 MiB
active_bytes.all.current                     0.59 MiB
inactive_split_bytes.all.current             1.41 MiB
allocation.all.current                         50
segment.all.current                             2
segment.small_pool.current                      1
segment.large_pool.current                      1
num_alloc_retries                               0
num_ooms                                        0
num_device_alloc                                2
num_device_free                                 0
전체 키 수: 122
```

- `requested_bytes`(0.57 MiB)와 `allocated_bytes`(0.59 MiB)의 차이는 반올림 손실이다. 12,000 B 요청이 512 B 배수인 12,288 B 블록이 되었다.
- `active_bytes`는 allocated에 "해제됐지만 다른 스트림 작업이 끝나기를 기다리는 블록"을 더한 값이다. 여기서는 allocated와 같다.
- `inactive_split_bytes`(1.41 MiB)는 쪼개진 세그먼트 안의 빈 블록이다. small 세그먼트 2 MiB에서 0.59 MiB를 쓰고 남은 부분이다. 같은 세그먼트에 사용 중인 블록이 있어서 `empty_cache()`로도 돌려줄 수 없다.
- `num_device_alloc`·`num_device_free`는 실제 `cudaMalloc`·`cudaFree` 호출 횟수이다. 이 값이 학습 중 계속 늘면 할당기가 캐시를 재사용하지 못하고 있다는 신호이다.
- `num_alloc_retries`는 그림 2의 마지막 재시도까지 간 횟수이다. 0이 아니면 메모리가 빠듯하거나 단편화가 있다.

`memory_summary()`는 같은 통계를 표로 보여 준다.

```text
|===========================================================================|
|                  PyTorch CUDA memory summary, device ID 0                 |
|---------------------------------------------------------------------------|
|            CUDA OOMs: 0            |        cudaMalloc retries: 0         |
|===========================================================================|
|        Metric         | Cur Usage  | Peak Usage | Tot Alloc  | Tot Freed  |
|---------------------------------------------------------------------------|
| Allocated memory      | 614400 B   | 307800 KiB | 307800 KiB | 307200 KiB |
|---------------------------------------------------------------------------|
| Active memory         | 614400 B   | 307800 KiB | 307800 KiB | 307200 KiB |
|---------------------------------------------------------------------------|
| Requested memory      | 600000 B   | 307785 KiB | 307785 KiB | 307200 KiB |
|---------------------------------------------------------------------------|
| GPU reserved memory   | 309248 KiB | 309248 KiB | 309248 KiB |      0 B   |
|---------------------------------------------------------------------------|
| Non-releasable memory |   1448 KiB |   2047 KiB |   4083 KiB |   2635 KiB |
|---------------------------------------------------------------------------|
| Allocations           |      50    |      51    |      52    |       2    |
|---------------------------------------------------------------------------|
| Active allocs         |      50    |      51    |      52    |       2    |
|---------------------------------------------------------------------------|
| GPU reserved segments |       2    |       2    |       2    |       0    |
|---------------------------------------------------------------------------|
| Non-releasable allocs |       1    |       1    |       2    |       1    |
|---------------------------------------------------------------------------|
| Oversize allocations  |       0    |       0    |       0    |       0    |
|---------------------------------------------------------------------------|
| Oversize GPU segments |       0    |       0    |       0    |       0    |
|===========================================================================|
```

먼저 첫 줄의 `CUDA OOMs`와 `cudaMalloc retries`로 메모리 압박 여부를 본다. 그다음 `GPU reserved memory`와 `Allocated memory`의 Cur Usage 차이로 캐시 크기를 본다. `Non-releasable memory`는 `inactive_split_bytes`와 같은 값으로, 단편화의 크기를 보여 준다. `Oversize` 행은 `max_split_size_mb`를 설정했을 때만 의미가 있다. 단편화와 `PYTORCH_CUDA_ALLOC_CONF` 옵션은 [다음 글]({% post_url 2025-04-09-pytorch-cuda-memory-fragmentation %})에서 다룬다.

## 6. empty_cache()가 하는 일과 하지 않는 일

`torch.cuda.empty_cache()`는 C++의 `emptyCache` → `release_cached_blocks`를 부른다. 이 함수는 먼저 다른 스트림의 작업을 기다리는 블록의 이벤트를 동기화하고(`synchronize_and_free_events`), 이어서 `release_blocks`로 풀을 돈다.

```cpp
void release_blocks(BlockPool& pool, const std::shared_ptr<GatheredContext>& context) {
  ...
  // Frees all non-split blocks
  auto it = pool.blocks.begin();
  while (it != pool.blocks.end()) {
    Block* block = *it;
    ++it;
    if (block->expandable_segment_) {
      ...
    } else if (!block->prev && !block->next) {
      release_block(block, context);   // 여기서 cudaFree
    }
  }
}
```

`!block->prev && !block->next` 조건이 한계를 정한다. 세그먼트 전체가 한 블록으로 합쳐져 비어 있을 때만 `cudaFree`한다. 세그먼트의 작은 일부라도 텐서가 쓰고 있으면 그 세그먼트는 통째로 남는다.

```python
# exp3_scenarios.py (B)
d = torch.empty(100 * MiB, dtype=torch.uint8, device="cuda"); del d
e = torch.empty(1 * MiB + 512, dtype=torch.uint8, device="cuda")   # 100 MiB 세그먼트 앞쪽 일부
show("B1 작은 블록만 남김")
torch.cuda.empty_cache(); show("B2 empty_cache()")
del e; torch.cuda.empty_cache(); show("B3 del 후 empty_cache()")
```

```text
B1 작은 블록만 남김               allocated      1.0 | reserved    100.0 | max_alloc    100.0 | smi    910
B2 empty_cache()           allocated      1.0 | reserved    100.0 | max_alloc    100.0 | smi    910
B3 del 후 empty_cache()     allocated      0.0 | reserved      0.0 | max_alloc    100.0 | smi    810
```

1 MiB 텐서 하나 때문에 100 MiB 세그먼트가 `empty_cache()` 뒤에도 남았다. 텐서를 지운 뒤에야 세그먼트가 하나로 합쳐져 반환되었다. small 풀도 같다. 4 KiB 텐서 1000개는 2 MiB small 세그먼트 2개에 모였고, 모두 지운 뒤에야 `empty_cache()`로 돌아갔다.

```text
C1 4KiB×1000               allocated      3.9 | reserved      4.0 | max_alloc    100.0 | smi    814
  small 세그먼트 수: 2 크기: [2] MiB
C2 del                     allocated      0.0 | reserved      4.0 | max_alloc    100.0 | smi    814
C3 empty_cache+reset_peak  allocated      0.0 | reserved      0.0 | max_alloc      0.0 | smi    810
```

### 6.1 텐서를 다 지워도 남는 allocated: cuBLAS workspace

[파이썬 메모리 관리]({% post_url 2025-03-09-python-memory-management-gc %}) 글에서는 모든 텐서를 지우고 `empty_cache()`를 불러도 allocated가 17 MiB 남았다. 행렬곱을 한 번 한 뒤 같은 상황을 만든다.

```python
# exp8_leftover.py
p("시작")
A = torch.randn(4096, 4096, device="cuda"); B = torch.randn(4096, 4096, device="cuda")
C = A @ B; p("A, B, C = A @ B")
del A, B, C; p("del A, B, C")
torch.cuda.empty_cache(); p("empty_cache()")
for s in torch.cuda.memory_snapshot():
    for b in s["blocks"]:
        if b["state"] == "active_allocated":
            print("  남은 블록:", b["size"], "B, 세그먼트", s["total_size"] // MiB, "MiB", s["segment_type"])
torch._C._cuda_clearCublasWorkspaces(); p("_cuda_clearCublasWorkspaces()")
torch.cuda.empty_cache(); p("empty_cache()")
```

```text
시작                                 allocated    0.00 MiB | reserved    0.00 MiB
A, B, C = A @ B                    allocated  200.12 MiB | reserved  212.00 MiB
del A, B, C                        allocated    8.12 MiB | reserved  212.00 MiB
empty_cache()                      allocated    8.12 MiB | reserved   20.00 MiB
  남은 블록: 8519680 B, 세그먼트 20 MiB large
_cuda_clearCublasWorkspaces()      allocated    0.00 MiB | reserved   20.00 MiB
empty_cache()                      allocated    0.00 MiB | reserved    0.00 MiB
```

텐서 세 개를 지워도 8,519,680 B짜리 블록 하나가 남았고, 그 블록이 든 20 MiB 세그먼트는 `empty_cache()`로도 돌아가지 않았다. 이 크기는 cuBLAS workspace의 기본값과 같다. `aten/src/ATen/cuda/CublasHandlePool.cpp`는 `CUBLAS_WORKSPACE_CONFIG`가 없을 때 `:4096:2:16:8`, 즉 4096 KiB × 2 + 16 KiB × 8 = 8,519,680 B를 쓴다(Hopper는 32 MiB). 이 workspace를 캐싱 할당기에서 받아 핸들·스트림별로 들고 있으므로, 사용자 텐서가 없어도 allocated에 잡힌다. 내부 함수 `torch._C._cuda_clearCublasWorkspaces()`로 workspace를 놓아야 세그먼트가 비고 `empty_cache()`가 돌려준다. 앞 글에서 남은 17 MiB도 이런 라이브러리 몫일 가능성이 높지만 그 실험을 다시 추적하지는 않았다.

### 6.2 empty_cache()를 언제 부르는가

`torch/cuda/memory.py`의 docstring에는 `empty_cache()`를 불러도 PyTorch가 쓸 수 있는 메모리는 늘지 않는다고 적혀 있다. 할당기는 필요하면 스스로 캐시를 비우고 재시도하기 때문이다(그림 2). 오히려 학습 루프 안에서 부르면 다음 반복에서 같은 크기를 다시 `cudaMalloc`해야 하므로 2장의 비용을 매 반복 치른다. 의미가 있는 경우는 세 가지이다.

- 같은 GPU를 다른 프로세스와 나눠 쓰고, 이 프로세스가 당분간 메모리를 쓰지 않는다.
- 크기가 크게 다른 단계로 넘어간다(학습 → 평가, 모델 교체). 이전 단계의 세그먼트 배치가 다음 단계와 맞지 않는다.
- `nvidia-smi` 숫자로 실제 사용량을 확인하고 싶다.

`del`·`gc.collect()`·`empty_cache()`의 순서는 [파이썬 메모리 관리]({% post_url 2025-03-09-python-memory-management-gc %}) 글의 6.5절에 정리되어 있다.

## 7. 메모리 스냅샷으로 학습 1 step 보기

숫자 몇 개로는 메모리가 언제 왜 늘었는지 알기 어렵다. PyTorch에는 할당·해제 이벤트를 기록하는 API가 있다. `torch.cuda.memory._record_memory_history()`로 기록을 켜고 `_dump_snapshot()`으로 pickle 파일에 저장한다. 4층 MLP(은닉 4096, 파라미터 약 6,700만 개, FP32)에 Adam을 붙이고 배치 1024로 3 iteration을 돈다.

```python
# exp7_train_step.py
model = nn.Sequential(*[m for _ in range(4) for m in (nn.Linear(4096, 4096), nn.ReLU())]).cuda()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
x = torch.randn(1024, 4096, device="cuda"); y = torch.randn(1024, 4096, device="cuda")
torch.cuda.synchronize()

torch.cuda.memory._record_memory_history(max_entries=100000)
...
for it in range(3):
    loss = nn.functional.mse_loss(model(x), y); marks.append((f"{it+1} forward", ntrace()))
    loss.backward();                            marks.append((f"{it+1} backward", ntrace()))
    opt.step();                                 marks.append((f"{it+1} step", ntrace()))
    opt.zero_grad(set_to_none=True);            marks.append((f"{it+1} zero_grad", ntrace()))
    torch.cuda.synchronize()
    print(f"iter {it+1}: allocated {torch.cuda.memory_allocated()/MiB:7.1f} MiB, "
          f"reserved {torch.cuda.memory_reserved()/MiB:7.1f} MiB, max_alloc {torch.cuda.max_memory_allocated()/MiB:7.1f} MiB")
torch.cuda.memory._dump_snapshot("train_snapshot.pickle")
torch.cuda.memory._record_memory_history(enabled=None)
```

```text
iter 1: allocated   833.4 MiB, reserved  1468.0 MiB, max_alloc  1345.6 MiB
iter 2: allocated   833.4 MiB, reserved  1468.0 MiB, max_alloc  1345.6 MiB
iter 3: allocated   833.4 MiB, reserved  1468.0 MiB, max_alloc  1345.6 MiB
trace 항목 수: 460 Counter({'alloc': 154, 'free_requested': 134, 'free_completed': 134, 'segment_alloc': 25, 'snapshot': 13})
[W1219 03:52:08.000000000 unwind.cpp:11] Warning: record_context_cpp is not support on non-linux non-x86_64 platforms (function operator ())
```

마지막 경고는 C++ 호출 스택 기록이 Linux x86_64에서만 지원된다는 뜻이다. Windows에서도 파이썬 스택과 이벤트는 기록된다. 스냅샷의 `device_traces`에는 이벤트가 순서대로 들어 있다. `alloc`·`free_completed`로 allocated를, `segment_alloc`·`segment_free`로 reserved를 누적해 그린 것이 그림 3이다. `ntrace()`는 그 시점의 trace 길이를 재는 보조 함수이다. 이 함수가 남긴 `snapshot` 항목은 그림의 값을 바꾸지 않는다.

![학습 3 iteration 동안의 메모리 타임라인](/assets/img/posts/pytorch-cuda-caching-allocator/train-step-timeline.webp)
_그림 3. 스냅샷의 trace에서 다시 그린 allocated와 reserved. 첫 iteration에서만 reserved가 늘고, 이후에는 캐시를 재사용한다. (출처: 직접 작성)_

그림에서 다음을 읽을 수 있다.

- 시작값 288 MiB는 가중치(약 256 MiB)와 입력 `x`·`y`(32 MiB)이다.
- forward에서 활성값이 쌓이고, backward에서 gradient(약 256 MiB)가 생기면서 활성값이 풀린다.
- `opt.step()`에서 첫 iteration에만 Adam의 `exp_avg`·`exp_avg_sq`(512 MiB)가 생긴다. 계단 꼭대기가 1345.6 MiB(max_allocated)이다. Adam 상태가 이미 있는 2·3번째 iteration에도 같은 높이까지 올라가므로, 꼭대기를 만든 것은 `step()` 안의 임시 텐서로 보인다(CUDA에서 Adam의 기본 구현은 여러 텐서를 묶어 처리하는 foreach 경로이다).
- `zero_grad(set_to_none=True)`가 gradient를 지우면 allocated가 833 MiB로 내려간다. 이 값은 가중치·Adam 상태·입력에 cuBLAS workspace(6.1절)와 아직 살아 있는 `loss`가 붙든 메모리 등을 더한 것이다.
- reserved는 첫 iteration에서 1468 MiB까지 늘고 그 뒤로는 변하지 않는다. 2·3번째 iteration은 `segment_alloc` 없이 캐시만으로 돌았다. 25개 `segment_alloc`은 모두 첫 iteration에 있다.

학습 메모리를 줄이려면 max_allocated의 꼭대기를 낮춰야 한다. reserved를 `empty_cache()`로 줄여도 다음 iteration에 다시 늘어난다.

### 7.1 memory_viz로 보기

공식 도구 [pytorch.org/memory_viz](https://pytorch.org/memory_viz)에 pickle 파일을 끌어 놓으면 텐서 하나하나를 띠로 그린 Active Memory Timeline을 보여 준다. 띠를 누르면 그 텐서를 할당한 파이썬 스택이 나온다. 파일을 올리지 않고 같은 화면을 만들 수도 있다. `torch/cuda/_memory_viz.py`가 스냅샷을 담은 HTML을 만들고, 이 HTML이 같은 시각화 스크립트(`MemoryViz.js`)를 불러온다.

```bash
python -m torch.cuda._memory_viz trace_plot train_snapshot.pickle -o viz_trace.html
```

![memory_viz의 Active Memory Timeline](/assets/img/posts/pytorch-cuda-caching-allocator/memory-viz-timeline.webp)
_그림 4. 같은 스냅샷을 memory_viz의 Active Memory Timeline으로 본 화면. 아래쪽 넓은 띠가 가중치와 입력이고, 첫 step에서 생긴 Adam 상태가 이후 계속 남는다. (출처: 직접 작성, torch.cuda._memory_viz로 생성한 화면 캡처)_

그림 4는 allocated만 그린다. 위쪽 드롭다운에서 Allocator State History를 고르면 세그먼트와 그 안의 블록 상태를 시간 순으로 볼 수 있다. 단편화를 진단할 때는 이 화면이 유용하다.

기록에는 비용이 든다. 이벤트마다 스택을 수집하므로 학습 전체가 아니라 문제 구간의 몇 iteration만 기록한다. `max_entries`는 보관할 이벤트 수의 상한이다.

## 8. 스트림별 풀

3장에서 본 할당기 주석에 따르면 해제된 블록은 같은 스트림에서만 다시 쓴다. 다른 스트림에서 할당하고 지운 블록을 기본 스트림이 쓸 수 있는지 본다.

```python
# exp6_streams.py
side = torch.cuda.Stream()
show("시작")
with torch.cuda.stream(side):
    a = torch.empty(200 * MiB, dtype=torch.uint8, device="cuda")   # side 스트림 풀에서 할당
del a; show("side에서 200MiB 할당 후 del")
b = torch.empty(200 * MiB, dtype=torch.uint8, device="cuda")       # 기본 스트림
show("기본 스트림에서 200MiB 할당")
for s in torch.cuda.memory_snapshot():
    if s["segment_type"] == "large":
        print("  세그먼트", s["total_size"] // MiB, "MiB, stream", hex(s["stream"]),
              [blk["state"] for blk in s["blocks"]])
```

```text
시작                         allocated      0.0 | reserved      0.0 | max_alloc      0.0 | smi    822
side에서 200MiB 할당 후 del     allocated      0.0 | reserved    200.0 | max_alloc    200.0 | smi   1022
기본 스트림에서 200MiB 할당         allocated    200.0 | reserved    400.0 | max_alloc    200.0 | smi   1222
  세그먼트 200 MiB, stream 0x1d77cff0080 ['inactive']
  세그먼트 200 MiB, stream 0x0 ['active_allocated']
```

side 스트림의 200 MiB 블록이 비어 있는데도 기본 스트림은 새 200 MiB 세그먼트를 받았고 reserved는 400 MiB가 되었다. `BlockComparatorSize`가 스트림을 먼저 비교하고 `get_free_block`이 다른 스트림의 블록을 건너뛰기 때문이다. 이 규칙 덕분에 할당기는 스트림 간 동기화 없이 블록을 재사용할 수 있다. 같은 스트림의 작업은 순서대로 실행되므로, 이전 텐서를 쓰는 커널이 끝나기 전에 새 텐서가 같은 주소에 써도 안전하다.

반대로 텐서를 만든 스트림과 다른 스트림에서 텐서를 쓰면 할당기는 그 사실을 모른다. 텐서가 해제되는 순간 블록은 만든 스트림의 풀로 돌아가고, 다른 스트림의 커널이 아직 읽고 있는 주소를 새 텐서가 덮어쓸 수 있다. 이것을 막는 API가 `Tensor.record_stream()`이다. `DeviceCachingAllocator::free`는 블록의 `stream_uses`가 비어 있지 않으면 `insert_events`로 이벤트를 걸고, 이벤트가 끝날 때까지 블록을 풀에 넣지 않는다. 스트림과 `record_stream`의 쓰임은 [CUDA Stream과 Event]({% post_url 2025-04-14-pytorch-cuda-streams-events %}) 글에서 다룬다.

## 9. 함정과 체크리스트

- `nvidia-smi`로 PyTorch 메모리 사용량을 판단하지 않는다. reserved와 CUDA 컨텍스트가 섞인 값이다. 텐서가 쓰는 양은 `memory_allocated()`, 할당기가 잡은 양은 `memory_reserved()`로 본다.
- Windows의 WDDM 모드에서는 `nvidia-smi`가 프로세스별 사용량을 `[N/A]`로 보여 준다. GPU 전체 사용량이나 `torch.cuda.mem_get_info()`로 본다.
- 학습 루프에서 `empty_cache()`를 매번 부르지 않는다. 2장의 `cudaMalloc`·`cudaFree` 비용과 동기화를 매 반복 치른다.
- `empty_cache()` 뒤에도 reserved가 남으면 그 세그먼트를 쓰는 텐서가 아직 살아 있다. `memory_snapshot()`에서 `active_allocated` 블록을 찾는다.
- OOM 메시지의 "reserved but unallocated" 값이 크면 단편화를 의심한다. `memory_stats()`의 `inactive_split_bytes`와 `num_alloc_retries`를 확인한다.
- 피크 메모리를 잴 때는 측정 구간 앞에서 `torch.cuda.reset_peak_memory_stats()`를 부른다. 그러지 않으면 프로세스 시작 이후의 최고값이 나온다.
- 텐서를 다른 스트림에서 쓰면 `record_stream()`을 부르거나 스트림을 동기화한다. 스트림마다 캐시가 따로 쌓여 reserved가 늘어날 수 있다는 점도 고려한다.
- 메모리 스냅샷은 몇 iteration만 기록한다. Windows에서는 C++ 스택이 기록되지 않는다.

## 10. 정리

- PyTorch는 텐서를 지워도 `cudaFree`하지 않고 블록을 캐시에 남긴다. 이 환경에서 캐시 재사용은 크기와 상관없이 약 3 μs였다. 캐싱을 끄면 64 MiB 한 번에 약 2.5 ms가 들었고, `cudaFree`가 CPU를 붙잡아 커널 큐잉이 0.82 ms에서 418 ms로 늘었다.
- 요청은 512 B 단위로 올림된다. 1 MiB 이하는 2 MiB small 세그먼트, 1~10 MiB는 20 MiB 세그먼트, 그 이상은 2 MiB 단위로 올린 세그먼트를 받는다.
- `memory_allocated`는 사용 중인 블록, `memory_reserved`는 세그먼트 전체, `nvidia-smi`는 여기에 CUDA 컨텍스트까지 더한 값이다.
- `empty_cache()`는 완전히 빈 세그먼트만 돌려준다. 학습 메모리를 줄여 주지는 않는다.
- 메모리가 언제 늘었는지는 `_record_memory_history`와 memory_viz로 본다.

캐시된 빈 블록이 많은데도 큰 텐서를 못 받아 OOM이 나는 경우가 있다. 빈 블록이 여러 세그먼트에 흩어져 있기 때문이다. [메모리 단편화와 PYTORCH_CUDA_ALLOC_CONF]({% post_url 2025-04-09-pytorch-cuda-memory-fragmentation %}) 글에서 이 문제를 재현하고 `expandable_segments`·`max_split_size_mb`로 고친다.

## 참고 자료

- PyTorch 문서, [CUDA semantics: Memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management)
- PyTorch 문서, [Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)
- PyTorch 문서, [torch.cuda.memory_stats](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.memory_stats.html)
- PyTorch 소스, [c10/cuda/CUDACachingAllocator.cpp](https://github.com/pytorch/pytorch/blob/v2.11.0/c10/cuda/CUDACachingAllocator.cpp)
- PyTorch 소스, [c10/core/AllocatorConfig.h](https://github.com/pytorch/pytorch/blob/v2.11.0/c10/core/AllocatorConfig.h)
- PyTorch 소스, [torch/cuda/memory.py](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/cuda/memory.py)
- PyTorch 소스, [torch/cuda/_memory_viz.py](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/cuda/_memory_viz.py)
- PyTorch 블로그, [Understanding GPU Memory 1: Visualizing All Allocations over Time](https://pytorch.org/blog/understanding-gpu-memory-1/)
- 메모리 시각화 도구, [pytorch.org/memory_viz](https://pytorch.org/memory_viz)
