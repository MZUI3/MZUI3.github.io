---
title: "[PyTorch] CUDA 메모리 단편화와 PYTORCH_CUDA_ALLOC_CONF 튜닝: 빈 메모리가 있는데 OOM이 나는 이유"
date: 2025-04-09 22:14:00 +0900
last_modified_at: 2026-04-04 16:12:00 +0900
categories: [PyTorch, Tensor & Memory]
tags: [pytorch, cuda, memory, fragmentation, caching-allocator, oom, pytorch-cuda-alloc-conf, memory-snapshot]
description: "캐싱 할당기가 쪼갠 세그먼트 때문에 reserved와 allocated의 차이가 OOM으로 이어지는 과정을 재현하고, max_split_size_mb·roundup_power2_divisions·garbage_collection_threshold·expandable_segments·cudaMallocAsync와 입력 길이 패딩의 효과를 같은 학습 루프에서 잰다."
math: true
mermaid: true
---

> - **먼저 읽을 글**: [CUDA 캐싱 할당기]({% post_url 2025-04-04-pytorch-cuda-caching-allocator %})
> - **다루는 API**: `PYTORCH_CUDA_ALLOC_CONF`, `torch.cuda.memory_stats`, `torch.cuda.memory_snapshot`, `torch.cuda.set_per_process_memory_fraction`
{: .prompt-tip }

> 가변 길이 문장을 넣는 학습이 몇십 step은 잘 돌다가 OOM으로 멈춘다. 오류 메시지는 "2.47 GiB is allocated by PyTorch, and 309.53 MiB is reserved by PyTorch but unallocated"라고 한다. 252MB를 더 달라고 했을 뿐이고, 예산은 3GB이며, 같은 루프의 실제 최대 사용량은 2.75GB이다. 같은 루프를 입력 길이만 128의 배수로 맞춰 돌리면 150 step을 끝까지 간다.

이 글은 앞 글에서 본 캐싱 할당기(caching allocator)의 블록 분할 규칙이 어떻게 단편화(fragmentation)를 만드는지 재현한다. 그다음 `PYTORCH_CUDA_ALLOC_CONF`의 옵션 네 가지와 다른 백엔드를 같은 학습 루프에서 비교한다. 할당기 동작은 PyTorch 2.11.0 소스(`c10/cuda/CUDACachingAllocator.cpp`, `c10/core/AllocatorConfig.cpp`)를 직접 읽고 확인했다.

## 1. OOM 메시지 해부: "reserved but unallocated"

먼저 단편화만으로 OOM이 나는 가장 작은 상황을 만든다. 다른 프로세스가 GPU를 같이 쓰므로 `torch.cuda.set_per_process_memory_fraction`으로 이 프로세스의 예산을 4GB로 묶었다. 이 함수는 할당기가 `cudaMalloc`으로 잡을 수 있는 총량(reserved)의 상한을 정한다.

```python
# oom_anatomy.py (설정 문자열을 인자로 받는 부분 줄임)
import torch
MB, GB = 2**20, 2**30
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(4 * GB / total)   # 이 프로세스는 4GB까지

def show(tag):
    a, r = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    print(f"{tag:<28} allocated={a/GB:5.2f}GB reserved={r/GB:5.2f}GB "
          f"reserved-but-unallocated={(r-a)/GB:5.2f}GB")

def mb(n):  # n MB짜리 텐서
    return torch.empty(n * MB, dtype=torch.uint8, device="cuda")

big = [mb(512) for _ in range(8)]      # 512MB 세그먼트 8개 = 예산 4GB
show("1) 512MB x 8 할당")
del big                                 # 캐시에 남는다
show("2) 전부 해제")
keep = [mb(300) for _ in range(8)]      # 각 512MB 블록을 300 + 212로 쪼갠다
show("3) 300MB x 8 할당")
try:
    x = mb(400)
    show("4) 400MB 할당 성공")
except torch.OutOfMemoryError as e:
    show("4) 400MB 할당 실패")
    print(str(e).split("If reserved")[0])
```

```text
1) 512MB x 8 할당              allocated= 4.00GB reserved= 4.00GB reserved-but-unallocated= 0.00GB
2) 전부 해제                     allocated= 0.00GB reserved= 4.00GB reserved-but-unallocated= 4.00GB
3) 300MB x 8 할당              allocated= 2.34GB reserved= 4.00GB reserved-but-unallocated= 1.66GB
4) 400MB 할당 실패               allocated= 2.34GB reserved= 4.00GB reserved-but-unallocated= 1.66GB
CUDA out of memory. Tried to allocate 400.00 MiB. GPU 0 has a total capacity of 12.00 GiB of which 6.99 GiB is free. 4.00 GiB allowed; Of the allocated memory 2.34 GiB is allocated by PyTorch, and 1.66 GiB is reserved by PyTorch but unallocated. 
```

빈 공간은 1.66GB인데 400MB 요청이 실패한다. 메시지의 항목은 다음 뜻이다.

| 메시지 항목 | 값 | 뜻 |
|---|---|---|
| total capacity / free | 12.00 GiB / 6.99 GiB | `cudaMemGetInfo`가 본 GPU 전체와 남은 양. 다른 프로세스 몫도 반영된다 |
| allowed | 4.00 GiB | `set_per_process_memory_fraction`으로 정한 상한 |
| allocated by PyTorch | 2.34 GiB | 살아 있는 텐서가 차지한 양(`memory_allocated`) |
| reserved but unallocated | 1.66 GiB | 할당기가 잡고 있지만 텐서에 주지 않은 양(reserved − allocated) |

GPU에는 6.99GB가 비어 있다. 하지만 이 프로세스는 상한 4GB를 다 채웠으므로 `cudaMalloc`을 더 할 수 없다. 남은 수단은 캐시를 비우는 것인데, 이 1.66GB는 비울 수 없는 캐시이다. 스냅샷으로 세그먼트 안을 보면 이유가 드러난다.

```python
# snap_seg.py: 3) 시점까지는 oom_anatomy.py와 같다
for seg in torch.cuda.memory_snapshot()[:3]:
    print(f"segment {seg['total_size']//MB}MB ({seg['segment_type']}), "
          f"allocated={seg['allocated_size']//MB}MB")
    for b in seg["blocks"]:
        print(f"   block {b['size']//MB:>4}MB  {b['state']}")
print("...")
```

```text
segment 512MB (large), allocated=300MB
   block  300MB  active_allocated
   block  212MB  inactive
segment 512MB (large), allocated=300MB
   block  300MB  active_allocated
   block  212MB  inactive
segment 512MB (large), allocated=300MB
   block  300MB  active_allocated
   block  212MB  inactive
...
```

세그먼트(segment)는 `cudaMalloc` 한 번으로 받은 연속 영역이고, 블록(block)은 그 안을 나눈 조각이다. 300MB 요청은 캐시에 있던 512MB 블록을 받아 300MB와 212MB로 쪼갰다(split). 212MB 빈 블록은 같은 세그먼트의 300MB 블록이 살아 있는 한 `cudaFree`로 돌려줄 수 없다. `cudaFree`는 세그먼트 단위로만 동작하기 때문이다.

![쪼개진 세그먼트와 400MB 요청](/assets/img/posts/pytorch-cuda-memory-fragmentation/split-segments.webp)
_그림 1. 세그먼트 8개가 모두 300MB 사용 중 블록과 212MB 빈 블록으로 쪼개졌다. 빈 공간의 합은 1.66GB이지만 400MB가 들어갈 한 덩어리는 없다. (출처: 직접 작성)_

할당기 소스의 OOM 메시지 바로 위 주석도 같은 내용을 적고 있다. 해제할 수 있는 캐시는 이미 드라이버에 돌려준 뒤이고, 남은 "cached"는 일부가 사용 중인 큰 블록에서 쪼개진 것이라는 설명이다. 따라서 OOM 메시지의 "reserved but unallocated"가 크면 단편화를 먼저 의심한다.

### 할당기가 OOM 전에 시도하는 것

`DeviceCachingAllocator::malloc`(PyTorch 2.11 `CUDACachingAllocator.cpp`)은 요청 하나를 다음 순서로 처리한다.

```mermaid
flowchart TD
    A["malloc(size)"] ==> B["round_size: 512B 배수 또는 2의 거듭제곱 구간으로 올림"]
    B ==> C{"get_free_block: 캐시에서 best-fit 블록"}
    C == 찾음 ==> Z["필요하면 split 후 반환"]
    C == 없음 ==> D{"garbage_collection_threshold 설정 + 메모리 상한 있음?"}
    D == 예 ==> E["garbage_collect_cached_blocks: 오래 안 쓴 미분할 블록 해제"]
    D == 아니오 ==> F
    E ==> F{"alloc_block: cudaMalloc"}
    F == 성공 ==> Z
    F == 실패 ==> G{"release_available_cached_blocks: max_split_size 이상 블록 해제 후 재시도"}
    G == 성공 ==> Z
    G == 실패 ==> H{"release_cached_blocks: 미분할 캐시 전부 cudaFree 후 재시도"}
    H == 성공 ==> Z
    H == 실패 ==> X["OutOfMemoryError"]
```

마지막 단계 `release_cached_blocks`는 쪼개지지 않은(split되지 않은) 캐시 블록만 해제한다. 쪼개진 세그먼트는 끝까지 남는다. `memory_stats()`의 `num_alloc_retries`는 이 비싼 마지막 단계(전체 동기화 후 캐시 해제)에 들어간 횟수이다.

## 2. 가변 길이 학습 루프에서 단편화 재현

실제 학습에서 단편화가 생기는 흔한 경우는 입력 크기가 매번 다른 루프이다. 작은 트랜스포머 블록 4개(d=512, head 8, batch 8)를 만들고, 시퀀스 길이 L을 매 step 64~1024에서 균등하게 뽑았다. 어텐션 점수 텐서 `(B, H, L, L)`는 float32에서 $$8 \cdot 8 \cdot L^2 \cdot 4$$ 바이트이므로 L=1024이면 256MB이다. 시드를 고정해 모든 설정이 같은 길이 순서를 받는다.

```python
# train_varlen.py (인자 처리·기록 부분 줄임)
D, H, B, NL = 512, 8, 8, 4

class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.qkv = nn.Linear(D, 3 * D); s.o = nn.Linear(D, D)
        s.f1 = nn.Linear(D, 4 * D); s.f2 = nn.Linear(4 * D, D)
        s.n1 = nn.LayerNorm(D); s.n2 = nn.LayerNorm(D)
    def forward(s, x):
        b, l, _ = x.shape
        q, k, v = s.qkv(s.n1(x)).view(b, l, 3, H, D // H).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / (D // H) ** 0.5   # (B,H,L,L): 길이 제곱에 비례
        x = x + s.o((att.softmax(-1) @ v).transpose(1, 2).reshape(b, l, D))
        return x + s.f2(F.gelu(s.f1(s.n2(x))))

model = nn.Sequential(*[Block() for _ in range(NL)]).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
lens = torch.randint(64, 1025, (a.steps,), generator=g).tolist()

for i, L in enumerate(lens):
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(B, L, D, device=dev)
    loss = model(x).float().pow(2).mean()
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    del x, loss
    st = torch.cuda.memory_stats()
    # step별 allocated 최댓값, reserved, 세그먼트 수를 기록
```

메모리 상한 없이 150 step을 돌리면 step마다 실제로 쓰는 최대량(peak allocated)은 2.75GB를 넘지 않는다. 그런데 reserved는 9.24GB까지 오른다.

![가변 길이 학습 루프의 reserved 추이](/assets/img/posts/pytorch-cuda-memory-fragmentation/timeline.webp)
_그림 2. 같은 길이 순서로 학습할 때 설정별 reserved 추이이다. 점선은 기본 설정의 step별 최대 allocated이다. 기본 설정의 reserved는 다섯 번 계단식으로 늘고, max_split_size_mb:128은 VRAM 12GB를 넘어 26.58GB까지 간다. (출처: 직접 작성)_

reserved가 늘어난 step만 뽑으면 규칙이 보인다.

```text
out/A0_0.json
  step   0 L= 928 (이전 최대 L=0) reserved 0.00->2.56 segs=43
  step   4 L= 938 (이전 최대 L=928) reserved 2.56->4.03 segs=50
  step  27 L=1012 (이전 최대 L=940) reserved 4.03->5.76 segs=57
  step  41 L=1018 (이전 최대 L=1012) reserved 5.76->7.49 segs=64
  step  74 L=1020 (이전 최대 L=1018) reserved 7.49->9.24 segs=71
```

reserved는 입력 길이가 그때까지의 최대 길이를 넘는 step에서만 늘어난다. L이 1012에서 1018로 6만 길어져도 세그먼트 7개, 1.73GB가 새로 생긴다. 그 사이의 짧은 입력은 이미 있는 블록을 쪼개 쓰므로 reserved를 늘리지 않는다.

## 3. 원리: 크기 반올림과 best-fit이 만드는 계단

### 블록 크기 규칙

할당기는 요청 크기를 두 번 올린다(`CUDACachingAllocator.cpp`의 `round_size`, `get_allocation_size`, 상수는 `c10/core/AllocatorConfig.h`).

| 단계 | 규칙 | 상수 |
|---|---|---|
| 블록 크기 `round_size` | 512B 배수로 올림. `roundup_power2_divisions`가 있으면 2의 거듭제곱 구간을 나눈 경계로 올림 | `kMinBlockSize = 512` |
| 세그먼트 크기 `get_allocation_size` | 1MB 이하 → 2MB(small 풀) | `kSmallSize`, `kSmallBuffer` |
| | 1MB 초과 10MB 미만 → 20MB | `kMinLargeAlloc`, `large_segment_size` 기본 20MB |
| | 10MB 이상 → 2MB 배수로 올림 | `kRoundLarge = 2MB` |
| 분할 조건 `should_split` | large 풀은 남는 부분이 1MB를 넘고, 요청이 `max_split_size` 미만일 때 쪼갬 | `kSmallSize = 1MB` |

L=1012의 점수 텐서는 $$8 \cdot 8 \cdot 1012^2 \cdot 4 = 262{,}193{,}152$$ 바이트(250.0MB)이다. 10MB 이상이므로 2MB 배수인 252MB 세그먼트를 받는다. L=1018은 253.0MB라서 254MB가 필요하다. `get_free_block`은 `pool.blocks.lower_bound`로 요청 이상인 가장 작은 블록을 찾는다(best-fit). 캐시에 252MB 블록이 일곱 개 있어도 254MB 요청에는 하나도 맞지 않는다. 그래서 새 세그먼트를 일곱 개 잡는다. 그보다 짧은 입력은 큰 블록을 쪼개 쓰고 남은 부분을 다시 캐시에 넣으므로, 옛 세그먼트들도 계속 살아 있다.

### 스냅샷으로 본 결과

150 step이 끝난 뒤의 `torch.cuda.memory_snapshot()`을 세그먼트 크기별로 셌다.

```python
# seg_summary.py: snap_train.py가 끝에서 저장한 세그먼트 목록을 읽는다
for name in ["default", "roundup4", "bucket"]:
    segs = json.load(open(f"out/snap_{name}.json", encoding="utf-8"))["segs"]
    big = [s for s in segs if s["size"] >= 100 * MB]
    c = collections.Counter(s["size"] // MB for s in big)
    tot = sum(s["size"] for s in segs) / 2**30
    act = sum(b[0] for s in segs for b in s["blocks"] if b[1].startswith("active")) / 2**30
    print(f"[{name}] 세그먼트 {len(segs)}개, 합 {tot:.2f}GB, 사용 중 {act:.2f}GB")
    print("   100MB 이상 세그먼트(MB:개수):", dict(sorted(c.items())))
```

```text
[default] 세그먼트 71개, 합 9.24GB, 사용 중 0.16GB
   100MB 이상 세그먼트(MB:개수): {212: 10, 216: 7, 252: 7, 254: 7, 256: 7}
[roundup4] 세그먼트 50개, 합 4.44GB, 사용 중 0.16GB
   100MB 이상 세그먼트(MB:개수): {224: 10, 256: 7}
[bucket] 세그먼트 37개, 합 2.91GB, 사용 중 0.16GB
   100MB 이상 세그먼트(MB:개수): {256: 10}
```

기본 설정에는 212·216·252·254·256MB 세그먼트가 따로따로 남았다. 각각 L=928, 938, 1012, 1018, 1020이 처음 나온 step의 흔적이다. step이 끝난 시점에 사용 중인 메모리는 파라미터와 AdamW 상태 0.16GB뿐이다. 나머지 9GB는 모두 캐시이다.

![스냅샷 세그먼트 분포](/assets/img/posts/pytorch-cuda-memory-fragmentation/snapshot-segments.webp)
_그림 3. 150 step 뒤 스냅샷의 세그먼트를 크기 순으로 늘어놓았다. 기본 설정은 크기가 2~4MB씩 다른 세그먼트 묶음이 다섯 개 남고, roundup은 두 개, 길이 패딩은 하나만 남는다. (출처: 직접 작성)_

`snap_train.py`는 `torch.cuda.memory._record_memory_history()`를 켜고 마지막에 `torch.cuda.memory._dump_snapshot()`으로 pickle도 남긴다. 이 파일을 [memory_viz](https://pytorch.org/memory_viz)에 올리면 할당·해제 이력을 시간 축으로 볼 수 있다. 스냅샷 도구 자체는 [앞 글]({% post_url 2025-04-04-pytorch-cuda-caching-allocator %})에서 다룬다.

## 4. PYTORCH_CUDA_ALLOC_CONF 옵션별 원리

`PYTORCH_CUDA_ALLOC_CONF`는 첫 CUDA 할당 때 한 번 읽힌다(`CUDAAllocatorConfig::instance()`). 그래서 실험은 설정마다 새 프로세스로 돌렸다. PyTorch 2.11은 장치 공통 이름 `PYTORCH_ALLOC_CONF`도 읽는다. 값은 `max_split_size_mb:128,garbage_collection_threshold:0.6`처럼 쉼표로 잇는다.

### max_split_size_mb

`max_split_size_mb`는 이 크기 이상의 블록을 쪼개지 않게 한다. 소스에서는 세 곳에 영향을 준다.

1. `should_split`: 요청이 `max_split_size` 이상이면 남는 부분을 쪼개지 않는다.
2. `get_free_block`: `max_split_size` 미만 요청에는 그 이상인 큰 블록(oversize)을 주지 않는다. `max_split_size` 이상 요청에는 요청보다 `max_non_split_rounding_mb`(기본 20MB) 넘게 큰 블록을 주지 않는다.
3. `release_available_cached_blocks`: `cudaMalloc`이 실패하면 oversize 캐시 블록을 큰 것부터 해제하고 다시 시도한다.

1장의 예제를 `max_split_size_mb:256`으로 다시 돌렸다.

```bash
/d/pytorch-blog-lab/labpy oom_anatomy.py max_split_size_mb:256
```

```text
1) 512MB x 8 할당              allocated= 4.00GB reserved= 4.00GB reserved-but-unallocated= 0.00GB
2) 전부 해제                     allocated= 0.00GB reserved= 4.00GB reserved-but-unallocated= 4.00GB
3) 300MB x 8 할당              allocated= 2.34GB reserved= 3.84GB reserved-but-unallocated= 1.50GB
4) 400MB 할당 성공               allocated= 2.73GB reserved= 3.73GB reserved-but-unallocated= 1.00GB
```

300MB 요청은 512MB 블록을 쪼개지 않는다. 300MB에 20MB를 더한 크기보다 512MB가 크기 때문이다. 할당기는 새 300MB 세그먼트를 요청하고, 상한에 걸리면 512MB 캐시 블록을 통째로 해제한 뒤 다시 요청한다. 3) 시점의 reserved 3.84GB는 300MB 세그먼트 8개와 아직 해제되지 않은 512MB 블록 3개의 합이다. 400MB 요청도 같은 방식으로 512MB 블록 하나를 내놓고 성공한다.

여기서 주의할 점이 있다. oversize 블록 해제는 `cudaMalloc`이 실패해야 일어난다. 메모리 상한을 두지 않은 2장 루프에서 `max_split_size_mb:128`은 reserved를 26.58GB까지 키웠다. 크기가 조금씩 다른 128MB 이상 텐서가 캐시 블록을 거의 재사용하지 못하고, 해제는 미뤄졌기 때문이다.

### Windows에서는 VRAM을 넘어도 cudaMalloc이 실패하지 않았다

26.58GB는 RTX 3060의 12GB를 넘는다. 상한 없이 512MB씩 계속 잡아 보았다.

```python
# spill_check.py
xs = []
for i in range(48):          # 최대 24GB
    try:
        x = torch.empty(512 * MB, dtype=torch.uint8, device="cuda")
    except torch.OutOfMemoryError as e:
        print(f"{len(xs)}개째에서 OOM ({len(xs)*0.5:.1f}GB 확보)"); break
    xs.append(x)
    if (i + 1) % 4 == 0 or i == 0:
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(5): x.fill_(1)
        torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 5
        print(f"{(i+1)*0.5:5.1f}GB reserved={torch.cuda.memory_reserved()/GB:5.1f}GB "
              f"마지막 블록 fill 대역폭={0.5/dt:7.1f}GB/s")
```

```text
시작: free=10.99GB total=12.00GB
  0.5GB reserved=  0.5GB 마지막 블록 fill 대역폭=   72.7GB/s
  2.0GB reserved=  2.0GB 마지막 블록 fill 대역폭=   54.1GB/s
  4.0GB reserved=  4.0GB 마지막 블록 fill 대역폭=   42.7GB/s
  6.0GB reserved=  6.0GB 마지막 블록 fill 대역폭=   42.0GB/s
  8.0GB reserved=  8.0GB 마지막 블록 fill 대역폭=   43.7GB/s
 10.0GB reserved= 10.0GB 마지막 블록 fill 대역폭=   44.8GB/s
 12.0GB reserved= 12.0GB 마지막 블록 fill 대역폭=   10.2GB/s
 14.0GB reserved= 14.0GB 마지막 블록 fill 대역폭=    6.1GB/s
 16.0GB reserved= 16.0GB 마지막 블록 fill 대역폭=    6.1GB/s
 18.0GB reserved= 18.0GB 마지막 블록 fill 대역폭=    5.4GB/s
 20.0GB reserved= 20.0GB 마지막 블록 fill 대역폭=    5.0GB/s
 22.0GB reserved= 22.0GB 마지막 블록 fill 대역폭=    5.4GB/s
 24.0GB reserved= 24.0GB 마지막 블록 fill 대역폭=    5.4GB/s
```

24GB까지 OOM 없이 잡혔다. VRAM을 넘긴 뒤 새 블록에 쓰는 속도는 5.0~6.1GB/s로 떨어졌다. 이 컴퓨터(드라이버 610.88)의 NVIDIA 드라이버가 VRAM이 모자랄 때 시스템 메모리(공유 GPU 메모리)로 넘기는 것으로 해석했다. NVIDIA 제어판의 "CUDA - Sysmem Fallback Policy" 항목이 이 동작을 정한다. 드라이버 문서는 이 환경에서 열지 못해 직접 확인하지 못했다. 앞부분 대역폭 수치(42~73GB/s)는 화면 출력과 다른 작업이 같은 GPU를 쓰는 상태에서 잰 것이라 절댓값보다 VRAM 안팎의 차이만 읽어야 한다.

결과적으로 Windows에서는 OOM이 나야 할 자리에서 학습이 조용히 느려질 수 있다. 2장 루프의 150 step은 기본 설정에서 15.8초였고, `max_split_size_mb:128`에서는 137.8초였다. Linux처럼 VRAM에서 `cudaMalloc`이 실패하는 환경이라면 3번 경로가 동작해 reserved가 VRAM 안에 머물렀을 것이다. 이 환경에서는 확인하지 못했다.

### garbage_collection_threshold

`garbage_collection_threshold`(0과 1 사이)는 reserved가 상한의 그 비율을 넘으면, `cudaMalloc` 전에 오래 재사용되지 않은 미분할 블록을 해제한다. `garbage_collect_cached_blocks`는 블록마다 `gc_count`(재사용되지 않고 지나간 탐색 횟수)를 세고, 평균보다 오래된 블록부터 해제한다. 동기화 후 전부 해제하는 `release_cached_blocks`보다 싸게 캐시를 줄이려는 장치이다.

소스에는 문서에서 놓치기 쉬운 조건이 있다. GC는 `allowed_memory_maximum`이 있을 때만 돈다. 이 값은 `set_per_process_memory_fraction`에 1보다 작은 값을 줄 때만 생긴다(`setMemoryFraction`). 상한 없이 이 옵션만 켜면 아무 일도 하지 않는다. 그래서 GC 실험은 모두 메모리 상한을 둔 조건에서만 돌렸다.

### roundup_power2_divisions

`roundup_power2_divisions:N`은 블록 크기를 2의 거듭제곱 구간을 N등분한 경계로 올린다(`roundup_power2_next_division`). N=4이면 128MB와 256MB 사이가 160·192·224·256MB로 나뉜다. 210~216MB 요청은 모두 224MB, 250~254MB 요청은 모두 256MB가 된다. 스냅샷에서 roundup 설정의 세그먼트가 224MB와 256MB 두 종류뿐인 이유이다. `[256:8,>:2]`처럼 크기 구간별로 다른 N을 줄 수도 있다. 요청보다 큰 블록을 주므로 allocated가 조금 늘어난다(최대 2.75GB → 2.77GB).

### expandable_segments: Windows에서는 동작하지 않는다

`expandable_segments:True`는 세그먼트를 고정 크기로 `cudaMalloc`하지 않는다. CUDA 가상 메모리 API(`cuMemCreate`, `cuMemMap`)로 큰 주소 범위를 예약하고 필요할 때 물리 페이지를 붙인다. 세그먼트가 늘어날 수 있으므로 크기가 조금씩 다른 요청이 새 세그먼트를 만들 일이 줄어든다. OOM 메시지 끝부분(5장의 전체 메시지)이 권하는 설정도 이것이다.

Windows용 PyTorch 2.11 휠에서는 켜지지 않는다. `es_check.py`에서 이 설정으로 100MB 텐서를 만들면 경고가 나오고 설정이 무시된다(출력 일부, 경고 앞의 스크립트 경로는 줄임).

```text
UserWarning: expandable_segments not supported on this platform (Triggered internally at C:\actions-runner\_work\pytorch\pytorch\pytorch\c10/cuda/CUDAAllocatorConfig.h:39.)
[('large', 104857600, False)]
```

마지막 줄은 스냅샷의 `(segment_type, total_size, is_expandable)`이고, `is_expandable`이 `False`이다. `CUDAAllocatorConfig::expandable_segments()`는 `PYTORCH_C10_DRIVER_API_SUPPORTED`가 정의되지 않으면 경고 후 `false`를 돌려준다. `c10/cuda/CMakeLists.txt`는 이 매크로를 `if(NOT WIN32)` 안에서만 정의한다. 2장 루프에서도 이 설정은 기본 설정과 같은 결과(최대 reserved 9.24GB)를 냈다. 즉 OOM 메시지가 권하는 해법이 Windows에서는 효과가 없다. 실제 효과는 Linux에서 재야 하고, 이 글에서는 측정하지 못했다.

### backend:cudaMallocAsync

`backend:cudaMallocAsync`는 PyTorch의 캐싱 할당기 대신 CUDA 드라이버의 스트림 순서 할당기(`cudaMallocAsync`, 메모리 풀)를 쓴다. 블록 분할과 재사용을 드라이버가 맡는다. 앞의 네 옵션은 native 백엔드에만 적용된다. 이 백엔드는 Windows에서도 동작했다.

메모리 상한의 의미는 다르다. `CUDAMallocAsyncAllocator.cpp`의 `setMemoryFraction`은 PyTorch가 할당한 바이트(`pytorch_used_bytes`)를 제한하고, 풀이 잡아 둔 양은 제한하지 않는다. 그래서 3.0GB 상한에서도 풀의 최대 reserved가 3.16GB로 상한을 넘었다. `memory_stats()`도 native 할당기만큼 자세하지 않다. `num_device_alloc` 같은 키는 0으로 나온다.

## 5. 측정: 같은 루프, 설정만 바꿨을 때

조건은 2장의 루프 그대로이다. 150 step, float32, 길이 순서 고정, 설정마다 새 프로세스로 1회 실행했다. 실행은 실험실 GPU 잠금을 잡고 다른 측정과 겹치지 않게 했다. 단편화율은 $$1 - \text{최대 allocated} / \text{최대 reserved}$$로 계산했다. 시간은 150 step 전체의 벽시계 시간이고 1회 측정이므로 10% 안팎의 차이는 읽지 않는다.

### 메모리 상한 없음

| 설정 | 최대 allocated | 최대 reserved | 단편화율 | cudaMalloc 횟수 | 150 step 시간 |
|---|---|---|---|---|---|
| 기본 | 2.75GB | 9.24GB | 70.3% | 71 | 15.8s |
| `expandable_segments:True` (Windows에서 무시됨) | 2.75GB | 9.24GB | 70.3% | 71 | 15.4s |
| `max_split_size_mb:128` | 2.76GB | 26.58GB | 89.6% | 250 | 137.8s |
| `max_split_size_mb:32` | 2.80GB | 26.59GB | 89.5% | 527 | 70.7s |
| `roundup_power2_divisions:4` | 2.77GB | 4.44GB | 37.7% | 50 | 15.4s |
| `roundup_power2_divisions:[256:8,>:2]` | 2.77GB | 4.65GB | 40.5% | 51 | 15.4s |
| `backend:cudaMallocAsync` | 2.74GB | 3.22GB | 14.8% | - | 15.5s |
| 길이를 128 배수로 패딩 | 2.76GB | **2.91GB** | **5.0%** | **37** | 17.1s |
| 가장 긴 길이로 1 step 먼저 | 2.75GB | **2.91GB** | 5.6% | **37** | 15.7s |

![설정별 최대 reserved](/assets/img/posts/pytorch-cuda-memory-fragmentation/reserved-by-option.webp)
_그림 4. 상한이 없을 때 설정별 최대 reserved이다. 검은 선은 최대 allocated이다. 할당기 옵션 중에는 roundup과 cudaMallocAsync가 reserved를 줄였고, 입력 쪽을 고친 두 방법이 가장 작다. (출처: 직접 작성)_

`max_split_size_mb:32`가 128보다 빠른 이유는 32MB 이상 블록을 더 일찍 해제(165회)해서 시스템 메모리로 넘친 양이 적었기 때문으로 보인다. 두 경우 모두 4장에서 본 Windows의 VRAM 초과 할당 때문에 느려졌다.

### 메모리 상한 3.0GB

같은 루프를 `set_per_process_memory_fraction`으로 3.0GB에 묶었다. 최대 allocated 2.75GB보다 0.25GB 큰 예산이다.

| 설정 | 완료 step | OOM | 최대 reserved | 재시도(`num_alloc_retries`) | cudaMalloc / cudaFree | 시간 |
|---|---|---|---|---|---|---|
| 기본 | 27 | step 27 (L=1012) | 2.98GB | 3 | 77 / 41 | - |
| `garbage_collection_threshold:0.6` | 27 | step 27 (L=1012) | 2.70GB | 1 | 74 / 41 | - |
| `roundup_power2_divisions:4` | 27 | step 27 (L=1012) | 2.69GB | 2 | 61 / 21 | - |
| `max_split_size_mb:128` | 150 | 없음 | 3.00GB | 35 | 1017 / 948 | 17.7s |
| `garbage_collection_threshold:0.6,max_split_size_mb:128` | 150 | 없음 | 2.89GB | **0** | 2514 / 2468 | 19.5s |
| `backend:cudaMallocAsync` | 150 | 없음 | 3.16GB (풀) | 0 | - | 15.4s |
| 길이를 128 배수로 패딩 | 150 | 없음 | 2.91GB | **0** | **37 / 0** | 17.1s |
| 가장 긴 길이로 1 step 먼저 | 150 | 없음 | 2.91GB | **0** | **37 / 0** | 15.7s |

기본 설정이 낸 OOM 메시지는 다음과 같다(도입부의 장면이다).

```text
CUDA out of memory. Tried to allocate 252.00 MiB. GPU 0 has a total capacity of 12.00 GiB of which 8.19 GiB is free. 3.00 GiB allowed; Of the allocated memory 2.47 GiB is allocated by PyTorch, and 309.53 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)
```

결과를 정리하면 다음과 같다.

- 기본·GC 단독·roundup은 모두 L=1012가 처음 나온 step 27에서 멈췄다. 이 step은 상한이 없을 때 reserved가 1.73GB 늘던 자리이다. 필요한 양은 2.75GB인데, 쪼개진 세그먼트들이 남은 0.25GB를 나눠 가져서 252MB 한 덩어리가 나오지 않았다.
- GC 단독은 효과가 없었다. GC는 미분할 블록만 해제하는데, 막힌 원인은 쪼개진 세그먼트이다.
- `max_split_size_mb:128`은 큰 블록을 쪼개지 않으므로 step 27을 넘겼다. 대신 `cudaMalloc`을 1017회 불렀고, 전체 동기화를 동반하는 재시도도 35회 일어났다.
- GC를 더하면 재시도가 0회가 된다. GC가 상한 60%를 넘는 순간부터 미리 블록을 비우기 때문이다. 대신 `cudaMalloc`/`cudaFree`가 2500회 안팎으로 늘고 시간이 15.4초 안팎에서 19.5초로 늘었다.
- 3.5GB 상한에서는 모든 설정이 150 step을 마쳤다. 기본 설정은 재시도 4회와 `cudaFree` 67회로 버텼다.

## 6. 코드 차원의 해결

할당기 옵션은 증상을 다룬다. 단편화의 원인은 텐서 크기가 매 step 조금씩 달라지는 것이다. 크기의 종류를 줄이면 옵션 없이도 해결된다. 두 표 모두에서 가장 좋은 결과는 입력 쪽을 고친 방법이었다.

### 길이 bucketing과 배수 패딩

Before: 배치마다 가장 긴 문장에 맞춰 패딩한다. 길이 종류가 수백 가지가 된다.

```python
def collate(batch):
    L = max(len(s) for s in batch)
    return pad(batch, L)
```

After: 길이를 128의 배수로 올린다. 이 실험에서는 길이 종류가 961가지(64~1024)에서 8가지(128~1024)로 줄었다.

```python
def collate(batch, multiple=128):
    L = max(len(s) for s in batch)
    L = (L + multiple - 1) // multiple * multiple   # 128 배수로 올림
    return pad(batch, L)                             # attention mask로 패딩 위치를 가린다
```

패딩은 계산을 늘린다. 150 step 시간이 15.4초 안팎에서 17.1초로 늘었다. 비슷한 길이끼리 배치를 묶는 길이별 bucketing sampler를 같이 쓰면 패딩 낭비가 줄어든다. 텐서 코어 효율을 위해 길이를 8이나 64의 배수로 맞추는 관행도 같은 방향이다.

### 가장 큰 입력을 먼저

학습 시작 직후 가장 긴 입력으로 forward·backward를 한 번 돌리면, 가장 큰 블록들이 먼저 자리를 잡는다. 이후 짧은 입력은 그 블록을 쪼개 쓰고 반납한다. 이 실험에서는 첫 step에 이 순서의 최대 길이 L=1020을 넣었더니 패딩 없이도 세그먼트가 37개에서 늘지 않았다. 최대 reserved는 2.91GB였고 시간은 기본 설정과 같았다.

```python
lens = [max(lens)] + lens   # 가장 긴 길이로 한 번 먼저 돌린다
```

실제 학습에서는 데이터셋의 최대 길이(또는 `max_length`)로 가짜 배치를 한 번 돌리는 warm-up으로 구현한다. 최대 길이를 넘는 입력이 나중에 들어오면 효과가 깨진다. 따라서 `max_length` 자르기와 같이 쓴다. 추론 서버에서 첫 요청 전에 최대 크기로 한 번 돌려 두는 것도 같은 원리이다.

### 텐서를 만드는 순서

1장의 예제처럼 큰 텐서를 해제한 직후 그보다 조금 작은 텐서를 만들면 큰 블록이 쪼개진다. 오래 살아야 하는 텐서(버퍼, KV 캐시, 옵티마이저 상태)는 루프 시작 전에 크기별로 먼저 만들고, 매 step 바뀌는 텐서는 그 뒤에 만들게 한다. 같은 크기를 반복해 쓰는 버퍼는 새로 만들지 않고 `out=` 인자나 미리 잡은 텐서에 쓴다.

## 7. 함정과 체크리스트

- OOM 메시지의 "reserved but unallocated"가 크면 단편화이고, 작으면 실제 사용량 부족이다. 도입부의 309MB는 작아 보이지만 예산 여유 0.25GB를 넘는 양이다. 상한 대비 비율로 읽는다.
- `PYTORCH_CUDA_ALLOC_CONF`는 첫 CUDA 할당 전에 정해야 한다. 스크립트 안에서 바꾸려면 `import torch`보다 먼저 `os.environ`에 넣는다.
- Windows에서 `expandable_segments:True`는 경고만 내고 무시된다. 경고는 한 번만 나오므로 로그에서 놓치기 쉽다.
- Windows에서는 VRAM을 넘어도 `cudaMalloc`이 실패하지 않을 수 있다. 학습이 갑자기 몇 배 느려지면 `torch.cuda.memory_reserved()`가 VRAM을 넘었는지 본다.
- `max_split_size_mb`는 메모리 압박이 있을 때 쓰는 옵션이다. 상한 없이 쓰면 이 실험처럼 reserved가 오히려 커질 수 있다. `set_per_process_memory_fraction`과 같이 쓰는 편이 안전하다.
- `garbage_collection_threshold`는 `set_per_process_memory_fraction(<1)`이 없으면 동작하지 않는다(PyTorch 2.11 소스 기준).
- 비용을 같이 본다. `memory_stats()`의 `num_alloc_retries`(동기화 동반 재시도)와 `num_device_alloc`·`num_device_free`(`cudaMalloc`·`cudaFree` 횟수)가 크게 늘면 메모리를 시간으로 바꾸고 있는 것이다.
- `torch.cuda.empty_cache()`는 쪼개진 세그먼트를 돌려주지 못한다. `release_cached_blocks`와 같은 경로이기 때문이다. 해제 순서 문제는 [파이썬 메모리 관리 글]({% post_url 2025-03-09-python-memory-management-gc %})에서 다룬다.
- 측정할 때는 설정마다 새 프로세스를 쓴다. 한 프로세스 안에서 앞 실험의 캐시가 다음 실험에 남는다.

## 8. 정리

- 캐싱 할당기는 블록을 쪼개 재사용한다. 쪼개진 세그먼트는 일부라도 사용 중이면 해제할 수 없다. 이것이 "reserved but unallocated" OOM의 정체이다.
- 가변 길이 학습에서는 입력이 최대 길이를 갱신할 때마다 2MB 단위로 조금 더 큰 세그먼트가 새로 생긴다. 이 실험에서는 실제 사용량 2.75GB에 reserved가 9.24GB까지 늘었고, 3.0GB 상한에서는 step 27에 OOM이 났다.
- 옵션 중 `roundup_power2_divisions`는 크기 종류를 줄여 reserved를 절반으로 줄였지만 빠듯한 상한에서는 OOM을 막지 못했다. `max_split_size_mb`는 OOM을 막았지만 `cudaMalloc` 횟수가 10배 넘게 늘었다. `expandable_segments`는 Windows에서 동작하지 않는다. `backend:cudaMallocAsync`는 Windows에서 쓸 수 있는 대안이다.
- 가장 효과가 큰 방법은 입력 크기의 종류를 줄이는 것이다(배수 패딩, 최대 길이 warm-up). 두 방법 모두 옵션 없이 최대 reserved 2.91GB, `cudaMalloc` 37회였다.

다음 글 [CUDA 비동기 실행과 synchronize]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})에서는 GPU 시간을 잴 때 동기화를 빼먹으면 생기는 착시를 다룬다.

## 참고 자료

- PyTorch 문서, CUDA semantics: [Optimizing memory usage with PYTORCH_CUDA_ALLOC_CONF](https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)
- PyTorch 문서, [Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)
- PyTorch 문서, [torch.cuda.set_per_process_memory_fraction](https://docs.pytorch.org/docs/stable/generated/torch.cuda.set_per_process_memory_fraction.html)
- PyTorch 소스 v2.11.0, [c10/cuda/CUDACachingAllocator.cpp](https://github.com/pytorch/pytorch/blob/v2.11.0/c10/cuda/CUDACachingAllocator.cpp): `malloc`, `round_size`, `get_allocation_size`, `should_split`, `get_free_block`, `garbage_collect_cached_blocks`, `release_available_cached_blocks`
- PyTorch 소스 v2.11.0, [c10/core/AllocatorConfig.cpp](https://github.com/pytorch/pytorch/blob/v2.11.0/c10/core/AllocatorConfig.cpp), [c10/core/AllocatorConfig.h](https://github.com/pytorch/pytorch/blob/v2.11.0/c10/core/AllocatorConfig.h): 옵션 파싱과 상수
- PyTorch 소스 v2.11.0, [c10/cuda/CUDAAllocatorConfig.h](https://github.com/pytorch/pytorch/blob/v2.11.0/c10/cuda/CUDAAllocatorConfig.h), [c10/cuda/CMakeLists.txt](https://github.com/pytorch/pytorch/blob/v2.11.0/c10/cuda/CMakeLists.txt): `expandable_segments`의 플랫폼 조건
- PyTorch 소스 v2.11.0, [c10/cuda/CUDAMallocAsyncAllocator.cpp](https://github.com/pytorch/pytorch/blob/v2.11.0/c10/cuda/CUDAMallocAsyncAllocator.cpp): `cudaMallocAsync` 백엔드와 `setMemoryFraction`
- NVIDIA CUDA Programming Guide, [Stream Ordered Memory Allocator](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#stream-ordered-memory-allocator)
- NVIDIA CUDA Programming Guide, [Virtual Memory Management](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#virtual-memory-management)
