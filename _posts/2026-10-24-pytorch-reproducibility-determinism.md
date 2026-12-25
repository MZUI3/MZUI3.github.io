---
title: "[PyTorch] 실험 재현성의 한계: cuDNN 비결정 연산과 use_deterministic_algorithms"
date: 2026-10-24 17:32:00 +0900
last_modified_at: 2026-11-12 23:59:00 +0900
categories: [PyTorch, Deployment]
tags: [pytorch, reproducibility, determinism, cudnn, cuda, atomicadd, dataloader, random-seed]
description: "시드를 고정해도 GPU 학습 결과가 실행마다 달라지는 원인을 atomicAdd 누적 순서와 cuDNN 알고리즘 선택에서 찾고, use_deterministic_algorithms로 막을 수 있는 범위와 그 비용을 측정한다."
math: true
---

> - **먼저 읽을 글**: [CUDA 비동기 실행과 synchronize]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %}), [DataLoader 병목 해결]({% post_url 2026-02-23-pytorch-dataloader-bottleneck %})
> - **다루는 API**: `torch.manual_seed`, `torch.use_deterministic_algorithms`, `torch.backends.cudnn.benchmark`, `torch.backends.cudnn.deterministic`, `DataLoader(generator=...)`
{: .prompt-tip }

> `torch.manual_seed(0)`을 학습 스크립트 맨 위에 넣었다. 같은 코드를 세 번 돌렸는데 200스텝 뒤 loss가 `2.1e-04`, `1.6e-04`, `8.3e-05`로 모두 다르다. 가중치 44만 개 가운데 하나만 빼고 전부 값이 다르다. 데이터도, 초기화도, 미니배치 순서도 시드로 고정했다. 남은 원인은 GPU 커널 안에 있다.

## 1. 문제 재현: 시드를 고정해도 학습이 갈라진다

작은 CNN을 같은 프로세스에서 세 번 학습한다. 매번 `torch.manual_seed(0)`으로 시작하고 미니배치 인덱스도 시드를 고정한 `torch.Generator`로 뽑는다. 아래 코드는 `train_repro.py`에서 모델 정의 부분을 줄인 것이다.

```python
import sys, torch, torch.nn as nn
dev = "cuda"
mode = sys.argv[1]  # default | bench | det
if mode == "bench":
    torch.backends.cudnn.benchmark = True
if mode == "det":
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

def train(steps=200):
    torch.manual_seed(0)
    model = make_model()  # Conv(3→64) → Conv(64→64) → Conv(64→128, s2) → Linear(→10)
    data = torch.randn(512, 3, 32, 32, device=dev)
    target = torch.randint(0, 10, (512,), device=dev)
    model(data[:2])  # LazyLinear 초기화
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    g = torch.Generator(device=dev).manual_seed(0)
    for _ in range(steps):
        idx = torch.randint(0, 512, (64,), device=dev, generator=g)
        loss = nn.functional.cross_entropy(model(data[idx]), target[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    w = torch.cat([p.detach().flatten() for p in model.parameters()])
    return loss.item(), w

l1, w1 = train(); l2, w2 = train(); l3, w3 = train()
print(f"[{mode}] 최종 loss: {l1!r} / {l2!r} / {l3!r}")
print(f"[{mode}] 1-2회 가중치 최대 차이 {(w1-w2).abs().max().item():.3e}, 다른 원소 {(w1!=w2).sum().item()}/{w1.numel()}")
print(f"[{mode}] 1-3회 가중치 최대 차이 {(w1-w3).abs().max().item():.3e}, 다른 원소 {(w1!=w3).sum().item()}/{w1.numel()}")
```

세 모드를 각각 새 프로세스로 실행했다.

```text
[default] 최종 loss: 0.0002120385761372745 / 0.00016217882512137294 / 8.3229984738864e-05
[default] 1-2회 가중치 최대 차이 9.664e-01, 다른 원소 440265/440266
[default] 1-3회 가중치 최대 차이 1.047e+00, 다른 원소 440265/440266
[bench] 최종 loss: 0.00011610503133852035 / 7.345555059146136e-05 / 6.971575203351676e-05
[bench] 1-2회 가중치 최대 차이 6.509e-01, 다른 원소 440266/440266
[bench] 1-3회 가중치 최대 차이 9.042e-01, 다른 원소 440265/440266
[det] 최종 loss: 0.00015529266966041178 / 0.00015529266966041178 / 0.00015529266966041178
[det] 1-2회 가중치 최대 차이 0.000e+00, 다른 원소 0/440266
[det] 1-3회 가중치 최대 차이 0.000e+00, 다른 원소 0/440266
```

기본 설정에서 200스텝 뒤 가중치 차이는 최대 1.0을 넘는다. 처음에는 마지막 비트 하나 정도였던 차이가 SGD 갱신을 거치며 커진 것이다. `det` 모드에서는 세 번 모두 loss의 `repr`까지 같다. `det` 모드를 새 프로세스에서 한 번 더 돌려도 loss는 `0.00015529266966041178`로 같았다(`out_train_det_again.txt`).

이 글은 두 질문을 다룬다. 첫째, 시드가 고정하는 것과 고정하지 못하는 것은 무엇인가. 둘째, `use_deterministic_algorithms(True)`는 무엇을 바꾸고, 그래도 막지 못하는 것은 무엇인가.

## 2. 시드가 고정하는 범위

### 2.1 세 개의 난수 생성기

PyTorch 학습 코드에는 보통 난수 생성기 세 개가 섞여 있다.

| 생성기 | 시드 함수 | 주로 쓰는 곳 |
|---|---|---|
| Python `random` | `random.seed` | 데이터 증강 라이브러리, 샘플 선택 |
| NumPy 전역 RNG | `np.random.seed` | 증강, 전처리 |
| PyTorch 기본 생성기 | `torch.manual_seed` | 가중치 초기화, dropout, `torch.rand*`, `RandomSampler` |

[재현성 노트](https://docs.pytorch.org/docs/stable/notes/randomness.html)에 따르면 `torch.manual_seed`는 CPU와 모든 CUDA 장치의 기본 생성기를 함께 시드한다. Python과 NumPy 생성기는 따로 시드해야 한다.

### 2.2 DataLoader 워커는 시드를 새로 받는다

`num_workers>0`이면 워커 프로세스가 따로 뜬다. Windows는 `spawn` 방식이라 워커가 부모의 RNG 상태를 물려받지 않는다. PyTorch는 워커마다 시드를 새로 정해 준다. `torch/utils/data/dataloader.py`의 `_MultiProcessingDataLoaderIter.__init__`이 이터레이터를 만들 때 `base_seed`를 하나 뽑는다.

```python
self._base_seed = (
    torch.empty((), dtype=torch.int64)
    .random_(generator=loader.generator)
    .item()
)
```

워커 쪽 `torch/utils/data/_utils/worker.py`의 `_worker_loop`는 이 값으로 세 생성기를 모두 시드한다.

```python
seed = base_seed + worker_id
random.seed(seed)
torch.manual_seed(seed)
if HAS_NUMPY:
    np_seed = _generate_state(base_seed, worker_id)
    import numpy as np

    np.random.seed(np_seed)
```

두 코드에서 두 가지를 알 수 있다. 먼저 `base_seed`는 `loader.generator`에서 나온다. `generator`를 주지 않으면 메인 프로세스의 전역 PyTorch 생성기에서 뽑는다. 그리고 PyTorch 2.11 기준으로 워커의 NumPy·`random`도 PyTorch가 시드한다. PyTorch 1.9 이전에는 워커의 NumPy를 시드하지 않아 워커들이 같은 NumPy 난수를 내는 문제가 있었다. `worker_init_fn`으로 NumPy를 직접 시드하라는 오래된 조언은 그 시절에 나온 것이다.

실험으로 확인한다. 각 샘플에서 세 생성기의 난수를 하나씩 뽑는 데이터셋을 워커 2개로 읽는다(`seeds_dataloader.py`).

```python
import random, numpy as np, torch
from torch.utils.data import Dataset, DataLoader

class RandAug(Dataset):
    # 각 샘플에서 세 라이브러리 난수를 하나씩 뽑는다
    def __len__(self): return 4
    def __getitem__(self, i):
        return torch.tensor([random.random(), np.random.rand(), torch.rand(1).item()])

def first_batch(**kw):
    dl = DataLoader(RandAug(), batch_size=4, num_workers=2, **kw)
    return next(iter(dl))

if __name__ == "__main__":
    print("A. 시드 고정 없음, 두 번 생성")
    print(first_batch()[0].tolist()); print(first_batch()[0].tolist())

    print("B. 매번 torch.manual_seed(0) 후 생성")
    for _ in range(2):
        torch.manual_seed(0); print(first_batch()[0].tolist())

    print("C. 전역 시드는 그대로 두고 generator=Generator().manual_seed(0)")
    for _ in range(2):
        g = torch.Generator().manual_seed(0); print(first_batch(generator=g)[0].tolist())

    print("D. generator 고정, 그 사이 전역 RNG를 소비")
    g = torch.Generator().manual_seed(0); torch.rand(1); print(first_batch(generator=g)[0].tolist())

    print("E. 같은 DataLoader로 epoch 두 번 (manual_seed(0) 한 번)")
    torch.manual_seed(0)
    dl = DataLoader(RandAug(), batch_size=4, num_workers=2)
    for ep in range(2): print(ep, next(iter(dl))[0].tolist())
```

```text
A. 시드 고정 없음, 두 번 생성
[0.9786836504936218, 0.125979483127594, 0.4441069960594177]
[0.5003584623336792, 0.9876915216445923, 0.8886226415634155]
B. 매번 torch.manual_seed(0) 후 생성
[0.2131534069776535, 0.837164044380188, 0.7821398973464966]
[0.2131534069776535, 0.837164044380188, 0.7821398973464966]
C. 전역 시드는 그대로 두고 generator=Generator().manual_seed(0)
[0.2131534069776535, 0.837164044380188, 0.7821398973464966]
[0.2131534069776535, 0.837164044380188, 0.7821398973464966]
D. generator 고정, 그 사이 전역 RNG를 소비
[0.2131534069776535, 0.837164044380188, 0.7821398973464966]
E. 같은 DataLoader로 epoch 두 번 (manual_seed(0) 한 번)
0 [0.2131534069776535, 0.837164044380188, 0.7821398973464966]
1 [0.7574515342712402, 0.19259192049503326, 0.6428066492080688]
```

B에서는 워커 안의 `random`·NumPy 값까지 같다. 워커 시드가 전역 PyTorch 시드에서 파생되기 때문이다. D는 `generator`를 따로 준 경우이다. 그 사이 메인 코드가 전역 RNG를 소비해도 워커 시드가 바뀌지 않는다. 이렇게 하면 모델 초기화나 로깅 코드가 `torch.rand`를 한 번 더 부르도록 바뀌었다고 데이터 증강까지 달라지는 일을 막을 수 있다. E에서는 epoch마다 `iter(dl)`이 새 `base_seed`를 뽑으므로 증강이 달라지는 것이 정상이다. epoch 순서가 고정되어 있으면 이 값들도 재현된다.

PyTorch 2.11의 DataLoader에서 필요한 것은 `generator`이다. `worker_init_fn`은 Python·NumPy 밖의 생성기(예: 다른 라이브러리의 전역 RNG)를 쓸 때만 필요하다. 공식 노트의 `seed_worker` 예제(`torch.initial_seed() % 2**32`로 NumPy와 `random` 시드)는 이전 버전에서도 안전하게 동작하는 형태이다.

### 2.3 시드가 고정하지 못하는 것

1장의 실험은 시드를 모두 고정한 상태였다. 그래도 결과가 달라졌다. 난수가 하나도 없는 연산이 실행마다 다른 값을 내기 때문이다. 이 비결정성은 시드와 무관하다.

## 3. 비결정성의 원천: 덧셈 순서

### 3.1 부동소수점 덧셈은 결합법칙이 없다

실수 덧셈은 $$(a+b)+c = a+(b+c)$$이지만 부동소수점 덧셈은 그렇지 않다. 덧셈마다 반올림이 일어나기 때문이다(`misc_limits.py`).

```python
a, b, c = torch.tensor(1e8), torch.tensor(-1e8), torch.tensor(0.1)
print("(a+b)+c =", ((a + b) + c).item(), " a+(b+c) =", (a + (b + c)).item())
x = torch.randn(1_000_000)
perm = torch.randperm(x.numel())
print("sum 원래 순서:", x.sum().item(), " 섞은 순서:", x[perm].sum().item())
```

```text
(a+b)+c = 0.10000000149011612  a+(b+c) = 0.0
sum 원래 순서: -407.2455749511719  섞은 순서: -407.24554443359375
```

FP32에서 $$10^8$$ 근처의 간격은 8이다. $$-10^8 + 0.1$$은 반올림되어 $$-10^8$$이 되고 0.1이 사라진다. 원소 100만 개를 섞어 더하면 여덟째 자리부터 값이 달라진다. 수학적으로 같은 합이라도 더하는 순서가 바뀌면 결과 비트가 바뀐다. 그러므로 GPU에서 비결정성이 생기는 조건은 "같은 값들을 실행마다 다른 순서로 더하는 커널"이다.

### 3.2 atomicAdd: 도착 순서대로 누적한다

`index_add_`, `scatter_add_`, `index_put_(accumulate=True)`는 여러 원소를 같은 출력 위치에 더한다. CUDA 구현에서는 스레드마다 원소 하나를 맡아 같은 출력 위치에 **atomicAdd**로 더한다. atomicAdd는 동시에 쓰는 스레드끼리 값이 사라지지 않도록 보장하지만 순서는 보장하지 않는다. 스레드 블록이 SM에 배정되는 순서와 메모리 경합 결과에 따라 실행마다 누적 순서가 바뀐다.

PyTorch 소스 `aten/src/ATen/native/cuda/Indexing.cu`에서 `index_add`의 CUDA 커널(`indexFuncSmallIndex`, `indexFuncLargeIndex`)은 덧셈 functor 안에서 `fastAtomicAdd`를 호출한다. 결정적 모드에서는 다른 경로를 탄다. `aten/src/ATen/native/TensorAdvancedIndexing.cpp`의 `_index_put_impl_`는 CUDA에서 `accumulate`이거나 결정적 모드이면 `index_put_with_sort_stub`로 보낸다. 이 경로는 인덱스를 정렬해 같은 출력 위치의 값들을 모은 뒤 정해진 순서로 더한다. `scatter_add`도 결정적 모드에서 `_scatter_via_index_put`을 거쳐 같은 정렬 경로로 간다.

![atomicAdd 누적 순서와 정렬 후 고정 순서 합산](/assets/img/posts/pytorch-reproducibility-determinism/atomic-order.webp)
_그림 1. atomicAdd는 스레드가 도착한 순서대로 누적하므로 실행마다 덧셈 순서가 바뀐다. 결정적 경로는 인덱스로 정렬한 뒤 고정 순서로 더한다. (출처: 직접 작성)_

### 3.3 재현: index_add_와 scatter_add_

원소 100만 개를 출력 100칸에 더한다. 출력 한 칸에 평균 1만 개가 몰린다(`nondet_index_add.py`).

```python
import torch
torch.manual_seed(0)
dev = "cuda"
N, M = 1_000_000, 100
src = torch.randn(N, device=dev)
idx = torch.randint(0, M, (N,), device=dev)

def run_index_add():
    out = torch.zeros(M, device=dev)
    return out.index_add_(0, idx, src)

def run_scatter_add():
    out = torch.zeros(M, device=dev)
    return out.scatter_add_(0, idx, src)

for name, fn in [("index_add_", run_index_add), ("scatter_add_", run_scatter_add)]:
    ref = fn()
    diffs = []
    for _ in range(10):
        r = fn()
        diffs.append(int((r != ref).sum()))
    print(f"[기본] {name}: 10회 중 기준과 다른 원소 수 = {diffs}")
    print(f"        최대 차이 = {max((fn() - ref).abs().max().item() for _ in range(10)):.3e}")

torch.use_deterministic_algorithms(True)
for name, fn in [("index_add_", run_index_add), ("scatter_add_", run_scatter_add)]:
    ref = fn()
    diffs = [int((fn() != ref).sum()) for _ in range(10)]
    print(f"[결정적] {name}: 10회 중 기준과 다른 원소 수 = {diffs}")
```

```text
[기본] index_add_: 10회 중 기준과 다른 원소 수 = [98, 98, 96, 97, 98, 99, 98, 99, 98, 100]
        최대 차이 = 5.188e-04
[기본] scatter_add_: 10회 중 기준과 다른 원소 수 = [97, 97, 99, 99, 99, 99, 98, 98, 99, 95]
        최대 차이 = 5.493e-04
[결정적] index_add_: 10회 중 기준과 다른 원소 수 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
[결정적] scatter_add_: 10회 중 기준과 다른 원소 수 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

같은 입력인데 출력 100칸 가운데 95~100칸이 매번 다르다. 합의 크기가 100 안팎이므로 차이 `5e-4`는 상대 오차 $$10^{-6}$$ 수준이다. 한 번의 연산으로는 무시할 만하다. 그러나 1장의 학습처럼 이 차이가 수백 스텝 쌓이면 최종 가중치가 크게 달라진다. 결정적 모드를 켜면 열 번 모두 비트 단위로 같다.

이런 누적은 모델 코드에 직접 쓰지 않아도 backward에서 나온다. `nn.Embedding`의 backward는 같은 토큰의 기울기를 한 행에 더하고, `index_select`·`gather`의 backward는 `index_add`·`scatter_add`가 된다. GNN의 메시지 집계(`scatter_add`)와 포인트 클라우드 voxel 집계도 같은 구조이다.

### 3.4 cuDNN: 알고리즘 선택과 알고리즘 자체

conv에는 비결정성의 원천이 두 가지 있다.

1. **알고리즘 선택**: `cudnn.benchmark=True`이면 처음 보는 입력 모양마다 후보 알고리즘을 실제로 돌려 보고 가장 빠른 것을 고른다. 측정 시간은 GPU 부하에 따라 흔들리므로 실행마다 다른 알고리즘이 뽑힐 수 있다. 공식 노트에는 같은 머신에서도 그럴 수 있다고 적혀 있다.
2. **알고리즘 자체**: 고른 알고리즘이 안에서 atomicAdd나 split-K 누적을 쓰면, 같은 알고리즘이라도 실행마다 결과가 다르다. weight gradient 계산(`wgrad`)에서 자주 나온다. 배치·공간 축 전체를 더해 작은 weight 텐서로 줄이기 때문이다.

PyTorch 소스에서 두 플래그가 쓰이는 곳은 `aten/src/ATen/native/cudnn/Conv_v8.cpp`이다. `run_single_conv`는 `if (!benchmark)`일 때 heuristic으로 정한 엔진을 쓰고, 아니면 후보를 실행해 본다. `filterEngineConfigs`는 `if (deterministic)`일 때 `CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC` 표시가 붙은 엔진을 후보에서 뺀다. `benchmark=False`는 선택을 고정하고, `deterministic=True`는 비결정 알고리즘을 후보에서 지운다. 두 플래그는 서로 다른 문제를 막는다.

1장의 모델에서 어느 연산이 범인인지 연산별로 확인했다(`probe_ops.py`, 같은 입력으로 20번 실행).

```text
conv 3->64 (B64,32x32)                   20회 중 다른 결과 20회
conv 64->64 (B64,32x32)                  20회 중 다른 결과 0회
conv 64->128 s2 (B64,32x32)              20회 중 다른 결과 0회
Linear 32768->10 bwd                     20회 중 다른 결과 0회
cross_entropy fwd+bwd                    20회 중 다른 결과 0회
```

입력 채널이 3인 첫 conv만 매번 다르다. 같은 모양에서 플래그별로 다시 본다(`nondet_conv.py`).

```python
import torch, torch.nn as nn
torch.manual_seed(0)
dev = "cuda"
x = torch.randn(64, 3, 32, 32, device=dev)
conv = nn.Conv2d(3, 64, 3, padding=1).to(dev)
gy = torch.randn(64, 64, 32, 32, device=dev)

def grads():
    conv.zero_grad(set_to_none=True)
    conv(x).backward(gy)
    return conv.weight.grad.clone(), conv.bias.grad.clone()

def trial(label, n=20):
    rw, rb = grads()
    dw = [int((grads()[0] != rw).sum()) for _ in range(n)]
    db = [int((grads()[1] != rb).sum()) for _ in range(n)]
    maxd = max((grads()[0] - rw).abs().max().item() for _ in range(n))
    print(f"{label:22s} weight.grad 다른 원소 수(최대) {max(dw)}/{rw.numel()}, "
          f"bias.grad {max(db)}/{rb.numel()}, 최대 차이 {maxd:.3e}")

trial("기본")
torch.backends.cudnn.benchmark = True
trial("benchmark=True")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
trial("cudnn.deterministic")
torch.backends.cudnn.deterministic = False
torch.use_deterministic_algorithms(True)
trial("use_deterministic")
```

```text
기본                     weight.grad 다른 원소 수(최대) 1530/1728, bias.grad 0/64, 최대 차이 3.662e-04
benchmark=True         weight.grad 다른 원소 수(최대) 1539/1728, bias.grad 0/64, 최대 차이 3.662e-04
cudnn.deterministic    weight.grad 다른 원소 수(최대) 0/1728, bias.grad 0/64, 최대 차이 0.000e+00
use_deterministic      weight.grad 다른 원소 수(최대) 0/1728, bias.grad 0/64, 최대 차이 0.000e+00
```

차이는 `weight.grad`에서만 나온다. 기본값 `benchmark=False`에서도 1728개 가운데 1530개가 다르다. 이 경우의 원인은 알고리즘 선택이 아니라 heuristic이 고른 wgrad 알고리즘 자체이다. 그래서 `benchmark=False`만으로는 막지 못하고, `cudnn.deterministic=True`나 `use_deterministic_algorithms(True)`가 필요하다. `use_deterministic_algorithms(True)`는 cuDNN conv에도 결정적 알고리즘을 요구하므로 `cudnn.deterministic`을 따로 켜지 않아도 된다(PyTorch 문서의 목록에 CUDA `Conv1d/2d/3d`가 있다).

같은 실험을 `Conv2d(64, 64)`, 입력 `64×64×56×56`으로도 돌렸다. 이때는 세 설정 모두 20번 중 0번 달랐다. 비결정 알고리즘이 뽑히는지는 텐서 모양, GPU, cuDNN 버전에 따라 달라진다. "conv backward는 항상 비결정적이다"라고 말할 수는 없다.

### 3.5 cuBLAS workspace

예전 문서는 CUDA 10.2 이상에서 결정적 모드로 행렬곱을 쓰려면 `CUBLAS_WORKSPACE_CONFIG=:4096:8`(또는 `:16:8`)을 설정하라고 안내했다. 설정하지 않으면 `RuntimeError`가 났다. cuBLAS가 여러 stream에서 workspace를 나눠 쓸 때 reduction 순서가 바뀔 수 있기 때문이다.

이 환경(PyTorch 2.11, CUDA 12.8)에서는 환경 변수 없이 결정적 모드로 행렬곱을 해도 오류가 나지 않았다(4.1절 출력). PyTorch main 브랜치 소스에서도 `CUBLAS_WORKSPACE_CONFIG`는 `aten/src/ATen/cuda/CublasHandlePool.cpp`의 `parseChosenWorkspaceSize()`에서 workspace 크기를 읽는 데만 쓰인다. 결정적 모드를 검사하는 코드는 찾지 못했다. 최신 재현성 노트에도 이 변수가 나오지 않는다. 같은 크기의 행렬곱 20번도 비트 단위로 같았다(`misc_limits.py`).

```text
matmul 20회 중 다른 결과: 0
```

다만 이 결과는 단일 stream, 이 GPU, 이 버전에서 확인한 것이다. 예전 CUDA·PyTorch 버전을 쓰거나 여러 stream에서 행렬곱을 돌린다면 `CUBLAS_WORKSPACE_CONFIG=:4096:8`을 설정해 두는 편이 안전하다. 이 변수는 CUDA 컨텍스트가 만들어지기 전에 읽히므로 스크립트 실행 전에 환경 변수로 넣는다.

## 4. use_deterministic_algorithms의 효과와 오류

### 4.1 무엇을 바꾸는가

`torch/__init__.py`의 구현은 두 줄이다.

```python
import torch._inductor.config as inductor_config

inductor_config.deterministic = mode
_C._set_deterministic_algorithms(mode, warn_only=warn_only)
```

C++ 쪽 전역 플래그(`at::globalContext().deterministicAlgorithms()`)를 켜고, `torch.compile`의 Inductor 결정적 모드도 함께 켠다. Inductor 결정적 모드는 수치에 영향을 주는 on-device 벤치마킹(matmul padding 판단, 템플릿 autotune, reduction config autotune)을 건너뛴다. 커널은 이 플래그를 보고 다음 세 가지 중 하나로 동작한다.

| 경우 | 동작 | 예 (PyTorch 2.11 docstring) |
|---|---|---|
| 결정적 구현이 따로 있음 | 그 구현으로 바꾼다 | CUDA `index_add`, `scatter_add_`, `index_put(accumulate=False)`, CUDA conv |
| 결정적 구현이 없음 | `RuntimeError` | CUDA `AdaptiveAvgPool2d` backward, `histc`, `MaxUnpool2d`, `bincount(weights)` |
| 처음부터 결정적 | 아무것도 안 한다 | 대부분의 elementwise 연산, 이 환경의 cuBLAS matmul |

오류는 `aten/src/ATen/Context.cpp`의 `Context::alertNotDeterministic(caller)`에서 난다. 비결정 커널은 실행 전에 이 함수를 부르고, 플래그가 켜져 있으면 `warn_only`에 따라 `TORCH_WARN` 또는 `TORCH_CHECK(false, caller, " does not have a deterministic implementation, ...")`를 낸다.

`det_errors.py`로 docstring에 적힌 연산 몇 개를 직접 시험했다.

```python
import os, warnings, torch, torch.nn as nn, torch.nn.functional as F
print("CUBLAS_WORKSPACE_CONFIG =", os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
torch.use_deterministic_algorithms(True)
dev = "cuda"

def try_(name, fn):
    try:
        fn(); torch.cuda.synchronize()
        print(f"{name}: 통과")
    except RuntimeError as e:
        print(f"{name}: RuntimeError\n  {str(e).splitlines()[0][:300]}")

x = torch.randn(8, 3, 32, 32, device=dev, requires_grad=True)
try_("AdaptiveAvgPool2d backward", lambda: nn.AdaptiveAvgPool2d(7)(x).sum().backward())
try_("interpolate(bilinear) backward", lambda: F.interpolate(x, scale_factor=2, mode="bilinear").sum().backward())
try_("histc", lambda: torch.histc(torch.randn(1000, device=dev), bins=10))
try_("cumsum float", lambda: torch.randn(1000, device=dev).cumsum(0))
a = torch.randn(256, 256, device=dev)
try_("matmul (cuBLAS)", lambda: a @ a)
try_("index_add_", lambda: torch.zeros(10, device=dev).index_add_(0, torch.randint(0, 10, (100,), device=dev), torch.randn(100, device=dev)))
```

```text
CUBLAS_WORKSPACE_CONFIG = None
AdaptiveAvgPool2d backward: RuntimeError
  adaptive_avg_pool2d_backward_cuda does not have a deterministic implementation, but you set 'torch.use_deterministic_algorithms(True)'. You can turn off determinism just for this operation, or you can use the 'warn_only=True' option, if that's acceptable for your application. You can also file an is
interpolate(bilinear) backward: 통과
histc: RuntimeError
  _histc_cuda with floating point input does not have a deterministic implementation, but you set 'torch.use_deterministic_algorithms(True)'. You can turn off determinism just for this operation, or you can use the 'warn_only=True' option, if that's acceptable for your application. You can also file a
cumsum float: 통과
matmul (cuBLAS): 통과
index_add_: 통과
```

(오류 메시지는 첫 줄을 300자로 잘랐다.)

`interpolate(bilinear)` backward와 부동소수점 `cumsum`은 2.11 docstring에서 "오류를 낸다" 목록에 있지만 실제로는 통과했다. docstring의 오류 목록에는 CUDA `NLLLoss`도 있지만, `cross_entropy`를 쓴 1장의 학습은 결정적 모드로 200스텝이 문제없이 돌았다. 이후 버전에서 결정적 구현이 추가되었는데 docstring 목록이 따라가지 못한 것으로 보인다. docstring 목록을 보는 것보다 자기 모델을 결정적 모드로 한 번 돌려 보는 편이 정확하다.

### 4.2 warn_only

결정적 구현이 없는 연산이 하나 있다고 전체를 포기할 필요는 없다. `warn_only=True`는 오류 대신 경고를 내고 비결정 커널을 그대로 쓴다.

```python
torch.use_deterministic_algorithms(True, warn_only=True)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    nn.AdaptiveAvgPool2d(7)(x).sum().backward()
    torch.cuda.synchronize()
    for ww in w:
        print("UserWarning:", str(ww.message).splitlines()[0][:300])
print("is_deterministic_algorithms_warn_only_enabled =", torch.is_deterministic_algorithms_warn_only_enabled())
```

```text
--- warn_only=True ---
UserWarning: adaptive_avg_pool2d_backward_cuda does not have a deterministic implementation, but you set 'torch.use_deterministic_algorithms(True, warn_only=True)'. You can file an issue at https://github.com/pytorch/pytorch/issues to help us prioritize adding deterministic support for this operation. (Triggered
is_deterministic_algorithms_warn_only_enabled = True
```

`warn_only=True`는 재현성을 보장하는 설정이 아니다. 경고가 난 연산은 여전히 비결정적이다. 쓸모는 두 가지이다. 한 번 돌려 보면 모델에 비결정 연산이 몇 개, 어디에 있는지 목록을 얻을 수 있다. 나머지 연산만이라도 결정적으로 만들어 차이의 원천을 줄일 수도 있다. 근본적으로 고치려면 경고가 난 연산을 결정적 연산으로 바꾼다. 예를 들어 `AdaptiveAvgPool2d((1, 1))`은 `x.mean(dim=(2, 3), keepdim=True)`로 바꿀 수 있다. 일반 출력 크기에서는 입력 크기가 출력 크기의 배수일 때 `AvgPool2d`로 바꿀 수 있다.

`torch.set_deterministic_debug_mode("warn")`은 `warn_only=True`와 같은 설정을 문자열·정수로 지정하는 대체 인터페이스이다.

### 4.3 fill_uninitialized_memory

결정적 모드에서는 `torch.empty`처럼 초기화하지 않은 메모리를 돌려주는 연산이 그 메모리를 정해진 값으로 채운다. `torch.utils.deterministic.fill_uninitialized_memory`가 이 동작을 제어하고 기본값은 `True`이다(`fill_check.py`).

```python
print("fill_uninitialized_memory =", torch.utils.deterministic.fill_uninitialized_memory)
torch.use_deterministic_algorithms(True)
print(torch.empty(3, device="cuda"), torch.empty(3, dtype=torch.int32, device="cuda"))
```

```text
fill_uninitialized_memory = True
tensor([nan, nan, nan], device='cuda:0') tensor([2147483647, 2147483647, 2147483647], device='cuda:0',
       dtype=torch.int32)
```

부동소수점은 NaN, 정수는 최댓값으로 채운다. 초기화하지 않은 값을 실수로 읽는 버그가 실행마다 다른 쓰레기 값 대신 NaN으로 드러난다. 채우는 데 비용이 들기 때문에, 그런 버그가 없다고 확신하면 이 동작을 꺼서 속도를 되찾을 수 있다.

## 5. 측정: 결정적 모드의 비용

결정적 경로는 정렬이나 추가 패스를 거치므로 느리다. 연산별 비용과 학습 한 스텝의 비용을 쟀다(`bench_det.py`, `bench_train.py`). 조건은 RTX 3060, FP32, 설정별 워밍업 5~20회이다. 값은 `torch.utils.benchmark.Timer.blocked_autorange`(최소 1~2초)로 잰 중앙값이다. 측정하는 동안 다른 작업은 돌리지 않았다.

| 연산 | 크기 | 기본 (ms) | 결정적 (ms) | 배율 |
|---|---|---:|---:|---:|
| `index_add_` | 원소 4M → 출력 1K | 0.646 | 5.933 | **9.18×** |
| `scatter_add_` | 원소 4M → 출력 1M | 1.258 | 8.313 | 6.61× |
| `Embedding` backward | 어휘 50K×256, 토큰 64×512 | 1.429 | 2.072 | 1.45× |
| `Conv2d` fwd+bwd | 32×64×56×56, 3×3 | 2.446 | 2.476 | 1.01× |

| 모드 | 1장 CNN 학습 1스텝 (ms) | 기본 대비 |
|---|---:|---:|
| 기본 | **4.914** | 1.00× |
| `cudnn.benchmark=True` | 4.938 | 1.00× |
| `cudnn.deterministic=True` | 5.042 | 1.03× |
| `use_deterministic_algorithms(True)` | 5.068 | 1.03× |

![결정적 모드의 속도 비용](/assets/img/posts/pytorch-reproducibility-determinism/det-cost.webp)
_그림 2. 누적형 연산(index_add_, scatter_add_)은 결정적 경로에서 6~9배 느려진다. conv와 CNN 학습 스텝은 1~3% 차이이다. (출처: 직접 작성)_

비용은 연산 종류에 따라 크게 갈린다. `index_add_`·`scatter_add_` 자체는 6~9배 느려진다. 원소 400만 개를 정렬하는 비용이 atomicAdd 한 번보다 훨씬 크기 때문이다. 반면 1장의 CNN은 3% 느려질 뿐이다. 이 모델에서 결정적 경로로 바뀐 것은 첫 conv의 wgrad 하나이고, 나머지는 원래 결정적이었다. 이 모델은 작아서 `cudnn.benchmark=True`의 이득도 보이지 않았다.

그러므로 결정적 모드의 비용은 "모델 전체 시간 중 누적형 연산이 차지하는 비율"로 정해진다. GNN, 큰 어휘의 임베딩, 포인트 클라우드처럼 scatter 계열이 많은 모델은 크게 느려질 수 있다. CNN·Transformer 위주 모델은 대개 몇 % 수준이다. 이 수치는 이 환경에서 잰 것이므로 자기 모델에서는 프로파일러로 다시 재는 것이 맞다([PyTorch Profiler 글]({% post_url 2026-02-17-pytorch-profiler-nsight %})).

## 6. 한계: 결정적 모드로도 막지 못하는 것

### 6.1 배치 크기가 바뀌면 같은 샘플도 값이 달라진다

결정적 모드는 "같은 입력, 같은 소프트웨어·하드웨어에서 같은 출력"을 약속한다. 입력 모양이 바뀌면 이 약속은 적용되지 않는다. 같은 샘플을 배치 64의 한 행으로 넣을 때와 배치 1로 넣을 때를 비교한다(`misc_limits.py`).

```python
W = torch.randn(1024, 1024, device=dev); X = torch.randn(64, 1024, device=dev)
full = X @ W.T
one = X[:1] @ W.T
print("배치 64의 0번 행 vs 배치 1: 다른 원소", int((full[0] != one[0]).sum()), "/ 1024, 최대 차이",
      f"{(full[0]-one[0]).abs().max().item():.3e}")
torch.use_deterministic_algorithms(True)
full = X @ W.T; one = X[:1] @ W.T
print("[결정적] 배치 64 vs 배치 1: 다른 원소", int((full[0] != one[0]).sum()), "/ 1024")
```

```text
배치 64의 0번 행 vs 배치 1: 다른 원소 917 / 1024, 최대 차이 3.529e-05
[결정적] 배치 64 vs 배치 1: 다른 원소 917 / 1024
```

결정적 모드를 켜도 917개가 다르다. cuBLAS는 행렬 모양에 따라 다른 커널과 타일 분할을 고른다. 내적의 덧셈 순서가 커널마다 다르므로 같은 행이라도 값이 달라진다. 각 커널은 결정적이지만 배치 크기에 따라 선택되는 커널이 바뀐다. 같은 이유로 GPU 개수를 바꿔 GPU당 배치가 달라지거나, 평가 배치 크기를 바꾸거나, 마지막 배치가 짧아지는 경우에도 비트 단위 일치는 기대할 수 없다. 추론 서버에서 동적 배칭을 쓸 때도 같은 요청의 값이 배치 구성에 따라 달라진다.

### 6.2 환경이 바뀌면 보장하지 않는다

[재현성 노트](https://docs.pytorch.org/docs/stable/notes/randomness.html)는 첫 문단에서 범위를 분명히 한다.

> "Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms."

GPU 모델이 바뀌면 SM 개수와 cuDNN·cuBLAS의 heuristic이 바뀐다. 드라이버, CUDA, cuDNN 버전이 바뀌면 같은 이름의 알고리즘도 구현이 바뀔 수 있다. CPU와 GPU 결과가 비트 단위로 같을 이유도 없다. 이런 차이는 `use_deterministic_algorithms`로 막을 수 없다.

![재현 가능성의 범위](/assets/img/posts/pytorch-reproducibility-determinism/repro-scope.webp)
_그림 3. 위 두 층은 시드와 결정적 설정으로 비트 단위 재현이 된다. 아래 두 층은 설정으로 막을 수 없으므로 허용 오차로 비교한다. (출처: 직접 작성)_

### 6.3 그 밖의 원천

- **분산 학습**: all-reduce의 reduction 순서는 통신 백엔드와 알고리즘(ring, tree)이 정한다. GPU 수가 바뀌면 GPU당 배치와 더하는 순서가 함께 바뀌므로 6.1절과 같은 이유로 결과가 달라진다. 이 환경(GPU 1장, Gloo)에서는 확인하지 않았다([집합 통신 글]({% post_url 2025-05-21-distributed-collective-communication %})).
- **TF32**: Ampere 이상에서 TF32 설정을 켜고 끈 두 실행은 행렬곱 정밀도가 달라 결과가 다르다. 결정성 플래그와 별개의 설정이므로 실험 기록에 남긴다([FP16·BF16·FP8 정밀도 글]({% post_url 2026-01-19-fp16-bf16-fp8-precision %})).
- **겹치는 메모리에 in-place 쓰기**: `expand`로 만든 텐서에 in-place 연산을 하면 여러 스레드가 같은 위치에 쓴다. docstring에는 결정적 플래그가 이 경우를 감지하지 못한다고 적혀 있다.

## 7. 체크리스트

학습을 재현하는 데 필요한 설정을 한곳에 모으면 다음과 같다.

```python
import os, random, numpy as np, torch

# 예전 CUDA·PyTorch에서 필요. CUDA 컨텍스트 생성 전에 설정해야 하므로 셸에서 넣는 편이 안전하다
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)          # CPU + 모든 CUDA 장치

set_seed(0)
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)   # cuDNN conv 포함. 없는 연산은 RuntimeError
torch.backends.cuda.matmul.allow_tf32 = False  # 정밀도 설정도 고정해 기록한다

g = torch.Generator().manual_seed(0)
# loader = DataLoader(ds, shuffle=True, num_workers=4, generator=g)
# 다른 라이브러리의 전역 RNG를 쓰면 worker_init_fn에서 torch.initial_seed()로 시드한다
```

- 시드는 Python·NumPy·PyTorch 세 개를 모두 고정한다. DataLoader에는 `generator`를 넘겨 전역 RNG 소비와 분리한다.
- `use_deterministic_algorithms(True)`를 켜고 학습을 한 번 돌려 `RuntimeError`가 나는 연산을 찾는다. 대체 연산으로 바꾸거나, 그 연산만 비결정으로 남길지 정한다.
- `warn_only=True`는 비결정 연산 목록을 얻는 도구이다. 재현성을 보장하지 않는다.
- 결정적 모드의 비용은 scatter 계열 연산 비중에 따라 달라진다. 자기 모델에서 스텝 시간을 재고, 디버깅·회귀 테스트에서만 켤지 학습 전체에 켤지 정한다.
- 비교 기준을 정한다. 같은 머신·같은 환경의 회귀 테스트는 비트 일치(`torch.equal`)로 본다. 다른 GPU, 다른 배치 크기, 다른 라이브러리 버전 사이의 비교는 `torch.testing.assert_close`처럼 허용 오차로 본다.
- 실험 기록에 GPU 이름, 드라이버, `torch.__version__`, `torch.version.cuda`, `torch.backends.cudnn.version()`, 배치 크기, 결정성 플래그를 남긴다.
- 체크포인트에서 재개할 때 재현하려면 모델·옵티마이저뿐 아니라 RNG 상태(`torch.get_rng_state`, `torch.cuda.get_rng_state_all`, NumPy, `random`, DataLoader `generator` 상태)도 저장한다.

## 8. 정리

- 시드는 난수만 고정한다. GPU의 비결정성은 난수가 없는 연산에서 나온다.
- 원천은 덧셈 순서이다. atomicAdd로 누적하는 `index_add_`·`scatter_add_`와 embedding·gather backward, 그리고 일부 cuDNN 알고리즘(이 글에서는 입력 채널 3인 conv의 weight gradient)이 실행마다 다른 순서로 더한다.
- `cudnn.benchmark=False`는 알고리즘 선택만 고정한다. 비결정 알고리즘 자체는 `cudnn.deterministic=True` 또는 `use_deterministic_algorithms(True)`로 막는다.
- 결정적 모드로 1장의 학습은 새 프로세스에서도 loss까지 비트 단위로 같아졌다. 비용은 이 CNN에서 3%, 누적형 연산 단독으로는 6~9배였다.
- 배치 크기, GPU, 드라이버, 라이브러리 버전이 바뀌면 결정적 모드로도 같은 결과를 보장하지 않는다. 그 범위의 비교는 허용 오차로 한다.

다음 글은 [양자화 정리: PTQ vs QAT]({% post_url 2026-11-12-pytorch-quantization-ptq-qat %})이다. 학습 중 NaN이 나는 원인을 추적하는 방법은 [Loss가 NaN이 되는 원인 추적]({% post_url 2026-09-25-pytorch-nan-loss-debugging %})에서 다룬다.

## 참고 자료

- PyTorch 문서, [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)
- PyTorch 문서, [torch.use_deterministic_algorithms](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html)
- PyTorch 문서, [torch.utils.deterministic](https://docs.pytorch.org/docs/stable/deterministic.html)
- PyTorch 문서, [torch.utils.data: Randomness in multi-process data loading](https://docs.pytorch.org/docs/stable/data.html#data-loading-randomness)
- PyTorch 소스, [torch/\_\_init\_\_.py](https://github.com/pytorch/pytorch/blob/main/torch/__init__.py) (`use_deterministic_algorithms`)
- PyTorch 소스, [torch/utils/data/_utils/worker.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/data/_utils/worker.py) (`_worker_loop`, `_generate_state`)
- PyTorch 소스, [torch/utils/data/dataloader.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/data/dataloader.py) (`_base_seed`)
- PyTorch 소스, [aten/src/ATen/Context.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/Context.cpp) (`alertNotDeterministic`)
- PyTorch 소스, [aten/src/ATen/native/TensorAdvancedIndexing.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/TensorAdvancedIndexing.cpp) (`_index_put_impl_`, `index_put_with_sort_stub`)
- PyTorch 소스, [aten/src/ATen/native/cuda/Indexing.cu](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/Indexing.cu) (`index_add` CUDA 커널)
- PyTorch 소스, [aten/src/ATen/native/cudnn/Conv_v8.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cudnn/Conv_v8.cpp) (`run_single_conv`, `filterEngineConfigs`)
- PyTorch 소스, [aten/src/ATen/cuda/CublasHandlePool.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/cuda/CublasHandlePool.cpp) (`parseChosenWorkspaceSize`)
- NVIDIA, [cuBLAS 문서: Results reproducibility](https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility)
- NVIDIA, [cuDNN 문서: Reproducibility (Determinism)](https://docs.nvidia.com/deeplearning/cudnn/latest/developer/misc.html)
