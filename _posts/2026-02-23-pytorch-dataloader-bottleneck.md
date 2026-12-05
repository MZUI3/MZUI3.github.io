---
title: "[PyTorch] DataLoader 병목 해결: prefetch, persistent workers, WebDataset·FFCV"
date: 2026-02-23 22:08:00 +0900
last_modified_at: 2026-05-03 20:59:00 +0900
categories: [PyTorch, Performance]
tags: [pytorch, dataloader, num-workers, persistent-workers, prefetch-factor, webdataset, ffcv, nvjpeg, data-pipeline]
description: "GPU가 데이터를 기다리는지 처리량 분리 측정과 프로파일러로 판단하고, worker 구조와 인자, Windows spawn의 worker 시작 비용, 디코딩 비용 줄이기, WebDataset tar 샤드, GPU prefetcher 결합을 합성 JPEG 3000장으로 측정한다."
---

> - **먼저 읽을 글**: [multiprocessing 시작 방식과 DataLoader]({% post_url 2025-03-06-python-multiprocessing-start-methods %}), [pinned memory와 non_blocking]({% post_url 2025-04-19-pytorch-pinned-memory-non-blocking %}), [CUDA Stream과 Event]({% post_url 2025-04-14-pytorch-cuda-streams-events %})
> - **다루는 API**: `DataLoader(num_workers, prefetch_factor, persistent_workers, pin_memory, collate_fn)`, `torchvision.io.decode_jpeg(device="cuda")`, `PIL.Image.draft`, `webdataset.WebDataset`, `torch.profiler`
{: .prompt-tip }

> GPU 사용률이 30%에서 오르지 않는다. `num_workers`를 4에서 8로 올렸더니 오히려 epoch이 느려졌다. 검증 루프는 매번 시작할 때 10초씩 멈춘다. 무엇이 GPU를 기다리게 하는지 모르는 상태에서 인자를 바꾸면 이런 결과가 나온다. 먼저 병목이 데이터인지 판단하고, 그다음 비용이 큰 순서로 고친다.

이 글의 실험은 `D:/pytorch-blog-lab/42-pytorch-dataloader-bottleneck/`에서 돌렸다. 데이터는 직접 합성한 JPEG 3000장이다. 크기 500×375, 품질 90, 용량은 장당 평균 85.0 KB로 합계 248.9 MB이다. 증강은 `RandomResizedCrop(224)`와 좌우 뒤집기이고, 모델은 torchvision ResNet-18(10클래스, AMP FP16, 배치 64)이다. 측정 기계는 Windows 11, RTX 3060 12GB, CPU 16스레드이며 multiprocessing 시작 방식은 `spawn`만 쓸 수 있다. 측정 당시 같은 기계에서 다른 실험과 게임 클라이언트가 CPU와 GPU를 같이 썼다. 그래서 수치는 절대값보다 같은 스크립트 안의 상대 비교로 읽어야 한다.

## 1. 판단법: 병목이 데이터인가

### 1.1 처리량을 셋으로 나눠 잰다

가장 확실한 방법은 같은 배치 크기로 처리량을 세 번 재는 것이다.

1. **모델만**: GPU에 올려 둔 가짜 배치로 학습 step만 반복한다. 데이터가 공짜일 때의 상한이다.
2. **데이터만**: `DataLoader`를 끝까지 순회하기만 하고 모델은 돌리지 않는다. 입력 파이프라인의 상한이다.
3. **학습**: 둘을 함께 돌린다.

학습 처리량은 두 상한 중 작은 쪽을 넘지 못한다. 학습 처리량이 데이터만 처리량에 붙어 있으면 데이터가 병목이고, 모델만 처리량에 붙어 있으면 GPU가 병목이다.

측정하는 동안 같은 PC에서 게임 클라이언트가 GPU를 같이 쓰고 있었다(`nvidia-smi pmon`에서 SM 약 40%). 부하가 수시로 바뀌므로 설정 8개를 한 epoch씩 번갈아 3바퀴 돌리고, 바퀴마다 같은 조건에서 비교했다.

```python
# exp8_interleave.py (발췌): 설정들을 한 epoch(1536장)씩 번갈아 3바퀴
l0  = mk(JpegFolder(n=N))
l8  = mk(JpegFolder(n=N), num_workers=8, persistent_workers=True)
l8p = mk(JpegFolder(n=N), num_workers=8, persistent_workers=True, pin_memory=True)
lc  = mk(TensorCache(n=N), num_workers=4, persistent_workers=True, pin_memory=True)
cases = [
    ("모델만(GPU 상주 배치)", None, None),
    ("데이터만 nw=0", l0, None),
    ("데이터만 nw=8 persistent", l8, None),
    ("학습 ① nw=0", l0, E.step),
    ("학습 ③ nw=8 persistent", l8, E.step),
    ("학습 ④ ③ + pin_memory", l8p, E.step),
    ("학습 ⑤ ④ + CUDA prefetcher", E.CudaPrefetcher(l8p), E.step_gpu),
    ("학습 ⑥ 텐서 캐시 nw=4 + pin + prefetcher", E.CudaPrefetcher(lc), E.step_gpu),
]
# 워밍업 epoch(worker 시작, cudnn.benchmark 탐색) 뒤
for r in range(ROUNDS):
    for name, ld, fn in cases:
        ...   # 모델만은 GPU에 둔 배치로 24 step, 나머지는 run_epochs(ld, 1, fn)
```

```python
# exp5_train.py (발췌): 학습 step. 정규화는 GPU에서 한다
def step_gpu(x, y):
    x = (x.float() - mean) / std
    with torch.autocast("cuda", dtype=torch.float16):
        loss = torch.nn.functional.cross_entropy(model(x), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

def step(x, y):   # CPU 배치를 GPU로 보낸 뒤 1 step
    step_gpu(x.to(dev, non_blocking=True), y.to(dev, non_blocking=True))
```

```text
측정 중 nvidia-smi GPU 사용률(각 측정 직전): 최소 17%, 중앙값 95.0%, 최대 100%
모델만(GPU 상주 배치)                         중앙값    369 img/s  (3회: 369, 351, 722)
데이터만 nw=0                              중앙값    212 img/s  (3회: 107, 212, 334)
데이터만 nw=8 persistent                   중앙값   1084 img/s  (3회: 1014, 1084, 1486)
학습 ① nw=0                              중앙값    162 img/s  (3회: 144, 162, 283)
학습 ③ nw=8 persistent                   중앙값    602 img/s  (3회: 243, 633, 602)
학습 ④ ③ + pin_memory                    중앙값    597 img/s  (3회: 234, 597, 640)
학습 ⑤ ④ + CUDA prefetcher               중앙값    634 img/s  (3회: 253, 642, 634)
학습 ⑥ 텐서 캐시 nw=4 + pin + prefetcher     중앙값    691 img/s  (3회: 299, 691, 704)
```

바퀴마다 GPU 부하가 달라 중앙값에는 여러 조건이 섞여 있다. 그래서 바퀴별로 읽는다. 부하가 가장 낮았던 3바퀴에서 모델만 상한은 722 img/s, 데이터만(`num_workers=0`) 상한은 334 img/s이다. 학습 ①은 283 img/s로 작은 쪽인 데이터 상한에 붙어 있다. 2바퀴에서도 학습 ① 162 img/s는 데이터만 212 img/s 아래에 있다. 이 설정에서 GPU는 데이터를 기다린다. `num_workers=8`과 `persistent_workers=True`로 데이터 상한을 1486 img/s로 올리면 학습 ③은 602 img/s가 되어 모델 쪽 상한에 가까워진다.

2바퀴의 모델만 351 img/s는 학습 ③보다 낮다. 24 step(약 4 s)짜리 짧은 측정이 게임 부하가 높은 순간에 걸린 것으로 보인다. 같은 기계에서 부하 없이 잰 값은 [CUDA Stream과 Event]({% post_url 2025-04-14-pytorch-cuda-streams-events %})에 있다. 그 글에서 같은 ResNet-18의 배치 64 step은 66.81 ms(약 960 img/s)였다.

판단 기준은 비율이다. 학습 처리량이 데이터만 처리량에 붙어 있고 모델만 처리량보다 한참 낮으면 데이터를 고친다. 반대로 학습 처리량이 모델만 처리량에 붙어 있으면 이 글의 처방은 효과가 없다. 그때는 AMP, `torch.compile`, 배치 크기 쪽을 본다.

### 1.2 프로파일러로 보기

`DataLoader`의 반복자는 `__next__`를 `torch.autograd.profiler.record_function`으로 감싼다. 프로파일러 결과에 `enumerate(DataLoader)#<반복자 클래스>.__next__`라는 이름으로 나오고, 그 CPU 시간이 메인 프로세스가 다음 배치를 기다린 시간이다(`torch/utils/data/dataloader.py`의 `_BaseDataLoaderIter.__next__`).

```python
# exp6_profile.py (발췌): 워밍업 epoch 뒤 10 step을 프로파일
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
    for _ in range(10):
        x, y = next(it)
        E.step(x, y)
    torch.cuda.synchronize()
rows = [e for e in p.key_averages() if e.key.startswith("enumerate(DataLoader)")]
```

```text
--- num_workers=0 (활성 10스텝) ---
enumerate(DataLoader)#_SingleProcessDataLoaderIter.__next__               3251.5 ms  (호출 10)
...
10스텝 벽시계 시간(프로파일러 오버헤드 포함)                                                4639.2 ms
--- num_workers=8 (활성 10스텝) ---
enumerate(DataLoader)#_MultiProcessingDataLoaderIter.__next__                1.7 ms  (호출 10)
...
10스텝 벽시계 시간(프로파일러 오버헤드 포함)                                                2974.2 ms
```

(두 번 실행한 출력에서 다른 연산자 행을 `...`로 줄였다. `num_workers=8`은 `persistent_workers=True`, `pin_memory=True`이다.)

`num_workers=0`에서는 10 step 4639.2 ms 가운데 3251.5 ms(70%)가 `__next__` 안에서 쓰였다. 단일 프로세스 반복자는 이 시간 동안 메인 프로세스에서 직접 디코딩한다. `num_workers=8`에서는 `__next__`가 1.7 ms이다. worker가 미리 만든 배치를 큐에서 꺼내기만 하기 때문이다. 다중 프로세스 반복자에서도 이 값이 크면 worker가 생산 속도를 못 따라가고 있다는 뜻이다.

이 이름만 찾으면 되므로 TensorBoard 없이 `key_averages()`로도 판단할 수 있다. 타임라인에서 GPU가 비는 구간과 이 구간이 겹치는지 보는 방법은 [PyTorch Profiler·Nsight Systems로 GPU 병목 찾기]({% post_url 2026-02-17-pytorch-profiler-nsight %})에서 다룬다.

## 2. worker 구조와 인자

`num_workers > 0`이면 `DataLoader.__iter__`는 `_MultiProcessingDataLoaderIter`를 만든다. 구조는 그림 1과 같다.

![DataLoader multiprocessing 구조](/assets/img/posts/pytorch-dataloader-bottleneck/dataloader-workers.webp)
_그림 1. 메인 프로세스가 인덱스를 worker별 index_queue에 넣고, worker는 샘플을 읽어 collate한 배치를 결과 큐로 돌려준다. pin_memory=True이면 메인 프로세스의 스레드 하나가 배치를 pinned 메모리로 옮긴다. (출처: PyTorch 소스 torch/utils/data/dataloader.py를 바탕으로 직접 작성)_

PyTorch 2.11 소스에서 확인한 인자별 동작은 다음과 같다.

- **`num_workers`**: worker 프로세스 수이다. `__init__`에서 worker마다 `multiprocessing_context.Queue()`와 `Process(target=_utils.worker._worker_loop, ...)`를 만들고 `start()`한다. worker 안에서는 `_worker_loop`가 `torch.set_num_threads(1)`을 부른다(`_utils/worker.py`). worker 하나가 intra-op 스레드를 여러 개 쓰지 않게 하려는 것이다.
- **`prefetch_factor`**: worker 하나가 미리 받아 두는 배치 수이다. 기본값은 `num_workers > 0`일 때 2이다. `_try_put_index()`는 미처리 작업이 `prefetch_factor * num_workers`에 이르면 더 넣지 않는다. epoch 시작 때(`_reset`)도 같은 수만큼 인덱스를 미리 넣는다.
- **`persistent_workers`**: `True`이면 `DataLoader.__iter__`가 반복자를 한 번만 만들고, 다음 epoch부터 `self._iterator._reset(self)`만 부른다. `_reset`은 worker마다 `_ResumeIteration`을 보내고, worker 수만큼 응답을 받은 뒤 다시 prefetch를 시작한다. 프로세스를 다시 띄우지 않는다.
- **`pin_memory`**: `True`이면 `pin_memory_thread`가 `worker_result_queue`에서 배치를 꺼내 `pin_memory()`를 적용한 뒤 `data_queue`에 넣는다. 이 스레드도 `torch.set_num_threads(1)`로 시작한다(`_utils/pin_memory.py`의 `_pin_memory_loop`). pinned 메모리가 왜 필요한지는 [pinned memory와 non_blocking]({% post_url 2025-04-19-pytorch-pinned-memory-non-blocking %})에서 다뤘다.
- **`batch_size`와 `collate_fn`**: worker는 인덱스 묶음 하나를 받아 `dataset[i]`를 배치 크기만큼 부르고 `collate_fn`으로 합친다. 기본 `default_collate`는 텐서를 `torch.stack`한다. 배치가 클수록 큐로 오가는 메시지 수는 줄지만, 첫 배치까지 걸리는 시간은 길어진다.
- **`in_order`**: 기본 `True`이다. `data_queue`에서 꺼낸 결과를 인덱스 순서대로 돌려주므로, 느린 샘플 하나가 있으면 뒤 배치가 다 준비돼도 기다린다. `False`이면 먼저 끝난 배치를 돌려주지만 재현성이 깨질 수 있다고 docstring이 경고한다.

이 구조에서 두 가지를 읽을 수 있다. 첫째, prefetch는 worker가 배치를 만드는 속도의 상한을 올리지 않는다. 디코딩이 느리면 큐가 비고, `prefetch_factor`를 키워도 큐가 비는 시점만 늦어진다. 둘째, worker 프로세스를 띄우는 비용은 `persistent_workers=False`일 때 epoch마다 반복된다.

## 3. 실험: 인자별 처리량

### 3.1 측정 조건

데이터만 순회하고 모델은 돌리지 않았다. JPEG 1536장(배치 64 × 24)을 PIL로 디코딩하고 `RandomResizedCrop(224)`·뒤집기·`PILToTensor`를 적용한다. epoch 3번을 돌려 1 epoch과 2~3 epoch 평균을 따로 적었다. 처리량은 2~3 epoch 평균으로 계산했다.

```python
# exp2_workers.py (발췌)
def bench(name, epochs=3, **kw):
    ds = JpegFolder(n=1536)
    loader = DataLoader(ds, batch_size=64, shuffle=True, drop_last=True, **kw)
    res = run_epochs(loader, epochs)   # epoch별 (시간, 첫 배치 지연, 샘플 수)
    ...
bench("nw=0", num_workers=0)
for nw in [2, 4, 8, 12]:
    bench(f"nw={nw}", num_workers=nw)
for nw in [4, 8, 12]:
    bench(f"nw={nw} persistent", num_workers=nw, persistent_workers=True)
```

```text
nw=0                               | 1에폭  4.10 s | 2~3에폭 평균  3.45 s | 첫 배치  0.15 /  0.14 s |    445 img/s
nw=2                               | 1에폭 10.27 s | 2~3에폭 평균 10.50 s | 첫 배치  8.09 /  8.28 s |    146 img/s
nw=4                               | 1에폭 10.68 s | 2~3에폭 평균 10.38 s | 첫 배치  9.01 /  8.85 s |    148 img/s
nw=8                               | 1에폭 14.44 s | 2~3에폭 평균 13.73 s | 첫 배치 12.62 / 12.04 s |    112 img/s
nw=12                              | 1에폭 20.73 s | 2~3에폭 평균 21.89 s | 첫 배치 17.94 / 18.04 s |     70 img/s
nw=4 persistent                    | 1에폭 13.09 s | 2~3에폭 평균  1.15 s | 첫 배치 11.92 /  0.18 s |   1335 img/s
nw=8 persistent                    | 1에폭 14.28 s | 2~3에폭 평균  0.81 s | 첫 배치 13.70 /  0.29 s |   1899 img/s
nw=12 persistent                   | 1에폭 18.39 s | 2~3에폭 평균  0.71 s | 첫 배치 17.79 /  0.35 s |   2153 img/s
```

(두 묶음을 따로 실행한 출력을 이어 붙였다.)

![persistent_workers 유무에 따른 epoch 시간](/assets/img/posts/pytorch-dataloader-bottleneck/epoch-time-persistent.webp)
_그림 2. persistent_workers=False이면 worker를 늘릴수록 epoch이 오히려 느려진다. 늘어난 시간은 거의 다 첫 배치 전의 worker 시작 시간이다. (출처: 직접 작성)_

| 설정 | 2~3 epoch 평균 (s) | 첫 배치, 2 epoch 이후 (s) | 처리량 (img/s) |
|---|---:|---:|---:|
| `num_workers=0` | 3.45 | 0.14 | 445 |
| `num_workers=8` | 13.73 | 12.04 | 112 |
| `num_workers=8`, `persistent_workers=True` | 0.81 | 0.29 | 1899 |
| `num_workers=12`, `persistent_workers=True` | **0.71** | 0.35 | **2153** |

`persistent_workers=False`이면 `num_workers=2`부터 epoch이 `num_workers=0`보다 3배 느리다. 2~3 epoch의 첫 배치 지연이 8~18 s이고 epoch 시간 대부분이 여기에 들어간다. `persistent_workers=True`로 바꾸면 2 epoch부터 첫 배치가 0.18~0.35 s로 줄고, 처리량은 worker 수에 따라 1335 → 1899 → 2153 img/s로 늘어난다. 단, 1 epoch에는 시작 비용을 한 번 그대로 낸다.

### 3.2 worker 시작 비용의 정체: import

spawn은 새 파이썬 인터프리터를 띄운다. 자식 프로세스는 메인 모듈을 다시 import하고, pickle된 `Dataset`을 풀면서 그 클래스가 있는 모듈도 import한다. 이 실험의 `JpegFolder`는 `common.py`에 있고 `common.py`는 torch와 torchvision을 import한다. 그 비용을 따로 쟀다.

```python
# exp7_startup.py (발췌): 새 프로세스의 import 시간과, 디코딩 없는 데이터셋의 첫 배치 시간
for mod in ["pass", "import torch", "import torch, torchvision"]:
    subprocess.run([sys.executable, "-c", mod], check=True)   # 3회 중앙값

class Zeros(Dataset):          # torch만 import하는 모듈에 정의
    def __len__(self): return 4096
    def __getitem__(self, i): return torch.zeros(3, 8, 8), 0
```

```text
새 프로세스 + pass                      :  0.08 s
새 프로세스 + import torch              :  5.96 s
새 프로세스 + import torch, torchvision : 12.31 s
iter() → 첫 배치, num_workers=1 :  9.22 s (3회 중앙값)
iter() → 첫 배치, num_workers=2 :  9.61 s (3회 중앙값)
iter() → 첫 배치, num_workers=4 :  6.59 s (3회 중앙값)
iter() → 첫 배치, num_workers=8 :  9.72 s (3회 중앙값)
iter() → 첫 배치, num_workers=12: 14.51 s (3회 중앙값)
```

빈 인터프리터는 0.08 s에 뜨지만 `import torch`에는 5.96 s, torchvision까지 넣으면 12.31 s가 걸린다. 다른 실험이 CPU를 쓰는 동안 잰 값이라 한가한 기계에서보다 크다. [multiprocessing 시작 방식 글]({% post_url 2025-03-06-python-multiprocessing-start-methods %})에서는 같은 기계에서 첫 배치까지 약 5 s가 걸렸다. 그래도 순서는 같다. worker 시작 비용은 대부분 프로세스 생성이 아니라 import에서 나오고, worker를 늘리면 여러 프로세스가 동시에 import하느라 서로 느려진다(12개에서 14.5 s).

여기서 나오는 처방은 세 가지이다.

1. `persistent_workers=True`로 시작 비용을 학습 전체에서 한 번만 낸다. 검증 `DataLoader`도 epoch마다 새로 만들지 말고 한 번 만들어 둔다.
2. `Dataset` 클래스를 무거운 import가 없는 모듈에 둔다. 메인 스크립트의 최상위에서 쓰지 않는 라이브러리를 import하지 않는다. spawn worker는 이 import를 모두 다시 한다.
3. 짧은 epoch(소량 데이터, 검증)에서는 `num_workers=0`이 더 빠를 수 있다. 위 표에서 1536장 epoch은 `num_workers=0`이 3.45 s, persistent 없는 `num_workers=8`이 13.73 s였다.

### 3.3 prefetch_factor와 pin_memory

```python
# exp2_workers.py (발췌)
for pf in [1, 2, 4, 8]:
    bench(f"nw=8 persistent prefetch={pf}", num_workers=8, persistent_workers=True, prefetch_factor=pf)
bench("nw=8 persistent pin_memory", num_workers=8, persistent_workers=True, pin_memory=True)
```

```text
nw=8 persistent prefetch=1         | 1에폭 14.76 s | 2~3에폭 평균  0.70 s | 첫 배치 14.21 /  0.22 s |   2189 img/s
nw=8 persistent prefetch=2         | 1에폭 14.28 s | 2~3에폭 평균  0.83 s | 첫 배치 13.62 /  0.25 s |   1858 img/s
nw=8 persistent prefetch=4         | 1에폭 15.63 s | 2~3에폭 평균  0.78 s | 첫 배치 15.12 /  0.24 s |   1974 img/s
nw=8 persistent prefetch=8         | 1에폭 14.36 s | 2~3에폭 평균  0.81 s | 첫 배치 13.70 /  0.25 s |   1887 img/s
nw=8 persistent pin_memory         | 1에폭 14.61 s | 2~3에폭 평균  0.76 s | 첫 배치 14.21 /  0.24 s |   2014 img/s
```

`prefetch_factor` 1~8의 처리량은 1858~2189 img/s 사이에서 순서 없이 흔들린다. 데이터만 순회하면 소비자가 기다리지 않으므로 큐 깊이가 처리량에 영향을 주지 않는다. 2장의 소스에서 본 대로 prefetch는 worker의 생산 속도를 올리지 않는다. `prefetch_factor`는 샘플마다 디코딩 시간 편차가 커서 큐가 가끔 빌 때 도움이 된다. 메모리는 `prefetch_factor * num_workers`개 배치만큼 더 쓴다. `pin_memory=True`도 데이터만 순회할 때는 차이가 없었다. pinned 메모리의 효과는 GPU 복사와 겹칠 때 나타난다(6장).

## 4. 디코딩 비용 줄이기

worker를 늘려도 CPU 코어 수가 상한이다. 그다음에는 샘플 하나의 비용을 줄여야 한다. 이 비용을 단일 프로세스에서 쟀다(200장 × 5회, 중앙값).

```python
# exp3_decode.py (발췌)
class DraftJpeg(JpegFolder):
    """PIL draft: JPEG DCT 단계에서 1/2·1/4로 줄여 디코딩"""
    def __getitem__(self, i):
        img = Image.open(f"{self.dir}/{i:05d}.jpg")
        img.draft("RGB", (200, 150))  # 요청 크기 이상을 유지하는 가장 작은 배율 → 1/2(250x188)
        return self.tf(img.convert("RGB")), i % 10

gpu_rrc = v2.RandomResizedCrop(224, antialias=True)
def gpu_decode(xs):
    imgs = decode_jpeg(xs, device="cuda")  # 리스트를 한 번에 nvJPEG로
    return torch.stack([gpu_rrc(im) for im in imgs])

per_sample("PIL 원본 + RRC", JpegFolder(n=N))
per_sample("PIL draft + RRC", DraftJpeg(n=N))
per_sample("PIL 256 저장본 + crop", JpegFolder("jpg256", n=N, tf=small_tf))
per_sample("uint8 텐서 캐시 + crop", TensorCache(n=N))
```

```text
[샘플] PIL 원본 + RRC                 2.13 ms/장 (5회 중앙값, 범위 2.07~2.31)
[샘플] PIL draft + RRC              1.74 ms/장 (5회 중앙값, 범위 1.66~1.87)
[샘플] PIL 256 저장본 + crop           0.80 ms/장 (5회 중앙값, 범위 0.77~0.86)
[샘플] uint8 텐서 캐시 + crop           0.12 ms/장 (5회 중앙값, 범위 0.11~0.13)
[샘플] nvJPEG(GPU) + RRC, 64장 배치    1.26 ms/장
[샘플] nvJPEG(GPU) 디코딩만, 64장        0.97 ms/장
[샘플] decode_jpeg(CPU) 디코딩만        0.99 ms/장
[샘플] PIL 디코딩만                     1.25 ms/장
```

같은 방식을 `num_workers`를 둔 `DataLoader`(persistent, 3 epoch 중 2~3 epoch 평균)로도 쟀다.

```text
[loader] PIL 원본 + RRC               nw=8    2270 img/s
[loader] PIL draft(1/2) + RRC       nw=8    3153 img/s
[loader] PIL 256 저장본 + crop         nw=8    5130 img/s
[loader] uint8 텐서 캐시 + crop         nw=4   16031 img/s
[loader] uint8 텐서 캐시 + crop         nw=8   20270 img/s
[loader] nvJPEG(GPU) + RRC          nw=4     640 img/s
```

(세 번에 나눠 실행한 출력을 이어 붙였다.)

| 방법 | 샘플당 (ms, 단일 프로세스) | `DataLoader` 처리량 (img/s) | 대가 |
|---|---:|---:|---|
| PIL 원본 500×375 + `RandomResizedCrop` | 2.13 | 2270 (nw=8) | 없음 |
| `Image.draft`로 1/2 디코딩 + RRC | 1.74 | 3153 (nw=8) | crop 해상도가 반으로 준다 |
| 짧은 변 256으로 미리 저장 + `RandomCrop` | 0.80 | 5130 (nw=8) | 전처리 한 번, scale 증강 범위가 준다 |
| uint8 텐서 캐시(memmap) + crop | **0.12** | **20270** (nw=8) | 디스크 563 MB(JPEG 256 저장본의 약 10배) |
| nvJPEG(GPU) 디코딩 + GPU RRC | 1.26 | 640 (nw=4) | GPU 시간을 쓴다 |

각 방법의 원리와 주의점은 다음과 같다.

- **`Image.draft`**: JPEG는 8×8 DCT 블록 단위로 저장된다. libjpeg는 IDCT 단계에서 1/2·1/4·1/8 배율로 바로 줄여 디코딩할 수 있고, PIL에서는 `draft(mode, size)`로 이 기능을 쓴다. 요청한 `size` 이상을 유지하는 가장 작은 배율을 고르므로 크기를 잘못 넘기면 축소가 일어나지 않는다. 처음에 `(250, 188)`을 넘겼더니 1/2 배율에서 세로가 187.5로 188보다 작아져 원본 크기로 디코딩했다. `(200, 150)`으로 고친 뒤 `img.size`가 `(250, 188)`이 됐다. 원본이 학습 해상도보다 훨씬 큰 데이터셋(4K 사진 등)에서 효과가 크다.
- **작은 해상도로 미리 저장**: 학습에 224 crop만 쓴다면 원본을 매번 디코딩할 이유가 없다. 짧은 변 256으로 한 번 줄여 저장하면 파일이 85.0 KB에서 19.4 KB로 준다. 샘플당 비용은 2.13 ms에서 0.80 ms로 2.7배 줄고, loader 처리량은 2270 img/s에서 5130 img/s로 2.3배 늘었다. `RandomResizedCrop`의 scale 하한이 사실상 올라가므로 증강 분포는 달라진다.
- **텐서 캐시**: 디코딩을 아예 없앤다. 3000 × 3 × 256 × 256 uint8은 563 MB이다. `np.load(mmap_mode="r")`로 열면 OS 페이지 캐시가 공유되므로 worker 수만큼 메모리를 복사하지 않는다. memmap은 worker 안에서 처음 쓸 때 연다. spawn은 `Dataset`을 pickle해서 보내므로 `__init__`에서 연 배열은 통째로 복사돼 넘어간다. ImageNet 크기(128만 장)에서는 같은 형식이 약 250 GB라 디스크와 페이지 캐시 크기를 따져야 한다.
- **GPU 디코딩**: torchvision 0.26의 `decode_jpeg(device="cuda")`는 nvJPEG를 쓴다. docstring에는 리스트를 한 번에 넘기는 편이 개별 호출보다 효율적이라고 적혀 있다. 이 측정에서는 64장을 디코딩만 했을 때 0.97 ms/장으로 CPU `decode_jpeg`(0.99 ms/장)와 비슷했다. loader 처리량이 640 img/s로 낮은 것은 디코딩과 `RandomResizedCrop`을 메인 프로세스에서 이미지마다 따로 돌렸기 때문이다. 64장마다 작은 커널 수백 개를 띄우고, 이 커널이 GPU 시간을 두고 학습과 경쟁한다. GPU 디코딩은 CPU 코어가 부족하고 GPU가 남을 때 쓸 방법이다. 증강도 배치 단위 GPU 연산으로 바꿔야 이득이 난다(NVIDIA DALI가 이 방향이다).

## 5. 작은 파일이 많은 문제: WebDataset과 FFCV

### 5.1 문제

파일 하나가 샘플 하나이면 epoch마다 파일을 수백만 번 연다. 네트워크 파일 시스템이나 객체 저장소에서는 open 한 번이 수 ms이고, HDD에서는 임의 읽기가 순차 읽기보다 몇 배 느리다. **WebDataset**은 샘플을 tar 파일(샤드) 수십~수천 개로 묶고, 샤드를 순차로 읽으면서 메모리 버퍼에서 섞는다. 샘플은 같은 키를 가진 파일 묶음(`00001.jpg`, `00001.cls`)이다.

### 5.2 실습

3000장을 샤드 6개(샤드당 500장)로 묶었다. Windows 경로에는 함정이 하나 있다. webdataset 1.0.2는 `D:/.../train-0000.tar`의 `D:`를 URL 스킴으로 읽고 `no gopen handler defined` 오류를 낸다. 상대 경로를 쓰거나 `file:` 접두사를 붙인다.

```python
# make_shards.py (발췌): 상대 경로로 쓴다
with wds.ShardWriter("data/shards/train-%04d.tar", maxcount=500, verbose=0) as sink:
    for i, y in enumerate(labels):
        with open(f"data/jpg/{i:05d}.jpg", "rb") as f:
            sink.write({"__key__": f"{i:05d}", "jpg": f.read(), "cls": str(y).encode()})
```

```python
# exp4_webdataset.py (발췌)
def to_int(c):  # spawn worker로 보내려면 lambda가 아니라 최상위 함수여야 한다
    return int(c)

def make_wds():
    return (wds.WebDataset("data/shards/train-{0000..0005}.tar", shardshuffle=6,
                           nodesplitter=None, empty_check=False)
            .shuffle(500)
            .decode("pil")
            .to_tuple("jpg", "cls")
            .map_tuple(train_tf, to_int)
            .batched(64, partial=False))

# WebDataset이 배치를 만들므로 batch_size=None. 샤드 6개를 worker 6개가 나눠 읽는다
loader = wds.WebLoader(make_wds(), batch_size=None, num_workers=6, persistent_workers=True)
```

처음에는 `map_tuple(train_tf, lambda c: int(c))`로 썼다. spawn은 파이프라인 전체를 pickle해 worker로 보내므로 다음 오류로 멈췄다.

```text
AttributeError: Can't get local object 'make_wds.<locals>.<lambda>'
```

`DataLoader` docstring도 spawn에서는 `worker_init_fn`에 lambda를 쓸 수 없다고 경고한다. WebDataset 파이프라인의 `map`·`select` 함수도 같은 제약을 받는다. Linux의 fork에서는 이 코드가 돌아가므로 Windows로 옮길 때 처음 드러난다.

읽기만 비교한 결과와 학습 파이프라인 처리량은 다음과 같다.

```python
# exp4_webdataset.py (발췌): 파일 3000개 open/read vs tar 6개 순차 read, 5회 중앙값
def read_files():
    for name in sorted(os.listdir(f"{DATA}/jpg")):
        with open(f"{DATA}/jpg/{name}", "rb") as f:
            b += len(f.read()); n += 1

def read_tars():
    for i in range(6):
        with tarfile.open(f"data/shards/train-{i:04d}.tar") as t:
            for m in t:
                if m.name.endswith(".jpg"):
                    b += len(t.extractfile(m).read()); n += 1
```

```text
파일 3000개 open/read     3000장 249 MB, 중앙값    348 ms (  8620 장/s)
tar 6개 순차 read         3000장 249 MB, 중앙값    508 ms (  5907 장/s)
폴더 JpegFolder  nw=6:   1840 img/s (2944장/에폭)
WebDataset tar  nw=6:   1495 img/s (2688장/에폭)
```

이 기계에서는 WebDataset의 이득이 없었다. 파일은 로컬 SSD에 있고, 5회 반복하는 동안 249 MB가 모두 OS 페이지 캐시에 올라가 있었다. 그래서 open 비용이 작고, 파이썬 `tarfile`의 헤더 파싱 비용이 더 컸다. loader 처리량도 디코딩이 병목이라 나아지지 않았다. WebDataset에서는 worker마다 샤드 끝의 64장 미만 조각을 버려(`partial=False`) epoch당 2688장만 나왔다. 이 실험은 작은 파일 문제를 재현하지 못했다. 네트워크 저장소, HDD, 페이지 캐시보다 큰 데이터셋의 수치는 이 환경에서 측정하지 못했다.

WebDataset을 쓸 때 정할 것은 다음과 같다.

- **샤드 수 ≥ worker 수 × 노드 수**: 샤드가 worker와 rank 사이에 나뉜다. 샤드가 적으면 일부 worker가 논다.
- **섞기 버퍼**: `.shuffle(n)`은 버퍼 n개 안에서만 섞는다. 샤드를 만들 때 미리 섞어 저장하고 `shardshuffle`로 샤드 순서도 섞는다.
- **epoch 길이**: `IterableDataset`이라 `len()`이 없다. 분산 학습에서는 rank마다 샘플 수가 달라 마지막 step에서 멈출 수 있으므로 `.with_epoch(n)`으로 길이를 고정한다.

### 5.3 FFCV

FFCV(Leclerc 외, CVPR 2023)는 데이터셋을 `.beton` 파일 하나로 변환하고, JIT 컴파일한 디코딩·증강 파이프라인과 비동기 GPU 전송으로 데이터 대기를 없애는 라이브러리이다. README가 밝힌 ImageNet 결과는 다음과 같다. 표의 시간은 학습 전체 시간이다.

| 모델 | 하드웨어 | epoch | top-1 | 시간 (분) |
|---|---|---:|---:|---:|
| ResNet-50 | A100 × 8 | 16 | 0.738 | 14.9 |
| ResNet-50 | A100 × 8 | 88 | 0.784 | 77.2 |
| ResNet-18 | A100 × 1 | 16 | 0.669 | 35.0 |
| ResNet-18 | A100 × 1 | 88 | 0.724 | 187.3 |

논문 초록에는 ImageNet ResNet-50을 기계 한 대에서 20분 만에 75%까지 학습한다고 적혀 있다. 이 시리즈의 실험 환경에는 FFCV를 설치하지 않았다. README에 Windows 수동 설치 절차(opencv, libjpeg-turbo, pthread, cupy)가 있지만 공용 환경에서 빌드 의존성을 맞추지 않았다. 위 수치는 README에서 인용한 것이고 직접 재지 않았다. FFCV는 4장과 5장의 실험이 보여 준 원리(디코딩 비용 줄이기, 순차 읽기, worker 시작 비용 없애기)를 한 라이브러리에 묶은 것으로 이해하면 된다.

## 6. 학습 루프에 결합: GPU prefetcher까지

앞 장의 처방을 하나씩 더하며 ResNet-18 학습 처리량을 쟀다. 마지막 단계의 `CudaPrefetcher`는 [CUDA Stream과 Event]({% post_url 2025-04-14-pytorch-cuda-streams-events %})에서 만든 것과 같은 구조이다. 다음 배치의 H2D 복사를 별도 stream에서 시작하고, 계산 stream이 `wait_stream`으로 기다린 뒤 `record_stream`으로 할당기에 사용 사실을 알린다.

```python
# exp5_train.py (발췌)
class CudaPrefetcher:
    """다음 배치 H2D 복사를 별도 stream에서 미리 시작한다"""
    def __init__(self, loader):
        self.loader = loader
        self.stream = torch.cuda.Stream()
    def __iter__(self):
        it = iter(self.loader)
        nxt = self._load(it)
        while nxt is not None:
            torch.cuda.current_stream().wait_stream(self.stream)
            x, y = nxt
            x.record_stream(torch.cuda.current_stream())
            y.record_stream(torch.cuda.current_stream())
            nxt = self._load(it)
            yield x, y
    def _load(self, it):
        try:
            x, y = next(it)
        except StopIteration:
            return None
        with torch.cuda.stream(self.stream):
            return x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
```

이 측정은 1.1절에서 설정을 번갈아 잰 실험(exp8_interleave.py)에 들어 있다. 같은 출력을 표로 옮겼다.

| 설정 | 1바퀴 | 2바퀴 | 3바퀴 | 3바퀴 기준 ①과의 비 |
|---|---:|---:|---:|---:|
| 모델만 (상한) | 369 | 351 | 722 | — |
| ① `num_workers=0` | 144 | 162 | 283 | 1.00 |
| ③ `num_workers=8`, `persistent_workers=True` | 243 | 633 | 602 | 2.13 |
| ④ ③ + `pin_memory=True` | 234 | 597 | 640 | 2.26 |
| ⑤ ④ + CUDA prefetcher | 253 | 642 | 634 | 2.24 |
| ⑥ 텐서 캐시 `num_workers=4` + pin + prefetcher | **299** | **691** | **704** | **2.49** |

(단위 img/s. ResNet-18, 배치 64, AMP FP16, 1536장 epoch이다. 1바퀴는 모든 설정의 처리량이 낮아 GPU 부하가 높았던 구간으로 보인다.)

가장 큰 차이는 ①→③이다. worker를 쓰고 살려 두기만 해도 2.1배가 됐다. 반대 경우도 따로 쟀다. 같은 `num_workers=8`에서 `persistent_workers=False`로 두면 epoch마다 worker를 새로 띄운다. 별도 실행(exp5_train.py, 측정 전 GPU 사용률 70%)에서 epoch 시간이 36.04 s로, 같은 실행의 persistent 6.17 s보다 5.8배 길었다. 3장에서 본 시작 비용이 학습 루프에서도 그대로 나타난다.

④ `pin_memory`와 ⑤ CUDA prefetcher는 바퀴마다 ③과 ±7% 안에서 움직여 효과를 잡음과 가르기 어렵다. 배치 하나는 64 × 3 × 224 × 224 uint8로 9.6 MB이고, 복사는 몇 ms 걸린다. [CUDA Stream과 Event]({% post_url 2025-04-14-pytorch-cuda-streams-events %})에서 같은 ResNet-18 prefetcher가 step당 2.4~2.5 ms(3.6%)를 줄였다. 이 측정의 잡음보다 작은 크기이다. 복사의 비중은 모델의 계산이 짧거나 FP32 입력처럼 배치가 클 때 커진다. ⑥ 텐서 캐시는 worker 4개로도 모든 바퀴에서 ③~⑤보다 높았다. 디코딩이 없어 worker가 CPU를 덜 쓰고, 그만큼 메인 프로세스의 커널 발행이 덜 밀리는 것으로 보인다.

## 7. 함정과 체크리스트

| 증상 | 원인 | 처방 |
|---|---|---|
| `num_workers`를 늘렸더니 epoch이 느려짐 | spawn worker 시작(import) 비용을 epoch마다 냄 | `persistent_workers=True`, 무거운 import를 `Dataset` 모듈에서 빼기 |
| 검증 루프 시작마다 수 초 멈춤 | 검증 `DataLoader`도 매번 worker를 새로 띄움 | 검증 loader도 `persistent_workers=True`, 작은 검증 세트는 `num_workers=0` |
| `prefetch_factor`를 올려도 그대로 | prefetch는 큐 깊이일 뿐 생산 속도가 아님 | 디코딩 비용 줄이기(4장), worker 늘리기 |
| `Can't get local object '...<lambda>'` | spawn이 `Dataset`·파이프라인을 pickle함 | 최상위 함수, `functools.partial` |
| worker 메모리가 worker 수만큼 늘어남 | `__init__`에서 연 큰 배열이 pickle로 복사됨 | memmap을 worker 안에서 lazy open |
| webdataset `no gopen handler defined` | `D:`를 URL 스킴으로 해석 | 상대 경로, `file:` 접두사 |
| `Image.draft`가 빨라지지 않음 | 요청 크기가 배율 조건을 못 맞춤 | `img.size`로 실제 디코딩 크기 확인 |
| 배치마다 GPU 사용률이 톱니 모양 | H2D 복사가 계산과 같은 stream에 줄 섬 | `pin_memory=True` + CUDA prefetcher |

비용이 큰 것부터 고친다.

1. 처리량 셋(모델만·데이터만·학습)을 재서 병목이 데이터인지 확인한다. 데이터가 아니면 이 글의 처방은 효과가 없다.
2. `num_workers > 0`이면 `persistent_workers=True`를 기본으로 둔다. Windows·macOS(spawn)에서는 필수에 가깝다.
3. `num_workers`는 CPU 코어 수 안에서 처리량이 멈출 때까지 늘린다. 이 기계(16스레드)에서는 8→12에서 1899 → 2153 img/s로 이미 증가 폭이 줄었다.
4. 샘플 하나의 비용을 줄인다. 텐서 캐시, 미리 줄여 저장, `draft` 순으로 효과가 크고 대가도 크다.
5. 파일 시스템이 느리면 WebDataset 같은 샤드 형식을 쓴다. 데이터가 로컬 SSD에 있고 페이지 캐시에 들어가면 이득이 없을 수 있다.
6. 마지막으로 `pin_memory=True`와 CUDA prefetcher로 복사를 계산 뒤에 숨긴다.

## 8. 정리

- GPU가 데이터를 기다리는지는 모델만·데이터만·학습 처리량을 따로 재면 판단할 수 있다. 프로파일러에서는 `enumerate(DataLoader)#...__next__`의 CPU 시간이 대기 시간이다.
- `prefetch_factor`는 worker당 미리 받아 두는 배치 수(기본 2)이고, 생산 속도의 상한을 올리지 않는다. `prefetch_factor` 1~8에서 처리량 차이는 잡음 수준이었다.
- Windows spawn에서는 worker 시작이 import 때문에 수 초~십수 초 걸린다. `persistent_workers=False`이면 epoch마다 이 비용을 내서 `num_workers=8`이 `num_workers=0`보다 4배 느렸다(13.73 s 대 3.45 s). `True`로 바꾸면 0.81 s이다.
- 디코딩 비용은 이미지를 미리 줄여 저장하거나(5130 img/s) 텐서로 캐시해(20270 img/s) 줄였다. GPU 디코딩은 이미지별 증강을 메인 프로세스에서 돌리면 오히려 느렸다.
- WebDataset은 로컬 SSD·페이지 캐시 조건에서는 이득이 없었다. FFCV는 README의 ImageNet 수치를 인용했다.

[CUDA Stream과 Event]({% post_url 2025-04-14-pytorch-cuda-streams-events %})는 prefetcher 안의 stream 동기화를, [PyTorch Profiler·Nsight Systems로 GPU 병목 찾기]({% post_url 2026-02-17-pytorch-profiler-nsight %})는 타임라인으로 데이터 대기 구간을 찾는 법을 다룬다.

## 참고 자료

- PyTorch 문서, [torch.utils.data](https://docs.pytorch.org/docs/stable/data.html)
- PyTorch 문서, [Multiprocessing best practices](https://docs.pytorch.org/docs/stable/notes/multiprocessing.html)
- PyTorch 소스, [torch/utils/data/dataloader.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/data/dataloader.py) (`_MultiProcessingDataLoaderIter`, `_try_put_index`, `_reset`)
- PyTorch 소스, [torch/utils/data/_utils/worker.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/data/_utils/worker.py) (`_worker_loop`, `_ResumeIteration`)
- PyTorch 소스, [torch/utils/data/_utils/pin_memory.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/data/_utils/pin_memory.py) (`_pin_memory_loop`)
- torchvision 문서, [decode_jpeg](https://docs.pytorch.org/vision/stable/generated/torchvision.io.decode_jpeg.html)
- Pillow 문서, [Image.draft](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.draft)
- WebDataset, [GitHub webdataset/webdataset](https://github.com/webdataset/webdataset)
- Leclerc, G. et al. (2023). FFCV: Accelerating Training by Removing Data Bottlenecks. CVPR 2023. [arXiv:2306.12517](https://arxiv.org/abs/2306.12517)
- FFCV, [GitHub libffcv/ffcv](https://github.com/libffcv/ffcv)
