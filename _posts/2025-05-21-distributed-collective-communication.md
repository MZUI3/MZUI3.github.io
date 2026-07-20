---
title: "[Distributed] 집합 통신 정리: all-reduce, all-gather, reduce-scatter, broadcast와 Ring 알고리즘"
date: 2025-05-21 19:26:00 +0900
last_modified_at: 2026-04-12 16:42:00 +0900
categories: [PyTorch, Distributed]
tags: [pytorch, distributed, collective-communication, all-reduce, ring-allreduce, reduce-scatter, all-gather, gloo, nccl]
description: "DDP·ZeRO·FSDP가 쓰는 집합 통신 8가지를 Gloo CPU 4프로세스로 실행해 결과를 확인한다. all-reduce가 reduce-scatter와 all-gather로 나뉜다는 항등식, Ring all-reduce의 통신량 2(N-1)M/N 유도, async_op와 Work.wait()를 다루고, send/recv로 Ring all-reduce를 직접 만들어 dist.all_reduce와 결과와 시간을 비교한다."
math: true
---

> - **먼저 읽을 글**: [DataParallel은 왜 느린가]({% post_url 2025-05-17-pytorch-dataparallel-internals %})
> - **다루는 API**: `torch.distributed.init_process_group`, `broadcast`, `reduce`, `all_reduce`, `gather`, `all_gather`, `scatter`, `reduce_scatter_tensor`, `all_to_all_single`, `isend`/`recv`, `Work.wait`
{: .prompt-tip }

> DDP 문서에는 "gradient를 all-reduce한다"고 적혀 있고, ZeRO 논문에는 "reduce-scatter 뒤 all-gather"라고 적혀 있다. FSDP 소스에는 `all_gather_into_tensor`와 `reduce_scatter_tensor`가 번갈아 나온다. 셋 다 GPU끼리 텐서를 주고받는 일인데 이름이 제각각이다. GPU를 8장에서 64장으로 늘려도 all-reduce 한 번에 GPU 하나가 보내는 데이터 양이 거의 그대로라는 말도 있다. 통신 연산 하나하나가 무엇을 하는지, 그 말이 왜 맞는지를 직접 돌려 보고 확인한다.

[앞 글]({% post_url 2025-05-17-pytorch-dataparallel-internals %})은 DataParallel이 프로세스 하나 안에서 스레드로 GPU를 돌리다 막히는 이유를 다뤘다. DistributedDataParallel(DDP)부터는 GPU마다 프로세스를 하나씩 띄우고, 프로세스끼리 집합 통신(collective communication)으로 텐서를 맞춘다. 이 글은 그 통신 연산을 정리한다. 먼저 프로세스 그룹을 만드는 법을 보고, 연산 8개를 실제로 실행해 rank별 결과를 출력한다. 다음으로 all-reduce = reduce-scatter + all-gather 항등식을 확인하고, Ring all-reduce의 통신량을 유도한다. 마지막으로 send/recv로 Ring all-reduce를 직접 만들고 결과와 시간을 `dist.all_reduce`와 비교한다.

실험 환경은 Windows이고 GPU가 1장이라 NCCL을 쓸 수 없다. 실험은 모두 Gloo 백엔드와 CPU 텐서로 돌렸다. 연산의 의미와 알고리즘은 백엔드와 상관없이 같다. NCCL의 실제 대역폭은 공식 자료를 인용한다.

## 1. 프로세스 그룹: rank, world_size, 초기화

분산 학습에 참여하는 프로세스 묶음을 프로세스 그룹(process group)이라 한다. 그룹 안의 프로세스 수가 `world_size`이고, 각 프로세스는 0부터 `world_size - 1`까지의 번호 `rank`를 하나씩 가진다. 집합 통신은 그룹 안의 모든 rank가 같은 연산을 같은 순서로 불러야 끝난다. 한 rank라도 빠지면 나머지는 기다리다 멈춘다(hang). 이 문제는 [NCCL·Gloo 디버깅 글]({% post_url 2025-06-02-distributed-nccl-gloo-debugging %})에서 다룬다.

`dist.init_process_group(backend, init_method, rank, world_size)`가 그룹을 만든다. 프로세스들은 먼저 서로를 찾아야 한다(rendezvous). `init_method`가 그 방법을 정한다. `torch/distributed/rendezvous.py`에는 URL 스킴별 처리 함수가 세 개 등록되어 있다.

| `init_method` | 처리 함수(`rendezvous.py`) | 만드는 store | 필요한 것 |
|---|---|---|---|
| `env://` (기본값) | `_env_rendezvous_handler` | `TCPStore` | 환경 변수 `MASTER_ADDR`, `MASTER_PORT`, `RANK`, `WORLD_SIZE` |
| `tcp://주소:포트` | `_tcp_rendezvous_handler` | `TCPStore` | `rank`, `world_size` 인자 |
| `file:///경로` | `_file_rendezvous_handler` | `FileStore` | 모든 프로세스가 접근하는 파일 경로, `rank`, `world_size` 인자 |

store는 프로세스들이 함께 쓰는 작은 키-값 저장소이다. `TCPStore`는 rank 0이 서버를 열고, `FileStore`는 파일 하나를 저장소로 쓴다. 각 프로세스는 store에 자기 주소를 적고 남의 주소를 읽어 백엔드(Gloo, NCCL)의 연결을 맺는다. 텐서 데이터는 store를 거치지 않는다. `torchrun`은 `env://`에 필요한 환경 변수를 넣어 준다. 그래서 `torchrun`으로 띄운 스크립트는 `dist.init_process_group("nccl")`만 쓰면 된다. torchrun이 넣는 환경 변수는 [DP에서 DDP로 옮기기]({% post_url 2025-05-29-pytorch-dp-to-ddp-migration %})에서 다룬다.

세 방식으로 2프로세스 그룹을 만들어 `all_reduce`를 한 번씩 해 봤다. 이 글의 실험은 `torch.multiprocessing.spawn`으로 프로세스를 띄운다(Windows는 `spawn`만 된다).

```python
# init_methods.py (import 줄임)
def worker(rank, world, method, extra):
    if method == "env":
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = "29571"
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        dist.init_process_group("gloo", init_method="env://")
    elif method == "file":
        dist.init_process_group("gloo", init_method=extra, rank=rank, world_size=world)
    else:
        dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29572", rank=rank, world_size=world)
    t = torch.tensor([float(rank)])
    dist.all_reduce(t)
    print(f"{method:5s} rank {dist.get_rank()}/{dist.get_world_size()} "
          f"backend={dist.get_backend()} sum={t.item()}", flush=True)
    dist.destroy_process_group()

if __name__ == "__main__":
    world = 2
    for method in ["env", "file", "tcp"]:
        extra = None
        if method == "file":
            path = os.path.join(tempfile.mkdtemp(), "pg_init")
            extra = "file:///" + path.replace("\\", "/")
            print("file init_method =", extra.replace(tempfile.gettempdir().replace("\\", "/"), "<TEMP>"), flush=True)
        mp.spawn(worker, args=(world, method, extra), nprocs=world, join=True)
```

```text
env   rank 1/2 backend=gloo sum=1.0
env   rank 0/2 backend=gloo sum=1.0
file init_method = file:///<TEMP>/tmpxjv_xg23/pg_init
file  rank 0/2 backend=gloo sum=1.0
file  rank 1/2 backend=gloo sum=1.0
tcp   rank 0/2 backend=gloo sum=1.0
tcp   rank 1/2 backend=gloo sum=1.0
```

세 방식 모두 rank 0의 0과 rank 1의 1을 더해 1.0을 얻었다. 출력 순서가 rank 순서와 다른 것은 두 프로세스가 동시에 `print`하기 때문이다. 아래 실험은 rank 순서대로 찍으려고 `barrier`로 차례를 맞춘다.

`file://`은 공유 파일 시스템만 있으면 되므로 포트를 열기 어려운 환경에서 쓴다. 같은 파일을 두 번째 실행에 재사용하면 이전 실행의 기록과 섞일 수 있으니 실행마다 새 경로를 쓴다.

Windows에서 Gloo를 쓰면 표준 오류에 `[c10d] The client socket has failed to connect to [HomePC]:29561 (system error: 10049 ...)` 경고가 몇 줄 찍혔다(포트 번호는 실행마다 정한 값). 컴퓨터 이름으로 먼저 연결을 시도하다 실패하고 다시 연결하는 것으로 보인다. 결과에는 영향이 없었다. 글의 출력은 표준 출력만 실었다.

## 2. 집합 통신 8가지

PyTorch 2.11의 `torch/distributed/distributed_c10d.py`에 정의된 집합 통신 가운데 기본이 되는 것은 아래 8가지이다(`all_gather_object` 같은 객체 버전과 `barrier`는 뺐다). 모든 함수는 기본 그룹(`group=None`)의 모든 rank가 불러야 한다.

![집합 통신 8가지](/assets/img/posts/distributed-collective-communication/ops.webp)
_그림 1. rank 4개에서 본 집합 통신 8가지. 칸 하나가 텐서 조각이고, Σ는 4개 rank 값의 합이다. reduce 뒤 dst가 아닌 rank의 값은 정해져 있지 않다. (출처: 직접 작성)_

| 연산 | 입력 | 결과 | 쓰는 곳 |
|---|---|---|---|
| `broadcast(t, src)` | src의 텐서 | 모든 rank가 src와 같은 텐서 | DDP 생성 시 파라미터·버퍼 맞추기 |
| `reduce(t, dst)` | 각 rank의 텐서 | dst만 합(또는 MAX 등) | 평가 지표를 rank 0에 모으기 |
| `all_reduce(t)` | 각 rank의 텐서 | 모든 rank가 합 | DDP gradient 동기화 |
| `gather(t, list, dst)` | 각 rank의 텐서 | dst가 rank 수만큼의 텐서 목록 | 예측 결과를 rank 0에 모으기 |
| `all_gather(list, t)` | 각 rank의 텐서 | 모든 rank가 전체 목록 | ZeRO-3·FSDP 파라미터 모으기 |
| `scatter(t, list, src)` | src의 텐서 목록 | rank i가 i번째 텐서 | 데이터 나눠 주기 |
| `reduce_scatter_tensor(out, in)` | 각 rank의 큰 텐서 | rank i가 합의 i번째 조각 | ZeRO-2·FSDP gradient 나누기 |
| `all_to_all_single(out, in)` | rank i의 j번째 조각 | rank j의 i번째 자리로 이동 | MoE 토큰 분배, sequence parallel |

reduce 계열은 `op` 인자로 합산 방식을 고른다. 이 버전의 `dist.ReduceOp`에는 `SUM`, `AVG`, `PRODUCT`, `MIN`, `MAX`, `BAND`, `BOR`, `BXOR`, `PREMUL_SUM`이 있다.

연산 8개를 Gloo, CPU 프로세스 4개로 실행했다. 각 rank가 어떤 값을 넣었는지 보이도록 rank 번호로 텐서를 채웠다.

```python
# ops_demo.py (import와 일부 줄임)
WORLD = 4

def show(title, rank, t):
    # rank 순서대로 출력되도록 barrier로 차례를 맞춘다
    for r in range(WORLD):
        if r == rank:
            print(f"[{title:15s}] rank {rank}: {t}", flush=True)
        dist.barrier()

def worker(rank, world, init):
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world)
    if rank == 0:
        print(f"backend={dist.get_backend()}, world_size={dist.get_world_size()}", flush=True)
    dist.barrier()

    # 1) broadcast: rank 0의 텐서를 모두에게
    t = torch.full((4,), float(rank))
    if rank == 0:
        t = torch.tensor([10., 20., 30., 40.])
    dist.broadcast(t, src=0)
    show("broadcast", rank, t.tolist())

    # 2) reduce: 합을 rank 0에만
    t = torch.full((4,), float(rank + 1))
    dist.reduce(t, dst=0, op=dist.ReduceOp.SUM)
    show("reduce", rank, t.tolist())

    # 3) all_reduce: 합을 모두에게
    t = torch.full((4,), float(rank + 1))
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    show("all_reduce", rank, t.tolist())

    # 4) gather: 각 rank의 텐서를 rank 0에 모은다
    t = torch.full((2,), float(rank))
    out = [torch.empty(2) for _ in range(world)] if rank == 0 else None
    dist.gather(t, gather_list=out, dst=0)
    show("gather", rank, [o.tolist() for o in out] if out else None)

    # 5) all_gather: 모두가 모두의 텐서를 받는다
    t = torch.full((2,), float(rank))
    out = [torch.empty(2) for _ in range(world)]
    dist.all_gather(out, t)
    show("all_gather", rank, torch.cat(out).tolist())

    # 6) scatter: rank 0의 리스트를 조각내 나눠 준다
    t = torch.empty(2)
    chunks = [torch.tensor([10. * i, 10. * i + 1]) for i in range(world)] if rank == 0 else None
    dist.scatter(t, scatter_list=chunks, src=0)
    show("scatter", rank, t.tolist())

    # 7) reduce_scatter: 합을 구한 뒤 i번째 조각만 rank i가 가진다
    inp = torch.arange(world * 2, dtype=torch.float32) + 100 * rank  # 각 rank 8개
    out = torch.empty(2)
    dist.reduce_scatter_tensor(out, inp, op=dist.ReduceOp.SUM)
    show("reduce_scatter", rank, out.tolist())

    # 8) all_to_all: rank i의 j번째 조각이 rank j의 i번째 자리로
    inp = torch.tensor([10. * rank + j for j in range(world)])
    out = torch.empty(world)
    dist.all_to_all_single(out, inp)
    show("all_to_all", rank, f"{inp.tolist()} -> {out.tolist()}")

    dist.destroy_process_group()

if __name__ == "__main__":
    init = "tcp://127.0.0.1:29561"
    mp.spawn(worker, args=(WORLD, init), nprocs=WORLD, join=True)
```

```text
backend=gloo, world_size=4
[broadcast      ] rank 0: [10.0, 20.0, 30.0, 40.0]
[broadcast      ] rank 1: [10.0, 20.0, 30.0, 40.0]
[broadcast      ] rank 2: [10.0, 20.0, 30.0, 40.0]
[broadcast      ] rank 3: [10.0, 20.0, 30.0, 40.0]
[reduce         ] rank 0: [10.0, 10.0, 10.0, 10.0]
[reduce         ] rank 1: [9.0, 9.0, 10.0, 10.0]
[reduce         ] rank 2: [7.0, 7.0, 8.0, 8.0]
[reduce         ] rank 3: [4.0, 4.0, 5.0, 5.0]
[all_reduce     ] rank 0: [10.0, 10.0, 10.0, 10.0]
[all_reduce     ] rank 1: [10.0, 10.0, 10.0, 10.0]
[all_reduce     ] rank 2: [10.0, 10.0, 10.0, 10.0]
[all_reduce     ] rank 3: [10.0, 10.0, 10.0, 10.0]
[gather         ] rank 0: [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
[gather         ] rank 1: None
[gather         ] rank 2: None
[gather         ] rank 3: None
[all_gather     ] rank 0: [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
[all_gather     ] rank 1: [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
[all_gather     ] rank 2: [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
[all_gather     ] rank 3: [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
[scatter        ] rank 0: [0.0, 1.0]
[scatter        ] rank 1: [10.0, 11.0]
[scatter        ] rank 2: [20.0, 21.0]
[scatter        ] rank 3: [30.0, 31.0]
[reduce_scatter ] rank 0: [600.0, 604.0]
[reduce_scatter ] rank 1: [608.0, 612.0]
[reduce_scatter ] rank 2: [616.0, 620.0]
[reduce_scatter ] rank 3: [624.0, 628.0]
[all_to_all     ] rank 0: [0.0, 1.0, 2.0, 3.0] -> [0.0, 10.0, 20.0, 30.0]
[all_to_all     ] rank 1: [10.0, 11.0, 12.0, 13.0] -> [1.0, 11.0, 21.0, 31.0]
[all_to_all     ] rank 2: [20.0, 21.0, 22.0, 23.0] -> [2.0, 12.0, 22.0, 32.0]
[all_to_all     ] rank 3: [30.0, 31.0, 32.0, 33.0] -> [3.0, 13.0, 23.0, 33.0]
```

출력을 연산별로 읽으면 아래와 같다.

- broadcast는 rank 0의 `[10, 20, 30, 40]`을 나머지 rank의 텐서에 덮어썼다. 받는 쪽 텐서는 같은 크기·dtype으로 미리 만들어 둬야 한다.
- reduce와 all_reduce는 rank별 값 1, 2, 3, 4의 합 10을 만들었다. reduce에서는 rank 0에만 10이 들어갔다. 나머지 rank의 텐서에는 9, 7, 4 같은 중간 합이 남았다(7장에서 다룬다).
- gather는 rank 0에만 목록이 생겼다. rank 0이 아닌 rank는 `gather_list=None`을 넘긴다.
- reduce_scatter는 길이 8짜리 텐서 4개를 원소별로 더한 뒤(`[600, 604, ..., 628]`) 2개씩 잘라 rank 순서대로 나눴다. rank 0은 0번째 조각 `[600, 604]`, rank 3은 마지막 조각 `[624, 628]`을 받았다.
- all_to_all은 4×4 행렬의 전치와 같다. rank i가 가진 i행이 연산 뒤에는 i열이 된다.

`dist.all_gather`처럼 텐서 목록을 받는 함수와 `dist.all_gather_into_tensor`처럼 큰 텐서 하나를 받는 함수가 짝으로 있다. 목록 버전은 rank마다 크기가 달라도 되지만 결과를 이어 붙이려면 복사가 한 번 더 든다. 연속된 텐서 하나를 쓰는 버전(`all_gather_into_tensor`, `reduce_scatter_tensor`, `all_to_all_single`)은 백엔드가 버퍼에 바로 쓴다. FSDP 같은 라이브러리는 연속 버전을 쓴다.

백엔드마다 지원하는 연산이 다르다. PyTorch 문서의 백엔드 표에는 Gloo CPU에서 `all_to_all`을 지원하지 않는다고 나온다. 이 환경에서 확인해 보니 목록 버전과 텐서 버전의 결과가 달랐다.

```python
# gloo_support.py (일부)
for name, fn in [
    ("all_reduce AVG", lambda: dist.all_reduce(torch.ones(2) * rank, op=dist.ReduceOp.AVG)),
    ("all_to_all (list)", lambda: dist.all_to_all([torch.empty(1) for _ in range(world)],
                                                  [torch.tensor([float(rank)])] * world)),
    ("all_to_all_single", lambda: dist.all_to_all_single(torch.empty(world), torch.arange(world, dtype=torch.float32))),
]:
    try:
        fn(); msg = "ok"
    except Exception as e:
        msg = f"{type(e).__name__}: {str(e).splitlines()[0][:90]}"
    if rank == 0: print(f"{name:18s} -> {msg}", flush=True)
    dist.barrier()
```

```text
all_reduce AVG     -> ok
all_to_all (list)  -> RuntimeError: Backend gloo does not support alltoall
all_to_all_single  -> ok
```

PyTorch 2.11의 Gloo는 `all_to_all_single`만 구현하고 목록 버전 `all_to_all`은 거부한다. 다른 버전에서는 지원 범위가 다를 수 있으므로 쓰기 전에 짧게 확인한다.

## 3. all-reduce = reduce-scatter + all-gather

그림 1의 reduce_scatter와 all_gather를 이어 보면 all_reduce가 된다. reduce-scatter 뒤에는 rank i가 합의 i번째 조각을 가진다. 그 조각들을 all-gather하면 모든 rank가 합 전체를 가진다.

$$\text{all\_reduce}(x) = \text{all\_gather}\big(\text{reduce\_scatter}(x)\big)$$

ZeRO와 FSDP를 이해하려면 이 항등식부터 알아야 한다. DDP는 gradient를 all-reduce해서 모든 rank가 gradient 전체를 가진다. ZeRO-2는 같은 통신을 둘로 나눠 그 사이에 optimizer step을 끼운다. reduce-scatter로 gradient의 자기 조각만 받고, 자기 조각의 파라미터만 갱신한 뒤, 갱신된 파라미터를 all-gather한다. 통신량은 DDP와 같은데 각 rank가 gradient와 optimizer 상태를 1/N만 들고 있으면 된다. 자세한 내용은 [ZeRO 글]({% post_url 2025-09-03-distributed-zero-stages %})과 [FSDP 글]({% post_url 2025-11-19-pytorch-fsdp2 %})에서 다룬다.

항등식을 무작위 텐서로 확인했다. 같은 스크립트에서 4장에서 만들 Ring all-reduce(`ring_all_reduce`)도 같이 비교했다.

```python
# identity_ring.py의 worker (ring_all_reduce는 4장)
def worker(rank, world):
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29581", rank=rank, world_size=world)
    torch.manual_seed(rank)
    x = torch.randn(world * 3)

    # (1) 항등식
    ref = x.clone(); dist.all_reduce(ref)
    shard = torch.empty(3)
    dist.reduce_scatter_tensor(shard, x.clone())
    full = torch.empty(world * 3)
    dist.all_gather_into_tensor(full, shard)
    # (2) 직접 만든 ring
    mine = ring_all_reduce(x.clone())
    for r in range(world):
        if r == rank:
            print(f"rank {rank}: shard={[round(v, 4) for v in shard.tolist()]}", flush=True)
            print(f"rank {rank}: RS+AG == all_reduce -> {torch.allclose(full, ref)}, "
                  f"ring == all_reduce -> {torch.allclose(mine, ref, atol=1e-6)}, "
                  f"max|ring-ref|={(mine - ref).abs().max().item():.2e}", flush=True)
        dist.barrier()
    # 큰 텐서로도 확인
    y = torch.randn(world * 250_000)
    ref2 = y.clone(); dist.all_reduce(ref2)
    ok = torch.allclose(ring_all_reduce(y.clone()), ref2, atol=1e-5)
    if rank == 0:
        print(f"world={world}, numel={y.numel()}: ring == all_reduce -> {ok}", flush=True)
    dist.destroy_process_group()
```

```text
rank 0: shard=[3.3979, -0.0752, -2.3476]
rank 0: RS+AG == all_reduce -> True, ring == all_reduce -> True, max|ring-ref|=2.38e-07
rank 1: shard=[-0.629, -0.4458, -3.5662]
rank 1: RS+AG == all_reduce -> True, ring == all_reduce -> True, max|ring-ref|=2.38e-07
rank 2: shard=[-0.2088, 2.7718, -3.574]
rank 2: RS+AG == all_reduce -> True, ring == all_reduce -> True, max|ring-ref|=2.38e-07
rank 3: shard=[-1.0316, 0.3517, 2.1093]
rank 3: RS+AG == all_reduce -> True, ring == all_reduce -> True, max|ring-ref|=2.38e-07
world=4, numel=1000000: ring == all_reduce -> True
```

reduce-scatter 결과(shard) 4개를 이어 붙인 것이 all-reduce 결과와 같았다. 직접 만든 ring과 `dist.all_reduce`의 차이는 최대 2.38e-07이었다. FP32 덧셈은 결합 법칙이 성립하지 않아 더하는 순서가 다르면 마지막 자리가 달라진다. 4장의 ring은 chunk마다 더하는 rank 순서가 다르다. 그래서 `torch.equal` 대신 `torch.allclose`로 비교했다. 같은 이유로 GPU 수나 통신 알고리즘을 바꾸면 학습 결과가 비트 단위로 같지 않다.

## 4. Ring all-reduce

### 4.1 단순한 방법의 한계

all-reduce를 가장 단순하게 만들면 reduce로 rank 0에 모은 뒤 broadcast로 돌려준다. 텐서 크기를 M 바이트, rank 수를 N이라 하자. rank 0은 나머지 N-1개 rank에서 M씩 받고, 다시 N-1개 rank에 M씩 보낸다. rank 0의 링크로 $$2(N-1)M$$ 바이트가 지나가므로 GPU 수에 비례해 느려진다. [DataParallel]({% post_url 2025-05-17-pytorch-dataparallel-internals %})이 GPU 0에 gradient를 모으는 방식이 이 구조이다.

### 4.2 알고리즘

Ring all-reduce는 rank를 원형으로 잇는다. 각 rank는 오른쪽 이웃에게만 보내고 왼쪽 이웃에게서만 받는다. 텐서는 N개의 chunk로 나눈다. 알고리즘은 두 단계이다.

1. reduce-scatter 단계(N-1번): 단계마다 각 rank는 chunk 하나를 오른쪽으로 보내고 왼쪽에서 받은 chunk를 자기 것에 더한다. 보내는 chunk 번호는 rank마다 하나씩 어긋나 있어서 모든 링크가 동시에 일한다. N-1번 뒤 rank r은 chunk (r+1) mod N의 완전한 합을 가진다.
2. all-gather 단계(N-1번): 완성된 chunk를 같은 방향으로 돌린다. 이번에는 더하지 않고 덮어쓴다. N-1번 뒤 모든 rank가 모든 chunk의 합을 가진다.

3장의 항등식이 알고리즘 안에 그대로 들어 있다. 앞 단계가 reduce-scatter이고 뒤 단계가 all-gather이다. Gloo 라이브러리의 `gloo::allreduce`(`gloo/allreduce.cc`)도 이 구조이다. 알고리즘을 지정하지 않으면(`UNSPECIFIED`) `RING` 경로로 간다. 코드 주석에는 입력을 프로세스 수만큼의 chunk로 나눠 reduce-scatter 루프와 all-gather 루프를 돈다고 적혀 있다. chunk는 다시 작은 segment로 나눠 파이프라인으로 보낸다. PyTorch 쪽 `ProcessGroupGloo.cpp`에서는 CPU 텐서의 all-reduce가 `AsyncAllreduceWork`로 들어간다. 이 클래스가 Gloo의 어느 알고리즘을 부르는지는 소스에서 끝까지 확인하지 못했다.

send/recv로 구현하면 아래와 같다. `dist.isend`로 보내기를 걸어 두고 `dist.recv`로 받는다. 모든 rank가 `send`부터 부르면 받는 쪽이 아무도 없어 막힐 수 있으므로 보내기는 비동기로 건다.

```python
# identity_ring.py
def ring_all_reduce(x):
    """x를 제자리에서 합으로 바꾼다. 1단계 reduce-scatter, 2단계 all-gather."""
    rank, n = dist.get_rank(), dist.get_world_size()
    right, left = (rank + 1) % n, (rank - 1) % n
    chunks = list(x.chunk(n))           # x의 view n개
    recv = torch.empty_like(chunks[0])
    # 1단계: n-1번. 매 단계 chunk 하나를 오른쪽으로 보내고 왼쪽에서 받은 것을 더한다
    for step in range(n - 1):
        send_idx = (rank - step) % n
        recv_idx = (rank - step - 1) % n
        req = dist.isend(chunks[send_idx].contiguous(), right)
        dist.recv(recv, left)
        req.wait()
        chunks[recv_idx] += recv
    # 이제 rank r은 chunk (r+1)%n의 완전한 합을 가진다
    # 2단계: n-1번. 완성된 chunk를 돌려 덮어쓴다
    for step in range(n - 1):
        send_idx = (rank - step + 1) % n
        recv_idx = (rank - step) % n
        req = dist.isend(chunks[send_idx].contiguous(), right)
        dist.recv(recv, left)
        req.wait()
        chunks[recv_idx].copy_(recv)
    return x
```

`x.chunk(n)`은 복사 없이 `x`의 view를 돌려준다. 그래서 `chunks[i] += recv`가 `x`를 제자리에서 바꾼다. 3장의 출력에서 이 함수가 `dist.all_reduce`와 같은 결과를 냈다. 이 코드는 텐서 길이가 N으로 나누어떨어진다고 가정한다(`chunk`의 마지막 조각 크기가 다르면 `recv` 버퍼 크기가 맞지 않는다).

단계별 상태를 보려고 rank r의 chunk j에 $$10^r (j+1)$$을 넣고 매 단계 출력했다. 합이 완성된 chunk의 값은 각 자리 숫자가 모두 같다(chunk 0의 합은 1+10+100+1000 = 1111).

```python
# ring_trace.py (dump는 rank 순서대로 chunk 값을 찍는 함수)
x = torch.tensor([(10 ** rank) * (j + 1) for j in range(n)], dtype=torch.int64)
chunks = list(x.chunk(n)); recv = torch.empty_like(chunks[0])
right, left = (rank + 1) % n, (rank - 1) % n
dump("start", chunks)
for step in range(n - 1):
    req = dist.isend(chunks[(rank - step) % n].contiguous(), right)
    dist.recv(recv, left); req.wait()
    chunks[(rank - step - 1) % n] += recv
    dump(f"RS step{step+1}", chunks)
for step in range(n - 1):
    req = dist.isend(chunks[(rank - step + 1) % n].contiguous(), right)
    dist.recv(recv, left); req.wait()
    chunks[(rank - step) % n].copy_(recv)
    dump(f"AG step{step+1}", chunks)
```

```text
start      rank 0:     1     2     3     4
start      rank 1:    10    20    30    40
start      rank 2:   100   200   300   400
start      rank 3:  1000  2000  3000  4000
RS step1   rank 0:     1     2     3  4004
RS step1   rank 1:    11    20    30    40
RS step1   rank 2:   100   220   300   400
RS step1   rank 3:  1000  2000  3300  4000
RS step2   rank 0:     1     2  3303  4004
RS step2   rank 1:    11    20    30  4044
RS step2   rank 2:   111   220   300   400
RS step2   rank 3:  1000  2220  3300  4000
RS step3   rank 0:     1  2222  3303  4004
RS step3   rank 1:    11    20  3333  4044
RS step3   rank 2:   111   220   300  4444
RS step3   rank 3:  1111  2220  3300  4000
AG step1   rank 0:  1111  2222  3303  4004
AG step1   rank 1:    11  2222  3333  4044
AG step1   rank 2:   111   220  3333  4444
AG step1   rank 3:  1111  2220  3300  4444
AG step2   rank 0:  1111  2222  3303  4444
AG step2   rank 1:  1111  2222  3333  4044
AG step2   rank 2:   111  2222  3333  4444
AG step2   rank 3:  1111  2220  3333  4444
AG step3   rank 0:  1111  2222  3333  4444
AG step3   rank 1:  1111  2222  3333  4444
AG step3   rank 2:  1111  2222  3333  4444
AG step3   rank 3:  1111  2222  3333  4444
```

![Ring all-reduce 단계](/assets/img/posts/distributed-collective-communication/ring_steps.webp)
_그림 2. 위 출력을 그대로 그린 Ring all-reduce 단계. 빨간 테두리는 그 단계에 오른쪽으로 보낸 chunk이고, 초록 칸은 4개 rank의 합이 완성된 chunk이다. (출처: 직접 작성)_

RS step1에서 rank 0은 chunk 0(값 1)을 rank 1에 보내고, rank 3에게서 chunk 3(값 4000)을 받아 4004를 만들었다. RS step3이 끝나면 rank 0은 chunk 1(2222), rank 1은 chunk 2(3333), rank 2는 chunk 3(4444), rank 3은 chunk 0(1111)을 완성했다. 대각선으로 초록 칸이 하나씩 생긴 상태가 reduce-scatter의 결과이다. 이어지는 all-gather 3단계가 초록 칸을 오른쪽으로 하나씩 퍼뜨린다.

### 4.3 통신량 유도

rank 하나가 보내는 양을 센다. 한 단계에 chunk 하나, 즉 $$M/N$$ 바이트를 보낸다. reduce-scatter와 all-gather가 각각 $$N-1$$단계이므로 rank 하나가 보내는 총량은 다음과 같다. 받는 양도 같다.

$$D_{\text{ring}} = 2(N-1)\cdot\frac{M}{N} = 2\,\frac{N-1}{N}\,M$$

$$N=2$$이면 $$M$$, $$N=8$$이면 $$1.75M$$, $$N$$이 커지면 $$2M$$에 다가간다. GPU 수가 늘어도 rank 하나가 보내는 양은 $$2M$$을 넘지 않는다. 모든 rank가 동시에 보내고 받으므로, 링크 하나의 대역폭을 $$B$$라 할 때 대역폭 항은 $$2\frac{N-1}{N}\frac{M}{B}$$이다. 4.1의 단순한 방법은 rank 0 링크 하나로 $$2(N-1)M$$을 보내야 했으니 $$N$$배쯤 차이가 난다.

이 값은 하한이기도 하다. 최종 합의 원소 하나를 만들려면 N개 rank의 값이 어딘가에 모여 $$N-1$$번 더해져야 하고, 결과는 다시 N개 rank에 퍼져야 한다. nccl-tests의 `PERFORMANCE.md`는 이 논리로 all-reduce의 최소 시간이 $$t = \frac{S}{B}\cdot\frac{2(n-1)}{n}$$이라고 적는다. 점대점 통신을 쓰는 한 ring·tree 같은 알고리즘 종류와 상관없이 성립한다는 설명도 있다. Horovod 논문(Sergeev & Del Balso, 2018)은 ring-allreduce가 Patarasuk와 Yuan의 2009년 논문에 기반하며, 그 논문에서 이 알고리즘이 대역폭 최적임을 보였다고 소개한다. Horovod 논문에 따르면 딥러닝에 이 알고리즘을 들여온 것은 2017년 Baidu의 글이었다.

같은 방식으로 세면 다른 연산의 rank당 통신량도 나온다. nccl-tests가 버스 대역폭(busbw)을 계산할 때 곱하는 계수가 이 비율이다.

| 연산 | rank당 보내는 양(크기 M 기준) | nccl-tests busbw 계수 |
|---|---|---|
| all_reduce | $$2\frac{N-1}{N}M$$ | $$2(n-1)/n$$ |
| reduce_scatter | $$\frac{N-1}{N}M$$ (M은 입력 전체 크기) | $$(n-1)/n$$ |
| all_gather | $$\frac{N-1}{N}M$$ (M은 출력 전체 크기) | $$(n-1)/n$$ |
| all_to_all | $$\frac{N-1}{N}M$$ | $$(n-1)/n$$ |
| broadcast, reduce | root가 $$M$$ | $$1$$ |

표에서도 all_reduce는 reduce_scatter와 all_gather를 더한 값이다.

### 4.4 지연: Ring과 Tree

통신 시간을 지연(latency) α와 바이트당 시간 β로 나눠 쓰면(α-β 모델), Ring all-reduce의 시간은 다음과 같다.

$$T_{\text{ring}} \approx 2(N-1)\,\alpha + 2\,\frac{N-1}{N}\,M\beta$$

대역폭 항은 N과 거의 무관하지만 지연 항은 단계 수 $$2(N-1)$$에 비례한다. 텐서가 크면 대역폭 항이, 텐서가 작거나 N이 크면 지연 항이 시간을 좌우한다. 수천 GPU에서 작은 텐서를 all-reduce하면 ring은 단계 수 때문에 느려진다.

Tree 알고리즘은 이진 트리를 따라 위로 reduce하고 아래로 broadcast한다. 단계 수가 $$O(\log N)$$이라 지연 항이 작다. 단순한 이진 트리는 잎 노드가 절반이라 잎의 링크가 보내기만 하고 받지 않는 등 대역폭을 다 쓰지 못한다. NCCL 2.4는 이를 double binary tree로 풀었다. NVIDIA 블로그에 따르면 두 번째 트리는 첫 번째 트리의 잎과 내부 노드를 바꿔 만든다. 그러면 각 rank가 한 트리에서는 내부 노드이고 다른 트리에서는 잎이 된다. 데이터를 절반씩 두 트리에 실으면 rank당 주고받는 양이 ring과 비슷해진다. 같은 글은 ring의 지연이 GPU 수에 선형으로 늘어난다고 지적한다. Summit 슈퍼컴퓨터의 최대 24,576 GPU에서 double binary tree가 ring보다 지연을 최대 180배 줄였다고 보고한다.

| 알고리즘 | 단계 수(지연 항) | rank당 보내는 양 | 맞는 경우 |
|---|---|---|---|
| reduce + broadcast(root 하나) | $$O(\log N)$$ 또는 $$O(N)$$ | root에 $$O(NM)$$ 집중 | 작은 텐서, 적은 rank |
| Ring | $$2(N-1)$$ | $$2\frac{N-1}{N}M$$ | 큰 텐서, 노드 안 |
| Double binary tree | $$O(\log N)$$ | 약 $$2M$$ | 작은~중간 텐서, 많은 노드 |

NCCL은 텐서 크기와 토폴로지를 보고 알고리즘을 자동으로 고른다. 이 환경에서는 NCCL을 쓸 수 없어 이 비교를 직접 재지 못했다. 표의 단계 수는 α-β 모델에서 나온 값이고, 180배라는 수치는 NVIDIA 블로그의 측정이다.

## 5. 비동기 통신: async_op와 Work.wait()

모든 집합 통신 함수는 `async_op` 인자를 받는다. 기본값 `False`이면 함수가 통신을 마칠 때까지 돌아오지 않는다. `True`이면 바로 `Work` 객체를 돌려주고, 통신은 백엔드 스레드에서 진행된다.

`Work`에는 `is_completed()`, `wait()`, `get_future()`가 있다. 프로세스 2개에서 16 MB all-reduce를 비동기로 걸고, 기다리는 동안 통신과 상관없는 행렬곱(1024×1024, 4번)을 하게 했다.

```python
# async_demo.py (import 줄임)
def compute(a):
    # 통신과 무관한 계산
    for _ in range(4):
        a = a @ a
        a = a / a.norm()
    return a

def worker(rank, world):
    torch.set_num_threads(4)  # 프로세스 2개 x 4스레드
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29583", rank=rank, world_size=world)
    x = torch.randn(16 * 2**20 // 4)    # 16 MB float32
    a = torch.randn(1024, 1024)

    work = dist.all_reduce(x, async_op=True)
    if rank == 0:
        print("type:", type(work).__name__, "| is_completed() right after call:", work.is_completed(), flush=True)
    work.wait()
    if rank == 0:
        print("is_completed() after wait():", work.is_completed(), flush=True)
    fut = dist.all_reduce(torch.ones(4), async_op=True).get_future()
    res = fut.wait()
    if rank == 0:
        print("future result:", res[0].tolist() if isinstance(res, list) else res, flush=True)

    def t_comm():
        dist.barrier(); s = time.perf_counter(); dist.all_reduce(x); return time.perf_counter() - s
    def t_comp():
        dist.barrier(); s = time.perf_counter(); compute(a); return time.perf_counter() - s
    def t_seq():
        dist.barrier(); s = time.perf_counter(); dist.all_reduce(x); compute(a); return time.perf_counter() - s
    def t_overlap():
        dist.barrier(); s = time.perf_counter()
        w = dist.all_reduce(x, async_op=True); compute(a); w.wait()
        return time.perf_counter() - s
    res = {}
    for name, f in [("comm", t_comm), ("comp", t_comp), ("seq", t_seq), ("overlap", t_overlap)]:
        for _ in range(3): f()                       # 워밍업
        ts = sorted(f() for _ in range(20))
        res[name] = ts[len(ts) // 2] * 1e3
    if rank == 0:
        print(f"median of 20 (ms): all_reduce 16MB={res['comm']:.1f}, compute={res['comp']:.1f}, "
              f"sync then compute={res['seq']:.1f}, async overlap={res['overlap']:.1f}", flush=True)
    dist.destroy_process_group()
```

```text
type: Work | is_completed() right after call: False
is_completed() after wait(): True
future result: [2.0, 2.0, 2.0, 2.0]
median of 20 (ms): all_reduce 16MB=112.9, compute=66.3, sync then compute=173.1, async overlap=123.9
```

호출 직후 `is_completed()`는 `False`였고 `wait()` 뒤에는 `True`였다. `get_future()`가 돌려준 future의 결과는 텐서 목록이고, 두 rank의 1을 더한 2가 들어 있었다.

시간은 20번 반복의 중앙값이다(워밍업 3번, 다른 실험 없이 단독 실행). 통신 112.9 ms와 계산 66.3 ms를 차례로 하면 173.1 ms가 걸렸다. 비동기로 겹치면 123.9 ms였다. 겹쳤을 때 걸린 시간은 둘 중 긴 통신 시간(112.9 ms)에 가깝다. 계산 시간 대부분이 통신 뒤에 숨었다. 완전히 숨지 않은 11 ms는 Gloo의 통신 스레드와 행렬곱 스레드가 같은 CPU 코어를 나눠 쓰기 때문으로 보인다. GPU에서는 통신(NCCL 커널)과 계산이 다른 CUDA 스트림에서 돌기 때문에 사정이 다르다.

PyTorch 문서에 따르면 `Work.wait()`의 의미는 장치마다 다르다. CPU 텐서에서는 통신이 끝날 때까지 프로세스를 막는다. CUDA 텐서(NCCL)에서는 현재 CUDA 스트림이 통신 완료를 기다리게 할 뿐 CPU는 막지 않는다. 그래서 NCCL에서 `wait()`가 바로 돌아와도 결과가 준비됐다는 뜻은 아니고, 같은 스트림의 다음 커널이 통신 뒤에 실행된다는 뜻이다. 이 순서 보장은 [CUDA Stream과 Event]({% post_url 2025-04-14-pytorch-cuda-streams-events %})에서 다룬 `wait_stream`과 같은 구조이다. 동기 모드(`async_op=False`)에서도 CUDA는 함수가 돌아온 시점에 커널이 끝났다는 보장이 없다. 시간을 잴 때는 [CUDA 비동기 실행 글]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})처럼 `torch.cuda.synchronize()`를 넣는다.

DDP가 backward 도중에 gradient bucket마다 비동기 all-reduce를 걸고, 마지막에 모든 `Work`를 기다리는 것이 이 겹치기이다. [DDP 동작 원리 글]({% post_url 2025-05-26-pytorch-ddp-internals %})에서 다룬다.

## 6. 측정: Gloo all-reduce 시간과 대역폭

4장의 이론은 링크마다 대역폭이 따로 있다고 가정한다. 이 환경의 프로세스들은 한 컴퓨터 안에서 TCP 루프백으로 통신하므로 이 가정이 맞지 않는다. 그래도 크기에 따라 지연 구간과 대역폭 구간이 나뉘는 모양은 확인할 수 있다. 4 KB부터 64 MB까지 FP32 텐서를 프로세스 2개와 4개로 all-reduce했다.

```python
# bench_allreduce.py (일부)
SIZES = [2**k for k in (12, 14, 16, 18, 19, 20, 22, 24, 26)]   # bytes: 4KB ~ 64MB

def timeit(fn, x, iters):
    for _ in range(3):
        fn(x)                              # 워밍업
    ts = []
    for _ in range(iters):
        dist.barrier()
        s = time.perf_counter(); fn(x); ts.append(time.perf_counter() - s)
    t = torch.tensor(ts, dtype=torch.float64); dist.all_reduce(t, op=dist.ReduceOp.MAX)   # 가장 느린 rank 기준
    q = torch.quantile(t, torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64))
    return [v.item() for v in q]

def worker(rank, world, port, out, hires):
    # ... (hires=True이면 winmm.timeBeginPeriod(1))
    torch.set_num_threads(max(1, 8 // world))
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    for nbytes in SIZES:
        x = torch.randn(nbytes // 4)
        iters = 30 if nbytes <= 2**22 else 10
        t_lib = timeit(lambda v: dist.all_reduce(v), x, iters)
        t_ring = timeit(ring_all_reduce, x, iters)
        # ... 결과 저장
```

다른 실험 없이 단독으로 실행했고, 크기마다 워밍업을 3번 한 뒤 4 MB 이하는 30번, 그보다 크면 10번 반복했다. 매 반복 전 `barrier`로 출발을 맞추고 각 반복에서 가장 느린 rank의 시간을 썼다. 표의 값은 중앙값이고 괄호는 사분위 범위이다. busbw는 nccl-tests 정의대로 $$S/t \cdot 2(N-1)/N$$으로 계산했다.

```text
n=2 size=   0.0039MB  all_reduce=    0.400ms [0.34-0.57]  busbw= 0.010GB/s  my_ring=    0.356ms [0.33-0.40]
n=2 size=   0.0156MB  all_reduce=    0.384ms [0.36-0.51]  busbw= 0.043GB/s  my_ring=    0.360ms [0.31-0.42]
n=2 size=   0.0625MB  all_reduce=    0.453ms [0.38-0.57]  busbw= 0.145GB/s  my_ring=    0.349ms [0.32-0.48]
n=2 size=   0.2500MB  all_reduce=    0.451ms [0.41-0.49]  busbw= 0.581GB/s  my_ring=    0.427ms [0.38-0.56]
n=2 size=   0.5000MB  all_reduce=    0.627ms [0.52-0.71]  busbw= 0.837GB/s  my_ring=   12.784ms [1.23-15.45]
n=2 size=   1.0000MB  all_reduce=   14.880ms [13.10-16.03]  busbw= 0.070GB/s  my_ring=   16.161ms [14.89-28.98]
n=2 size=   4.0000MB  all_reduce=   17.604ms [10.70-28.90]  busbw= 0.238GB/s  my_ring=   27.301ms [17.42-29.94]
n=2 size=  16.0000MB  all_reduce=  126.091ms [108.98-140.09]  busbw= 0.133GB/s  my_ring=   55.439ms [43.54-62.24]
n=2 size=  64.0000MB  all_reduce=  504.649ms [471.42-553.90]  busbw= 0.133GB/s  my_ring=  183.905ms [174.90-190.56]
n=4 size=   0.0039MB  all_reduce=    1.602ms [1.49-1.95]  busbw= 0.004GB/s  my_ring=    1.275ms [1.16-1.61]
n=4 size=   0.0156MB  all_reduce=    1.663ms [1.54-2.06]  busbw= 0.015GB/s  my_ring=    1.138ms [1.08-1.33]
n=4 size=   0.0625MB  all_reduce=    1.617ms [1.52-1.74]  busbw= 0.061GB/s  my_ring=    1.227ms [1.13-1.52]
n=4 size=   0.2500MB  all_reduce=    1.743ms [1.58-2.15]  busbw= 0.226GB/s  my_ring=    1.609ms [1.39-1.92]
n=4 size=   0.5000MB  all_reduce=    1.721ms [1.65-2.01]  busbw= 0.457GB/s  my_ring=    1.405ms [1.33-1.81]
n=4 size=   1.0000MB  all_reduce=    2.200ms [2.00-2.33]  busbw= 0.715GB/s  my_ring=    2.766ms [2.54-3.08]
n=4 size=   4.0000MB  all_reduce=    9.567ms [8.35-16.00]  busbw= 0.658GB/s  my_ring=   14.942ms [9.31-23.86]
n=4 size=  16.0000MB  all_reduce=   65.245ms [47.69-90.98]  busbw= 0.386GB/s  my_ring=   71.333ms [58.15-87.52]
n=4 size=  64.0000MB  all_reduce=  234.221ms [225.38-281.01]  busbw= 0.430GB/s  my_ring=  214.152ms [197.82-220.05]
```

![Gloo all-reduce 측정](/assets/img/posts/distributed-collective-communication/bench.webp)
_그림 3. Gloo CPU all-reduce의 크기별 시간(왼쪽)과 busbw(오른쪽). 같은 컴퓨터 안 TCP 루프백 통신이다. (출처: 직접 작성)_

출력을 정리하면 아래와 같다.

| 크기 | N=2 `all_reduce` | N=2 직접 ring | N=4 `all_reduce` | N=4 직접 ring |
|---|---|---|---|---|
| 4 KB | 0.40 ms | **0.36 ms** | 1.60 ms | 1.28 ms |
| 256 KB | 0.45 ms | **0.43 ms** | 1.74 ms | 1.61 ms |
| 1 MB | 14.9 ms | 16.2 ms | **2.2 ms** | 2.8 ms |
| 16 MB | 126.1 ms | **55.4 ms** | 65.2 ms | 71.3 ms |
| 64 MB | 504.6 ms | **183.9 ms** | 234.2 ms | 214.2 ms |

여기서 세 가지를 읽을 수 있다.

1. 작은 텐서는 크기와 상관없이 고정 비용이 든다. 4 KB와 256 KB의 시간이 N=2에서 약 0.4 ms, N=4에서 약 1.6~1.7 ms로 거의 같다. N=4가 약 4배인 것은 4.4의 지연 항 $$2(N-1)\alpha$$가 2단계에서 6단계로 늘어나는 것과 방향이 맞는다. 4 KB의 busbw는 0.01 GB/s 이하로, 대역폭을 거의 쓰지 못한다.
2. 512 KB~1 MB 근처에서 N=2의 시간이 0.6 ms에서 14.9 ms로 뛰었다. 직접 만든 ring도 같은 곳에서 뛰었으므로 Gloo 알고리즘 문제는 아니다. 처음에는 [asyncio 추론 서버 글]({% post_url 2025-03-20-python-asyncio-inference-server %})에서 확인한 Windows 타이머 해상도 15.6 ms를 의심했다. `winmm.timeBeginPeriod(1)`로 해상도를 1 ms로 올려 다시 재도 1 MB에서 10.2 ms, 16 MB에서 116.1 ms로 비슷했다. 타이머 탓은 아니다. 크기가 커지면 Windows TCP 루프백의 동작(소켓 버퍼, 확인 응답 지연)이 바뀌는 것으로 추정하지만 원인을 확인하지 못했다.
3. 이론과 달리 busbw가 N에 따라 일정하지 않다. 64 MB에서 N=2는 0.13 GB/s, N=4는 0.43 GB/s였다. 같은 컴퓨터의 프로세스들은 메모리와 CPU를 나눠 쓰므로 독립 링크라는 가정이 깨진다. 16 MB 이상 N=2에서는 직접 만든 ring이 Gloo보다 2~3배 빨랐다. 직접 만든 ring은 chunk를 한 번에 보내고, Gloo의 ring은 chunk를 작은 segment로 쪼개 보낸다. segment마다 생기는 루프백 지연이 쌓였을 가능성이 있지만 Gloo 내부를 계측하지는 않았다.

이 측정은 지연 구간과 대역폭 구간이 나뉜다는 것만 보여 준다. 대역폭 숫자 자체는 Windows 루프백의 특성이고, 실제 클러스터 성능의 근거로 쓸 수 없다. GPU 클러스터의 NCCL all-reduce는 NVLink·InfiniBand 대역폭에 가까운 busbw를 목표로 하고, nccl-tests는 이 값을 링크 속도와 비교하라고 안내한다. 이 환경에는 GPU가 1장뿐이라 NCCL 수치를 직접 재지 못했다.

## 7. 함정과 체크리스트

**모든 rank가 같은 순서로 부른다.** 집합 통신은 그룹의 모든 rank가 같은 연산을 같은 순서, 같은 크기로 불러야 끝난다. `if rank == 0: dist.all_reduce(t)`처럼 한 rank만 부르면 그 rank는 영원히 기다린다. 크기가 다르면 오류가 나거나 엉뚱한 결과가 나온다. 조건문 안에서 통신을 부르지 않는다. 타임아웃과 hang 디버깅은 [NCCL·Gloo 디버깅 글]({% post_url 2025-06-02-distributed-nccl-gloo-debugging %})에서 다룬다.

**reduce의 non-dst 텐서를 다시 쓰지 않는다.** 2장의 출력에서 `dist.reduce` 뒤 rank 1~3의 텐서는 원래 값(2, 3, 4)도 합(10)도 아닌 9, 7, 4 같은 값으로 바뀌었다. 같은 실험을 세 번 해도 같은 값이 나왔다.

```text
reduce trial 0 rank 1: [9.0, 9.0, 10.0, 10.0]
reduce trial 0 rank 2: [7.0, 7.0, 8.0, 8.0]
reduce trial 0 rank 3: [4.0, 4.0, 5.0, 5.0]
...(trial 1, 2도 같은 값이라 줄였다)
```

문서에는 `tensor`가 입력이자 출력이고 함수가 제자리에서 동작하며, dst만 최종 결과를 받는다고 적혀 있다. dst가 아닌 rank의 값은 백엔드가 계산 버퍼로 쓰고 남은 부분합으로 보인다. 원래 값이 다시 필요하면 `reduce` 전에 `clone()`한다.

**제자리 연산이다.** `all_reduce`, `broadcast`, `reduce`는 입력 텐서를 덮어쓴다. 로그용 지표를 all-reduce하면 그 rank의 원래 값이 사라진다. `async_op=True`로 건 통신의 텐서는 `wait()` 전에 읽거나 쓰지 않는다. 통신 도중에 값이 바뀌면 결과가 깨진다.

**SUM 뒤에 나누기를 잊지 않는다.** gradient 평균을 내려면 `ReduceOp.SUM` 뒤 `world_size`로 나누거나 `ReduceOp.AVG`를 쓴다. 2장의 확인에서 이 환경의 Gloo는 `AVG`를 받았다. `ProcessGroupGloo.cpp`의 reduce 경로에는 Gloo가 AVG를 직접 지원하지 않아 SUM 뒤 나누기로 처리한다는 주석이 있다. DDP의 comm hook 예시인 `allreduce_hook`도 gradient를 그룹 크기로 먼저 나눈 뒤 SUM all-reduce한다(`torch/distributed/algorithms/ddp_comm_hooks/default_hooks.py`의 `_allreduce_fut`).

**백엔드 지원 범위를 확인한다.** Gloo는 목록 버전 `all_to_all`을 거부했다(2장). NCCL은 CUDA 텐서만 받고, 프로세스 하나가 GPU 하나를 쓰는 구성을 전제한다. 백엔드 표는 PyTorch 버전마다 바뀌므로 문서와 짧은 실행으로 확인한다.

**결과는 비트 단위로 같지 않을 수 있다.** 3장에서 직접 만든 ring과 Gloo의 결과가 2.38e-07만큼 달랐다. 더하는 순서가 다르기 때문이다. rank 수나 알고리즘을 바꾼 실행끼리 `torch.equal`로 비교하지 않는다.

**작은 텐서를 여러 번 보내지 않는다.** 6장에서 256 KB 이하 텐서는 크기와 거의 상관없이 한 번에 N=2에서 약 0.4 ms, N=4에서 약 1.6 ms가 걸렸다. 파라미터마다 따로 all-reduce하면 이 고정 비용이 파라미터 수만큼 쌓인다. DDP가 gradient를 25 MB bucket으로 묶어 보내는 것은 이 때문이다.

체크리스트:

- [ ] 모든 rank가 같은 집합 통신을 같은 순서·크기·dtype으로 부르는가
- [ ] `init_method`의 포트·파일이 이전 실행과 겹치지 않는가
- [ ] 제자리 연산으로 덮어쓴 텐서를 원래 값으로 착각하지 않는가
- [ ] `reduce`의 dst가 아닌 rank, `async_op` 텐서의 `wait()` 전 값을 쓰지 않는가
- [ ] SUM 뒤 평균이 필요한 곳에서 `world_size`로 나눴는가
- [ ] 작은 텐서는 묶어서(flatten·bucket) 보내는가
- [ ] CUDA에서 시간을 잴 때 `wait()`가 아니라 `torch.cuda.synchronize()`로 끝을 맞췄는가

## 8. 정리

- 프로세스 그룹은 `init_process_group`이 만들고, `env://`·`tcp://`·`file://`은 서로를 찾는 방법(store)만 다르다. 텐서는 store가 아니라 백엔드 연결로 오간다.
- 집합 통신 8가지 중 학습에서 자주 쓰는 것은 broadcast(DDP 시작), all-reduce(DDP gradient), reduce-scatter와 all-gather(ZeRO·FSDP), all-to-all(MoE)이다.
- all-reduce는 reduce-scatter 뒤 all-gather와 같다. ZeRO와 FSDP는 이 항등식을 두 단계로 나눠 쓴다.
- Ring all-reduce에서 rank 하나가 보내는 양은 $$2\frac{N-1}{N}M$$이고 $$2M$$을 넘지 않는다. 대신 단계 수 $$2(N-1)$$만큼 지연이 쌓인다. 노드가 많고 텐서가 작으면 tree가 유리하다.
- `async_op=True`는 `Work`를 돌려준다. `wait()`는 CPU에서 프로세스를 막고 CUDA에서는 스트림만 막는다. 이 환경에서 16 MB all-reduce와 행렬곱을 겹치니 173.1 ms가 123.9 ms로 줄었다.
- send/recv로 만든 20줄 남짓한 ring이 `dist.all_reduce`와 같은 결과를 냈다. Windows 루프백 Gloo에서는 작은 텐서의 고정 비용(약 0.4~1.6 ms)과 1 MB 근처의 지연 급증이 보였다. 대역폭 숫자는 실제 클러스터와 비교할 수 없다.

다음 글 [DDP 동작 원리]({% post_url 2025-05-26-pytorch-ddp-internals %})는 DDP가 gradient를 bucket으로 묶어 backward 도중에 비동기 all-reduce를 거는 구조를 다룬다. reduce-scatter와 all-gather를 쓰는 메모리 절약 방식은 [ZeRO Stage 1·2·3]({% post_url 2025-09-03-distributed-zero-stages %})에서 이어진다.

## 참고 자료

- PyTorch 문서, Distributed communication package: <https://docs.pytorch.org/docs/stable/distributed.html>
- PyTorch 소스, `torch/distributed/distributed_c10d.py`: <https://github.com/pytorch/pytorch/blob/main/torch/distributed/distributed_c10d.py>
- PyTorch 소스, `torch/distributed/rendezvous.py`: <https://github.com/pytorch/pytorch/blob/main/torch/distributed/rendezvous.py>
- PyTorch 소스, `torch/csrc/distributed/c10d/ProcessGroupGloo.cpp`: <https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupGloo.cpp>
- Gloo 소스, `gloo/allreduce.cc`: <https://github.com/pytorch/gloo/blob/main/gloo/allreduce.cc>
- NVIDIA nccl-tests, Performance reported by NCCL tests: <https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md>
- Sylvain Jeaugey, Massively Scale Your Deep Learning Training with NCCL 2.4, NVIDIA Technical Blog, 2019: <https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/>
- Alexander Sergeev, Mike Del Balso, Horovod: fast and easy distributed deep learning in TensorFlow, arXiv:1802.05799, 2018: <https://arxiv.org/abs/1802.05799>
- Pitch Patarasuk, Xin Yuan, Bandwidth optimal all-reduce algorithms for clusters of workstations, Journal of Parallel and Distributed Computing 69(2), 2009: <https://doi.org/10.1016/j.jpdc.2008.09.002>
