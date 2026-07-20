---
title: "[Distributed] DP에서 DDP로 옮기기: torchrun, DistributedSampler, rank별 로깅과 저장"
date: 2025-05-29 21:49:00 +0900
last_modified_at: 2026-04-18 13:30:00 +0900
categories: [PyTorch, Distributed]
tags: [pytorch, ddp, distributed, torchrun, distributed-sampler, checkpoint, gloo, multi-gpu]
description: "단일 GPU·DataParallel 학습 스크립트를 DistributedDataParallel로 옮길 때 바꿔야 하는 줄을 diff로 보이고, torchrun 환경 변수, DistributedSampler의 set_epoch·패딩, 평가 지표 all-reduce, rank 0 저장과 barrier, 학습률 스케일링, 자주 나는 오류를 실제 실행 로그로 확인한다."
---

> - **먼저 읽을 글**: [DataParallel(DP)은 왜 느린가]({% post_url 2025-05-17-pytorch-dataparallel-internals %}), [DDP 동작 원리]({% post_url 2025-05-26-pytorch-ddp-internals %})
> - **다루는 API**: `torchrun`(`torch.distributed.run`), `torch.distributed.init_process_group`, `DistributedDataParallel`, `DistributedSampler`, `dist.all_reduce`, `dist.barrier`
{: .prompt-tip }

> `nn.DataParallel`로 돌던 학습 스크립트를 DDP로 바꿨다. `torchrun --nproc-per-node 2`로 띄우니 로그가 두 번씩 찍히고, 체크포인트는 두 프로세스가 같은 파일에 동시에 쓴다. epoch마다 loss 곡선이 계단처럼 똑같이 반복되고, 평가 정확도는 단일 GPU로 잰 값과 소수 셋째 자리가 다르다. 저장한 가중치를 추론 코드에서 불러오면 `Missing key(s) in state_dict`가 난다. 하나하나는 한 줄 실수인데, 어디를 고쳐야 하는지 처음에는 보이지 않는다.

이 글은 CIFAR-10 ResNet-18 학습 스크립트 하나를 DDP로 옮기면서 바뀌는 줄을 모두 짚는다. 각 변경이 왜 필요한지는 실제로 실행한 로그로 확인한다. DDP 내부(bucket, backward와 통신 겹치기)는 [DDP 동작 원리]({% post_url 2025-05-26-pytorch-ddp-internals %})에서 다루고, 여기서는 "학습 스크립트에서 무엇을 바꾸나"만 다룬다.

이 환경은 GPU가 1장이고 Windows라서 NCCL이 없다. 그래서 대부분의 실험에서 GPU 1장을 프로세스 2개가 나눠 쓰고 Gloo 백엔드로 통신한다. 원리와 코드 변경은 GPU 여러 장 + NCCL과 같지만, 속도 이득은 이 환경에서 측정할 수 없다. Windows에서만 필요한 우회가 두 가지 있었는데 2장과 8장에 따로 적는다.

## 1. 바꿀 줄 한눈에 보기

### 1.1 DP에서 출발하면 먼저 한 줄을 지운다

DP 스크립트와 단일 GPU 스크립트의 차이는 대개 `model = nn.DataParallel(model)` 한 줄이다. DDP로 옮길 때는 이 줄을 지우고 단일 GPU 스크립트에서 시작하는 편이 깔끔하다. DP는 프로세스 하나가 GPU 여러 장을 스레드로 돌리는 구조이고([DP 글]({% post_url 2025-05-17-pytorch-dataparallel-internals %})), DDP는 GPU마다 프로세스를 하나씩 띄운다. 구조가 달라서 DP 전용 코드(배치를 GPU 수만큼 키우기, `module.` 접두사 처리)는 대부분 다시 써야 한다.

### 1.2 단일 GPU → DDP diff

아래는 실험에 쓴 두 파일 `train_single.py`와 `train_ddp.py`를 `diff -u`로 비교한 실제 출력이다. 데이터는 CIFAR-10(학습 50,000장, 테스트 10,000장)을 텐서로 미리 올려 두고, 모델은 `torchvision.models.resnet18(num_classes=10)`을 쓴다. 두 파일에서 같은 부분(데이터 읽기 함수, 학습 루프의 forward·backward)은 diff에 나오지 않는다.

```diff
--- train_single.py
+++ train_ddp.py
@@ -1,11 +1,16 @@
-# 단일 GPU 학습 스크립트 (CIFAR-10, ResNet-18)
+# DDP 학습 스크립트 (CIFAR-10, ResNet-18). torchrun으로 띄운다
 import argparse
+import os
 import time
 
 import torch
+import torch.distributed as dist
 import torch.nn.functional as F
 import torchvision
-from torch.utils.data import DataLoader, TensorDataset
+from torch.nn.parallel import DistributedDataParallel as DDP
+from torch.utils.data import DataLoader, DistributedSampler, Subset, TensorDataset
+
+import winfix  # Windows 전용 우회(libuv 없는 빌드, Gloo CUDA all_reduce)
 
 ROOT = "D:/pytorch-blog-lab/29-pytorch-syncbatchnorm/data"  # #29가 받아 둔 CIFAR-10을 읽기만 한다
 MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
@@ -21,48 +26,70 @@
 @torch.no_grad()
 def evaluate(model, loader, device):
     model.eval()
-    correct = total = 0
+    stats = torch.zeros(2, device=device)  # [맞힌 수, 본 수]
     for x, y in loader:
         x, y = x.to(device), y.to(device)
-        correct += (model(x).argmax(1) == y).sum().item()
-        total += y.numel()
-    return correct / total
+        stats[0] += (model(x).argmax(1) == y).sum()
+        stats[1] += y.numel()
+    stats = stats.cpu()  # Windows Gloo는 CPU 텐서로 all_reduce (NCCL이면 GPU 그대로)
+    dist.all_reduce(stats)  # 모든 rank의 합
+    return (stats[0] / stats[1]).item(), int(stats[1].item())
 
 
 def main():
     p = argparse.ArgumentParser()
     p.add_argument("--epochs", type=int, default=3)
-    p.add_argument("--batch-size", type=int, default=256)
+    p.add_argument("--batch-size", type=int, default=128)  # rank당 배치
     p.add_argument("--lr", type=float, default=0.1)
+    p.add_argument("--no-set-epoch", action="store_true")
     args = p.parse_args()
 
+    dist.init_process_group("gloo")  # GPU 서버라면 "nccl"
+    rank, world = dist.get_rank(), dist.get_world_size()
+    local_rank = int(os.environ["LOCAL_RANK"])
+    # GPU가 여러 장이면 local_rank 그대로 쓴다. 이 실험은 GPU 1장을 두 프로세스가 나눠 쓴다
+    torch.cuda.set_device(local_rank % torch.cuda.device_count())
+    device = torch.device("cuda", torch.cuda.current_device())
+
     torch.manual_seed(0)
-    device = torch.device("cuda")
     train_ds, test_ds = load_cifar(True), load_cifar(False)
-    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
-    test_loader = DataLoader(test_ds, batch_size=500)
+    sampler = DistributedSampler(train_ds, shuffle=True, seed=0, drop_last=True)
+    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, drop_last=True)
+    # 평가는 패딩 없이 rank마다 겹치지 않게 나눈다
+    test_part = Subset(test_ds, range(rank, len(test_ds), world))
+    test_loader = DataLoader(test_part, batch_size=500)
 
     model = torchvision.models.resnet18(num_classes=10).to(device)
+    model = DDP(model, device_ids=[device.index])
+    model.register_comm_hook(None, winfix.cpu_allreduce_hook)  # Windows Gloo 우회. 리눅스·NCCL에서는 뺀다
     opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
 
     for epoch in range(args.epochs):
+        if not args.no_set_epoch:
+            sampler.set_epoch(epoch)
         model.train()
         t0 = time.perf_counter()
-        loss_sum, steps = 0.0, 0
+        loss_sum, steps = torch.zeros((), device=device), 0
         for x, y in train_loader:
             x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
             loss = F.cross_entropy(model(x), y)
             opt.zero_grad(set_to_none=True)
             loss.backward()
             opt.step()
-            loss_sum += loss.item()
+            loss_sum += loss.detach()
             steps += 1
         torch.cuda.synchronize()
         sec = time.perf_counter() - t0
-        acc = evaluate(model, test_loader, device)
-        print(f"epoch {epoch} steps {steps} loss {loss_sum / steps:.4f} "
-              f"test_acc {acc:.4f} time {sec:.1f}s", flush=True)
-        torch.save(model.state_dict(), "ckpt_single.pt")
+        loss_sum = loss_sum.cpu()
+        dist.all_reduce(loss_sum)
+        acc, seen = evaluate(model, test_loader, device)
+        if rank == 0:
+            print(f"epoch {epoch} steps {steps} loss {loss_sum.item() / steps / world:.4f} "
+                  f"test_acc {acc:.4f} (n={seen}) time {sec:.1f}s", flush=True)
+            torch.save(model.module.state_dict(), "ckpt_ddp.pt")
+        dist.barrier()  # rank 0이 저장을 끝낼 때까지 기다린다
+
+    dist.destroy_process_group()
 
 
 if __name__ == "__main__":
```

파일 머리의 수정 시각만 지웠고 나머지는 `diff -u` 출력 그대로이다.

바뀐 줄을 역할별로 묶으면 일곱 가지이다.

| 변경 | 줄 | 이유 |
|---|---|---|
| 프로세스 그룹 | `dist.init_process_group("gloo")` | 프로세스끼리 통신 채널을 연다. GPU 서버에서는 `"nccl"` |
| 장치 고르기 | `LOCAL_RANK` → `torch.cuda.set_device` | 프로세스마다 다른 GPU를 쓴다(8.3절) |
| 모델 감싸기 | `DDP(model, device_ids=[...])` | 시작 시 파라미터 broadcast, backward 중 gradient 평균 |
| 데이터 나누기 | `DistributedSampler` + `set_epoch` | rank마다 겹치지 않는 조각을 매 epoch 새로 섞어 준다(3장) |
| 평가 합치기 | 패딩 없는 분할 + `dist.all_reduce` | rank별 결과를 전체 데이터 기준으로 합친다(4장) |
| 로깅·저장 | `if rank == 0`, `model.module.state_dict()`, `dist.barrier()` | 한 번만 쓰고, 접두사 없는 키로 저장한다(5장) |
| 정리 | `dist.destroy_process_group()` | 프로세스 그룹 자원을 반납한다 |

배치 크기 인자도 뜻이 바뀌었다. 단일 GPU의 `--batch-size 256`은 전체 배치이고, DDP의 `--batch-size 128`은 rank당 배치이다. 프로세스가 2개이면 한 step의 전체 배치가 256으로 같다(6장).

Windows에서만 필요한 줄은 `import winfix`와 `register_comm_hook(...)` 두 군데이다. 리눅스 + NCCL 환경에서는 둘 다 지운다. 이유는 2.3절과 8.1절에 적는다.

## 2. torchrun이 넣어 주는 것

### 2.1 환경 변수

`torchrun`(`python -m torch.distributed.run`)은 worker 프로세스를 `--nproc-per-node` 개수만큼 띄우고, 각 프로세스에 접속 정보를 환경 변수로 넣는다. 스크립트에서 `dist.init_process_group(backend)`만 부르면 기본 `init_method="env://"`가 이 값을 읽는다. 아래 스크립트로 두 worker가 받은 값을 찍었다.

```python
# env_dump.py: torchrun이 각 프로세스에 넣어 주는 환경 변수 확인
import os
import torch.distributed as dist
import winfix  # noqa: F401  (Windows 전용 우회, 2.3절)

keys = ["RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK",
        "MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RESTART_COUNT",
        "TORCHELASTIC_MAX_RESTARTS", "TORCHELASTIC_RUN_ID"]
dist.init_process_group("gloo")  # env:// 방식: 위 변수를 읽어 접속한다
r = dist.get_rank()
line = " ".join(f"{k}={os.environ.get(k)}" for k in keys)
for i in range(dist.get_world_size()):  # rank 순서대로 한 줄씩 찍는다
    if i == r:
        print(f"[pid {os.getpid()}] {line}", flush=True)
    dist.barrier()
dist.destroy_process_group()
```

```bash
/d/pytorch-blog-lab/labpy torchrun_win.py --nproc-per-node 2 env_dump.py
```

```text
[pid 41160] RANK=0 LOCAL_RANK=0 WORLD_SIZE=2 LOCAL_WORLD_SIZE=2 GROUP_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 TORCHELASTIC_RESTART_COUNT=0 TORCHELASTIC_MAX_RESTARTS=0 TORCHELASTIC_RUN_ID=none
[pid 23676] RANK=1 LOCAL_RANK=1 WORLD_SIZE=2 LOCAL_WORLD_SIZE=2 GROUP_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 TORCHELASTIC_RESTART_COUNT=0 TORCHELASTIC_MAX_RESTARTS=0 TORCHELASTIC_RUN_ID=none
```

값은 `torch/distributed/elastic/agent/server/local_elastic_agent.py`의 `_start_workers`에서 만든다(2.11 기준 309~321행). 뜻은 다음과 같다.

| 변수 | 뜻 | 쓰는 곳 |
|---|---|---|
| `RANK` | 전체 프로세스 중 번호(0 ~ WORLD_SIZE-1) | 로깅·저장 담당 고르기, sampler 조각 |
| `LOCAL_RANK` | 이 노드 안에서의 번호 | `torch.cuda.set_device(LOCAL_RANK)` |
| `WORLD_SIZE` | 전체 프로세스 수 | 학습률·배치 계산, 지표 평균 |
| `LOCAL_WORLD_SIZE` | 이 노드의 프로세스 수 | 노드별 작업(데이터 내려받기 등) |
| `GROUP_RANK` | 노드 번호 | 멀티노드([멀티노드 설정]({% post_url 2026-01-05-distributed-multinode-setup %})) |
| `MASTER_ADDR`, `MASTER_PORT` | rendezvous용 TCPStore 주소 | `init_process_group`이 접속 |
| `TORCHELASTIC_RESTART_COUNT` | 몇 번째 재시작인지 | 재시작 후 체크포인트 이어 받기(2.4절) |

단일 노드에서는 `RANK`와 `LOCAL_RANK`가 같다. 노드가 2대 이상이면 둘이 달라진다. GPU 번호는 `LOCAL_RANK`로 고르고, "전체에서 한 번만" 할 일(로그, 저장)은 `RANK == 0`으로 고른다. 둘을 바꿔 쓰면 노드마다 rank 0 역할이 하나씩 생기거나 GPU 번호가 범위를 벗어난다.

`MASTER_PORT=29500`은 `torchrun`의 기본값이다. 같은 컴퓨터에서 학습을 두 개 띄우려면 `--master-port`로 다른 포트를 준다(8.2절).

![torchrun 구조](/assets/img/posts/pytorch-dp-to-ddp-migration/torchrun-structure.webp)
_그림 1. torchrun은 elastic agent 프로세스가 rendezvous용 TCPStore를 열고 worker를 띄운다. worker는 환경 변수로 접속해 프로세스 그룹을 만들고, DDP가 backward 중 gradient를 all-reduce한다. (출처: 직접 작성)_

### 2.2 `mp.spawn`과 비교

`torch.multiprocessing.spawn`으로 프로세스를 직접 띄워도 DDP는 돈다. 이때는 `rank`를 함수 인자로 받고 `init_method`와 `world_size`를 직접 넘긴다([집합 통신]({% post_url 2025-05-21-distributed-collective-communication %})의 예제가 이 방식이다). `torchrun`을 쓰면 rank 계산과 주소 전달을 런처가 맡고, 같은 스크립트를 노드 수만 바꿔 멀티노드로 늘릴 수 있다. 실패한 worker를 다시 띄우는 elastic 기능(2.4절)도 `torchrun`에만 있다. `torch/distributed/run.py`의 docstring에는 job·cluster 관리자에서 멀티노드 작업의 진입점으로 `torchrun`을 쓰라고 적혀 있다.

### 2.3 Windows에서 torchrun이 뜨지 않는 문제

이 환경에서 `torchrun`을 그대로 띄우면 worker가 시작하기도 전에 agent가 죽는다.

```text
torch.distributed.DistStoreError: use_libuv was requested but PyTorch was built without libuv support, run with USE_LIBUV=0 to disable it.
```

PyTorch 2.11 Windows 빌드에는 libuv가 들어 있지 않은데, `TCPStore`의 기본값은 libuv 백엔드이다. 메시지대로 `USE_LIBUV=0`을 넣어도 같은 오류가 났다. 소스를 따라가 보면 환경 변수를 읽는 곳이 일부뿐이다.

- `torch/distributed/rendezvous.py`의 `_get_use_libuv_from_query_dict`는 Windows이면 `USE_LIBUV` 기본값을 `"0"`으로 본다. `init_method="tcp://..."`나 `mp.spawn` + `env://`에서는 이 함수가 쓰여서 문제가 없다.
- `torchrun`의 agent는 `elastic/rendezvous/static_tcp_rendezvous.py`의 `next_rendezvous`에서 `TCPStore(...)`를 `use_libuv` 인자 없이 만든다. `--standalone`이나 `--rdzv-backend c10d`로 바꿔도 `c10d_rendezvous_backend.py`의 `_create_tcp_store`가 같은 방식이라 같은 오류가 났다.
- worker 쪽도 `rendezvous.py`의 `_create_c10d_store`가 agent store를 재사용하는 분기(`torchrun`의 기본)에서 `use_libuv`를 넘기지 않는다.

그래서 `TCPStore`의 `use_libuv` 기본값만 `False`로 바꾼 작은 모듈을 만들어 런처와 학습 스크립트 양쪽에서 import했다.

```python
# winfix.py (일부): Windows 전용. 리눅스에서는 필요 없다
import importlib, sys
import torch.distributed as dist

if sys.platform == "win32" and not getattr(dist.TCPStore, "_winfix", False):
    _Base = dist.TCPStore

    class TCPStore(_Base):
        _winfix = True

        def __init__(self, *args, **kwargs):
            kwargs.setdefault("use_libuv", False)
            super().__init__(*args, **kwargs)

    # torch.distributed.rendezvous는 같은 이름의 함수가 있어서 모듈을 직접 찾는다
    for name in ("torch.distributed.rendezvous",
                 "torch.distributed.elastic.rendezvous.static_tcp_rendezvous",
                 "torch.distributed.elastic.rendezvous.c10d_rendezvous_backend"):
        importlib.import_module(name).TCPStore = TCPStore
    dist.TCPStore = TCPStore
```

```python
# torchrun_win.py: winfix를 적용한 뒤 torchrun의 main을 그대로 부른다
import sys
import winfix  # noqa: F401
from torch.distributed.run import main

if __name__ == "__main__":
    sys.exit(main())
```

`import torch.distributed.rendezvous as r`로 쓰면 `torch.distributed` 패키지의 `rendezvous` 함수가 잡혀서 모듈이 아닌 함수에 속성을 붙이게 된다. 처음에 이렇게 써서 worker 쪽 오류가 그대로 났다. `importlib.import_module`로 모듈 객체를 찾아야 한다. 이 우회는 이 환경에서 확인한 것이고, PyTorch 버전이 바뀌면 필요 없어지거나 위치가 달라질 수 있다.

### 2.4 elastic 재시작: `--max-restarts`

`torch/distributed/run.py` docstring의 "Failure Modes"에는 worker `n`개 중 `k<=n`개가 실패하면 모든 worker를 멈추고 `max_restarts`번까지 다시 띄운다고 적혀 있다. 일부만 다시 띄우는 것이 아니라는 점이 중요하다. 재시작된 worker는 처음부터 다시 실행되므로, 스크립트가 시작할 때 체크포인트를 찾아 이어 가야 의미가 있다. `TORCHELASTIC_RESTART_COUNT`로 몇 번째 실행인지 알 수 있다.

```python
# elastic_demo.py (요약): 첫 실행의 epoch 2에서 rank 1이 죽는다
dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=20))
restart = int(os.environ["TORCHELASTIC_RESTART_COUNT"])
model = DDP(nn.Linear(4, 1))
start = 0
if os.path.exists(CKPT):              # 재시작이면 이어 받는다
    ck = torch.load(CKPT, map_location="cpu")
    model.module.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    start = ck["epoch"] + 1
for epoch in range(start, 4):
    if restart == 0 and epoch == 2 and rank == 1:
        raise RuntimeError("rank1 강제 실패(재시작 실험)")
    ...                                # 학습 한 step
    if rank == 0:
        torch.save({"model": ..., "opt": ..., "epoch": epoch}, CKPT)
    dist.barrier()
```

`--max-restarts 1`로 띄운 로그에서 필요한 줄만 남기면 다음과 같다(경고 줄과 traceback 본문은 줄였다).

```text
12:31:26 [rank0] restart=0 start_epoch=0
12:31:26 [rank1] restart=0 start_epoch=0
12:31:26 [rank0] epoch 0 저장
12:31:26 [rank0] epoch 1 저장
[rank1]: RuntimeError: rank1 강제 실패(재시작 실험)
W1219 12:31:27.713000 ... api.py:1012] Sending process 36696 closing signal CTRL_C_EVENT
[rank0]: RuntimeError: [...\gloo\transport\uv\unbound_buffer.cc:65] Timed out waiting 20000ms for recv operation to complete
E1219 12:31:47.645000 ... api.py:986] failed (exitcode: 1) local_rank: 1 (pid: 49220) of binary: ...
[rank1]:     model = DDP(nn.Linear(4, 1))  # CPU 모델
[rank1]: RuntimeError: [...\gloo\transport\uv\unbound_buffer.cc:101] Timed out waiting 20000ms for send operation to complete
W1219 12:32:22.714000 ... api.py:1012] Sending process 52984 closing signal CTRL_C_EVENT
W1219 12:32:52.719000 ... api.py:1031] Unable to shutdown process 52984 via 0, forcefully exiting via 0
```

앞부분은 문서대로 동작했다. rank 1이 죽자 agent가 남은 rank 0에 종료 신호를 보냈고, rank 0은 rank 1을 기다리던 backward의 all-reduce에서 20초 timeout으로 빠져나왔다. 그 뒤 agent가 worker 두 개를 새로 띄웠다(12:31:55). 그런데 재시작된 그룹에서 새 rank 0이 `restart=1` 줄을 찍지 못했고, 새 rank 1은 DDP 생성 중 파라미터 검증 통신(`_verify_params_across_processes`)에서 timeout으로 죽었다. 남은 재시작 횟수가 없어 작업은 실패로 끝났다.

이 환경에서 재시작이 끝까지 성공하지 못한 원인은 확인하지 못했다. 관찰한 것은 두 가지이다. 첫째, venv의 `python.exe`는 실제 인터프리터를 자식으로 띄우는 런처라서, agent가 런처 프로세스에 `CTRL_C_EVENT`를 보내도 멈추지 않았고 30초 뒤 강제 종료되었다("Unable to shutdown process"). 둘째, `timeout`을 짧게 주지 않았을 때는 남은 rank 0이 Gloo 기본 timeout(30분) 동안 barrier에 붙잡혀 재시작이 시작되지도 않았다. 리눅스에서는 agent가 `SIGTERM`으로 worker를 멈춘다. 이 절의 실패는 Windows + venv 런처 조합의 제약으로 보인다. 리눅스 클러스터에서 재시작이 어떻게 동작하는지는 이 환경에서 확인하지 못했다. 노드 장애와 노드 수가 바뀌는 elastic 학습은 [멀티노드 설정]({% post_url 2026-01-05-distributed-multinode-setup %})에서 다룬다.

재시작을 쓸 생각이면 두 가지는 환경과 무관하게 지킨다. 매 epoch(또는 N step) 체크포인트에 model·optimizer·epoch를 함께 저장하고, 시작할 때 체크포인트가 있으면 이어 받는다. 그리고 `init_process_group`의 `timeout`을 작업 성격에 맞게 정해서, 다른 rank가 죽었을 때 collective가 오래 붙잡혀 있지 않게 한다.

## 3. DistributedSampler

### 3.1 무엇을 하나

`DistributedSampler`는 데이터셋 인덱스를 rank 수로 나눠, 각 rank가 겹치지 않는 조각만 보게 한다. `torch/utils/data/distributed.py`의 `__iter__`는 세 단계이다.

1. `shuffle=True`이면 `torch.Generator`를 `seed + self.epoch`로 시드해 `randperm(len(dataset))`을 만든다. 모든 rank가 같은 seed와 epoch를 쓰므로 같은 순열을 얻는다.
2. `drop_last=False`이면 길이가 `num_replicas`로 나누어떨어지도록 앞쪽 인덱스를 뒤에 다시 붙인다(패딩). `drop_last=True`이면 뒤쪽을 잘라 낸다.
3. `indices[rank : total_size : num_replicas]`로 rank마다 `num_replicas`칸 간격으로 가져간다.

DataLoader에 `sampler=`를 주면 `shuffle=`은 주지 않는다. 섞기는 sampler가 맡는다.

### 3.2 set_epoch를 부르지 않으면 매 epoch 같은 순서

1단계의 시드는 `seed + self.epoch`이고, `self.epoch`은 `set_epoch()`을 불러야만 바뀐다. 프로세스 그룹 없이 `num_replicas`와 `rank`를 직접 넘겨 10개짜리 데이터셋으로 확인했다.

```python
# sampler_order.py
from torch.utils.data import DistributedSampler

data = list(range(10))

def show(title, world, call_set_epoch, drop_last=False, epochs=3):
    print(f"== {title} (world={world}, set_epoch={call_set_epoch}, drop_last={drop_last})")
    samplers = [DistributedSampler(data, num_replicas=world, rank=r, shuffle=True,
                                   seed=0, drop_last=drop_last) for r in range(world)]
    for ep in range(epochs):
        row = []
        for r, s in enumerate(samplers):
            if call_set_epoch:
                s.set_epoch(ep)
            row.append(f"rank{r}={list(s)}")
        print(f"epoch {ep}: " + "  ".join(row))

show("set_epoch 안 부름", 2, False)
show("set_epoch(epoch) 부름", 2, True)
show("10개를 4 rank로 나누기", 4, True, epochs=1)
show("10개를 4 rank로 나누기", 4, True, drop_last=True, epochs=1)
```

```text
== set_epoch 안 부름 (world=2, set_epoch=False, drop_last=False)
epoch 0: rank0=[4, 7, 3, 0, 6]  rank1=[1, 5, 9, 8, 2]
epoch 1: rank0=[4, 7, 3, 0, 6]  rank1=[1, 5, 9, 8, 2]
epoch 2: rank0=[4, 7, 3, 0, 6]  rank1=[1, 5, 9, 8, 2]
== set_epoch(epoch) 부름 (world=2, set_epoch=True, drop_last=False)
epoch 0: rank0=[4, 7, 3, 0, 6]  rank1=[1, 5, 9, 8, 2]
epoch 1: rank0=[5, 1, 0, 9, 7]  rank1=[6, 2, 8, 3, 4]
epoch 2: rank0=[8, 1, 6, 0, 2]  rank1=[7, 5, 9, 4, 3]
== 10개를 4 rank로 나누기 (world=4, set_epoch=True, drop_last=False)
epoch 0: rank0=[4, 3, 6]  rank1=[1, 9, 2]  rank2=[7, 0, 4]  rank3=[5, 8, 1]
== 10개를 4 rank로 나누기 (world=4, set_epoch=True, drop_last=True)
epoch 0: rank0=[4, 3]  rank1=[1, 9]  rank2=[7, 0]  rank3=[5, 8]
```

`set_epoch`을 빼면 세 epoch 모두 rank 0은 `[4, 7, 3, 0, 6]`, rank 1은 `[1, 5, 9, 8, 2]`만 본다. 순서가 같을 뿐 아니라 각 rank가 보는 샘플 집합도 고정된다. 섞기가 사라진 것과 같아서 학습 곡선이 epoch마다 같은 모양을 반복한다. 오류도 경고도 나지 않으므로 코드 리뷰로 잡아야 한다. `set_epoch(epoch)`은 매 epoch 시작에서, DataLoader를 순회하기 전에 부른다.

### 3.3 패딩과 drop_last

마지막 두 실험은 10개를 4 rank로 나눈 경우이다. `drop_last=False`(기본)이면 12개를 만들려고 순열 앞쪽의 `4`, `1`을 뒤에 붙여 rank 2와 rank 3이 이 샘플을 한 번 더 본다. `drop_last=True`이면 8개만 남기고 `6`, `2`를 버린다.

![DistributedSampler 패딩](/assets/img/posts/pytorch-dp-to-ddp-migration/sampler-padding.webp)
_그림 2. 10개를 4 rank로 나눌 때 DistributedSampler의 인덱스 배치. drop_last=False는 앞쪽 인덱스를 다시 붙이고(빗금), drop_last=True는 뒤쪽을 버린다. 숫자는 sampler_order.py의 seed=0, epoch 0 순열이다. (출처: 직접 작성)_

학습에서는 어느 쪽이든 큰 문제가 아니다. 한 epoch에 샘플 몇 개가 한 번 더 보이거나 빠질 뿐이고, 다음 epoch에는 섞여서 다른 샘플이 된다. 모든 rank가 같은 step 수를 돌아야 DDP의 all-reduce 짝이 맞는데, `DistributedSampler`는 두 방식 모두 rank별 개수를 같게 맞춘다. 문제는 평가이다.

## 4. 평가 지표를 합치는 방법

평가에도 `DistributedSampler`를 그대로 쓰면 패딩된 샘플이 두 번 세어진다. 학습이 끝난 체크포인트를 프로세스 3개로 평가하면서 세 가지 집계 방식을 비교했다. 10,000장은 3으로 나누어떨어지지 않아 2장이 패딩된다. 효과가 잘 보이도록 앞 10장만 쓴 경우도 함께 돌렸다.

```python
# eval_padding.py (요약)
@torch.no_grad()
def count(model, loader, device):
    s = torch.zeros(2, device=device)            # [맞힌 수, 본 수]
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        s[0] += (model(x).argmax(1) == y).sum()
        s[1] += y.numel()
    return s.cpu()                               # Windows Gloo는 CPU 텐서로 all_reduce

for n in (len(full), 10):
    ds = Subset(full, range(n))
    # (A) DistributedSampler(패딩) + rank별 정확도 평균
    s_a = count(model, DataLoader(ds, batch_size=500, sampler=DistributedSampler(ds, shuffle=False)), device)
    acc_rank = (s_a[0] / s_a[1]).clone(); dist.all_reduce(acc_rank); acc_mean = acc_rank.item() / world
    # (B) 같은 sampler + (맞힌 수, 본 수) 합계 all_reduce
    dist.all_reduce(s_a)
    # (C) 패딩 없는 분할 + 합계 all_reduce
    s_c = count(model, DataLoader(Subset(ds, range(rank, n, world)), batch_size=500), device)
    dist.all_reduce(s_c)
    # 기준: rank 0 혼자 전체 평가
```

```bash
/d/pytorch-blog-lab/labpy torchrun_win.py --nproc-per-node 3 eval_padding.py
```

```text
N=10000 world=3
  (A) 패딩 + rank별 정확도 평균 : 0.6219
  (B) 패딩 + 합계 all_reduce     : 0.6219  n=10002
  (C) 패딩 없음 + 합계 all_reduce: 0.6219  n=10000
  기준: rank 0 단독 전체 평가    : 0.6219  n=10000
N=10 world=3
  (A) 패딩 + rank별 정확도 평균 : 0.7500
  (B) 패딩 + 합계 all_reduce     : 0.7500  n=12
  (C) 패딩 없음 + 합계 all_reduce: 0.8000  n=10
  기준: rank 0 단독 전체 평가    : 0.8000  n=10
```

10,000장에서는 세 방식이 소수 넷째 자리까지 같다. 패딩된 2장이 10,002장 중 2장이라 차이가 0.0002보다 작기 때문이다. 그래도 (B)의 분모는 `n=10002`로, 샘플 2장을 두 번 센 값이다. 테스트 세트가 작거나 rank 수가 많으면 차이가 커진다. 10장을 3 rank로 나눈 경우에는 패딩이 2장 붙어 12장을 세고, 정확도가 0.7500으로 나왔다. 실제 정확도는 0.8000이다. 패딩으로 다시 들어간 2장에 틀린 샘플이 섞여 있었기 때문에 낮게 나왔고, 2장 모두 맞힌 샘플이면 높게 나온다. 방향은 데이터 순서에 따라 정해진다.

(A)와 (B)가 같은 값인 것은 `DistributedSampler`가 rank별 개수를 똑같이 맞추기 때문이다. 개수가 같으면 rank별 비율의 평균과 합계의 비율이 같다. 패딩을 없애 rank별 개수가 달라지면 두 값이 갈라지므로, 패딩 없는 분할에서는 반드시 (C)처럼 합계를 모은다. 오차의 원인은 "같은 샘플을 두 번 센 것"이고, 패딩 없는 분할과 합계 all-reduce를 함께 쓰면 해결된다. `drop_last=True`는 반대로 샘플을 빼므로 평가에는 쓰지 않는다.

평가 지표는 비율의 평균 대신 분자와 분모의 합을 all-reduce하고, 분할에는 패딩이 없어야 한다. 이 글의 스크립트는 `Subset(test_ds, range(rank, len(test_ds), world))`로 rank마다 겹치지 않게 나눴다. rank마다 개수가 달라도(10,000장이면 3,334 / 3,333 / 3,333) 평가 루프 안에는 collective가 없으므로 문제가 없다. all-reduce는 루프가 끝난 뒤 한 번만 부른다. 평가를 rank 0 혼자 하는 방법도 정확하지만, 그동안 다른 rank는 놀고 rank 0의 평가 시간이 그대로 epoch 시간에 더해진다.

loss 평균처럼 batch 평균을 다시 평균내는 값에도 같은 원리가 적용된다. 이 글의 학습 루프는 rank마다 loss 합을 GPU 텐서에 쌓고(`loss_sum += loss.detach()`), epoch 끝에 한 번 all-reduce해서 `steps × world`로 나눈다. step마다 `loss.item()`을 부르면 GPU 동기화가 생기므로 학습 루프에서 뺐다([.item()이 만드는 동기화]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})).

## 5. rank 0만 로깅하고 저장하기

### 5.1 왜 rank 0만

DDP에서는 모든 rank의 모델이 같다. 시작할 때 rank 0의 파라미터를 broadcast하고, 매 step gradient를 평균내서 같은 optimizer step을 밟기 때문이다. 그래서 저장은 한 rank만 하면 된다. 모든 rank가 같은 경로에 `torch.save`를 하면 같은 파일을 동시에 쓰게 되어 파일이 깨질 수 있다. 로그도 rank 수만큼 중복된다. 출력과 저장은 `if rank == 0:` 안에서만 한다.

### 5.2 `model.module.state_dict()`

DDP 객체는 원래 모델을 `module` 속성으로 감싼다. `ddp.state_dict()`의 키에는 `module.` 접두사가 붙는다. DP도 같다.

```python
# prefix_error.py (import 줄임)
dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29657", rank=0, world_size=1)
net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
ddp = DDP(net)
print("ddp.state_dict() 키   :", list(ddp.state_dict())[:2])
print("module.state_dict() 키:", list(ddp.module.state_dict())[:2])
plain = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
try:
    plain.load_state_dict(ddp.state_dict())
except RuntimeError as e:
    print("RuntimeError:", str(e).splitlines()[0])
    print(str(e).splitlines()[1][:120], "...")
sd = ddp.state_dict()
consume_prefix_in_state_dict_if_present(sd, "module.")
print("접두사 제거 후 로드:", plain.load_state_dict(sd))
```

```text
ddp.state_dict() 키   : ['module.0.weight', 'module.0.bias']
module.state_dict() 키: ['0.weight', '0.bias']
RuntimeError: Error(s) in loading state_dict for Sequential:
	Missing key(s) in state_dict: "0.weight", "0.bias", "2.weight", "2.bias".  ...
접두사 제거 후 로드: <All keys matched successfully>
```

저장할 때 `model.module.state_dict()`를 쓰면 키가 단일 GPU 모델과 같아져서, 추론 코드나 DDP가 아닌 스크립트에서 그대로 불러올 수 있다. 이미 `module.`이 붙은 채로 저장한 파일은 `torch.nn.modules.utils.consume_prefix_in_state_dict_if_present`로 접두사를 지운다. DP 시절 체크포인트를 DDP 스크립트로 이어 받을 때도 같은 처리가 필요하다.

불러올 때는 `torch.load(path, map_location=device)`처럼 `map_location`을 준다. `DistributedDataParallel` docstring에는 한 프로세스에서 저장하고 다른 프로세스에서 불러올 때 `map_location`을 프로세스마다 맞게 설정하라고 적혀 있다. 주지 않으면 저장할 때의 장치(대개 `cuda:0`)로 복원되어, 모든 rank가 GPU 0에 가중치 사본을 올린다.

### 5.3 저장 뒤 barrier, 그리고 barrier 위치

rank 0이 저장하는 동안 다른 rank는 다음 epoch로 넘어간다. 바로 다음에 그 파일을 읽는 코드가 있으면(예: 저장한 best 모델로 평가) rank 0이 다 쓰기 전에 읽을 수 있다. 그래서 저장 뒤 `dist.barrier()`로 모든 rank를 맞춘다. 이때 barrier는 `if rank == 0:` 블록 **밖**에 둔다. 안에 넣으면 rank 0만 barrier를 부르고 다른 rank는 오지 않는다.

```python
# hang_demo.py: rank 0만 barrier를 부르는 잘못된 코드 경로
dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=10))
rank = dist.get_rank()
if rank == 0:  # 잘못된 패턴: 저장 뒤 barrier를 if 안에 넣었다
    print("[rank0] 저장 후 barrier 대기", flush=True)
    try:
        dist.barrier()
    except Exception as e:
        print(f"[rank0] {type(e).__name__}: {str(e).splitlines()[0][:150]}", flush=True)
else:
    print(f"[rank{rank}] barrier 없이 다음 epoch로 진행", flush=True)
    time.sleep(15)
```

```text
[rank1] barrier 없이 다음 epoch로 진행[rank0] 저장 후 barrier 대기

[rank0] RuntimeError: [C:\actions-runner\_work\pytorch\pytorch\pytorch\third_party\gloo\gloo\transport\uv\unbound_buffer.cc:65] Timed out waiting 10000ms for recv operation
```

두 rank의 출력이 한 줄에 섞인 것은 두 프로세스가 같은 콘솔에 동시에 썼기 때문이다(실제 출력 그대로). 여기서는 `timeout`을 10초로 줘서 오류로 끝났지만, 기본값(Gloo 30분, NCCL은 문서상 10분)이면 그동안 아무 출력 없이 멈춰 있다. 실제 학습에서는 rank 1이 다음 epoch의 첫 backward에서 all-reduce를 부르고, rank 0은 barrier에서 기다리므로 서로 다른 collective를 기다리며 멈춘다. 한 rank만 다른 코드 경로로 collective를 불러서 생기는 hang을 진단하는 방법은 [NCCL·Gloo 디버깅]({% post_url 2025-06-02-distributed-nccl-gloo-debugging %})에서 다룬다.

## 6. 실행 결과: 단일 GPU vs DDP 2 프로세스

같은 데이터, 같은 seed, 같은 전체 배치(256)로 3 epoch씩 돌렸다. 단일 GPU는 `--batch-size 256`, DDP는 rank당 128 × 2이다. 학습률 0.1, SGD momentum 0.9, weight decay 5e-4는 같다. 데이터 증강은 넣지 않았다.

```bash
/d/pytorch-blog-lab/labpy train_single.py --epochs 3 --batch-size 256
/d/pytorch-blog-lab/labpy torchrun_win.py --nproc-per-node 2 --master-port 29610 train_ddp.py --epochs 3 --batch-size 128
```

단일 GPU(`train_single.py`):

```text
[labpy] 잠금 대기 17s
epoch 0 steps 195 loss 1.9957 test_acc 0.4473 time 8.2s
epoch 1 steps 195 loss 1.4826 test_acc 0.4805 time 8.3s
epoch 2 steps 195 loss 1.2193 test_acc 0.5995 time 8.2s
```

DDP 2 프로세스(`train_ddp.py`, rank 0 출력만, 경고 줄은 뺐다):

```text
epoch 0 steps 195 loss 2.0646 test_acc 0.4674 (n=10000) time 76.3s
epoch 1 steps 195 loss 1.3699 test_acc 0.5529 (n=10000) time 75.1s
epoch 2 steps 195 loss 1.1251 test_acc 0.6219 (n=10000) time 76.4s
```

| | 단일 GPU (배치 256) | DDP 2 프로세스 (128 × 2) |
|---|---|---|
| epoch당 step | 195 | 195 |
| loss (epoch 0 / 1 / 2) | 1.9957 / 1.4826 / 1.2193 | 2.0646 / 1.3699 / 1.1251 |
| test 정확도 (epoch 0 / 1 / 2) | 0.4473 / 0.4805 / 0.5995 | 0.4674 / 0.5529 / 0.6219 |

로그에서 확인할 것은 세 가지이다. 첫째, DDP 로그는 rank 0만 한 번씩 찍었다. 둘째, epoch당 step 수가 195로 같다. 50,000장을 rank마다 25,000장씩 나눠 128씩 돌면 195 step(`drop_last=True`)이고, 단일 GPU에서 256씩 돌아도 195 step이다. 셋째, 평가는 `n=10000`으로 테스트 세트를 정확히 한 번씩 셌다.

loss와 정확도는 같은 추세이지만 같은 값은 아니다. 두 실행은 데이터 순서가 다르다(단일 GPU는 DataLoader의 `RandomSampler`, DDP는 `DistributedSampler`의 순열). BatchNorm 통계도 단일 GPU는 256장, DDP는 rank마다 128장으로 계산한다. 3 epoch짜리 짧은 학습이라 이 정도 차이는 seed를 바꿀 때 생기는 흔들림 범위로 본다. 반복 실행으로 분산을 재지는 않았다.

`time` 열은 성능 비교로 쓰지 않는다. DDP 쪽은 GPU 1장을 두 프로세스가 번갈아 쓰고, 8.1절의 우회 때문에 매 step ResNet-18 gradient 약 45 MB(파라미터 1,118만 개 × 4바이트)를 GPU에서 CPU로 복사한 뒤 Gloo 루프백으로 all-reduce한다. 이 환경의 Gloo 루프백은 1 MB를 넘는 메시지에서 크게 느려진다([집합 통신]({% post_url 2025-05-21-distributed-collective-communication %})). 단일 GPU 실행 때는 다른 프로그램이 GPU를 약 49% 쓰고 있었다. 그래서 76초 대 8초는 이 환경의 우회 비용이지 DDP의 비용이 아니다. GPU 여러 장 + NCCL에서 DDP가 얼마나 빨라지는지는 이 환경에서 측정하지 못했다. Li et al.(VLDB 2020)은 bucket과 통신 겹치기로 DDP가 GPU 256장까지 거의 선형으로 확장된다고 보고한다.

## 7. 학습률과 배치 크기

DDP는 gradient를 rank 수로 나눠 **평균**한다. `DistributedDataParallel` docstring의 note에는 노드 `M`개에서 `batch=N`으로 학습할 때, loss를 배치 안에서 평균(보통의 방식)하면 단일 노드 `batch=M*N`과 같은 학습으로 볼 수 있다고 적혀 있다. 그래서 대부분의 경우 같은 전체 배치에는 같은 학습률을 쓰면 된다. 6장의 실험이 이 경우이다. 같은 note는 loss를 합(`reduction="sum"`)으로 쓰면 gradient가 `M`배 작아지므로 따로 맞춰야 한다고 경고한다.

옮기는 과정에서 흔한 실수는 rank당 배치를 단일 GPU 때 값 그대로 두는 것이다. 단일 GPU에서 배치 256으로 맞춘 학습률을 그대로 두고 rank당 256 × 8 GPU로 띄우면 전체 배치가 2,048이 된다. 배치가 8배 커지면 epoch당 step 수가 1/8로 줄어 같은 epoch 동안 파라미터가 덜 움직인다. 이때 쓰는 경험 규칙이 **linear scaling rule**이다. 배치를 `k`배 키우면 학습률도 `k`배 키운다. Goyal et al.(2017, "Accurate, Large Minibatch SGD")은 이 규칙을 쓰면서 처음 몇 epoch(논문은 5 epoch)는 작은 학습률에서 선형으로 올리는 warmup을 두어 ImageNet ResNet-50을 배치 8,192까지 정확도 손실 없이 학습했다고 보고한다. 같은 논문은 그보다 큰 배치에서는 이 규칙이 깨진다고 적는다. Adam 계열이나 매우 큰 배치에서는 제곱근 스케일링이나 LARS·LAMB 같은 방법을 쓰는 연구도 있다. 어느 규칙이든 출발점일 뿐이고, 이 글에서는 배치 크기별 학습률 실험을 하지 않았다.

배치 크기와 학습률은 다음 순서로 정한다.

1. 단일 GPU 때의 전체 배치와 학습률을 기준으로 둔다.
2. rank당 배치 × `WORLD_SIZE`가 기준 전체 배치와 같으면 학습률을 그대로 둔다.
3. 전체 배치를 키웠다면 linear scaling + warmup에서 시작해 검증한다.
4. 로그에는 rank당 배치와 전체 배치를 둘 다 남긴다. 나중에 결과를 재현할 때 필요한 값은 전체 배치이다.

BatchNorm은 배치 통계를 rank마다 따로 계산한다. rank당 배치가 작아지면 통계가 흔들린다. 전체 배치 기준으로 통계를 맞추는 `nn.SyncBatchNorm`은 DDP에서만 동작한다([SyncBatchNorm]({% post_url 2025-08-17-pytorch-syncbatchnorm %})).

## 8. 흔한 오류

### 8.1 Windows: Gloo의 CUDA 텐서 all_reduce

이 환경에서 처음 DDP 학습을 띄우자 두 rank가 모두 `exitcode: 3221225477`로 끝났다. 이 값은 `0xC0000005`(access violation)이다. 작은 모델로 줄여 보니 DDP와 무관하게 CUDA 텐서 `dist.all_reduce` 한 번에서 바로 죽었다. 같은 현상을 [DDP 동작 원리]({% post_url 2025-05-26-pytorch-ddp-internals %}) 실험에서도 확인했다. 그래서 DDP의 gradient bucket을 CPU로 옮겨 all-reduce하는 comm hook을 등록했다.

```python
# winfix.py (일부): Windows Gloo 우회. 리눅스·NCCL에서는 쓰지 않는다
def cpu_allreduce_hook(state, bucket):
    buf = bucket.buffer()
    cpu = buf.cpu()
    dist.all_reduce(cpu)
    buf.copy_(cpu.div_(dist.get_world_size()))   # DDP 기본 hook처럼 평균
    fut = torch.futures.Future()
    fut.set_result(buf)
    return fut

model = DDP(model, device_ids=[device.index])
model.register_comm_hook(None, winfix.cpu_allreduce_hook)
```

평가 지표와 loss 합계도 `.cpu()`로 옮긴 뒤 all-reduce했다. 이 hook을 쓰면 GPU → CPU 복사와 동기 all-reduce가 끼어서 통신과 backward의 겹침이 사라진다. 6장의 DDP 시간은 이 우회를 포함한 값이라 성능 수치로 쓰지 않았다. GPU 여러 장 + NCCL에서는 이 줄이 모두 필요 없다.

### 8.2 포트 충돌

`MASTER_PORT`는 rendezvous용 TCPStore가 쓰는 포트이다. 이전 실행이 남긴 프로세스나 다른 학습이 같은 포트를 잡고 있으면 agent가 store 서버를 열지 못한다. 포트 29620을 미리 잡아 둔 채로 `--master-port 29620`을 줘서 재현했다.

```python
# port_conflict.py (요약)
s = socket.socket(); s.bind(("0.0.0.0", 29620)); s.listen()
r = subprocess.run([sys.executable, "torchrun_win.py", "--nproc-per-node", "2",
                    "--master-port", "29620", "env_dump.py"], capture_output=True, timeout=120)
```

```text
29620 포트 점유 중
exit code: 1
UnicodeDecodeError: 'utf-8' codec can't decode byte 0xb0 in position 147: invalid start byte
```

이 환경(한국어 Windows)에서는 "주소가 이미 사용 중" 같은 메시지 대신 `UnicodeDecodeError`가 났다. traceback의 마지막 위치는 `TCPStore.__init__`이다. 운영체제가 돌려준 한국어(cp949) 소켓 오류 메시지를 UTF-8로 읽다가 실패한 것으로 보인다. 원래 메시지는 이 환경에서 볼 수 없었다. 메시지가 무엇이든 대응은 같다. 같은 컴퓨터에서 학습을 여러 개 띄우면 `--master-port`를 서로 다르게 주고, 이전 실행의 프로세스가 남아 있는지 확인한다. 단일 노드에서는 `--standalone`을 쓰면 빈 포트를 골라 준다(이 환경에서는 2.3절의 libuv 문제로 우회가 필요했다).

### 8.3 `torch.cuda.set_device`를 빠뜨림

`torch.cuda.set_device(local_rank)`를 부르지 않으면 모든 프로세스의 현재 장치가 `cuda:0`이다. `model.to("cuda")`, `torch.zeros(..., device="cuda")`처럼 번호 없는 `"cuda"`는 현재 장치로 가므로, 모든 rank의 모델과 텐서가 GPU 0에 몰린다. NCCL은 같은 GPU를 쓰는 rank가 둘이면 통신 단계에서 오류를 내거나 멈춘다. `DDP(model, device_ids=[local_rank])`만 주고 `set_device`를 빼도, 다른 코드의 `"cuda"`가 여전히 GPU 0을 가리킨다. 스크립트 앞부분에서 `set_device`를 먼저 부르고, 이후에는 `torch.device("cuda", local_rank)`를 쓴다.

이 글의 실험은 GPU가 1장이라 두 rank가 일부러 GPU 0을 나눠 쓴다(`local_rank % torch.cuda.device_count()`). GPU 여러 장에서는 이 나머지 연산을 지우고 `local_rank`를 그대로 쓴다. 이 환경에서는 GPU 2장 이상 상황을 재현하지 못했다.

### 8.4 한 rank만 다른 코드 경로

5.3절의 barrier처럼, collective(`all_reduce`, `barrier`, DDP의 backward)를 부르는 횟수와 순서가 rank마다 같아야 한다. 흔한 경우는 다음과 같다.

- `if rank == 0:` 안에서 평가하면서 평가 함수 안에 all-reduce가 있다.
- rank마다 데이터 개수가 달라 한 rank가 학습 루프를 먼저 끝낸다. `DistributedSampler`는 개수를 맞추지만, 직접 나눈 데이터나 `IterableDataset`에서는 맞지 않을 수 있다. 이럴 때 쓰라고 DDP에 `join()` 컨텍스트가 있다.
- 조건부 early stopping을 rank마다 따로 판단한다. 판단 값을 all-reduce하거나 rank 0의 결정을 broadcast해서 모두 같은 결정을 내리게 한다.

### 8.5 그 밖의 메시지

`torchrun`을 띄울 때마다 나오는 `Setting OMP_NUM_THREADS environment variable for each process to be 1 in default` 경고는 정상이다. 프로세스마다 CPU 스레드를 1개로 제한해 과부하를 막는다. CPU 전처리가 무거우면 이 값을 직접 정한다. 이 환경에서는 `Failed to register signal handler for SIGHUP`, `Redirects are currently not supported in Windows or MacOs`, `socket.cpp ... 10049` 경고도 매번 나왔는데 결과에는 영향이 없었다.

## 9. 체크리스트

- [ ] `nn.DataParallel` 줄을 지우고 단일 GPU 스크립트에서 시작했다
- [ ] `init_process_group` → `set_device(LOCAL_RANK)` → 모델 `.to(device)` → `DDP(...)` 순서이다
- [ ] 학습 DataLoader에 `sampler=DistributedSampler(...)`를 주고 `shuffle=`은 뺐다
- [ ] 매 epoch 시작에서 `sampler.set_epoch(epoch)`을 부른다
- [ ] 평가는 패딩 없이 나누고, (맞힌 수, 본 수) 합계를 all-reduce한다
- [ ] 출력과 저장은 `if rank == 0:` 안에서, 저장은 `model.module.state_dict()`로 한다
- [ ] `dist.barrier()`는 `if rank == 0:` 밖에 있다
- [ ] 불러올 때 `map_location`을 준다
- [ ] 배치 인자가 rank당인지 전체인지 정하고, 전체 배치가 바뀌었으면 학습률을 다시 정한다
- [ ] 같은 컴퓨터에서 여러 작업을 띄우면 `--master-port`를 다르게 준다
- [ ] 재시작(`--max-restarts`)을 쓰면 시작할 때 체크포인트를 이어 받고, `timeout`을 적당히 줄인다
- [ ] 마지막에 `dist.destroy_process_group()`을 부른다

## 10. 정리

단일 GPU 스크립트를 DDP로 옮길 때 바뀌는 줄은 빈 줄을 뺀 diff 기준으로 추가 40줄, 삭제 16줄이다(Windows 우회 줄 포함). 대부분 "프로세스가 여러 개"라는 사실에서 나온다. 데이터는 rank별로 나누고 매 epoch 다시 섞어야 하고, 평가 결과는 합계로 모아야 하고, 저장과 출력은 한 rank만 해야 한다. 오류 없이 결과만 틀리는 실수(`set_epoch` 누락, 패딩된 평가)가 가장 찾기 어렵다. 이 환경에서는 Windows 빌드 때문에 `torchrun` 실행과 Gloo CUDA all-reduce에 우회가 필요했고, elastic 재시작은 끝까지 성공하지 못했다. DDP가 backward 안에서 gradient를 어떻게 bucket으로 묶어 통신과 겹치는지는 [DDP 동작 원리]({% post_url 2025-05-26-pytorch-ddp-internals %})에서, gradient accumulation을 DDP에서 제대로 하는 `no_sync()`는 [find_unused_parameters와 no_sync()]({% post_url 2025-07-26-pytorch-ddp-no-sync-accumulation %})에서 이어 간다. 분산 학습이 멈췄을 때 진단하는 방법은 [NCCL·Gloo 디버깅]({% post_url 2025-06-02-distributed-nccl-gloo-debugging %})에서 다룬다. 학습 도구 전반은 [PyTorch 실전 도구]({% post_url 2025-08-07-pytorch-training-toolkit %})에 정리했다.

## 참고 자료

- PyTorch 문서, torchrun (Elastic Launch): <https://docs.pytorch.org/docs/stable/elastic/run.html>
- PyTorch 문서, DistributedDataParallel: <https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html>
- PyTorch 문서, Distributed communication package (`torch.distributed`): <https://docs.pytorch.org/docs/stable/distributed.html>
- PyTorch 문서, `torch.utils.data.distributed.DistributedSampler`: <https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler>
- PyTorch 튜토리얼, Getting Started with Distributed Data Parallel: <https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html>
- PyTorch 튜토리얼, DDP Communication Hooks: <https://docs.pytorch.org/tutorials/advanced/ddp_comm_hooks.html>
- PyTorch 소스 `torch/utils/data/distributed.py`: <https://github.com/pytorch/pytorch/blob/v2.11.0/torch/utils/data/distributed.py>
- PyTorch 소스 `torch/distributed/run.py`: <https://github.com/pytorch/pytorch/blob/v2.11.0/torch/distributed/run.py>
- PyTorch 소스 `torch/distributed/elastic/agent/server/local_elastic_agent.py`: <https://github.com/pytorch/pytorch/blob/v2.11.0/torch/distributed/elastic/agent/server/local_elastic_agent.py>
- PyTorch 소스 `torch/distributed/rendezvous.py`: <https://github.com/pytorch/pytorch/blob/v2.11.0/torch/distributed/rendezvous.py>
- PyTorch 소스 `torch/distributed/elastic/rendezvous/static_tcp_rendezvous.py`: <https://github.com/pytorch/pytorch/blob/v2.11.0/torch/distributed/elastic/rendezvous/static_tcp_rendezvous.py>
- Goyal et al., "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour", 2017: <https://arxiv.org/abs/1706.02677>
- Li et al., "PyTorch Distributed: Experiences on Accelerating Data Parallel Training", VLDB 2020: <https://arxiv.org/abs/2006.15704>
